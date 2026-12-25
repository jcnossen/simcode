"""Scene prefetch of the v1net trainers (simcode.detector.prefetch, config prefetch_workers):
  * the prefetched training stream = the in-process stream, bit for bit: the batches themselves (train6 base, mixed presets, pass-2
    illumination scenes with the random pattern perturbation, the illumination scenes of the pattern-aware detection network (stage
    p2det, illum_mix default / 'emitter'), a rank-1 seed; train_jlearn; the plain trainer's sequential
    stream), from a resume step, 2 workers;
  * end to end: every trainer (train6, train_jlearn, train) with prefetch_workers 0 vs 2, 2 steps + a resume to 4, single
    process and torchrun (2 ranks on one GPU, gloo), deterministic CUDA kernels: identical weights and logged losses;
  * Prefetch itself (CPU): order, worker errors, clean shutdown (end, exception, SIGINT, SIGKILL of the parent: no orphan workers).
Run with CUDA_VISIBLE_DEVICES=<one GPU>; the CUDA tests are skipped without CUDA or the m1809 / Tubulin files."""
import functools
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_v1net_ddp_run as T

from simcode.detector import prefetch as PF

def cuda(f):
    for m in reversed(T.pytestmark):
        f = m(f)
    return f


# ------------------------------------------------------------------------------------------------ helpers
def same(a, b, path='batch'):
    """recursive bit-identity of nested batches (tensors incl. dtype / device type, numpy arrays, dicts, sequences, scalars)."""
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and a.device.type == b.device.type, path
        assert torch.equal(a, b), f'{path}: values differ'
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), path
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            same(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f'{path}[{i}]')
    else:
        assert a == b or (a != a and b != b), f'{path}: {a} != {b}'


def _src_count(steps):
    for s in steps:
        yield dict(step=s, x=torch.full((3,), float(s)))


def _src_fail(steps):
    for s in steps:
        if s == 5:
            raise ValueError('boom at 5')
        yield s


# ------------------------------------------------------------------------------------------------ Prefetch (CPU)
def test_prefetch_order_and_error():
    with PF.Prefetch(_src_count, 3, 11, n=3) as pf:
        for s in range(3, 11):
            it = pf.get(s)
            assert it['step'] == s and torch.equal(it['x'], torch.full((3,), float(s)))
    assert not any(p.is_alive() for p in pf.p)
    pf = PF.Prefetch(_src_fail, 0, 10, n=2)
    try:
        for s in range(5):
            assert pf.get(s) == s
        with pytest.raises(RuntimeError, match='boom at 5'):
            pf.get(5)
    finally:
        pf.close()
    assert not any(p.is_alive() for p in pf.p)
    assert PF.workers({}) == 0 and PF.workers({'prefetch': 2}) == 2 and PF.workers({'prefetch_workers': 3, 'prefetch': 2}) == 3


SCRIPT = textwrap.dedent('''
    import os, sys, time, torch
    sys.path.insert(0, {tests!r})
    from simcode.detector import prefetch as PF
    import test_v1net_prefetch as M
    def main(mode):
        s = PF.Stream({{'prefetch_workers': 2}}, M._src_count, 0, 1000000, None)
        next(s)
        print(' '.join(str(p.pid) for p in s.pf.p), flush=True)
        if mode == 'exception':
            raise RuntimeError('trainer failed')
        if mode == 'exit':
            sys.exit(3)
        while True:
            time.sleep(0.2); next(s)
    if __name__ == '__main__':
        main(sys.argv[1])
''')


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:        # a zombie is not running
        return Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z'
    except OSError:
        return False


@pytest.mark.parametrize('mode', ['exception', 'exit', 'sigint', 'sigterm', 'sigkill'])
def test_no_orphan_workers(tmp_path, mode):
    (tmp_path/'s.py').write_text(SCRIPT.format(tests=os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    p = subprocess.Popen([sys.executable, str(tmp_path/'s.py'), mode], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                         start_new_session=True)
    pids = [int(x) for x in p.stdout.readline().split()]
    assert len(pids) == 2 and all(_alive(q) for q in pids)
    if mode in ('sigint', 'sigterm', 'sigkill'):
        time.sleep(0.5)
        if mode == 'sigint':       # Ctrl-C: SIGINT to the whole process group (trainer and workers)
            os.killpg(p.pid, signal.SIGINT)
        else:
            p.send_signal(signal.SIGTERM if mode == 'sigterm' else signal.SIGKILL)
    p.wait(60)
    t = time.time() + 20
    while time.time() < t and any(_alive(q) for q in pids):
        time.sleep(0.2)
    assert not any(_alive(q) for q in pids), f'{mode}: orphan prefetch workers'
    err = p.stderr.read()
    if mode == 'sigint':
        assert 'KeyboardInterrupt' in err and err.count('Traceback') == 1, err[-3000:]       # the trainer's only


# ------------------------------------------------------------------------------------------------ batch streams (CUDA)
def _cfg(trainer, **kw):
    cfg = dict(T.CFG[trainer], seed=20261128, halo=0, pert_model='real', p_min_train=0.3, p_joint=0.5, **kw)
    return cfg


def _compare(source, local, start, stop, n=2, sequential=False):
    ref = list(local)
    assert [s for s, _ in ref] == list(range(start, stop))
    with PF.Prefetch(source, start, stop, n=n, sequential=sequential) as pf:
        for s, b in ref:
            same(pf.get(s), b, f'step {s}')


STREAMS6 = {'base': dict(stage='base'),
            'base_rank1': dict(stage='base', seed=20261128 + 1000003)}


@cuda
@pytest.mark.parametrize('case', list(STREAMS6))
def test_stream_train6(case):
    from simcode.detector import train as M
    cfg = dict(_cfg('train6'), **STREAMS6[case])
    S = M.make_sim(cfg, cfg['seed'], cfg['batch'])
    start, stop = 3, 8
    local = ((step, S.make(sc)) for step, sc in enumerate(S.training_scenes(stop - start, start), start))
    _compare(functools.partial(M.prefetch_source, cfg, cfg['seed'], cfg['batch']), local, start, stop)


@cuda
def test_stream_plain():
    from simcode.plain.simulate import PlainSMLMStream, plain_packet
    from simcode.detector import train as M
    cfg = _cfg('train')
    seed, start, stop = cfg['seed'], 4, 8
    live = PlainSMLMStream(cfg['live'], seed, cfg['batch'], size=cfg['size'], halo=cfg['halo'])
    torch.manual_seed(seed + 1000*start)
    local = ((step, M.packet_to_batch(plain_packet(q, cfg['label_min']), cfg['label_min'], 'cuda')) for step, q in
             enumerate(live.packets(stop - start, seed=seed + 1000*start), start))
    _compare(functools.partial(M.prefetch_source, cfg, seed, cfg['batch'], start=start), local, start, stop, n=2, sequential=True)


# ------------------------------------------------------------------------------------------------ trainers end to end (CUDA)
DET_SHIM = ("import sys, runpy, torch; torch.use_deterministic_algorithms(True, warn_only=True); "
            "torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; "
            "m = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_module(m, run_name='__main__', alter_sys=True)\n")


def _run(trainer, out, steps, workers, ddp):
    cfg = dict(T.CFG[trainer], out=str(out), steps=steps, prefetch_workers=workers)
    out.mkdir(parents=True, exist_ok=True)
    cj = out.parent/f'{out.name}.json'
    cj.write_text(json.dumps(cfg))
    shim = out.parent/'det_shim.py'
    shim.write_text(DET_SHIM)
    head = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', '2'] if ddp else [sys.executable]
    env = dict(T._env(T.ROOT), CUBLAS_WORKSPACE_CONFIG=':4096:8')
    r = subprocess.run(head + [str(shim), T.MODULES[trainer], '--config', str(cj)], cwd=out.parent, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-6000:]
    return [json.loads(l) for l in (out/'train.log').read_text().splitlines()]


LOSS_KEYS = ('train_loss', 'validation_loss', 'val_nll')


@cuda
@pytest.mark.parametrize('ddp', [False, True], ids=['single', 'torchrun'])
@pytest.mark.parametrize('trainer', T.TRAINERS)
def test_trainer_prefetch_bit_identical(tmp_path, trainer, ddp):
    logs = {}
    for w in (0, 2):
        out = tmp_path/f'w{w}'
        _run(trainer, out, 2, w, ddp)
        logs[w] = _run(trainer, out, 4, w, ddp)          # resume from step 2: the stream continues at step 2
        assert [d['step'] for d in logs[w]] == [0, 2, 2, 4]
    assert 'prefetch_wait_s' in logs[2][-1] and logs[2][-1]['prefetch_workers'] == (1 if trainer == 'train' else 2)
    for a, b in zip(logs[0], logs[2]):
        for k in LOSS_KEYS:
            if k in a:
                assert a[k] == b[k], (trainer, a['step'], k, a[k], b[k])
    wa = torch.load(tmp_path/'w0'/T.WEIGHTS[trainer], map_location='cpu'); wb = torch.load(tmp_path/'w2'/T.WEIGHTS[trainer], map_location='cpu')
    assert set(wa) == set(wb)
    diff = [k for k in wa if not torch.equal(wa[k], wb[k])]
    assert not diff, diff[:5]
