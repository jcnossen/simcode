"""Data-parallel training of the 4Pi detection network (train6 with the 4Pi scene source simcode.detector.sim4pi.Sim4Pi), as the chain runs it
(torchrun --standalone --nproc_per_node 2 -m simcode.detector.train), here with 2 ranks on ONE GPU (gloo with CUDA tensors:
SIMCODE_DDP_BACKEND=gloo, SIMCODE_DDP_DEVICE=0), tiny network, 32 px scenes:
  * rank 0 alone writes the log / checkpoints, config.resolved.json records world size 2, batch 2 per rank (global 4);
  * the two ranks simulate different 4Pi scenes (seed + rank x 1000003) and the run resumes from last.ckpt under torchrun and in a
    single process; the saved weights load strictly in the pipeline loader (infer.load_model, no 'module.' prefix);
  * the detected-photon labels go through the DDP path.
Run: CUDA_VISIBLE_DEVICES=<one GPU> python -m pytest tests/test_fourpi_ddp.py [--work4pi <dir>] (default the v5 4Pi work folder)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
WORK4PI = os.environ.get('WORK4PI', '/mnt/data/dmdsf/simcode2_out/fourpi_v5/work')
PSF = f'{WORK4PI}/psf4pi/NPC_pol.json'
REG_WORK = os.path.expanduser('~/simcode2/out/fourpi_pol_retrain')       # the 4Pi work folder with smlm/reg (registration maps)
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA'),
              pytest.mark.skipif(not (os.path.exists(PSF) and os.path.isdir(REG_WORK)), reason='4Pi PSF / registration work folder not available')]
SMALL_A = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, input_scale=0.01, input_offset=3,
               unet_shared_features=[8, 16], unet_combiner_features=[8, 16, 32], unet_combiner_output_features=16, output_head_features=8)


def _live(tmp):
    from simcode.detector.sim4pi import wide_preset
    f = tmp/'live_4pi.json'
    f.write_text(json.dumps(wide_preset(PSF, REG_WORK)))
    return str(f)


def _train(out, steps, ddp, live):
    cfg = dict(live=live, batch=4, size=32, label_min=150, photon_label='detected', val_batches=1, log_every=2, save_every=2, warmup=2,
               stage='base', model=SMALL_A, tb_image_every=1000, tb_crlb_every=1000, bg_loss_weight=340.0, count_loss_weight=0.01, calib=None,
               out=str(out), steps=steps, seed=20261128)
    out.mkdir(parents=True, exist_ok=True)
    (out.parent/f'{out.name}.json').write_text(json.dumps(cfg))
    head = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', '2', '-m'] if ddp else [sys.executable, '-m']
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.path.expanduser('~/tpsf_cc0ce45')]), SIMCODE_DDP_BACKEND='gloo',
               SIMCODE_DDP_DEVICE='0', OMP_NUM_THREADS='2')
    r = subprocess.run(head + ['simcode.detector.train', '--config', str(out.parent/f'{out.name}.json')], cwd=out.parent, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-6000:]
    return [json.loads(l) for l in (out/'train.log').read_text().splitlines()]


def test_rank_scenes_differ(tmp_path):
    """the per-rank scene seeds give different 4Pi scenes (each rank sees its own data), rank 0 = the single-process stream"""
    from simcode.detector.sim4pi import Sim4Pi
    from simcode.detector.ddp import RANK_SEED_STRIDE
    live = _live(tmp_path)
    a = next(Sim4Pi(live, 5, 2, size=32).training_scenes(1, 0))['frames']
    b = next(Sim4Pi(live, 5 + RANK_SEED_STRIDE, 2, size=32).training_scenes(1, 0))['frames']
    a2 = next(Sim4Pi(live, 5, 2, size=32).training_scenes(1, 0))['frames']
    assert torch.equal(a, a2) and not torch.equal(a, b)


def test_ddp_train6_fourpi(tmp_path):
    live = _live(tmp_path)
    out = tmp_path/'det'
    log = _train(out, 2, True, live)
    assert [d['step'] for d in log] == [0, 2]
    rc = json.loads((out/'config.resolved.json').read_text())
    assert rc['ddp']['world_size'] == 2 and rc['ddp']['batch_per_rank'] == 2 and rc['ddp']['global_batch'] == 4
    ck = torch.load(out/'last.ckpt', map_location='cpu')
    assert ck['step'] == 2 and not any(k.startswith('module.') for k in ck['net'])
    log = _train(out, 4, True, live)                     # resume under torchrun
    assert [d['step'] for d in log] == [0, 2, 2, 4]
    from simcode.detector.infer import load_model
    net, M = load_model(str(out/'detector.pt'), dev='cuda')
    saved = torch.load(out/'detector.pt', map_location='cuda')
    sd = net.state_dict()
    assert set(sd) == set(saved) and all(torch.equal(sd[k], saved[k]) for k in sd)
    log = _train(out, 6, False, live)                    # and in a single process
    assert log[-1]['step'] == 6


def test_resume_single_to_ddp_bg1(tmp_path):
    """the final setup's chain: the detection network (bg_frames 1, one window background) starts in a single process and is resumed
    data-parallel (2 ranks, the same global batch, ddp_batch 'split') from its last.ckpt; then single again"""
    global SMALL_A
    live = _live(tmp_path)
    out = tmp_path/'det1'
    keep = SMALL_A
    SMALL_A = {k: v for k, v in keep.items() if k != 'bg_frames'}
    try:
        log = _train(out, 2, False, live)
        assert [d['step'] for d in log] == [0, 2]
        log = _train(out, 4, True, live)                 # resume under torchrun across the world size
        assert [d['step'] for d in log] == [0, 2, 2, 4]
        rc = json.loads((out/'config.resolved.json').read_text())
        assert rc['ddp']['world_size'] == 2 and rc['ddp']['global_batch'] == 4
        assert torch.load(out/'last.ckpt', map_location='cpu')['step'] == 4
        log = _train(out, 6, False, live)
        assert log[-1]['step'] == 6
    finally:
        SMALL_A = keep
