"""BatchNorm recalibration of a trained detection network (DetectorNet): fresh running statistics at FIXED weights.

python -m simcode.detector.bn_recal --src RUN/detector.pt --out NEW_FOLDER [--n_scenes 256 --seed 91170001]

Procedure: every BatchNorm layer: reset_running_stats(), momentum = None (cumulative average: every calibration forward has the same
weight), train mode for the BN layers only, no gradients; forward n_scenes fresh scene batches of the model's OWN training recipe
(its config.resolved.json: live args, size, halo, label_min, photon_label, batch) drawn with a FIXED seed disjoint from the training
stream (seed + 1000 x step) and validation (seed + 7) seeds. Then eval mode, momentum restored, state_dict exported to
<out>/detector.pt; the weights are not changed (checked). <out>/detector.json = the source's detector.json + 'bn_recal';
config.resolved.json is copied.

Only stage 'base' models are supported.
4Pi detection networks (live args with scene 'fourpi'): the scenes of simcode.detector.sim4pi.Sim4Pi.
"""
import argparse
import copy
import datetime
import hashlib
import json
import shutil
from pathlib import Path

import torch

DEFAULT_SEED = 91170001        # disjoint from the m1809 training (2026112x + 1000 k) / validation (+7) seeds and the review's 777001 / 791113
BN_TYPES = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)


def bn_layers(net):
    return [m for m in net.modules() if isinstance(m, BN_TYPES)]


@torch.no_grad()
def recalibrate(net, batches):
    """reset the BN running statistics of net and re-estimate them as the cumulative average over the forwards of `batches` (an
    iterable of input tensors [B, window, H, W]); weights unchanged; returns (net in eval mode, number of forwards)."""
    layers = bn_layers(net)
    if not layers:
        raise ValueError('no BatchNorm layer in the model: nothing to recalibrate')
    mom = [m.momentum for m in layers]
    net.eval()
    for m in layers:
        m.reset_running_stats(); m.momentum = None; m.train()
    n = 0
    for x in batches:
        net(*x) if isinstance(x, tuple) else net(x); n += 1
    if n == 0:
        raise ValueError('no calibration batch')
    for m, mo in zip(layers, mom):
        m.momentum = mo
    net.eval()
    return net, n


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def calib_batches(S, n_scenes, seed, dev, use_rn=False):
    """Frames (or (frames, rn2)) of n_scenes fresh scene batches (fixed seed)."""
    for sc in S.scenes(n_scenes, seed=seed):
        f = S.window_frames(sc).to(dev)
        yield (f, S.window_rn2(sc).to(dev)) if use_rn else f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', type=Path, required=True, help='the checkpoint (detector.pt or v1net.pt); metadata json and '
                    'config.resolved.json are read from its folder')
    ap.add_argument('--out', type=Path, required=True, help='new model folder (must not hold existing weights)')
    ap.add_argument('--n_scenes', type=int, default=256, help='calibration scene batches (x the recipe batch windows)')
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED)
    ap.add_argument('--config', type=Path, help='training config (default: config.resolved.json next to --src)')
    a = ap.parse_args(argv)
    from simcode.util.proctitle import set_title
    set_title('det-bnrecal', a.out.name)
    from .infer import metadata_path, META_JSON
    from .model import DetectorNet
    src = a.src.resolve()
    meta = json.loads(Path(metadata_path(src)).read_text())
    cfgp = (a.config or src.parent/'config.resolved.json').resolve()
    cfg = json.loads(cfgp.read_text())
    if meta.get('stage', 'base') != 'base':
        raise ValueError(f"stage {meta.get('stage')!r}: only 'base' models")
    if 'seed' in cfg and a.seed in (cfg['seed'], cfg['seed'] + 7):
        raise ValueError(f'seed {a.seed} is the training / validation seed of the run')
    out_pt = a.out / 'detector.pt'
    if out_pt.exists() or (a.out / 'v1net.pt').exists():
        raise FileExistsError(f'{a.out} already contains weights')
    dev = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    net = DetectorNet(**meta['model']).to(dev)
    net.load_state_dict(torch.load(src, map_location=dev))
    ref = copy.deepcopy(net.state_dict())
    from .train import make_sim
    S = make_sim(dict(cfg, size=cfg.get('size', 40), halo=cfg.get('halo', 0), label_min=cfg.get('label_min'),
                      photon_label=cfg.get('photon_label', 'model')), a.seed, cfg.get('batch', 16))
    net, nf = recalibrate(net, calib_batches(S, a.n_scenes, a.seed, dev, use_rn=bool(getattr(net, 'use_rn', False))))
    sd = net.state_dict()
    bufs = {n for n, _ in net.named_buffers()}
    for k, v in ref.items():
        if k not in bufs and not torch.equal(v, sd[k]):
            raise RuntimeError(f'parameter {k} changed during the recalibration')
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(sd, out_pt)
    shutil.copy(cfgp, a.out/'config.resolved.json')
    meta = dict(meta, bn_recal=dict(source=str(src), source_sha256=sha256(src), seed=a.seed, n_scenes=a.n_scenes, batch=S.batch,
                                    forwards=nf, windows=a.n_scenes*S.batch, bn_layers=len(bn_layers(net)),
                                    momentum='None (cumulative average)', tf32=False, date=datetime.date.today().isoformat(),
                                    tool='simcode.detector.bn_recal'))
    (a.out / META_JSON).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta['bn_recal'], indent=1))


if __name__ == '__main__':
    main()
