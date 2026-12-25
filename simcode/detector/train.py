"""Unified trainer for DetectorNet across widefield SIM (any T), 4Pi-SIMFLUX / plain 4Pi, and plain 3D SMLM.

  python -m simcode.detector.train --config RUN/run.json [--steps N --out DIR]

Scene mode (automatic from live args json or cfg['scene']):
  - Widefield SIM (default): live args -> SimWindow (any number of excitation pattern frames T)
  - 4Pi (live json has "scene": "fourpi"): Sim4Pi (registered sum or stacked channels, any T)
  - Plain SMLM (cfg['scene'] == 'plain'): plain.simulate.PlainSMLMStream (3-frame or T-frame packets)
"""
import argparse
import functools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .model import DetectorNet, build_targets
from .sim4pi import scene_source
from .tb import TB
from . import ddp, prefetch


def packet_to_batch(q, threshold, device):
    """Packet of simulate.live.packet() -> (frames [B, T, H, W], targets [B, 1, S, 6])."""
    b, _, h, w = q.frames.shape
    t = q.targets
    keep = t[:, 0] >= threshold
    t, fov = t[keep], q.fov[keep]
    assert len(t) == len(q.labels)
    s = max(1, int(np.bincount(fov, minlength=b).max(initial=0)))
    arr = np.zeros((b, s, 6), np.float32)
    fill = np.zeros(b, int)
    for row, f in zip(t, fov):
        i = fill[f]; fill[f] += 1
        xi, yi = int(np.clip(round(row[1]), 0, w - 1)), int(np.clip(round(row[2]), 0, h - 1))
        arr[f, i] = (1, row[1], row[2], row[3] / 1000., q.bg[f, yi, xi], row[0])
    a = torch.from_numpy(arr).to(device)
    return (torch.from_numpy(q.frames).float().to(device),
            build_targets(a[..., 0], a[..., 1:4], a[..., 4], a[..., 5]))


def plain_labels(targets, names):
    batch, spot = torch.where(targets[:, 0, :, 0] > 0)
    return dict(fov=batch, **{k: targets[batch, 0, spot, i] for i, k in enumerate(names, 1)})


def torch_backend():
    """Numerical backend flags recorded alongside the seed in config.resolved.json."""
    return dict(torch_version=str(torch.__version__), deterministic=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32)


def lr_at(step, cfg):
    base = cfg['lr'] * cfg['decay_gamma'] ** (step // cfg['decay_every'])
    w = cfg['warmup']
    return base * (0.01 + 0.99 * step / w) if step < w else base


def run_tag(out):
    """Short run tag for the process title."""
    n = Path(out).resolve().parent.name
    for pfx in ('v1net_', 'detector_'):
        if n.startswith(pfx):
            return n[len(pfx):]
    return n


def make_sim(cfg, seed, batch):
    """Scene source for SIM / 4Pi modes (SimWindow or Sim4Pi)."""
    from .sim4pi import is_fourpi, load_args, Sim4Pi
    if is_fourpi(cfg['live']) and cfg.get('rn_maps'):
        a = json.loads(json.dumps(load_args(cfg['live'])))
        a.setdefault('sim', {})['rn_maps'] = list(cfg['rn_maps']) if isinstance(cfg['rn_maps'], (list, tuple)) else [cfg['rn_maps']]
        if 'rn_map_prob' in cfg:
            a.setdefault('sample', {})['rn_map_prob'] = float(cfg['rn_map_prob'])
        return Sim4Pi(a, seed, batch, size=cfg['size'], halo=cfg['halo'],
                      label_min=cfg['label_min'], photon_label=cfg['photon_label'])
    return scene_source(cfg['live'], seed, batch, size=cfg['size'], halo=cfg['halo'],
                        label_min=cfg['label_min'], photon_label=cfg['photon_label'])


def prefetch_source(cfg, seed, batch, steps, start=0):
    """Prefetch worker generator yielding (frames_or_pair, targets) for SIM/4Pi or plain SMLM."""
    if cfg.get('scene') == 'plain':
        from simcode.plain.simulate import PlainSMLMStream, plain_packet
        stream = PlainSMLMStream(cfg['live'], seed, batch, size=cfg['size'], halo=cfg['halo'])
        torch.manual_seed(seed + 1000 * start)
        for q in stream.packets(len(steps), seed=seed + 1000 * start):
            yield packet_to_batch(plain_packet(q, cfg['label_min']), cfg['label_min'], 'cuda')
    else:
        use_rn = bool(cfg.get('model', {}).get('use_rn', False))
        S = make_sim(cfg, seed, batch)
        for sc in prefetch.step_scenes(S, steps, mix=cfg['mix_presets']):
            yield S.make(sc, return_rn=use_rn)


def build(cfg, dev='cuda'):
    if cfg.get('stage', 'base') != 'base':
        raise ValueError(f"stage {cfg['stage']!r}: only 'base' detection networks are supported")
    return DetectorNet(**cfg['model']).to(dev)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--steps', type=int, help='override (smoke runs)')
    ap.add_argument('--out', type=Path, help='override')
    a = ap.parse_args(argv)
    cfg = dict(seed=20261124, batch=16, size=40, halo=0, lr=1e-4, weight_decay=1e-3, warmup=512, decay_every=40000, decay_gamma=0.5,
               count_loss_weight=0.01, gmm_components=0, val_batches=16, save_every=10000, ckpt_every=None, log_every=1000, model={},
               resume=True, stage='base', scene='sim', init=None, tb_image_every=5000, tb_crlb_every=10000, label_min=None,
               photon_label='model', mix_presets=1, prefetch_workers=0)
    cfg.update(json.loads(a.config.read_text()))
    if a.steps: cfg['steps'] = a.steps
    if a.out: cfg['out'] = str(a.out)
    plain = cfg.get('scene') == 'plain'
    if plain and cfg['label_min'] is None:
        cfg['label_min'] = 100.

    ctx = ddp.Context().init()
    from simcode.util.proctitle import set_title
    if cfg.get('title'):
        role, *rest = cfg['title'].split(' ', 1)
        tag = rest[0] if rest else ''
    else:
        role = 'det-plain' if plain else 'det-train'
        tag = run_tag(cfg['out'])
    rank_tag = f'{tag} r{ctx.rank}'.strip() if ctx.on else tag
    set_title(role, rank_tag)
    os.environ['SIMCODE_PROCTITLE'] = rank_tag

    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    seed = ctx.seed(cfg['seed'])
    if plain:
        from simcode.plain.simulate import PlainSMLMStream, plain_packet
        live = PlainSMLMStream(cfg['live'], seed, ctx.batch(cfg), size=cfg['size'], halo=cfg['halo'])
        S = Sv = None
        if ctx.main:
            valid = PlainSMLMStream(cfg['live'], cfg['seed'] + 7, cfg['batch'], size=cfg['size'], halo=cfg['halo'])
            vb = [packet_to_batch(plain_packet(v, cfg['label_min']), cfg['label_min'], dev)
                  for v in valid.packets(cfg['val_batches'], seed=valid.generator_seed)]
            vl = None
    else:
        S = make_sim(cfg, seed, ctx.batch(cfg))
        if 'window' not in cfg['model']:
            cfg['model'] = dict(cfg['model'], window=getattr(S, 'n_planes', S.T))
        if ctx.main:
            Sv = make_sim(cfg, cfg['seed'] + 7, cfg['batch'])
            use_rn = bool(cfg.get('model', {}).get('use_rn', False))
            vsc = list(Sv.scenes(cfg['val_batches'], seed=Sv.seed))
            vb = [Sv.make(sc, return_rn=use_rn) for sc in vsc]
            vl = [Sv.labels(sc) for sc in vsc]
            del vsc

    with torch.random.fork_rng():
        torch.manual_seed(cfg['seed'] + 1)
        net = build(cfg, dev)
    if cfg['init'] and not (cfg['resume'] and (out / 'last.ckpt').exists()):
        sd = torch.load(cfg['init'], map_location=dev)
        net.load_state_dict(sd.get('net', sd))
    start = 0
    ck = out / 'last.ckpt'
    s = torch.load(ck, map_location=dev) if cfg['resume'] and ck.exists() else None
    if s is not None:
        net.load_state_dict(s['net'])
    dnet = net
    if ctx.on:
        net, dnet = ddp.wrap_detection(net, ctx, cfg.get('ddp_find_unused', False))
    loss_fn = net.create_loss(count_loss_weight=cfg['count_loss_weight'], gmm_components=cfg['gmm_components']).to(dev)
    from lion_pytorch import Lion
    groups = [dict(params=[p for p in net.parameters() if p.requires_grad], lr_scale=1.)]
    opt = Lion(groups, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    if s is not None:
        opt.load_state_dict(s['opt']); start = s['step']
        if ctx.main: print('resumed at step', start, flush=True)
    del s
    if plain:
        torch.manual_seed(seed + 1000 * start)

    tb = None
    if ctx.main:
        (out / 'config.resolved.json').write_text(json.dumps(dict(cfg, torch_backend=torch_backend(),
                                                                  **({'ddp': ctx.info(cfg)} if ctx.on else {})), indent=1))
        if not plain:
            tb = TB(out, start, n_base=5, n_int=0, calib=cfg.get('calib'), labs=vl, model=net)

    sup = (lambda t: t) if plain else S.supervised_grid
    sup_v = (lambda t: t) if plain else Sv.supervised_grid if ctx.main else (lambda t: t)
    call = lambda m, f: m(*f) if isinstance(f, tuple) else m(f)

    def validate(step=None, images=False, crlb_ratio=False):
        net.eval()
        with torch.no_grad():
            outs = [sup_v(call(net, f)) for f, _ in vb]
            v = float(np.mean([float(loss_fn(o, t)) for o, (_, t) in zip(outs, vb)]))
            ic = {}
            if step is not None and tb is not None:
                m = tb.validation(step, v, outs, vl, crlb_ratio)
                ic = {k: x for k, x in m.items() if k not in ('matched', 'estimates', 'gt')}
                if images:
                    tb.images(step, vb[0][0][0] if isinstance(vb[0][0], tuple) else vb[0][0], outs[0], vl[0])
        net.train()
        return (v, ic) if step is not None else v

    log = open(out / 'train.log', 'a') if ctx.main else None
    def emit(d):
        s_ = json.dumps(d); print(s_, flush=True); log.write(s_ + '\n'); log.flush()

    net.train()
    if plain:
        stream = prefetch.Stream(
            cfg, functools.partial(prefetch_source, cfg, seed, ctx.batch(cfg), start=start), start, cfg['steps'],
            ((step, packet_to_batch(packet(q, cfg['label_min']), cfg['label_min'], dev))
             for step, q in enumerate(live.packets(cfg['steps'] - start, seed=seed + 1000 * start), start)),
            sequential=True)
    else:
        use_rn = bool(cfg.get('model', {}).get('use_rn', False))
        stream = prefetch.Stream(
            cfg, functools.partial(prefetch_source, cfg, seed, ctx.batch(cfg)), start, cfg['steps'],
            ((step, S.make(sc, return_rn=use_rn)) for step, sc in
             enumerate(S.training_scenes(cfg['steps'] - start, start, mix=cfg['mix_presets']), start)))

    if ctx.main:
        emit(dict(step=start, validation_loss=validate(), params=sum(p.numel() for p in net.parameters()),
                  trainable=sum(p.numel() for p in net.parameters() if p.requires_grad), config=cfg))
    t0, run = time.time(), []
    for step, (f, t) in stream:
        for g in opt.param_groups:
            g['lr'] = lr_at(step, cfg) * g.get('lr_scale', 1.)
        loss = loss_fn(sup(call(dnet, f)), t)
        lv = ctx.mean_scalar(loss.detach()) if ctx.on else loss
        if not torch.isfinite(torch.as_tensor(lv)):
            raise ValueError(f'non-finite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run.append(float(lv.detach()) if torch.is_tensor(lv) else lv)
        if not ctx.main:
            continue
        if tb is not None and (step + 1) % 100 == 0:
            tb.train(step + 1, float(np.mean(run[-100:])), opt.param_groups[0]['lr'])
        if (step + 1) % cfg['log_every'] == 0:
            v, ic = validate(step + 1, (step + 1) % cfg['tb_image_every'] == 0, (step + 1) % cfg['tb_crlb_every'] == 0)
            emit(dict(step=step + 1, train_loss=float(np.mean(run)), validation_loss=v, lr=opt.param_groups[0]['lr'],
                      s_per_step=(time.time() - t0) / len(run), **stream.log(len(run)), **({'int_crlb': ic} if ic else {})))
            run, t0 = [], time.time()
        ckpt_every = int(cfg['ckpt_every'] or cfg['log_every'])
        if (step + 1) % ckpt_every == 0 or (step + 1) % cfg['save_every'] == 0 or step + 1 == cfg['steps']:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step + 1), ck.with_suffix('.tmp'))
            ck.with_suffix('.tmp').replace(ck)
        if (step + 1) % cfg['save_every'] == 0 or step + 1 == cfg['steps']:
            torch.save(net.state_dict(), out / f'detector.step{step + 1}.pt')
    stream.close()
    if ctx.main:
        torch.save(net.state_dict(), out / 'detector.pt')
        meta = dict(model=cfg['model'], stage='base', scene=cfg['scene'], steps=cfg['steps'],
                    units='x, y px (centre integer), z um, N / N_i photoelectrons (window sum / per frame), bg window sum',
                    photon_label=cfg['photon_label'])
        (out / 'detector.json').write_text(json.dumps(meta, indent=1))
    ctx.close()


if __name__ == '__main__':
    main()
