"""3-GPU DDP / single-GPU trainer for the 100% WLS-free FourPiIntensityUNet on top of a frozen 4Pi DetectorNet.

Usage (single GPU):
  python -m simcode.intensity_solve.train_fourpi_direct --config RUN/run.json [--steps N --out DIR]

Usage (multi-GPU DDP, e.g. 3 x RTX 3090):
  torchrun --nproc_per_node=3 -m simcode.intensity_solve.train_fourpi_direct --config RUN/run.json [--steps N --out DIR]

Loss:
  block_nll(Y - Y*, Lb) / (T * C * K) + w_slope * 0.5 * ((sim_sl - 1)^2 + (ch_sl - 1)^2)
  where Y* = <W_can(p0), mu_star> is the exact single-spot canonical projection of the emitter's noiseless image.

Features:
  - Cosine LR schedule with linear warmup + EMA model weights (evaluated & saved alongside raw weights).
  - Separate isolated (nn > 6 px) vs crowded (nn <= 6 px) validation metrics at every eval step.
  - Step-0 baseline validation verifies exact parity with canonical single-spot readout (sim_sl ~ 1.0, ch_sl ~ 1.0).
"""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from simcode.channels.front import nn_dist
from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector.sim4pi import Sim4Pi
from simcode.detector.train import run_tag, torch_backend
from . import templates as PI
from . import fourpi as J4
from .fourpi_emitter_net import FourPiIntensityUNet, save_fourpi_intensity_net


def cosine_lr(step, cfg):
    steps = int(cfg['steps'])
    warmup = int(cfg.get('warmup', 500))
    lr_max = float(cfg['lr'])
    lr_min = float(cfg.get('min_lr', lr_max * 0.05))
    if warmup > 0 and step < warmup:
        return lr_max * float(step + 1) / float(warmup)
    prog = min(max((step - warmup) / max(steps - warmup, 1), 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def prepare_4pi_direct(S, A, sc, cfg, calibration):
    lab = S.labels(sc)
    with torch.no_grad():
        out = A(sc['frames'].float())
    r = PI.calibrated_rows(out, A, cfg['p_nb'], calibration)
    b = r['b'].long()
    x, y = r['x'].float(), r['y'].float()
    H, W = sc['img'].shape[-2:]
    cx = torch.round(x).long().clamp(0, W - 1)
    cy = torch.round(y).long().clamp(0, H - 1)
    _, ctr, doff = S.native_centres(sc, b, cx, cy)
    det = dict(
        b=b, x=x, y=y, dxy=torch.stack([x - cx.float(), y - cy.float()], 1),
        z=r['z'].float(), ctr=ctr, doff=doff,
        p=r['p'].float(), N=r['N'].float(), sx=r['sx'].float(), sy=r['sy'].float(), sz=r['sz'].float(),
    )
    dd = nn_dist(b, cx, cy)
    ie, ig = PI.match_rows(r, lab)
    dev = det['z'].device
    ie = torch.as_tensor(ie, device=dev, dtype=torch.long)
    ig = torch.as_tensor(ig, device=dev, dtype=torch.long)
    keep = det['p'][ie] >= cfg['p_joint']
    ie, ig = ie[keep], ig[keep]
    gi = lab['gi'][ig].long()
    mu_star = S.own_images(sc, gi, det['ctr'][ie])
    det_t = {k: v[ie] for k, v in det.items()}
    return dict(
        img=sc['img'].float(),
        p_map=out[:, 0, 0].float(),
        det=det_t,
        cand=det,
        mu_star=mu_star,
        nn=dd[ie],
        n_det=len(det['z']),
        n_gt=len(lab['x']),
    )


def _ols_slope(est, tgt):
    tc = tgt - tgt.mean()
    ec = est - est.mean()
    return (tc * ec).sum() / tc.square().sum().clamp(min=1e-6)


def _target_photons_3(Yc, B_t):
    """Per-(frame, channel) photons of the 3-component PSF model (inc, cr, ci): sum_{k<3} Y_k * sum_px B_k -> [m, T, C]."""
    s = B_t[..., :3, :].sum(-1)                                            # [m, T, C, 3]
    return (Yc[..., :3] * s).sum(-1)                                       # [m, T, C]


def fourpi_direct_loss(ro, v, ang, w_slope=5.0):
    Y = ro['Y']                                                            # [m, T, C, K]
    Lb = ro['Lb']                                                          # [m, T, C, K, K]
    m = Y.shape[0]
    if m < 2:
        return Y.sum() * 0.0, dict(nll=0.0, sim_sl=1.0, ch_sl=1.0, zstd=1.0)
    T, C, K = Y.shape[1:]
    W_ang = ro['W_ang']                                                    # [m, nA, C, K, Q]
    B_ang = ro['B_ang']                                                    # [m, nA, C, K, Q]
    ang_idx = [0 if W_ang.shape[1] == 1 else a for a in ang]
    W_t = W_ang[:, ang_idx]
    B_t = B_ang[:, ang_idx]
    Q = W_t.shape[-1]
    Ystar = (W_t * v['mu_star'].reshape(m, T, C, 1, Q)).sum(-1)            # [m, T, C, K]

    nll, z = J4.block_nll(Y - Ystar, Lb)
    loss_nll = (nll / (T * C * K)).mean()

    nh = _target_photons_3(Y, B_t)                                         # [m, T, C]
    ns = _target_photons_3(Ystar, B_t).detach()                            # [m, T, C]
    wt = ns.sum((1, 2))
    we = nh.sum((1, 2))
    ok = (wt > 150.0) & (we > 0.1 * wt)
    sim_sl = Y.new_tensor(1.0)
    ch_sl = Y.new_tensor(1.0)
    loss_sl = Y.new_zeros(())
    if ok.sum() > 8:
        fe_t = nh[ok].sum(2) / we[ok, None].clamp(min=1e-6)
        ft_t = ns[ok].sum(2) / wt[ok, None].clamp(min=1e-6)
        sim_sl = _ols_slope(fe_t.reshape(-1), ft_t.reshape(-1))
        den = ns[ok].sum(2, keepdim=True).clamp(min=1e-3)
        ce = (nh[ok] - nh[ok].mean(2, keepdim=True)) / den
        ct = (ns[ok] - ns[ok].mean(2, keepdim=True)) / den
        tok = (ns[ok].sum(2) > 0.05 * wt[ok, None])[..., None].expand_as(ct)
        if tok.sum() > 16:
            ch_sl = _ols_slope(ce[tok], ct[tok])
        if w_slope > 0.0:
            loss_sl = 0.5 * ((sim_sl - 1.0).square() + (ch_sl - 1.0).square())
    return loss_nll + w_slope * loss_sl, dict(
        nll=float(loss_nll.detach()),
        sim_sl=float(sim_sl.detach()),
        ch_sl=float(ch_sl.detach()),
        zstd=float(z.detach().std()),
    )


@torch.no_grad()
def evaluate(net, luts, val_data, coh=1.0, vread=1.35):
    was_train = net.training
    net.eval()
    ang = net.ang
    all_nll, all_z, all_sq = [], [], []
    iso_nll, iso_z, iso_sq = [], [], []
    crd_nll, crd_z, crd_sq = [], [], []
    sim_all, ch_all, sim_iso, ch_iso = [], [], [], []
    for v in val_data:
        if len(v['det']['b']) < 2:
            continue
        ro = net(v['img'], v['det'], v['p_map'], luts, cand=v['cand'], coh=coh, ang=ang, vread=vread)
        Y, Lb = ro['Y'], ro['Lb']
        m, T, C, K = Y.shape
        W_ang, B_ang = ro['W_ang'], ro['B_ang']
        ang_idx = [0 if W_ang.shape[1] == 1 else a for a in ang]
        W_t, B_t = W_ang[:, ang_idx], B_ang[:, ang_idx]
        Q = W_t.shape[-1]
        Ystar = (W_t * v['mu_star'].reshape(m, T, C, 1, Q)).sum(-1)
        nll_e, z = J4.block_nll(Y - Ystar, Lb)
        nll_e = (nll_e / (T * C * K)).cpu().numpy()
        z_np = z.cpu().numpy()
        sq_np = ((Y[..., 0] - Ystar[..., 0]) ** 2).cpu().numpy()
        nn_np = v['nn'].cpu().numpy()
        is_iso = nn_np > 6.0
        is_crd = ~is_iso

        all_nll.append(nll_e); all_z.append(z_np.ravel()); all_sq.append(sq_np.ravel())
        if is_iso.any():
            iso_nll.append(nll_e[is_iso]); iso_z.append(z_np[is_iso].ravel()); iso_sq.append(sq_np[is_iso].ravel())
        if is_crd.any():
            crd_nll.append(nll_e[is_crd]); crd_z.append(z_np[is_crd].ravel()); crd_sq.append(sq_np[is_crd].ravel())

        _, info = fourpi_direct_loss(ro, v, ang, w_slope=0.0)
        sim_all.append(info['sim_sl']); ch_all.append(info['ch_sl'])

        # Isolated-only slope check
        if is_iso.sum() > 8:
            iso_t = torch.as_tensor(is_iso, device=Y.device)
            nh = _target_photons_3(Y[iso_t], B_t[iso_t])
            ns = _target_photons_3(Ystar[iso_t], B_t[iso_t])
            wt = ns.sum((1, 2)); we = nh.sum((1, 2))
            ok = (wt > 150.0) & (we > 0.1 * wt)
            if ok.sum() > 8:
                fe_t = nh[ok].sum(2) / we[ok, None].clamp(min=1e-6)
                ft_t = ns[ok].sum(2) / wt[ok, None].clamp(min=1e-6)
                sim_iso.append(float(_ols_slope(fe_t.reshape(-1), ft_t.reshape(-1))))
                den = ns[ok].sum(2, keepdim=True).clamp(min=1e-3)
                ce = (nh[ok] - nh[ok].mean(2, keepdim=True)) / den
                ct = (ns[ok] - ns[ok].mean(2, keepdim=True)) / den
                tok = (ns[ok].sum(2) > 0.05 * wt[ok, None])[..., None].expand_as(ct)
                if tok.sum() > 16:
                    ch_iso.append(float(_ols_slope(ce[tok], ct[tok])))
    if was_train:
        net.train()
    return dict(
        val_nll=float(np.concatenate(all_nll).mean()) if all_nll else float('nan'),
        val_nll_iso=float(np.concatenate(iso_nll).mean()) if iso_nll else float('nan'),
        val_nll_crd=float(np.concatenate(crd_nll).mean()) if crd_nll else float('nan'),
        zstd=float(np.std(np.concatenate(all_z))) if all_z else float('nan'),
        zstd_iso=float(np.std(np.concatenate(iso_z))) if iso_z else float('nan'),
        zstd_crd=float(np.std(np.concatenate(crd_z))) if crd_z else float('nan'),
        rmse_inc=float(np.sqrt(np.mean(np.concatenate(all_sq)))) if all_sq else float('nan'),
        rmse_iso=float(np.sqrt(np.mean(np.concatenate(iso_sq)))) if iso_sq else float('nan'),
        rmse_crd=float(np.sqrt(np.mean(np.concatenate(crd_sq)))) if crd_sq else float('nan'),
        sim_sl=float(np.mean(sim_all)) if sim_all else float('nan'),
        ch_sl=float(np.mean(ch_all)) if ch_all else float('nan'),
        sim_sl_iso=float(np.mean(sim_iso)) if sim_iso else float('nan'),
        ch_sl_iso=float(np.mean(ch_iso)) if ch_iso else float('nan'),
    )


@torch.no_grad()
def _ema_update(ema_net, raw_net, decay):
    for p_e, p_r in zip(ema_net.parameters(), raw_net.parameters()):
        p_e.mul_(decay).add_(p_r, alpha=1.0 - decay)
    for b_e, b_r in zip(ema_net.buffers(), raw_net.buffers()):
        b_e.copy_(b_r)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train WLS-free FourPiIntensityUNet (single-GPU or multi-GPU DDP)')
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--out')
    a = ap.parse_args(argv)

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    dev = f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu'
    is_main = (rank == 0)

    cfg = dict(
        seed=20261203, batch=16, size=64, halo=0, label_min=150.0, photon_label='detected',
        p_nb=0.3, p_joint=0.5, coh=1.0, vread=1.14 ** 2 + 0.2 ** 2,
        steps=20000, lr=3e-4, min_lr=1.5e-5, weight_decay=1e-4, warmup=500,
        grad_clip=2.0, w_slope=5.0, ema_decay=0.995,
        val_batches=10, log_every=500, save_every=2500, resume=True,
        model=dict(T=6, C=4, K=7, P=15, ch=64, bf16=True),
    )
    user_cfg = json.loads(Path(a.config).read_text())
    if 'model' in user_cfg:
        cfg['model'] = dict(cfg['model'], **user_cfg['model'])
        user_cfg = {k: v for k, v in user_cfg.items() if k != 'model'}
    cfg.update(user_cfg)
    if a.steps is not None:
        cfg['steps'] = a.steps
    if a.out is not None:
        cfg['out'] = a.out

    out = Path(cfg['out'])
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        from simcode.util.proctitle import set_title
        title = cfg.get('title') or f'4pi-direct {run_tag(cfg["out"])}'
        role, *rest = title.split(' ', 1)
        tag = rest[0] if rest else ''
        set_title(role, tag)
        os.environ['SIMCODE_PROCTITLE'] = tag

    torch_backend()
    torch.manual_seed(int(cfg['seed']) + rank * 100003)

    A, _ = load_base(cfg['base'], dev)
    cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    live_d = json.loads(Path(cfg['live']).read_text())
    psf = cfg.get('psf') or live_d['psf']
    psf1 = cfg.get('psf_angle1') or live_d.get('psf_angle1')
    luts = [J4.lut_of(psf, live_d.get('work'), dev=dev)]
    if psf1:
        luts.append(J4.lut_of(psf1, live_d.get('work'), dev=dev))
    coh = float(cfg.get('coh', 1.0))
    vread = float(cfg.get('vread', 1.14 ** 2 + 0.2 ** 2))

    raw_net = FourPiIntensityUNet(**cfg['model']).to(dev)
    ema_net = copy.deepcopy(raw_net).eval() if is_main else None
    if is_main:
        (out / 'config.resolved.json').write_text(json.dumps(dict(cfg, world_size=world_size), indent=1))
        print(f'[fourpi_intensity_unet WLS-free] world_size={world_size} params={sum(p.numel() for p in raw_net.parameters()):,} '
              f'model={cfg["model"]} eff_batch={cfg["batch"] * world_size}', flush=True)

    opt = torch.optim.AdamW(raw_net.parameters(), lr=cfg['lr'], weight_decay=cfg.get('weight_decay', 1e-4))
    start_step = 0
    best_val = float('inf')
    ckpt_path = out / 'last.ckpt'
    if cfg.get('resume', True) and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        raw_net.load_state_dict(ck['model'])
        if is_main and ema_net is not None and 'ema' in ck:
            ema_net.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        start_step = int(ck['step'])
        best_val = float(ck.get('best_val', float('inf')))
        if is_main:
            print(f'Resumed from {ckpt_path} at step {start_step} (best_val={best_val:.4f})', flush=True)

    net = DDP(raw_net, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_net

    val_data = None
    meta = dict(arch=raw_net.arch, wls_free=True, model=cfg['model'], base=cfg['base'], psf=psf, psf_angle1=psf1, coh=coh)
    log_fp = open(out / 'train.log', 'a') if is_main else None

    if is_main:
        S_val = Sim4Pi(cfg['live'], cfg['seed'] + 7, cfg['batch'], size=cfg['size'], halo=cfg.get('halo', 0),
                       device=dev, label_min=cfg['label_min'], photon_label=cfg['photon_label'])
        val_data = [prepare_4pi_direct(S_val, A, sc, cfg, cal)
                    for sc in S_val.scenes(cfg.get('val_batches', 10), seed=cfg['seed'] + 7)]
        if start_step == 0:
            ev0 = evaluate(raw_net, luts, val_data, coh=coh, vread=vread)
            best_val = ev0['val_nll']
            save_fourpi_intensity_net(out / 'fourpi_int_best.pt', raw_net, dict(meta, step=0, val=ev0))
            log_fp.write(json.dumps(dict(step=0, **ev0)) + '\n')
            log_fp.flush()
            print(f'step 0 (init): nll={ev0["val_nll"]:.3f} (iso={ev0["val_nll_iso"]:.3f} crd={ev0["val_nll_crd"]:.3f}) '
                  f'rmse={ev0["rmse_inc"]:.1f} (iso={ev0["rmse_iso"]:.1f} crd={ev0["rmse_crd"]:.1f}) '
                  f'zstd={ev0["zstd"]:.3f} (iso={ev0["zstd_iso"]:.3f}) '
                  f'sim_sl={ev0["sim_sl"]:.3f} (iso={ev0["sim_sl_iso"]:.3f}) ch_sl={ev0["ch_sl"]:.3f} (iso={ev0["ch_sl_iso"]:.3f})',
                  flush=True)
    if is_ddp:
        dist.barrier()

    steps = int(cfg['steps'])
    log_every = int(cfg.get('log_every', 500))
    save_every = int(cfg.get('save_every', 2500))
    ckpt_every = int(cfg.get('ckpt_every', log_every))
    grad_clip = float(cfg.get('grad_clip', 2.0))
    w_slope = float(cfg.get('w_slope', 5.0))
    ema_decay = float(cfg.get('ema_decay', 0.995))

    S_tr = Sim4Pi(cfg['live'], int(cfg['seed']) + rank * 100003, cfg['batch'], size=cfg['size'],
                  halo=cfg.get('halo', 0), device=dev, label_min=cfg['label_min'], photon_label=cfg['photon_label'])

    net.train()
    tr_nlls = []
    t_log = time.time()

    try:
        for s_idx, sc in enumerate(S_tr.training_scenes(steps - start_step, start=start_step), start=start_step):
            idx = s_idx + 1
            lr = cosine_lr(s_idx, cfg)
            for pg in opt.param_groups:
                pg['lr'] = lr
            v = prepare_4pi_direct(S_tr, A, sc, cfg, cal)
            opt.zero_grad(set_to_none=True)
            if len(v['det']['b']) < 2:
                loss = sum(p.sum() * 0.0 for p in raw_net.parameters())
                info = dict(nll=0.0, sim_sl=1.0, ch_sl=1.0, zstd=1.0)
            else:
                ro = net(v['img'], v['det'], v['p_map'], luts, cand=v['cand'], coh=coh, ang=raw_net.ang, vread=vread)
                loss, info = fourpi_direct_loss(ro, v, raw_net.ang, w_slope=w_slope)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(raw_net.parameters(), grad_clip)
            opt.step()
            if is_main and ema_net is not None:
                # Warmup EMA decay early so EMA tracks initial rapid progress
                d_eff = min(ema_decay, (1.0 + idx) / (10.0 + idx))
                _ema_update(ema_net, raw_net, d_eff)
            tr_nlls.append(info['nll'])

            if idx % log_every == 0 or idx == steps:
                if is_main:
                    dt = (time.time() - t_log) / max(len(tr_nlls), 1)
                    ev_raw = evaluate(raw_net, luts, val_data, coh=coh, vread=vread)
                    ev_ema = evaluate(ema_net, luts, val_data, coh=coh, vread=vread)
                    use_ema = ev_ema['val_nll'] <= ev_raw['val_nll']
                    ev_best = ev_ema if use_ema else ev_raw
                    rec = dict(step=idx, train_nll=float(np.mean(tr_nlls)), lr=lr, s_per_step=dt,
                               raw_val_nll=ev_raw['val_nll'], ema_val_nll=ev_ema['val_nll'],
                               best_src='ema' if use_ema else 'raw', **ev_best)
                    log_fp.write(json.dumps(rec) + '\n')
                    log_fp.flush()
                    print(
                        f'step {idx:6d} ({dt:.3f}s) lr={lr:.1e} tr={rec["train_nll"]:.3f} '
                        f'val={ev_best["val_nll"]:.3f} (raw={ev_raw["val_nll"]:.3f} ema={ev_ema["val_nll"]:.3f}) '
                        f'iso={ev_best["val_nll_iso"]:.3f} crd={ev_best["val_nll_crd"]:.3f} '
                        f'rmse={ev_best["rmse_inc"]:.1f} (iso={ev_best["rmse_iso"]:.1f} crd={ev_best["rmse_crd"]:.1f}) '
                        f'zstd={ev_best["zstd"]:.3f} sim={ev_best["sim_sl"]:.3f} ch={ev_best["ch_sl"]:.3f}',
                        flush=True,
                    )
                    if ev_best['val_nll'] < best_val:
                        best_val = ev_best['val_nll']
                        save_fourpi_intensity_net(out / 'fourpi_int_best.pt', ema_net if use_ema else raw_net,
                                                  dict(meta, step=idx, src='ema' if use_ema else 'raw', val=ev_best))
                    tr_nlls.clear()
                    t_log = time.time()
                if is_ddp:
                    dist.barrier()

            if is_main and (idx % ckpt_every == 0 or idx == steps):
                tmp = out / 'last.ckpt.tmp'
                torch.save(dict(step=idx, model=raw_net.state_dict(), ema=ema_net.state_dict(),
                                opt=opt.state_dict(), best_val=best_val, cfg=cfg), tmp)
                os.replace(tmp, ckpt_path)

            if is_main and (idx % save_every == 0 or idx == steps):
                save_fourpi_intensity_net(out / 'fourpi_int.pt', raw_net, dict(meta, step=idx))
                save_fourpi_intensity_net(out / 'fourpi_int_ema.pt', ema_net, dict(meta, step=idx, src='ema'))
    finally:
        if log_fp is not None:
            log_fp.close()
        if is_ddp:
            dist.destroy_process_group()
    if is_main:
        print(f'Training done -> {out / "fourpi_int_best.pt"} (best_val={best_val:.4f})', flush=True)


if __name__ == '__main__':
    main()
