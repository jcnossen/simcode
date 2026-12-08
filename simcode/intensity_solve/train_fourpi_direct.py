"""Single-GPU / multi-GPU DDP trainer for the 100% WLS-free FourPiIntensityUNet on a frozen 4Pi DetectorNet.

Usage (single GPU):
  python -m simcode.intensity_solve.train_fourpi_direct --config RUN/run.json [--steps N --out DIR]

Usage (multi-GPU DDP, e.g. 2 x RTX 3090):
  torchrun --nproc_per_node=2 -m simcode.intensity_solve.train_fourpi_direct --config RUN/run.json [--steps N --out DIR]

Loss:
  block_nll(Y - Y*, Lb) / (T * C * K) + w_slope * 0.5 * ((sim_sl - 1)^2 + (ch_sl - 1)^2)
  where Y* = <W_can(p0), mu_star> is the exact single-spot canonical projection of the emitter's noiseless image.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from simcode.channels.front import nn_dist
from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector.sim4pi import Sim4Pi
from . import templates as PI
from . import fourpi as J4
from .fourpi_emitter_net import FourPiIntensityUNet, FourPi24IntensityUNet, build_fourpi_intensity_net, save_fourpi_intensity_net
from .train_loop import cosine_lr, ols_slope, run_intensity_training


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
        gi=gi,
        n_det=len(det['z']),
        n_gt=len(lab['x']),
    )


def _target_photons_3(Yc, B_t):
    """Per-(frame, channel) photons of the 3-component PSF model (inc, cr, ci): sum_{k<3} Y_k * sum_px B_k -> [m, T, C]."""
    s = B_t[..., :3, :].sum(-1)                                            # [m, T, C, 3]
    return (Yc[..., :3] * s).sum(-1)                                       # [m, T, C]


def _full24_nll(r, L):
    """Exact Gaussian NLL for r [m, M] under lower-triangular Cholesky L [m, M, M] -> nll [m], whitened z [m, M]."""
    z = PI.forward_subst(L, r)
    ld = torch.log(L.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12)).sum(-1)
    return 0.5 * z.pow(2).sum(-1) + ld, z


def _slope_terms(nh, ns, w_slope):
    """SIM modulation slope (across frames) and 4Pi channel-ratio slope (across channels) for [m, T, C] photons."""
    wt = ns.sum((1, 2))
    we = nh.sum((1, 2))
    ok = (wt > 150.0) & (we > 0.1 * wt)
    sim_sl = nh.new_tensor(1.0)
    ch_sl = nh.new_tensor(1.0)
    loss_sl = nh.new_zeros(())
    if ok.sum() > 8:
        fe_t = nh[ok].sum(2) / we[ok, None].clamp(min=1e-6)
        ft_t = ns[ok].sum(2) / wt[ok, None].clamp(min=1e-6)
        sim_sl = ols_slope(fe_t.reshape(-1), ft_t.reshape(-1))
        den = ns[ok].sum(2, keepdim=True).clamp(min=1e-3)
        ce = (nh[ok] - nh[ok].mean(2, keepdim=True)) / den
        ct = (ns[ok] - ns[ok].mean(2, keepdim=True)) / den
        tok = (ns[ok].sum(2) > 0.05 * wt[ok, None])[..., None].expand_as(ct)
        if tok.sum() > 16:
            ch_sl = ols_slope(ce[tok], ct[tok])
        if w_slope > 0.0:
            loss_sl = 0.5 * ((sim_sl - 1.0).square() + (ch_sl - 1.0).square())
    return loss_sl, sim_sl, ch_sl


def fourpi_24_loss(ro, v, ang, w_slope=5.0):
    """Full 24x24 Gaussian NLL + SIM/channel slope anchor for FourPi24IntensityUNet."""
    I = ro['I']                                                            # [m, T, C]
    L = ro['L']                                                            # [m, T*C, T*C]
    m = I.shape[0]
    if m < 2:
        return I.sum() * 0.0, dict(nll=0.0, sim_sl=1.0, ch_sl=1.0, zstd=1.0)
    T, C = I.shape[1:]
    w0_ang = ro['w0_ang']                                                  # [m, nA, C, Q]
    ang_idx = [0 if w0_ang.shape[1] == 1 else a for a in ang]
    w0_t = w0_ang[:, ang_idx]
    Q = w0_t.shape[-1]
    Istar = (w0_t * v['mu_star'].reshape(m, T, C, Q)).sum(-1)              # [m, T, C]

    nll, z = _full24_nll((I - Istar).reshape(m, T * C), L)
    loss_nll = (nll / (T * C)).mean()
    loss_sl, sim_sl, ch_sl = _slope_terms(I, Istar.detach(), w_slope)
    return loss_nll + w_slope * loss_sl, dict(
        nll=float(loss_nll.detach()),
        sim_sl=float(sim_sl.detach()),
        ch_sl=float(ch_sl.detach()),
        zstd=float(z.detach().std()),
    )


def fourpi_direct_loss(ro, v, ang, w_slope=5.0):
    if 'w0_ang' in ro:
        return fourpi_24_loss(ro, v, ang, w_slope=w_slope)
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
    loss_sl, sim_sl, ch_sl = _slope_terms(nh, ns, w_slope)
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
        is_24 = ('w0_ang' in ro)
        if is_24:
            I, L = ro['I'], ro['L']
            m, T, C = I.shape
            w0_ang = ro['w0_ang']
            ang_idx = [0 if w0_ang.shape[1] == 1 else a for a in ang]
            w0_t = w0_ang[:, ang_idx]
            Istar = (w0_t * v['mu_star'].reshape(m, T, C, w0_t.shape[-1])).sum(-1)
            nll_e, z = _full24_nll((I - Istar).reshape(m, T * C), L)
            nll_e = (nll_e / (T * C)).cpu().numpy()
            sq_np = ((I - Istar) ** 2).cpu().numpy()
            nh_all, ns_all = I, Istar
        else:
            Y, Lb = ro['Y'], ro['Lb']
            m, T, C, K = Y.shape
            W_ang, B_ang = ro['W_ang'], ro['B_ang']
            ang_idx = [0 if W_ang.shape[1] == 1 else a for a in ang]
            W_t, B_t = W_ang[:, ang_idx], B_ang[:, ang_idx]
            Q = W_t.shape[-1]
            Ystar = (W_t * v['mu_star'].reshape(m, T, C, 1, Q)).sum(-1)
            nll_e, z = J4.block_nll(Y - Ystar, Lb)
            nll_e = (nll_e / (T * C * K)).cpu().numpy()
            sq_np = ((Y[..., 0] - Ystar[..., 0]) ** 2).cpu().numpy()
            nh_all = _target_photons_3(Y, B_t)
            ns_all = _target_photons_3(Ystar, B_t)
        z_np = z.cpu().numpy()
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

        if is_iso.sum() > 8:
            iso_t = torch.as_tensor(is_iso, device=nh_all.device)
            _, s_iso, c_iso = _slope_terms(nh_all[iso_t], ns_all[iso_t], 0.0)
            sim_iso.append(float(s_iso)); ch_iso.append(float(c_iso))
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


class FourPiIntensityTask:
    """Task adapter wiring WLS-free FourPiIntensityUNet into run_intensity_training()."""
    weight_stem = 'fourpi_int'
    use_tensorboard = False

    def __init__(self):
        self.A = None
        self.cal = None
        self.luts = None
        self.coh = 1.0
        self.vread = 1.35

    def setup(self, cfg, di):
        dev = di['dev']
        self.A, _ = load_base(cfg['base'], dev)
        self.cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
        live_d = json.loads(Path(cfg['live']).read_text())
        psf = cfg.get('psf') or live_d['psf']
        psf1 = cfg.get('psf_angle1') or live_d.get('psf_angle1')
        self.luts = [J4.lut_of(psf, live_d.get('work'), dev=dev)]
        if psf1:
            self.luts.append(J4.lut_of(psf1, live_d.get('work'), dev=dev))
        for lut in self.luts:
            if hasattr(lut, 'spline') and hasattr(lut.spline, 'backend'):
                lut.spline.backend = 'sep'
        self.coh = float(cfg.get('coh', 1.0))
        self.vread = float(cfg.get('vread', 1.14 ** 2 + 0.2 ** 2))
        self.use_tensorboard = bool(cfg.get('tensorboard', False))

        arch = cfg.get('arch', 'fourpi_intensity_unet')
        model_kw = dict(cfg['model'])
        if arch in ('fourpi_24_unet', 'fourpi_3_unet'):
            model_kw.pop('K', None)
        raw_net = build_fourpi_intensity_net(arch, wls_free=True, **model_kw).to(dev)
        meta = dict(
            arch=raw_net.arch, wls_free=True, model=model_kw,
            base=cfg['base'], psf=psf, psf_angle1=psf1, coh=self.coh,
        )
        return raw_net, meta

    def build_val_data(self, cfg, di):
        dev = di['dev']
        vb = int(cfg.get('val_batch', cfg['batch']))
        S_val = Sim4Pi(
            cfg['live'], cfg['seed'] + 7, vb, size=cfg['size'], halo=cfg.get('halo', 0),
            device=dev, label_min=cfg['label_min'], photon_label=cfg['photon_label'], need_bg=False,
        )
        return [
            prepare_4pi_direct(S_val, self.A, sc, cfg, self.cal)
            for sc in S_val.scenes(cfg.get('val_batches', 10), seed=cfg['seed'] + 7)
        ]

    def train_stream(self, cfg, di, start_step, steps):
        dev = di['dev']
        S_tr = Sim4Pi(
            cfg['live'], int(cfg['seed']) + di['rank'] * 100003, cfg['batch'], size=cfg['size'],
            halo=cfg.get('halo', 0), device=dev, label_min=cfg['label_min'], photon_label=cfg['photon_label'],
            need_bg=False,
        )
        for s_idx, sc in enumerate(S_tr.training_scenes(steps - start_step, start=start_step), start=start_step):
            yield s_idx, prepare_4pi_direct(S_tr, self.A, sc, cfg, self.cal)

    def step_loss(self, net, raw_net, v, cfg):
        if len(v['det']['b']) < 2:
            return sum(p.sum() * 0.0 for p in raw_net.parameters()), dict(nll=0.0, sim_sl=1.0, ch_sl=1.0, zstd=1.0)
        ro = net(v['img'], v['det'], v['p_map'], self.luts, cand=v['cand'], coh=self.coh, ang=raw_net.ang, vread=self.vread)
        return fourpi_direct_loss(ro, v, raw_net.ang, w_slope=float(cfg.get('w_slope', 5.0)))

    def evaluate(self, net, val_data):
        return evaluate(net, self.luts, val_data, coh=self.coh, vread=self.vread)

    def save_weights(self, path, net, meta):
        save_fourpi_intensity_net(path, net, meta)

    def format_init(self, ev0):
        return (
            f'step 0 (init): nll={ev0["val_nll"]:.3f} (iso={ev0["val_nll_iso"]:.3f} crd={ev0["val_nll_crd"]:.3f}) '
            f'rmse={ev0["rmse_inc"]:.1f} (iso={ev0["rmse_iso"]:.1f} crd={ev0["rmse_crd"]:.1f}) '
            f'zstd={ev0["zstd"]:.3f} (iso={ev0["zstd_iso"]:.3f}) '
            f'sim_sl={ev0["sim_sl"]:.3f} (iso={ev0["sim_sl_iso"]:.3f}) ch_sl={ev0["ch_sl"]:.3f} (iso={ev0["ch_sl_iso"]:.3f})'
        )

    def format_eval(self, step, dt, lr, tr_nll, ev_best, ev_raw, ev_ema):
        return (
            f'step {step:6d} ({dt:.3f}s) lr={lr:.1e} tr={tr_nll:.3f} '
            f'val={ev_best["val_nll"]:.3f} (raw={ev_raw["val_nll"]:.3f} ema={ev_ema["val_nll"]:.3f}) '
            f'iso={ev_best["val_nll_iso"]:.3f} crd={ev_best["val_nll_crd"]:.3f} '
            f'rmse={ev_best["rmse_inc"]:.1f} (iso={ev_best["rmse_iso"]:.1f} crd={ev_best["rmse_crd"]:.1f}) '
            f'zstd={ev_best["zstd"]:.3f} sim={ev_best["sim_sl"]:.3f} ch={ev_best["ch_sl"]:.3f}'
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train WLS-free FourPiIntensityUNet (single-GPU or multi-GPU DDP)')
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--batch', type=int)
    ap.add_argument('--out')
    ap.add_argument('--resume', type=int)
    a = ap.parse_args(argv)

    cfg = dict(
        seed=20261203, batch=16, val_batch=16, size=64, halo=0, label_min=150.0, photon_label='detected',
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
    if a.batch is not None:
        cfg['batch'] = a.batch
    if a.out is not None:
        cfg['out'] = a.out
    if a.resume is not None:
        cfg['resume'] = bool(a.resume)
    cfg.setdefault('title', None)

    run_intensity_training(FourPiIntensityTask(), cfg)


if __name__ == '__main__':
    main()
