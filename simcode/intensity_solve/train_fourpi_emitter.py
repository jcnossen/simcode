"""Single-GPU / DDP trainer for WLS-based 4Pi intensity networks (FourPiResidWLSNet and FourPiIntensityUNet_WLS)
on top of a frozen 4Pi DetectorNet + FourPiJointIntensitySolve.
(For the WLS-free FourPiIntensityUNet, see simcode.intensity_solve.train_fourpi_direct.)

Usage (single GPU or multi-GPU DDP via torchrun):
  python -m simcode.intensity_solve.train_fourpi_emitter --config RUN/run.json [--steps N --out DIR]

Loss: block_nll(Y - Y*, Lb) / (T * C * K) + w_slope * (SIM-frame fraction slope + 4Pi-channel fraction slope).
Step-0 baseline validation verifies exact parity with 0-parameter FourPiJointIntensitySolve.
"""
import argparse
import functools
import json
from pathlib import Path

import numpy as np
import torch

from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector.sim4pi import Sim4Pi
from simcode.detector import prefetch
from . import templates as PI
from . import fourpi as J4
from .fourpi_emitter_net import build_fourpi_intensity_net, save_fourpi_intensity_net
from .train_loop import ols_slope, run_intensity_training


def prepare_4pi(S, A, sc, cfg, calibration):
    lab = S.labels(sc)
    with torch.no_grad():
        out = A(sc['frames'].float())
    r = PI.calibrated_rows(out, A, cfg['p_nb'], calibration)
    b = r['b'].long()
    x, y = r['x'].float(), r['y'].float()
    cx, cy = torch.round(x).long(), torch.round(y).long()
    _, ctr, doff = S.native_centres(sc, b, cx, cy)
    det = dict(
        b=b, x=x, y=y, dxy=torch.stack([x - cx.float(), y - cy.float()], 1),
        z=r['z'].float(), ctr=ctr, doff=doff,
        p=r['p'].float(), N=r['N'].float(), sx=r['sx'].float(), sy=r['sy'].float(), sz=r['sz'].float(),
    )
    grids = S.native_grids(sc)
    b0 = J4.bg_start(A, out, grids, sc['img'].float(), stacked=(S.input == 'stacked'), mode=cfg.get('bg_start', 'auto'))
    ie, ig = PI.match_rows(r, lab)
    dev = det['z'].device
    ie = torch.as_tensor(ie, device=dev, dtype=torch.long)
    ig = torch.as_tensor(ig, device=dev, dtype=torch.long)
    keep = det['p'][ie] >= cfg['p_joint']
    ie, ig = ie[keep], ig[keep]
    gi = lab['gi'][ig].long()
    mu_star = S.own_images(sc, gi, det['ctr'][ie])
    return dict(img=sc['img'].float(), b0=b0, det=det, ie=ie, gi=gi, mu_star=mu_star, n_det=len(det['z']), n_gt=len(lab['x']))


def prefetch_source(cfg, seed, batch, steps):
    A, _ = load_base(cfg['base'], 'cuda')
    cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    S = Sim4Pi(cfg['live'], seed, batch, size=cfg['size'], halo=cfg.get('halo', 0),
               label_min=cfg['label_min'], photon_label=cfg['photon_label'])
    for sc in prefetch.step_scenes(S, steps):
        yield prepare_4pi(S, A, sc, cfg, cal)


def _target_photons(Yc, Bt):
    """Per-(frame, channel) photons of the target-basis model: sum_k Y_k * sum_px Bt_k -> [m, T, C]."""
    s = Bt.sum((-1, -2))                                                   # [m, Tg, C, Kt]
    return (Yc[..., :Bt.shape[3]] * s).sum(-1)


def fourpi_loss(ro, o_wls, v, w_slope=5.0):
    ie = v['ie']
    if len(ie) < 2:
        return ro['Y'].sum() * 0.0, dict(nll=0.0, sim_sl=1.0, ch_sl=1.0, zstd=1.0)
    Y = ro['Y'][ie]                                                        # [m, T, C, K]
    Lb = ro['Lb'][ie]                                                      # [m, T, C, K, K]
    W = o_wls['W'][ie]
    Bt = o_wls['Bt'][ie]                                                   # [m, Tg, C, Kt, P, P]
    Ystar = J4.project(W, v['mu_star'])                                    # [m, T, C, K]
    T, C, K = Y.shape[1:]
    nll, z = J4.block_nll(Y - Ystar, Lb)
    loss_nll = (nll / (T * C * K)).mean()

    nh = _target_photons(Y, Bt)                                            # [m, T, C]
    ns = _target_photons(Ystar, Bt).detach()                               # [m, T, C]
    wt = ns.sum((1, 2))
    we = nh.sum((1, 2))
    ok = (wt > 150.0) & (we > 0.1 * wt)
    sim_sl = Y.new_tensor(1.0)
    ch_sl = Y.new_tensor(1.0)
    loss_sl = Y.new_zeros(())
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
    return loss_nll + w_slope * loss_sl, dict(
        nll=float(loss_nll.detach()),
        sim_sl=float(sim_sl.detach()),
        ch_sl=float(ch_sl.detach()),
        zstd=float(z.detach().std()),
    )


@torch.no_grad()
def evaluate(net, J, val_data):
    was_train = net.training
    net.eval()
    nlls, zs, sim_sls, ch_sls, rmses = [], [], [], [], []
    for v in val_data:
        o_wls = J(v['img'], v['b0'], v['det'])
        ro = net(o_wls, v['det'])
        ie = v['ie']
        if len(ie) < 2:
            continue
        Y = ro['Y'][ie]
        Lb = ro['Lb'][ie]
        Ystar = J4.project(o_wls['W'][ie], v['mu_star'])
        T, C, K = Y.shape[1:]
        nll, z = J4.block_nll(Y - Ystar, Lb)
        nlls.append((nll / (T * C * K)).cpu().numpy())
        zs.append(z.cpu().numpy().ravel())
        rmses.append(((Y[..., 0] - Ystar[..., 0]) ** 2).cpu().numpy().ravel())
        _, info = fourpi_loss(ro, o_wls, v, w_slope=0.0)
        sim_sls.append(info['sim_sl'])
        ch_sls.append(info['ch_sl'])
    if was_train:
        net.train()
    return dict(
        val_nll=float(np.concatenate(nlls).mean()) if nlls else float('nan'),
        zstd=float(np.std(np.concatenate(zs))) if zs else float('nan'),
        rmse_inc=float(np.sqrt(np.mean(np.concatenate(rmses)))) if rmses else float('nan'),
        sim_sl=float(np.mean(sim_sls)) if sim_sls else float('nan'),
        ch_sl=float(np.mean(ch_sls)) if ch_sls else float('nan'),
    )


class FourPiWLSIntensityTask:
    """Task adapter wiring WLS-based 4Pi intensity networks into run_intensity_training()."""
    weight_stem = 'fourpi_int'
    use_tensorboard = False

    def __init__(self):
        self.A = None
        self.cal = None
        self.J = None

    def setup(self, cfg, di):
        dev = di['dev']
        arch = cfg['arch']
        self.A, _ = load_base(cfg['base'], dev)
        self.cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
        live_d = json.loads(Path(cfg['live']).read_text())
        psf = cfg.get('psf') or live_d['psf']
        psf1 = cfg.get('psf_angle1') or live_d.get('psf_angle1')

        self.J = J4.FourPiJointIntensitySolve(
            T=cfg['model'].get('T', 6),
            P=cfg['model'].get('P', 15),
            solve=cfg.get('solve', 'field'),
            residual_sigma=float(cfg.get('residual_sigma', 1.5)),
            lam_max=float(cfg.get('lam_max', 20.0)),
            huber_tau=float(cfg.get('huber_tau', 3.5)),
        ).to(dev).eval()
        self.J.lut = J4.lut_of(psf, live_d.get('work'), dev=dev)
        if hasattr(self.J.lut, 'spline') and hasattr(self.J.lut.spline, 'backend'):
            self.J.lut.spline.backend = 'sep'
        if psf1:
            lut1 = J4.lut_of(psf1, live_d.get('work'), dev=dev)
            if hasattr(lut1, 'spline') and hasattr(lut1.spline, 'backend'):
                lut1.spline.backend = 'sep'
            self.J.luts_angle = [self.J.lut, lut1]
        cfg['model'] = dict(cfg['model'], T=self.J.T, C=self.J.C, K=self.J.K, P=self.J.P)

        raw_net = build_fourpi_intensity_net(arch, wls_free=False, **cfg['model']).to(dev)
        meta = dict(arch=arch, model=cfg['model'], base=cfg['base'], psf=psf, psf_angle1=psf1)
        return raw_net, meta

    def build_val_data(self, cfg, di):
        dev = di['dev']
        S_val = Sim4Pi(cfg['live'], cfg['seed'] + 7, cfg['batch'], size=cfg['size'], halo=cfg.get('halo', 0),
                       device=dev, label_min=cfg['label_min'], photon_label=cfg['photon_label'])
        return [prepare_4pi(S_val, self.A, sc, cfg, self.cal)
                for sc in S_val.scenes(cfg.get('val_batches', 6), seed=cfg['seed'] + 7)]

    def train_stream(self, cfg, di, start_step, steps):
        dev = di['dev']
        rank_seed = int(cfg['seed']) + di['rank'] * 100003

        def _local():
            S_tr = Sim4Pi(cfg['live'], rank_seed, cfg['batch'], size=cfg['size'], halo=cfg.get('halo', 0),
                          device=dev, label_min=cfg['label_min'], photon_label=cfg['photon_label'])
            for s_idx, sc in enumerate(S_tr.training_scenes(steps - start_step, start=start_step), start=start_step):
                yield s_idx, prepare_4pi(S_tr, self.A, sc, cfg, self.cal)

        if di['is_ddp']:
            return _local()
        src = functools.partial(prefetch_source, cfg, rank_seed, cfg['batch'])
        return prefetch.Stream(cfg, src, start_step, steps, _local())

    def step_loss(self, net, raw_net, v, cfg):
        if len(v['ie']) < 2:
            return sum(p.sum() * 0.0 for p in raw_net.parameters()), dict(nll=0.0, sim_sl=1.0, ch_sl=1.0, zstd=1.0)
        with torch.no_grad():
            o_wls = self.J(v['img'], v['b0'], v['det'])
        ro = net(o_wls, v['det'])
        return fourpi_loss(ro, o_wls, v, w_slope=float(cfg.get('w_slope', 5.0)))

    def evaluate(self, net, val_data):
        return evaluate(net, self.J, val_data)

    def save_weights(self, path, net, meta):
        save_fourpi_intensity_net(path, net, meta)

    def format_eval(self, step, dt, lr, tr_nll, ev_best, ev_raw, ev_ema):
        return (
            f'step {step:6d} ({dt:.3f}s) lr={lr:.1e} tr_nll={tr_nll:.3f} '
            f'val_nll={ev_best["val_nll"]:.3f} (raw={ev_raw["val_nll"]:.3f} ema={ev_ema["val_nll"]:.3f}) '
            f'rmse_inc={ev_best["rmse_inc"]:.1f} zstd={ev_best["zstd"]:.3f} '
            f'sim_sl={ev_best["sim_sl"]:.3f} ch_sl={ev_best["ch_sl"]:.3f}'
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train WLS-based FourPiResidWLSNet or FourPiIntensityUNet_WLS')
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--out')
    ap.add_argument('--resume', type=int)
    a = ap.parse_args(argv)

    cfg = dict(
        seed=20261201, batch=16, size=64, halo=0, label_min=150.0, photon_label='detected',
        p_nb=0.3, p_joint=0.5, bg_start='auto', solve='field',
        residual_sigma=1.5, lam_max=20.0, huber_tau=3.5,
        steps=15000, lr=2e-4, weight_decay=1e-4, warmup=500, decay_every=5000, decay_gamma=0.5,
        grad_clip=2.0, w_slope=5.0, val_batches=6, log_every=500, save_every=2500,
        prefetch_workers=2, resume=True, lr_schedule='legacy', ema_decay=0.995, model={},
    )
    cfg.update(json.loads(Path(a.config).read_text()))
    if a.steps is not None:
        cfg['steps'] = a.steps
    if a.out is not None:
        cfg['out'] = a.out
    if a.resume is not None:
        cfg['resume'] = bool(a.resume)

    run_intensity_training(FourPiWLSIntensityTask(), cfg)


if __name__ == '__main__':
    main()
