"""Trainer of the 3-map hybrid intensity estimator (hybrid_int.HybridIntNet, arch 'hybrid_int', TIRF-SIM) in the unified intensity
trainer (train_loop.run_intensity_training; single GPU or DDP via torchrun).

  python -m simcode.intensity_solve.train_hybrid --config RUN/run.json [--steps N --batch B --out DIR]
  torchrun --nproc_per_node=3 -m simcode.intensity_solve.train_hybrid --config RUN/run.json

Per step: SimWindow scenes (record_psf + record_em: the truth maps), the frozen DetectorNet -> all detections at p >= p_min_train
(matched: true own map; unmatched: zero own map) -> HybridIntNet -> hybrid_int.hybrid_loss: per-pixel map terms in noise units (bg,
all-emitter, own, others), the raw-frame pixel likelihood under bg + em, the joint NLL of the summed intensities with the position
coupling (as direct_int) and the truth-only binned slope term with adaptive per-bin weights (slope_mode 'adaptive': dual ascent to
|slope - 1| <= slope_tol; 'fixed': w_slope). Validation: the intensity metrics of train_direct (on the matched detections, truth = the
in-support own photons It), per-map errors in noise units, slope per bin + the adaptive weights, est / true window sum median and
share < 0.2, the share of the detected photons outside the support, depth bias.

Config keys: live, base, sigma_scale, calib, seed, batch, val_batch, val_batches, size, halo, label_min, photon_label, model
{HybridIntNet kwargs}, steps, lr, min_lr, lr_schedule, warmup, weight_decay, grad_clip, ema_decay, p_min_train, p_val, log_every,
ckpt_every, save_every, out, resume, title, weights {bg, em, own, oth, pix, nll: 1}, slope_mode ('adaptive' | 'fixed'), w_slope (fixed
mode, 0.8), slope_tol (0.02), slope_eta (0.2), slope_lam0 (0.8), slope_lam_max (100), slope_bins, slope_min_count, slope_norm,
slope_floor, ratio_control (true: also the window-sum ratio per bin), ratio_lam0, w_ratio (fixed mode), bias_ema_beta (0.9), ctl_start (500: controller updates from this step; multipliers frozen at *_lam0 before), keep_checkpoints.
The window-sum penalty is lam (log ratio_b)^2 (= (ratio - 1)^2 near 1, bounded gradient far off).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from . import direct_int as DI
from . import hybrid_int as HI
from .emitter_net import save_intensity_net
from .train_direct import fraction_slope
from .train_loop import run_intensity_training

DEFAULTS = dict(seed=20261208, batch=11, val_batch=16, val_batches=12, size=64, halo=0, label_min=200., photon_label='detected',
                model={}, steps=20000, lr=5e-4, min_lr=1.5e-5, lr_schedule='cosine', warmup=500, weight_decay=1e-4, grad_clip=1.0,
                ema_decay=0.995, p_min_train=0.3, p_val=0.5, log_every=250, ckpt_every=500, save_every=2000, resume=True,
                sigma_scale=None, prefetch_workers=0, weights={}, slope_mode='adaptive', w_slope=0.8, slope_tol=0.02, slope_eta=0.2,
                slope_lam0=0.8, slope_lam_max=100.0, slope_bins=list(DI.SLOPE_BINS), slope_min_count=32, slope_norm='est',
                slope_floor=0.1, keep_checkpoints=True, ratio_control=True, ratio_lam0=0.8, w_ratio=0.8, bias_ema_beta=0.9, ctl_start=500)


def make_sim(cfg, seed, batch):
    from simcode.detector.sim import SimWindow
    S = SimWindow(cfg['live'], seed, batch, size=cfg['size'], halo=cfg['halo'], label_min=cfg['label_min'], photon_label=cfg['photon_label'])
    for rs in S.live.gen.all_rs():
        rs.record_psf = True; rs.record_em = True
    return S


def prepare(cfg, S, A, sc, p_min, cal):
    v = HI.prepare(S, A, sc, p_min, int(cfg['model'].get('K', 41)), cal)
    from .direct_solve import window_patterns
    v['pt'] = window_patterns(S, sc, v['b']); v['ang'] = S.angles(sc)[v['b']]
    return v


class HybridIntensityTask:
    weight_stem = 'hybrid_int'
    use_tensorboard = True

    def setup(self, cfg, di):
        dev = di['dev']
        self.cfg = cfg
        self.A, _ = load_base(cfg['base'], dev)
        self.cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
        net = HI.HybridIntNet(**cfg['model']).to(dev)
        net.slope_lambda.fill_(float(cfg['slope_lam0'])); net.ratio_lambda.fill_(float(cfg['ratio_lam0']))
        self.adaptive = (DI.AdaptiveSlope(cfg['slope_tol'], cfg['slope_eta'], 0.0, cfg['slope_lam_max'])
                         if cfg['slope_mode'] == 'adaptive' else None)
        self.slope_cfg = dict(bins=cfg['slope_bins'], min_count=cfg['slope_min_count'], norm=cfg['slope_norm'], floor=cfg['slope_floor'],
                              ratio=bool(cfg['ratio_control']), ema_beta=float(cfg['bias_ema_beta']))
        self.w = dict(cfg.get('weights') or {}, slope=cfg['w_slope'], ratio=cfg['w_ratio'])
        self.keep = bool(cfg.get('keep_checkpoints', True))
        self.ctl_net = net               # validation logs the controller state of the training net (the EMA copy's buffers are stale)
        meta = dict(arch='hybrid_int', model=net.kwargs(), base=cfg['base'], sigma_scale=cfg.get('sigma_scale'), live=cfg['live'],
                    modality='tirf', p_val=cfg['p_val'], photon_label=cfg['photon_label'], label_min=cfg['label_min'], calib=cfg.get('calib'),
                    units='I [T]: photoelectrons of the emitter inside the K x K support (and the FOV) per frame')
        return net, meta

    def build_val_data(self, cfg, di):
        S = make_sim(cfg, int(cfg['seed']) + 7, int(cfg.get('val_batch', cfg['batch'])))
        return [prepare(cfg, S, self.A, sc, cfg['p_val'], self.cal) for sc in S.scenes(int(cfg['val_batches']), seed=int(cfg['seed']) + 7)]

    def train_stream(self, cfg, di, start_step, steps):
        S = make_sim(cfg, int(cfg['seed']) + di['rank']*100003, cfg['batch'])
        for s_idx, sc in enumerate(S.training_scenes(steps - start_step, start=start_step), start=start_step):
            v = prepare(cfg, S, self.A, sc, cfg['p_min_train'], self.cal)
            v['step'] = s_idx
            yield s_idx, v

    def step_loss(self, net, raw_net, v, cfg):
        fd, ho = net(v['frames'], v['rn2'], v['det'])
        sc = dict(self.slope_cfg, update=(int(v.get('step', 0)) >= int(cfg['ctl_start'])))
        loss, parts = HI.hybrid_loss(fd, ho, v, self.w, self.adaptive, raw_net, sc)
        if not torch.isfinite(loss):
            raise ValueError('non-finite loss')
        parts.update({f'lam_b{i}': float(x) for i, x in enumerate(raw_net.slope_lambda.tolist())})
        parts.update({f'rlam_b{i}': float(x) for i, x in enumerate(raw_net.ratio_lambda.tolist())})
        return loss, dict(parts, nll=float(loss.detach()))

    @torch.no_grad()
    def evaluate(self, net, val_data):
        was = net.training
        net.eval()
        acc, parts, mp = {}, [], {'bg': [], 'em': [], 'own': []}
        for v in val_data:
            fd, ho = net(v['frames'], v['rn2'], v['det'])
            ie = v['ie']
            _, pp = HI.hybrid_loss(fd, ho, v, self.w, None, None, dict(self.slope_cfg, reduce=False))
            parts.append(dict(pp, n=len(ie)))
            var = HI.pixel_var(v)
            mp['bg'].append((((fd['bg'] - v['bg_t'])**2/var).mean().item(), var.numel()))
            mp['em'].append((((fd['em'] - v['em_t'])**2/var).mean().item(), var.numel()))
            if len(ie) < 1:
                continue
            K = ho['own'].shape[-1]
            vs = DI.gather_patches(var[:, :, None], v['det']['b'][ie], v['det']['ctr'][ie][:, None], K)[0][:, :, 0]
            vm = ho['valid'][ie].float()[:, None]
            mp['own'].append(((((ho['own'][ie] - v['own_t'][ie])**2/vs.clamp(min=1.))*vm).sum().item()/max(float(vm.sum())*6, 1.), 1))
            o = HI.matched_outputs(ho, v)
            n = len(ie)
            z = DI.forward_subst(DI.marginal_chol(o), (v['It'] - o['I']).reshape(n, -1))
            c = lambda t: t.float().cpu().numpy()
            for k, x in dict(E=c(o['I']), Tt=c(v['It']), SIG=c(o['sig']), ZM=c((z**2).sum(1)), NI=c(v['Ni']), ANG=c(v['ang']),
                             PHI=(v['pt'][..., 0]*v['pos_true'][:, None, 0] + v['pt'][..., 1]*v['pos_true'][:, None, 1] - v['pt'][..., 2]).double().cpu().numpy()).items():
                acc.setdefault(k, []).append(x)
        if was:
            net.train()
        D = {k: np.concatenate(x) for k, x in acc.items()}
        w = np.array([p['n'] for p in parts], float)
        avg = lambda k: float(np.nansum([p.get(k, np.nan)*wi for p, wi in zip(parts, w)])/max(w.sum(), 1))
        res = {f'val_{k}': avg(k) for k in ('map_bg', 'map_em', 'map_own', 'map_oth', 'map_fp', 'pix_nll', 'joint_nll')}
        W = self.w
        res['val_nll'] = (res['val_joint_nll']*float(W.get('nll', 1.)) + sum(float(W.get(k, 1.))*res[f'val_map_{k}'] for k in ('bg', 'em', 'own', 'oth'))
                          + float(W.get('fp', 0.))*res.get('val_map_fp', 0.0) + float(W.get('pix', 0.))*res['val_pix_nll'])
        for k, x in mp.items():
            res[f'map_{k}_noise_rms'] = float(np.sqrt(np.mean([a for a, _ in x]))) if x else float('nan')
        E, Tt = D['E'], D['Tt']
        K = E.shape[1]*E.shape[2]
        tm = max(float(Tt.mean()), 1e-9)
        ws, wt = E.sum((1, 2)), Tt.sum((1, 2))
        res.update(n=int(len(E)), I_rel_bias=float((E - Tt).mean()/tm), I_rel_rmse=float(np.sqrt(((E - Tt)**2).mean())/tm),
                   sum_rel_rmse=float(np.sqrt(((ws - wt)**2).mean())/max(wt.mean(), 1e-9)), I_z_sd=float(((E - Tt)/D['SIG']).std()),
                   mahal2_dof=float(D['ZM'].mean()/K), fraction_slope=fraction_slope(E.reshape(len(E), -1), Tt.reshape(len(Tt), -1)))
        ra = ws/np.maximum(wt, 1e-9)
        res['sum_ratio_median'] = float(np.median(ra)); res['sum_ratio_lt02'] = float(np.mean(ra < 0.2))
        res['own_outside_support_share'] = float(1 - wt.sum()/max(D['NI'].sum(), 1e-9))
        _, sl = DI.binned_slope(torch.as_tensor(E), torch.as_tensor(Tt), self.slope_cfg['bins'], int(self.slope_cfg['min_count']), reduce=False,
                                norm=self.slope_cfg['norm'], floor=float(self.slope_cfg['floor']))
        res.update({f'slope_b{i}': float(x) for i, x in enumerate(sl.tolist())})
        rt, _ = DI.binned_sum_ratio(torch.as_tensor(E), torch.as_tensor(Tt), self.slope_cfg['bins'], 1, reduce=False)
        res.update({f'ratio_b{i}': float(x) for i, x in enumerate(rt.tolist())})
        ctl = self.ctl_net if getattr(self, 'ctl_net', None) is not None else net        # the training net's controller state
        for nm, key in (('slope_lambda', 'lam_b'), ('slope_ema', 'slope_ema_b'), ('ratio_lambda', 'rlam_b'), ('ratio_ema', 'ratio_ema_b')):
            buf = getattr(ctl, nm, None)
            if buf is not None:
                res.update({f'{key}{i}': float(x) for i, x in enumerate(buf.tolist())})
        from .eval_direct import sim_depth_phase
        me, _, ne = sim_depth_phase(E[:, :, 0], D['ANG'], D['PHI'])
        mt, _, nt = sim_depth_phase(Tt[:, :, 0], D['ANG'], D['PHI'])
        ok = ne > 0.25*nt
        res['depth_bias'] = float(np.mean((me - mt)[ok]))
        return res

    def save_weights(self, path, net, meta):
        save_intensity_net(path, net, meta)
        if self.keep and meta.get('step') is not None and Path(path).name in (f'{self.weight_stem}.pt', f'{self.weight_stem}_ema.pt'):
            p = Path(path)
            save_intensity_net(p.parent/'ckpts'/f'{p.stem}_step{int(meta["step"])}.pt', net, meta)

    def format_eval(self, step, dt, lr, tr_nll, ev_best, ev_raw, ev_ema):
        g = lambda k: ev_best.get(k, float('nan'))
        j = lambda pre, f: ','.join(f'{g(k):{f}}' for k in sorted(k for k in ev_best if k.startswith(pre)))
        sb, lb, rb, rl = j('slope_b', '.2f'), j('lam_b', '.1f'), j('ratio_b', '.2f'), j('rlam_b', '.1f')
        return (f'step {step:6d} ({dt:.3f}s) lr={lr:.1e} tr={tr_nll:.3f} val={ev_best["val_nll"]:.3f} (raw={ev_raw["val_nll"]:.3f} '
                f'ema={ev_ema["val_nll"]:.3f}) jnll={g("val_joint_nll"):.3f} sum_rms={g("sum_rel_rmse"):.3f} I_bias={g("I_rel_bias"):+.3f} '
                f'mahal={g("mahal2_dof"):.3f} slope_bins=[{sb}] lam=[{lb}] sum_ratio_bins=[{rb}] rlam=[{rl}] ratio_med={g("sum_ratio_median"):.3f} lt02={g("sum_ratio_lt02"):.3f} '
                f'maps(bg/em/own noise rms)={g("map_bg_noise_rms"):.3f}/{g("map_em_noise_rms"):.3f}/{g("map_own_noise_rms"):.3f} '
                f'outside={g("own_outside_support_share"):.4f} depth_bias={g("depth_bias"):+.3f}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--batch', type=int); ap.add_argument('--out')
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS, **json.loads(Path(a.config).read_text()))
    for k in ('steps', 'batch', 'out'):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    cfg.setdefault('title', f'int hybrid-{Path(cfg["out"]).name}')
    run_intensity_training(HybridIntensityTask(), cfg)


if __name__ == '__main__':
    main()
