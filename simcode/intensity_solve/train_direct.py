"""Direct intensity estimator (simcode.intensity_solve.direct_int.DirectIntNet, arch 'direct_int') in the unified intensity trainer
(train_loop.run_intensity_training): a baseline without PSF template or linear solve, for widefield TIRF-SIM (T = 6, C = 1, d = 2) and
4Pi (T = 6, C = 4 native channel crops, d = 3); the modality follows the live args (scene 'fourpi' -> 4Pi).

Usage (single GPU or DDP via torchrun):
  python -m simcode.intensity_solve.train_direct --config RUN/run.json [--steps N --batch B --out DIR]
  torchrun --nproc_per_node=2 -m simcode.intensity_solve.train_direct --config RUN/run.json

Per step: live scenes (SimWindow / Sim4Pi), the frozen DetectorNet (bf16 autocast, as train_emitter) -> detections at p >= p_min_train
(optional sigma_scale calibration of the position sigmas, which are the prior of the joint loss) -> Hungarian match to the labels;
the estimator is trained on the matched detections only. Loss: direct_int.dint_loss (joint NLL of position error and the T C
intensities / K + diagonal bg NLL). Validation (val_batches fixed batches, seed + 7, p >= p_val): val_nll = the loss, relative
bias / rms of I and of the window sum, Mahalanobis^2 / dof, bg bias / rms / z rms, fraction slope.

Config keys: live, base, sigma_scale, seed, batch, val_batch, val_batches, size, halo, label_min, photon_label, model {DirectIntNet
kwargs; T, C, d from the modality}, steps, lr, min_lr, lr_schedule ('cosine' default | 'legacy'), warmup, weight_decay, grad_clip,
ema_decay, w_bg, p_min_train, p_val, max_det (cap on training detections per step, default 3000),
keep_checkpoints (default true: numbered weight copies in ckpts/ every save_every steps),
w_slope (0: off) x binned fraction-slope term (direct_int.binned_slope; slope_bins of the true window photons, last open; slope_min_count; slope_norm 'est' | 'true', slope_floor),
stage 'intensity' (default) | 'solve' (stage 2, TIRF: + the pattern-aware position solve loss, direct_solve module doc), init_from (stage-1
weights), w_anchor (0.2: weight of the stage-1 loss in stage 2), solve_cov ('marginal' | 'conditional'), solve_prior_sig (0.45 px),
solve_iters (4), solve_cmult (0), px_nm (108.33), val_solve (position metrics in validation; default: stage == 'solve'), log_every, ckpt_every, save_every, out, resume, title.
Outputs (train_loop): direct_int.pt / direct_int_ema.pt / direct_int_best.pt (+ .json meta, loadable with
emitter_net.load_intensity_net), last.ckpt, train.log, tb/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from . import direct_int as DI
from .emitter_net import save_intensity_net
from .train_loop import run_intensity_training

DEFAULTS = dict(seed=20261208, batch=32, val_batches=16, size=64, halo=0, label_min=200., photon_label='detected', model={},
                steps=20000, lr=5e-4, lr_schedule='cosine', warmup=500, weight_decay=1e-4, grad_clip=1.0, ema_decay=0.995, w_bg=1.0,
                p_min_train=0.3, p_val=0.5, log_every=500, ckpt_every=500, save_every=2000, resume=True, sigma_scale=None,
                prefetch_workers=0, max_det=3000, stage='intensity', init_from=None, w_anchor=0.2, solve_cov='marginal',
                solve_prior_sig=0.45, solve_iters=4, solve_cmult=0.0, px_nm=108.33, val_solve=None,
                w_slope=0.0, slope_bins=list(DI.SLOPE_BINS), slope_min_count=32, slope_norm='est', slope_floor=0.1)


def is_fourpi(cfg):
    from simcode.detector.sim4pi import is_fourpi as f
    return f(cfg['live'])


def make_sim(cfg, seed, batch):
    kw = dict(size=cfg['size'], halo=cfg['halo'], label_min=cfg['label_min'], photon_label=cfg['photon_label'])
    if is_fourpi(cfg):
        from simcode.detector.sim4pi import Sim4Pi
        return Sim4Pi(cfg['live'], seed, batch, **kw)
    from simcode.detector.sim import SimWindow
    return SimWindow(cfg['live'], seed, batch, **kw)


def model_kwargs(cfg):
    mk = dict(cfg['model'])
    if is_fourpi(cfg):
        mk.update(T=6, C=4, d=mk.get('d', 3))
    else:
        mk.update(T=6, C=1, d=mk.get('d', 2))
    return mk


def prepare(cfg, S, A, sc, p_min, calibration):
    P = cfg['model'].get('P', 17)
    if is_fourpi(cfg):
        return DI.prepare_fourpi(S, A, sc, p_min, P, calibration)
    v = DI.prepare_tirf(S, A, sc, p_min, P, calibration)
    from .direct_solve import window_patterns, window_on_all
    v['pt'] = window_patterns(S, sc, v['b'])                   # true per-frame patterns [n, T, 5] (stage 2 / position metrics)
    v['on_all'] = window_on_all(S, sc, v['gi'])
    v['ang'] = S.angles(sc)[v['b']]
    return v


def fraction_slope(e, t):
    """OLS slope of the estimated per-token fractions I_k / sum_k I_k on the true ones (estimates <= 0.1 x the truth left out)"""
    k = e.sum(1) > 0.1*t.sum(1)
    e, t = e[k], t[k]
    if len(e) <= 10:
        return float('nan')
    fe = e/np.maximum(e.sum(1, keepdims=True), 1e-9); ft = t/np.maximum(t.sum(1, keepdims=True), 1e-9)
    return float(np.polyfit(ft.ravel(), fe.ravel(), 1)[0])


def summarise(E, Tt, SIG, ZM, BG, BGT, SDB):
    """statistics of concatenated arrays: E, Tt [n, T, C] estimated / true intensities, SIG marginal sds, ZM [n] Mahalanobis^2
    (marginal covariance), BG, BGT, SDB [n, T, C] bg estimate / truth / predicted sd"""
    K = E.shape[1]*E.shape[2]
    tm = max(float(Tt.mean()), 1e-9)
    ws, wt = E.sum((1, 2)), Tt.sum((1, 2))
    bm = max(float(BGT.mean()), 1e-9)
    zb = (BG - BGT)/SDB
    return dict(n=int(len(E)), I_rel_bias=float((E - Tt).mean()/tm), I_rel_rmse=float(np.sqrt(((E - Tt)**2).mean())/tm),
                I_z_sd=float(((E - Tt)/SIG).std()), sum_rel_bias=float((ws - wt).mean()/max(wt.mean(), 1e-9)),
                sum_rel_rmse=float(np.sqrt(((ws - wt)**2).mean())/max(wt.mean(), 1e-9)), mahal2_dof=float(ZM.mean()/K),
                bg_rel_bias=float((BG - BGT).mean()/bm), bg_rel_rmse=float(np.sqrt(((BG - BGT)**2).mean())/bm),
                bg_z_rms=float(np.sqrt((zb**2).mean())), fraction_slope=fraction_slope(E.reshape(len(E), -1), Tt.reshape(len(Tt), -1)))


@torch.no_grad()
def outputs(net, v):
    """estimator outputs and the numpy arrays of summarise for a prepared batch"""
    o = net(DI.net_inputs(v))
    n = len(v['p'])
    Lm = DI.marginal_chol(o)
    z = DI.forward_subst(Lm, (v['It'] - o['I']).reshape(n, -1))
    c = lambda t: t.float().cpu().numpy()
    return o, dict(E=c(o['I']), Tt=c(v['It']), SIG=c(o['sig']), ZM=c((z**2).sum(1)), BG=c(o['bg']), BGT=c(v['bgt']), SDB=c(o['sd_bg']))


class DirectIntensityTask:
    """task adapter of the direct intensity estimator for train_loop.run_intensity_training"""
    weight_stem = 'direct_int'
    use_tensorboard = True

    def setup(self, cfg, di):
        dev = di['dev']
        self.A, _ = load_base(cfg['base'], dev)
        self.cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
        self.mk = model_kwargs(cfg)
        self.w_bg = float(cfg['w_bg'])
        self.keep = bool(cfg.get('keep_checkpoints', True))
        net = DI.DirectIntNet(**self.mk).to(dev)
        self.stage = cfg.get('stage', 'intensity')
        if self.stage not in ('intensity', 'solve'):
            raise ValueError(f"stage {self.stage!r}: 'intensity' or 'solve'")
        if self.stage == 'solve' and is_fourpi(cfg):
            raise ValueError("stage 'solve' is TIRF-SIM only")
        self.cfg = cfg
        vs = cfg.get('val_solve')
        self.val_solve = (self.stage == 'solve') if vs is None else bool(vs)
        if cfg.get('init_from'):          # stage 2: the stage-1 weights (direct_int .pt with its .json)
            from .emitter_net import load_intensity_net
            n0, info0 = load_intensity_net(cfg['init_from'], dev='cpu')
            if n0.kwargs() != net.kwargs():
                raise ValueError(f'init_from model {n0.kwargs()} != {net.kwargs()}')
            net.load_state_dict(n0.state_dict())
        meta = dict(arch='direct_int', model=net.kwargs(), stage=self.stage, init_from=cfg.get('init_from'), base=cfg['base'], sigma_scale=cfg.get('sigma_scale'), live=cfg['live'],
                    modality='fourpi' if is_fourpi(cfg) else 'tirf', p_val=cfg['p_val'], photon_label=cfg['photon_label'],
                    label_min=cfg['label_min'], calib=cfg.get('calib'),
                    units='I [T, C]: detected photoelectrons per frame (and channel); bg: photoelectrons / px / frame at the emitter')
        return net, meta

    def build_val_data(self, cfg, di):
        S = make_sim(cfg, int(cfg['seed']) + 7, int(cfg.get('val_batch', cfg['batch'])))
        crxy = self.val_solve and not is_fourpi(cfg)
        if crxy:     # position bound at the truth: eval_position.consistent_bound (crlb_full + the simulator's brightness noise, pattern
            from .eval_direct import tirf_extras, sim_ang_sd, sim_step_frame_sd      # only: the validation solve's weak prior is not in it);
            from . import eval_position as EP                                       # record_psf / record_em: no extra draws
            for rs in S.live.gen.all_rs():
                rs.record_psf = True; rs.record_em = True
        out = []
        for sc in S.scenes(int(cfg['val_batches']), seed=int(cfg['seed']) + 7):
            v = prepare(cfg, S, self.A, sc, cfg['p_val'], self.cal)
            if crxy and len(v['p']) > 0:
                _, _, _, _, tmeta = tirf_extras(S, sc, v, return_meta=True)
                cr = tmeta['full_all'][:, :, 0]
                okc = torch.isfinite(cr).all(1)
                Kb = EP.bright_K(v['ang'].cpu(), sim_ang_sd(S, sc)[v['b'].cpu()], *sim_step_frame_sd(S))
                c = EP.consistent_bound(v['pt'].cpu(), v['pos_true'][:, 0].cpu(), v['pos_true'][:, 1].cpu(), v['It'][:, :, 0].cpu(),
                                        torch.nan_to_num(cr, nan=1.0).cpu(), Kb, onf=tmeta['onf'].cpu()).to(cr.device)
                c[~okc] = float('nan')
                v['crxy'] = c
            out.append(v)
        return out

    def train_stream(self, cfg, di, start_step, steps):
        S = make_sim(cfg, int(cfg['seed']) + di['rank']*100003, cfg['batch'])
        for s_idx, sc in enumerate(S.training_scenes(steps - start_step, start=start_step), start=start_step):
            v = prepare(cfg, S, self.A, sc, cfg['p_min_train'], self.cal)
            m = int(cfg.get('max_det') or 0)
            if m and len(v['p']) > m:          # memory bound of dense batches: a random subset of the matched detections
                v = DI.subset(v, torch.randperm(len(v['p']), device=v['p'].device)[:m])
            yield s_idx, v

    def step_loss(self, net, raw_net, v, cfg):
        ws = float(cfg.get('w_slope', 0.0))
        if len(v['p']) < 2:
            if ws > 0:       # keep DDP ranks aligned on binned_slope's all_reduce
                empty = v['It'][:0]
                DI.binned_slope(empty, empty, cfg.get('slope_bins', DI.SLOPE_BINS), int(cfg.get('slope_min_count', 32)),
                                norm=cfg.get('slope_norm', 'est'), floor=float(cfg.get('slope_floor', 0.1)))
            return sum(p.sum()*0.0 for p in raw_net.parameters()), dict(nll=float('nan'))
        o = net(DI.net_inputs(v))
        loss, parts = DI.dint_loss(o, v['It'], v['bgt'], (v['pos_true'], v['pos_det'], v['lsig']), self.w_bg)
        if ws > 0:
            st, sl = DI.binned_slope(o['I'], v['It'], cfg.get('slope_bins', DI.SLOPE_BINS), int(cfg.get('slope_min_count', 32)),
                                     norm=cfg.get('slope_norm', 'est'), floor=float(cfg.get('slope_floor', 0.1)))
            loss = loss + ws*st
            parts = dict(parts, slope_term=float(st.detach()), **{f'slope_b{i}': float(x) for i, x in enumerate(sl.tolist())})
        if self.stage == 'solve':
            from .direct_solve import solve_loss
            ls, ps = solve_loss(o, v, cfg)
            parts = dict(parts, **ps, stage1=float(loss.detach()))
            loss = ls + float(cfg.get('w_anchor', 0.2))*loss
        if not torch.isfinite(loss):
            raise ValueError('non-finite loss')
        return loss, dict(parts, nll=float(loss.detach()))

    def evaluate(self, net, val_data):
        was = net.training
        net.eval()
        acc, parts, pos = {}, [], {}
        for v in val_data:
            if len(v['p']) < 1:
                continue
            o, r = outputs(net, v)
            _, pp = DI.dint_loss(o, v['It'], v['bgt'], (v['pos_true'], v['pos_det'], v['lsig']), self.w_bg)
            parts.append(dict(pp, n=len(v['p'])))
            if 'ang' in v:
                r['ANG'] = v['ang'].cpu().numpy()
                r['PHI'] = (v['pt'][..., 0]*v['pos_true'][:, None, 0] + v['pt'][..., 1]*v['pos_true'][:, None, 1] - v['pt'][..., 2]).double().cpu().numpy()
            if self.val_solve:
                from .direct_solve import run_solve, solve_masks, position_nll
                with torch.no_grad():
                    xy, cov, _ = run_solve(o, v, self.cfg.get('solve_cov', 'marginal'), float(self.cfg.get('solve_prior_sig', 0.45)),
                                           int(self.cfg.get('solve_iters', 4)), float(self.cfg.get('solve_cmult', 0.0)))
                    mk = solve_masks(v, xy)
                extra = dict(CRXY=v['crxy']) if 'crxy' in v else {}
                for k, x in dict(XY=xy, COV=cov, XYT=v['pos_true'][:, :2], **extra, **{f'M_{k}': m for k, m in mk.items()}).items():
                    pos.setdefault(k, []).append(x.detach().float().cpu().numpy() if not k.startswith('M_') else x.cpu().numpy())
            for k, x in r.items():
                acc.setdefault(k, []).append(x)
        if was:
            net.train()
        if not parts:
            return dict(val_nll=float('nan'))
        w = np.array([p['n'] for p in parts], float)
        res = {f'val_{k}': float((np.array([p[k] for p in parts])*w).sum()/w.sum()) for k in ('nll', 'nll_p', 'nll_bg', 'C_rel', 'zp_rms')}
        res['val_int_nll'] = res.pop('val_nll')
        res['val_nll'] = res['val_int_nll']/net.K + res['val_nll_p'] + self.w_bg*res['val_nll_bg']        # = the loss
        cat = {k: np.concatenate(x) for k, x in acc.items()}
        ang, phi = cat.pop('ANG', None), cat.pop('PHI', None)
        res.update(summarise(**cat))
        st, sl = DI.binned_slope(torch.as_tensor(cat['E']), torch.as_tensor(cat['Tt']), self.cfg.get('slope_bins', DI.SLOPE_BINS),
                                 int(self.cfg.get('slope_min_count', 32)), reduce=False, norm=self.cfg.get('slope_norm', 'est'),
                                 floor=float(self.cfg.get('slope_floor', 0.1)))
        ra = cat['E'].sum((1, 2))/np.maximum(cat['Tt'].sum((1, 2)), 1e-9)
        res['sum_ratio_median'] = float(np.median(ra)); res['sum_ratio_lt02'] = float(np.mean(ra < 0.2))
        res['slope_term'] = float(st)
        res.update({f'slope_b{i}': float(x) for i, x in enumerate(sl.tolist())})
        res['val_nll_no_slope'] = res['val_nll']
        res['val_nll'] = res['val_nll'] + float(self.cfg.get('w_slope', 0.0))*res['slope_term']      # = the training loss
        if ang is not None:            # SIM modulation depth from the estimated vs the true intensities (eval_direct.sim_depth_phase)
            from .eval_direct import sim_depth_phase
            me, _, ne = sim_depth_phase(cat['E'][:, :, 0], ang, phi)
            mt, _, nt = sim_depth_phase(cat['Tt'][:, :, 0], ang, phi)
            ok = ne > 0.25*nt
            res['depth_est'] = float(np.mean(me[ok])); res['depth_true'] = float(np.mean(mt[ok]))
            res['depth_bias'] = float(np.mean((me - mt)[ok]))
        if pos:
            from .direct_solve import position_stats
            P_ = {k: np.concatenate(x) for k, x in pos.items()}
            masks = {k[2:]: P_[k] for k in P_ if k.startswith('M_')}
            res.update({f'pos_{k}': x for k, x in position_stats(P_['XY'], P_['COV'], P_['XYT'], masks, float(self.cfg.get('px_nm', 108.33)), P_.get('CRXY')).items()})
            if self.stage == 'solve':          # stage 2: the selection metric is the position NLL (+ the anchor)
                u = masks['use']
                if u.sum() >= 2:
                    nll, _ = position_nll(torch.as_tensor(P_['XY'][u]), torch.as_tensor(P_['COV'][u]), torch.as_tensor(P_['XYT'][u]))
                    res['val_pos_nll'] = float(nll.mean())
                    res['val_stage1'] = res['val_nll']
                    res['val_nll'] = res['val_pos_nll'] + float(self.cfg.get('w_anchor', 0.2))*res['val_stage1']
        return res

    def save_weights(self, path, net, meta):
        save_intensity_net(path, net, meta)
        if self.keep and meta.get('step') is not None and Path(path).name in (f'{self.weight_stem}.pt', f'{self.weight_stem}_ema.pt'):
            # numbered copies (every save_every steps): ckpts/direct_int[_ema]_step{N}.pt (+ .json)
            p = Path(path)
            save_intensity_net(p.parent/'ckpts'/f'{p.stem}_step{int(meta["step"])}.pt', net, meta)

    def format_eval(self, step, dt, lr, tr_nll, ev_best, ev_raw, ev_ema):
        g = lambda k: ev_best.get(k, float('nan'))
        return (f'step {step:6d} ({dt:.3f}s) lr={lr:.1e} tr={tr_nll:.3f} val={ev_best["val_nll"]:.3f} '
                f'(raw={ev_raw["val_nll"]:.3f} ema={ev_ema["val_nll"]:.3f}) sum_rms={g("sum_rel_rmse"):.3f} I_bias={g("I_rel_bias"):+.3f} '
                f'mahal={g("mahal2_dof"):.3f} bg_z={g("bg_z_rms"):.3f} fslope={g("fraction_slope"):.3f} depth_bias={g("depth_bias"):+.3f} '
                f'slope_bins=[{",".join(f"{g(k):.2f}" for k in sorted(k for k in ev_best if k.startswith("slope_b")))}] sterm={g("slope_term"):.4f} ratio_med={g("sum_ratio_median"):.3f} lt02={g("sum_ratio_lt02"):.3f}'
                + (f' | xy_rmse={g("pos_xy_rmse_nm"):.2f}nm ratio_crlb={g("pos_ratio_to_crlb"):.3f} m2/2={g("pos_mahal2_half"):.3f} wrong_fringe={g("pos_wrong_fringe_share"):.3f} '
                   f'clamped={g("pos_clamped_share"):.3f}' if self.val_solve else ''))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--batch', type=int); ap.add_argument('--out')
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS, **json.loads(Path(a.config).read_text()))
    for k in ('steps', 'batch', 'out'):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    cfg.setdefault('title', f'int direct-{Path(cfg["out"]).name}')
    run_intensity_training(DirectIntensityTask(), cfg)


if __name__ == '__main__':
    main()
