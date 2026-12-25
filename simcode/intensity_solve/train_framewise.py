"""Trainer of the framewise 3-map intensity estimator (framewise_int.FramewiseIntNet, arch 'framewise_int', TIRF-SIM) in the unified
intensity trainer (train_loop.run_intensity_training; single GPU or DDP via torchrun).

  python -m simcode.intensity_solve.train_framewise --config RUN/run.json [--steps N --batch B --out DIR]
  torchrun --nproc_per_node=2 -m simcode.intensity_solve.train_framewise --config RUN/run.json

Per step: SimWindow scenes (record_psf + record_em), ONE pass of the frozen DetectorNet -> detections at p >= p_min_train AND its
shared per-frame features -> FramewiseIntNet -> hybrid_int.hybrid_loss (map terms in noise units, raw-frame pixel likelihood, joint NLL;
no window-sum ratio penalty) + the truth-only binned fraction-slope term with a SCHEDULED weight per bin:
  steps < slope_start (2000): 0 (slopes logged); slope_start .. + slope_ramp (2000): linear ramp 0 -> w_slope (0.8);
  after the ramp (slope_mode 'slow'): per bin lam <- clamp(lam + slope_gain (|EMA slope - 1| - slope_tol), slope_lam_min, slope_lam_max)
  every slope_every (10) steps, EMA beta slope_ema_beta (0.99) per step; slope_mode 'fixed': w_slope after the ramp; w_slope 0 = no slope.
  Safety (validation of the training net): sum_ratio_lt02 > freeze_lt02 (0.03) or sum_rel_rmse > (1 + freeze_rms_rise) (0.15) x its last
  value before slope_start -> the multipliers freeze at their current values (net.ctl_frozen = 1, logged; DDP broadcasts the buffers).
Validation: as train_hybrid + I_rel_rmse of the crowding splits (isolated nn > 8 px / nn > 4 px / crowded nn <= 4 px / close pair:
second label within 1.5 px of the detection) and the controller state.

Config keys: those of train_hybrid (model = FramewiseIntNet kwargs) + slope_mode ('slow' | 'fixed'), w_slope (0.8), slope_start (2000),
slope_ramp (2000), slope_gain (0.01), slope_every (10), slope_ema_beta (0.99), slope_tol (0.03), slope_lam_min (0.2), slope_lam_max (5),
freeze_lt02 (0.03), freeze_rms_rise (0.15), map_norm ('sum': own / others map terms summed over the support pixels
per frame; 'mean': per pixel as tirf_h1).

Optional solve-stage mix: set "iso_fraction": 0.2 to reserve ~20% of each batch for isolated emitters.
iso_photons [200, 4000] is the log-uniform range of detected photons per six-frame window. iso_z_um (0.15)
is the known height. iso_weight (1) multiplies the isolated mean squared xy error / ground-truth CRLB variance
before blending with the dense objective. iso_val_per_bin (32) sets the fixed validation count in each of four
log bins. The default iso_fraction of zero preserves dense-only training and checkpoint selection.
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
from . import isolated_crlb as ISO
from .framewise_int import FramewiseIntNet
from .train_hybrid import HybridIntensityTask, make_sim
from .train_loop import run_intensity_training

DEFAULTS = dict(seed=20261208, batch=16, val_batch=16, val_batches=12, size=64, halo=0, label_min=200., photon_label='detected',
                model={}, steps=20000, lr=5e-4, min_lr=1.5e-5, lr_schedule='cosine', warmup=500, weight_decay=1e-4, grad_clip=1.0,
                ema_decay=0.995, p_min_train=0.3, p_val=0.5, log_every=250, ckpt_every=500, save_every=2000, resume=True,
                sigma_scale=None, prefetch_workers=0, weights={}, slope_mode='slow', w_slope=0.8, slope_start=2000, slope_ramp=2000,
                slope_gain=0.01, slope_every=10, slope_ema_beta=0.99, slope_tol=0.03, slope_lam_min=0.2, slope_lam_max=5.0,
                freeze_lt02=0.03, freeze_rms_rise=0.15, map_norm='sum', slope_bins=list(DI.SLOPE_BINS), slope_min_count=32, slope_norm='est',
                slope_floor=0.1, keep_checkpoints=True,
                stage='intensity', init_from=None, w_anchor=0.5, solve_cmult=0.15, solve_polish=3, max_solve=512,
                solve_kin='average', solve_sig_floor=0.02, px_nm=108.33, val_solve=None,
                iso_fraction=0., iso_weight=1., iso_photons=[200., 4000.], iso_z_um=0.15, iso_val_per_bin=32)


def prepare(cfg, S, A, sc, p_min, cal, cats=False):
    v = HI.prepare(S, A, sc, p_min, int(cfg['model'].get('K', 41)), cal, feats=True)
    from .direct_solve import window_patterns
    v['pt'] = window_patterns(S, sc, v['b']); v['ang'] = S.angles(sc)[v['b']]
    if cats and len(v['ie']):
        from .eval_direct import crowding
        v['cats'] = crowding(S, sc, v['gi'], v['pos_det'])
    return v


def slope_schedule(step, cfg):
    """base slope weight of the schedule at step (before the controller): 0, ramp, w_slope"""
    s0, r = int(cfg['slope_start']), max(int(cfg['slope_ramp']), 1)
    if step < s0:
        return 0.0
    return float(cfg['w_slope'])*min(1.0, (step - s0)/r)


def slow_slope_lambdas(raw_net, step, cfg):
    """Current per-bin slope multipliers (updates raw_net.slope_lambda during ramp/fixed; frozen -> as is)."""
    lam = raw_net.slope_lambda
    if bool(raw_net.ctl_frozen > 0) or float(cfg['w_slope']) <= 0:
        return lam if float(cfg['w_slope']) > 0 else lam*0.
    end = int(cfg['slope_start']) + int(cfg['slope_ramp'])
    if step < end or cfg['slope_mode'] == 'fixed':
        lam.fill_(slope_schedule(step, cfg))
    return lam


def step_slow_slope_controller(raw_net, slope, ok, step, cfg):
    """Update slope EMA + slow controller multipliers and return the scheduled per-bin slope loss term."""
    with torch.no_grad():
        lam = slow_slope_lambdas(raw_net, step, cfg)
        beta = float(cfg['slope_ema_beta'])
        sd = slope.detach()
        ema = raw_net.slope_ema
        upd = ok & torch.isfinite(sd)
        first = upd & torch.isnan(ema)
        ema.copy_(torch.where(first, sd, torch.where(upd, beta*ema + (1 - beta)*sd, ema)))
        end = int(cfg['slope_start']) + int(cfg['slope_ramp'])
        if (cfg['slope_mode'] == 'slow' and step >= end and step % int(cfg['slope_every']) == 0
                and not bool(raw_net.ctl_frozen > 0) and float(cfg['w_slope']) > 0):
            dl = float(cfg['slope_gain'])*((ema - 1).abs() - float(cfg['slope_tol']))
            lam.copy_(torch.where(torch.isfinite(ema),
                                  (lam + dl).clamp(float(cfg['slope_lam_min']), float(cfg['slope_lam_max'])), lam))
    return (lam.detach().clone()*(slope - 1.)**2*ok).sum()/ok.sum().clamp(min=1)


def update_slope_freeze(net, ctl, res, cur_step, cfg):
    """Apply safety freeze rule on the training net's validation metrics and record controller state in `res`."""
    if net is ctl:
        if cur_step <= int(cfg['slope_start']):
            ctl.pre_rms.fill_(float(res['sum_rel_rmse']))
        elif not bool(ctl.ctl_frozen > 0) and float(cfg['w_slope']) > 0:
            why = []
            if res['sum_ratio_lt02'] > float(cfg['freeze_lt02']):
                why.append(f"sum_ratio_lt02 {res['sum_ratio_lt02']:.3f} > {cfg['freeze_lt02']}")
            pre = float(ctl.pre_rms)
            if np.isfinite(pre) and res['sum_rel_rmse'] > (1 + float(cfg['freeze_rms_rise']))*pre:
                why.append(f"sum_rel_rmse {res['sum_rel_rmse']:.3f} > (1 + {cfg['freeze_rms_rise']}) x pre-slope {pre:.3f}")
            if why:
                ctl.ctl_frozen.fill_(1.)
                print(f'[slope controller] FROZEN at step {cur_step}: ' + '; '.join(why) +
                      f'; multipliers {[round(x, 3) for x in ctl.slope_lambda.tolist()]}', flush=True)
    res['ctl_frozen'] = float(ctl.ctl_frozen)
    res['pre_slope_sum_rms'] = float(ctl.pre_rms)


class FramewiseIntensityTask(HybridIntensityTask):
    weight_stem = 'framewise_int'

    def setup(self, cfg, di):
        dev = di['dev']
        self.cfg = cfg
        self.dense_batch, self.iso_batch = ISO.split_batch(cfg)
        self.A, _ = load_base(cfg['base'], dev)
        self.cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
        net = FramewiseIntNet(**cfg['model']).to(dev)
        self.stage = cfg.get('stage', 'intensity')
        if self.stage not in ('intensity', 'solve'):
            raise ValueError(f"stage {self.stage!r}: 'intensity' or 'solve'")
        vs = cfg.get('val_solve')
        self.val_solve = (self.stage == 'solve') if vs is None else bool(vs)
        if cfg.get('init_from'):
            from .emitter_net import load_intensity_net
            n0, _ = load_intensity_net(cfg['init_from'], dev='cpu')
            if n0.kwargs() != net.kwargs():
                raise ValueError(f'init_from model {n0.kwargs()} != {net.kwargs()}')
            net.load_state_dict(n0.state_dict())
        self.slope_cfg = dict(bins=cfg['slope_bins'], min_count=cfg['slope_min_count'], norm=cfg['slope_norm'], floor=cfg['slope_floor'],
                              ratio=False)
        self.w = dict(cfg.get('weights') or {}, slope=0.0, ratio=0.0)        # the slope term is added here (scheduled per bin)
        self.keep = bool(cfg.get('keep_checkpoints', True))
        self.ctl_net = net
        self.cur_step = 0
        meta = dict(arch='framewise_int', model=net.kwargs(), stage=self.stage, init_from=cfg.get('init_from'),
                    base=cfg['base'], sigma_scale=cfg.get('sigma_scale'), live=cfg['live'],
                    modality='tirf', p_val=cfg['p_val'], photon_label=cfg['photon_label'], label_min=cfg['label_min'], calib=cfg.get('calib'),
                    units='I [T]: photoelectrons of the emitter inside the K x K support (and the FOV) per frame')
        if self.iso_batch:
            meta['isolated'] = {k: v for k, v in cfg.items() if k.startswith('iso_')}
        return net, meta

    def build_val_data(self, cfg, di):
        S = make_sim(cfg, int(cfg['seed']) + 7, int(cfg.get('val_batch', cfg['batch'])))
        out = []
        for sc in S.scenes(int(cfg['val_batches']), seed=int(cfg['seed']) + 7):
            v = prepare(cfg, S, self.A, sc, cfg['p_val'], self.cal, cats=True)
            if self.val_solve and len(v['ie']) > 0:
                from .eval_direct import tirf_extras, sim_ang_sd, sim_step_frame_sd
                from . import eval_position as EP
                ie = v['ie']
                ctr1 = v['det']['ctr'][ie][:, None]
                _, valid17 = DI.gather_patches(v['frames'][:, :1, None], v['b'], ctr1, 17)
                rn2_17 = (DI.gather_patches((sc['rn'].float()**2)[:, :, None], v['b'], ctr1, 17)[0]
                          if sc.get('rn') is not None else torch.tensor(0., device=ie.device))
                vm = dict(p=v['det']['p'][ie], b=v['b'], gi=v['gi'], ctr=ctr1,
                          It=v['Ni'][:, :, None], y=valid17[:, None, :, :, :], rn2=rn2_17, valid=valid17)
                _, _, _, _, tmeta = tirf_extras(S, sc, vm, return_meta=True)
                cr = tmeta['full_all'][:, :, 0]
                okc = torch.isfinite(cr).all(1)
                Kb = EP.bright_K(v['ang'].cpu(), sim_ang_sd(S, sc)[v['b'].cpu()], *sim_step_frame_sd(S))
                cbd = EP.consistent_bound(v['pt'].cpu(), v['pos_true'][:, 0].cpu(), v['pos_true'][:, 1].cpu(),
                                          v['Ni'].cpu(), torch.nan_to_num(cr, nan=1.0).cpu(), Kb,
                                          sp=v['lsig'].exp().cpu(), onf=tmeta['onf'].cpu()).to(cr.device)
                cbd[~okc] = float('nan')
                v['cbd'] = cbd
            out.append(v)
        if self.iso_batch:
            sim = S.live.gen.all_rs()[0].sim
            self.iso_val = []
            # Multiples of four keep the log bins balanced, even in the final batch.
            chunk = max(1, int(cfg['val_batch']) // 4)
            for i in range(0, cfg['iso_val_per_bin'], chunk):
                n = 4 * min(chunk, cfg['iso_val_per_bin'] - i)
                self.iso_val.append(ISO.prepare(sim, out[0]['frames'].shape[-1], self.A, self.cal, cfg,
                                                int(cfg['seed']) + 7919 + i, n, validation=True))
        return out

    def train_stream(self, cfg, di, start_step, steps):
        seed = int(cfg['seed']) + di['rank']*100003
        S = make_sim(cfg, seed, self.dense_batch)
        for s_idx, sc in enumerate(S.training_scenes(steps - start_step, start=start_step), start=start_step):
            v = prepare(cfg, S, self.A, sc, cfg['p_min_train'], self.cal)
            if self.iso_batch:
                sim = S.live.gen.all_rs()[0].sim
                v['iso'] = ISO.prepare(sim, v['frames'].shape[-1], self.A, self.cal, cfg,
                                       seed + 0x71a1 + s_idx * 0x9e3779b1, self.iso_batch)
            v['step'] = s_idx
            yield s_idx, v

    def _lambdas(self, raw_net, step, cfg):
        return slow_slope_lambdas(raw_net, step, cfg)

    def step_loss(self, net, raw_net, v, cfg):
        step = int(v.get('step', 0)); self.cur_step = step
        iso = v.get('iso')
        if iso is None:
            fd, ho = net(v['frames'], v['rn2'], v['det'], v['S'])
        else:
            fd, ho, iso_ho = ISO.mixed_forward(net, v, iso)
        loss, parts = HI.hybrid_loss(fd, ho, v, self.w, None, None, self.slope_cfg, map_norm=cfg['map_norm'])
        o = HI.matched_outputs(ho, v)
        sc = self.slope_cfg
        # Call DDP-reduced binned_slope unconditionally across ranks (handles len(ie) < 2 without collective deadlock)
        slope, ok = DI.binned_slope(o['I'], v['It'], sc['bins'], int(sc['min_count']), reduce=True, norm=sc['norm'],
                                    floor=float(sc['floor']), return_slopes=True)
        ls = step_slow_slope_controller(raw_net, slope, ok, step, cfg)
        loss = loss + ls
        parts['slope_loss'] = float(ls.detach())
        if self.stage == 'solve':
            lpos, ppos = self._solve_loss(o, v, cfg)
            parts.update(ppos, stage1=float(loss.detach()))
            loss = lpos + float(cfg.get('w_anchor', 0.5))*loss
            if iso is not None and len(iso['ie']):
                err2 = ISO.errors(iso_ho, iso, cfg, training=True)
                aux = (err2 / iso['var']).mean()
                parts.update(iso_loss=float(aux.detach()), dense_loss=float(loss.detach()))
                loss = self._blend(loss, aux)
        if not torch.isfinite(loss):
            raise ValueError('non-finite loss')
        parts.update({f'lam_b{i}': float(x) for i, x in enumerate(raw_net.slope_lambda.tolist())})
        return loss, dict(parts, nll=float(loss.detach()))

    def _blend(self, dense, isolated):
        f = self.cfg['iso_fraction']
        return (1 - f) * dense + f * self.cfg['iso_weight'] * isolated

    def _solve_loss(self, o, v, cfg):
        """Stage-2 production-solve loss through widefield_diff.solve_emitters_diff:
        0.5 * ((r_pm - xy_true) / clamp(s_cal.detach(), min=sig_floor))^2 on right-fringe matched rows."""
        import math
        from simcode.position_solve import widefield_diff as WD
        from .direct_solve import fringe_error
        from . import eval_position as EP
        n = len(v['ie'])
        if n < 2:
            return o['I'].sum()*0.0, dict(pos_loss=float('nan'), wrong_fringe=0.0)
        ms = int(cfg.get('max_solve') or 0)
        if ms and n > ms:
            sel = torch.randperm(n, device=o['I'].device)[:ms]
        else:
            sel = slice(None)
        I = o['I'][sel, :, 0].float()
        L = o['L'][sel].float()
        Cpl = o['Cpl'][sel].float()
        pos_det = v['pos_det'][sel].float()
        lsig = v['lsig'][sel].float()
        pt = v['pt'][sel].float()
        xyt = v['pos_true'][sel, :2].float()
        cal = dict(EP.DEFAULT_CAL, cmult=float(cfg.get('solve_cmult', 0.15)))
        so = WD.solve_emitters_diff(
            dict(I=I, L=L, C=Cpl, x=pos_det[:, 0], y=pos_det[:, 1], lsxy=lsig),
            pt, torch.arange(len(I), device=I.device), cal,
            kin=cfg.get('solve_kin', 'average'), polish=int(cfg.get('solve_polish', 3)),
        )
        r = so['r']
        s_cal = so['s_cal'].detach().clamp(min=float(cfg.get('solve_sig_floor', 0.02)))
        with torch.no_grad():
            fin = torch.isfinite(r).all(1) & torch.isfinite(s_cal).all(1)
            wf = fringe_error(pt, r.detach() - xyt) > math.pi
            use = fin & ~wf
        if int(use.sum()) < 2:
            return r.sum()*0.0, dict(pos_loss=float('nan'), wrong_fringe=float(wf.float().mean()))
        err = (r[use] - xyt[use]) / s_cal[use]
        lpos = 0.5 * err.pow(2).sum(1).mean()
        return lpos, dict(pos_loss=float(lpos.detach()), wrong_fringe=float(wf.float().mean()))

    @torch.no_grad()
    def evaluate(self, net, val_data):
        was = net.training
        net.eval()
        acc, parts, mp = {}, [], {'bg': [], 'em': [], 'own': []}
        for v in val_data:
            fd, ho = net(v['frames'], v['rn2'], v['det'], v['S'])
            ie = v['ie']
            _, pp = HI.hybrid_loss(fd, ho, v, self.w, None, None, dict(self.slope_cfg, reduce=False), map_norm=self.cfg['map_norm'])
            parts.append(dict(pp, n=len(ie)))
            var = HI.pixel_var(v)
            mp['bg'].append(((fd['bg'] - v['bg_t'])**2/var).mean().item())
            mp['em'].append(((fd['em'] - v['em_t'])**2/var).mean().item())
            if len(ie) < 1:
                continue
            K = ho['own'].shape[-1]
            vs = DI.gather_patches(var[:, :, None], v['det']['b'][ie], v['det']['ctr'][ie][:, None], K)[0][:, :, 0]
            vm = ho['valid'][ie].float()[:, None]
            mp['own'].append(((((ho['own'][ie] - v['own_t'][ie])**2/vs.clamp(min=1.))*vm).sum().item()/max(float(vm.sum())*6, 1.)))
            o = HI.matched_outputs(ho, v)
            n = len(ie)
            z = DI.forward_subst(DI.marginal_chol(o), (v['It'] - o['I']).reshape(n, -1))
            c = lambda t: t.float().cpu().numpy()
            rec = dict(E=c(o['I']), Tt=c(v['It']), SIG=c(o['sig']), ZM=c((z**2).sum(1)), NI=c(v['Ni']), ANG=c(v['ang']),
                       PHI=(v['pt'][..., 0]*v['pos_true'][:, None, 0] + v['pt'][..., 1]*v['pos_true'][:, None, 1] - v['pt'][..., 2]).double().cpu().numpy())
            if 'cats' in v:
                rec.update(NN=c(v['cats']['nn']), D2=c(v['cats']['d2']))
            if self.val_solve:
                from . import eval_position as EP
                cal_p = dict(EP.DEFAULT_CAL, cmult=float(self.cfg.get('solve_cmult', 0.15)))
                os_ = EP.solve_input(o['I'][:, :, 0], o['L'], o['Cpl'], v['pos_det'], v['lsig'])
                so = EP.production_solve(os_, v['pt'], cal_p)
                rec.update(POS_R=c(so['r']), POS_S=c(so['s_cal']), POS_XYT=c(v['pos_true'][:, :2]),
                           POS_PT=c(v['pt']), POS_ON=c(v['cats']['on_all']) if 'cats' in v else np.ones(n, np.float32))
                if 'cbd' in v:
                    rec['POS_CBD'] = c(v['cbd'])
            for k, x in rec.items():
                acc.setdefault(k, []).append(x)
        iso_metrics = ISO.evaluate(net, self.iso_val, self.cfg) if self.iso_batch else {}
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
            res[f'map_{k}_noise_rms'] = float(np.sqrt(np.mean(x))) if x else float('nan')
        E, Tt = D['E'], D['Tt']
        K = E.shape[1]*E.shape[2]
        tm = max(float(Tt.mean()), 1e-9)
        ws, wt = E.sum((1, 2)), Tt.sum((1, 2))
        from .train_direct import fraction_slope
        res.update(n=int(len(E)), I_rel_bias=float((E - Tt).mean()/tm), I_rel_rmse=float(np.sqrt(((E - Tt)**2).mean())/tm),
                   sum_rel_rmse=float(np.sqrt(((ws - wt)**2).mean())/max(wt.mean(), 1e-9)), I_z_sd=float(((E - Tt)/D['SIG']).std()),
                   mahal2_dof=float(D['ZM'].mean()/K), fraction_slope=fraction_slope(E.reshape(len(E), -1), Tt.reshape(len(Tt), -1)))
        ra = ws/np.maximum(wt, 1e-9)
        res['sum_ratio_median'] = float(np.median(ra)); res['sum_ratio_lt02'] = float(np.mean(ra < 0.2))
        res['own_outside_support_share'] = float(1 - wt.sum()/max(D['NI'].sum(), 1e-9))
        if 'NN' in D:
            for nm, m in (('iso8', D['NN'] > 8), ('nn4', D['NN'] > 4), ('crowd4', D['NN'] <= 4), ('pair15', D['D2'] < 1.5)):
                if m.sum() >= 10:
                    res[f'I_rel_rmse_{nm}'] = float(np.sqrt(((E[m] - Tt[m])**2).mean())/max(float(Tt[m].mean()), 1e-9))
                    res[f'n_{nm}'] = int(m.sum())
        _, sl = DI.binned_slope(torch.as_tensor(E), torch.as_tensor(Tt), self.slope_cfg['bins'], int(self.slope_cfg['min_count']), reduce=False,
                                norm=self.slope_cfg['norm'], floor=float(self.slope_cfg['floor']))
        res.update({f'slope_b{i}': float(x) for i, x in enumerate(sl.tolist())})
        rt, _ = DI.binned_sum_ratio(torch.as_tensor(E), torch.as_tensor(Tt), self.slope_cfg['bins'], 1, reduce=False)
        res.update({f'ratio_b{i}': float(x) for i, x in enumerate(rt.tolist())})
        ctl = self.ctl_net
        res.update({f'lam_b{i}': float(x) for i, x in enumerate(ctl.slope_lambda.tolist())})
        res.update({f'slope_ema_b{i}': float(x) for i, x in enumerate(ctl.slope_ema.tolist())})
        from .eval_direct import sim_depth_phase
        me, _, ne = sim_depth_phase(E[:, :, 0], D['ANG'], D['PHI'])
        mt, _, nt = sim_depth_phase(Tt[:, :, 0], D['ANG'], D['PHI'])
        ok = ne > 0.25*nt
        res['depth_bias'] = float(np.mean((me - mt)[ok]))
        if 'POS_R' in D:
            px_nm = float(self.cfg.get('px_nm', 108.33))
            e = D['POS_R'] - D['POS_XYT']
            s_c = np.maximum(D['POS_S'], float(self.cfg.get('solve_sig_floor', 0.02)))
            ptm = D['POS_PT']
            wf = np.abs(ptm[..., 0]*e[:, None, 0] + ptm[..., 1]*e[:, None, 1]).max(1) > np.pi
            fin = np.isfinite(e).all(1) & np.isfinite(D['POS_S']).all(1)
            use = fin & ~wf
            on = fin & (D['POS_ON'] > 0.5)
            res['pos_xy_rmse_nm'] = float(np.sqrt((e[fin]**2).sum(1).mean()/2)*px_nm) if fin.any() else float('nan')
            res['pos_xy_rmse_on_nm'] = float(np.sqrt((e[on]**2).sum(1).mean()/2)*px_nm) if on.any() else float('nan')
            res['pos_bias_x_nm'] = float(e[fin, 0].mean()*px_nm) if fin.any() else float('nan')
            res['pos_bias_y_nm'] = float(e[fin, 1].mean()*px_nm) if fin.any() else float('nan')
            res['pos_cal_z_rms'] = float(np.sqrt(((e[fin]/s_c[fin])**2).mean())) if fin.any() else float('nan')
            res['pos_wrong_fringe'] = float(wf[fin].mean()) if fin.any() else float('nan')
            if 'POS_CBD' in D:
                okb = fin & np.isfinite(D['POS_CBD']).all((1, 2))
                if okb.any():
                    bd = np.sqrt(np.trace(D['POS_CBD'][okb], axis1=1, axis2=2).mean()/2)*px_nm
                    res['pos_bound_det_nm'] = float(bd)
                    res['pos_ratio_bound_det'] = float(np.sqrt((e[okb]**2).sum(1).mean()/2)*px_nm / bd)
            if self.stage == 'solve' and use.sum() >= 2:
                res['val_pos_loss'] = float(0.5*((e[use]/s_c[use])**2).sum(1).mean())
                res['val_pos_nll'] = float((0.5*(e[use]/s_c[use])**2 + np.log(s_c[use])).sum(1).mean())
                res['val_stage1'] = res['val_nll']
                res['val_nll'] = res['val_pos_nll'] + float(self.cfg.get('w_anchor', 0.5))*res['val_stage1']
        if iso_metrics:
            res.update(iso_metrics, val_dense_nll=res['val_nll'])
            if 'iso_loss' in iso_metrics:
                res['val_nll'] = self._blend(res['val_dense_nll'], res['iso_loss'])
        update_slope_freeze(net, ctl, res, self.cur_step, self.cfg)
        return res

    def format_eval(self, step, dt, lr, tr_nll, ev_best, ev_raw, ev_ema):
        g = lambda k: ev_best.get(k, float('nan'))
        r = lambda k: ev_raw.get(k, float('nan'))
        j = lambda pre, f, d=ev_best: ','.join(f'{d.get(k, float("nan")):{f}}' for k in sorted(k for k in d if k.startswith(pre)))
        return (f'step {step:6d} ({dt:.3f}s) lr={lr:.1e} tr={tr_nll:.3f} val={ev_best["val_nll"]:.3f} (raw={ev_raw["val_nll"]:.3f} '
                f'ema={ev_ema["val_nll"]:.3f}) jnll={g("val_joint_nll"):.3f} I_rms={g("I_rel_rmse"):.3f} [iso8 {g("I_rel_rmse_iso8"):.3f} '
                f'nn4 {g("I_rel_rmse_nn4"):.3f} crowd4 {g("I_rel_rmse_crowd4"):.3f} pair {g("I_rel_rmse_pair15"):.3f}] sum_rms={g("sum_rel_rmse"):.3f} '
                f'I_bias={g("I_rel_bias"):+.3f} mahal={g("mahal2_dof"):.3f} fslope={g("fraction_slope"):.3f} slope_bins=[{j("slope_b", ".2f")}] '
                f'lam=[{j("lam_b", ".2f", ev_raw)}] frozen={int(r("ctl_frozen"))} ratio_med={g("sum_ratio_median"):.3f} lt02={g("sum_ratio_lt02"):.3f} '
                f'maps(bg/em/own noise rms)={g("map_bg_noise_rms"):.3f}/{g("map_em_noise_rms"):.3f}/{g("map_own_noise_rms"):.3f} '
                f'depth_bias={g("depth_bias"):+.3f}'
                + (f' | pos_rmse={g("pos_xy_rmse_nm"):.2f}nm (on={g("pos_xy_rmse_on_nm"):.2f}) bias={g("pos_bias_x_nm"):+.2f}/{g("pos_bias_y_nm"):+.2f}nm '
                   f'ratio+det={g("pos_ratio_bound_det"):.3f} z_rms={g("pos_cal_z_rms"):.2f} wf={g("pos_wrong_fringe"):.3f}'
                   if self.val_solve else '')
                + (f' | isolated={g("iso_n")}/{g("iso_total")} RMSE/CRLB={g("iso_ratio"):.3f} '
                   f'bins=[{",".join(format(g(f"iso_ratio_b{i}"), ".2f") for i in range(4))}]' if self.iso_batch else ''))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--batch', type=int); ap.add_argument('--out')
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS, **json.loads(Path(a.config).read_text()))
    for k in ('steps', 'batch', 'out'):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    cfg.setdefault('title', f'int framewise-{Path(cfg["out"]).name}')
    run_intensity_training(FramewiseIntensityTask(), cfg)


if __name__ == '__main__':
    main()
