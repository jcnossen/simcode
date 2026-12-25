"""Trainer of the 4Pi framewise 3-map intensity estimator (framewise_int_4pi.FramewiseIntNet4Pi, arch 'framewise_int_4pi')
in the unified intensity trainer (train_loop.run_intensity_training; single GPU or DDP via torchrun).

Mirrors train_framewise.py (TIRF-SIM) identically:
  - Unbiased 3-map loss (observed 3x3-smoothed pixel_var, pix=0, matched-only own with map_norm='sum', matched-only oth, fp=0)
  - Full 24x24 Cholesky + 24x3 position-coupling Gaussian NLL (direct_int.nll_int)
  - Scheduled slow per-bin fraction-slope controller with safety freeze and persisted pre_rms / ctl_frozen buffers
  - Validation splits (isolated nn>6 px / crowded nn<=6 px) plus separate SIM-frame and 4Pi-channel slope diagnostics.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from simcode.channels.front import nn_dist
from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector.sim4pi import Sim4Pi
from . import direct_int as DI
from . import framewise_int_4pi as F4
from .emitter_net import save_intensity_net
from .train_fourpi_direct import _slope_terms
from .train_framewise import slope_schedule
from .train_loop import run_intensity_training

DEFAULTS = dict(
    seed=20261209, batch=8, val_batch=8, val_batches=12, size=64, halo=0, label_min=150., photon_label='detected',
    model={}, steps=20000, lr=5e-4, min_lr=1.5e-5, lr_schedule='cosine', warmup=500, weight_decay=1e-4, grad_clip=1.0,
    ema_decay=0.995, p_min_train=0.3, p_val=0.5, log_every=250, ckpt_every=500, save_every=2000, resume=True,
    sigma_scale=None, weights={}, slope_mode='slow', w_slope=0.8, slope_start=2000, slope_ramp=2000,
    slope_gain=0.01, slope_every=10, slope_ema_beta=0.99, slope_tol=0.03, slope_lam_min=0.2, slope_lam_max=5.0,
    freeze_lt02=0.03, freeze_rms_rise=0.15, map_norm='sum', slope_bins=list(DI.SLOPE_BINS), slope_min_count=32,
    slope_norm='est', slope_floor=0.1, keep_checkpoints=True, init_from=None,
    rn_maps=None, rn_map_prob=0.85, bright_jit=0.0,
    # Stage-2 differentiable 3D 4Pi-SIMFLUX position-solve fine-tuning (1:1 mirror of train_framewise.py)
    stage='maps', val_solve=False, w_anchor=0.5, max_solve=512,
    solve_mode='auto', solve_iters=20, solve_coh=1.0, solve_zstarts=(-0.5, 0.0, 0.5),
    solve_sig_floor_xy=0.02, solve_sig_floor_z=0.002, px_nm=108.33,
)


def build_flat_solver_bank(S, coh=1.0):
    """Build a single batched K=1 flat-sum FourPiSolve containing all PSF variants in S.sim.luts
    (tabs_bank [4, n_psf*12, nz, ny, nx] per angle -> 1 batched grid_sample for all LUTs & channels)."""
    from simcode.position_solve.fourpi import FourPiSolve
    zr = tuple(S.args.get('sim', {}).get('zlut', (-0.6, 0.6)))
    bank = []
    luts_a1 = getattr(S.sim, 'luts_a1', None)
    for i, lut in enumerate(S.sim.luts):
        sv = FourPiSolve(lut, (('flat', 0.0),), P=int(S.sim.P), dev=S.device, zr=zr)
        sv.coh_scale = float(coh)
        sv.luts_angle = None if luts_a1 is None else [lut, luts_a1[i]]
        sv.build_flat_tables()
        bank.append(sv)
    sv0 = bank[0]
    nA = len(sv0.tabs_angle)
    n_psf = len(bank)
    nz, ny, nx = sv0.tabs_angle[0].shape[-3:]
    sv0.tabs_bank = [
        torch.stack([sv.tabs_angle[a][:, :12] for sv in bank], dim=1)
        .reshape(4, n_psf * 12, nz, ny, nx).contiguous()
        for a in range(nA)
    ]
    sv0._tabs_bank_npsf = n_psf
    return [sv0]


def _solve_4pi_batch(sv_bank, o, v, sel, cfg, diff=True):
    """Run FourPiSolve.solve_flat_diff (batched across all scene lut_i in a single call when tabs_bank is packed)."""
    from simcode.position_solve.fourpi_diff import solve_flat_diff
    I = o['I'][sel].float()[..., None]                                                    # [m, T, 4, 1]
    Lb = o['L'][sel].float()                                                              # [m, 24, 24]
    Cpl = o['Cpl'][sel].float()                                                           # [m, 24, 3]
    dxy = v['dxy'][sel].float()
    z = v['pos_det'][sel, 2].float()
    ls = v['lsig'][sel].float()
    Phi0 = v['Phi0'][sel].float()
    doff = v['doff'][sel].float()
    m_dep = v['m_dep'][sel].float()
    psi = v['psi_local'][sel].float()
    k2 = v['k2'][sel].float()
    delta = v['delta'][sel].float()
    lut_i = v['lut_i'][sel].long() if 'lut_i' in v else torch.zeros(len(I), device=I.device, dtype=torch.long)
    mode = str(cfg.get('solve_mode', 'auto'))
    iters = int(cfg.get('solve_iters', 20))
    zstarts = tuple(float(x) for x in cfg.get('solve_zstarts', (-0.5, 0.0, 0.5)))

    n = len(I)
    if n == 0:
        z3 = I.new_zeros((0, 3))
        return dict(th=z3, sig=z3)
    if len(sv_bank) == 1:
        oi = dict(Y=I, Lb=Lb, C=Cpl, dxy=dxy, z=z, ls=ls, k2=k2, delta=delta)
        sv = sv_bank[0]
        if getattr(sv, 'tabs_bank', None) is not None:
            oi['lut_i'] = lut_i.clamp(0, int(sv._tabs_bank_npsf) - 1)
        if diff:
            return solve_flat_diff(sv, oi, Phi0, doff, m_dep, psi, mode=mode, iters=iters, zstarts=zstarts)
        with torch.no_grad():
            return solve_flat_diff(sv, oi, Phi0, doff, m_dep, psi, mode=mode, iters=iters, zstarts=zstarts)

    ths, sigs, idxs = [], [], []
    uniq = torch.unique(lut_i).tolist()
    for li in uniq:
        idx = torch.nonzero(lut_i == int(li), as_tuple=False).reshape(-1)
        oi = dict(Y=I[idx], Lb=Lb[idx], C=Cpl[idx], dxy=dxy[idx], z=z[idx], ls=ls[idx],
                  k2=k2[idx], delta=delta[idx])
        sv = sv_bank[min(int(li), len(sv_bank) - 1)]
        if diff:
            r = solve_flat_diff(sv, oi, Phi0[idx], doff[idx], m_dep[idx], psi[idx],
                                mode=mode, iters=iters, zstarts=zstarts)
        else:
            with torch.no_grad():
                r = solve_flat_diff(sv, oi, Phi0[idx], doff[idx], m_dep[idx], psi[idx],
                                    mode=mode, iters=iters, zstarts=zstarts)
        ths.append(r['th'])
        sigs.append(r['sig'])
        idxs.append(idx)
    perm = torch.cat(idxs, 0)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n, device=perm.device)
    return dict(th=torch.cat(ths, 0)[inv], sig=torch.cat(sigs, 0)[inv])


def make_sim4pi(cfg, seed, batch):
    from simcode.detector.sim4pi import load_args
    a = json.loads(json.dumps(load_args(cfg['live'])))
    if cfg.get('rn_maps'):
        a.setdefault('sim', {})['rn_maps'] = list(cfg['rn_maps']) if isinstance(cfg['rn_maps'], (list, tuple)) else [cfg['rn_maps']]
    if float(cfg.get('bright_jit', 0.0)) > 0:
        a.setdefault('sample', {})['bright_jit'] = float(cfg['bright_jit'])
    if cfg.get('rn_maps') and 'rn_map_prob' in cfg:
        a.setdefault('sample', {})['rn_map_prob'] = float(cfg['rn_map_prob'])
    return Sim4Pi(a, seed, batch, size=cfg['size'], halo=cfg['halo'],
                  label_min=cfg['label_min'], photon_label=cfg['photon_label'], need_bg=False)


class Framewise4PiTask:
    weight_stem = 'framewise_int_4pi'
    use_tensorboard = True
    stage = 'maps'
    val_solve = False
    sv_val_bank = None
    sv_train_bank = None

    def setup(self, cfg, di):
        dev = di['dev']
        self.cfg = cfg
        self.A, _ = load_base(cfg['base'], dev)
        self.cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
        net = F4.FramewiseIntNet4Pi(**cfg['model']).to(dev)
        if cfg.get('init_from'):
            from .emitter_net import load_intensity_net
            n0, _ = load_intensity_net(cfg['init_from'], dev='cpu')
            if n0.kwargs() != net.kwargs():
                raise ValueError(f'init_from model {n0.kwargs()} != {net.kwargs()}')
            net.load_state_dict(n0.state_dict())
        self.slope_cfg = dict(bins=cfg['slope_bins'], min_count=cfg['slope_min_count'],
                              norm=cfg['slope_norm'], floor=cfg['slope_floor'])
        self.w = dict(cfg.get('weights') or {})
        self.keep = bool(cfg.get('keep_checkpoints', True))
        self.stage = str(cfg.get('stage', 'maps'))
        self.val_solve = bool(cfg.get('val_solve', False)) or (self.stage == 'solve')
        self.sv_val_bank = None
        self.sv_train_bank = None
        self.ctl_net = net
        self.cur_step = 0
        meta = dict(arch='framewise_int_4pi', wls_free=True, model=net.kwargs(), init_from=cfg.get('init_from'),
                    stage=self.stage, base=cfg['base'], sigma_scale=cfg.get('sigma_scale'), live=cfg['live'], modality='fourpi',
                    p_val=cfg['p_val'], photon_label=cfg['photon_label'], label_min=cfg['label_min'],
                    units='I [T, C]: photoelectrons of the emitter inside the K x K native support per frame and channel')
        return net, meta

    def save_weights(self, path, net, meta):
        save_intensity_net(path, net, meta)
        if self.keep and path.name == f'{self.weight_stem}_ema.pt' and 'step' in meta:
            ck = path.parent / 'ckpts'
            ck.mkdir(exist_ok=True)
            save_intensity_net(ck / f'{self.weight_stem}_ema_step{int(meta["step"]):06d}.pt', net, meta)

    def build_val_data(self, cfg, di):
        S = make_sim4pi(cfg, int(cfg['seed']) + 7, int(cfg.get('val_batch', cfg['batch'])))
        if self.val_solve and self.sv_val_bank is None:
            self.sv_val_bank = build_flat_solver_bank(S, coh=float(cfg.get('solve_coh', 1.0)))
        K = int(cfg['model'].get('K', 17))
        out = []
        for sc in S.scenes(int(cfg['val_batches']), seed=int(cfg['seed']) + 7):
            v = F4.prepare_4pi(S, self.A, sc, cfg['p_val'], K, self.cal)
            if len(v['ie']):
                det = v['det']
                dd = nn_dist(det['b'], det['ctr'][:, 0, 0], det['ctr'][:, 0, 1])
                v['nn'] = dd[v['ie']]
            out.append(v)
        return out

    def train_stream(self, cfg, di, start_step, steps):
        S = make_sim4pi(cfg, int(cfg['seed']) + di['rank'] * 100003, cfg['batch'])
        if self.stage == 'solve' and self.sv_train_bank is None:
            self.sv_train_bank = build_flat_solver_bank(S, coh=float(cfg.get('solve_coh', 1.0)))
        K = int(cfg['model'].get('K', 17))
        for s_idx, sc in enumerate(S.training_scenes(steps - start_step, start=start_step), start=start_step):
            v = F4.prepare_4pi(S, self.A, sc, cfg['p_min_train'], K, self.cal)
            v['step'] = s_idx
            yield s_idx, v

    def _lambdas(self, raw_net, step, cfg):
        lam = raw_net.slope_lambda
        if bool(raw_net.ctl_frozen > 0) or float(cfg['w_slope']) <= 0:
            return lam if float(cfg['w_slope']) > 0 else lam * 0.
        end = int(cfg['slope_start']) + int(cfg['slope_ramp'])
        if step < end or cfg['slope_mode'] == 'fixed':
            lam.fill_(slope_schedule(step, cfg))
        return lam

    def step_loss(self, net, raw_net, v, cfg):
        step = int(v.get('step', 0)); self.cur_step = step
        fd, ho = net(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
        loss, parts = F4.hybrid_loss_4pi(fd, ho, v, self.w, map_norm=cfg['map_norm'])
        o = F4.matched_outputs_4pi(ho, v)
        sc = self.slope_cfg
        slope, ok = DI.binned_slope(o['I'], v['It'], sc['bins'], int(sc['min_count']), reduce=True,
                                    norm=sc['norm'], floor=float(sc['floor']), return_slopes=True)
        with torch.no_grad():
            lam = self._lambdas(raw_net, step, cfg)
            beta = float(cfg['slope_ema_beta'])
            sd = slope.detach()
            ema = raw_net.slope_ema
            upd = ok & torch.isfinite(sd)
            first = upd & torch.isnan(ema)
            ema.copy_(torch.where(first, sd, torch.where(upd, beta * ema + (1 - beta) * sd, ema)))
            end = int(cfg['slope_start']) + int(cfg['slope_ramp'])
            if (cfg['slope_mode'] == 'slow' and step >= end and step % int(cfg['slope_every']) == 0
                    and not bool(raw_net.ctl_frozen > 0) and float(cfg['w_slope']) > 0):
                dl = float(cfg['slope_gain']) * ((ema - 1).abs() - float(cfg['slope_tol']))
                lam.copy_(torch.where(torch.isfinite(ema),
                                      (lam + dl).clamp(float(cfg['slope_lam_min']), float(cfg['slope_lam_max'])), lam))
        ls = (lam.detach().clone() * (slope - 1.) ** 2 * ok).sum() / ok.sum().clamp(min=1)
        loss = loss + ls
        parts['slope_loss'] = float(ls.detach())
        if self.stage == 'solve':
            lpos, ppos = self._solve_loss(o, v, cfg)
            parts.update(ppos, stage1=float(loss.detach()))
            loss = lpos + float(cfg.get('w_anchor', 0.5)) * loss
        if not torch.isfinite(loss):
            raise ValueError('non-finite loss')
        parts.update({f'lam_b{i}': float(x) for i, x in enumerate(raw_net.slope_lambda.tolist())})
        return loss, dict(parts, nll=float(loss.detach()))

    def _solve_loss(self, o, v, cfg):
        """Stage-2 3D position-solve loss through fourpi_diff.solve_flat_diff:
        0.5 * sum_{d=x,y,z} ((th_d - xyz_true_d) / clamp(sig_d.detach(), min=floor_d))^2 on right-fringe/lobe matched rows."""
        n = len(v['ie'])
        if n < 2 or not self.sv_train_bank:
            return o['I'].sum() * 0.0, dict(pos_loss=float('nan'), wf_xy=0.0, wf_z=0.0)
        ms = int(cfg.get('max_solve') or 0)
        if ms and n > ms:
            sel = torch.randperm(n, device=o['I'].device)[:ms]
        else:
            sel = slice(None)
        so = _solve_4pi_batch(self.sv_train_bank, o, v, sel, cfg, diff=True)
        r = so['th']                                                                      # [m, 3]
        f_xy = float(cfg.get('solve_sig_floor_xy', 0.02))
        f_z = float(cfg.get('solve_sig_floor_z', 0.002))
        fl = r.new_tensor([f_xy, f_xy, f_z])
        s_cal = torch.maximum(so['sig'].detach(), fl)
        xyzt = v['pos_true_local'][sel].float()
        k2 = v['k2'][sel].float()
        with torch.no_grad():
            e = r.detach() - xyzt
            fin = torch.isfinite(r).all(1) & torch.isfinite(s_cal).all(1)
            wf_xy = (k2[:, :, 0] * e[:, None, 0] + k2[:, :, 1] * e[:, None, 1]).abs().amax(1) > math.pi
            wf_z = e[:, 2].abs() > 0.125
            use = fin & ~wf_xy & ~wf_z
        if int(use.sum()) < 2:
            return r.sum() * 0.0, dict(pos_loss=float('nan'),
                                       wf_xy=float(wf_xy.float().mean()), wf_z=float(wf_z.float().mean()))
        err = (r[use] - xyzt[use]) / s_cal[use]
        lpos = 0.5 * err.pow(2).sum(1).mean()
        return lpos, dict(pos_loss=float(lpos.detach()),
                          wf_xy=float(wf_xy.float().mean()), wf_z=float(wf_z.float().mean()))

    @torch.no_grad()
    def evaluate(self, net, val_data):
        was = net.training
        net.eval()
        acc, parts, mp = {}, [], {'bg': [], 'em': [], 'own': []}
        for v in val_data:
            fd, ho = net(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
            ie = v['ie']
            _, pp = F4.hybrid_loss_4pi(fd, ho, v, self.w, map_norm=self.cfg['map_norm'])
            parts.append(dict(pp, n=len(ie)))
            var = F4.pixel_var_4pi(v)
            mp['bg'].append(((fd['bg'] - v['bg_t']) ** 2 / var).mean().item())
            mp['em'].append(((fd['em'] - v['em_t']) ** 2 / var).mean().item())
            if len(ie) < 1:
                continue
            B, T, C, H, W = var.shape
            K = ho['own'].shape[-1]
            ch = torch.arange(C, device=var.device)
            bc = (v['det']['b'][ie][:, None] * C + ch[None]).reshape(len(ie) * C)
            vs, _ = F4.gather_cl(var.permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W), bc,
                                 v['det']['ctr'][ie].reshape(len(ie) * C, 2), K)
            vs = vs.reshape(len(ie), C, T, K, K).permute(0, 2, 1, 3, 4)
            vm = ho['valid'][ie].float()[:, None]
            mp['own'].append(((((ho['own'][ie] - v['own_t'][ie]) ** 2 / vs.clamp(min=1.)) * vm).sum().item()
                              / max(float(vm.sum()) * T, 1.)))
            o = F4.matched_outputs_4pi(ho, v)
            n = len(ie)
            z = DI.forward_subst(DI.marginal_chol(o), (v['It'] - o['I']).reshape(n, -1))
            L_m = o['L'].float()
            ev = torch.linalg.eigvalsh(L_m @ L_m.transpose(-1, -2)).clamp(min=1e-6).sqrt()
            c = lambda t: t.float().cpu().numpy()
            rec = dict(E=c(o['I']), Tt=c(v['It']), SIG=c(o['sig']), ZM=c((z ** 2).sum(1)), NI=c(v['Ni']),
                       EMIN=c(ev[:, 0]), COND=c(ev[:, -1] / ev[:, 0]))
            if 'nn' in v:
                rec['NN'] = c(v['nn'])
            if self.val_solve and self.sv_val_bank:
                so = _solve_4pi_batch(self.sv_val_bank, o, v, slice(None), self.cfg, diff=False)
                rec.update(POS_R=c(so['th']), POS_S=c(so['sig']), POS_XYZT=c(v['pos_true_local']),
                           POS_K2=c(v['k2']), POS_ON=c(v['on_all']) if 'on_all' in v else np.ones(n, np.float32))
            for k, x in rec.items():
                acc.setdefault(k, []).append(x)
        if was:
            net.train()
        D = {k: np.concatenate(x) for k, x in acc.items()}
        w = np.array([p['n'] for p in parts], float)
        avg = lambda k: float(np.nansum([p.get(k, np.nan) * wi for p, wi in zip(parts, w)]) / max(w.sum(), 1))
        res = {f'val_{k}': avg(k) for k in ('map_bg', 'map_em', 'map_own', 'map_oth', 'map_fp', 'pix_nll', 'joint_nll')}
        W = self.w
        res['val_nll'] = (res['val_joint_nll'] * float(W.get('nll', 1.))
                          + sum(float(W.get(k, 1.)) * res[f'val_map_{k}'] for k in ('bg', 'em', 'own', 'oth'))
                          + float(W.get('fp', 0.)) * res.get('val_map_fp', 0.0)
                          + float(W.get('pix', 0.)) * res['val_pix_nll'])
        for k, x in mp.items():
            res[f'map_{k}_noise_rms'] = float(np.sqrt(np.mean(x))) if x else float('nan')
        E, Tt = D['E'], D['Tt']
        M = E.shape[1] * E.shape[2]
        tm = max(float(Tt.mean()), 1e-9)
        ws, wt = E.sum((1, 2)), Tt.sum((1, 2))
        from .train_direct import fraction_slope
        res.update(n=int(len(E)), I_rel_bias=float((E - Tt).mean() / tm),
                   I_rel_rmse=float(np.sqrt(((E - Tt) ** 2).mean()) / tm),
                   sum_rel_rmse=float(np.sqrt(((ws - wt) ** 2).mean()) / max(wt.mean(), 1e-9)),
                   I_z_sd=float(((E - Tt) / D['SIG']).std()), mahal2_dof=float(D['ZM'].mean() / M),
                   fraction_slope=fraction_slope(E.reshape(len(E), -1), Tt.reshape(len(Tt), -1)))
        _, sim_sl, ch_sl = _slope_terms(torch.as_tensor(E), torch.as_tensor(Tt), 0.0)
        res['sim_slope'] = float(sim_sl)
        res['ch_slope'] = float(ch_sl)
        ra = ws / np.maximum(wt, 1e-9)
        res['sum_ratio_median'] = float(np.median(ra))
        res['sum_ratio_lt02'] = float(np.mean(ra < 0.2))
        res['own_outside_support_share'] = float(1 - wt.sum() / max(D['NI'].sum(), 1e-9))
        br = wt > 1500
        if br.sum() >= 10:
            res['L_eig_min_br'] = float(np.median(D['EMIN'][br]))
            res['L_cond_br'] = float(np.median(D['COND'][br]))
        else:
            res['L_eig_min_br'] = float(np.median(D['EMIN']))
            res['L_cond_br'] = float(np.median(D['COND']))
        if 'NN' in D:
            for nm, m in (('iso6', D['NN'] > 6), ('crowd6', D['NN'] <= 6)):
                if m.sum() >= 10:
                    res[f'I_rel_rmse_{nm}'] = float(np.sqrt(((E[m] - Tt[m]) ** 2).mean()) / max(float(Tt[m].mean()), 1e-9))
                    res[f'n_{nm}'] = int(m.sum())
        _, sl = DI.binned_slope(torch.as_tensor(E), torch.as_tensor(Tt), self.slope_cfg['bins'],
                                int(self.slope_cfg['min_count']), reduce=False,
                                norm=self.slope_cfg['norm'], floor=float(self.slope_cfg['floor']))
        res.update({f'slope_b{i}': float(x) for i, x in enumerate(sl.tolist())})
        ctl = self.ctl_net
        res.update({f'lam_b{i}': float(x) for i, x in enumerate(ctl.slope_lambda.tolist())})
        res.update({f'slope_ema_b{i}': float(x) for i, x in enumerate(ctl.slope_ema.tolist())})
        if 'POS_R' in D:
            px_nm = float(self.cfg.get('px_nm', 108.33))
            e = D['POS_R'] - D['POS_XYZT']
            f_xy = float(self.cfg.get('solve_sig_floor_xy', 0.02))
            f_z = float(self.cfg.get('solve_sig_floor_z', 0.002))
            s_c = np.maximum(D['POS_S'], np.array([f_xy, f_xy, f_z], dtype=np.float32))
            k2 = D['POS_K2']
            wf_xy = np.abs(k2[:, :, 0] * e[:, None, 0] + k2[:, :, 1] * e[:, None, 1]).max(1) > np.pi
            wf_z = np.abs(e[:, 2]) > 0.125
            fin = np.isfinite(e).all(1) & np.isfinite(D['POS_S']).all(1)
            use = fin & ~wf_xy & ~wf_z
            on_u = use & (D['POS_ON'] > 0.5)
            res['pos_xy_rmse_nm'] = float(np.sqrt((e[use, :2] ** 2).sum(1).mean() / 2) * px_nm) if use.any() else float('nan')
            res['pos_z_rmse_nm'] = float(np.sqrt((e[use, 2] ** 2).mean()) * 1000.0) if use.any() else float('nan')
            res['pos_xy_rmse_all_nm'] = float(np.sqrt((e[fin, :2] ** 2).sum(1).mean() / 2) * px_nm) if fin.any() else float('nan')
            res['pos_z_rmse_all_nm'] = float(np.sqrt((e[fin, 2] ** 2).mean()) * 1000.0) if fin.any() else float('nan')
            res['pos_xy_rmse_on_nm'] = float(np.sqrt((e[on_u, :2] ** 2).sum(1).mean() / 2) * px_nm) if on_u.any() else float('nan')
            res['pos_z_rmse_on_nm'] = float(np.sqrt((e[on_u, 2] ** 2).mean()) * 1000.0) if on_u.any() else float('nan')
            res['pos_bias_x_nm'] = float(e[use, 0].mean() * px_nm) if use.any() else float('nan')
            res['pos_bias_y_nm'] = float(e[use, 1].mean() * px_nm) if use.any() else float('nan')
            res['pos_bias_z_nm'] = float(e[use, 2].mean() * 1000.0) if use.any() else float('nan')
            res['pos_cal_z_rms_xy'] = float(np.sqrt(((e[use, :2] / s_c[use, :2]) ** 2).mean())) if use.any() else float('nan')
            res['pos_cal_z_rms_z'] = float(np.sqrt(((e[use, 2] / s_c[use, 2]) ** 2).mean())) if use.any() else float('nan')
            res['pos_wf_xy'] = float(wf_xy[fin].mean()) if fin.any() else float('nan')
            res['pos_wf_z'] = float(wf_z[fin].mean()) if fin.any() else float('nan')
            if self.stage == 'solve' and use.sum() >= 2:
                res['val_pos_loss'] = float(0.5 * ((e[use] / s_c[use]) ** 2).sum(1).mean())
                res['val_pos_nll'] = float((0.5 * (e[use] / s_c[use]) ** 2 + np.log(s_c[use])).sum(1).mean())
                res['val_stage1'] = res['val_nll']
                res['val_nll'] = res['val_pos_nll'] + float(self.cfg.get('w_anchor', 0.5)) * res['val_stage1']
        cfg = self.cfg
        if net is ctl:
            if self.cur_step <= int(cfg['slope_start']):
                ctl.pre_rms.fill_(float(res['sum_rel_rmse']))
            elif not bool(ctl.ctl_frozen > 0) and float(cfg['w_slope']) > 0:
                why = []
                if res['sum_ratio_lt02'] > float(cfg['freeze_lt02']):
                    why.append(f"sum_ratio_lt02 {res['sum_ratio_lt02']:.3f} > {cfg['freeze_lt02']}")
                pre = float(ctl.pre_rms)
                if np.isfinite(pre) and res['sum_rel_rmse'] > (1 + float(cfg['freeze_rms_rise'])) * pre:
                    why.append(f"sum_rel_rmse {res['sum_rel_rmse']:.3f} > (1 + {cfg['freeze_rms_rise']}) x pre-slope {pre:.3f}")
                if why:
                    ctl.ctl_frozen.fill_(1.)
                    print(f'[slope controller] FROZEN at step {self.cur_step}: ' + '; '.join(why)
                          + f'; multipliers {[round(x, 3) for x in ctl.slope_lambda.tolist()]}', flush=True)
        res['ctl_frozen'] = float(ctl.ctl_frozen)
        res['pre_slope_sum_rms'] = float(ctl.pre_rms)
        return res

    def format_eval(self, step, dt, lr, tr_nll, ev_best, ev_raw, ev_ema):
        g = lambda k: ev_best.get(k, float('nan'))
        r = lambda k: ev_raw.get(k, float('nan'))
        j = lambda pre, f, d=ev_best: ','.join(f'{d.get(k, float("nan")):{f}}' for k in sorted(k for k in d if k.startswith(pre)))
        return (f'step {step:6d} ({dt:.3f}s) lr={lr:.1e} tr={tr_nll:.3f} val={ev_best["val_nll"]:.3f} (raw={ev_raw["val_nll"]:.3f} '
                f'ema={ev_ema["val_nll"]:.3f}) jnll={g("val_joint_nll"):.3f} I_rms={g("I_rel_rmse"):.3f} [iso6 {g("I_rel_rmse_iso6"):.3f} '
                f'crowd6 {g("I_rel_rmse_crowd6"):.3f}] sum_rms={g("sum_rel_rmse"):.3f} I_bias={g("I_rel_bias"):+.3f} '
                f'mahal={g("mahal2_dof"):.3f} fslope={g("fraction_slope"):.3f} (sim={g("sim_slope"):.3f} ch={g("ch_slope"):.3f}) '
                f'slope_bins=[{j("slope_b", ".2f")}] lam=[{j("lam_b", ".2f", ev_raw)}] frozen={int(r("ctl_frozen"))} '
                f'ratio_med={g("sum_ratio_median"):.3f} lt02={g("sum_ratio_lt02"):.3f} '
                f'L(min/cond)={g("L_eig_min_br"):.2f}/{g("L_cond_br"):.1f} '
                f'maps(bg/em/own)={g("map_bg_noise_rms"):.3f}/{g("map_em_noise_rms"):.3f}/{g("map_own_noise_rms"):.3f}'
                + (f' | pos_xy={g("pos_xy_rmse_nm"):.2f}nm pos_z={g("pos_z_rmse_nm"):.2f}nm '
                   f'(on={g("pos_xy_rmse_on_nm"):.2f}/{g("pos_z_rmse_on_nm"):.2f}) '
                   f'bias={g("pos_bias_x_nm"):+.2f}/{g("pos_bias_y_nm"):+.2f}/{g("pos_bias_z_nm"):+.2f}nm '
                   f'z_rms={g("pos_cal_z_rms_xy"):.2f}/{g("pos_cal_z_rms_z"):.2f} '
                   f'wf={g("pos_wf_xy"):.3f}/{g("pos_wf_z"):.3f}'
                   if self.val_solve else ''))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--batch', type=int); ap.add_argument('--out')
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS, **json.loads(Path(a.config).read_text()))
    for k in ('steps', 'batch', 'out'):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    cfg.setdefault('title', f'int framewise4pi-{Path(cfg["out"]).name}')
    run_intensity_training(Framewise4PiTask(), cfg)


if __name__ == '__main__':
    main()
