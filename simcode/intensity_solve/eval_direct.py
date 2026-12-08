"""Per-detection intensity evaluation on held-out simulated scenes, for the direct intensity estimator (direct_int) and master's
intensity networks on the SAME detections (frozen DetectorNet, same scenes; models compared on the labels every model matched).

python -m simcode.intensity_solve.eval_direct --models "direct=direct_int:RUN/ckpts/direct_int_ema_step20000.pt" \
    "unet=intensity_unet:/path/emitter_int_best.pt" [--batches 32 --batch 16 --seed 990001 --p 0.5 --out DIR/eval]
4Pi: "direct=direct_int:..." "unet4pi=fourpi:/path/fourpi_int_best.pt" (the modality follows the direct_int run's live args, or --live).
Detector / live / sigma_scale: from the first direct_int model's meta (--base / --live / --sigma_scale override; required when no
direct_int model is given).

Truth per (frame, channel): TIRF = SimWindow 'detected' N_i; 4Pi = gt['T'] (photons rendered into each native channel crop). The 4Pi
networks of master are trained on a different target (canonical projections of the noiseless own image), so part of their bias
versus gt['T'] may be the target definition. Statistics per bin of the true window photons (sum over frames and channels; --bins)
and overall, per model:
  * relative bias / rms of I[t, c] and of the window sum (/ mean truth of the bin);
  * calibration (models with a covariance): Mahalanobis^2 / dof under the marginal covariance, sd of the per-token z-scores;
  * fraction slope (OLS slope of estimated on true per-token fractions);
  * CRLB ratio: rms error / sqrt(mean CRLB) per token (true I >= 1), CRLB of I with known position and PSF (the emitter's own
    noiseless image from the simulator: TIRF AcquisitionSim.record_psf stamp, 4Pi Sim4Pi.own_images), unknown flat bg in the P x P
    patch (P = the direct model's), Poisson + read noise; neighbours / PSF / position uncertainty not in the bound (>= 1 expected);
  * TIRF: SIM modulation depth / phase per pattern angle from I_t (Z = (2/3) sum_t I_t e^{i phi_t}) versus the same from the truth
    (depth bias / rms where the estimate's angle mean > 0.25 x the truth's, share undefined; phase rms rad);
  * 4Pi: interference phase per SIM angle arg sum_c S_c e^{i c pi/2} (S_c = channel photons summed over the angle's 3 frames)
    versus the same from the truth (rms rad);
  * direct_int only: background bias / rms / z rms.
Outputs OUT.json (all numbers) and OUT.md (tables).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from . import direct_int as DI
from . import train_direct as TD
from . import eval_position as EP

BINS = [150, 400, 700, 1000, 1500, 2500, 4000]


def crlb_flat(g, b, rn2, I, valid):
    """CRLB of I (known unit-photon image g [m, P, P], flat bg unknown) for mu = I g + b_true, var = mu + rn2 -> [m]"""
    mu = I[:, None, None]*g + b
    w = valid.float()/(mu.clamp(min=1e-6) + rn2)
    f11 = (g*g*w).sum((1, 2)); f12 = (g*w).sum((1, 2)); f22 = w.sum((1, 2))
    return f22/(f11*f22 - f12**2).clamp(min=1e-12)


def tirf_extras(S, sc, v):
    """own-image CRLB [n, T, 1], share of the stamp inside the patch [n, T, 1], pattern angle [n, T], phase at the true position [n, T].
    With sc['em'] (record_em) also the full CRLB [n, T, 1] as attribute tirf_extras.full: same model (own stamp, bg shape known, flat
    offset free) but the variance includes the other emitters' light (their shot noise; an estimator that knew the neighbours exactly
    and subtracted them reaches it, the plain crlb_flat ignores it)."""
    g = sc['gt']
    n, T, P = len(v['p']), S.T, v['y'].shape[-1]
    dev = v['p'].device
    sl = slice(S.mid*T, (S.mid + 1)*T)
    gi = v['gi']
    R = g['psf_img'].shape[-1]; hr = R//2; h = P//2
    xr, yr = torch.round(g['x'][gi]).long(), torch.round(g['y'][gi]).long()
    o = torch.arange(P, device=dev) - h
    sx = (v['ctr'][:, 0, 0] - xr)[:, None] + o[None] + hr; sy = (v['ctr'][:, 0, 1] - yr)[:, None] + o[None] + hr
    ok = ((sy >= 0) & (sy < R))[:, :, None] & ((sx >= 0) & (sx < R))[:, None, :]
    idx = (torch.arange(n, device=dev)[:, None, None], sy.clamp(0, R - 1)[:, :, None], sx.clamp(0, R - 1)[:, None, :])
    st0 = g['psf_img'][gi][idx]*ok; st1 = g['psf_img1'][gi][idx]*ok
    ps = g['psf_sum'][gi]
    psum = ps if ps.shape[1] == T else ps[:, sl]
    ang = S.angles(sc)[v['b']]
    bgp = DI.gather_patches(DI.window_bg(S, sc)[:, :, None], v['b'], v['ctr'], P)[0][:, :, 0]          # [n, T, P, P]
    rn2 = v['rn2'][:, 0, 0] if v['rn2'].dim() == 5 else torch.full_like(bgp[:, 0], float(v['rn2']))
    It = v['It'][:, :, 0]
    cr = torch.full((n, T), float('nan'), device=dev); gm = torch.zeros(n, T, device=dev)
    crf = torch.full((n, T), float('nan'), device=dev); crf_all = torch.full((n, T), float('nan'), device=dev)
    emp = DI.gather_patches(sc['em'].float()[:, :, None], v['b'], v['ctr'], P)[0][:, :, 0] if sc.get('em') is not None else None
    for t in range(T):
        stamp = torch.where((ang[:, t] == 0)[:, None, None], st0, st1)
        gt_ = stamp/psum[:, t].clamp(min=1e-9)[:, None, None]
        c = crlb_flat(gt_, bgp[:, t], rn2, It[:, t], v['valid'][:, 0])
        gm[:, t] = gt_.sum((1, 2))
        cr[:, t] = torch.where(It[:, t] >= 1, c, torch.full_like(c, float('nan')))
        if emp is not None:       # b_eff = bg + other emitters' light -> mu = em + bg
            cf = crlb_flat(gt_, bgp[:, t] + (emp[:, t] - It[:, t, None, None]*gt_).clamp(min=0), rn2, It[:, t], v['valid'][:, 0])
            crf[:, t] = torch.where(It[:, t] >= 1, cf, torch.full_like(cf, float('nan')))
            crf_all[:, t] = cf
    tirf_extras.full = crf[:, :, None]
    tirf_extras.full_all = crf_all[:, :, None]     # also frames with It < 1 (the position bound of partially-on emitters)
    tirf_extras.onf = g['onf'][gi][:, sl].float()  # on-fraction per window frame [n, T]
    patt = sc['patt'][:, sl][v['b']]                                         # [n, T, 5]: kx, ky, phase, depth, power
    phi = patt[..., 0]*g['x'][gi][:, None] + patt[..., 1]*g['y'][gi][:, None] - patt[..., 2]
    return cr[:, :, None], gm[:, :, None], ang, phi


def _wls_flat(y, g, var, valid):
    """per (n, t): weighted LS of y = I g + b (flat b free), w = valid / var -> I [n, T]"""
    w = valid[:, None].float()/var
    s11 = (w*g*g).sum((-1, -2)); s12 = (w*g).sum((-1, -2)); s22 = w.sum((-1, -2))
    r1 = (w*g*y).sum((-1, -2)); r2 = (w*y).sum((-1, -2))
    return (r1*s22 - r2*s12)/(s11*s22 - s12**2).clamp(min=1e-9)


ORACLES = ('oracle_raw', 'oracle_noneigh', 'oracle_noneigh_bgmap')


def tirf_oracle(S, sc, v):
    """TIRF oracle intensity estimates [n, T] (true own stamp at the true position, WLS with the true noiseless variance em + bg + rn2,
    flat bg free) and crowding categories [n]:
      oracle_raw: the frames as they are; oracle_noneigh: minus the true light of all other emitters; oracle_noneigh_bgmap: also
      minus the true bg map (reaches crlb_full); nn: distance (px) to the nearest other emitter lit in the window (same FOV);
      d2: distance of the detection to the nearest other lit label; on_all: ON (onf >= 0.999) in all window frames.
    Needs record_psf and record_em."""
    from .hybrid_int import own_targets
    g = sc['gt']
    P, T = v['y'].shape[-1], S.T
    T0 = S.mid*T
    gi, b = v['gi'], v['b']
    own = own_targets(sc, gi, v['ctr'][:, 0], P, T0, T)
    Ni = v['It'][:, :, 0]
    gs = own/Ni.clamp(min=1e-6)[:, :, None, None]
    y = v['y'][:, :, 0]; valid = v['valid'][:, 0]
    emp = DI.gather_patches(sc['em'].float()[:, :, None], b, v['ctr'], P)[0][:, :, 0]
    bgp = DI.gather_patches(DI.window_bg(S, sc)[:, :, None], b, v['ctr'], P)[0][:, :, 0]
    rn2 = v['rn2'][:, 0, 0] if v['rn2'].dim() == 5 else torch.full_like(bgp[:, 0], float(v['rn2']))
    var = (emp + bgp + rn2[:, None]).clamp(min=1e-3)
    oth = (emp - own).clamp(min=0)
    est = dict(oracle_raw=_wls_flat(y, gs, var, valid), oracle_noneigh=_wls_flat(y - oth, gs, var, valid),
               oracle_noneigh_bgmap=_wls_flat(y - oth - bgp, gs, var, valid))
    return est, crowding(S, sc, gi, v['pos_det'])


def crowding(S, sc, gi, pos_det):
    """crowding categories of matched labels gi (scene gt index) [n]: nn = distance (px) to the nearest other emitter lit in the window
    (same FOV); d2 = distance of the detection pos_det [n, 2] to the nearest other lit label; on_all = ON (onf >= 0.999) in all window frames"""
    g = sc['gt']
    T = S.T; T0 = S.mid*T
    xt, yt, fov = g['x'], g['y'], g['fov'].long()
    lit = g['phot'][:, T0:T0 + T].sum(1) > 0
    n = len(gi)
    nn = torch.full((n,), 1e9, device=gi.device); d2 = torch.full((n,), 1e9, device=gi.device)
    for i0 in range(0, n, 256):
        sl = slice(i0, i0 + 256); gs_ = gi[sl]; m = len(gs_); ar = torch.arange(m, device=gi.device)
        ok = (fov[None, :] == fov[gs_][:, None]) & lit[None, :]
        big = torch.full((m, len(xt)), 1e9, device=gi.device)
        d = torch.where(ok, torch.hypot(xt[None, :] - xt[gs_][:, None], yt[None, :] - yt[gs_][:, None]), big); d[ar, gs_] = 1e9
        nn[sl] = d.min(1).values
        d = torch.where(ok, torch.hypot(xt[None, :] - pos_det[sl, 0][:, None], yt[None, :] - pos_det[sl, 1][:, None]), big)
        d[ar, gs_] = 1e9
        d2[sl] = d.min(1).values
    on_all = (g['onf'][gi][:, T0:T0 + T] >= 0.999).all(1)
    return dict(nn=nn, d2=d2, on_all=on_all)


SPLITS = (('isolated_nn>8px', lambda C: C['NN'] > 8), ('nn>4px', lambda C: C['NN'] > 4), ('crowded_nn<=4px', lambda C: C['NN'] <= 4),
          ('close_pair_d2<1.5px', lambda C: C['D2'] < 1.5), ('no_close_pair', lambda C: C['D2'] >= 1.5),
          ('on_all_frames', lambda C: C['ONALL'] > 0), ('partially_on', lambda C: C['ONALL'] == 0))


def fourpi_extras(S, sc, v):
    P = v['y'].shape[-1]
    own = S.own_images(sc, v['gi'], v['ctr'], P)                             # [n, T, C, P, P]
    It = v['It']
    n, T, C = It.shape
    bgp = DI.gather_patches(sc['bgmap'].float().expand_as(sc['img']), v['b'], v['ctr'], P)[0]
    rn2 = torch.full_like(own[:, 0, 0], float(v['rn2']))
    cr = torch.full((n, T, C), float('nan'), device=It.device); gm = torch.zeros(n, T, C, device=It.device)
    for t in range(T):
        for c in range(C):
            g = own[:, t, c]/It[:, t, c].clamp(min=1e-9)[:, None, None]
            gm[:, t, c] = g.sum((1, 2))
            cc = crlb_flat(g, bgp[:, t, c], rn2, It[:, t, c], v['valid'][:, c])
            cr[:, t, c] = torch.where(It[:, t, c] >= 1, cc, torch.full_like(cc, float('nan')))
    return cr, gm


def sim_depth_phase(I, ang, phi):
    """per angle a in (0, 1): Z = (2/3) sum_t I_t exp(i phi_t) -> m = |Z| / mean I, theta = arg Z, mean I; each [n, 2]"""
    I = I.astype(np.float64)
    m, th, mn = np.zeros((len(I), 2)), np.zeros((len(I), 2)), np.zeros((len(I), 2))
    for a in (0, 1):
        k = (ang == a).astype(np.float64)
        Z = (2/3)*(I*k*np.exp(1j*phi)).sum(1)
        mean = (I*k).sum(1)/np.maximum(k.sum(1), 1)
        m[:, a] = np.abs(Z)/np.maximum(mean, 1e-9); th[:, a] = np.angle(Z); mn[:, a] = mean
    return m, th, mn


def phase4pi(I):
    e = np.exp(1j*np.pi/2*np.arange(I.shape[2]))
    return np.stack([np.angle((I[:, fr].sum(1)*e).sum(1)) for fr in (slice(0, 3), slice(3, 6))], 1)


def wrap(x):
    return (x + np.pi) % (2*np.pi) - np.pi


# ------------------------------------------------------------------------------------------------ position solve (--solve, TIRF)
def solve_rows(ctx, I, L, x0, y0, b, gi):
    """pattern-aware position solve (direct_solve / diff_simflux_xy, true window patterns) of per-frame intensities I [n, T] with the
    covariance factor L [n, T, T] at the detector positions -> numpy dict XY, COV, XYT, M_on_all / M_clamped / M_wrong_fringe / M_use"""
    from . import direct_solve as DS
    S, sc, sv = ctx['S'], ctx['sc'], ctx['solve']
    g = sc['gt']
    v_ = dict(pos_det=torch.stack([x0, y0], 1).float(), pt=DS.window_patterns(S, sc, b), on_all=DS.window_on_all(S, sc, gi),
              pos_true=torch.stack([g['x'][gi], g['y'][gi]], 1).float())
    o_ = dict(I=I.float()[:, :, None], L=L.float())
    with torch.no_grad():
        xy, cov, _ = DS.run_solve(o_, v_, 'conditional', sv['prior_sig'], sv['iters'], sv['cmult'])
        mk = DS.solve_masks(v_, xy)
    c = lambda t: t.detach().float().cpu().numpy()
    return dict(XY=c(xy), COV=c(cov), XYT=c(v_['pos_true']), **{f'M_{k}': m.cpu().numpy() for k, m in mk.items()})


def all_rows(ctx, I, L, C, pos_det, lsig, p, b, gi):
    """production-solve inputs of ALL detections of a scene (eval_position): torch CPU arrays with prefix A_; b -> global window
    index (scene counter x batch + FOV), gi = label index in scene['gt'] (-1 unmatched), A_onth = the matched label ON in all frames
    (the clean-row stand-in), A_pt = the true window pattern"""
    from . import direct_solve as DS
    S, sc = ctx['S'], ctx['sc']
    b = b.long(); gi = gi.long()
    onth = torch.zeros(len(b), dtype=torch.bool, device=b.device)
    m = gi >= 0
    if m.any():
        onth[m] = DS.window_on_all(S, sc, gi[m])
    c = lambda t: t.detach().float().cpu()
    return dict(A_I=c(I), A_L=c(L), A_C=c(C), A_pos=c(pos_det), A_lsig=c(lsig), A_p=c(p), A_b=(b + ctx['sid']*ctx['batch']).cpu(),
                A_gi=gi.cpu(), A_sid=torch.full((len(b),), ctx['sid'], dtype=torch.long), A_onth=onth.cpu(), A_pt=c(DS.window_patterns(S, sc, b)))


# ------------------------------------------------------------------------------------------------ models
class DirectModel:
    def __init__(self, path, dev):
        from .emitter_net import load_intensity_net
        self.net, self.meta = load_intensity_net(path, dev=dev)

    def run(self, ctx):
        v = ctx['v']
        o, r = TD.outputs(self.net, v)
        out = dict(gi=v['gi'].cpu().numpy(), b=v['b'].cpu().numpy(), E=r['E'], SIG=r['SIG'], ZM=r['ZM'], BG=r['BG'], BGT=r['BGT'], SDB=r['SDB'])
        if ctx.get('solve'):
            from .direct_solve import solve_cov
            out.update(solve_rows(ctx, o['I'][:, :, 0], solve_cov(o, ctx['solve']['cov']), v['pos_det'][:, 0], v['pos_det'][:, 1], v['b'], v['gi']))
            va = DI.prepare_tirf(ctx['S'], ctx['A'], ctx['sc'], ctx['p'], v['y'].shape[-1], ctx['cal'], keep_all=True)
            if len(va['p']):
                oa = self.net(DI.net_inputs(va))
                out.update(all_rows(ctx, oa['I'][:, :, 0], oa['L'], oa['Cpl'], va['pos_det'], va['lsig'], va['p'], va['b'], va['gi']))
        return out


def _hybrid_all_rows(ctx, ho, u):
    d = u['det']
    gi = torch.full((len(d['b']),), -1, dtype=torch.long, device=d['b'].device)
    gi[u['ie']] = u['gi'].long()
    pos = d['ctr'].float() + d['off'].float()
    return all_rows(ctx, ho['I'][:, :, 0], ho['L'], ho['Cpl'], pos, d['lsig'], d['p'], d['b'], gi)


class HybridModel:
    """the 3-map hybrid estimator (hybrid_int) via its own prepare (full-field maps + per-detection heads)"""
    def __init__(self, path, dev):
        from .emitter_net import load_intensity_net
        self.net, self.meta = load_intensity_net(path, dev=dev)

    def run(self, ctx):
        from . import hybrid_int as HI
        u = HI.prepare(ctx['S'], ctx['A'], ctx['sc'], ctx['p'], self.net.K, ctx['cal'])
        ie = u['ie']
        if len(ie) < 1:
            return None
        fd, ho = self.net(u['frames'], u['rn2'], u['det'])
        o = HI.matched_outputs(ho, u)
        n = len(ie)
        Lm = DI.marginal_chol(o)
        z = DI.forward_subst(Lm, (u['Ni'][:, :, None] - o['I']).reshape(n, -1))
        c = lambda t: t.detach().float().cpu().numpy()
        out = dict(gi=c(u['gi']).astype(np.int64), b=c(u['b']).astype(np.int64), E=c(o['I']), SIG=c(o['sig']), ZM=c((z**2).sum(1)))
        if ctx.get('solve'):
            out.update(solve_rows(ctx, o['I'][:, :, 0], Lm, u['pos_det'][:, 0], u['pos_det'][:, 1], u['b'], u['gi']))
            out.update(_hybrid_all_rows(ctx, ho, u))
        return out


class FramewiseModel(HybridModel):
    """the framewise 3-map estimator (framewise_int): hybrid_int.prepare with the detector's per-frame features"""
    def run(self, ctx):
        from . import hybrid_int as HI
        u = HI.prepare(ctx['S'], ctx['A'], ctx['sc'], ctx['p'], self.net.K, ctx['cal'], feats=True)
        ie = u['ie']
        if len(ie) < 1:
            return None
        fd, ho = self.net(u['frames'], u['rn2'], u['det'], u['S'])
        o = HI.matched_outputs(ho, u)
        n = len(ie)
        Lm = DI.marginal_chol(o)
        z = DI.forward_subst(Lm, (u['Ni'][:, :, None] - o['I']).reshape(n, -1))
        c = lambda t: t.detach().float().cpu().numpy()
        out = dict(gi=c(u['gi']).astype(np.int64), b=c(u['b']).astype(np.int64), E=c(o['I']), SIG=c(o['sig']), ZM=c((z**2).sum(1)))
        if ctx.get('solve'):
            out.update(solve_rows(ctx, o['I'][:, :, 0], Lm, u['pos_det'][:, 0], u['pos_det'][:, 1], u['b'], u['gi']))
            out.update(_hybrid_all_rows(ctx, ho, u))
        return out


class UNetModel:
    """master's TIRF intensity nets (intensity_unet / emitter_net / resid_wls) via train_emitter.prepare_scene + forward_batch"""
    def __init__(self, path, dev, calib):
        from .emitter_net import load_intensity_net
        from . import templates as PI
        self.net, self.meta = load_intensity_net(path, dev=dev)
        self.arch = self.meta['arch']
        self.wls = self.jf = self.tmpl = None
        if self.arch == 'resid_wls':
            from . import widefield as WF
            self.wls = WF.JointIntensitySolve(T=6).to(dev).eval()
            self.jf = self.wls.make_fitter(calib, S=self.wls.S, bg_poly=self.wls.K, n_irls0=self.wls.n_irls0, device=dev)
        else:
            self.tmpl = PI.PSFTemplate(calib, P=self.net.P, device=dev)

    def run(self, ctx):
        from .train_emitter import prepare_scene, forward_batch
        u = prepare_scene(ctx['S'], ctx['A'], ctx['sc'], ctx['p'], ctx['cal'], self.arch)
        ie = u['ie']
        if len(ie) == 0:
            return None
        o = forward_batch(self.net, self.arch, u, self.wls, self.jf, self.tmpl)
        I, L = o['I'][ie].float(), o['L'][ie].float()
        n = len(ie)
        gi = u['lab']['gi'][torch.as_tensor(u['ig'], device=ie.device, dtype=torch.long)].long()
        Ig = u['Ni'].float()
        z = DI.forward_subst(L, Ig - I)
        c = lambda t: t.detach().float().cpu().numpy()
        out = dict(gi=c(gi).astype(np.int64), b=c(u['det']['b'][ie]).astype(np.int64), E=c(I)[:, :, None],
                   SIG=c((L*L).sum(-1).sqrt())[:, :, None], ZM=c((z**2).sum(1)))
        if ctx.get('solve'):
            d = u['det']
            out.update(solve_rows(ctx, I, L, d['x'][ie].float(), d['y'][ie].float(), d['b'][ie].long(), gi))
            gia = torch.full((len(d['b']),), -1, dtype=torch.long, device=ie.device); gia[ie] = gi
            Ca = o['C'].float() if 'C' in o else torch.zeros(len(d['b']), o['I'].shape[1], 2, device=ie.device)   # front.py: C = 0
            out.update(all_rows(ctx, o['I'].float(), o['L'].float(), Ca, torch.stack([d['x'], d['y']], 1).float(),
                                torch.log(torch.stack([d['sx'], d['sy']], 1).float().clamp(min=1e-4)), d['p'].float(), d['b'], gia))
        return out


class FourPiModel:
    """master's 4Pi intensity nets (train_fourpi_direct) via prepare_4pi_direct; photons per (t, c) = I (24-output nets) or the
    3-component photons of the projections (K-component nets: _target_photons_3)"""
    def __init__(self, path, dev, live):
        from .fourpi_emitter_net import build_fourpi_intensity_net
        from . import fourpi as J4
        run = Path(path).parent
        cfgp = run/'config.resolved.json'
        self.cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {}
        self.meta = json.loads(Path(path).with_suffix('.json').read_text())
        self.J = None
        if self.meta.get('wls_free', False) or self.meta['arch'] in ('fourpi_24_unet', 'fourpi_3_unet'):
            self.net = build_fourpi_intensity_net(self.meta['arch'], wls_free=True, **self.meta['model']).to(dev).eval()
        else:          # WLS-based nets (train_fourpi_emitter; meta without wls_free = legacy WLS): the joint solve J of that trainer
            from .train_fourpi_emitter import FourPiWLSIntensityTask
            t = FourPiWLSIntensityTask()
            wcfg = dict(self.cfg, live=live, arch=self.meta['arch'], model=dict(self.meta['model']))
            self.net, _ = t.setup(wcfg, dict(dev=dev))
            self.net.eval()
            self.J, self.wcfg = t.J, wcfg
        self.net.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
        live_d = json.loads(Path(live).read_text())
        psf = self.meta.get('psf') or live_d['psf']; psf1 = self.meta.get('psf_angle1') or live_d.get('psf_angle1')
        self.luts = [J4.lut_of(psf, live_d.get('work'), dev=dev)] + ([J4.lut_of(psf1, live_d.get('work'), dev=dev)] if psf1 else [])
        for lut in self.luts:
            if hasattr(lut, 'spline') and hasattr(lut.spline, 'backend'):
                lut.spline.backend = 'sep'
        self.coh = float(self.meta.get('coh', 1.0)); self.vread = float(self.cfg.get('vread', 1.14**2 + 0.2**2))

    def run_wls(self, ctx):
        from .train_fourpi_emitter import prepare_4pi, _target_photons
        cfg = dict(self.wcfg, p_nb=float(self.wcfg.get('p_nb', 0.3)), p_joint=ctx['p'])
        u = prepare_4pi(ctx['S'], ctx['A'], ctx['sc'], cfg, ctx['cal'])
        ie = u['ie']
        if len(ie) < 1:
            return None
        o_wls = self.J(u['img'], u['b0'], u['det'])
        ro = self.net(o_wls, u['det'])
        c = lambda t: t.detach().float().cpu().numpy()
        return dict(gi=c(u['gi']).astype(np.int64), b=c(u['det']['b'][ie]).astype(np.int64),
                    E=c(_target_photons(ro['Y'][ie], o_wls['Bt'][ie])))

    def run(self, ctx):
        from .train_fourpi_direct import prepare_4pi_direct, _target_photons_3
        if self.J is not None:
            return self.run_wls(ctx)
        cfg = dict(p_nb=float(self.cfg.get('p_nb', 0.3)), p_joint=ctx['p'])
        u = prepare_4pi_direct(ctx['S'], ctx['A'], ctx['sc'], cfg, ctx['cal'])
        if len(u['det']['b']) < 1:
            return None
        ang = self.net.ang
        ro = self.net(u['img'], u['det'], u['p_map'], self.luts, cand=u['cand'], coh=self.coh, ang=ang, vread=self.vread)
        c = lambda t: t.detach().float().cpu().numpy()
        out = dict(gi=c(u['gi']).astype(np.int64), b=c(u['det']['b']).astype(np.int64))
        if 'w0_ang' in ro:
            I, L = ro['I'].float(), ro['L'].float()
            out.update(E=c(I), SIG=c((L*L).sum(-1).sqrt()).reshape(I.shape))
            out['_L'] = L
        else:
            B_ang = ro['B_ang']
            ang_idx = [0 if B_ang.shape[1] == 1 else a for a in ang]
            out.update(E=c(_target_photons_3(ro['Y'], B_ang[:, ang_idx])))
        return out


def stats(E, Tt, D, sel):
    """statistics of model estimates E [n, T, C] against the truth Tt on rows sel"""
    E, Tt = E[sel], Tt[sel]
    if len(E) < 3:
        return dict(n=int(len(E)))
    tm = max(float(Tt.mean()), 1e-9)
    ws, wt = E.sum((1, 2)), Tt.sum((1, 2))
    r = dict(n=int(len(E)), I_rel_bias=float((E - Tt).mean()/tm), I_rel_rmse=float(np.sqrt(((E - Tt)**2).mean())/tm),
             sum_rel_bias=float((ws - wt).mean()/max(wt.mean(), 1e-9)), sum_rel_rmse=float(np.sqrt(((ws - wt)**2).mean())/max(wt.mean(), 1e-9)),
             fraction_slope=TD.fraction_slope(E.reshape(len(E), -1), Tt.reshape(len(Tt), -1)))
    ra = ws/np.maximum(wt, 1e-9)
    r.update(sum_ratio_median=float(np.median(ra)), sum_ratio_lt02=float(np.mean(ra < 0.2)), sum_ratio_lt05=float(np.mean(ra < 0.5)),
             sum_ratio_of_means=float(ws.mean()/max(wt.mean(), 1e-9)))
    if 'SIG' in D:
        r['I_z_sd'] = float(((E - Tt)/np.maximum(D['SIG'][sel], 1e-9)).std())
    if 'ZM' in D:
        r['mahal2_dof'] = float(D['ZM'][sel].mean()/(E.shape[1]*E.shape[2]))
    if 'BG' in D:
        BG, BGT, SDB = D['BG'][sel], D['BGT'][sel], D['SDB'][sel]
        bm = max(float(BGT.mean()), 1e-9)
        r.update(bg_rel_bias=float((BG - BGT).mean()/bm), bg_rel_rmse=float(np.sqrt(((BG - BGT)**2).mean())/bm),
                 bg_z_rms=float(np.sqrt((((BG - BGT)/SDB)**2).mean())))
    cr = D['CR'][sel]
    k = np.isfinite(cr)
    if k.any():
        r['crlb_ratio'] = float(np.sqrt(((E - Tt)**2)[k].mean()/cr[k].mean()))
        r['crlb_ratio_median'] = float(np.median(np.abs((E - Tt)[k])/np.sqrt(cr[k]))/0.6745)
        r['own_mass_in_patch'] = float(np.nanmedian(D['GM'][sel][k]))
    crf = D['CRF'][sel] if 'CRF' in D else None
    if crf is not None and np.isfinite(crf).any():
        kf = np.isfinite(crf)
        r['crlb_ratio_full'] = float(np.sqrt(((E - Tt)**2)[kf].mean()/crf[kf].mean()))
    if 'ang' in D:
        ang, phi = D['ang'][sel], D['phi'][sel]
        me, te, ne = sim_depth_phase(E[:, :, 0], ang, phi)
        mt, tt, nt = sim_depth_phase(Tt[:, :, 0], ang, phi)
        ok = ne > 0.25*nt
        dm = np.where(ok, me - mt, np.nan)
        r.update(depth_bias=float(np.nanmean(dm)), depth_rmse=float(np.sqrt(np.nanmean(dm**2))), depth_undefined_share=float(np.isnan(dm).mean()),
                 sim_phase_rmse_rad=float(np.sqrt((wrap(te - tt)**2).mean())))
    if E.shape[2] == 4:
        r['fourpi_phase_rmse_rad'] = float(np.sqrt((wrap(phase4pi(E) - phase4pi(Tt))**2).mean()))
    return r


def sim_ang_sd(S, sc):
    """per-FOV ang_sd of the scene's brightness noise [nb] (the 'wide' preset draws it per FOV; else the preset value)"""
    w = sc.get('wide') or {}
    if torch.is_tensor(w.get('ang_sd')):
        return w['ang_sd'].float().cpu()
    rs = next(iter(S.live.gen.all_rs()))
    return torch.full((sc['frames'].shape[0],), float(rs.p['ang_sd']))


def sim_step_frame_sd(S):
    """(step_sd, frame_sd) of the simulator (identical in every preset / AcquisitionSim of the source)"""
    v = {(float(rs.p['step_sd']), float(rs.p['frame_sd'])) for rs in S.live.gen.all_rs()}
    if len(v) != 1:
        raise ValueError(f'step_sd / frame_sd differ between the presets: {v}')
    return v.pop()


def production_eval(per_all, R, on_em, a, edges):
    """eval_position on every model's all-detection rows: brightness noise c (GT-free fit), production solve, (a) the matched rows
    against the consistent bounds, (b) the Dexp-table selection / truth rule"""
    dev = 'cuda'
    gfov, gx, gy = (torch.cat(on_em[k]).to(dev) for k in ('fov', 'x', 'y'))
    rkey = R['key']; o_r = np.argsort(rkey)
    tr = lambda C: np.sqrt(np.trace(C, axis1=1, axis2=2)/2)
    out = {}
    for name, d in per_all.items():
        D = {k: torch.cat(x).to(dev) for k, x in d.items()}
        o = EP.solve_input(D['A_I'], D['A_L'], D['A_C'], D['A_pos'], D['A_lsig'])
        clean = EP.clean_rows(D['A_I'], D['A_pos'], D['A_b'], D['A_onth'])
        c, hist = EP.estimate_c(o, D['A_pt'], clean)
        cal = dict(EP.DEFAULT_CAL, cmult=float(c))
        with torch.no_grad():
            so = EP.production_solve(o, D['A_pt'], cal)
        r, s = so['r'], so['s_cal']
        ex, ey, fp = EP.nearest_truth(D['A_b'], r, s, gfov, gx, gy)
        np_ = lambda t: t.detach().float().cpu().numpy()
        r, s, ex, ey, fp, p = np_(r), np_(s), np_(ex), np_(ey), np_(fp).astype(bool), np_(D['A_p'])
        res = dict(c=float(c), n_rows=int(len(p)), n_clean=int(clean.sum()), c_hist=hist)
        # (a) matched rows joined to the reference (truth, bounds)
        gi = np_(D['A_gi']).astype(np.int64); sid = np_(D['A_sid']).astype(np.int64)
        bl = np_(D['A_b']).astype(np.int64) - sid*a.batch
        key = bl*10**7 + gi + sid*10**12
        mt = gi >= 0
        pos = np.clip(np.searchsorted(rkey[o_r], key[mt]), 0, len(o_r) - 1)
        hit = rkey[o_r][pos] == key[mt]
        im = np.nonzero(mt)[0][hit]; ir = o_r[pos[hit]]
        e = r[im] - R['XYT_REF'][ir]
        on = R['ONALL_REF'][ir].astype(bool); ok = np.isfinite(R['CBD'][ir]).all((1, 2))
        ws = R['Tt'][ir].sum((1, 2))
        ptm = np_(D['A_pt'])[im]
        wf = np.abs(ptm[..., 0]*e[:, None, 0] + ptm[..., 1]*e[:, None, 1]).max(1) > np.pi      # wrong fringe: |k . err| > pi in a frame
        rows = []
        for lo, hi in list(zip(edges[:-1], edges[1:])) + [(0, np.inf)]:
            for lab, m0 in (('on_all', on & ok), ('all_matched', ok)):
                m = m0 & (ws >= lo) & (ws < hi)
                if m.sum() < 20:
                    continue
                rm = float(np.sqrt((e[m]**2).sum(1).mean()/2))
                rows.append(dict(lo=float(lo), hi=None if np.isinf(hi) else float(hi), set=lab, n=int(m.sum()), rmse_nm=rm*a.px_nm,
                                 bias_x_nm=float(e[m, 0].mean()*a.px_nm), bias_y_nm=float(e[m, 1].mean()*a.px_nm),
                                 # pattern-only bound: ON-all rows only (partially-on rows can be ~unidentifiable from the pattern: one angle)
                                 bound_nm=float(np.sqrt((tr(R['CB'][ir][m])**2).mean())*a.px_nm) if lab == 'on_all' else float('nan'),
                                 bound_det_nm=float(np.sqrt((tr(R['CBD'][ir][m])**2).mean())*a.px_nm),
                                 eval_crlb_nm=float(np.sqrt(np.nanmean(tr(R['CRXY'][ir][m])**2))*a.px_nm) if 'CRXY' in R else None,
                                 cal_z_rms=float(np.sqrt(((e[m]/s[im][m])**2).mean())), wrong_fringe=float(wf[m].mean()),
                                 rmse_rf_nm=float(np.sqrt((e[m & ~wf]**2).sum(1).mean()/2)*a.px_nm) if (m & ~wf).any() else float('nan')))
                rows[-1]['ratio_bound'] = rm*a.px_nm/rows[-1]['bound_nm']; rows[-1]['ratio_bound_det'] = rm*a.px_nm/rows[-1]['bound_det_nm']
                rows[-1]['ratio_rf_bound_det'] = rows[-1]['rmse_rf_nm']/rows[-1]['bound_det_nm']
        res['matched'] = rows
        # (b) the Dexp tables' selection (all detections; oracle rows: matched only)
        res['selection'] = {nm: EP.selection_stats(p, s, ex, ey, fp, a.px_nm, cut)
                            for nm, cut in (('sig015px', EP.PX_SIGMA_CUT), ('sig12nm', EP.NM_CUT/a.px_nm), ('none', np.inf))}
        res['selection_p_only'] = EP.selection_stats(p, np.zeros_like(s), ex, ey, fp, a.px_nm, np.inf)
        res['matched_only_rows'] = name.startswith('oracle')
        out[name] = res
    return out


def production_md(P, a):
    L = ['## position: PRODUCTION solve (position_solve.widefield.solve_emitters; eval_position module doc)', '',
         'bound = consistent bound (crlb_full + the simulator\'s brightness noise, unknowns x, y, B); bound+det = the same + the detector\'s '
         'calibrated-sigma information (the solve\'s prior). cal_z_rms = rms of error / reported s_cal.', '',
         'rf = right-fringe rows only (|k . err| <= pi in every frame); wrong fringe = the share of the others.', '',
         '| model | c (fit) | clean rows | set | window photons | n | rmse nm | bias x / y nm | bound nm | ratio | bound+det nm | ratio+det | '
         'wrong fringe | rmse rf nm | ratio rf +det | eval CRLB nm | cal_z_rms |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    f = lambda x: '-' if x is None else f'{x:.2f}'
    for n, r in P.items():
        for b in r['matched']:
            lab = 'all' if b['lo'] == 0 and b['hi'] is None else f"{int(b['lo'])}-{'' if b['hi'] is None else int(b['hi'])}"
            L.append(f"| {n} | {r['c']:.3f} | {r['n_clean']} | {b['set']} | {lab} | {b['n']} | {b['rmse_nm']:.2f} | {b['bias_x_nm']:+.2f} / {b['bias_y_nm']:+.2f} | "
                     f"{b['bound_nm']:.2f} | {b['ratio_bound']:.2f} | {b['bound_det_nm']:.2f} | {b['ratio_bound_det']:.2f} | {b['wrong_fringe']:.3f} | "
                     f"{b['rmse_rf_nm']:.2f} | {b['ratio_rf_bound_det']:.2f} | {f(b['eval_crlb_nm'])} | {b['cal_z_rms']:.2f} |")
    L += ['', '### Dexp-table selection (p >= 0.63, max(s_cal) < cut; truth = nearest ON emitter of the window, FP = none within 3 own sigma)', '',
          '| model | rows | cut | n kept | kept share | fp share | rms_tp nm | median sigma nm |', '|---|---|---|---|---|---|---|---|']
    for n, r in P.items():
        for cn, x in list(r['selection'].items()) + [('p only', r['selection_p_only'])]:
            L.append(f"| {n}{' (matched rows only)' if r['matched_only_rows'] else ''} | {r['n_rows']} | {cn} | {x['n']} | {x['share']:.3f} | {x['fp']:.3f} | "
                     f"{x['rms_tp_nm']:.2f} | {x['med_sig_nm']:.2f} |")
    return L + ['', '(secondary, below: the simplified diff_simflux_xy solve of the earlier evals, "position solve" tables)', '']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', required=True, help='name=kind:weights, kind in direct_int | hybrid_int | framewise_int | intensity_unet | fourpi')
    ap.add_argument('--base'); ap.add_argument('--live'); ap.add_argument('--sigma_scale'); ap.add_argument('--calib')
    ap.add_argument('--batches', type=int, default=32); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--size', type=int, default=64); ap.add_argument('--label_min', type=float)
    ap.add_argument('--seed', type=int, default=990001); ap.add_argument('--p', type=float, default=0.5)
    ap.add_argument('--P', type=int, default=None, help='patch size of the reference truth / CRLB (default: the direct model\'s, else 17)')
    ap.add_argument('--bins', type=float, nargs='+', default=BINS)
    ap.add_argument('--solve', action='store_true', help='TIRF: position evaluation through the PRODUCTION solve (eval_position; all '
                    'detections, GT-free brightness-noise fit, Dexp-table selection) + the simplified diff_simflux_xy solve as a secondary table')
    ap.add_argument('--solve_cov', default='marginal', help="direct_int covariance given to the solve: 'marginal' | 'conditional'")
    ap.add_argument('--solve_prior_sig', type=float, default=0.45); ap.add_argument('--solve_iters', type=int, default=4)
    ap.add_argument('--solve_cmult', type=float, default=0.0); ap.add_argument('--px_nm', type=float, default=108.33)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    dev = 'cuda'
    specs = []
    for m in a.models:
        name, rest = m.split('=', 1)
        kind, path = rest.split(':', 1)
        specs.append((name, kind, path))
    dmeta = next((json.loads(Path(p).with_suffix('.json').read_text()) for _, k, p in specs if k == 'direct_int'), {})
    base = a.base or dmeta.get('base'); live = a.live or dmeta.get('live')
    sscale = a.sigma_scale if a.sigma_scale is not None else dmeta.get('sigma_scale')
    if not (base and live):
        raise SystemExit('--base and --live are required without a direct_int model')
    calib = a.calib or dmeta.get('calib')
    if calib is None and not TD.is_fourpi(dict(live=live)):
        calib = json.loads(Path(live).read_text()).get('calib')
    fourpi = TD.is_fourpi(dict(live=live))
    label_min = a.label_min if a.label_min is not None else dmeta.get('label_min', 150. if fourpi else 200.)
    P = a.P or (dmeta.get('model') or {}).get('P', 17)
    cfg = dict(live=live, size=a.size, halo=0, label_min=label_min, photon_label='detected', model=dict(P=P))
    A, _ = load_base(base, dev)
    cal = load_scale(sscale) if sscale else None
    models = []
    for name, kind, path in specs:
        if kind == 'direct_int':
            models.append((name, DirectModel(path, dev)))
        elif kind == 'hybrid_int':
            models.append((name, HybridModel(path, dev)))
        elif kind == 'framewise_int':
            models.append((name, FramewiseModel(path, dev)))
        elif kind == 'intensity_unet':
            models.append((name, UNetModel(path, dev, calib)))
        elif kind == 'fourpi':
            models.append((name, FourPiModel(path, dev, live)))
        else:
            raise SystemExit(f'unknown model kind {kind!r}')
    solve = bool(a.solve) and not fourpi
    solve_cfg = dict(cov=a.solve_cov, prior_sig=a.solve_prior_sig, iters=a.solve_iters, cmult=a.solve_cmult) if solve else None
    S = TD.make_sim(cfg, a.seed, a.batch)
    if not fourpi:
        for rs in S.live.gen.all_rs():
            rs.record_psf = True
            rs.record_em = True          # hybrid_int truth maps (no extra random draws)
    ref, per, ng = {}, {n: {} for n, _ in models}, 0
    per_all, on_em = {}, {}
    gen_or = torch.Generator(device=dev); gen_or.manual_seed(a.seed + 7)
    for sc in S.scenes(a.batches, seed=a.seed):
        with torch.no_grad():
            v = TD.prepare(cfg, S, A, sc, a.p, cal)                      # reference: truth, CRLB, keys (direct-model detections)
            ng += v['n_gt']
            if len(v['p']) < 1:
                continue
            key = (v['b'].long()*10**7 + v['gi'].long()).cpu().numpy()   # scene-unique label key (scene counter added below)
            if fourpi:
                cr, gm = fourpi_extras(S, sc, v)
                extra = {}
            else:
                cr, gm, ang, phi = tirf_extras(S, sc, v)
                extra = dict(ang=ang.cpu().numpy(), phi=phi.double().cpu().numpy())
            if not fourpi and sc.get('em') is not None:
                oe, oc = tirf_oracle(S, sc, v)
                extra.update({f'O_{k}': x.float().cpu().numpy() for k, x in oe.items()},
                             NN=oc['nn'].cpu().numpy(), D2=oc['d2'].cpu().numpy(), ONALL=oc['on_all'].cpu().numpy().astype(np.float32))
            sid = len(ref.get('key', []))
            rows = dict(key=key + sid*10**12, Tt=v['It'].float().cpu().numpy(), CR=cr.cpu().numpy(),
                        CRF=(tirf_extras.full if not fourpi else torch.full_like(cr, float('nan'))).cpu().numpy(), GM=gm.cpu().numpy(), **extra)
            if solve:              # intensity-route position CRLB at the truth (per-frame intensity CRLBs, independent frames)
                from .direct_solve import pattern_crlb_xy
                crt = cr[:, :, 0]
                okc = torch.isfinite(crt).all(1)
                cxy = pattern_crlb_xy(v['pt'], v['pos_true'][:, 0], v['pos_true'][:, 1], v['It'][:, :, 0], torch.nan_to_num(crt, nan=1.0))
                cxy[~okc] = float('nan')
                rows['CRXY'] = cxy.cpu().numpy()
                # consistent bounds (eval_position.consistent_bound): crlb_full + the simulator's brightness noise; + the detector
                crf_ = tirf_extras.full[:, :, 0]
                crfa = tirf_extras.full_all[:, :, 0]
                okf = torch.isfinite(crfa).all(1)
                Kb = EP.bright_K(v['ang'].cpu(), sim_ang_sd(S, sc)[v['b'].cpu()], *sim_step_frame_sd(S))
                args = (v['pt'].cpu(), v['pos_true'][:, 0].cpu(), v['pos_true'][:, 1].cpu(), v['It'][:, :, 0].cpu(),
                        torch.nan_to_num(crfa, nan=1.0).cpu(), Kb)
                kw_ = dict(onf=tirf_extras.onf.cpu())
                cb = EP.consistent_bound(*args, **kw_); cbd = EP.consistent_bound(*args, sp=v['lsig'].exp().cpu(), **kw_)
                cb[~okf.cpu()] = float('nan'); cbd[~okf.cpu()] = float('nan')
                rows['CB'] = cb.numpy(); rows['CBD'] = cbd.numpy(); rows['ONALL_REF'] = v['on_all'].cpu().numpy()
                rows['XYT_REF'] = v['pos_true'].cpu().numpy(); rows['P_REF'] = v['p'].cpu().numpy()
                fv, gx, gy = EP.window_on_emitters(S, sc)
                for k_, x_ in (('fov', fv.cpu() + sid*a.batch), ('x', gx.cpu()), ('y', gy.cpu())):
                    on_em.setdefault(k_, []).append(x_)
                # oracle production-solve inputs (matched rows only): truth + N(0, crlb_full) and oracle_noneigh_bgmap, L = diag sd
                if 'O_oracle_noneigh_bgmap' in extra:
                    sdf = torch.nan_to_num(crf_, nan=1e6).clamp(min=1e-6).sqrt()
                    It_ = v['It'][:, :, 0]
                    Ib = It_ + torch.randn(It_.shape, device=It_.device, generator=gen_or)*sdf
                    gi_ = v['gi'].long()
                    ctx0 = dict(S=S, sc=sc, sid=sid, batch=a.batch)
                    for nm_, I_ in (('oracle_truth_noise', Ib), ('oracle_noneigh_bgmap', oe['oracle_noneigh_bgmap'])):
                        ar = all_rows(ctx0, I_, torch.diag_embed(sdf), torch.zeros(len(gi_), It_.shape[1], 2, device=It_.device),
                                      v['pos_det'], v['lsig'], v['p'], v['b'], gi_)
                        for k_, x_ in ar.items():
                            per_all.setdefault(nm_, {}).setdefault(k_, []).append(x_)
            for k, x in rows.items():
                ref.setdefault(k, []).append(x)
            ctx = dict(S=S, A=A, sc=sc, p=a.p, cal=cal, v=v, solve=solve_cfg, sid=sid, batch=a.batch)
            for name, m in models:
                o = m.run(ctx)
                if o is None:
                    continue
                o.pop('_L', None)
                for k_ in [k_ for k_ in o if k_.startswith('A_')]:
                    per_all.setdefault(name, {}).setdefault(k_, []).append(o.pop(k_))
                o['key'] = o.pop('b')*10**7 + o.pop('gi') + sid*10**12
                for k, x in o.items():
                    per[name].setdefault(k, []).append(x)
    R = {k: np.concatenate(x) for k, x in ref.items()}
    P_ = {n: {k: np.concatenate(x) for k, x in d.items()} for n, d in per.items()}
    for k in ORACLES:                  # oracle rows (reference keys; module doc of tirf_oracle)
        if f'O_{k}' in R:
            P_[k] = dict(key=R['key'], E=R[f'O_{k}'][:, :, None])
            specs = list(specs) + [(k, 'oracle', 'truth')]
    common = R['key']
    for n in P_:
        common = np.intersect1d(common, P_[n]['key'])
    o_r = np.argsort(R['key'])
    ir = o_r[np.searchsorted(R['key'][o_r], common)]
    Rc = {k: x[ir] for k, x in R.items()}
    wsum = Rc['Tt'].sum((1, 2))
    edges = list(a.bins) + [np.inf]
    res = dict(models={n: (k, p) for n, k, p in specs}, base=base, live=live, sigma_scale=sscale, modality='fourpi' if fourpi else 'tirf',
               seed=a.seed, batches=a.batches, batch=a.batch, p=a.p, P=P, n_gt=ng, matched_reference=int(len(R['key'])),
               matched_per_model={n: int(len(d['key'])) for n, d in P_.items()}, common=int(len(common)), results={})
    for n, d in P_.items():
        order = np.argsort(d['key'])
        im = order[np.searchsorted(d['key'][order], common)]
        D = {k: x[im] for k, x in d.items() if k != 'key'}
        D.update(CR=Rc['CR'], CRF=Rc['CRF'], GM=Rc['GM'])
        cats = {k: Rc[k] for k in ('NN', 'D2', 'ONALL') if k in Rc}
        if not fourpi:
            D.update(ang=Rc['ang'], phi=Rc['phi'])
        E = D.pop('E')
        if E.ndim == 2:
            E = E[:, :, None]
        PS = {k: D.pop(k) for k in [k for k in D if k in ('XY', 'COV', 'XYT') or k.startswith('M_')]}
        out = dict(all=stats(E, Rc['Tt'], D, np.ones(len(E), bool)), bins=[])
        for lo, hi in zip(edges[:-1], edges[1:]):
            out['bins'].append(dict(lo=lo, hi=None if np.isinf(hi) else hi, **stats(E, Rc['Tt'], D, (wsum >= lo) & (wsum < hi))))
        if len(cats) == 3:
            out['splits'] = {nm: stats(E, Rc['Tt'], D, f(cats)) for nm, f in SPLITS}
        # calibration given the estimate: sum(true) / sum(est) per ESTIMATED window-sum bin (~1 for an MMSE estimator, whose
        # truth-binned ratio shows regression to the mean instead)
        esum = E.sum((1, 2))
        out['calib_by_est'] = [dict(lo=lo, hi=None if np.isinf(hi) else hi, n=int(m.sum()),
                                    true_over_est=float(wsum[m].sum()/max(esum[m].sum(), 1e-9)) if m.sum() >= 20 else None)
                               for lo, hi in zip(edges[:-1], edges[1:]) for m in [(esum >= lo) & (esum < hi)]]
        if PS:
            from .direct_solve import position_stats

            def pstats(sel):
                mk = {k[2:]: x[sel] for k, x in PS.items() if k.startswith('M_')}
                return position_stats(PS['XY'][sel], PS['COV'][sel], PS['XYT'][sel], mk, a.px_nm, Rc['CRXY'][sel])
            out['position'] = dict(all=pstats(np.ones(len(E), bool)),
                                   bins=[dict(lo=lo, hi=None if np.isinf(hi) else hi, **pstats((wsum >= lo) & (wsum < hi)))
                                         for lo, hi in zip(edges[:-1], edges[1:])])
        res['results'][n] = out
    if solve and per_all:
        res['production'] = production_eval(per_all, R, on_em, a, edges)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(res, indent=1))
    cols = ['n', 'I_rel_bias', 'I_rel_rmse', 'sum_rel_rmse', 'sum_ratio_median', 'sum_ratio_lt02', 'mahal2_dof', 'I_z_sd', 'fraction_slope', 'crlb_ratio', 'crlb_ratio_full'] + \
        (['fourpi_phase_rmse_rad'] if fourpi else ['depth_bias', 'depth_rmse', 'sim_phase_rmse_rad']) + ['bg_rel_bias', 'bg_rel_rmse', 'bg_z_rms']
    fmt = lambda x: '-' if x is None else (f'{x:d}' if isinstance(x, int) else f'{x:.3f}')
    lines = [f"# intensity eval ({res['modality']}, seed {a.seed}, {a.batches} x {a.batch} FOV, p >= {a.p})", '',
             f"labels {ng}; matched: reference {res['matched_reference']}, " + ', '.join(f'{n} {k}' for n, k in res['matched_per_model'].items()) +
             f"; common {res['common']}", '']
    sp = [nm for nm, _ in SPLITS]
    if all('splits' in r for r in res['results'].values()):
        lines += ['## overview (all photon bins; I_rel_rmse per split)', '',
                  '| model | I_rel_rmse | crlb_ratio_full | crlb_ratio | sum_ratio_median | fraction_slope | ' + ' | '.join(sp) + ' |',
                  '|' + '---|'*(6 + len(sp))]
        for n, r in res['results'].items():
            lines.append(f'| {n} | ' + ' | '.join(fmt(r['all'].get(c)) for c in ('I_rel_rmse', 'crlb_ratio_full', 'crlb_ratio', 'sum_ratio_median', 'fraction_slope'))
                         + ' | ' + ' | '.join(fmt(r['splits'][k].get('I_rel_rmse')) for k in sp) + ' |')
        lines.append('')
    for n, r in res['results'].items():
        lines += [f'## {n} ({res["models"][n][0]}: {res["models"][n][1]})', '', '| window photons | ' + ' | '.join(cols) + ' |',
                  '|' + '---|'*(len(cols) + 1)]
        for b in r['bins'] + [dict(lo='all', hi=None, **r['all'])]:
            lab = 'all' if b['lo'] == 'all' else f"{int(b['lo'])}-{'' if b['hi'] is None else int(b['hi'])}"
            lines.append(f'| {lab} | ' + ' | '.join(fmt(b.get(c)) for c in cols) + ' |')
        if 'splits' in r:
            sc_ = ['n', 'I_rel_rmse', 'crlb_ratio_full', 'crlb_ratio', 'sum_ratio_median', 'sum_rel_bias', 'fraction_slope']
            lines += ['', f'splits ({n}, all photon bins)', '', '| split | ' + ' | '.join(sc_) + ' |', '|' + '---|'*(len(sc_) + 1)]
            lines += [f'| {nm} | ' + ' | '.join(fmt(b.get(c)) for c in sc_) + ' |' for nm, b in r['splits'].items()]
        lines += ['', 'sum(true) / sum(est) by ESTIMATED window photons: ' +
                  ', '.join(f"{int(c['lo'])}-: {fmt(c['true_over_est'])} (n {c['n']})" for c in r['calib_by_est']), '']
        if 'position' in r:
            pc = ['n_on_all', 'n_use', 'xy_rmse_nm', 'crlb_rms_nm', 'ratio_to_crlb', 'cov_rms_nm', 'ratio_to_cov', 'mahal2_half',
                  'clamped_share', 'wrong_fringe_share', 'xy_rmse_nm_on_all']
            lines += [f'secondary: simplified diff_simflux_xy solve ({n}; loss set = ON all frames, not clamped, right fringe; CRLB = crlb_flat intensity route at the truth: optimistic, no neighbour light, no brightness noise - the production table uses the consistent bound)', '',
                      '| window photons | ' + ' | '.join(pc) + ' |', '|' + '---|'*(len(pc) + 1)]
            for b in r['position']['bins'] + [dict(lo='all', hi=None, **r['position']['all'])]:
                lab = 'all' if b['lo'] == 'all' else f"{int(b['lo'])}-{'' if b['hi'] is None else int(b['hi'])}"
                lines.append(f'| {lab} | ' + ' | '.join(fmt(b.get(c)) for c in pc) + ' |')
            lines.append('')
    if 'production' in res:
        lines = production_md(res['production'], a) + lines
    out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
