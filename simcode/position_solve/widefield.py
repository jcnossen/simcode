"""Explicit intensity-domain SIMFLUX position solver (widefield).

Multi-start fringe + kinetics Levenberg-Marquardt solver with exact broadcast normal equations,
posterior mode averaging over fringe starts and kinetic / non-kinetic models, multiplicative
brightness-noise nuisance covariance, and conditional 3D z-conditioning.
Supports any number of pattern frames T per window.
"""
import json
import math
import torch
from . import pattern as C

_CACHE = {}

BN_KEY = 'cmult'
CS_KEY = 'cov_scale'
KIN_MODES = ('average', 'none', 'kinetic')


def _mm(A, B):
    """[M,a,b] @ [M,b,c] -> [M,a,c] without cuBLAS bmm overhead on small matrices."""
    return (A[:, :, :, None] * B[:, None, :, :]).sum(2)


def _gram(J):
    """J [M,R,K] -> J^T J [M,K,K]."""
    return (J[:, :, :, None] * J[:, :, None, :]).sum(1)


def prior_whitener(sp):
    """Prior whitening factor: marginal sds sp [n, 2]."""
    return sp


def prior_terms(delta, Cj, prior):
    """Whiten the lateral residual and differentiate the conditional intensity shift."""
    return delta / prior, Cj / prior[:, None, :]


# ------------------------------------------------------------------------------------------------ model evaluation
def _model(p, ptr, kin, Tn):
    """p [M,6] (x, y, B, B, t_on, t_off) -> mu [M,T], Jm [M,T,K] (K = 3 or 5 free columns)."""
    il, dx, dy = C.illum_at(ptr, p[:, 0], p[:, 1])
    a_, d0, d1 = C.onfrac(p[:, 4], p[:, 5], Tn)
    B = p[:, 2:3]
    mu = B * a_ * il
    cols = [B * a_ * dx, B * a_ * dy, a_ * il]
    if kin:
        cols += [B * il * d0, B * il * d1]
    return mu, torch.stack(cols, -1)


def _eval(p, ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, cmult, kin, Tn):
    """Residual, Jacobian, prior residual, and cost at p."""
    mu, Jm = _model(p, ptr, kin, Tn)
    rp, derivative = prior_terms(p[:, :2] - r0r, Cr, spr)
    Ie = Ir + (Cr * rp[:, None, :]).sum(-1)
    Jm = torch.cat([Jm[..., :2] - derivative, Jm[..., 2:]], -1)
    rhs = torch.cat([(Ie - mu)[..., None], Jm], -1)                          # [M,T,1+K]
    ldx = 0.0
    if cmult > 0:
        mup = mu.clamp(min=0)
        Sp = Sigr + torch.diag_embed((cmult * mup) ** 2 + 1e-6)
        Lp, _ = torch.linalg.cholesky_ex(Sp)
        W = torch.linalg.solve_triangular(Lp, rhs, upper=False)
        ldx = 2 * torch.log(Lp.diagonal(dim1=1, dim2=2).clamp(min=1e-12)).sum(1) - ld0
    else:
        W = _mm(Lfix, rhs)
    rI = W[..., 0]; JI = -W[..., 1:]
    cost = (rI ** 2).sum(1) + (rp ** 2).sum(1) + ldx
    return rI, JI, rp, cost


def _normal(JI, rI, rp, spr):
    """J^T J [M,K,K] and J^T r [M,K] incl. the Gaussian prior rows."""
    Hm = _gram(JI)
    gr = (JI * rI[..., None]).sum(1)
    isp = 1.0 / spr
    Hm[:, 0, 0] += isp[:, 0] ** 2; Hm[:, 1, 1] += isp[:, 1] ** 2
    gr[:, 0] += rp[:, 0] * isp[:, 0]; gr[:, 1] += rp[:, 1] * isp[:, 1]
    return Hm, gr


def _clamp(p, lo_xy, hi_xy, Tn):
    x = torch.maximum(torch.minimum(p[:, :2], hi_xy), lo_xy)
    B = p[:, 2:3].clamp(min=1.0)
    t_on = p[:, 4].clamp(-1, Tn - 0.25); t_off = torch.maximum(p[:, 5], t_on + 0.25).clamp(max=Tn + 1)
    return torch.cat([x, B, B, t_on[:, None], t_off[:, None]], 1)


def _lm_step(p, rI, JI, rp, cost, lam, ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, lo_xy, hi_xy,
             cmult: float, kin: bool, Tn: int):
    """One LM iteration (accept if cost decreases; lam / 3 or x 4)."""
    Hm, gr = _normal(JI, rI, rp, spr)
    Hd = Hm + torch.diag_embed(lam[:, None] * Hm.diagonal(dim1=1, dim2=2) + 1e-9)
    dpf = -torch.nan_to_num(torch.linalg.solve_ex(Hd, gr[..., None])[0][..., 0])
    z = torch.zeros_like(dpf[:, :1])
    dp = torch.cat([dpf[:, :3], z, dpf[:, 3:]] if kin else [dpf, z, z, z], 1)
    pn = _clamp(p + dp, lo_xy, hi_xy, Tn)
    rIn, JIn, rpn, cn = _eval(pn, ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, cmult, kin, Tn)
    acc = cn < cost
    p = torch.where(acc[:, None], pn, p); rI = torch.where(acc[:, None], rIn, rI)
    JI = torch.where(acc[:, None, None], JIn, JI); rp = torch.where(acc[:, None], rpn, rp)
    cost = torch.where(acc, cn, cost)
    lam = torch.where(acc, lam / 3, lam * 4).clamp(1e-7, 1e7)
    return p, rI, JI, rp, cost, lam


def _get_step(compile_mode):
    from simcode.util import compile as torch_compile
    key = ('step', torch_compile.resolve(compile_mode))
    if key not in _CACHE:
        _CACHE[key] = torch_compile.maybe_compile(_lm_step, compile_mode, dynamic=True) if key[1] else _lm_step
    return _CACHE[key]


# ------------------------------------------------------------------------------------------------ multi-start LM solve
def pattern_solve_all(I, Sig, r0, sp, pt, dr, Cj, kinetics=True, iters=30, box=0.75,
                      kin_starts=((0.0, 0.0), (-0.6, 0.6), None), cmult=0.0, compile='off'):
    """Multi-start intensity-domain LM solve for arbitrary T = I.shape[1] frames per window."""
    n, Tn = I.shape; dev = I.device
    H = dr.shape[1]
    ks = list(kin_starts) if kinetics else [None]
    nk = len(ks); ns = H * nk
    Lc, info = torch.linalg.cholesky_ex(Sig)
    if (info != 0).any():
        Sig = torch.where((info != 0)[:, None, None], Sig + 1e-3 * torch.diag_embed(Sig.diagonal(dim1=1, dim2=2)), Sig)
        Lc, _ = torch.linalg.cholesky_ex(Sig)
    cmult = float(cmult)
    rows = torch.arange(n * ns, device=dev)
    ri = rows // ns; hk = rows % ns; hi_ = hk // nk; kidx = hk % nk
    M = len(rows)
    st = (r0[:, None] + dr)[ri, hi_]
    Ir, r0r, spr, ptr, Cr = I[ri], r0[ri], prior_whitener(sp)[ri], pt[ri], Cj[ri]
    if cmult > 0:
        Sigr = Sig[ri]; ld0 = (2 * torch.log(Lc.diagonal(dim1=1, dim2=2).clamp(min=1e-12)).sum(1))[ri]; Lfix = None
    else:
        Sigr = ld0 = None
        Lfix = torch.linalg.solve_triangular(Lc, torch.eye(Tn, device=dev).expand(n, Tn, Tn), upper=False)[ri]
    il0 = C.illum_at(ptr, st[:, 0], st[:, 1])[0]
    B0, ton0, toff0 = C.kinetics_init(Ir, il0, Tn)
    if not kinetics:
        ton = torch.full((M,), -1.0, device=dev); toff = torch.full((M,), Tn + 1.0, device=dev)
    else:
        ton = torch.zeros(M, device=dev); toff = torch.zeros(M, device=dev)
        for j, k_ in enumerate(ks):
            m_ = kidx == j
            if k_ is None:
                ton = torch.where(m_, torch.full_like(ton, -0.5), ton); toff = torch.where(m_, torch.full_like(toff, Tn + 0.5), toff)
            else:
                ton = torch.where(m_, ton0 + k_[0], ton); toff = torch.where(m_, toff0 + k_[1], toff)
    p = torch.cat([st, B0[:, None], B0[:, None], ton[:, None], toff[:, None]], 1)
    lo_xy, hi_xy = st - box, st + box
    kin = bool(kinetics)
    p = _clamp(p, lo_xy, hi_xy, Tn); lam = torch.full((M,), 1e-2, device=dev)
    rI, JI, rp, cost = _eval(p, ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, cmult, kin, Tn)
    step_fn = _get_step(compile)
    cc = [ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, lo_xy, hi_xy]
    for _ in range(iters):
        p, rI, JI, rp, cost, lam = step_fn(p, rI, JI, rp, cost, lam, *cc, cmult, kin, Tn)
    chi2 = (rI ** 2).sum(1) + (rp ** 2).sum(1)
    full = lambda v, fill: torch.full((n * ns,) + v.shape[1:], fill, device=dev, dtype=v.dtype).index_copy_(0, rows, v)
    costF = full(torch.nan_to_num(cost, nan=1e30), float('inf')).view(n, H, nk)
    cf, kb = costF.min(2)
    ar = torch.arange(n, device=dev)[:, None]; hh = torch.arange(H, device=dev)[None]
    sel = (ar * ns + hh * nk + kb).reshape(-1)
    pos = torch.full((n * ns,), -1, device=dev, dtype=torch.long).index_copy_(0, rows, torch.arange(M, device=dev))[sel]
    okr = pos >= 0
    pidx = pos.clamp(min=0)
    P_ = p[pidx]
    Hm, _ = _normal(JI[pidx], rI[pidx], rp[pidx], spr[pidx])
    eps6 = 6 * torch.finfo(torch.float32).eps
    Kd = Hm.shape[-1]; eyeK = torch.eye(Kd, device=dev).expand_as(Hm)
    Lh, infoh = torch.linalg.cholesky_ex(Hm)
    Li = torch.linalg.solve_triangular(torch.where((infoh != 0)[:, None, None], eyeK, Lh), eyeK, upper=False)
    cov = _mm(Li.transpose(1, 2), Li)
    tr = Hm.diagonal(dim1=1, dim2=2).sum(1)
    safe = (infoh == 0) & torch.isfinite(cov).all(2).all(1) & \
           (1.0 / (cov ** 2).sum((1, 2)).sqrt().clamp(min=1e-30) > 2 * eps6 * tr.clamp(min=1.0))
    ib = torch.nonzero(~safe)[:, 0]
    if len(ib):
        U_, w_, Vh_ = torch.linalg.svd(Hm[ib])
        thr_ = eps6 * w_.amax(1, keepdim=True).clamp(min=1.0)
        iw = torch.where(w_ > thr_, 1.0 / w_, torch.zeros_like(w_))
        cov[ib] = _mm(Vh_.transpose(1, 2) * iw[:, None, :], U_.transpose(1, 2))
    sig = cov.diagonal(dim1=1, dim2=2)[:, :2].clamp(min=0).sqrt()
    st_all = (r0[:, None] + dr).reshape(-1, 2)
    P_xy = torch.where(okr[:, None], P_[:, :2], st_all)
    nfree = 3 + 2 * int(kin)
    out = dict(r=P_xy.view(n, H, 2), s=torch.where(okr[:, None], sig, torch.full_like(sig, float('nan'))).view(n, H, 2), nll=cf,
               dof=torch.full((n,), float(max(Tn + 2 - nfree, 1)), device=dev))
    il_, _, _ = C.illum_at(ptr[pidx], P_[:, 0], P_[:, 1]); a_f, _, _ = C.onfrac(P_[:, 4], P_[:, 5], Tn)
    out['mu'] = (P_[:, 2:3] * a_f * il_).view(n, H, Tn)
    # (widefield_diff, implicit gradients) the full parameter vector of every (row, start) optimum and its active box / clamp constraints
    lo_s, hi_s = lo_xy[pidx], hi_xy[pidx]
    act = torch.cat([(P_[:, :2] <= lo_s + 1e-6) | (P_[:, :2] >= hi_s - 1e-6), (P_[:, 2:3] <= 1.0 + 1e-6),
                     (P_[:, 4:5] <= -1 + 1e-6) | (P_[:, 4:5] >= Tn - 0.25 - 1e-6),
                     (P_[:, 5:6] <= P_[:, 4:5] + 0.25 + 1e-6) | (P_[:, 5:6] >= Tn + 1 - 1e-6)], 1)
    out['p_full'] = torch.where(okr[:, None], P_, torch.full_like(P_, float('nan'))).view(n, H, 6)
    out['active'] = act.view(n, H, 5); out['kinetic'] = kin
    if cmult > 0:
        c2 = torch.nan_to_num(chi2, nan=1e30)[pidx]
        out['chi2'] = torch.where(okr, c2, torch.full_like(c2, float('inf'))).view(n, H)
    return out


# ------------------------------------------------------------------------------------------------ posterior averaging
def start_offsets(pt, r0, bases, nf=1):
    """dr [n,H,2]: for each base point [n,2], base - r0 + fringe shifts."""
    Km, _ = C.angle_k(pt)
    fs = C.fringe_shifts(Km, nf)
    return torch.cat([(b - r0)[:, None] + fs for b in bases], 1)


def kin_penalty(T):
    """BIC penalty 2 * ln(T) for the 2 extra parameters (t_on, t_off) of the kinetic model."""
    return 2.0 * math.log(max(int(T), 2))


def model_average(models, temp=1.0, dedup=0.15):
    """Posterior over fringe modes of one or more models (non-kinetic + kinetic)."""
    Q, Qr, R, S, MU, CH, KN, DF = [], [], [], [], [], [], [], []
    for o, pen, kin in models:
        q_, order = o['nll'].sort(1)
        n, H = q_.shape; dev = q_.device
        g2 = lambda v: v.gather(1, order[..., None].expand(-1, -1, v.shape[-1]))
        r_, s_, mu_ = g2(o['r']), g2(o['s']), g2(o['mu'])
        Dm = ((r_[:, :, None] - r_[:, None, :]) ** 2).sum(-1).sqrt()
        lower = torch.tril(torch.ones(H, H, device=dev, dtype=torch.bool), -1)
        dup = ((Dm < dedup) & lower[None]).any(2) | ~torch.isfinite(q_)
        Q.append(torch.where(dup, torch.full_like(q_, float('inf')), q_ + pen)); Qr.append(q_)
        R.append(r_); S.append(s_); MU.append(mu_)
        CH.append(o['chi2'].gather(1, order) if 'chi2' in o else q_)
        KN.append(torch.full_like(q_, float(kin))); DF.append(o['dof'][:, None].expand(-1, H))
    Q, Qr, R, S, MU, CH, KN, DF = (torch.cat(v, 1) for v in (Q, Qr, R, S, MU, CH, KN, DF))
    n = Q.shape[0]; ar = torch.arange(n, device=Q.device)
    q0, bm = Q.min(1)
    q0_safe = torch.where(torch.isfinite(q0), q0, torch.zeros_like(q0))
    Q_safe = torch.where(torch.isfinite(Q), Q, q0_safe[:, None])
    w = torch.where(torch.isfinite(Q), torch.exp(-(Q_safe - q0_safe[:, None]) / (2 * temp)), torch.zeros_like(Q))
    w = w / w.sum(1, keepdim=True).clamp(min=1e-30)
    r_map = R[ar, bm]
    far = ((R - r_map[:, None]) ** 2).sum(-1).sqrt() >= dedup
    sec = torch.where(far, Q, torch.full_like(Q, float('inf'))).min(1).values
    Rz = torch.where(w[..., None] > 0, R, torch.zeros_like(R)); Sz = torch.where(w[..., None] > 0, S, torch.zeros_like(S))
    r_pm = (w[..., None] * Rz).sum(1)
    out = dict(r=r_map, s=S[ar, bm], q=Qr[ar, bm], dof=DF[ar, bm], kin=(w * KN).sum(1), kin_map=KN[ar, bm] > 0.5, dnll=(sec - q0) / 2,
               R=R, S=S, w=w, r_pm=r_pm, spread=(w[..., None] * (Rz - r_map[:, None]) ** 2).sum(1).sqrt(),
               spread_pm=(w[..., None] * (Rz - r_pm[:, None]) ** 2).sum(1).sqrt(), s_pm=(w[..., None] * Sz ** 2).sum(1).sqrt(),
               mu=MU[ar, bm])
    if 'chi2' in models[0][0]:
        out['q_nll'] = out['q']; out['q'] = CH[ar, bm]
    return out


def kin_models(kin, o0, o1, T=6):
    """Model list for model_average under kinetic mode ('average', 'none', 'kinetic')."""
    if kin not in KIN_MODES:
        raise ValueError(f'kin {kin!r}: one of {KIN_MODES}')
    pen = kin_penalty(T)
    return ([(o0, 0.0, False)] if kin != 'kinetic' else []) + ([(o1, pen, True)] if kin != 'none' else [])


@torch.no_grad()
def fringe_posterior(I, Sig, r0, sp, pt, bases, Cj, nf=1, box=1.5, kin='average', iters=30, temp=1.0, dedup=0.15, cmult=0.0,
                     compile='off'):
    """Posterior over fringe starts and kinetic / non-kinetic models."""
    dr = start_offsets(pt, r0, bases, nf)
    kw = dict(iters=iters, box=box, cmult=cmult, compile=compile)
    o0 = pattern_solve_all(I, Sig, r0, sp, pt, dr, Cj, kinetics=False, **kw) if kin != 'kinetic' else None
    o1 = pattern_solve_all(I, Sig, r0, sp, pt, dr, Cj, kinetics=True, **kw) if kin != 'none' else None
    return model_average(kin_models(kin, o0, o1, T=I.shape[1]), temp=temp, dedup=dedup)


# ------------------------------------------------------------------------------------------------ calibration & top-level API
def solve_cal(cal, c, a=None):
    """Build solve calibration dict: model calibration (prior_off, box, mix_T) + dataset brightness noise c (and optional cov_scale a)."""
    d = json.load(open(cal)) if isinstance(cal, str) else dict(cal)
    d[BN_KEY] = float(c)
    d.pop(CS_KEY, None)
    if a is not None:
        d[CS_KEY] = float(a)
    return d


def pattern_cal(cal, pattern):
    """solve_cal populated from an estimated pattern dict (cmult, optional cov_scale)."""
    if BN_KEY not in pattern:
        raise KeyError('pattern dict has no brightness noise (cmult); re-run the pattern stage')
    a = pattern.get(CS_KEY)
    return solve_cal(cal, float(pattern[BN_KEY]), None if a is None else float(a))


def brightness_noise(cal):
    """Multiplicative brightness noise c of a solve calibration."""
    if BN_KEY not in cal:
        raise KeyError('solve calibration missing cmult; build it with solve_cal / pattern_cal')
    return float(cal[BN_KEY])


def solve_inputs(o, cal, mm=_mm):
    """Unpack front-end outputs + calibration -> (I [n,T], Sig [n,T,T], r0 [n,2], sp [n,2], ph [n], Cj [n,T,2])."""
    I = o['I'].float(); L = o['L'].float()
    ph = I.sum(1)
    Sig = mm(L, L.transpose(1, 2)) + 1e-3 * torch.eye(I.shape[1], device=I.device)
    r0 = torch.stack([o['x'], o['y']], 1).float() - torch.tensor(cal['prior_off'], device=I.device, dtype=torch.float32)[None]
    sp = o['lsxy'].float().exp()
    Cj = o['C'].float()
    a = float(cal.get(CS_KEY, 1.0))
    if a != 1.0:
        Sig = (a * a) * Sig; Cj = a * Cj
    return I, Sig, r0, sp, ph, Cj


def finish(s, I, Sig, r0, sp):
    """Format fringe_posterior output into solver result dict."""
    qd = s['q'] / s['dof'].clamp(min=1)
    s_cal = (s['s_pm'] ** 2 + s['spread_pm'] ** 2).sqrt()
    return dict(R_starts=s['R'], w_starts=s['w'], r=s['r_pm'], s=s['s'], s_cal=s_cal, s_pm=s['s_pm'], spread_pm=s['spread_pm'], q=qd,
                p=C.chi2_sf(s['q'], s['dof']), kin=s['kin'], kin_map=s['kin_map'], r_map=s['r'], dnll=s['dnll'], r_prior=r0, s_prior=sp,
                mu=s['mu'], Sig=Sig, dof=s['dof'], chi2=s['q'])


@torch.no_grad()
def solve_emitters(o, pt_win, b, cal, nf=1, kin='average', **opts):
    """Explicit widefield SIMFLUX position solve on front-end outputs (I, L, C, x, y, lsxy, optional relg)."""
    I, Sig, r0, sp, ph, Cj = solve_inputs(o, cal, mm=_mm)
    s = fringe_posterior(I, Sig, r0, sp, C.scale_rel(pt_win[b], o.get('relg')), [r0], Cj, nf=nf, box=cal['box'], kin=kin,
                         temp=cal['mix_T'], cmult=brightness_noise(cal), **opts)
    return finish(s, I, Sig, r0, sp)


# ------------------------------------------------------------------------------------------------ z conditioning
def z_given_xy(o, r, r0, s):
    """Condition the 3D Gaussian z prior on the solved lateral position (r, s) -> (z, sz, cov [xy, xz, yz])."""
    bz = o['bz'].float(); s2 = s.float() ** 2
    z = o['z'].float() + (bz * (r.float() - r0.float())).sum(1)
    var = o['lsz'].float().exp() ** 2 + (bz ** 2 * s2).sum(1)
    cov = torch.stack([torch.zeros_like(z), bz[:, 0] * s2[:, 0], bz[:, 1] * s2[:, 1]], 1)
    return z, var.sqrt(), cov


def z_columns(o, so):
    """Build z columns for output tables from z_given_xy."""
    z, sz, cov = z_given_xy(o, so['r'], so['r_prior'], so['s_cal'])
    return dict(z_hy0=z, sz_cal=sz, cov_xz=cov[:, 1], cov_yz=cov[:, 2], z_prior=o['z'].float())
