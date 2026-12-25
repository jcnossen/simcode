"""Brightness noise c of a dataset from the explicit solve's own intensity-domain residuals (critic 33 #2; 2026-11-17: a stage
of the pattern estimation, processing/pattern_estimation.estimate_brightness_noise). GT-free; the same code for simulated and
real movies. c is, besides the PSF / camera calibration and the pattern (with its intensity map), the only value taken from the
data.

Noise model of a window's network intensities around the model mean mu(p) (T = 6 frames): exactly the Sigma(p) of
solve.pattern_solve_all,
    Sigma(c) = Sigma_net + c^2 diag(mu^2)
(Sigma_net = the emitter network's own intensity covariance, no scale factor; c = the solve's 'cmult': the relative per-frame
scatter of the emitter brightness). Rows: the clean emitter-windows of the pattern estimation (on through the window, isolated,
>= 300 photons), solved with the non-kinetic model (they are on through the window). Residuals e = I_net - mu(p_hat) at the
solve's MAP. For a GLS fit of p = (x, y, B) with the Gaussian position prior (precision P = diag(1/s_p^2), 0 for B) the residual
covariance is exactly V_e(c) = Sigma - J (J^T Sigma^-1 J + P)^-1 J^T (J = d mu / d p at p_hat), so
  per frame      r_t = e_t / sqrt(V_e,tt)                     ~ N(0, 1)   -> PIT u = F_chi2_1(r_t^2)
  angle contrast h = w^T e / sqrt(w^T V_e w), w = +-1 by angle ~ N(0, 1)   (the within-angle phase sum is ~position-free and
                 B is shared: the brightness ratio of the two orientations)
binned by the frame SNR^2 = mu_t^2 / Sigma_net,tt (high SNR pins c) and the window SNR^2 of the contrast; c minimises
sum_bins (median u - 1/2)^2 (robust to FP / merged tails) at the fixed solutions; the solve is re-run with c and the fit
repeated (fixed point, 3 iterations).
History: until 2026-11-17 the estimator also fitted a global scale of the network covariance and was an analysis tool only (the
pipeline used a fixed c = c_a = 0.1 from the model's calibration files). 2026-11-19: the per-orientation term c_a^2 mu mu^T
(cmult_ang) and the component estimator with per-model network-transfer tables (estimate_components, bn_transfer_pass1.json)
were removed: c_a changed neither the same-rows FRC nor the pair precision of real 1809_2 / 2.5 nM data nor the precision on
simulations (out/model_studies/eval_final.log, ev_real.json), so the noise model is the intensity map + this one c + the full
Sigma_net, and c is the plain residual fit of that model. (On the networks' intensities it reads lower than the simulator's
brightness scatter, as the networks shrink part of the fluctuation; the solve uses the noise the residuals show.)
2026-11-25 (optional, estimate_scale; the pattern stage with --cov_scale_fit 1 / model.json pattern_cov_scale): the covariance scale a of
the network covariance is fitted together with c, Sigma(a, c) = a^2 Sigma_net + c^2 diag(mu^2), a < 1 allowed (a network whose
covariance is too large: c >= 0 can only add variance). The same PIT objective over (a, c); the SNR bins (of Sigma_net) separate them:
low-SNR frames pin a, high-SNR frames / contrasts pin c. Off (estimate) = exactly the c-only fit above.
The 'q/dof' of the solve uses dof = T + 2 - n_free
(5 = 6 intensities + 2 prior pseudo-observations - (x, y, B); 3 with the kinetic on/off times)."""
import numpy as np, torch
from scipy.optimize import minimize

PHB = [(200, 400), (400, 700), (700, 1200), (1200, 2000), (2000, 4000), (4000, 1e9)]
dev = 'cuda'
tt = lambda a: torch.tensor(np.asarray(a), device=dev, dtype=torch.float32)


# ------------------------------------------------------------------------------------------------------------- sources
def chunk_rows(d, pattern, rows_of_chunk):
    """estimator rows from the pass-1 chunk files of a pipeline output dir: rows_of_chunk {f0: row indices into pass1_<f0>.npz},
    pattern = pattern dict (pattern_est.pt). Returns a list of (o-dict, PW, b, ph, iso) per chunk."""
    from simcode.processing.common import pattern_frames
    out = []
    for f0, keep in sorted(rows_of_chunk.items()):
        keep = np.sort(np.asarray(keep, np.int64))
        if not len(keep): continue
        R = np.load(f'{d}/pass1_{f0}.npz')
        X0, Y0 = int(R['X0']), int(R['Y0'])
        ws = R['wstart'][keep]
        T_win = int(R['I'].shape[1])
        uw, inv = np.unique(ws, return_inverse=True)
        PW = pattern_frames(pattern, (uw[:, None] + np.arange(T_win)[None]).reshape(-1), X0, Y0, dev).reshape(len(uw), T_win, 5)
        o = dict(I=tt(R['I'][keep]), L=tt(R['L'][keep]), x=tt(R['x'][keep] - X0), y=tt(R['y'][keep] - Y0),
                 lsxy=torch.log(tt(np.c_[R['sx'][keep], R['sy'][keep]])), x_det=tt(R['x_det'][keep] - X0), y_det=tt(R['y_det'][keep] - Y0))
        if pattern.get('relmap') is not None:
            from .pattern import relmap_factors
            o['relg'] = relmap_factors(pattern['relmap'], tt(R['x'][keep]), tt(R['y'][keep]))
        out.append((o, PW, torch.tensor(inv, device=dev), R['I'][keep].sum(1), np.ones(len(keep), bool)))
    return out


# ------------------------------------------------------------------------------------------------------------- solve
def with_c(cal, c, a=None):
    """the model's solve calibration (without c) + the brightness noise c (+ the covariance scale a, None = none)"""
    from . import widefield as SV
    return SV.solve_cal({k: v for k, v in cal.items() if k not in (SV.BN_KEY, SV.CS_KEY)}, c, a)


@torch.no_grad()
def solve_rows(rows, cal, chunk=8192, keep_all=False, fast=True):
    """non-kinetic pattern solve on all rows (cal from with_c); per-row residual quantities at the MAP (torch, concatenated)."""
    from . import widefield as SV
    from . import pattern as C
    solve = SV.solve_emitters
    acc = {}
    add = lambda k, v: acc.setdefault(k, []).append(v)
    for (o, PW, b, ph, iso) in rows:
        n = len(o['I'])
        for c0 in range(0, n, chunk):
            sl = slice(c0, c0 + chunk)
            oo = {k: v[sl] for k, v in o.items()}
            s = solve(oo, PW, b[sl], cal, kin='none')
            pt = C.scale_rel(PW[b[sl]], oo.get('relg'))
            il, dx, dy = C.illum_at(pt, s['r_map'][:, 0], s['r_map'][:, 1])
            Bh = s['mu'].sum(1) / il.sum(1).clamp(min=1e-6)
            J = torch.stack([Bh[:, None] * dx, Bh[:, None] * dy, il], -1)
            m = torch.ones(len(Bh), dtype=torch.bool, device=dev) if keep_all else torch.tensor(iso[sl], device=dev)
            vals = dict(e=oo['I'] - s['mu'], mu=s['mu'], Sn=s['Sig'], J=J, sp=s['s_prior'], ang=C.angle_k(pt)[1],
                        ph=tt(ph[sl]), q=s['chi2'], dof=s['dof'])
            for k, v in vals.items():
                add(k, v[m])
            add('n_all', torch.tensor([n if c0 == 0 else 0], device=dev))
    return {k: torch.cat(v) for k, v in acc.items()}


def sigma_c(S, c, a=1.0):
    """Sigma(c) = Sigma_net + c^2 diag(mu^2) of the rows of S (a != 1: a^2 Sigma_net + c^2 diag(mu^2))"""
    mu = S['mu'].clamp(min=0)
    Sn = S['Sn'] if a == 1.0 else (a * a) * S['Sn']
    T_win = mu.shape[1]
    return Sn + torch.diag_embed((c * mu) ** 2) + 1e-6 * torch.eye(T_win, device=mu.device)


def resid_cov(S, c, a=1.0):
    """V_e = Sigma - J (J^T Sigma^-1 J + P)^-1 J^T"""
    Sg = sigma_c(S, c, a)
    J = S['J']
    Si_J = torch.linalg.solve(Sg, J)
    A = J.transpose(1, 2) @ Si_J
    P = torch.diag_embed(torch.stack([1 / S['sp'][:, 0] ** 2, 1 / S['sp'][:, 1] ** 2, torch.zeros_like(S['sp'][:, 0])], 1))
    A = A + P + 1e-9 * torch.eye(3, device=dev)
    return Sg - J @ torch.linalg.solve(A, J.transpose(1, 2))


def wvec(S):
    return torch.where(S['ang'] == 0, 1.0, -1.0)


def pit(S, c, a=1.0):
    """per-frame u [n,T] and contrast u [n]"""
    V = resid_cov(S, c, a)
    v = V.diagonal(dim1=1, dim2=2).clamp(min=1e-6)
    uF = torch.special.gammainc(torch.full_like(v, 0.5), S['e'] ** 2 / v / 2)
    w = wvec(S)
    vh = (w[:, None, :] @ V @ w[:, :, None])[:, 0, 0].clamp(min=1e-6)
    uC = torch.special.gammainc(torch.full_like(vh, 0.5), (w * S['e']).sum(1) ** 2 / vh / 2)
    return uF, uC


QB = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.95, 0.99, 0.999, 1.0]


def snr_bins(S):
    """bin edges in log SNR^2 at the quantiles QB (equal-count bins + 3 upper-tail bins above the 87.5 / 95 / 99 / 99.9 %
    points, so that the high-SNR end, which pins c, has its own bins; bins with < 200 entries are ignored), frames and windows"""
    snrF = S['mu'].clamp(min=0) ** 2 / S['Sn'].diagonal(dim1=1, dim2=2).clamp(min=1e-6)
    w = wvec(S)
    snrC = S['mu'].clamp(min=0).sum(1) ** 2 / (w[:, None, :] @ S['Sn'] @ w[:, :, None])[:, 0, 0].clamp(min=1e-6)
    lF, lC = torch.log(snrF.clamp(min=1e-3)), torch.log(snrC.clamp(min=1e-3))
    qq = torch.tensor(QB, device=dev)
    eF = torch.quantile(lF.flatten()[::max(1, lF.numel() // 500000)], qq)
    eC = torch.quantile(lC[::max(1, lC.numel() // 500000)], qq)
    return lF, eF, lC, eC


def bin_medians(S, c, B=None, a=1.0):
    lF, eF, lC, eC = B if B is not None else snr_bins(S)
    uF, uC = pit(S, c, a)
    rF = []; rC = []
    for i in range(len(eF) - 1):
        m = (lF >= eF[i]) & (lF <= eF[i + 1])
        rF.append((float(eF[i:i + 2].mean().exp().sqrt()), int(m.sum()), float(uF[m].median()) if m.sum() >= 200 else np.nan))
        m = (lC >= eC[i]) & (lC <= eC[i + 1])
        rC.append((float(eC[i:i + 2].mean().exp().sqrt()), int(m.sum()), float(uC[m].median()) if m.sum() >= 200 else np.nan))
    return rF, rC


def fit_c(S, c0, nmax=60000):
    """c minimising the squared deviation of the bin medians of the PIT u from 1/2 (frames and contrast) at the fixed solutions
    of S (multi-start Nelder-Mead on |c|); returns c, objective, the SNR bins"""
    if len(S['e']) > nmax:
        g = torch.Generator(device='cpu').manual_seed(0)
        ii = torch.randperm(len(S['e']), generator=g)[:nmax].to(dev)
        S = {k: (v[ii] if (torch.is_tensor(v) and v.dim() > 0 and len(v) == len(S['e'])) else v) for k, v in S.items()}
    B = snr_bins(S)
    def f(x):
        rF, rC = bin_medians(S, abs(float(x[0])), B)
        return sum((m - 0.5) ** 2 for _, _, m in rF if np.isfinite(m)) + sum((m - 0.5) ** 2 for _, _, m in rC if np.isfinite(m))
    best = None
    for x0 in (c0, 0.05, 0.2, 0.1):
        r = minimize(f, [x0], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-8, maxiter=200))
        if best is None or r.fun < best.fun: best = r
    return abs(float(best.x[0])), float(best.fun), B


def _subsample(S, nmax):
    if len(S['e']) > nmax:
        g = torch.Generator(device='cpu').manual_seed(0)
        ii = torch.randperm(len(S['e']), generator=g)[:nmax].to(dev)
        S = {k: (v[ii] if (torch.is_tensor(v) and v.dim() > 0 and len(v) == len(S['e'])) else v) for k, v in S.items()}
    return S


A_BOUNDS = (0.2, 3.0)


def fit_ac(S, c0, a0=1.0, nmax=60000):
    """(a, c) minimising the fit_c objective with Sigma = a^2 Sigma_net + c^2 diag(mu^2) at the fixed solutions of S (S['Sn'] =
    Sigma_net WITHOUT a scale); multi-start Nelder-Mead on (|c|, log a), a within A_BOUNDS"""
    S = _subsample(S, nmax)
    B = snr_bins(S)
    lo, hi = np.log(A_BOUNDS[0]), np.log(A_BOUNDS[1])
    def f(x):
        a = float(np.exp(np.clip(x[1], lo, hi)))
        rF, rC = bin_medians(S, abs(float(x[0])), B, a)
        return sum((m - 0.5) ** 2 for _, _, m in rF if np.isfinite(m)) + sum((m - 0.5) ** 2 for _, _, m in rC if np.isfinite(m))
    best = None
    for x0 in ((c0, np.log(a0)), (0.05, 0.0), (0.02, np.log(0.8)), (0.1, np.log(0.7)), (0.0, np.log(1.2))):
        r = minimize(f, list(x0), method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-8, maxiter=400))
        if best is None or r.fun < best.fun: best = r
    return abs(float(best.x[0])), float(np.exp(np.clip(best.x[1], lo, hi))), float(best.fun), B


def estimate_scale(rows, cal0, n_iter=3, c0=0.10, a0=1.0, log=print, fast=True):
    """fixed-point estimate of (c, a) (cal0 = the model's solve calibration, without c / a); returns c, a, history, the last residual set
    (its 'Sn' = the network covariance without the scale)"""
    c = float(c0); a = float(a0); hist = []
    for it in range(n_iter):
        S = solve_rows(rows, with_c(cal0, c, a), fast=fast)
        S['Sn'] = S['Sn'] / (a * a)                       # back to Sigma_net (solve_inputs applied a^2)
        c_new, a_new, J, B = fit_ac(S, c, a)
        rF, rC = bin_medians(S, c_new, None, a_new)
        nfr = int(len(S['e']))
        hist.append(dict(it=it, c_in=c, a_in=a, c=c_new, a=a_new, J=J, n_rows=nfr, frame_bins=rF, contrast_bins=rC))
        log(f'  brightness noise + cov scale it {it}: c {c:.3f} -> {c_new:.3f}, a {a:.3f} -> {a_new:.3f} (J {J:.1e}, rows {nfr}) med u frame [SNR]: '
            + ' '.join(f'{m:.2f}[{x:.0f}]' for x, _, m in rF) + ' | contrast: ' + ' '.join(f'{m:.2f}[{x:.0f}]' for x, _, m in rC))
        c, a = c_new, a_new
    return c, a, hist, S


def estimate(rows, cal0, n_iter=3, c0=0.10, log=print, fast=True):
    """fixed-point estimate of c (cal0 = the model's solve calibration, without c); returns c, history, the last residual set"""
    c = float(c0); hist = []
    for it in range(n_iter):
        S = solve_rows(rows, with_c(cal0, c), fast=fast)
        c_new, J, B = fit_c(S, c)
        rF, rC = bin_medians(S, c_new)
        nfr = int(len(S['e']))
        hist.append(dict(it=it, c_in=c, c=c_new, J=J, n_rows=nfr, frame_bins=rF, contrast_bins=rC))
        log(f'  brightness noise it {it}: c {c:.3f} -> {c_new:.3f} (J {J:.1e}, rows {nfr}) med u frame [SNR]: '
            + ' '.join(f'{m:.2f}[{x:.0f}]' for x, _, m in rF) + ' | contrast: ' + ' '.join(f'{m:.2f}[{x:.0f}]' for x, _, m in rC))
        c = c_new
    return c, hist, S


def q_table(rows, cal, fast=True):
    """q/dof p50 per window-photon bin (all rows) for a calibration"""
    S = solve_rows(rows, cal, keep_all=True, fast=fast)
    qd = S['q'] / S['dof']; ph = S['ph']
    return [(lo, float(qd[(ph >= lo) & (ph < hi)].median()) if ((ph >= lo) & (ph < hi)).sum() > 30 else np.nan) for lo, hi in PHB]
