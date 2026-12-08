"""Position evaluation of the intensity estimators through the PRODUCTION position solve (position_solve.widefield.solve_emitters,
exactly the call of processing/pattern_solve.run_chunk_pattern_solve) on simulated TIRF-SIM windows (eval_direct --solve).

Solve inputs per detection (all detections with p >= p_min, as the pipeline's pass-1 rows):
  I [n, T]        the estimator's per-frame photons
  L [n, T, T]     the CONDITIONAL covariance factor of I given the detector's position error (direct / hybrid / framewise: o['L'];
                  networks without a coupling: their own L, C = 0 - what processing/front.py writes for them)
  C [n, T, 2]     the position-intensity coupling, convention I_true = I + C rp + L e, rp = (p_true - r0) / sp (= the estimators' Cpl;
                  tests/test_widefield_coupling.py)
  x, y, lsxy      the detector position and log calibrated sigma (sigma_scale applied: the pipeline's sx, sy)
  pattern         the TRUE per-frame window pattern (the pipeline uses its estimated pattern + intensity map: not part of this eval)
  cal             the model's solve calibration (box 1.5, mix_T 1, prior_off 0: processing defaults / cal_detector.json) + the
                  brightness noise c estimated GT-free by position_solve.brightness_noise.estimate (the pattern stage's fit) on the
                  clean rows of THIS model's outputs (isolated: no other detection within 3 px; >= 300 photons; all I > 0; on through
                  the window - the pipeline links the neighbouring windows for that, a single-window eval cannot: the truth's on-state
                  of the matched label is used as the stand-in, documented in AUDIT.md)
Reported (eval_direct): (a) the matched rows: rmse, bias, ratio to the consistent bound; (b) the pipeline's selection: p >= 0.63 and
max(s_cal) < 0.15 px (and <= 12 nm), true-positive rule of the Dexp tables (analysis/papersim/frcopt.truth: error to the nearest
emitter ON in the window; a row with no ON emitter within 3 of its own sigmas is a false positive): n kept, fp share, rms_tp.

Consistent bound (consistent_bound): Gaussian Fisher information of the per-frame intensities about the mean model mu_t = B ill_t(x, y)
(unknowns x, y, B) with the covariance
  Sigma = diag(crlb_full_t) + (mu mu^T) o K
crlb_full_t = the per-frame intensity CRLB of the own stamp with the neighbours' light and the bg in the variance (eval_direct.tirf_extras
.full); K = the simulator's multiplicative brightness noise (acquisition.AcquisitionSim.scene: m_t = a_ang(t) s_t f_t, a = exp(N(0,
ang_sd)) normalised over the two angles, s_t = 1 + N(0, step_sd), f_t = 1 + N(0, frame_sd)): K_tt' = E[a_ang(t) a_ang(t')] (1 + d_tt'
step_sd^2) (1 + d_tt' frame_sd^2) - 1 (E[a a'] by quadrature of the normalised log-normal pair, bright_K). 'comb' adds the detector's
position information diag(1 / sp^2) (sp = its calibrated sigma; the solve's prior). Bounds at the truth position (x, y) with B = sum Ni /
sum ill."""
import math
import numpy as np
import torch

PX_SIGMA_CUT = 0.15            # px (16.25 nm): the common rule of the Dexp tables (common_rule.SIG_MAX)
NM_CUT = 12.0                  # nm: SIMCODE's production cut ('v2_12nm')
P_CUT = 0.63                   # detection probability cut of the SIMCODE tables
FP_K = 3.0                     # frcopt.truth: false positive = no ON emitter within K own sigmas
DEFAULT_CAL = dict(box=1.5, mix_T=1.0, prior_off=[0.0, 0.0])


# ------------------------------------------------------------------------------------------------ brightness-noise covariance
def angle_pair_moments(asd, n=4001):
    """E[a0^2], E[a0 a1] of the normalised pair a_i = 2 exp(g_i) / (exp(g0) + exp(g1)), g_i ~ N(0, asd^2) iid: a0 = 1 + tanh(d / 2),
    d = g0 - g1 ~ N(0, 2 asd^2) -> E[a0^2] = 1 + E[tanh^2], E[a0 a1] = 1 - E[tanh^2] (Gauss-Hermite-free: dense trapezoid on +-8 sd)"""
    asd = np.atleast_1d(np.asarray(asd, np.float64))
    sd = math.sqrt(2.0)*asd
    u = np.linspace(-8, 8, n)
    w = np.exp(-0.5*u*u); w /= w.sum()
    t2 = (np.tanh(0.5*sd[:, None]*u[None])**2*w[None]).sum(1)
    return 1 + t2, 1 - t2


def bright_K(ang, asd, step_sd, frame_sd):
    """K [n, T, T] (module doc) for frame angles ang [n, T] (0 / 1) and per-row ang_sd asd [n]"""
    ang = torch.as_tensor(ang)
    a2, a01 = angle_pair_moments(np.asarray(asd, np.float64))
    a2 = torch.as_tensor(a2, dtype=torch.float64); a01 = torch.as_tensor(a01, dtype=torch.float64)
    same = (ang[:, :, None] == ang[:, None, :])
    Ea = torch.where(same, a2[:, None, None], a01[:, None, None])
    T = ang.shape[1]
    eye = torch.eye(T, dtype=torch.float64)[None]
    return Ea*(1 + eye*step_sd**2)*(1 + eye*frame_sd**2) - 1


def consistent_bound(pt, x, y, Ni, var_I, K, sp=None, onf=None):
    """2 x 2 position covariance bound [n, 2, 2] (module doc). pt [n, T, 5] window pattern, x, y [n] truth, Ni [n, T] true per-frame
    photons (B from their sum), var_I [n, T] per-frame intensity CRLB (crlb_full; at every frame, also those with Ni ~ 0), K [n, T, T]
    (bright_K), sp [n, 2] or None, onf [n, T] the true on-fraction per frame (None: on throughout): mu_t = B onf_t ill_t(x, y)"""
    from simcode.position_solve.pattern import illum_at
    pt, x, y, Ni, var_I, K = (torch.as_tensor(a).double() for a in (pt, x, y, Ni, var_I, K))
    il, dx, dy = illum_at(pt, x, y)
    if onf is not None:
        a_ = torch.as_tensor(onf).double()
        il, dx, dy = il*a_, dx*a_, dy*a_
    B = Ni.sum(1)/il.sum(1).clamp(min=1e-12)
    mu = B[:, None]*il
    J = torch.stack([B[:, None]*dx, B[:, None]*dy, il], -1)                      # [n, T, 3]
    Sig = torch.diag_embed(var_I) + mu[:, :, None]*mu[:, None, :]*K
    F = J.transpose(1, 2)@torch.linalg.solve(Sig, J)
    if sp is not None:
        sp = torch.as_tensor(sp).double()
        F[:, 0, 0] += 1/sp[:, 0]**2; F[:, 1, 1] += 1/sp[:, 1]**2
    ev = torch.linalg.eigvalsh(F)
    sing = ev[:, 0] <= 1e-10*ev[:, -1].abs().clamp(min=1e-300)            # e.g. on in one frame only: x, y, B not identifiable from the
    C = torch.linalg.inv(torch.where(sing[:, None, None], torch.eye(3, dtype=F.dtype).expand_as(F), F))[:, :2, :2]   # pattern: no bound
    C[sing] = float('nan')
    return C.float()


# ------------------------------------------------------------------------------------------------ production solve
def solve_input(I, L, C, pos_det, lsig):
    """the solve's front-end dict (processing/pattern_solve: o = I, L, C, x, y, lsxy) of one batch (window coordinates)"""
    return dict(I=I.float(), L=L.float(), C=C.float(), x=pos_det[:, 0].float(), y=pos_det[:, 1].float(), lsxy=lsig.float())


def production_solve(o, pt, cal, chunk=16384):
    """position_solve.widefield.solve_emitters on rows o (solve_input) with per-row patterns pt [n, T, 5] -> dict r, s_cal, q, kin (torch)"""
    from simcode.position_solve import widefield as PS
    n = len(o['I'])
    acc = {}
    b = torch.arange(n, device=o['I'].device)
    for c0 in range(0, n, chunk):
        sl = slice(c0, c0 + chunk)
        s = PS.solve_emitters({k: v[sl] for k, v in o.items()}, pt[sl], b[sl] - c0, cal)
        for k in ('r', 's_cal', 'q', 'kin', 'p'):
            acc.setdefault(k, []).append(s[k])
    return {k: torch.cat(v) for k, v in acc.items()}


def estimate_c(o, pt, clean, cal0=DEFAULT_CAL, log=lambda *a: None):
    """brightness noise c of a model's rows (position_solve.brightness_noise.estimate, the pattern stage's fit) on the clean rows
    (bool [n]) -> c, history"""
    from simcode.position_solve import brightness_noise as BN
    idx = torch.nonzero(clean)[:, 0]
    if len(idx) < 200:
        raise RuntimeError(f'brightness noise: only {len(idx)} clean rows')
    oc = {k: v[idx] for k, v in o.items()}
    ph = oc['I'].sum(1).detach().cpu().numpy()
    rows = [(oc, pt[idx], torch.arange(len(idx), device=pt.device), ph, np.ones(len(idx), bool))]
    c, hist, _ = BN.estimate(rows, cal0, log=log)
    return c, hist


def clean_rows(I, pos_det, b, on_through):
    """the pattern stage's clean emitter-windows (pattern_estimation.select): isolated (no other detection of the window within 3 px),
    >= 300 photons, all I > 0, on through the window (here: the matched label's truth on-state, on_through [n] bool)"""
    nn = torch.full((len(b),), float('inf'), device=pos_det.device)
    for f in torch.unique(b).tolist():
        i = torch.nonzero(b == f)[:, 0]
        if len(i) < 2:
            continue
        dd = (pos_det[i, None] - pos_det[None, i]).pow(2).sum(-1).sqrt()
        dd.fill_diagonal_(float('inf'))
        nn[i] = dd.min(1).values
    return (nn >= 3.0) & (I.sum(1) >= 300.0) & (I > 0).all(1) & on_through


# ------------------------------------------------------------------------------------------------ truth of the Dexp tables
def window_on_emitters(S, sc):
    """(fov, x, y) of every simulated emitter ON in the window (any on-fraction > 0, no photon cut: metrics.gt_windows)"""
    g = sc['gt']
    sl = slice(S.mid*S.T, (S.mid + 1)*S.T)
    on = g['onf'][:, sl].sum(1) > 0
    return g['fov'][on].long(), g['x'][on].float(), g['y'][on].float()


def nearest_truth(b, xy, s, fov, gx, gy, K=FP_K):
    """frcopt.truth per window (= FOV here): error (px) to the nearest ON emitter and the false-positive flag (none within K own
    sigmas s [n, 2]) -> ex, ey, fp (torch)"""
    n = len(b)
    ex = torch.full((n,), float('nan'), device=xy.device); ey = ex.clone(); fp = torch.ones(n, dtype=torch.bool, device=xy.device)
    for f in torch.unique(b).tolist():
        i = torch.nonzero(b == f)[:, 0]; j = torch.nonzero(fov == f)[:, 0]
        if len(j) == 0:
            continue
        dx = xy[i, 0, None] - gx[None, j]; dy = xy[i, 1, None] - gy[None, j]
        k = (dx*dx + dy*dy).argmin(1); r = torch.arange(len(i), device=xy.device)
        ex[i] = dx[r, k]; ey[i] = dy[r, k]
        fp[i] = ((dx/s[i, 0, None])**2 + (dy/s[i, 1, None])**2).min(1).values > K*K
    return ex, ey, fp


def selection_stats(p, s, ex, ey, fp, px_nm, cut_px):
    """the Dexp tables' numbers for one sigma cut: n kept, kept share, fp share, rms_tp (nm, per axis), median sigma (nm)"""
    sel = (p >= P_CUT) & (np.max(s, 1) < cut_px) & np.isfinite(s).all(1)
    t = sel & ~fp
    return dict(n=int(sel.sum()), share=float(sel.mean()) if len(sel) else float('nan'), fp=float(fp[sel].mean()) if sel.any() else float('nan'),
                rms_tp_nm=float(np.sqrt(((ex[t]**2 + ey[t]**2)*px_nm**2).mean()/2)) if t.any() else float('nan'),
                med_sig_nm=float(np.median(np.max(s[sel], 1))*px_nm) if sel.any() else float('nan'))
