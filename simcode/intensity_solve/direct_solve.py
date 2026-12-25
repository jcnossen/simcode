"""Stage 2 of the direct intensity estimator (TIRF-SIM): fine-tuning through the pattern-aware position solve.

The estimator's per-frame intensities I [n, T] and their covariance factor go into the differentiable SIMFLUX Gauss-Newton solve
refine_real_12f.diff_simflux_xy (reused as is: 1 cycle, no kinetics, weak 0.45 px prior towards the detector position against fringe
hops, per-iteration step clamp 0.35 px and a +-0.65 px box around the detector position), with the TRUE per-frame pattern
parameters of the scene (sc['patt'] of the input window: kx, ky, phase, depth, power in FOV pixel coordinates, the convention of
position_solve.pattern.illum_at: illumination = power (1 + depth cos(kx x + ky y - phase)); tests/test_direct_solve.py checks it
against the simulator's photons). x0, y0 = the detection network's position.

Covariance given to the solve (cfg solve_cov): 'marginal' (default) = chol(L L^T + Cpl Cpl^T), the intensity error the solve
actually faces: the solve only sees I (plus a weak anti-hop prior that is NOT the detector likelihood), so conditioning on the
detector's position error z_p (the coupling Cpl) would need the detector's sigma as the position prior and a joint solve; with the
weak prior the marginal covariance is the consistent choice. 'conditional' = L alone (ignores the coupling; for comparison).

Loss on the solve: Gaussian NLL of the true position under (xy_solve, cov_xy) [0.5 r^T cov^-1 r + 0.5 log det cov], over the
matched emitters ON in all T frames of the window (the solve has no kinetics) whose solve did not end at the +-0.65 px box
(clamped) and did not land on another fringe (|k_a . (xy_solve - xy_true)| > pi for a pattern angle a); the shares are logged.
"""
import math

import numpy as np
import torch

from simcode.position_solve import pattern as PAT
from . import direct_int as DI

CLAMP = 0.65


def window_patterns(S, sc, b):
    """true per-frame pattern parameters of the input window for FOVs b: [n, T, 5] (kx, ky, phase, depth, power)"""
    T = S.T
    return sc['patt'][:, S.mid*T:(S.mid + 1)*T][b].float()


def window_on_all(S, sc, gi, thr=0.999):
    """label ON in all frames of the input window (gt on-fractions >= thr) [n] bool"""
    T = S.T
    return (sc['gt']['onf'][gi][:, S.mid*T:(S.mid + 1)*T] >= thr).all(1)


def solve_cov(o, mode='marginal'):
    """lower Cholesky factor [n, K, K] of the intensity covariance given to the solve"""
    if mode == 'marginal':
        return DI.marginal_chol(o)
    if mode == 'conditional':
        return o['L']
    raise ValueError(f"solve_cov {mode!r}: 'marginal' or 'conditional'")


def run_solve(o, v, cov='marginal', prior_sig=0.45, n_iters=4, cmult=0.0):
    """pattern-aware position solve of a prepared TIRF batch (C = 1) -> xy [n, 2], cov_xy [n, 2, 2], chi2 [n] (differentiable in o)"""
    from .refine_real_12f import diff_simflux_xy
    I = o['I'][:, :, 0].float()
    L = solve_cov(o, cov).float()
    return diff_simflux_xy(I, L, v['pos_det'][:, 0], v['pos_det'][:, 1], v['pt'], prior_sig=prior_sig, n_iters=n_iters, cmult=cmult)


def fringe_error(pt, d):
    """max over the frames of |k . d| (rad) for position errors d [n, 2]"""
    return (pt[..., 0]*d[:, None, 0] + pt[..., 1]*d[:, None, 1]).abs().max(1).values


def solve_masks(v, xy, clamp=CLAMP):
    """masks of a solve: on_all (ON in all frames), clamped (at the box), wrong_fringe (|k . err| > pi), use (loss set)"""
    with torch.no_grad():
        d0 = (xy - v['pos_det'][:, :2]).abs()
        clamped = (d0 >= clamp - 1e-3).any(1)
        wrong = fringe_error(v['pt'], xy - v['pos_true'][:, :2]) > math.pi
        on = v['on_all']
    return dict(on_all=on, clamped=clamped, wrong_fringe=wrong, use=on & ~clamped & ~wrong)


def position_nll(xy, cov, xy_true):
    """Gaussian NLL of the true position [n] and the squared Mahalanobis distance [n]"""
    r = (xy_true - xy)[..., None]
    c = cov + 1e-8*torch.eye(2, device=cov.device)
    m2 = (r.transpose(1, 2)@torch.linalg.solve(c, r))[:, 0, 0]
    return 0.5*m2 + 0.5*torch.logdet(c), m2


def solve_loss(o, v, cfg):
    """stage-2 position loss and its parts for a prepared batch with pt / on_all"""
    xy, cov, _ = run_solve(o, v, cfg.get('solve_cov', 'marginal'), float(cfg.get('solve_prior_sig', 0.45)),
                           int(cfg.get('solve_iters', 4)), float(cfg.get('solve_cmult', 0.0)))
    mk = solve_masks(v, xy)
    n = max(len(xy), 1)
    use = mk['use']
    parts = dict(n_solve=int(len(xy)), excl_not_on=float((~mk['on_all']).sum())/n,
                 excl_clamped=float((mk['on_all'] & mk['clamped']).sum())/n,
                 wrong_fringe=float((mk['on_all'] & mk['wrong_fringe']).sum())/max(int(mk['on_all'].sum()), 1))
    if int(use.sum()) < 2:
        return xy.sum()*0.0, dict(parts, pos_nll=float('nan'))
    nll, m2 = position_nll(xy[use], cov[use], v['pos_true'][use, :2])
    loss = nll.mean()
    return loss, dict(parts, pos_nll=float(loss.detach()), pos_mahal2_half=float(m2.detach().mean())/2)


def pattern_crlb_xy(pt, x, y, Ni, var_I):
    """position CRLB (px^2, [n, 2, 2]) of the intensity route: per-frame intensities with independent variances var_I [n, T] about the
    SIMFLUX model mu_t = B illum_t(x, y) at the true position (B = least-squares from the true Ni); unknowns x, y, B, no prior"""
    il, dx, dy = PAT.illum_at(pt, x, y)
    B = (Ni*il).sum(1)/il.square().sum(1).clamp(min=1e-9)
    J = torch.stack([B[:, None]*dx, B[:, None]*dy, il], -1)
    F = torch.einsum('nti,nt,ntj->nij', J, 1/var_I.clamp(min=1e-6), J)
    F = F + 1e-9*torch.eye(3, device=F.device)
    return torch.linalg.inv(F)[:, :2, :2]


def position_stats(xy, cov, xy_true, masks, px_nm, crlb=None):
    """numpy summary of solves on the loss set (masks['use']) and on all ON-all-frames emitters"""
    out = {}
    on, use = masks['on_all'], masks['use']
    out['n_on_all'] = int(on.sum()); out['n_use'] = int(use.sum())
    out['clamped_share'] = float((on & masks['clamped']).sum()/max(on.sum(), 1))
    out['wrong_fringe_share'] = float((on & masks['wrong_fringe']).sum()/max(on.sum(), 1))
    if use.sum() < 3:
        return out
    e = (xy[use] - xy_true[use])
    c = cov[use]
    r2 = (e**2).sum(1)
    out['xy_rmse_nm'] = float(np.sqrt(r2.mean()/2)*px_nm)
    ci = np.linalg.inv(c + 1e-8*np.eye(2))
    out['mahal2_half'] = float(np.einsum('ni,nij,nj->n', e, ci, e).mean()/2)
    out['cov_rms_nm'] = float(np.sqrt(np.trace(c, axis1=1, axis2=2).mean()/2)*px_nm)
    out['ratio_to_cov'] = float(np.sqrt(r2.mean()/np.trace(c, axis1=1, axis2=2).mean()))
    if crlb is not None:
        cr = crlb[use]
        ok = np.isfinite(cr).all((1, 2))
        if ok.sum() >= 3:
            out['crlb_rms_nm'] = float(np.sqrt(np.trace(cr[ok], axis1=1, axis2=2).mean()/2)*px_nm)
            out['ratio_to_crlb'] = float(np.sqrt(r2[ok].mean()/np.trace(cr[ok], axis1=1, axis2=2).mean()))
    ea = (xy[on] - xy_true[on])
    out['xy_rmse_nm_on_all'] = float(np.sqrt((ea**2).sum(1).mean()/2)*px_nm)
    return out
