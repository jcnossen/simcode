"""Differentiable 4Pi production position solve (implicit function theorem at the converged optimum):
exact 4Pi counterpart of position_solve/widefield_diff.py for Stage-2 fine-tuning of FramewiseIntNet4Pi.

For each candidate emitter, the production solver FourPiSolve.solve_flat finds the optimum theta* = (x, y, z, F [, t_on, t_off])
minimizing the nonlinear least-squares cost:
    J(theta; Y, L, C) = 0.5 * || L^{-1} (Y - pred(theta) + C * (theta[:3] - mu_p) / sp) ||^2
                      + 0.5 * || prior_w * (mu_p - theta[:3]) / sp ||^2.

At the converged optimum theta* (computed with no_grad using production FourPiSolve.solve_flat):
  1. The cost gradient g(theta*; Y, L, C) = -J_u^T r_u - J_p^T r_p vanishes along every free coordinate.
  2. Evaluating pred(theta*) and J_pred(theta*) once at detached theta*, g(theta*; Y, L, C) is a purely algebraic
     function of the live network outputs (Y, L, C).
  3. The exact Hessian H = d g / d theta at theta* is computed with no_grad via central differences of g(theta)
     (2 * K fast table lookups, K = 4 or 6; or Gauss-Newton J_u^T J_u + J_p^T J_p when exact_hess=False).
  4. theta_diff = theta*_detached - H_detached^{-1} g(theta*_detached; Y, L, C) has forward value theta* and exact
     IFT backward gradient -H^{-1} d g / d(Y, L, C) with O(1) memory and Jacobi-preconditioned finite guards.
"""
import torch

from .fourpi import kin_starts


def _grad_at(sv, th, Y, Lb, Cpl, mu_p, sp, Phi0, doff, m, psi, mode, prior_w,
             k2=None, delta=None, lut_i=None, live=False):
    """Evaluate cost gradient g = dJ/dth = -J_u^T r_u - J_p^T r_p at `th` (and optionally return J_u, J_p).
    When live=True, th is treated as detached constant (pred, J_pred evaluated under no_grad) while Y, Lb, Cpl carry autograd."""
    n, p = th.shape
    dt = Y.dtype
    dev = Y.device
    with torch.no_grad():
        sv._ctx = dict(p0=None, Wsum=None, W=None, W_per_angle=False, k2=k2, delta=delta, lut_i=lut_i)
        pred, J = sv.model(th.detach(), mode, Phi0, doff, m, psi, fit_phi=False)
        pred = pred.to(dt)
        J = J.to(dt)
    r = Y - pred
    Jf = J.reshape(n, -1, p)
    if Cpl is not None:
        zp = (th.detach()[:, :3].to(dt) - mu_p) / sp
        r = (r.reshape(n, -1) + (Cpl * zp[:, None, :]).sum(-1)).reshape_as(r)
        Jf = torch.cat([Jf[:, :, :3] - Cpl / sp[:, None, :], Jf[:, :, 3:]], dim=2)
    rf = r.reshape(n, -1, 1)
    ru = torch.linalg.solve_triangular(Lb, rf, upper=False)[..., 0]
    Ju = torch.linalg.solve_triangular(Lb, Jf, upper=False)
    rp = (mu_p - th.detach()[:, :3].to(dt)) / sp * prior_w
    g = -torch.einsum('nmp,nm->np', Ju, ru)
    # Prior gradient: d/d(th[:3]) [0.5 * ||prior_w * (mu_p - th[:3]) / sp||^2] = -prior_w / sp * rp
    gp = torch.zeros_like(g)
    gp[:, :3] = -(prior_w / sp) * rp
    g = g + gp
    if live:
        return g
    Jp = torch.zeros(n, 3, p, device=dev, dtype=dt)
    for i in range(3):
        Jp[:, i, i] = prior_w / sp[:, i]
    H_gn = torch.einsum('nmp,nmq->npq', Ju, Ju) + torch.einsum('nmp,nmq->npq', Jp, Jp)
    return g, H_gn


def _free_mask(th, g, H, mode, zr, T, dt):
    """Identify free (non-clamped, non-flat) coordinates at the optimum `th`."""
    n, K = th.shape
    bnd_tol = 1e-6 if dt == torch.float64 else 1e-4
    z_lo, z_hi = zr
    act = torch.zeros(n, K, dtype=torch.bool, device=th.device)
    act[:, 0] = ((th[:, 0] <= -3.0 + bnd_tol) & (g[:, 0] > 0)) | ((th[:, 0] >= 3.0 - bnd_tol) & (g[:, 0] < 0))
    act[:, 1] = ((th[:, 1] <= -3.0 + bnd_tol) & (g[:, 1] > 0)) | ((th[:, 1] >= 3.0 - bnd_tol) & (g[:, 1] < 0))
    act[:, 2] = ((th[:, 2] <= z_lo + bnd_tol) & (g[:, 2] > 0)) | ((th[:, 2] >= z_hi - bnd_tol) & (g[:, 2] < 0))
    act[:, 3] = (th[:, 3] <= 1.0 + bnd_tol) & (g[:, 3] > 0)
    if mode == 'kin':
        t_on, t_off = th[:, 4], th[:, 5]
        g_on, g_off = g[:, 4], g[:, 5]
        kink_on = (t_on - t_on.round()).abs() < 1e-5
        kink_off = (t_off - t_off.round()).abs() < 1e-5
        gap = (t_off - t_on <= 0.1 + bnd_tol) & ((g_off - g_on) > 0)
        act[:, 4] = ((t_on <= -1.0 + bnd_tol) & (g_on > 0)) | ((t_on >= T - 0.1 - bnd_tol) & (g_on < 0)) | kink_on | gap
        act[:, 5] = ((t_off <= 0.1 + bnd_tol) & (g_off > 0)) | ((t_off >= T + 1.0 - bnd_tol) & (g_off < 0)) | kink_off | gap
    dg = H.diagonal(dim1=1, dim2=2).abs()
    zero_tol = 1e-18 if dt == torch.float64 else 1e-10
    flat = (dg <= zero_tol) & (g.abs() <= zero_tol)
    ok = torch.isfinite(th).all(1) & torch.isfinite(g).all(1) & torch.isfinite(H).all((1, 2))
    return (~act) & (~flat) & ok[:, None]


def _damped_step(g, H, free, dt):
    """Scale-invariant Jacobi-preconditioned linear solve H^{-1} g restricted to `free` coordinates."""
    n, K = g.shape
    eyeK = torch.eye(K, device=g.device, dtype=dt)
    bad = ~torch.isfinite(H).all((1, 2)) | ~torch.isfinite(g).all(1)
    fr = free & ~bad[:, None]
    Ht = torch.where(bad[:, None, None], eyeK, H)
    gt = torch.where(bad[:, None], torch.zeros_like(g), g)
    diag = Ht.diagonal(dim1=1, dim2=2).abs()
    scale = torch.where(fr, diag.clamp(min=1e-30).sqrt(), torch.ones_like(diag))
    inv_s = 1.0 / scale
    Hn = Ht * (inv_s[:, :, None] * inv_s[:, None, :])
    bad2 = ~torch.isfinite(Hn).all((1, 2))
    if bool(bad2.any()):
        fr = fr & ~bad2[:, None]
        Hn = torch.where(bad2[:, None, None], eyeK, Hn)
    Hr = torch.where(fr[:, :, None] & fr[:, None, :], Hn, eyeK)
    Hr = 0.5 * (Hr + Hr.transpose(1, 2))
    ev = torch.linalg.eigvalsh(Hr)
    eig_floor = (1e-9 if dt == torch.float64 else 1e-5) * ev[:, -1].abs().clamp(min=1.0)
    mu_ = (eig_floor - ev[:, 0]).clamp(min=0)
    Hrd = Hr + mu_[:, None, None] * eyeK
    gf = torch.where(fr, gt * inv_s, torch.zeros_like(gt))
    stp_n, info = torch.linalg.solve_ex(Hrd, gf[..., None])
    stp_n = torch.where((info == 0)[:, None], stp_n[..., 0], torch.zeros_like(gf))
    return torch.where(fr, stp_n * inv_s, torch.zeros_like(stp_n))


def _attach_ift(sv, th_star, Y, Lb, Cpl, mu_p, sp, Phi0, doff, m, psi, mode, prior_w,
                k2=None, delta=None, lut_i=None, exact_hess=True, hess_eps=1e-4):
    """Attach exact implicit-function-theorem gradients wrt (Y, Lb, Cpl) at converged optimum `th_star`."""
    n, K = th_star.shape
    dt = Y.dtype
    th0 = th_star.detach().to(dt)
    # 1. Detached Hessian H = d g / d th at th0
    with torch.no_grad():
        Y_d, Lb_d = Y.detach(), Lb.detach()
        C_d = None if Cpl is None else Cpl.detach()
        g0, H_gn = _grad_at(sv, th0, Y_d, Lb_d, C_d, mu_p, sp, Phi0, doff, m, psi, mode, prior_w,
                            k2, delta, lut_i, live=False)
        if exact_hess:
            H = torch.empty(n, K, K, device=Y.device, dtype=dt)
            eps_vec = torch.full((n, K), float(hess_eps), device=Y.device, dtype=dt)
            eps_vec[:, 3] = th0[:, 3].abs().clamp(min=10.0) * float(hess_eps)
            z_lo, z_hi = sv.zr
            for j in range(K):
                ej = eps_vec[:, j]
                th_p = th0.clone(); th_m = th0.clone()
                th_p[:, j] = th0[:, j] + ej
                th_m[:, j] = th0[:, j] - ej
                if j == 2:
                    th_p[:, 2] = th_p[:, 2].clamp(z_lo, z_hi)
                    th_m[:, 2] = th_m[:, 2].clamp(z_lo, z_hi)
                denom = (th_p[:, j] - th_m[:, j]).clamp(min=1e-12)
                gp, _ = _grad_at(sv, th_p, Y_d, Lb_d, C_d, mu_p, sp, Phi0, doff, m, psi, mode, prior_w,
                                 k2, delta, lut_i, live=False)
                gm, _ = _grad_at(sv, th_m, Y_d, Lb_d, C_d, mu_p, sp, Phi0, doff, m, psi, mode, prior_w,
                                 k2, delta, lut_i, live=False)
                H[:, :, j] = (gp - gm) / denom[:, None]
            H = 0.5 * (H + H.transpose(1, 2))
            bad_h = ~torch.isfinite(H).all((1, 2))
            if bool(bad_h.any()):
                H = torch.where(bad_h[:, None, None], H_gn, H)
        else:
            H = H_gn
        free = _free_mask(th0, g0, H, mode, sv.zr, sv.T, dt)
    # 2. Live gradient g(th0; Y, Lb, Cpl) -> exact IFT step
    g_live = _grad_at(sv, th0, Y, Lb, Cpl, mu_p, sp, Phi0, doff, m, psi, mode, prior_w,
                      k2, delta, lut_i, live=True)
    stp = _damped_step(g_live, H.detach(), free, dt)
    # Zero out forward shift from residual numerical tolerance so forward value equals th0 exactly while keeping exact d(stp)/dtheta
    return th0 - (stp - stp.detach())


def solve_flat_diff(sv, o, Phi0, doff, m, psi, mode='auto', iters=20, Lam=0.257,
                    zstarts=(-0.5, 0.0, 0.5), prior_w=1.0, dnll=9.0, exact_hess=True, hess_eps=1e-4):
    """Differentiable production FourPiSolve.solve_flat (exact IFT at the converged optimum).

    Inputs match FourPiSolve.solve_flat:
      o: dict with Y [n, T, 4, 1], Lb [n, 24, 24], optional C [n, 24, 3], dxy [n, 2], z [n], ls [n, 3],
         optional k2 [n, 2, 2], optional delta [n].
      mode: 'on' (on-through only), 'kin' (kinetic only), or 'auto' (exact production on + kin with dnll selection).
    Returns dict(th [n, 3] differentiable in Y/Lb/C, sig [n, 3] detached, chi2 [n] detached, kin [n] bool)."""
    Y = o['Y']
    Lb = o['Lb']
    Cpl = o.get('C')
    dt = Y.dtype
    dev = Y.device
    n = Y.shape[0]
    T = sv.T
    if n == 0:
        return dict(th=Y.new_zeros(0, 3), sig=Y.new_zeros(0, 3), chi2=Y.new_zeros(0),
                    kin=torch.zeros(0, dtype=torch.bool, device=dev))
    dxy = o['dxy'].detach().to(dt)
    z_in = o['z'].detach().to(dt)
    ls = o['ls'].detach().to(dt)
    mu_p = torch.stack([dxy[:, 0], dxy[:, 1], z_in], 1)
    sp = torch.exp(ls)
    k2 = o.get('k2')
    delta = o.get('delta')
    lut_i = o.get('lut_i')
    if k2 is not None:
        k2 = k2.detach().to(dt)
    if delta is not None:
        delta = delta.detach().to(dt)
    if lut_i is not None:
        lut_i = lut_i.detach().long()
    Phi0_d = Phi0.detach().to(dt)
    doff_d = doff.detach().to(dt)
    m_d = None if m is None else m.detach().to(dt)
    psi_d = None if psi is None else psi.detach().to(dt)

    # 1. Production solve with no_grad (in float32 for speed with LUTs, active_set=False avoids per-iter CPU-GPU sync)
    o_ng = dict(Y=Y.detach().float(), Lb=Lb.detach().float(), dxy=dxy.float(), z=z_in.float(), ls=ls.float())
    if Cpl is not None:
        o_ng['C'] = Cpl.detach().float()
    if k2 is not None:
        o_ng['k2'] = k2.float()
    if delta is not None:
        o_ng['delta'] = delta.float()
    if lut_i is not None:
        o_ng['lut_i'] = lut_i
    Phi_f, doff_f = Phi0_d.float(), doff_d.float()
    m_f = None if m_d is None else m_d.float()
    psi_f = None if psi_d is None else psi_d.float()

    with torch.no_grad():
        if mode == 'on':
            ron = sv.solve_flat(o_ng, Phi_f, doff_f, m_f, psi_f, mode='on', iters=iters, Lam=Lam,
                                zstarts=zstarts, prior_w=prior_w, active_set=False)
            usek = torch.zeros(n, dtype=torch.bool, device=dev)
            sig = ron['sig'][:, :3].to(dt)
            chi2 = ron['chi2'].to(dt)
            th_on = ron['th'].to(dt)
            th_kin = None
        else:
            ron = sv.solve_flat(o_ng, Phi_f, doff_f, m_f, psi_f, mode='on', iters=iters, Lam=Lam,
                                zstarts=zstarts, prior_w=prior_w, active_set=False)
            o2 = dict(o_ng, z0=ron['th'][:, 2], xy0=ron['th'][:, :2])
            sv._ctx = dict(k2=o_ng.get('k2'), delta=o_ng.get('delta'), lut_i=lut_i)
            k1, _ = kin_starts({'th': torch.cat([ron['th'][:, :3], o_ng['Y'][..., 0].sum(2).clamp(min=0) / 0.85], 1)},
                               m_f, psi_f, sv)
            ton_def = torch.full((n, 1), -0.5, device=dev)
            toff_def = torch.full((n, 1), float(T) + 0.5, device=dev)
            rk = dict(
                th=torch.cat([ron['th'][:, :4], ton_def, toff_def], 1),
                sig=torch.cat([ron['sig'][:, :4], torch.zeros(n, 2, device=dev)], 1),
                chi2=ron['chi2'].clone(),
                obj=ron['obj'].clone(),
            )
            need_k = torch.arange(n, device=dev) if mode == 'kin' else torch.nonzero((k1[:, 1] > 0) | (k1[:, 2] < T))[:, 0]
            if len(need_k) > 0:
                o2_k = {kk: (vv[need_k] if torch.is_tensor(vv) else vv) for kk, vv in o2.items()}
                rk_sub = sv.solve_flat(o2_k, Phi_f[need_k], doff_f[need_k],
                                       None if m_f is None else m_f[need_k],
                                       None if psi_f is None else psi_f[need_k],
                                       mode='kin', kin0=k1[need_k], iters=iters, zstarts=(0.0,), prior_w=prior_w,
                                       active_set=False)
                better = torch.ones(len(need_k), dtype=torch.bool, device=dev) if mode == 'kin' else (rk_sub['obj'] < rk['obj'][need_k])
                if bool(better.any()):
                    idx_b = need_k[better]
                    for kk in ('th', 'sig', 'chi2', 'obj'):
                        rk[kk][idx_b] = rk_sub[kk][better]
            usek = torch.ones(n, dtype=torch.bool, device=dev) if mode == 'kin' else ((ron['chi2'] - rk['chi2']) > dnll)
            sig = torch.where(usek[:, None], rk['sig'][:, :3], ron['sig'][:, :3]).to(dt)
            chi2 = torch.where(usek, rk['chi2'], ron['chi2']).to(dt)
            th_on = ron['th'].to(dt)
            th_kin = rk['th'].to(dt)

    # 2. Fast-path when gradients are disabled (e.g. validation)
    need_grad = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (Y, Lb, Cpl))
    if not need_grad:
        th_out = th_on[:, :3] if th_kin is None else torch.where(usek[:, None], th_kin[:, :3], th_on[:, :3])
        return dict(th=th_out, sig=sig, chi2=chi2, kin=usek)

    # 3. Attach IFT gradients separately on `on` and `kin` subsets
    th_out = torch.empty(n, 3, device=dev, dtype=dt)
    idx_on = torch.nonzero(~usek)[:, 0]
    if len(idx_on) > 0:
        th_d = _attach_ift(
            sv, th_on[idx_on], Y[idx_on], Lb[idx_on],
            None if Cpl is None else Cpl[idx_on], mu_p[idx_on], sp[idx_on],
            Phi0_d[idx_on], doff_d[idx_on],
            None if m_d is None else m_d[idx_on], None if psi_d is None else psi_d[idx_on],
            'on', prior_w,
            k2=None if k2 is None else k2[idx_on], delta=None if delta is None else delta[idx_on],
            lut_i=None if lut_i is None else lut_i[idx_on],
            exact_hess=exact_hess, hess_eps=hess_eps,
        )
        th_out[idx_on] = th_d[:, :3]
    idx_k = torch.nonzero(usek)[:, 0]
    if len(idx_k) > 0:
        th_d = _attach_ift(
            sv, th_kin[idx_k], Y[idx_k], Lb[idx_k],
            None if Cpl is None else Cpl[idx_k], mu_p[idx_k], sp[idx_k],
            Phi0_d[idx_k], doff_d[idx_k],
            None if m_d is None else m_d[idx_k], None if psi_d is None else psi_d[idx_k],
            'kin', prior_w,
            k2=None if k2 is None else k2[idx_k], delta=None if delta is None else delta[idx_k],
            lut_i=None if lut_i is None else lut_i[idx_k],
            exact_hess=exact_hess, hess_eps=hess_eps,
        )
        th_out[idx_k] = th_d[:, :3]
    return dict(th=th_out, sig=sig, chi2=chi2, kin=usek)
