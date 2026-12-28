"""Differentiable production position solve (implicit function theorem at the optimum): gradients of the widefield solve's
posterior-mean position (widefield.fringe_posterior -> finish: r_pm) with respect to its inputs I and Sig (or the factor L).

Why not autograd through the solver: widefield.pattern_solve_all runs 30 Levenberg-Marquardt iterations with accept / reject
(torch.where on the cost), box clamps and a min over the kinetic starts, on n x H x n_k rows; unrolled autograd would carry all
iterates (memory x 30), its gradient is that of the truncated iteration rather than of the optimum, and fringe_posterior /
solve_emitters are @torch.no_grad.

Here (stage-2 training of the intensity estimator through the production solve):
  1. the production solve itself (no_grad) gives, per row and fringe start h and per model (non-kinetic / kinetic), the optimum p*_h
     (x, y, B [, t_on, t_off]) and its active constraints (widefield.pattern_solve_all: p_full, active);
  2. at p*_h the cost f(p, theta) of widefield._eval (theta = I, the whitening of Sig, C; the same function, incl. the brightness
     noise c and its log-determinant) is re-evaluated with theta live; g = d f / d p (create_graph) and the EXACT Hessian
     H = d^2 f / d p^2 (K backward passes, K = 3 or 5 free parameters) at p*_h;
  3. p_h(theta) = p*_h - H^-1 g(p*_h, theta) with H detached: value p*_h (g = 0 at an interior optimum), derivative
     -H^-1 d g / d theta = the implicit-function-theorem derivative of the optimum. Coordinates at an active constraint (box, B >= 1,
     the on / off-time limits) and coordinates the cost does not depend on locally (an on / off time outside the window: zero
     Hessian row) are held fixed (zero derivative; the remaining block of H is used, pseudo-inverse for a degenerate block);
  4. the costs f(p*_h, theta) enter the mode weights (envelope theorem: d f(p*(theta), theta) / d theta = the partial derivative at
     p*), and widefield.model_average forms r_pm = sum_h w_h r_h with the dedup / selection decisions of the forward pass.
The reported sigmas (s, s_pm, s_cal) are returned without gradient.
"""
import torch

from . import widefield as PS
from . import pattern as C


IFT_MIN_EIG = 1e-3


def jacobi_damped_solve(g, H, free, min_eig_gate=None):
    """Scale-invariant Jacobi-preconditioned linear solve H^{-1} g restricted to `free` coordinates.
    Shared by widefield_diff and fourpi_diff; guards against non-finite or ill-conditioned Hessians.
    When `min_eig_gate` is set (for final IFT steps), rows whose Jacobi-scaled free Hessian has
    minimum eigenvalue <= min_eig_gate (non-PD / saddle or near-singular) are gated to zero step
    and zero implicit gradient rather than amplified by an eigenvalue-shifted inverse."""
    K = g.shape[1]
    dt = g.dtype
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
    if min_eig_gate is not None:
        non_pd = ev[:, 0] <= float(min_eig_gate)
        if bool(non_pd.any()):
            fr = fr & ~non_pd[:, None]
    eig_floor = (1e-9 if dt == torch.float64 else 1e-5) * ev[:, -1].abs().clamp(min=1.0)
    mu_ = (eig_floor - ev[:, 0]).clamp(min=0)
    Hrd = Hr + mu_[:, None, None] * eyeK
    gf = torch.where(fr, gt * inv_s, torch.zeros_like(gt))
    stp_n, info = torch.linalg.solve_ex(Hrd, gf[..., None])
    stp_n = torch.where((info == 0)[:, None], stp_n[..., 0], torch.zeros_like(gf))
    return torch.where(fr, stp_n * inv_s, torch.zeros_like(stp_n))


def _free_cols(kin):
    """columns of p [.., 6] that are free parameters: x, y, B (col 2; col 3 is its copy) [, t_on, t_off]"""
    return [0, 1, 2, 4, 5] if kin else [0, 1, 2]


def _theta(I, Sig, cmult):
    """the solve's per-row noise inputs: Lfix = L^-1 (cmult = 0) or Sig itself + its log-det (cmult > 0), as pattern_solve_all"""
    Tn = I.shape[1]
    Lc = torch.linalg.cholesky(Sig)
    if cmult > 0:
        return None, Sig, 2*torch.log(Lc.diagonal(dim1=1, dim2=2)).sum(1)
    Lfix = torch.linalg.solve_triangular(Lc, torch.eye(Tn, device=I.device, dtype=I.dtype).expand_as(Sig), upper=False)
    return Lfix, None, None


def _solve_inputs_typed(o, cal):
    """Like widefield.solve_inputs, but preserves float64 when o['I'] is float64 (for FD gradient checks)."""
    dt = o['I'].dtype if o['I'].is_floating_point() else torch.float32
    I = o['I'].to(dt); L = o['L'].to(dt)
    ph = I.sum(1)
    Sig = PS._mm(L, L.transpose(1, 2)) + 1e-3 * torch.eye(I.shape[1], device=I.device, dtype=dt)
    r0 = torch.stack([o['x'], o['y']], 1).to(dt) - torch.tensor(cal['prior_off'], device=I.device, dtype=dt)[None]
    sp = o['lsxy'].to(dt).exp()
    a = float(cal.get(PS.CS_KEY, 1.0))
    if a != 1.0:
        Sig = (a * a) * Sig
    return I, Sig, r0, sp, ph


def _optimum_ift(o, I, Sig, r0, sp, pt, cmult, kin, dr, box, polish=None):
    """per (row, start) optimum of one model with implicit gradients: (p [n, H, 6] differentiable in theta, cost [n, H] (envelope)).
    When cmult > 0 the production LM's point is first polished to a stationary point of its own cost (exact-Hessian projected Newton
    with backtracking, theta fixed): with cmult > 0 the LM's normal equations leave out the dependence of Sigma(p) on mu(p) and of
    its log-determinant while its accept test uses the full cost, so it stalls short of the minimum (AUDIT.md); the IFT needs g = 0.
    Handles both independent box bounds and the coupled kinetic boundary t_off - t_on >= 0.25 via an orthonormal basis rotation."""
    n, H, _ = o['p_full'].shape
    Tn = I.shape[1]
    dt = I.dtype
    if polish is None:
        polish = 0 if cmult == 0 else 30
    P = o['p_full'].detach().to(dt).reshape(n*H, 6)
    ok = torch.isfinite(P).all(1)
    ri = torch.arange(n, device=I.device).repeat_interleave(H)
    st = (r0[:, None] + dr).reshape(n*H, 2)
    lo_xy, hi_xy = st - box, st + box
    sel = lambda t: None if t is None else t[ri]
    cols = _free_cols(kin)
    K = len(cols)
    ci = torch.tensor(cols, device=I.device)
    Pz = torch.where(ok[:, None], P, torch.zeros_like(P))
    eyeK = torch.eye(K, device=I.device, dtype=dt)
    eps_tol = 1e-11 if dt == torch.float64 else 1e-5
    bnd_tol = 1e-9 if dt == torch.float64 else 1e-6
    inv_sqrt2 = 0.7071067811865476

    def full(qv):
        x = Pz.index_copy(1, ci, qv)
        return torch.cat([x[:, :3], x[:, 2:3], x[:, 4:]], 1)            # B copy in col 3 (the solver keeps p[:, 3] = p[:, 2])

    def make_cost(Iv, Sv):
        Lfix, Sg, ld0 = _theta(Iv, Sv, cmult)
        def cost(qv):
            return PS._eval(full(qv), pt[ri], Iv[ri], r0[ri], PS.prior_whitener(sp)[ri], sel(Lfix), sel(Sg), sel(ld0), float(cmult), kin, Tn)[3]
        return cost

    def derivs(cost, qv, create):
        with torch.enable_grad():
            qv = qv if qv.requires_grad else qv.detach().requires_grad_(True)
            c = cost(qv)
            g = torch.autograd.grad(c.sum(), qv, create_graph=True)[0]
            Hs = torch.stack([torch.autograd.grad(g[:, j].sum(), qv, retain_graph=True)[0] for j in range(K)], 1)
        return c, (g if create else g.detach()), Hs.detach()

    def basis_and_free(qv, g, Hs):
        """Return orthonormal basis B [M, K, K] and free-direction mask [M, K] in that basis.
        For active coupled kinetic constraint t_off - t_on == 0.25 (with g_off - g_on > 0), rotates (t_on, t_off)
        into sliding direction (e_on + e_off)/sqrt(2) (free unless box/kink/flat) and normal (e_off - e_on)/sqrt(2) (blocked)."""
        M = len(qv)
        Bmat = eyeK.expand(M, K, K).clone()
        act = torch.cat([
            ((qv[:, :2] <= lo_xy + bnd_tol) & (g[:, :2] > 0)) | ((qv[:, :2] >= hi_xy - bnd_tol) & (g[:, :2] < 0)),
            (qv[:, 2:3] <= 1.0 + bnd_tol) & (g[:, 2:3] > 0),
        ], 1)
        if kin:
            t_on, t_off = qv[:, 3], qv[:, 4]
            g_on, g_off = g[:, 3], g[:, 4]
            gap_act = (t_off - t_on <= 0.25 + bnd_tol) & ((g_off - g_on) > 0)
            kink_on = (t_on - t_on.round()).abs() < 1e-7
            kink_off = (t_off - t_off.round()).abs() < 1e-7
            act_on_box = ((t_on <= -1.0 + bnd_tol) & (g_on > 0)) | ((t_on >= Tn - 0.25 - bnd_tol) & (g_on < 0)) | kink_on
            act_off_box = ((t_off >= Tn + 1.0 - bnd_tol) & (g_off < 0)) | kink_off
            # Along the coupled face t_off = t_on + 0.25, sliding direction has gradient (g_on + g_off) / sqrt(2)
            g_slide = g_on + g_off
            act_slide = (((t_on <= -1.0 + bnd_tol) & (g_slide > 0))
                         | ((t_off >= Tn + 1.0 - bnd_tol) & (g_slide < 0))
                         | kink_on | kink_off)
            if bool(gap_act.any()):
                Bmat[gap_act, 3, 3] = inv_sqrt2
                Bmat[gap_act, 4, 3] = inv_sqrt2
                Bmat[gap_act, 3, 4] = -inv_sqrt2
                Bmat[gap_act, 4, 4] = inv_sqrt2
            act_3 = torch.where(gap_act, act_slide, act_on_box)
            act_4 = torch.where(gap_act, torch.ones_like(gap_act), act_off_box)
            act = torch.cat([act, act_3[:, None], act_4[:, None]], 1)
        # Rotate g and Hs into the Bmat basis to test flatness along kinetic directions (e.g. t_on < 0 or t_off > T where onfrac is constant)
        gt = (Bmat.transpose(1, 2) @ g[..., None])[..., 0]
        Ht = Bmat.transpose(1, 2) @ Hs @ Bmat
        dg = Ht.diagonal(dim1=1, dim2=2).abs()
        zero_tol = 1e-20 if dt == torch.float64 else 1e-12
        flat = (dg <= zero_tol) & (gt.abs() <= zero_tol)
        return Bmat, (~act & ~flat & ok[:, None])

    def damped_step(g, Hs, Bmat, free, min_eig_gate=None):
        """Scale-invariant (Jacobi-preconditioned) damped Newton / IFT step in the Bmat basis."""
        gt = (Bmat.transpose(1, 2) @ g[..., None])[..., 0]
        Ht = Bmat.transpose(1, 2) @ Hs @ Bmat
        stp_t = jacobi_damped_solve(gt, Ht, free, min_eig_gate=min_eig_gate)
        return (Bmat @ stp_t[..., None])[..., 0]

    # 1. polish at fixed theta (needed when cmult > 0 where LM's GN normal equations omit dSigma/dp and d log det / dp)
    q = Pz[:, cols].clone()
    if polish > 0:
        cost0 = make_cost(I.detach(), Sig.detach())
        for _ in range(polish):
            c, g, Hs = derivs(cost0, q, False)
            Bmat, free = basis_and_free(q, g, Hs)
            stp = damped_step(g, Hs, Bmat, free)
            t = torch.ones(len(q), device=I.device, dtype=dt); done = torch.zeros(len(q), dtype=torch.bool, device=I.device)
            qn = q.clone()
            for _k in range(30):
                cand = PS._clamp(full(q - t[:, None]*stp), lo_xy, hi_xy, Tn)[:, cols]
                with torch.no_grad():
                    cc = cost0(cand)
                acc = ~done & (cc <= c)
                qn = torch.where(acc[:, None], cand, qn); done |= acc
                t = torch.where(done, t, t*0.5)
                if bool(done.all()): break
            rel = float(((qn - q).abs() / q.abs().clamp(min=1.0)).max())
            q = qn
            if rel < eps_tol: break
    # 2. implicit derivative at the stationary point with theta live
    cost1 = make_cost(I, Sig)
    c, g, Hs = derivs(cost1, q.detach().requires_grad_(True), True)
    Bmat, free = basis_and_free(q, g.detach(), Hs)
    qd = q.detach() - damped_step(g - g.detach(), Hs, Bmat, free, min_eig_gate=IFT_MIN_EIG)
    p = torch.where(ok[:, None], full(qd), P)
    gt_det = (Bmat.transpose(1, 2) @ g.detach()[..., None])[..., 0]
    return p.view(n, H, 6), torch.where(ok, c, torch.full_like(c, float('inf'))).view(n, H), float(gt_det[free].abs().max()) if free.any() else 0.0


def fringe_posterior_diff(I, Sig, r0, sp, pt, bases, nf=1, box=1.5, kin='none', iters=30, temp=1.0, dedup=0.15, cmult=0.0,
                          compile='off', polish=None):
    """widefield.fringe_posterior with implicit gradients of r_pm (module doc) -> the model_average dict (r_pm differentiable)"""
    with torch.no_grad():
        dr = PS.start_offsets(pt, r0, bases, nf)
        kw = dict(iters=iters, box=box, cmult=cmult, compile=compile)
        o0 = PS.pattern_solve_all(I.detach(), Sig.detach(), r0, sp, pt, dr, kinetics=False, **kw) if kin != 'kinetic' else None
        o1 = PS.pattern_solve_all(I.detach(), Sig.detach(), r0, sp, pt, dr, kinetics=True, **kw) if kin != 'none' else None
    def live(o, k_):
        if o is None:
            return None
        p, c, gmax = _optimum_ift(o, I, Sig, r0, sp, pt, cmult, k_, dr, box, polish=polish)
        od = dict(o)
        od['r'] = torch.where(torch.isfinite(p[..., :2]), p[..., :2], o['r'].to(p.dtype))
        od['nll'] = torch.where(torch.isfinite(o['nll']), c, o['nll'].to(c.dtype))
        return od
    return PS.model_average(PS.kin_models(kin, live(o0, False), live(o1, True), T=I.shape[1]),
                            temp=temp, dedup=dedup, select_best=(kin == 'best'))


def solve_emitters_diff(o, pt_win, b, cal, nf=1, kin='none', **opts):
    """widefield.solve_emitters with implicit gradients of r (= r_pm) in o['I'], o['L'] (s / s_cal without gradient)"""
    I, Sig, r0, sp, ph = _solve_inputs_typed(o, cal)
    s = fringe_posterior_diff(I, Sig, r0.detach(), sp.detach(), C.scale_rel(pt_win[b].to(I.dtype), o.get('relg')), [r0.detach()], nf=nf,
                              box=cal['box'], kin=kin, temp=cal['mix_T'], cmult=PS.brightness_noise(cal), **opts)
    with torch.no_grad():
        f = PS.finish({k: (v.detach() if torch.is_tensor(v) else v) for k, v in s.items()}, I.detach(), Sig.detach(), r0, sp)
    f['r'] = s['r_pm']
    return f
