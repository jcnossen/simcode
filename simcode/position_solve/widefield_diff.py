"""Differentiable production position solve (implicit function theorem at the optimum): gradients of the widefield solve's
posterior-mean position (widefield.fringe_posterior -> finish: r_pm) with respect to its inputs I, Sig (or the factor L), C.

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


def _optimum_ift(o, I, Sig, r0, sp, pt, Cj, cmult, kin, dr, box, polish=30):
    """per (row, start) optimum of one model with implicit gradients: (p [n, H, 6] differentiable in theta, cost [n, H] (envelope)).
    The production LM's point is first polished to a stationary point of its own cost (exact-Hessian projected Newton with
    backtracking, theta fixed): with cmult > 0 the LM's normal equations leave out the dependence of Sigma(p) on mu(p) and of its
    log-determinant while its accept test uses the full cost, so it stalls short of the minimum (AUDIT.md); the IFT needs g = 0."""
    n, H, _ = o['p_full'].shape
    Tn = I.shape[1]
    P = o['p_full'].detach().reshape(n*H, 6)
    ok = torch.isfinite(P).all(1)
    ri = torch.arange(n, device=I.device).repeat_interleave(H)
    st = (r0[:, None] + dr).reshape(n*H, 2)
    lo_xy, hi_xy = st - box, st + box
    sel = lambda t: None if t is None else t[ri]
    cols = _free_cols(kin)
    ci = torch.tensor(cols, device=I.device)
    Pz = torch.where(ok[:, None], P, torch.zeros_like(P))

    def full(qv):
        x = Pz.index_copy(1, ci, qv)
        return torch.cat([x[:, :3], x[:, 2:3], x[:, 4:]], 1)            # B copy in col 3 (the solver keeps p[:, 3] = p[:, 2])

    def make_cost(Iv, Cv, Sv):
        Lfix, Sg, ld0 = _theta(Iv, Sv, cmult)
        def cost(qv):
            return PS._eval(full(qv), pt[ri], Iv[ri], r0[ri], PS.prior_whitener(sp)[ri], Cv[ri], sel(Lfix), sel(Sg), sel(ld0), float(cmult), kin, Tn)[3]
        return cost

    def derivs(cost, qv, create):
        with torch.enable_grad():
            qv = qv if qv.requires_grad else qv.detach().requires_grad_(True)
            c = cost(qv)
            g = torch.autograd.grad(c.sum(), qv, create_graph=True)[0]
            Hs = torch.stack([torch.autograd.grad(g[:, j].sum(), qv, retain_graph=True)[0] for j in range(len(cols))], 1)
        return c, (g if create else g.detach()), Hs.detach()

    def bounds(qv):
        """lower / upper limits of the free coordinates (widefield._clamp) [M, K] each"""
        lo = [lo_xy[:, 0], lo_xy[:, 1], torch.ones_like(qv[:, 0])]; hi = [hi_xy[:, 0], hi_xy[:, 1], torch.full_like(qv[:, 0], float('inf'))]
        if kin:
            lo += [torch.full_like(qv[:, 0], -1.0), qv[:, 3] + 0.25]; hi += [torch.full_like(qv[:, 0], Tn - 0.25), torch.full_like(qv[:, 0], Tn + 1.0)]
        return torch.stack(lo, 1), torch.stack(hi, 1)

    def free_mask(qv, g, Hs):
        lo, hi = bounds(qv)
        act = ((qv <= lo + 1e-9) & (g > 0)) | ((qv >= hi - 1e-9) & (g < 0))
        if kin:          # on / off time at a frame boundary: a kink of the piecewise-linear on-fraction (pattern.onfrac), a non-smooth
            kink = (qv[:, 3:] - qv[:, 3:].round()).abs() < 1e-7          # minimum there stays there under small changes: held fixed
            act = act | torch.cat([torch.zeros_like(kink[:, :1]).expand(-1, 3), kink], 1)
        dg = Hs.diagonal(dim1=1, dim2=2).abs()
        flat = (dg <= 1e-9*dg.amax(1, keepdim=True).clamp(min=1e-30)) & (g.abs() <= 1e-9*g.abs().amax(1, keepdim=True).clamp(min=1e-30))
        return ~act & ~flat & ok[:, None]

    def newton(g, Hs, free):
        eye = torch.eye(len(cols), device=I.device, dtype=Hs.dtype).expand_as(Hs)
        Hr = torch.where(free[:, :, None] & free[:, None, :], Hs, eye)
        return (torch.linalg.pinv(Hr, hermitian=True)@torch.where(free, g, torch.zeros_like(g))[..., None])[..., 0]

    # 1. polish at fixed theta
    cost0 = make_cost(I.detach(), Cj.detach(), Sig.detach())
    q = Pz[:, cols].clone()
    for _ in range(polish):
        c, g, Hs = derivs(cost0, q, False)
        free = free_mask(q, g, Hs)
        ev = torch.linalg.eigvalsh(torch.where(free[:, :, None] & free[:, None, :], Hs, torch.eye(len(cols), device=I.device, dtype=Hs.dtype)))
        mu_ = (-ev[:, 0] + 1e-9*ev[:, -1].abs()).clamp(min=0)                  # damping: the free block made positive definite
        stp = newton(g, Hs + mu_[:, None, None]*torch.eye(len(cols), device=I.device, dtype=Hs.dtype), free)
        t = torch.ones(len(q), device=I.device, dtype=q.dtype); done = torch.zeros(len(q), dtype=torch.bool, device=I.device)
        qn = q.clone()
        for _k in range(30):
            lo, hi = bounds(q)
            cand = torch.maximum(torch.minimum(q - t[:, None]*stp, hi), lo)
            with torch.no_grad():
                cc = cost0(cand)
            acc = ~done & (cc <= c)
            qn = torch.where(acc[:, None], cand, qn); done |= acc
            t = torch.where(done, t, t*0.5)
            if bool(done.all()): break
        if float((qn - q).abs().max()) < 1e-12: q = qn; break
        q = qn
    # 2. implicit derivative at the stationary point with theta live
    cost1 = make_cost(I, Cj, Sig)
    c, g, Hs = derivs(cost1, q.detach().requires_grad_(True), True)
    free = free_mask(q, g.detach(), Hs)
    qd = q.detach() - newton(g, Hs, free)
    p = torch.where(ok[:, None], full(qd), P)
    return p.view(n, H, 6), torch.where(ok, c, torch.full_like(c, float('inf'))).view(n, H), float(g.detach()[free].abs().max()) if free.any() else 0.0


def fringe_posterior_diff(I, Sig, r0, sp, pt, bases, Cj, nf=1, box=1.5, kin='average', iters=30, temp=1.0, dedup=0.15, cmult=0.0,
                          compile='off'):
    """widefield.fringe_posterior with implicit gradients of r_pm (module doc) -> the model_average dict (r_pm differentiable)"""
    with torch.no_grad():
        dr = PS.start_offsets(pt, r0, bases, nf)
        kw = dict(iters=iters, box=box, cmult=cmult, compile=compile)
        o0 = PS.pattern_solve_all(I.detach(), Sig.detach(), r0, sp, pt, dr, Cj.detach(), kinetics=False, **kw) if kin != 'kinetic' else None
        o1 = PS.pattern_solve_all(I.detach(), Sig.detach(), r0, sp, pt, dr, Cj.detach(), kinetics=True, **kw) if kin != 'none' else None
    def live(o, k_):
        if o is None:
            return None
        p, c, gmax = _optimum_ift(o, I, Sig, r0, sp, pt, Cj, cmult, k_, dr, box)
        od = dict(o)
        od['r'] = torch.where(torch.isfinite(p[..., :2]), p[..., :2], o['r'])
        od['nll'] = torch.where(torch.isfinite(o['nll']), c, o['nll'])
        return od
    return PS.model_average(PS.kin_models(kin, live(o0, False), live(o1, True), T=I.shape[1]), temp=temp, dedup=dedup)


def solve_emitters_diff(o, pt_win, b, cal, nf=1, kin='average', **opts):
    """widefield.solve_emitters with implicit gradients of r (= r_pm) in o['I'], o['L'], o['C'] (s / s_cal without gradient)"""
    I, Sig, r0, sp, ph, Cj = PS.solve_inputs(o, cal, mm=PS._mm)
    s = fringe_posterior_diff(I, Sig, r0.detach(), sp.detach(), C.scale_rel(pt_win[b], o.get('relg')), [r0.detach()], Cj, nf=nf,
                              box=cal['box'], kin=kin, temp=cal['mix_T'], cmult=PS.brightness_noise(cal), **opts)
    with torch.no_grad():
        f = PS.finish({k: (v.detach() if torch.is_tensor(v) else v) for k, v in s.items()}, I.detach(), Sig.detach(), r0, sp)
    f['r'] = s['r_pm']
    return f
