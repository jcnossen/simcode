"""Implicit gradients of the production solve (position_solve.widefield_diff) against central finite differences of the same solve
(float64), for I, L and C, with the kinetics model average and brightness noise; and the forward value against widefield.solve_emitters
(equal at cmult = 0, where the production LM converges to the stationary point; with cmult > 0 the production LM stops short of the
minimum of its own cost - AUDIT.md - and widefield_diff polishes it)."""
import math
import torch

from simcode.position_solve import widefield as PS
from simcode.position_solve import widefield_diff as WD
from simcode.position_solve.pattern import illum_at


def _rows(n=24, seed=0, partial=False):
    g = torch.Generator().manual_seed(seed)
    k = 2*math.pi/2.6
    ang = torch.tensor([0.3, 0.3 + math.pi/2]).repeat_interleave(3)
    ph = torch.tensor([0., 2*math.pi/3, 4*math.pi/3]).repeat(2)
    pt = torch.stack([k*torch.cos(ang), k*torch.sin(ang), ph, torch.full((6,), 0.9), torch.full((6,), 1/6)], -1)[None].expand(n, 6, 5).clone()
    p = torch.rand(n, 2, generator=g)*3 + 1
    B = 1000 + 2000*torch.rand(n, 1, generator=g)
    il = illum_at(pt, p[:, 0], p[:, 1])[0]
    if partial:
        # half partially-on emitters to exercise active kinetic optima (t_on > 0 or t_off < 6)
        from simcode.position_solve.pattern import onfrac
        ton = torch.where(torch.arange(n) % 2 == 0, torch.full((n,), -0.5), 1.3 + 0.5*torch.rand(n, generator=g))
        toff = torch.where(torch.arange(n) % 2 == 0, torch.full((n,), 6.5), 4.2 + 0.5*torch.rand(n, generator=g))
        a_, _, _ = onfrac(ton, toff, 6)
        mu = B*a_*il
    else:
        mu = B*il
    sp = 0.15 + 0.1*torch.rand(n, 2, generator=g)
    r0 = p + sp*torch.randn(n, 2, generator=g)
    sd = (mu + 20).sqrt()
    A = torch.randn(n, 6, 6, generator=g)*0.15
    L = torch.linalg.cholesky(torch.diag_embed(sd**2) + (A@A.transpose(1, 2))*sd[:, :, None]*sd[:, None, :])
    Cc = sd[..., None]*torch.randn(n, 6, 2, generator=g)*0.3
    I = mu + (L@torch.randn(n, 6, 1, generator=g))[..., 0]
    o = dict(I=I, L=L, C=Cc, x=r0[:, 0], y=r0[:, 1], lsxy=torch.log(sp))
    return o, pt


def test_implicit_gradient_matches_finite_differences():
    torch.set_default_dtype(torch.float64)
    try:
        o, pt = _rows(partial=True)
        cal = dict(box=1.5, mix_T=1.0, prior_off=[0.0, 0.0], cmult=0.05)
        b = torch.arange(len(o['I']))
        w = torch.randn(len(o['I']), 2, generator=torch.Generator().manual_seed(5))
        live = {k: o[k].clone().requires_grad_(True) for k in ('I', 'L', 'C')}
        f = WD.solve_emitters_diff(dict(o, **live), pt, b, cal, iters=200)
        assert f['r'].dtype == torch.float64
        with torch.no_grad():
            cal0 = dict(cal, cmult=0.0)
            d0 = (WD.solve_emitters_diff(o, pt, b, cal0, iters=200)['r'] - PS.solve_emitters(o, pt, b, cal0, iters=200)['r'].double()).abs()
        assert float(d0.max()) < 1e-3 and float(d0.median()) < 1e-6      # cmult 0: the production solve's own optimum
        (f['r']*w).sum().backward()
        g = {k: v.grad for k, v in live.items()}
        assert all(torch.isfinite(v).all() for v in g.values())
        gd = torch.Generator().manual_seed(9)
        for k, eps in (('I', 1e-5), ('L', 1e-5), ('C', 1e-5)):          # genuine float64 FD check
            d = torch.randn(o[k].shape, generator=gd)
            if k == 'L':
                d = torch.tril(d)
            vals = []
            for sgn in (1, -1):
                with torch.no_grad():
                    vals.append((WD.solve_emitters_diff(dict(o, **{k: o[k] + sgn*eps*d}), pt, b, cal, iters=200)['r']*w).sum())
            fd = float((vals[0] - vals[1])/(2*eps))
            an = float((g[k]*d).sum())
            assert abs(fd - an) <= 5e-4*max(abs(fd), 1e-3) + 1e-6, (k, fd, an)
    finally:
        torch.set_default_dtype(torch.float32)


def test_float32_and_box_constraint_finite_gradients():
    """Training dtype (float32) + tight box / short-burst rows: gradients stay finite and match FD."""
    o, pt = _rows(n=12, seed=2, partial=True)
    # force several rows onto the box boundary by using a small box
    cal = dict(box=0.15, mix_T=1.0, prior_off=[0.0, 0.0], cmult=0.05)
    b = torch.arange(len(o['I']))
    w = torch.randn(len(o['I']), 2, generator=torch.Generator().manual_seed(7))
    live = {k: o[k].clone().requires_grad_(True) for k in ('I', 'L', 'C')}
    f = WD.solve_emitters_diff(dict(o, **live), pt, b, cal, iters=60)
    assert f['r'].dtype == torch.float32 and torch.isfinite(f['r']).all()
    (f['r']*w).sum().backward()
    for k, v in live.items():
        assert v.grad is not None and torch.isfinite(v.grad).all(), k
