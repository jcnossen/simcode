"""Convention test of the production position solve (position_solve.widefield) for the position-intensity coupling C.

Generative model the solve assumes (solve_inputs / pattern_solve_all._eval):
  rp = (p_true - r0) / sp ~ N(0, 1)          (detector position r0, calibrated sigma sp [n, 2])
  I  = mu(p_true) - C rp - L e,  e ~ N(0, 1)  (I = I_true - C rp - noise; Sig = L L^T is the CONDITIONAL covariance)
i.e. I_true = I + C rp + L e: exactly the direct estimator's convention (direct_int.nll_int: It - I - Cpl z_p, z_p = (true - det) / sigma),
so C = Cpl with sp = exp(lsig) and L = the conditional factor o['L'] (not the marginal one).
On draws from this model the solve must be unbiased and its reported sigma (s_cal) calibrated; with the sign of C flipped it is not."""
import math
import torch

from simcode.position_solve import widefield as PS


def _draw(n=3000, seed=0, c_scale=1.0):
    g = torch.Generator().manual_seed(seed)
    k = 2*math.pi/2.6                                                    # px^-1 (pitch 2.6 px), two angles x three phases
    ang = torch.tensor([0.3, 0.3 + math.pi/2]).repeat_interleave(3)
    ph = torch.tensor([0., 2*math.pi/3, 4*math.pi/3]).repeat(2)
    pt1 = torch.stack([k*torch.cos(ang), k*torch.sin(ang), ph, torch.full((6,), 0.9), torch.full((6,), 1/6)], -1)
    pt = pt1[None].expand(n, 6, 5).clone()
    p = torch.rand(n, 2, generator=g)*4
    B = 800 + 2000*torch.rand(n, 1, generator=g)
    from simcode.position_solve.pattern import illum_at
    mu = B*illum_at(pt, p[:, 0], p[:, 1])[0]
    sp = 0.15 + 0.1*torch.rand(n, 2, generator=g)
    rp = torch.randn(n, 2, generator=g)
    r0 = p - sp*rp
    sd = (mu + 20).sqrt()
    L = torch.diag_embed(sd)
    C = c_scale*sd[..., None]*torch.randn(n, 6, 2, generator=g)*0.8
    I = mu - (C*rp[:, None]).sum(-1) - sd*torch.randn(n, 6, generator=g)
    return I, L, C, r0, sp, pt, p


def _solve(I, L, C, r0, sp, pt, kin):
    Sig = L@L.transpose(1, 2) + 1e-3*torch.eye(6)
    s = PS.fringe_posterior(I, Sig, r0, sp, pt, [r0], C, nf=1, box=1.5, kin=kin, cmult=0.0)
    f = PS.finish(s, I, Sig, r0, sp)
    return f['r'], f['s_cal']


def test_coupling_unbiased_and_calibrated():
    I, L, C, r0, sp, pt, p = _draw()
    for kin in ('none', 'average'):
        r, s = _solve(I, L, C, r0, sp, pt, kin)
        e = r - p
        ok = (e.abs() < 0.5).all(1)                                      # drop the rare wrong-fringe rows (k . e ~ 2 pi)
        assert ok.float().mean() > 0.97
        z = e[ok]/s[ok]
        se = e[ok].std(0)/math.sqrt(int(ok.sum()))
        assert (e[ok].mean(0).abs() < 4*se).all(), (kin, e[ok].mean(0), se)
        zr = z.pow(2).mean(0).sqrt()
        assert ((zr > 0.92) & (zr < 1.08)).all(), (kin, zr)


def test_coupling_sign_matters():
    I, L, C, r0, sp, pt, p = _draw(c_scale=2.0, seed=1)
    r, s = _solve(I, L, C, r0, sp, pt, 'none')
    rn, sn = _solve(I, L, -C, r0, sp, pt, 'none')
    ok = ((r - p).abs() < 0.5).all(1) & ((rn - p).abs() < 0.5).all(1)
    zr = ((r - p)[ok]/s[ok]).pow(2).mean().sqrt(); zn = ((rn - p)[ok]/sn[ok]).pow(2).mean().sqrt()
    assert zr < 1.08 and zn > 1.3, (zr, zn)
