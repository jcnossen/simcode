"""CPU checks of simcode.intensity_solve.eval_position: the brightness-noise covariance K against a Monte Carlo of the simulator's
multiplier recipe, the consistent bound against the empirical covariance of an efficient (Gauss-Newton ML) estimate under that
noise model, and the Dexp-table truth rule."""
import math
import numpy as np
import torch

from simcode.intensity_solve import eval_position as EP


def test_bright_K_matches_simulator_recipe():
    g = torch.Generator().manual_seed(0)
    N, asd, ssd, fsd = 400000, 0.18, 0.07, 0.10
    ang = torch.tensor([0, 0, 0, 1, 1, 1])
    ea = torch.exp(asd*torch.randn(N, 2, generator=g)); ea = ea/ea.mean(1, keepdim=True)       # acquisition.AcquisitionSim.scene
    es = 1 + ssd*torch.randn(N, 6, generator=g)
    m = ea[:, ang]*es*(1 + fsd*torch.randn(N, 6, generator=g))
    Kmc = torch.cov(m.double().T)
    K = EP.bright_K(ang[None], np.array([asd]), ssd, fsd)[0]
    assert torch.allclose(K, Kmc, atol=1.5e-3), (K, Kmc)
    assert abs(float(m.mean()) - 1) < 2e-3


def test_consistent_bound_is_attained_by_ml():
    """ML (Gauss-Newton on x, y, B with the full Sigma) on draws mu + N(0, Sigma): its covariance -> the bound (high photons)"""
    from simcode.position_solve.pattern import illum_at
    g = torch.Generator().manual_seed(1)
    k = 2*math.pi/2.6
    ang = torch.tensor([0.3, 0.3 + math.pi/2]).repeat_interleave(3)
    ph = torch.tensor([0., 2*math.pi/3, 4*math.pi/3]).repeat(2)
    pt = torch.stack([k*torch.cos(ang), k*torch.sin(ang), ph, torch.full((6,), 0.9), torch.full((6,), 1/6)], -1)[None].double()
    x0, y0, B0 = torch.tensor([0.37]).double(), torch.tensor([1.21]).double(), 3000.
    il = illum_at(pt, x0, y0)[0]
    Ni = B0*il
    var = Ni + 40.
    K = EP.bright_K(torch.tensor([[0, 0, 0, 1, 1, 1]]), np.array([0.15]), 0.07, 0.10)
    Cb = EP.consistent_bound(pt, x0, y0, Ni, var, K)[0].double()
    Sig = torch.diag(var[0]) + Ni[0][:, None]*Ni[0][None]*K[0]
    Lc = torch.linalg.cholesky(Sig); Li = torch.linalg.inv(Lc)
    n = 20000
    I = Ni + (Lc@torch.randn(6, n, generator=g, dtype=torch.float64)).T
    p = torch.cat([x0.expand(n)[:, None], y0.expand(n)[:, None], torch.full((n, 1), B0, dtype=torch.float64)], 1)
    P = pt.expand(n, 6, 5)
    for _ in range(8):
        il_, dx, dy = illum_at(P, p[:, 0], p[:, 1])
        mu = p[:, 2:3]*il_
        J = torch.stack([p[:, 2:3]*dx, p[:, 2:3]*dy, il_], -1)
        Jw = Li@J; rw = (Li@(I - mu)[..., None])[..., 0]
        p = p + torch.linalg.solve(Jw.transpose(1, 2)@Jw, (Jw.transpose(1, 2)@rw[..., None]))[..., 0]
    Cemp = torch.cov(p[:, :2].T)
    assert torch.allclose(Cemp.diagonal(), Cb.diagonal(), rtol=0.06), (Cemp, Cb)


def test_nearest_truth_and_selection():
    b = torch.tensor([0, 0, 1])
    xy = torch.tensor([[1.0, 1.0], [5.0, 5.0], [2.0, 2.0]])
    s = torch.full((3, 2), 0.1)
    fov = torch.tensor([0, 1]); gx = torch.tensor([1.05, 2.5]); gy = torch.tensor([1.0, 2.0])
    ex, ey, fp = EP.nearest_truth(b, xy, s, fov, gx, gy)
    assert torch.allclose(ex, torch.tensor([-0.05, 3.95, -0.5]), atol=1e-6) and fp.tolist() == [False, True, True]
    st = EP.selection_stats(np.array([0.9, 0.9, 0.5]), s.numpy(), ex.numpy(), ey.numpy(), fp.numpy(), 100., 0.15)
    assert st['n'] == 2 and abs(st['fp'] - 0.5) < 1e-9 and abs(st['rms_tp_nm'] - 0.05*100/math.sqrt(2)) < 1e-4
