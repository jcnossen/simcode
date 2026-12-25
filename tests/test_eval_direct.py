"""CPU checks of simcode.intensity_solve.eval_direct helpers (CRLB of a flat-bg PSF fit, depth / phase estimator, stats keys)."""
import numpy as np
import torch

from simcode.intensity_solve import eval_direct as ED


def test_crlb_flat_known_limits():
    P = 9
    g = torch.zeros(1, P, P); g[0, 4, 4] = 1.0                              # all photons in one pixel
    I = torch.tensor([400.]); b = torch.zeros(1, P, P) + 1e-9; rn2 = torch.zeros(1, P, P) + 1e-9
    cr = ED.crlb_flat(g, b, rn2, I, torch.ones(1, P, P, dtype=torch.bool))
    assert abs(float(cr) - 400.) < 1.                                       # Poisson: var = I


def test_sim_depth_phase_exact():
    n = 5
    phi = np.tile(np.array([0, 2*np.pi/3, 4*np.pi/3, 0.3, 0.3 + 2*np.pi/3, 0.3 + 4*np.pi/3]), (n, 1))
    ang = np.tile(np.array([0, 0, 0, 1, 1, 1]), (n, 1))
    I = 100*(1 + 0.6*np.cos(phi - 0.5))
    m, th, mn = ED.sim_depth_phase(I, ang, phi)
    assert np.allclose(m, 0.6) and np.allclose(th, 0.5) and np.allclose(mn, 100)


def test_stats_perfect_estimate():
    rng = np.random.default_rng(0)
    n = 50
    Tt = rng.uniform(50, 300, (n, 6, 1))
    D = dict(CR=np.full((n, 6, 1), 4.0), GM=np.ones((n, 6, 1)), SIG=np.ones((n, 6, 1)), ZM=np.full(n, 6.))
    r = ED.stats(Tt.copy(), Tt, D, np.ones(n, bool))
    assert r['n'] == n and abs(r['I_rel_rmse']) < 1e-12 and r['crlb_ratio'] == 0 and abs(r['mahal2_dof'] - 1) < 1e-12
