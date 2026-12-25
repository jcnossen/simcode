"""
Prior + intensity covariance in the pattern solve. CPU, no model files. Run: python tests/test_joint_solve.py
(or pytest tests)
  - the solve's cost (fast _eval, c = 0 and c > 0) equals the explicit block-diagonal Gaussian cost
"""
import math, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _case(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    T = 6
    k = 2 * math.pi / 2.1
    ang = torch.tensor([0, 0, 0, 1, 1, 1]); ph = torch.tensor([0, 2.09, 4.19, 0, 2.09, 4.19])
    pt1 = torch.stack([torch.where(ang == 0, k, 0.0), torch.where(ang == 1, k, 0.0), ph, torch.full((T,), 0.9), torch.ones(T)], 1)
    pt = pt1[None].expand(n, T, 5).contiguous()
    xy = torch.rand(n, 2, generator=g) * 3
    B = 400 + 600 * torch.rand(n, generator=g)
    from simcode.position_solve import pattern as C
    il, _, _ = C.illum_at(pt, xy[:, 0], xy[:, 1])
    I = B[:, None] * il + 15 * torch.randn(n, T, generator=g)
    A = torch.randn(n, T, T, generator=g) * 3
    L = torch.linalg.cholesky(A @ A.transpose(1, 2) + 200 * torch.eye(T))
    sp = 0.1 + 0.2 * torch.rand(n, 2, generator=g)
    r0 = xy + sp * torch.randn(n, 2, generator=g)
    return I, L, r0, sp, pt, B


def _explicit_cost(p, I, L, r0, sp, pt, cmult):
    from simcode.position_solve import pattern as C
    n, T = I.shape
    il, _, _ = C.illum_at(pt, p[:, 0], p[:, 1])
    mu = p[:, 2:3] * il                                                       # no kinetics (on-fraction 1)
    S = L @ L.transpose(1, 2)
    D = torch.diag_embed((cmult * mu.clamp(min=0)) ** 2 + (1e-6 if cmult > 0 else 0.0))
    S0 = S.clone()
    Sd = S + D
    eI = mu - I
    ep = (p[:, :2] - r0) / sp
    q = (ep ** 2).sum(1) + (eI[:, None, :] @ torch.linalg.solve(Sd, eI[..., None]))[:, 0, 0]
    ldx = torch.logdet(Sd) - torch.logdet(S0) if cmult > 0 else 0.0
    return q + ldx


def test_cost_equals_explicit_joint():
    from simcode.position_solve import widefield as MF
    I, L, r0, sp, pt, B = _case()
    n, T = I.shape
    p = torch.cat([r0 + 0.05, B[:, None], B[:, None], torch.full((n, 1), -1.0), torch.full((n, 1), T + 1.0)], 1)
    Sig = L @ L.transpose(1, 2)
    for cmult in (0.0, 0.1):
        if cmult > 0:
            Lc = torch.linalg.cholesky(Sig); ld0 = 2 * torch.log(Lc.diagonal(dim1=1, dim2=2)).sum(1)
            args = (None, Sig, ld0)
        else:
            Lfix = torch.linalg.solve_triangular(torch.linalg.cholesky(Sig), torch.eye(T).expand(n, T, T), upper=False)
            args = (Lfix, None, None)
        rI, JI, rp, cost = MF._eval(p, pt, I, r0, sp, *args, cmult, False, T)
        ref = _explicit_cost(p, I, L, r0, sp, pt, cmult)
        assert torch.allclose(cost.double(), ref.double(), rtol=2e-4, atol=1e-3), (cmult, (cost - ref).abs().max())


def test_reference_vs_fast():
    from simcode.position_solve import widefield as SV
    I, L, r0, sp, pt, B = _case(48, 2)
    Sig = L @ L.transpose(1, 2)
    a = SV.fringe_posterior(I, Sig, r0, sp, pt, [r0], cmult=0.1, compile='off')
    assert torch.isfinite(a['r_pm']).all() and torch.isfinite(a['s_pm']).all()


def test_kinetic_average():
    """kinetic model averaging (position_solve.widefield.model_average): weights in [0, 1]; an emitter on through the window -> mostly the
    non-kinetic model, one that switches off half way -> mostly the kinetic one; 'none' / 'kinetic' = one model."""
    from simcode.position_solve import widefield as SV
    from simcode.position_solve import pattern as C
    I, L, r0, sp, pt, B = _case(64, 3)
    n = len(I)
    il, _, _ = C.illum_at(pt, r0[:, 0], r0[:, 1])
    on = torch.ones(n, 6); on[n // 2:, 3:] = 0.0                                # second half: off after frame 3
    Ig = 2000 * il * on + 15 * torch.randn(n, 6, generator=torch.Generator().manual_seed(5))
    Sig = L @ L.transpose(1, 2)
    kw = dict(cmult=0.05)
    a = SV.fringe_posterior(Ig, Sig, r0, sp, pt, [r0], **kw)
    assert ((a['kin'] >= 0) & (a['kin'] <= 1 + 1e-5)).all() and torch.allclose(a['w'].sum(1), torch.ones(n), atol=1e-5)
    assert float(a['kin'][: n // 2].median()) < 0.3 and float(a['kin'][n // 2:].median()) > 0.9, (a['kin'][: n // 2].median(), a['kin'][n // 2:].median())
    assert torch.allclose((a['w'][..., None] * torch.where(a['w'][..., None] > 0, a['R'], torch.zeros_like(a['R']))).sum(1), a['r_pm'], atol=1e-5)
    for m, k in (('none', 0.0), ('kinetic', 1.0)):
        c = SV.fringe_posterior(Ig, Sig, r0, sp, pt, [r0], kin=m, **kw)
        assert torch.allclose(c['kin'], torch.full((n,), k)) and c['R'].shape[1] == a['R'].shape[1] // 2
    assert abs(SV.kin_penalty(6) - 2 * math.log(6)) < 1e-12


def test_solve_cal():
    """the solve calibration: model calibration + dataset brightness noise c."""
    from simcode.position_solve import widefield as SV
    c = SV.solve_cal(dict(prior_off=[0, 0], box=1.5, mix_T=1.0), 0.12)
    assert SV.brightness_noise(c) == 0.12 and SV.pattern_cal(dict(box=1.5), dict(cmult=0.2))['cmult'] == 0.2
    assert SV.pattern_cal(dict(box=1.5), dict(cmult=0.2, cov_scale=0.8))['cov_scale'] == 0.8
    for bad in (lambda: SV.pattern_cal(dict(box=1.5), dict(k=0)), lambda: SV.brightness_noise(dict(box=1.5))):
        try: bad(); raise AssertionError('must raise')
        except KeyError: pass


if __name__ == '__main__':
    for f in (test_cost_equals_explicit_joint, test_reference_vs_fast, test_kinetic_average, test_solve_cal):
        f(); print('ok', f.__name__)
