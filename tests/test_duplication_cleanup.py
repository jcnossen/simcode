"""Verification tests for the duplication cleanup across torch_psf, simcode, and analysis."""
import math
import os
import sys
import tempfile
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def test_torch_psf_fit_gaussian_free_sigma_xy_and_mle_compat():
    sys.path.insert(0, os.path.join(REPO, 'analysis', 'fourpi'))
    from simcode.psf import fit_gaussian_free_sigma_xy
    import mle as fourpi_mle

    torch.manual_seed(0)
    P = 15
    true_th = torch.tensor([
        [0.35, -0.40, 2500.0, 12.0, 1.25, 1.85],
        [-0.25, 0.55, 1800.0, 8.5, 2.10, 1.15],
        [0.05, 0.10, 4000.0, 15.0, 1.50, 1.50],
    ], dtype=torch.float64)
    model = fourpi_mle.GaussAstig(P)
    mu_true, _ = model(true_th)
    v = 1.5

    # 1. Direct torch_psf.gaussian.fit_gaussian_free_sigma_xy recovery
    th, crlb, chi2, dev, ll, mu = fit_gaussian_free_sigma_xy(mu_true, var=v, iters=60, dtype=torch.float64)
    assert torch.allclose(th, true_th, atol=1e-3, rtol=1e-3), f'mismatch: {th - true_th}'
    assert torch.isfinite(crlb).all() and (crlb > 0).all()
    assert chi2.abs().max() < 1e-4 and dev.abs().max() < 1e-4

    # 2. Mismatched var dtype (float32 ROIs + float64 var map) and negative shifted pixels (d + v < 0)
    mu_neg = mu_true.float().clone()
    mu_neg[:, 0, 0] = -5.0  # forces d + v < 0 on corner pixel
    var_f64 = torch.full((3, P, P), v, dtype=torch.float64)
    th_m, cr_m, *_ = fit_gaussian_free_sigma_xy(mu_neg, var=var_f64, iters=40)
    assert th_m.dtype == torch.float32 and torch.isfinite(th_m).all() and torch.isfinite(cr_m).all()

    if torch.cuda.is_available():
        th_c, cr_c, *_ = fit_gaussian_free_sigma_xy(mu_true.float().cuda(), var=var_f64, iters=40)
        assert th_c.is_cuda and torch.isfinite(th_c).all() and torch.isfinite(cr_c).all()

    # 3. analysis/fourpi/mle.py compatibility wrapper produces identical optimum
    th2, ll2, cr2, chi2_2, dev2, mu2 = fourpi_mle.lm_fit(model, mu_true, model.init(mu_true), v, iters=60)
    assert torch.allclose(th2, true_th, atol=1e-3, rtol=1e-3)
    assert torch.allclose(th2, th, atol=1e-5)
    assert torch.allclose(cr2, crlb, atol=1e-5)
    assert torch.allclose(ll2, ll, atol=1e-5)

    # 4. Empty batch safety
    e_th, e_cr, e_chi, e_dev, e_ll, e_mu = fit_gaussian_free_sigma_xy(mu_true[:0], var=v, dtype=torch.float64)
    assert e_th.shape == (0, 6) and e_mu.shape == (0, P, P)


def test_torch_psf_blur_padding_modes_and_reference():
    from simcode.psf import blur, gaussian_kernel
    from simcode.channels.front import blur as front_blur
    from simcode.plain.simulate import gauss_blur

    torch.manual_seed(1)
    x = torch.rand(3, 21, 21)

    # Independent reference check for replicate-padded Gaussian blur (sigma=1.5, r=ceil(4.5)=5)
    r = 5
    o = np.arange(-r, r + 1, dtype=np.float64)
    k_np = np.exp(-0.5 * (o / 1.5) ** 2)
    k_np /= k_np.sum()
    k_t = gaussian_kernel(1.5, 'cpu', truncate=3.0, ceil=True, dtype=torch.float64)
    assert np.allclose(k_t.numpy(), k_np, atol=1e-14)
    assert torch.equal(front_blur(x, 1.5), blur(x, 1.5, padding='replicate', truncate=3.0, ceil=True))

    # mle_bench radius=int(3*5)+1 == 16 -> kernel length 33
    assert len(gaussian_kernel(5.0, 'cpu', radius=int(3 * 5.0) + 1)) == 33

    # gauss_blur preserves sum
    gb = gauss_blur(x, 0.8)
    assert torch.allclose(gb.sum((1, 2)), x.sum((1, 2)), rtol=1e-5, atol=1e-5)

    # Integer inputs are promoted to float32 instead of truncating kernel to zero
    x_int = torch.full((2, 11, 11), 100, dtype=torch.int32)
    y_int = blur(x_int, 1.5, padding='replicate')
    assert y_int.dtype == torch.float32 and torch.allclose(y_int, torch.full((2, 11, 11), 100.0), atol=1e-4)

    # Float64 preserves float64
    y_zero = blur(x.double(), 1.5, padding='zero', truncate=3.0)
    assert y_zero.dtype == torch.float64 and y_zero.shape == x.shape


def test_detect_spots_delegates_to_torch_psf():
    from simcode.psf import detect_spots as tp_detect
    from simcode.channels.registration import detect_spots as reg_detect

    torch.manual_seed(2)
    frames = torch.randn(4, 48, 48)
    frames[1, 20, 25] += 50.0
    frames[3, 12, 33] += 45.0
    r1 = reg_detect(frames, threshold=5.0, sigma=(1.5, 5.0), nms=7, border=4, isolation=5)
    r2 = tp_detect(frames, threshold=5.0, sigma=(1.5, 5.0), nms=7, noise='mad_frame', border=4, isolation=5, median=False)
    assert len(r1['x']) == 2
    for k in ('frame', 'y', 'x', 'score'):
        assert torch.equal(r1[k], r2[k])


def test_polymap_norm_and_torchmap_channelmap_parity():
    from simcode.channels.registration import PolyMap, Norm
    from simcode.simulate.multichannel import TorchMap

    rng = np.random.default_rng(3)
    norm = PolyMap.default_norm(360, 200)
    cf = {c: rng.normal(0, 0.5, (6, 2)) for c in (1, 2, 3)}
    ci = {c: rng.normal(0, 0.5, (6, 2)) for c in (1, 2, 3)}
    pm = PolyMap(cf, ci, 2, norm)
    nm = Norm(*norm)
    tm = TorchMap(pm, 'cpu')

    x_np = rng.uniform(10, 350, (4, 15))
    y_np = rng.uniform(10, 190, (4, 15))
    assert np.array_equal(pm.feats(x_np, y_np), nm.feats(x_np, y_np, 2))

    x_t = torch.tensor(x_np, dtype=torch.float32)
    y_t = torch.tensor(y_np, dtype=torch.float32)
    for c in (0, 1, 2, 3):
        ix_np, iy_np = pm.inv(c, x_np, y_np)
        ix_t, iy_t = tm(c, x_t, y_t)
        assert not ix_t.requires_grad and not iy_t.requires_grad
        assert np.allclose(ix_t.numpy(), ix_np, atol=1e-4)
        assert np.allclose(iy_t.numpy(), iy_np, atol=1e-4)
        fx_np, fy_np = pm.fwd(c, x_np, y_np)
        fx_t, fy_t = tm.fwd(c, x_t, y_t)
        assert np.allclose(fx_t.numpy(), fx_np, atol=1e-4)
        assert np.allclose(fy_t.numpy(), fy_np, atol=1e-4)

    # Integer coordinates must promote to float (never truncate fractional shifts)
    xi = torch.tensor([100, 150], dtype=torch.long)
    yi = torch.tensor([80, 120], dtype=torch.long)
    ix_i, iy_i = tm(1, xi, yi)
    ix_ref, iy_ref = pm.inv(1, xi.numpy(), yi.numpy())
    assert ix_i.is_floating_point() and np.allclose(ix_i.numpy(), ix_ref, atol=1e-4)
    assert iy_i.is_floating_point() and np.allclose(iy_i.numpy(), iy_ref, atol=1e-4)

    # Empty tensors must work cleanly
    xe, ye = torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.float32)
    assert tm.feats(xe, ye).shape == (0, 6)
    assert tm(1, xe, ye)[0].shape == (0,)
    assert tm.fwd(1, xe, ye)[0].shape == (0,)


def test_refit_lutpsf_xy_limit_and_support():
    sys.path.insert(0, os.path.join(REPO, 'analysis', 'fourpi'))
    import refit
    import mle as fourpi_mle

    # Build a synthetic knot volume with N = 31 * S = 62 (odd multiple of S=2) so P=15 supports xy > 3 px
    S, nz, N = 2, 11, 62
    c_half = (N // S - 1) // 2
    u0 = -(c_half * S + S - 1) / S
    coords = u0 + np.arange(N, dtype=np.float32) / S
    yy, xx = np.meshgrid(coords, coords, indexing='ij')
    zs = np.linspace(-0.5, 0.5, nz, dtype=np.float32)
    vol = np.stack([np.exp(-0.5 * (xx ** 2 + yy ** 2) / (1.5 + 0.5 * z ** 2) ** 2) for z in zs])
    with tempfile.TemporaryDirectory() as td:
        fn = os.path.join(td, 'knots.npz')
        np.savez(fn, zstack=vol, S=S, u0=u0, z0=-0.5, hz=0.1)
        lut = refit.LUTPSF(fn, P_list=(15,))
        assert lut.L[15].xy_limit > 5.0
        g3 = lut.img(torch.tensor([3.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64), 15)
        g4 = lut.img(torch.tensor([4.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64), 15)
        assert not torch.allclose(g3, g4), 'offset 3 and 4 px must not be silently clamped to the same image'
        m = fourpi_mle.PSFModel(lut, 15, (-0.3, 0.3))
        assert m.xy_lim <= lut.L[15].xy_limit


def test_sample_kinetics_arbitrary_T():
    from simcode.simulate.common import sample_kinetics

    g = torch.Generator().manual_seed(7)
    q = sample_kinetics(64, 30, 0.5, device='cpu', generator=g)
    assert q.shape == (64, 30)
    assert (q >= 0.0).all() and (q <= 1.0).all()
    # On-through emitters must be 1.0 across all 30 frames (including frames >= 20)
    assert (q.sum(1) == 30.0).any()


def test_fourpi_all_three_wls_free_unets_parity_and_backward():
    from simcode.intensity_solve.fourpi_emitter_net import (
        FourPiIntensityUNet, FourPi24IntensityUNet, FourPi3BasisIntensityUNet,
    )
    from tests.test_emitter_net import _Dummy4PiSpline

    class _Spline(_Dummy4PiSpline):
        def evaluate_splines(self, pos_q, idx, grad=True):
            res = super().evaluate_splines(pos_q, idx, grad=True)
            return res if grad else res[0]

    torch.manual_seed(5)
    B, T, C, H, W, P = 1, 6, 4, 32, 32, 15
    lut = _Spline(P=P)
    cx, cy = 16, 16
    det = dict(
        b=torch.tensor([0]),
        x=torch.tensor([cx + 0.15]),
        y=torch.tensor([cy - 0.1]),
        dxy=torch.tensor([[0.15, -0.1]]),
        z=torch.tensor([0.05]),
        ctr=torch.tensor([[[cx, cy]] * C], dtype=torch.long),
        doff=torch.zeros(1, C, 2),
        p=torch.tensor([0.95]),
    )
    frames = torch.rand(B, T, C, H, W) * 10.0 + 3.0
    p_map = torch.zeros(B, H, W)
    p_map[0, cy, cx] = 0.95
    vread_map = torch.full((C, H, W), 1.5)

    for cls, kw in [
        (FourPiIntensityUNet, dict(ch=16, bf16=False)),
        (FourPi24IntensityUNet, dict(ch=16, bf16=False, linear_only=True, simple_in=True)),
        (FourPi3BasisIntensityUNet, dict(ch=16, bf16=False, linear_only=True, simple_in=True)),
        (FourPi3BasisIntensityUNet, dict(ch=16, bf16=False, linear_only=False, simple_in=False)),
    ]:
        net = cls(T=T, C=C, P=P, **kw)
        with torch.no_grad():
            net.dmap[-1].weight.normal_(0.0, 0.05)
            net.out.weight.normal_(0.0, 0.05)
        ro = net(frames, det, p_map, [lut], vread=vread_map)
        assert torch.isfinite(ro['Y']).all() and torch.isfinite(ro['Lb']).all()
        (ro['Y'].square().mean() + ro['Lb'].square().mean()).backward()
        assert net.out.weight.grad is not None and net.out.weight.grad.abs().sum() > 0


def test_pixel_lm_analytic_and_fd_parity():
    sys.path.insert(0, os.path.join(REPO, 'analysis', 'fourpi_classical'))
    import pixel_lm

    torch.manual_seed(6)
    M = 25
    A = (torch.rand(1, M, 2) + 0.1).double()
    true_th = torch.tensor([[120.0, 5.0], [80.0, 10.0]], dtype=torch.float64)
    d = (A * true_th[:, None, :]).sum(-1)

    def f(th):
        return (A * th[:, None, :]).sum(-1)

    def fj(th):
        return f(th), A.expand(len(th), M, 2)

    th0 = torch.tensor([[100.0, 2.0], [100.0, 2.0]], dtype=torch.float64)
    lo = torch.tensor([1.0, 0.1], dtype=torch.float64)
    eps = torch.tensor([1e-4, 1e-4], dtype=torch.float64)
    th_a, ll_a, mu_a = pixel_lm.lm_poisson_j(fj, d, th0, 1.3, lo=lo, iters=30)
    th_f, ll_f, mu_f = pixel_lm.lm_poisson(f, d, th0, 1.3, eps=eps, lo=lo, iters=30)
    assert torch.allclose(th_a, true_th, atol=1e-5)
    assert torch.allclose(th_f, th_a, atol=1e-5)
    assert torch.allclose(ll_f, ll_a, atol=1e-5)
    Fa = pixel_lm.fisher_j(fj, th_a, 1.3)
    Ff = pixel_lm.fisher(f, th_f, 1.3, eps)
    assert torch.allclose(pixel_lm.crlb(Fa), pixel_lm.crlb(Ff), rtol=1e-4)
