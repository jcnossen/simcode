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


def test_sample_sim_exponential_blinking_and_geometries():
    from simcode.simulate.sample import SampleSim, frame_on_fractions

    g = torch.Generator().manual_seed(7)
    s = SampleSim(H=64, W=64, T=6, margin=4, px_um=0.128, dev='cpu', generator=g)

    # 1. Exact stationarity & theoretical on-through fraction for stationary Exp(tau) over T=6
    tau = 10.0
    dens_px = 0.01
    nb = 400
    bl = s.sample_blinking(nb, dens=dens_px, tau=tau, T=6, margin=4, dens_unit='px')
    q = bl['onf']
    assert q.shape[1] == 6 and (q >= 0.0).all() and (q <= 1.0).all()
    assert (q.sum(1) > 0).all()
    area = (64 + 8) * (64 + 8)
    expected_per_frame = dens_px * area
    per_frame_mean = q.sum(0) / nb
    assert torch.allclose(per_frame_mean, torch.full((6,), expected_per_frame), rtol=0.05), (
        f'non-stationary mean per frame: {per_frame_mean.tolist()} vs {expected_per_frame}'
    )
    emp_through = (q.sum(1) >= 6.0 - 1e-6).float().mean().item()
    theo_through = math.exp(-6.0 / tau) / (1.0 + 6.0 / tau)
    assert abs(emp_through - theo_through) < 0.015, f'through {emp_through:.4f} vs {theo_through:.4f}'

    # 2. Fixed-n conditional blinking matches the same exact on-through fraction & supports arbitrary T=30
    _, _, q_fix = s.sample_blinking_fixed_n(20000, tau=tau, T=6)
    emp_fix = (q_fix.sum(1) >= 6.0 - 1e-6).float().mean().item()
    assert abs(emp_fix - theo_through) < 0.015, f'fixed-n through {emp_fix:.4f} vs {theo_through:.4f}'
    _, _, q30 = s.sample_blinking_fixed_n(128, tau=40.0, T=30)
    assert q30.shape == (128, 30) and (q30 >= 0.0).all() and (q30 <= 1.0).all() and (q30.sum(1) == 30.0).any()

    # 3. Purely uniform 2D/3D positions and brightness (no structure priors)
    bl_um = s.sample_blinking(8, dens=(0.05, 0.5), tau=(15.0, 80.0), T=6, dens_unit='um', min_per_fov=2)
    N = len(bl_um['fov'])
    x2, y2 = s.sample_positions_2d(N, margin=4)
    assert x2.shape == (N,) and y2.shape == (N,)
    assert (x2 >= -4.0).all() and (x2 <= 68.0).all() and (y2 >= -4.0).all() and (y2 <= 68.0).all()
    x3, y3, z3 = s.sample_positions_3d(N, (-0.5, 0.5), margin=4)
    assert x3.shape == (N,) and y3.shape == (N,) and z3.shape == (N,)
    assert (z3 >= -0.5).all() and (z3 <= 0.5).all()
    assert frame_on_fractions(bl_um['t0'], bl_um['t1'], 6).shape == (N, 6)
    br = s.sample_brightness(bl_um['fov'], 450.0, 0.5, F_rng=(60.0, 6000.0))
    assert (br >= 60.0).all() and (br <= 6000.0).all()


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


def test_solve_flat_accepts_k2_and_builds_all_angle_tables():
    from simcode.position_solve.fourpi import FourPiSolve
    from tests.test_emitter_net import _Dummy4PiSpline

    class _Spline(_Dummy4PiSpline):
        def evaluate_splines(self, pos_q, idx, grad=True):
            res = super().evaluate_splines(pos_q, idx, grad=True)
            return res if grad else res[0]

    lut = _Spline(P=11)
    sv = FourPiSolve(lut, (('flat', 0.0),), P=11, dev='cpu', zr=(-0.2, 0.2))
    # Verify unified _build_angle_tables across all 4 table builders
    sv.build_flat_tables(xr=0.4, hx=0.4, zr=(-0.2, 0.2), hz=0.2)
    assert sv.tabs_angle[0].shape[:2] == (4, 21) and sv._flat_meta['coh'] == 1.0
    sv.build_mf_tables(xr=0.4, hx=0.4, zr=(-0.2, 0.2), hz=0.2)
    assert sv.tabs_angle[0].shape[:2] == (4, 21) and sv._mf_meta['tau'] == 0.003
    sv.build_k3_tables(xr=0.4, hx=0.4, zr=(-0.2, 0.2), hz=0.2)
    assert sv.tabs_angle[0].shape[:2] == (4, 63) and sv._k3_meta['ridge'] == 1e-6
    sv.build_wcan_tables(xr=0.4, hx=0.4, zr=(-0.2, 0.2), hz=0.2)
    assert sv.tabs_angle[0].shape[:2] == (4, 147) and sv._wcan_meta['ridge'] == 1e-6

    # Verify solve_flat accepts explicit k2 (regression for processing/fourpi.py _run_solver)
    sv.build_flat_tables(xr=0.4, hx=0.4, zr=(-0.2, 0.2), hz=0.2)
    n, T = 2, 6
    o = dict(
        Y=torch.full((n, T, 4, 1), 100.0),
        Lb=torch.eye(24)[None].expand(n, 24, 24).contiguous() * 10.0,
        C=torch.zeros(n, 24, 3),
        dxy=torch.zeros(n, 2),
        z=torch.zeros(n),
        ls=torch.full((n, 3), -2.0),
    )
    k2 = ((3.84, -0.02), (0.01, 3.85))
    r = sv.solve_flat(o, torch.zeros(n), torch.zeros(n, 4, 2), torch.full((n, T), 0.8),
                      torch.zeros(n, T), mode='on', iters=3, zstarts=(0.0,), k2=k2)
    assert r['th'].shape == (n, 4) and torch.isfinite(r['th']).all()


def test_load_fourpi_framewise_ignores_linear_readout_and_front_rejects_emitter_net(tmp_path):
    import pytest
    from simcode.intensity_solve.framewise_int_4pi import FramewiseIntNet4Pi
    from simcode.intensity_solve.emitter_net import save_intensity_net
    from simcode.intensity_solve.fourpi_emitter_net import load_fourpi_intensity_net

    net = FramewiseIntNet4Pi(T=6, C=4, K=11, cin_det=8, cs=4, ch=(8, 16), cf=8, hc=8, bf16=False, cov_hidden=16)
    p = tmp_path / 'fw4.pt'
    save_intensity_net(p, net, dict(arch='framewise_int_4pi', wls_free=True, model=net.kwargs()))
    loaded, info = load_fourpi_intensity_net(p, dev='cpu', linear_readout=True, dxy_sigma_scale=15.0)
    assert info['arch'] == 'framewise_int_4pi' and isinstance(loaded, FramewiseIntNet4Pi)

    # WidefieldFront must cleanly reject removed mode='emitter_net'
    from simcode.processing.front import WidefieldFront
    import simcode.detector.infer as _inf
    orig = _inf.load_model

    class _DummyDet:
        window = 6
        unet_shared = None
        unet_combiner = None

    _inf.load_model = lambda *a, **k: (_DummyDet(), {})
    try:
        with pytest.raises(ValueError, match="emitter_net"):
            WidefieldFront('dummy.pt', dev='cpu', int_cfg={'mode': 'emitter_net'})
    finally:
        _inf.load_model = orig


def test_shared_3map_and_ift_helpers():
    from simcode.intensity_solve.hybrid_int import decode_cov_head, pixel_var_from, pixel_nll_from
    from simcode.intensity_solve.framewise_int_4pi import FramewiseIntNet4Pi
    from simcode.intensity_solve.train_framewise import step_slow_slope_controller, update_slope_freeze
    from simcode.position_solve.widefield_diff import jacobi_damped_solve

    torch.manual_seed(11)
    # decode_cov_head matches manual L = A * Dg * N
    M, d, n = 6, 2, 4
    n_off = M * (M - 1) // 2
    qh = torch.randn(n, M + n_off + M * d)
    A = torch.full((n,), 120.0)
    tril = torch.tril_indices(M, M, -1)
    L, Cpl, sig = decode_cov_head(qh, A, M, n_off, d, tril)
    assert L.shape == (n, M, M) and Cpl.shape == (n, M, d) and sig.shape == (n, M)
    assert torch.allclose(sig, torch.sqrt((L * L).sum(-1) + (Cpl * Cpl).sum(-1)))

    # pixel_var_from / pixel_nll_from work on both 4D (TIRF) and 5D (4Pi)
    y4, rn4 = torch.rand(2, 6, 16, 16) * 20, torch.ones(2, 16, 16)
    y5, rn5 = torch.rand(2, 6, 4, 16, 16) * 20, torch.ones(2, 4, 16, 16)
    assert pixel_var_from(y4, rn4).shape == y4.shape
    assert pixel_var_from(y5, rn5).shape == y5.shape
    assert torch.isfinite(pixel_nll_from(y4, y4 * 0.2, y4 * 0.8, rn4))
    assert torch.isfinite(pixel_nll_from(y5, y5 * 0.2, y5 * 0.8, rn5))

    # jacobi_damped_solve solves exact PD linear system on free coordinates and zeros blocked ones
    H = torch.diag_embed(torch.tensor([[4.0, 9.0, 16.0]], dtype=torch.float64))
    g = torch.tensor([[8.0, 27.0, 32.0]], dtype=torch.float64)
    free = torch.tensor([[True, False, True]])
    stp = jacobi_damped_solve(g, H, free)
    assert torch.allclose(stp, torch.tensor([[2.0, 0.0, 2.0]], dtype=torch.float64), atol=1e-10)

    # Slow slope controller + freeze rule
    net = FramewiseIntNet4Pi(T=6, C=4, K=9, cin_det=8, cs=4, ch=(8, 16), cf=8, hc=8, bf16=False, cov_hidden=16)
    cfg = dict(w_slope=0.8, slope_start=10, slope_ramp=10, slope_mode='slow', slope_ema_beta=0.5,
               slope_every=1, slope_gain=0.1, slope_tol=0.02, slope_lam_min=0.2, slope_lam_max=5.0,
               freeze_lt02=0.05, freeze_rms_rise=0.15)
    nb = len(net.slope_lambda)
    ls = step_slow_slope_controller(net, torch.full((nb,), 0.85, requires_grad=True), torch.ones(nb, dtype=torch.bool), 20, cfg)
    assert torch.isfinite(ls) and (net.slope_lambda > 0).all()
    res = dict(sum_rel_rmse=0.2, sum_ratio_lt02=0.01)
    update_slope_freeze(net, net, res, 10, cfg)
    assert res['ctl_frozen'] == 0.0 and abs(res['pre_slope_sum_rms'] - 0.2) < 1e-6
    res2 = dict(sum_rel_rmse=0.3, sum_ratio_lt02=0.01)
    update_slope_freeze(net, net, res2, 25, cfg)
    assert res2['ctl_frozen'] == 1.0

