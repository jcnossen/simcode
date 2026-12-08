"""3-map hybrid intensity estimator (simcode.intensity_solve.hybrid_int): CPU shapes, I = sum of the own map, gate bounds, losses finite,
gradients to U-Net / head / covariance, adaptive slope weights; GPU: the simulator truth decomposition (bg + all-emitter = noiseless
frame, own stamps sum to the all-emitter map)."""
import math

import pytest
import torch

from simcode.intensity_solve import direct_int as DI
from simcode.intensity_solve import hybrid_int as HI


def _batch(B=2, T=6, H=32, W=32, n=10, K=13, seed=0):
    g = torch.Generator().manual_seed(seed)
    bg_t = 3 + torch.rand(B, T, H, W, generator=g)
    em_t = torch.zeros(B, T, H, W)
    b = torch.randint(0, B, (n,), generator=g)
    ctr = torch.randint(8, 24, (n, 2), generator=g)
    own_t = torch.zeros(n, T, K, K)
    o_ = torch.arange(K) - K//2
    psf = torch.exp(-(o_[None, :]**2 + o_[:, None]**2)/(2*1.3**2)); psf = psf/psf.sum()
    phot = 200 + 800*torch.rand(n, T, generator=g)
    for i in range(n):
        own_t[i] = phot[i][:, None, None]*psf
        em_t[b[i], :, ctr[i, 1] - K//2:ctr[i, 1] + K//2 + 1, ctr[i, 0] - K//2:ctr[i, 0] + K//2 + 1] += own_t[i]
    rn2 = torch.ones(B, H, W)
    frames = torch.poisson(bg_t + em_t) + torch.randn(B, T, H, W, generator=g)
    p = torch.rand(n, generator=g)*0.5 + 0.5
    det = dict(b=b, ctr=ctr, off=torch.rand(n, 2, generator=g) - 0.5, lsig=torch.full((n, 2), math.log(0.1)), p=p,
               splat=HI.splat_map(B, H, W, b, ctr, p))
    ie = torch.arange(n - 2)                                      # the last two: false positives (zero own map)
    own_t[n - 2:] = 0
    matched = torch.zeros(n, dtype=torch.bool); matched[ie] = True
    pos = ctr.float() + det['off']
    return dict(frames=frames, rn2=rn2, bg_t=bg_t, em_t=em_t, det=det, own_t=own_t, ie=ie, matched=matched,
                It=own_t[ie].sum((-1, -2))[:, :, None], pos_true=pos[ie] + 0.05, pos_det=pos[ie], lsig=det['lsig'][ie])


def _net(K=13):
    return HI.HybridIntNet(T=6, K=K, ch=(8, 16, 16), cf=8, hc=8, bf16=False, cov_hidden=16)


def test_shapes_sum_and_gate():
    torch.manual_seed(0)
    v = _batch()
    net = _net()
    fd, ho = net(v['frames'], v['rn2'], v['det'])
    n = len(v['det']['b'])
    assert fd['bg'].shape == v['bg_t'].shape and fd['em'].shape == v['em_t'].shape and (fd['bg'] >= 0).all() and (fd['em'] >= 0).all()
    assert ho['own'].shape == (n, 6, 13, 13) and ho['I'].shape == (n, 6, 1) and ho['L'].shape == (n, 6, 6) and ho['Cpl'].shape == (n, 6, 2)
    assert torch.allclose(ho['I'][:, :, 0], ho['own'].sum((-1, -2)))
    assert (ho['own'] >= 0).all() and (ho['own'] <= ho['em_s'] + 1e-5).all()


def test_losses_finite_and_gradients():
    torch.manual_seed(1)
    v = _batch()
    net = _net()
    for m in (net.cov[-1],):
        torch.nn.init.normal_(m.weight, std=1e-3)
    fd, ho = net(v['frames'], v['rn2'], v['det'])
    adaptive = DI.AdaptiveSlope()
    loss, parts = HI.hybrid_loss(fd, ho, v, {}, adaptive=adaptive, net=net, slope_cfg=dict(min_count=1, reduce=False))
    assert torch.isfinite(loss) and all(k in parts for k in ('map_bg', 'map_em', 'map_own', 'map_oth', 'map_fp', 'pix_nll', 'joint_nll', 'ratio_loss'))
    assert torch.isfinite(net.ratio_ema).any() and torch.isfinite(net.slope_ema).any()      # controller measurements updated
    loss.backward()
    for name in ('unet.enc.0.0.weight', 'h1.weight', 'h3.weight', 'cov.0.weight'):
        p = dict(net.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_adaptive_slope_weights():
    ad = DI.AdaptiveSlope(tol=0.02, eta=1.0, lam_max=3.0)
    lam = torch.zeros(3)
    ok = torch.tensor([True, True, False])
    for _ in range(10):
        ad.update(lam, torch.tensor([0.8, 1.01, 0.5]), ok)
    assert abs(float(lam[0]) - 1.8) < 1e-5 and float(lam[1]) == 0 and float(lam[2]) == 0      # rises / stays at 0 inside tol / untouched
    for _ in range(100):
        ad.update(lam, torch.tensor([0.5, 1.0, 0.5]), ok)
    assert float(lam[0]) == 3.0                                                                  # bounded
    for _ in range(200):
        ad.update(lam, torch.tensor([1.0, 1.0, 0.5]), ok)
    assert float(lam[0]) == 0.0                                                                  # relaxes inside tol
    s = torch.tensor([0.9, 1.0, 0.7], requires_grad=True)
    l = ad.loss(torch.tensor([2., 2., 2.]), s, ok)
    assert abs(float(l.detach()) - (2*0.01)/2) < 1e-6                  # mean over the 2 valid bins (ok.sum() = 2)


def test_pixel_var_depends_only_on_observed_inputs():
    """pixel_var must depend only on (frames, rn2) so weighted map MSE is unbiased for E[u_true | y]."""
    v = _batch()
    pv1 = HI.pixel_var(v)
    v2 = dict(v, bg_t=v['bg_t']*10.0, em_t=v['em_t']*10.0)
    pv2 = HI.pixel_var(v2)
    assert torch.equal(pv1, pv2) and (pv1 >= 1.0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='TIRF simulator is CUDA-only')
def test_simulator_truth_decomposition():
    from pathlib import Path
    from simcode.detector.sim import SimWindow
    live = Path('/home/jc/simcode2/out/exp_schemes/wide36_unified/live_wide36.args.json')
    if not live.exists():
        pytest.skip('live args not available')
    S = SimWindow(str(live), 5, 4, size=64, halo=0, label_min=200., photon_label='detected')
    for rs in S.live.gen.all_rs():
        rs.record_psf = True; rs.record_em = True
    sc = next(iter(S.scenes(1, seed=5)))
    T, T0 = S.T, S.mid*S.T
    em, bg = sc['em'].float(), DI.window_bg(S, sc)
    fr = S.window_frames(sc)
    mu = em + bg
    z = (fr - mu)/torch.sqrt(mu + sc['rn'].float()**2)
    assert abs(float(z.mean())) < 0.05 and abs(float(z.std()) - 1) < 0.1, (float(z.mean()), float(z.std()))
    # own stamps of ALL emitters with light in the window, painted at their rounded positions, reproduce the all-emitter map
    g = sc['gt']
    gi = torch.nonzero(g['phot'][:, T0:T0 + T].sum(1) > 0)[:, 0]
    R = g['psf_img'].shape[-1]
    ctr = torch.stack([torch.round(g['x'][gi]), torch.round(g['y'][gi])], 1).long()
    own = HI.own_targets(sc, gi, ctr, R, T0, T)
    from simcode.intensity_solve.fourpi import paint
    B, _, H, W = em.shape
    rec = torch.zeros(B, T, 1, H, W, device=em.device)
    h = R//2
    o = torch.arange(R, device=em.device) - h
    for i in range(0, len(gi), 512):
        sl = slice(i, i + 512)
        X = ctr[sl, 0, None] + o; Y = ctr[sl, 1, None] + o
        ok = ((Y >= 0) & (Y < H))[:, :, None] & ((X >= 0) & (X < W))[:, None, :]
        bb = g['fov'][gi[sl]].long()
        for t in range(T):
            idx = (bb[:, None, None].expand(-1, R, R)[ok], Y.clamp(0, H - 1)[:, :, None].expand(-1, R, R)[ok], X.clamp(0, W - 1)[:, None, :].expand(-1, R, R)[ok])
            rec[:, t, 0].index_put_(idx, own[sl, t][ok], accumulate=True)
    err = (rec[:, :, 0] - em).abs().max()/em.abs().max()
    assert err < 1e-4, float(err)


def test_binned_sum_ratio_and_ema_controller():
    It = torch.tensor([[100.]*6, [300.]*6, [100.]*6])[:, :, None]          # window sums 600, 1800, 600
    I = It*torch.tensor([0.5, 1.0, 1.5])[:, None, None]
    r, ok = DI.binned_sum_ratio(I, It, bins=(150., 1000.), min_count=1, reduce=False)
    assert torch.allclose(r, torch.tensor([1.0, 1.0])) and ok.all()          # bin 1: (300 + 900) / 1200
    r, ok = DI.binned_sum_ratio(I[:2], It[:2], bins=(150., 1000.), min_count=1, reduce=False)
    assert abs(float(r[0]) - 0.5) < 1e-6
    ad = DI.AdaptiveSlope(tol=0.02, eta=1.0)
    lam, ema = torch.zeros(2), torch.full((2,), float('nan'))
    ad.update(lam, torch.tensor([0.5, 1.0]), torch.tensor([True, True]), ema, beta=0.9)
    assert torch.allclose(ema, torch.tensor([0.5, 1.0])) and abs(float(lam[0]) - 0.48) < 1e-6 and float(lam[1]) == 0
    ad.update(lam, torch.tensor([1.0, 1.0]), torch.tensor([True, True]), ema, beta=0.9)
    assert abs(float(ema[0]) - 0.55) < 1e-6 and abs(float(lam[0]) - (0.48 + 0.43)) < 1e-6      # follows the EMA, not the step value
