"""CPU unit tests of the direct intensity estimator (simcode.intensity_solve.direct_int): shapes for T C = 6 (TIRF) and 24 (4Pi), the per-patch
scaling, zero-initialised heads (I = A, bg = b0, no coupling), finite loss and gradients, both covariance parametrisations."""
import math

import pytest
import torch

from simcode.intensity_solve import direct_int as DI


def _batch(n=5, T=6, C=1, P=17, d=2, seed=0, bg=3.0, rn2=1.3):
    g = torch.Generator().manual_seed(seed)
    o = torch.arange(P, dtype=torch.float32) - P//2
    off = (torch.rand(n, C, 2, generator=g) - 0.5)
    psf = torch.exp(-0.5*((o[None, None, None, :] - off[..., 0, None, None])**2 + (o[None, None, :, None] - off[..., 1, None, None])**2)/1.3**2)
    psf = psf/psf.sum((-1, -2), keepdim=True)                                   # [n, C, P, P]
    It = 100 + 400*torch.rand(n, T, C, generator=g)
    mu = bg + It[..., None, None]*psf[:, None]
    y = torch.poisson(mu, generator=g) + math.sqrt(rn2)*torch.randn(mu.shape, generator=g)
    valid = torch.ones(n, C, P, P, dtype=torch.bool)
    return dict(y=y, rn2=torch.tensor(rn2), valid=valid, off=off, lsig=torch.log(0.1 + 0.2*torch.rand(n, d, generator=g)),
                p=torch.rand(n, generator=g), It=It, bgt=torch.full((n, T, C), bg),
                pos_true=torch.randn(n, d, generator=g)*0.1, pos_det=torch.zeros(n, d))


@pytest.mark.parametrize('T,C,d', [(6, 1, 2), (6, 4, 3)])
@pytest.mark.parametrize('cov', ['full', 'lowrank'])
def test_shapes_init_loss(T, C, d, cov):
    torch.manual_seed(0)
    net = DI.DirectIntNet(T=T, C=C, d=d, cov=cov, ch=16, ch2=16, dm=32, nlayer=2, nhead=2)
    v = _batch(T=T, C=C, d=d)
    o = net(DI.net_inputs(v))
    n, K = 5, T*C
    assert o['I'].shape == (n, T, C) and o['bg'].shape == (n, T, C) and o['sd_bg'].shape == (n, T, C)
    assert o['L'].shape == (n, K, K) and o['Cpl'].shape == (n, K, d) and o['sig'].shape == (n, T, C)
    # zero-initialised heads: I = A, bg = b0, no coupling, diagonal L
    assert torch.allclose(o['I'], o['A'][:, None, None].expand(n, T, C))
    assert torch.equal(o['bg'], o['b0'])
    assert torch.count_nonzero(o['Cpl']) == 0
    assert torch.allclose(o['L'], torch.diag_embed(o['L'].diagonal(dim1=1, dim2=2)), atol=1e-5)
    loss, parts, _ = DI.loss_of(net, v, 1.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert net.head.weight.grad.abs().sum() > 0          # the zero-initialised covariance / coupling head gets gradient
    for k in ('nll', 'nll_p', 'nll_bg', 'C_rel', 'zp_rms'):
        assert math.isfinite(parts[k])


def test_scaling_round_trip():
    v = _batch(n=4, T=6, C=4, bg=5.0, rn2=2.0)
    s = DI.scale_inputs(v['y'], v['rn2'], v['valid'], v['off'])
    b0, A = s['b0'], s['A']
    assert (b0 - 5.0).abs().max() < 1.5                          # border median ~ the flat background
    x = s['pix'][:, :, :, 0]
    back = x*torch.sqrt(b0.clamp(min=0)[..., None, None] + 2.0) + b0[..., None, None]
    assert torch.allclose(back, v['y'], atol=1e-3)
    xs = s['pix'][:, :, :, 1]
    back2 = xs*A[:, None, None, None, None]/DI.Q_SIG + b0[..., None, None]
    assert torch.allclose(back2, v['y'], atol=1e-2)
    ref = (v['y'] - b0[..., None, None]).sum((-1, -2)).mean((1, 2)).clamp(min=50.)
    assert torch.allclose(A, ref)
    # A ~ the mean true photons of the patches (flat bg removed)
    assert ((A - v['It'].mean((1, 2))).abs()/v['It'].mean((1, 2))).max() < 0.3


def test_border_median_invalid_pixels():
    y = torch.full((2, 6, 1, 17, 17), 4.0)
    y[:, :, :, :, :3] = 100.                                     # invalid columns hold garbage
    valid = torch.ones(2, 1, 17, 17, dtype=torch.bool); valid[..., :3] = False
    b = DI.border_median(y, valid)
    assert torch.allclose(b, torch.full_like(b, 4.0))
    valid[:] = False                                            # no valid pixel at all -> 0, not NaN
    assert torch.isfinite(DI.border_median(y, valid)).all()


def test_coupling_and_marginal():
    torch.manual_seed(1)
    net = DI.DirectIntNet(T=6, C=1, d=2, ch=16, ch2=16, dm=32, nlayer=1, nhead=2)
    with torch.no_grad():
        net.head.bias.normal_(0, 0.1)
    v = _batch()
    o = net(DI.net_inputs(v))
    assert torch.count_nonzero(o['Cpl']) > 0
    Lm = DI.marginal_chol(o)
    S = o['L']@o['L'].transpose(1, 2) + o['Cpl']@o['Cpl'].transpose(1, 2)
    assert torch.allclose(Lm@Lm.transpose(1, 2), S, rtol=1e-3, atol=1e-2)
    assert torch.allclose(o['sig'].reshape(5, 6), S.diagonal(dim1=1, dim2=2).sqrt(), rtol=1e-4)
    # nll_int with zero position error and zero coupling = a plain Gaussian NLL
    zp = torch.zeros(5, 2)
    nll, z = DI.nll_int(o, v['It'], zp)
    r = (v['It'] - o['I']).reshape(5, 6) - (o['Cpl']*zp[:, None]).sum(-1)
    assert torch.allclose(o['L']@z[..., None], r[..., None], atol=1e-2)


def test_param_count_modest():
    for C, d in ((1, 2), (4, 3)):
        n = sum(p.numel() for p in DI.DirectIntNet(T=6, C=C, d=d).parameters())
        assert 0.8e6 < n < 3e6, n
