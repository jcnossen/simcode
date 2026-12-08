"""direct_int.binned_slope: exact slopes per photon bin, the term, min-count masking and its gradient (CPU, no process group)."""
import torch

from simcode.intensity_solve.direct_int import binned_slope


def _data(n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.exp(torch.rand(n, generator=g)*torch.log(torch.tensor(30.)))*100       # window photons 100 .. 3000
    f = torch.rand(n, 6, generator=g) + 0.2
    f = f/f.sum(1, keepdim=True)
    return W, f, (W[:, None]*f)[:, :, None]


def test_slopes_and_term():
    W, f, It = _data()
    term, sl = binned_slope(It.clone(), It)
    ok = torch.isfinite(sl)
    assert ok.sum() >= 4 and torch.allclose(sl[ok], torch.ones_like(sl[ok]), atol=1e-5) and float(term) < 1e-9
    shrunk = (W[:, None]*(1/6 + 0.7*(f - 1/6)))[:, :, None]
    term, sl = binned_slope(shrunk, It)
    assert torch.allclose(sl[ok], torch.full_like(sl[ok], 0.7), atol=1e-4) and abs(float(term) - 0.09) < 1e-4
    # bins below min_count are left out
    _, sl2 = binned_slope(It, It, min_count=10**6)
    assert torch.isnan(sl2).all()


def test_gradient():
    W, f, It = _data(seed=1)
    I = (W[:, None]*(1/6 + 0.7*(f - 1/6)))[:, :, None].clone().requires_grad_(True)
    term, _ = binned_slope(I, It)
    term.backward()
    assert torch.isfinite(I.grad).all() and I.grad.abs().sum() > 0


def test_truth_only_selection_penalises_collapse():
    """collapsing the window sum of some emitters must not remove them from the term (no estimate-dependent filter)"""
    W, f, It = _data(seed=2)
    I = It.clone()
    I[::5] = 1e-3*I[::5]                                                    # 20 % collapsed, the rest perfect
    term, _ = binned_slope(I, It)
    assert float(term) > 0.02                                                # ~ (0.8 - 1)^2: the collapsed fifth counts
    term_t, sl = binned_slope(It*0.8, It, norm='true')                      # 'true' normalisation sees a scale error
    assert torch.allclose(sl[torch.isfinite(sl)], torch.full_like(sl[torch.isfinite(sl)], 0.8), atol=1e-4)
