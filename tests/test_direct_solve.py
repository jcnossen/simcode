"""Stage 2 of the direct intensity estimator (simcode.intensity_solve.direct_solve): CPU checks that the position-solve loss is
finite and its gradient reaches the estimator, the intensity-route position CRLB, and (GPU) the pattern convention of the TIRF scenes
against position_solve.pattern.illum_at."""
import math

import pytest
import torch

from simcode.intensity_solve import direct_int as DI
from simcode.intensity_solve import direct_solve as DS
from simcode.position_solve import pattern as PAT


def _patterns(n, T=6, pitch=3.0, depth=0.8):
    k = 2*math.pi/pitch
    kk = torch.tensor([[k, 0.]]*3 + [[0., k]]*3)
    ph = torch.tensor([0, 2*math.pi/3, 4*math.pi/3]*2)
    pt = torch.cat([kk, ph[:, None], torch.full((T, 1), depth), torch.ones(T, 1)], 1)
    return pt[None].expand(n, T, 5).clone()


def _batch(n=24, P=17, seed=0):
    g = torch.Generator().manual_seed(seed)
    T = 6
    xt = 8 + torch.rand(n, generator=g)*4; yt = 8 + torch.rand(n, generator=g)*4
    pt = _patterns(n)
    il, _, _ = PAT.illum_at(pt, xt, yt)
    It = (800*il)[:, :, None]                                        # [n, T, 1]
    det = torch.stack([xt, yt], 1) + 0.1*torch.randn(n, 2, generator=g)
    o_ = torch.arange(P) - P//2
    ex = o_[None, None, :] - (xt - det[:, 0].round())[:, None, None]; ey = o_[None, :, None] - (yt - det[:, 1].round())[:, None, None]
    psf = torch.exp(-(ex**2 + ey**2)/(2*1.3**2)); psf = psf/psf.sum((1, 2), keepdim=True)
    y = torch.poisson(It[:, :, :, None, None]*psf[:, None, None] + 5.)
    return dict(y=y, rn2=torch.tensor(1.0), valid=torch.ones(n, 1, P, P, dtype=torch.bool), off=(det - det.round())[:, None],
                lsig=torch.full((n, 2), math.log(0.15)), p=torch.ones(n), It=It, bgt=torch.full((n, T, 1), 5.),
                pos_true=torch.stack([xt, yt], 1), pos_det=det, pt=pt, on_all=torch.ones(n, dtype=torch.bool))


def test_solve_loss_finite_and_grad_reaches_estimator():
    torch.manual_seed(0)
    net = DI.DirectIntNet(T=6, C=1, P=17, d=2, ch=8, ch2=16, dm=32, nlayer=1, nhead=2, bf16=False)
    for m in (net.tok, net.head):                                     # a non-trivial head (zero-init otherwise)
        torch.nn.init.normal_(m.weight, std=1e-3)
    v = _batch()
    o = net(DI.net_inputs(v))
    for cov in ('marginal', 'conditional'):
        loss, parts = DS.solve_loss(o, v, dict(solve_cov=cov))
        assert torch.isfinite(loss) and parts['n_solve'] == len(v['p'])
    net.zero_grad()
    loss, _ = DS.solve_loss(net(DI.net_inputs(v)), v, {})
    loss.backward()
    gs = {n_: p.grad.abs().sum().item() for n_, p in net.named_parameters() if p.grad is not None}
    assert gs['tok.weight'] > 0 and gs['head.weight'] > 0 and gs['enc.stem.weight'] > 0


def test_solve_on_true_intensities_recovers_position():
    v = _batch(n=40, seed=1)
    n = len(v['p'])
    K = 6
    L = torch.diag_embed(v['It'][:, :, 0].sqrt()).float()               # Poisson-like covariance
    o = dict(I=v['It'].clone(), L=L, Cpl=torch.zeros(n, K, 2))
    xy, cov, _ = DS.run_solve(o, v, 'marginal')
    err = (xy - v['pos_true']).abs().max()
    assert err < 1e-2, err
    crlb = DS.pattern_crlb_xy(v['pt'], v['pos_true'][:, 0], v['pos_true'][:, 1], v['It'][:, :, 0], v['It'][:, :, 0])
    assert torch.isfinite(crlb).all() and (crlb.diagonal(dim1=1, dim2=2) > 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='TIRF simulator is CUDA-only')
def test_tirf_scene_pattern_convention():
    """true N_i of emitters ON in all window frames follow B illum_at(pt, x, y) (pt = sc['patt'] of the window, FOV coords) far
    better than with the phase sign flipped or x / y swapped; residual = the simulator's per-angle / step / frame jitter + PSF mass"""
    from pathlib import Path
    from simcode.detector.sim import SimWindow
    live = Path('/home/jc/simcode2/out/exp_schemes/wide36_unified/live_wide36.args.json')
    if not live.exists():
        pytest.skip('live args not available')
    S = SimWindow(str(live), 11, 8, size=64, halo=0, label_min=200., photon_label='detected')
    sc = next(iter(S.scenes(1, seed=11)))
    lab = S.labels(sc)
    gi = lab['gi'].long()
    on = DS.window_on_all(S, sc, gi)
    pt = DS.window_patterns(S, sc, lab['fov'].long())[on]
    x, y = lab['x'][on].float(), lab['y'][on].float()
    Ni = (lab['Ni']/lab['psf_sum'].clamp(min=1e-6))[on].float()       # model photons per frame (PSF mass on the support removed)

    def rel_res(pt_, x_, y_):
        il, _, _ = PAT.illum_at(pt_, x_, y_)
        B = (Ni*il).sum(1)/il.square().sum(1)
        return float(((Ni - B[:, None]*il).square().mean()/Ni.square().mean()).sqrt())
    good = rel_res(pt, x, y)
    flip = pt.clone(); flip[..., 2] = -flip[..., 2]
    print('rel residual', good, 'phase flipped', rel_res(flip, x, y), 'x/y swapped', rel_res(pt, y, x), 'n', len(x))
    assert len(x) > 50
    assert good < 0.2
    assert good < 0.5*rel_res(flip, x, y) and good < 0.5*rel_res(pt, y, x)
