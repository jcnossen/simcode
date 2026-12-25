"""CPU unit tests of the framewise 3-map intensity estimator (simcode.intensity_solve.framewise_int & train_framewise):
gather_cl matches direct_int.gather_patches (values, valid mask, and backward), forward + checkpointed chunked backward
with gradients to all stages, zero-detection handling, and persistent pre_rms / ctl_frozen buffer state across reload."""
import math
from types import SimpleNamespace

import pytest
import torch

from simcode.intensity_solve import direct_int as DI
from simcode.intensity_solve import framewise_int as FI
from simcode.intensity_solve import hybrid_int as HI
from simcode.intensity_solve import isolated_crlb as ISO
from simcode.intensity_solve import train_framewise as TF


def _batch(B=2, T=6, H=32, W=32, n=8, K=13, cin_det=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    bg_t = 3 + torch.rand(B, T, H, W, generator=g)
    em_t = torch.zeros(B, T, H, W)
    b = torch.randint(0, B, (n,), generator=g)
    ctr = torch.randint(4, H - 4, (n, 2), generator=g)
    own_t = torch.zeros(n, T, K, K)
    o_ = torch.arange(K) - K//2
    psf = torch.exp(-(o_[None, :]**2 + o_[:, None]**2)/(2*1.3**2)); psf = psf/psf.sum()
    phot = 200 + 800*torch.rand(n, T, generator=g)
    for i in range(n):
        own_t[i] = phot[i][:, None, None]*psf
        y0, x0 = int(ctr[i, 1]) - K//2, int(ctr[i, 0]) - K//2
        ys, ye = max(0, y0), min(H, y0 + K)
        xs, xe = max(0, x0), min(W, x0 + K)
        em_t[b[i], :, ys:ye, xs:xe] += own_t[i, :, ys - y0:ye - y0, xs - x0:xe - x0]
    rn2 = torch.ones(B, H, W)
    frames = torch.poisson(bg_t + em_t) + torch.randn(B, T, H, W, generator=g)
    p = torch.rand(n, generator=g)*0.5 + 0.5
    det = dict(b=b, ctr=ctr, off=torch.rand(n, 2, generator=g) - 0.5, lsig=torch.full((n, 2), math.log(0.1)), p=p,
               splat=HI.splat_map(B, H, W, b, ctr, p))
    ie = torch.arange(max(n - 2, 0))
    if n >= 2:
        own_t[n - 2:] = 0
    matched = torch.zeros(n, dtype=torch.bool); matched[ie] = True
    pos = ctr.float() + det['off']
    Sf = torch.randn(B, T, cin_det, H, W, generator=g)
    return dict(frames=frames, rn2=rn2, bg_t=bg_t, em_t=em_t, det=det, own_t=own_t, ie=ie, matched=matched,
                It=own_t[ie].sum((-1, -2))[:, :, None], pos_true=pos[ie] + 0.05, pos_det=pos[ie], lsig=det['lsig'][ie], S=Sf)


def test_gather_cl_matches_gather_patches_forward_and_backward():
    torch.manual_seed(0)
    B, C, H, W, K, n = 2, 7, 16, 18, 9, 10
    field = torch.randn(B, C, H, W, requires_grad=True)
    field_ref = field.detach().clone().requires_grad_(True)
    b = torch.randint(0, B, (n,))
    # include border detections so out-of-FOV zeroing and valid mask are exercised
    ctr = torch.stack([torch.randint(0, W, (n,)), torch.randint(0, H, (n,))], 1)
    p_cl, v_cl = FI.gather_cl(field, b, ctr, K)
    p_ref, v_ref = DI.gather_patches(field_ref[:, :, None], b, ctr[:, None], K)
    p_ref, v_ref = p_ref[:, :, 0], v_ref[:, 0]
    assert torch.equal(v_cl, v_ref) and torch.allclose(p_cl, p_ref, atol=1e-6)
    w = torch.randn_like(p_cl)
    (p_cl*w).sum().backward(); (p_ref*w).sum().backward()
    assert torch.allclose(field.grad, field_ref.grad, atol=1e-5)


def test_framewise_forward_checkpointed_backward_and_empty_batch():
    torch.manual_seed(1)
    v = _batch(cin_det=8)
    net = FI.FramewiseIntNet(T=6, K=13, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=8, own_mode='free', bf16=False,
                             cov_hidden=16, chunk=3, dil=2)
    torch.nn.init.normal_(net.cov[-1].weight, std=1e-3)
    net.train()
    fd, ho = net(v['frames'], v['rn2'], v['det'], v['S'])
    assert torch.allclose(ho['I'][:, :, 0], ho['own'].sum((-1, -2)))
    loss, parts = HI.hybrid_loss(fd, ho, v, {}, None, None, dict(reduce=False), map_norm='sum')
    assert torch.isfinite(loss) and 'map_fp' in parts and 'slope_loss' not in parts
    loss.backward()
    for name in ('red.weight', 'comb.enc.0.0.weight', 'm1.weight', 'h1.weight', 'h3.weight', 'cov.0.weight'):
        p = dict(net.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    # empty detections batch must succeed without error
    v0 = _batch(n=0, cin_det=8)
    net.eval()
    fd0, ho0 = net(v0['frames'], v0['rn2'], v0['det'], v0['S'])
    assert ho0['I'].shape == (0, 6, 1) and ho0['own'].shape == (0, 6, 13, 13)


def test_framewise_pre_rms_buffer_persists_across_state_dict_reload():
    net = FI.FramewiseIntNet(T=6, K=13, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=8, bf16=False, cov_hidden=16)
    assert math.isnan(float(net.pre_rms)) and float(net.ctl_frozen) == 0.0
    net.pre_rms.fill_(0.42)
    net.ctl_frozen.fill_(1.0)
    net2 = FI.FramewiseIntNet(T=6, K=13, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=8, bf16=False, cov_hidden=16)
    net2.load_state_dict(net.state_dict())
    assert abs(float(net2.pre_rms) - 0.42) < 1e-6 and float(net2.ctl_frozen) == 1.0
    # step_loss handles len(ie) == 0 cleanly (no DDP deadlock path)
    task = TF.FramewiseIntensityTask()
    cfg = dict(TF.DEFAULTS, w_slope=0.8, slope_start=0, slope_ramp=10, slope_min_count=1)
    task.cfg = cfg; task.slope_cfg = dict(bins=DI.SLOPE_BINS, min_count=1, norm='est', floor=0.1, ratio=False)
    task.w = dict(slope=0.0, ratio=0.0)
    task.stage = 'intensity'
    v0 = _batch(n=0, cin_det=8); v0['step'] = 5
    loss, _ = task.step_loss(net, net, v0, cfg)
    assert torch.isfinite(loss)


def test_framewise_stage2_widefield_diff_step_and_grad():
    """Stage-2 production-solve fine-tuning (widefield_diff) produces finite loss and gradients into FramewiseIntNet."""
    torch.manual_seed(3)
    v = _batch(n=6, cin_det=8)
    k = 2*math.pi/2.6
    ang = torch.tensor([0.3, 0.3 + math.pi/2]).repeat_interleave(3)
    ph = torch.tensor([0., 2*math.pi/3, 4*math.pi/3]).repeat(2)
    pt1 = torch.stack([k*torch.cos(ang), k*torch.sin(ang), ph, torch.full((6,), 0.9), torch.full((6,), 1/6)], -1)
    v['pt'] = pt1[None].expand(len(v['ie']), 6, 5).clone()
    v['step'] = 0
    net = FI.FramewiseIntNet(T=6, K=13, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=8, own_mode='free', bf16=False,
                             cov_hidden=16, chunk=3, dil=2)
    torch.nn.init.normal_(net.cov[-1].weight, std=1e-3)
    task = TF.FramewiseIntensityTask()
    cfg = dict(TF.DEFAULTS, stage='solve', w_slope=0.0, w_anchor=0.5, solve_cmult=0.1, solve_polish=2, max_solve=4)
    task.cfg = cfg; task.stage = 'solve'
    task.slope_cfg = dict(bins=DI.SLOPE_BINS, min_count=1, norm='est', floor=0.1, ratio=False)
    task.w = dict(slope=0.0, ratio=0.0)
    loss, parts = task.step_loss(net, net, v, cfg)
    assert torch.isfinite(loss) and math.isfinite(parts['pos_loss'])
    loss.backward()
    for name in ('h3.weight', 'cov.0.weight', 'red.weight'):
        p = dict(net.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


def test_isolated_config_and_fisher():
    assert ISO.split_batch(TF.DEFAULTS) == (16, 0)
    cfg = dict(TF.DEFAULTS, stage='solve', iso_fraction=.2, batch=10)
    assert ISO.split_batch(cfg) == (8, 2)
    for bad in (dict(stage='intensity'), dict(batch=1), dict(iso_fraction=1),
                dict(iso_photons=[4000, 200]), dict(iso_weight=-1), dict(photon_label='model')):
        with pytest.raises(ValueError):
            ISO.split_batch(dict(cfg, **bad))

    # Compare weighted centering against the full nine-parameter Fisher inverse.
    rng = torch.Generator().manual_seed(7)
    signal, dx, dy = torch.rand(3, 5, 6, 8, 8, generator=rng, dtype=torch.double)
    bg = torch.rand(5, 6, generator=rng, dtype=torch.double) + 1
    jac = torch.stack((dx, dy, signal), -1).flatten(2, 3)
    offsets = torch.eye(6, dtype=torch.double)[None, :, None, :].expand(5, 6, 64, 6)
    jac = torch.cat((jac, offsets), -1).flatten(1, 2)
    mu = (signal + bg[:, :, None, None]).flatten(1)
    full = torch.linalg.inv(jac.transpose(1, 2) @ (jac / mu[..., None]))
    torch.testing.assert_close(ISO.poisson_variance(signal, dx, dy, bg),
                               full.diagonal(dim1=1, dim2=2)[:, :2].float())


def test_isolated_scenes_and_matching(monkeypatch):
    from torch_psf.gaussian import GaussianPSF
    cfg = dict(TF.DEFAULTS, stage='solve', iso_fraction=.2)
    sim = SimpleNamespace(dev='cpu', zmin=0., zmax=.7,
                          psf_angle=[GaussianPSF(41, s, device='cpu') for s in (1.3, 1.5)])
    # Recreate the same validation truth to inject duplicates and missed fields.
    g = torch.Generator().manual_seed(9)
    ph = 200 * 20**((torch.arange(4) + torch.rand(4, generator=g)) / 4)
    frames, xy, pt, var = ISO.simulate(sim, 32, ph, cfg, g)
    assert frames.shape == (4, 6, 32, 32)
    assert (var > 0).all() and torch.isfinite(var).all()

    def rows(*args, **kwargs):
        b = torch.tensor([0, 0, 1, 3])
        x, y = xy[b].unbind(1)
        p = torch.ones(4)
        return dict(b=b, x=x + torch.tensor([.6, .1, 1.1, 0.]), y=y, p=p, sx=p/10, sy=p/10), None

    monkeypatch.setattr(DI, 'detector_rows', rows)
    v = ISO.prepare(sim, 32, None, None, cfg, 9, 4, validation=True)
    assert torch.equal(v['frames'], frames)
    assert v['ie'].tolist() == [1, 3] and v['match'].tolist() == [0, 3]
    assert torch.equal(v['pt'], pt[[0, 3]]) and torch.equal(v['var'], var[[0, 3]])
    assert v['bins'].tolist() == [0, 1, 2, 3]
    monkeypatch.setattr(ISO, 'errors', lambda *args: 4 * v['var'])
    stats = ISO.evaluate(lambda *args: (None, {}), [v], cfg)
    assert stats['iso_n'] == 2 and stats['iso_total'] == 4 and stats['iso_loss'] == 4.
    assert stats['iso_ratio'] == 2. and 'iso_ratio_b1' not in stats


def test_isolated_mixed_loss_and_gradient():
    torch.manual_seed(7)
    dense, iso = _batch(n=5), _batch(n=3, seed=2)
    # One isolated detection is sufficient for its own loss.
    for v in (dense, iso):
        pt = torch.zeros(len(v['ie']), 6, 5)
        pt[:, :3, 0] = pt[:, 3:, 1] = 3.
        pt[:, :, 2] = torch.arange(3).repeat(2) * (2 * math.pi / 3)
        pt[:, :, 3], pt[:, :, 4] = .9, 1/6
        v['pt'] = pt
    iso['var'] = torch.tensor([[.003, .005]])
    net = FI.FramewiseIntNet(K=13, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=8, bf16=False, cov_hidden=16)
    cfg = dict(TF.DEFAULTS, stage='solve', iso_fraction=.2, iso_weight=1.5, solve_kin='none', w_slope=0.)
    task = TF.FramewiseIntensityTask()
    task.cfg, task.stage = cfg, 'solve'
    task.slope_cfg = dict(bins=DI.SLOPE_BINS, min_count=1, norm='est', floor=0.1, ratio=False)
    task.w = dict(slope=0., ratio=0.)
    base, _ = task.step_loss(net, net, dense, cfg)
    loss, parts = task.step_loss(net, net, dict(dense, iso=iso), cfg)
    torch.testing.assert_close(loss, .8*base + .3*parts['iso_loss'])
    grad = torch.autograd.grad(loss - .8*base, net.h3.weight)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    # A missing detection cannot dilute the dense objective or produce NaNs.
    iso['ie'] = torch.empty(0, dtype=torch.long)
    fallback, _ = task.step_loss(net, net, dict(dense, iso=iso), cfg)
    torch.testing.assert_close(fallback, base)


def test_widefield_front_framewise_int(tmp_path):
    """WidefieldFront(mode='framewise_int') reuses DetectorNet shared features, propagates C, and handles run_chunk."""
    import json
    import numpy as np
    from simcode.detector.model import DetectorNet
    from simcode.processing.front import WidefieldFront

    torch.manual_seed(4)
    det_kw = dict(window=6, unet_shared_features=[8, 16], unet_combiner_features=[8, 16],
                  unet_combiner_output_features=16, output_head_features=8, enable3D=True)
    det_net = DetectorNet(**det_kw).eval()
    torch.save(det_net.state_dict(), tmp_path / 'detector.pt')
    (tmp_path / 'detector.json').write_text(json.dumps(dict(stage='base', model=det_kw)))

    int_net = FI.FramewiseIntNet(T=6, K=13, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=8, own_mode='free', bf16=False,
                                 cov_hidden=16, chunk=8, dil=2).eval()
    torch.nn.init.normal_(int_net.cov[-1].weight, std=1e-2)
    torch.save(int_net.state_dict(), tmp_path / 'framewise_int.pt')
    (tmp_path / 'framewise_int.json').write_text(json.dumps(dict(arch='framewise_int', model=int_net.kwargs())))
    (tmp_path / 'int.json').write_text(json.dumps(dict(mode='framewise_int', weights='framewise_int.pt', meta='framewise_int.json')))

    front = WidefieldFront(tmp_path / 'detector.pt', int_cfg=tmp_path / 'int.json', dev='cpu')
    x = torch.rand(2, 6, 24, 24) * 50.0 + 10.0
    with torch.no_grad():
        out_f, sf = front._detector_forward(x)
        assert torch.allclose(out_f, front.net(x), atol=1e-6)
        assert sf.shape == (2, 6, 8, 24, 24)

    d = dict(b=torch.tensor([0, 1]), x=torch.tensor([10.3, 12.7]), y=torch.tensor([11.2, 13.4]),
             z=torch.zeros(2), p=torch.tensor([0.9, 0.8]), N=torch.tensor([1000., 800.]),
             sx=torch.tensor([0.1, 0.12]), sy=torch.tensor([0.11, 0.09]), sz=torch.tensor([0.05, 0.05]),
             sN=torch.tensor([50., 40.]), bg=torch.tensor([60., 60.]))
    out_d = front.intensities(x, d, d, dict(rn2=torch.ones(24, 24), _S_feats=sf))
    assert out_d['Ni'].shape == (2, 6) and out_d['L'].shape == (2, 6, 6) and out_d['C'].shape == (2, 6, 2)
    assert torch.isfinite(out_d['Ni']).all() and torch.isfinite(out_d['C']).all() and out_d['C'].abs().sum() > 0

    class _DummyMovie:
        n = 12
        shape = (32, 32)
        def read(self, l0, l1, y0, x0, s):
            return np.full((l1 - l0, s, s), 20.0, dtype=np.float32)

    cal = dict(offset=np.zeros((32, 32), np.float32), gain=1.0, rn2=np.ones((32, 32), np.float32), focus=0.0, px_nm=108.33)
    R, info = front.run_chunk(_DummyMovie(), cal, 0, 12, crop=(4, 4, 16), margin=4)
    assert R['I'].shape[1:] == (6,) and R['L'].shape[1:] == (6, 6) and R['C'].shape[1:] == (6, 2)
    if len(R['x']):
        sI_ref = np.sqrt((R['L']**2).sum(-1) + (R['C']**2).sum(-1))
        assert np.allclose(R['sI'], sI_ref, atol=1e-5)
