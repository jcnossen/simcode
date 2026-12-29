"""CPU unit tests of the 4Pi 3-map intensity estimator (intensity_estim_4pi, train_intensity_estim_4pi)."""
import math
import torch

from simcode.intensity_solve import direct_int as DI
from simcode.intensity_solve import intensity_estim_4pi as F4
from simcode.intensity_solve import train_intensity_estim_4pi as TF4
from simcode.intensity_solve.emitter_net import save_intensity_net
from simcode.intensity_solve.fourpi_emitter_net import load_fourpi_intensity_net


def _batch_4pi(B=2, T=6, C=4, H=24, W=24, n=6, K=11, cin_det=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    bg_t = 1.0 + torch.rand(B, T, C, H, W, generator=g)
    em_t = torch.zeros(B, T, C, H, W)
    b = torch.randint(0, B, (n,), generator=g)
    ctr0 = torch.randint(4, H - 4, (n, 2), generator=g)
    ctr = ctr0[:, None, :].expand(n, C, 2).clone()
    own_t = torch.zeros(n, T, C, K, K)
    o_ = torch.arange(K) - K // 2
    psf = torch.exp(-(o_[None, :] ** 2 + o_[:, None] ** 2) / (2 * 1.2 ** 2))
    psf = psf / psf.sum()
    phot = 50 + 200 * torch.rand(n, T, C, generator=g)
    for i in range(n):
        own_t[i] = phot[i][:, :, None, None] * psf
        for c in range(C):
            y0, x0 = int(ctr[i, c, 1]) - K // 2, int(ctr[i, c, 0]) - K // 2
            ys, ye = max(0, y0), min(H, y0 + K)
            xs, xe = max(0, x0), min(W, x0 + K)
            em_t[b[i], :, c, ys:ye, xs:xe] += own_t[i, :, c, ys - y0:ye - y0, xs - x0:xe - x0]
    rn2 = torch.full((B, C, H, W), 1.34)
    img = torch.poisson(bg_t + em_t) + torch.randn(B, T, C, H, W, generator=g)
    p = torch.rand(n, generator=g) * 0.5 + 0.5
    off = torch.rand(n, C, 2, generator=g) - 0.5
    z = torch.rand(n, generator=g) * 0.8 - 0.4
    lsig = torch.tensor([math.log(0.1), math.log(0.1), math.log(0.03)]).expand(n, 3).clone()
    det = dict(b=b, ctr=ctr, off=off, lsig=lsig, z=z, p=p, splat=F4.splat_map_4pi(B, C, H, W, b, ctr, p))
    ie = torch.arange(max(n - 2, 0))
    if n >= 2:
        own_t[n - 2:] = 0
    matched = torch.zeros(n, dtype=torch.bool); matched[ie] = True
    Sf = torch.randn(B, T, cin_det, H, W, generator=g)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
    grids = torch.stack([xx, yy], -1)[None, None].expand(B, C, H, W, 2).clone()
    pos_det = torch.cat([ctr[ie, 0].float() + off[ie, 0], z[ie, None]], 1)
    pos_true = pos_det + torch.tensor([0.05, -0.04, 0.01])
    return dict(img=img, rn2=rn2, S=Sf, grids=grids, bg_t=bg_t, em_t=em_t, det=det, own_t=own_t,
                ie=ie, matched=matched, It=own_t[ie].sum((-1, -2)), Ni=own_t[ie].sum((-1, -2)),
                pos_true=pos_true, pos_det=pos_det, lsig=lsig[ie], b=b[ie])


def test_framewise_4pi_forward_backward_empty_and_reload(tmp_path):
    torch.manual_seed(0)
    v = _batch_4pi(cin_det=8)
    net = F4.IntensityEstimator4Pi(T=6, C=4, K=11, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=16,
                                own_mode='free', bf16=False, cov_hidden=32, chunk=3, dil=2)
    torch.nn.init.normal_(net.cov[-1].weight, std=1e-3)
    net.train()
    fd, ho = net(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
    assert ho['I'].shape == (6, 6, 4) and ho['L'].shape == (6, 24, 24)
    assert torch.allclose(ho['I'], ho['own'].sum((-1, -2)), atol=1e-5)
    loss, parts = F4.hybrid_loss_4pi(fd, ho, v, {}, map_norm='sum')
    assert torch.isfinite(loss) and 'joint_nll' in parts and 'map_fp' in parts
    loss.backward()
    for name in ('red.weight', 'ch_emb', 'comb.enc.0.0.weight', 'm1.weight', 'h1.weight', 'h3.weight', 'cov.0.weight'):
        p = dict(net.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name

    # Verify bgc advanced indexing shape [m, C]
    b_t = v['det']['b']; c_idx = torch.arange(4)[None]
    bgc = fd['bg'][b_t[:, None], :, c_idx, v['det']['ctr'][:, :, 1], v['det']['ctr'][:, :, 0]].mean(2)
    assert bgc.shape == (6, 4)

    # Empty detections batch
    v0 = _batch_4pi(n=0, cin_det=8)
    net.eval()
    fd0, ho0 = net(v0['img'], v0['rn2'], v0['det'], v0['S'], v0['grids'])
    assert ho0['I'].shape == (0, 6, 4) and ho0['L'].shape == (0, 24, 24)

    # Save & reload via load_fourpi_intensity_net
    net.pre_rms.fill_(0.33); net.ctl_frozen.fill_(1.0)
    wp = tmp_path / 'intensity_estim_4pi.pt'
    save_intensity_net(wp, net, dict(model=net.kwargs(), wls_free=True))
    net2, meta2 = load_fourpi_intensity_net(wp, dev='cpu')
    assert meta2['arch'] == 'intensity_estim_4pi' and abs(float(net2.pre_rms) - 0.33) < 1e-6 and float(net2.ctl_frozen) == 1.0

    # Task step_loss on non-empty and empty batches (DDP safety)
    task = TF4.IntensityEstimator4PiTask()
    cfg = dict(TF4.DEFAULTS, w_slope=0.8, slope_start=0, slope_ramp=10, slope_min_count=1)
    task.cfg = cfg; task.slope_cfg = dict(bins=DI.SLOPE_BINS, min_count=1, norm='est', floor=0.1)
    task.w = {}
    v['step'] = 2; v0['step'] = 3
    l1, _ = task.step_loss(net, net, v, cfg)
    l0, _ = task.step_loss(net, net, v0, cfg)
    assert torch.isfinite(l1) and torch.isfinite(l0)


def test_framewise_4pi_per_ch_scale_independence(tmp_path):
    """With per_ch_scale=True, perturbing channel 3 pixels & read-noise leaves channel 0 bg/em bit-identical."""
    torch.manual_seed(7)
    v = _batch_4pi(cin_det=8)
    net = F4.IntensityEstimator4Pi(T=6, C=4, K=11, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=16,
                                own_mode='free', bf16=False, cov_hidden=32, chunk=3, dil=2, per_ch_scale=True)
    net.eval()
    with torch.no_grad():
        fd1, ho1 = net(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
        assert fd1['s'].shape == (2, 4)
        img2 = v['img'].clone(); img2[:, :, 3] = img2[:, :, 3] * 5.0 + 10.0
        rn2_2 = v['rn2'].clone(); rn2_2[:, 3] = 9.0
        fd2, _ = net(img2, rn2_2, v['det'], v['S'], v['grids'])
        assert torch.allclose(fd1['s'][:, 0], fd2['s'][:, 0], atol=0.0)
        assert torch.allclose(fd1['bg'][:, :, 0], fd2['bg'][:, :, 0], atol=1e-6)
        assert torch.allclose(fd1['em'][:, :, 0], fd2['em'][:, :, 0], atol=1e-6)
    # Reload preserves per_ch_scale=True
    wp = tmp_path / 'fw4_pcs.pt'
    save_intensity_net(wp, net, dict(model=net.kwargs(), wls_free=True))
    net2, _ = load_fourpi_intensity_net(wp, dev='cpu')
    assert net2.per_ch_scale is True
    with torch.no_grad():
        _, ho2 = net2(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
        assert torch.allclose(ho1['I'], ho2['I'], atol=1e-5)


def test_framewise_4pi_stage2_solve_loss_and_eval():
    """Stage-2 (stage='solve') runs solve_flat_diff end-to-end, backprops finite grads, and logs 3D metrics."""
    from tests.test_fourpi_diff import _SmoothFourPiSolve
    torch.manual_seed(11)
    v = _batch_4pi(cin_det=8)
    m = len(v['ie'])
    v['dxy'] = v['det']['off'][v['ie'], 0].clone()
    v['doff'] = torch.zeros(m, 4, 2)
    v['pos_true_local'] = torch.cat([v['dxy'], v['pos_det'][:, 2:3]], 1) + torch.tensor([0.04, -0.03, 0.01])
    v['Phi0'] = torch.linspace(-1.0, 1.0, m)
    v['delta'] = torch.full((m,), -0.2)
    v['k2'] = torch.tensor([[[3.83, -0.02], [0.01, 3.84]]]).expand(m, 2, 2).clone()
    v['m_dep'] = torch.full((m,), 0.85)
    v['psi_local'] = torch.tensor([0.0, 2.094, 4.188, 0.2, 2.294, 4.388])[None].expand(m, 6).clone()
    v['on_all'] = torch.ones(m)
    v['lut_i'] = torch.zeros(m, dtype=torch.long)

    net = F4.IntensityEstimator4Pi(T=6, C=4, K=11, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=16,
                                own_mode='free', bf16=False, cov_hidden=32, chunk=3, dil=2, per_ch_scale=True)
    torch.nn.init.normal_(net.cov[-1].weight, std=1e-3)
    sv = _SmoothFourPiSolve('cpu')
    task = TF4.IntensityEstimator4PiTask()
    cfg = dict(TF4.DEFAULTS, stage='solve', val_solve=True, w_anchor=0.5, max_solve=16,
               solve_iters=15, solve_zstarts=(0.0,), slope_start=0, slope_ramp=0, slope_gain=0.0, slope_min_count=1)
    task.cfg = cfg; task.stage = 'solve'; task.val_solve = True
    task.slope_cfg = dict(bins=DI.SLOPE_BINS, min_count=1, norm='est', floor=0.1)
    task.w = {}; task.ctl_net = net; task.cur_step = 1
    task.sv_train_bank = [sv]; task.sv_val_bank = [sv]

    v['step'] = 1
    loss, parts = task.step_loss(net, net, v, cfg)
    assert torch.isfinite(loss) and 'pos_loss' in parts and 'stage1' in parts
    loss.backward()
    for name in ('h3.weight', 'cov.0.weight'):
        p = dict(net.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name

    ev = task.evaluate(net, [v])
    for k in ('pos_xy_rmse_nm', 'pos_z_rmse_nm', 'pos_cal_z_rms_xy', 'pos_cal_z_rms_z', 'val_pos_nll', 'val_stage1'):
        assert k in ev and math.isfinite(ev[k]), f'{k}={ev.get(k)}'
    line = task.format_eval(1, 0.1, 1e-4, float(loss.detach()), ev, ev, ev)
    assert 'pos_xy=' in line and 'pos_z=' in line


def test_framewise_4pi_cov_pool_per_frame_and_compat(tmp_path):
    """cov_pool='per_frame' preserves frame-specific pooled features (T * hc), reloads cleanly, and defaults to 'mean'."""
    torch.manual_seed(17)
    v = _batch_4pi(cin_det=8)
    kw = dict(T=6, C=4, K=11, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=16,
              own_mode='free', bf16=False, cov_hidden=32, chunk=3, dil=2, per_ch_scale=True)
    net_mean = F4.IntensityEstimator4Pi(**kw)
    net_pf = F4.IntensityEstimator4Pi(**kw, cov_pool='per_frame')
    assert 'cov_pool' not in net_mean.kwargs()
    assert net_pf.kwargs()['cov_pool'] == 'per_frame'
    assert net_mean.cov[0].in_features == 16 + 24 + 1 + 3 + 1 + 1 + 2
    assert net_pf.cov[0].in_features == 6 * 16 + 24 + 1 + 3 + 1 + 1 + 2

    torch.nn.init.normal_(net_pf.cov[-1].weight, std=1e-3)
    net_pf.train()
    fd, ho = net_pf(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
    assert ho['I'].shape == (6, 6, 4) and ho['L'].shape == (6, 24, 24)
    loss, _ = F4.hybrid_loss_4pi(fd, ho, v, {}, map_norm='sum')
    loss.backward()
    assert net_pf.cov[0].weight.grad is not None and net_pf.cov[0].weight.grad.abs().sum() > 0

    # Save & reload both variants
    for tag, net in (('mean', net_mean), ('pf', net_pf)):
        net.eval()
        wp = tmp_path / f'fw4_{tag}.pt'
        save_intensity_net(wp, net, dict(model=net.kwargs(), wls_free=True))
        net2, _ = load_fourpi_intensity_net(wp, dev='cpu')
        assert net2.cov_pool == net.cov_pool
        with torch.no_grad():
            _, h1 = net(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
            _, h2 = net2(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
            assert torch.allclose(h1['L'], h2['L'], atol=1e-5)

