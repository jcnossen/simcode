"""Unit tests for ResidWLSNet (exact step-0 WLS parity + gradient flow) and FullEmitterIntNet (unit gain + empty batch)."""
import torch
from simcode.intensity_solve.emitter_net import ResidWLSNet, FullEmitterIntNet, IntensityUNet


class _GaussTmpl:
    def __init__(self, P=21, sigma=1.3):
        self.P = P
        self.sigma = sigma

    def __call__(self, off, z, angle=None):
        n = len(off)
        o = torch.arange(self.P, device=off.device, dtype=torch.float32) - self.P // 2
        dx = o[None, None, :] - off[:, 0, None, None]
        dy = o[None, :, None] - off[:, 1, None, None]
        g = torch.exp(-0.5 * (dx * dx + dy * dy) / (self.sigma ** 2))
        return g / g.sum((1, 2), keepdim=True)


def test_resid_wls_step0_exact_and_backward():
    torch.manual_seed(0)
    B, T, H, W, n, S = 2, 6, 32, 32, 5, 21
    frames = torch.rand(B, T, H, W) * 50.0
    det = dict(
        b=torch.tensor([0, 0, 1, 1, 1]),
        x=torch.tensor([10.2, 20.4, 8.7, 15.1, 22.8]),
        y=torch.tensor([12.3, 18.9, 14.2, 16.5, 9.4]),
        z=torch.tensor([0.1, 0.2, 0.05, 0.3, 0.15]),
        p=torch.full((n,), 0.9),
    )
    I_wls = torch.rand(n, T) * 500.0 + 50.0
    sig_wls = torch.rand(n, T) * 20.0 + 5.0
    o_wls = dict(
        I=I_wls, sig=sig_wls,
        bg_t=torch.full((n, T), 2.5),
        vif=torch.full((n, T), 1.2),
        overlap=torch.full((n, T), 0.1),
        mu=torch.rand(B, T, H, W) * 40.0 + 1.0,
        V=torch.rand(B, T, H, W) * 40.0 + 2.0,
        fitted_bg=torch.full((B, T, H, W), 2.5),
        ve_ratio=torch.zeros(B, 1, H, W),
    )
    tmpl = _GaussTmpl(P=S)
    g = tmpl(torch.zeros(n, 2), det['z'])[:, None]

    net = ResidWLSNet(T=T, P=15, ch=32, nblk=3, bf16=False)
    out = net(frames, det, o_wls, g)
    assert torch.allclose(out['I'], I_wls, atol=1e-5), 'Step-0 ResidWLSNet I must equal I_WLS exactly'
    assert torch.allclose(out['sig'], sig_wls, atol=1e-5), 'Step-0 ResidWLSNet sig must equal sig_WLS exactly'
    assert torch.allclose(out['L'], torch.diag_embed(sig_wls), atol=1e-5), 'Step-0 L must be diag(sig_WLS)'

    loss = (out['I'].square().mean() + out['L'].square().mean())
    loss.backward()
    assert net.dmap[-1].weight.grad is not None and net.dmap[-1].weight.grad.abs().sum() > 0
    assert net.out.weight.grad is not None and net.out.weight.grad.abs().sum() > 0

    # Empty batch
    empty_det = {k: v[:0] for k, v in det.items()}
    empty_o = {k: (v[:0] if k in ('I', 'sig', 'bg_t', 'vif', 'overlap') else v) for k, v in o_wls.items()}
    oe = net(frames, empty_det, empty_o, g[:0])
    assert oe['I'].shape == (0, T) and oe['L'].shape == (0, T, T)


def test_full_emitter_net_unit_gain_and_backward():
    torch.manual_seed(1)
    B, T, H, W, P = 1, 6, 32, 32, 21
    tmpl = _GaussTmpl(P=P)
    off = torch.tensor([[0.2, -0.3]])
    z = torch.tensor([0.1])
    g = tmpl(off, z)[0]  # [P, P], sums to 1
    I_true = torch.tensor([[100.0, 400.0, 900.0, 200.0, 700.0, 300.0]])
    bg_true = 3.0
    frames = torch.full((B, T, H, W), bg_true)
    cx, cy = 16, 16
    h = P // 2
    frames[0, :, cy - h:cy + h + 1, cx - h:cx + h + 1] += I_true[0, :, None, None] * g[None]

    det = dict(
        b=torch.tensor([0]),
        x=torch.tensor([cx + off[0, 0]]),
        y=torch.tensor([cy + off[0, 1]]),
        z=z,
        p=torch.tensor([0.95]),
    )
    p_map = torch.zeros(B, H, W)
    p_map[0, cy, cx] = 0.95

    net = FullEmitterIntNet(T=T, P=P, ch=32, nblk=2, bf16=False)
    out = net(frames, det, p_map, tmpl)
    # Zero-initialized net uses exact unit-gain matched filter w0 = g / <g,g>, so Ilin == I_true on noiseless spot!
    assert torch.allclose(out['I'], I_true, atol=1e-2), f"Expected exact unit gain {I_true}, got {out['I']}"

    loss = (out['I'] - I_true).square().mean() + out['L'].square().mean()
    loss.backward()
    assert net.out.weight.grad is not None and net.out.weight.grad.abs().sum() > 0

    # Empty batch
    empty_det = {k: v[:0] for k, v in det.items()}
    oe = net(frames, empty_det, p_map, tmpl)
    assert oe['I'].shape == (0, T) and oe['L'].shape == (0, T, T)


def test_intensity_unet_unit_gain_and_backward():
    torch.manual_seed(2)
    B, T, H, W, P = 1, 6, 32, 32, 21
    tmpl = _GaussTmpl(P=P)
    off = torch.tensor([[-0.25, 0.15]])
    z = torch.tensor([0.12])
    g = tmpl(off, z)[0]
    I_true = torch.tensor([[150.0, 600.0, 350.0, 250.0, 800.0, 120.0]])
    bg_true = 4.0
    frames = torch.full((B, T, H, W), bg_true)
    cx, cy = 16, 16
    h = P // 2
    frames[0, :, cy - h:cy + h + 1, cx - h:cx + h + 1] += I_true[0, :, None, None] * g[None]

    det = dict(b=torch.tensor([0]), x=torch.tensor([cx + off[0, 0]]), y=torch.tensor([cy + off[0, 1]]), z=z, p=torch.tensor([0.95]))
    p_map = torch.zeros(B, H, W)
    p_map[0, cy, cx] = 0.95

    net = IntensityUNet(T=T, P=P, ch=32, bf16=False)
    out = net(frames, det, p_map, tmpl)
    assert torch.allclose(out['I'], I_true, atol=1e-2), f"Expected exact unit gain {I_true}, got {out['I']}"
    loss = (out['I'] - I_true).square().mean() + out['L'].square().mean()
    loss.backward()
    assert net.out.weight.grad is not None and net.out.weight.grad.abs().sum() > 0

    empty_det = {k: v[:0] for k, v in det.items()}
    oe = net(frames, empty_det, p_map, tmpl)
    assert oe['I'].shape == (0, T) and oe['L'].shape == (0, T, T)


def test_fourpi_wls_intensity_nets_step0_exact_and_backward():
    from simcode.intensity_solve.fourpi_emitter_net import FourPiResidWLSNet, FourPiIntensityUNet_WLS
    torch.manual_seed(3)
    n, T, C, Kt, K, P = 4, 6, 4, 6, 7, 15
    Q = P * P
    Y0 = torch.randn(n, T, C, K) * 100.0 + 200.0
    Y0[..., -1] = torch.randn(n, T, C) * 0.2                                 # flat channel ~ photons/px
    L0 = torch.tril(torch.randn(n, T, C, K, K) * 0.1)
    scales = torch.tensor([50.0, 30.0, 30.0, 10.0, 10.0, 10.0, 0.1])
    L0 = L0 * scales[:, None]
    ar = torch.arange(K)
    L0[..., ar, ar] = scales
    det = dict(dxy=torch.randn(n, 2) * 0.2, z=torch.randn(n) * 0.1)

    for tg in (1, T):
        W = torch.randn(n, C, K, P, P) * 0.1 if tg == 1 else torch.randn(n, T, C, K, P, P) * 0.1
        Bt = torch.randn(n, tg, C, Kt, P, P) * 0.1                           # exact 6D shape from FourPiJointIntensitySolve
        o = dict(
            Y=Y0, L0=L0, Lb=L0, W=W, Bt=Bt,
            own=torch.rand(n, T, C, Q) * 20.0,
            mu1=torch.rand(n, T, C, Q) * 25.0 + 2.0,
            bt=torch.full((n, T, C, Q), 2.0),
            patches=dict(y=torch.rand(n, T, C, P, P) * 25.0 + 2.0),
        )
        for cls, kw in [(FourPiResidWLSNet, dict(ch=16, nblk=2)), (FourPiIntensityUNet_WLS, dict(ch=16))]:
            net = cls(T=T, C=C, K=K, P=P, bf16=False, **kw)
            ro = net(o, det)
            assert torch.allclose(ro['Y'], Y0, atol=1e-4), f'{cls.__name__} tg={tg} step-0 Y mismatch'
            assert torch.allclose(ro['Lb'], L0, atol=1e-4), f'{cls.__name__} tg={tg} step-0 Lb mismatch'
            loss = ro['Y'].square().mean() + ro['Lb'].square().mean()
            loss.backward()
            assert net.out.weight.grad is not None and net.out.weight.grad.abs().sum() > 0
            if hasattr(net, 'dmap'):
                assert net.dmap[2].weight.grad is not None and net.dmap[2].weight.grad.abs().sum() > 0
            # Empty batch safety
            o0 = dict(Y=Y0[:0], L0=L0[:0], Lb=L0[:0])
            ro0 = net(o0, dict(dxy=det['dxy'][:0], z=det['z'][:0]))
            assert ro0['Y'].shape == (0, T, C, K) and ro0['Lb'].shape == (0, T, C, K, K)


class _Dummy4PiSpline:
    """Minimal mock FourPiSplinePSF (with .spline.roisize, .spline.spline_index, .spline.evaluate_splines)."""

    def __init__(self, P=15):
        self.roisize = P
        self.spline_index = torch.arange(12).reshape(3, 4)
        self.spline = self

    def evaluate_splines(self, pos_q, idx, grad=True):
        # pos_q: [n, 4, 1, 3] -> returns (v, gx, gy, gz) each [n, 4, 3, P, P]
        n = pos_q.shape[0]
        P = self.roisize
        dev = pos_q.device
        o = torch.arange(P, device=dev, dtype=torch.float32) - P // 2
        x0 = pos_q[:, :, 0, 0][:, :, None, None]
        y0 = pos_q[:, :, 0, 1][:, :, None, None]
        z0 = pos_q[:, :, 0, 2][:, :, None, None]
        dx = o[None, None, None, :] - x0
        dy = o[None, None, :, None] - y0
        r2 = dx * dx + dy * dy
        s2 = 1.6 ** 2 + 0.5 * z0 ** 2
        inc = torch.exp(-0.5 * r2 / s2)
        inc = inc / inc.sum((-2, -1), keepdim=True)
        # Distinct spatial/astigmatic modes so the 7 basis vectors (inc, cr, ci, dx, dy, dz, 1) are well-conditioned
        phi_c = torch.tensor([0.0, 1.5708, 3.1416, 4.7124], device=dev)[None, :, None, None]
        ang = 12.0 * z0 + phi_c
        cr = 0.5 * inc * torch.cos(ang + 0.35 * (dx * dx - dy * dy) / s2)
        ci = 0.5 * inc * torch.sin(ang + 0.50 * (dx * dy) / s2)
        v = torch.stack([inc, cr, ci], 2)
        gx = v * (dx / s2)[:, :, None]
        gy = v * (dy / s2)[:, :, None]
        gz = torch.stack([
            inc * ((dx * dx - dy * dy) / (2.0 * s2) + 0.5 * z0 * (r2 / (s2 * s2) - 1.0 / s2)),
            -12.0 * ci,
            12.0 * cr,
        ], 2)
        return v, gx, gy, gz


def test_fourpi_direct_unet_step0_orthogonality_and_backward():
    from simcode.intensity_solve.fourpi_emitter_net import FourPiIntensityUNet
    torch.manual_seed(4)
    B, T, C, H, W, P = 1, 6, 4, 32, 32, 15
    lut = _Dummy4PiSpline(P=P)
    cx, cy = 16, 16
    dxy = torch.tensor([[0.2, -0.15]])
    z = torch.tensor([0.08])
    doff = torch.tensor([[[0.0, 0.0], [0.1, -0.1], [-0.15, 0.05], [0.05, 0.12]]])
    ctr = torch.tensor([[[cx, cy]] * C], dtype=torch.long)
    det = dict(
        b=torch.tensor([0]), x=torch.tensor([cx + dxy[0, 0]]), y=torch.tensor([cy + dxy[0, 1]]),
        dxy=dxy, z=z, ctr=ctr, doff=doff, p=torch.tensor([0.95]),
    )
    # Synthesize noiseless single 4Pi spot from exact basis B
    from simcode.intensity_solve.fourpi import canonical_basis_and_W
    pos_c = torch.stack([dxy[:, 0:1] + doff[:, :, 0], dxy[:, 1:2] + doff[:, :, 1], z[:, None].expand(1, C)], -1)
    B_ang, _ = canonical_basis_and_W([lut], pos_c, coh=1.0)
    N_true = torch.tensor([[300.0, 500.0, 200.0, 450.0, 600.0, 250.0]])        # [1, T]
    Phi = 0.7
    bg_true = 4.5
    frames = torch.full((B, T, C, H, W), bg_true)
    h = P // 2
    B0 = B_ang[0, 0].reshape(C, 7, P, P)
    spot = B0[:, 0] + torch.cos(torch.tensor(Phi)) * B0[:, 1] - torch.sin(torch.tensor(Phi)) * B0[:, 2]
    frames[0, :, :, cy - h:cy + h + 1, cx - h:cx + h + 1] += N_true[0, :, None, None, None] * spot[None]
    p_map = torch.zeros(B, H, W)
    p_map[0, cy, cx] = 0.95

    net = FourPiIntensityUNet(T=T, C=C, K=7, P=P, ch=16, bf16=False)
    ro = net(frames, det, p_map, [lut])
    # 1. Step-0 exact parity with canonical single-spot readout AND exact photon recovery
    assert torch.allclose(ro['Y'], ro['Y0'], atol=1e-5)
    assert torch.allclose(ro['Lb'], ro['L0'], atol=1e-5)
    assert torch.allclose(ro['Y'][0, :, :, 0], N_true[0, :, None].expand(T, C), rtol=1e-3, atol=0.1)
    assert torch.allclose(ro['Y'][0, :, :, 1], (N_true[0] * torch.cos(torch.tensor(Phi)))[:, None].expand(T, C), rtol=1e-3, atol=0.1)
    assert torch.allclose(ro['Y'][0, :, :, 2], (-N_true[0] * torch.sin(torch.tensor(Phi)))[:, None].expand(T, C), rtol=1e-3, atol=0.1)

    # 2. Exact 7-basis orthogonality: even with NON-ZERO dmap weights (and out=0), D_orth @ B^T == 0 -> exact unit gain!
    with torch.no_grad():
        net.dmap[2].weight.normal_(0.0, 0.5)
        net.dmap[2].bias.normal_(0.0, 0.5)
    ro2 = net(frames, det, p_map, [lut])
    assert torch.allclose(ro2['Y'], ro['Y0'], rtol=1e-3, atol=0.3), f'D_orth failed 7-basis orthogonality: max diff {(ro2["Y"] - ro["Y0"]).abs().max()}'

    # 3. Gradient flow
    loss = ro2['Y'].square().mean() + ro2['Lb'].square().mean()
    loss.backward()
    assert net.out.weight.grad is not None and net.out.weight.grad.abs().sum() > 0
    assert net.dmap[2].weight.grad is not None and net.dmap[2].weight.grad.abs().sum() > 0

    # 4. Empty batch safety
    det0 = {k: v[:0] for k, v in det.items()}
    ro0 = net(frames, det0, p_map, [lut])
    assert ro0['Y'].shape == (0, T, C, 7) and ro0['Lb'].shape == (0, T, C, 7, 7)


def test_intensity_unet_use_rn_hot_pixel_immunity():
    from simcode.intensity_solve.emitter_net import IntensityUNet
    torch.manual_seed(7)
    B, T, H, W, P = 1, 6, 32, 32, 15
    cx, cy = 16, 16

    def _tmpl(off, z):
        o = torch.arange(P, dtype=torch.float32) - P // 2
        yy, xx = torch.meshgrid(o, o, indexing='ij')
        g = torch.exp(-((xx[None] - off[:, 0, None, None]) ** 2 + (yy[None] - off[:, 1, None, None]) ** 2) / (2 * 1.4 ** 2))
        return g / g.sum((1, 2), keepdim=True)

    det = dict(b=torch.tensor([0]), x=torch.tensor([float(cx)]), y=torch.tensor([float(cy)]),
               z=torch.tensor([0.0]), p=torch.tensor([0.95]))
    p_map = torch.zeros(B, H, W)
    p_map[0, cy, cx] = 0.95
    N_true = torch.tensor([[300.0, 500.0, 200.0, 450.0, 600.0, 250.0]])
    g0 = _tmpl(torch.zeros(1, 2), torch.zeros(1))[0]
    h = P // 2
    frames = torch.full((B, T, H, W), 2.0)
    frames[0, :, cy - h:cy + h + 1, cx - h:cx + h + 1] += N_true[0, :, None, None] * g0[None]

    # Inject a massive 10 e- hot-pixel spike (+50 e-) at (cy, cx + 1)
    frames_hot = frames.clone()
    frames_hot[0, :, cy, cx + 1] += 50.0
    rn2 = torch.ones(B, H, W)
    rn2[0, cy, cx + 1] = 100.0  # 10 e- read noise pixel

    net_no_rn = IntensityUNet(T=T, P=P, ch=16, bf16=False, use_rn=False)
    net_rn = IntensityUNet(T=T, P=P, ch=16, bf16=False, use_rn=True)
    # 1. Exact unit-gain recovery on clean frame at step 0 (both modes)
    o_clean = net_rn(frames, det, p_map, _tmpl, rn2=rn2)
    assert torch.allclose(o_clean['I'], N_true, rtol=1e-4, atol=0.1)
    # 2. Hot-pixel bias is drastically suppressed when use_rn=True vs use_rn=False
    err_no_rn = (net_no_rn(frames_hot, det, p_map, _tmpl)['I'] - N_true).abs().mean()
    err_rn = (net_rn(frames_hot, det, p_map, _tmpl, rn2=rn2)['I'] - N_true).abs().mean()
    assert err_rn < 0.1 * err_no_rn, f'expected >10x hot-pixel suppression: {err_rn:.2f} vs {err_no_rn:.2f}'
    # 3. Also accepts 2D [H, W] rn2 map (inference path) and backpropagates cleanly
    o_2d = net_rn(frames_hot, det, p_map, _tmpl, rn2=rn2[0])
    assert torch.allclose(o_2d['I'], net_rn(frames_hot, det, p_map, _tmpl, rn2=rn2)['I'], atol=1e-5)
    (o_2d['I'].square().mean() + o_2d['L'].square().mean()).backward()
    assert net_rn.out.weight.grad is not None and net_rn.out.weight.grad.abs().sum() > 0
    assert net_rn.dmap[2].weight.grad is not None and net_rn.dmap[2].weight.grad.abs().sum() > 0
    assert net_rn.wmap[2].weight.grad is not None and net_rn.wmap[2].weight.grad.abs().sum() > 0
