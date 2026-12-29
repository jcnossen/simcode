"""Unit tests for direct full Fisher matrix Poisson CRLB (TIRF 2D and 4Pi 3D) and 4Pi iso_fraction training."""
import math
import torch

from simcode.intensity_solve import direct_int as DI
from simcode.intensity_solve import intensity_estim_4pi as F4
from simcode.intensity_solve import isolated_crlb as ISO
from simcode.intensity_solve import train_intensity_estim_4pi as TF4


def _naive_fisher_crlb(pos_derivs, signal, bg, N):
    """Independent reference: explicitly form J [B, M*H*W, d+1+M] and compute J^T diag(1/mu) J."""
    B, M, H, W = signal.shape
    d = len(pos_derivs)
    P = H * W
    mu = (signal + bg[..., None, None]).double().reshape(B, M * P)
    cols = [t.double().reshape(B, M * P) for t in pos_derivs]
    cols.append((signal.double() / N.double()[:, None, None, None]).reshape(B, M * P))
    for m in range(M):
        bm = torch.zeros(B, M, P, dtype=torch.float64, device=signal.device)
        bm[:, m, :] = 1.0
        cols.append(bm.reshape(B, M * P))
    J = torch.stack(cols, dim=-1)                                     # [B, M*P, d + 1 + M]
    F = torch.einsum('bni,bn,bnj->bij', J, 1.0 / mu, J)
    return torch.linalg.inv(F).diagonal(dim1=1, dim2=2)[:, :d].float()


def test_poisson_crlb_matches_naive_2d_and_3d():
    g = torch.Generator().manual_seed(42)
    for d, M in ((2, 6), (3, 24)):
        B, H, W = 3, 13, 13
        N = 500.0 + 2000.0 * torch.rand(B, generator=g)
        yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32) - H // 2,
                                torch.arange(W, dtype=torch.float32) - W // 2, indexing='ij')
        psf = torch.exp(-(xx ** 2 + yy ** 2) / (2 * 1.4 ** 2))
        psf = psf / psf.sum()
        w_m = 0.5 + torch.rand(B, M, generator=g)
        w_m = w_m / w_m.sum(1, keepdim=True)
        signal = (N[:, None] * w_m)[..., None, None] * psf[None, None]
        dx = signal * (xx / 1.4 ** 2) + 0.1 * signal * torch.randn(B, M, 1, 1, generator=g)
        dy = signal * (yy / 1.4 ** 2) + 0.1 * signal * torch.randn(B, M, 1, 1, generator=g)
        derivs = [dx, dy]
        if d == 3:
            dz = signal * (0.5 * (xx ** 2 - yy ** 2) / 1.4 ** 2 + torch.randn(B, M, 1, 1, generator=g))
            derivs.append(dz)
        bg = 1.0 + 4.0 * torch.rand(B, M, generator=g)

        got = ISO.poisson_crlb(derivs, signal, bg)
        ref_N = _naive_fisher_crlb(derivs, signal, bg, N)
        assert got.shape == (B, d) and torch.isfinite(got).all() and (got > 0).all()
        assert torch.allclose(got, ref_N, rtol=1e-5, atol=1e-8)


def test_4pi_iso_fraction_step_and_eval():
    """End-to-end CPU check of IntensityEstimator4PiTask Stage-2 training + eval with iso_fraction=0.2."""
    from tests.test_fourpi_diff import _SmoothFourPiSolve
    from tests.test_intensity_estim_4pi import _batch_4pi

    torch.manual_seed(17)
    dense = _batch_4pi(B=2, T=6, C=4, H=24, W=24, n=4, K=11, cin_det=8, seed=1)
    iso_raw = _batch_4pi(B=2, T=6, C=4, H=24, W=24, n=4, K=11, cin_det=8, seed=2)

    def _add_solve_meta(v, n_iso=False):
        m = len(v['ie'])
        v['dxy'] = v['det']['off'][v['ie'], 0].clone()
        v['doff'] = torch.zeros(m, 4, 2)
        v['pos_true_local'] = torch.cat([v['dxy'], v['pos_det'][:, 2:3]], 1) + torch.tensor([0.03, -0.02, 0.008])
        v['Phi0'] = torch.linspace(-0.8, 0.8, m)
        v['delta'] = torch.full((m,), -0.2)
        v['k2'] = torch.tensor([[[3.83, -0.02], [0.01, 3.84]]]).expand(m, 2, 2).clone()
        v['m_dep'] = torch.full((m,), 0.9)
        v['psi_local'] = torch.tensor([0.0, 2.094, 4.188, 0.2, 2.294, 4.388])[None].expand(m, 6).clone()
        v['on_all'] = torch.ones(m)
        v['lut_i'] = torch.zeros(m, dtype=torch.long)
        if n_iso:
            v['match'] = v['b']
            v['var'] = torch.tensor([[1e-3, 1e-3, 1e-5]]).expand(m, 3).clone()
            v['bins'] = torch.arange(len(v['img'])) % 4

    _add_solve_meta(dense, n_iso=False)
    _add_solve_meta(iso_raw, n_iso=True)
    dense['iso'] = iso_raw
    dense['step'] = 1

    net = F4.IntensityEstimator4Pi(T=6, C=4, K=11, cin_det=8, cs=4, ch=(8, 16, 16), cf=8, hc=16,
                                own_mode='free', bf16=False, cov_hidden=32, chunk=3, dil=2, per_ch_scale=True)
    torch.nn.init.normal_(net.cov[-1].weight, std=1e-3)
    sv = _SmoothFourPiSolve('cpu')
    task = TF4.IntensityEstimator4PiTask()
    cfg = dict(TF4.DEFAULTS, batch=8, stage='solve', val_solve=True, w_anchor=0.5, max_solve=16,
               solve_kin='none', solve_iters=15, solve_zstarts=(0.0,), slope_start=0, slope_ramp=0,
               slope_gain=0.0, slope_min_count=1, iso_fraction=0.2, iso_weight=1.0,
               iso_photons=[400., 8000.], iso_z_range=[-0.4, 0.4], iso_val_per_bin=4)
    dense_b, iso_b = ISO.split_batch(cfg)
    assert (dense_b, iso_b) == (6, 2)
    task.cfg = cfg; task.stage = 'solve'; task.val_solve = True
    task.dense_batch = dense_b; task.iso_batch = iso_b; task.iso_val = [iso_raw]
    task.slope_cfg = dict(bins=DI.SLOPE_BINS, min_count=1, norm='est', floor=0.1)
    task.w = {}; task.ctl_net = net; task.cur_step = 1
    task.sv_train_bank = [sv]; task.sv_val_bank = [sv]

    loss, parts = task.step_loss(net, net, dense, cfg)
    assert torch.isfinite(loss) and 'iso_loss' in parts and 'dense_loss' in parts
    loss.backward()
    for name in ('h3.weight', 'cov.0.weight'):
        p = dict(net.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name

    ev = task.evaluate(net, [dense])
    for k in ('iso_loss', 'iso_ratio', 'iso_ratio_xy', 'iso_ratio_z', 'val_dense_nll', 'val_nll'):
        assert k in ev and math.isfinite(ev[k]), f'{k}={ev.get(k)}'
    line = task.format_eval(1, 0.1, 1e-4, float(loss.detach()), ev, ev, ev)
    assert 'isolated=' in line and 'xy=' in line and 'z=' in line
