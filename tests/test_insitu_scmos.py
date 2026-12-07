"""Synthetic ground-truth recovery & split-half validation test for in-situ sCMOS calibration."""
import math
import numpy as np
import torch

from simcode.calibration.insitu_scmos import ScmosStreamingAccum, fit_scmos_maps


def test_insitu_scmos_synthetic_recovery():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(42)
    torch.manual_seed(42)

    C, H, W = 2, 32, 32
    a0 = 4.35       # nominal ADU / e- (gain = 0.2299 e-/ADU)
    o0 = 100.0
    rn0_e = 1.2     # nominal read noise in e-
    v0 = (rn0_e * a0) ** 2

    # Ground-truth heterogeneous sCMOS maps:
    # 1. Column + pixel offset FPN
    col_off = rng.normal(0.0, 0.8, size=(C, 1, W)).astype(np.float32)
    pix_off = rng.normal(0.0, 1.2, size=(C, H, W)).astype(np.float32)
    true_off = o0 + col_off + pix_off
    # Smooth optical background [e-]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    true_bg_e = (0.8 + 0.4 * np.exp(-((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / (2 * 12.0 ** 2)))[None].repeat(C, 0)

    # 2. Heterogeneous read noise with 5% hot/noisy pixels (3x-10x read noise, up to 12 e-)
    true_rn_e = rng.uniform(0.9, 1.6, size=(C, H, W)).astype(np.float32)
    hot = rng.random((C, H, W)) < 0.05
    true_rn_e[hot] = rng.uniform(3.0, 12.0, size=int(hot.sum())).astype(np.float32)

    # 3. Column ADC gain (+/- 4%) + pixel PRNU (+/- 2%)
    true_d_col = rng.normal(0.0, 0.04, size=(C, 1, W)).astype(np.float32)
    true_d_col -= true_d_col.mean(axis=2, keepdims=True)
    true_d_pix = rng.normal(0.0, 0.02, size=(C, H, W)).astype(np.float32)
    true_d_pix -= true_d_pix.mean(axis=(1, 2), keepdims=True)
    true_a = a0 * np.exp(true_d_col + true_d_pix)
    true_gain = 1.0 / true_a
    true_col_gain = 1.0 / (a0 * np.exp(true_d_col[:, 0, :]))

    accum = ScmosStreamingAccum(C, H, W, a0=a0, o0=o0, v0=v0, dev=dev, lag=6)

    t_off = torch.as_tensor(true_off, device=dev)
    t_bg = torch.as_tensor(true_bg_e, device=dev)
    t_a = torch.as_tensor(true_a, device=dev)
    t_rn_adu = torch.as_tensor(true_rn_e * true_a, device=dev)

    # 1. Stream 4000 emitter-free background frames across 2 halves
    for half in (0, 1):
        for _ in range(10):
            n_fr = 200
            phot = torch.poisson(t_bg[None].expand(n_fr, C, H, W))
            raw = t_off[None] + t_a[None] * phot + torch.randn(n_fr, C, H, W, device=dev) * t_rn_adu[None]
            mask = torch.zeros(n_fr, C, H, W, device=dev, dtype=torch.bool)
            accum.update_background(raw, mask, half=half)

    # 2. Stream synthetic clean emitter observations across pixels (600 hits/pixel per half)
    c_grid = torch.arange(C, device=dev)[:, None, None].expand(C, H, W)
    y_grid = torch.arange(H, device=dev)[None, :, None].expand(C, H, W)
    x_grid = torch.arange(W, device=dev)[None, None, :].expand(C, H, W)
    for half in (0, 1):
        for _ in range(60):
            # 10 emitter hits per pixel per batch -> 600 hits/px/half
            B = 10
            sig_e = torch.empty(B, C, H, W, device=dev).uniform_(15.0, 180.0)
            phot = torch.poisson(sig_e + t_bg[None])
            y_adu = t_off[None] + t_a[None] * phot + torch.randn_like(phot) * t_rn_adu[None]
            accum.update_patches(
                y_adu, sig_e, t_bg[None].expand_as(sig_e),
                c_grid[None].expand(B, C, H, W),
                y_grid[None].expand(B, C, H, W),
                x_grid[None].expand(B, C, H, W),
                half=half,
            )

    res = fit_scmos_maps(accum, tau_col=0.06, tau_pix=0.03, ptc_weight=1.0,
                         highpass_col_gain=False, highpass_pix_gain=False, min_hits_val=100)
    d = res['diagnostics']

    # High-pass offset recovery (true FPN vs recovered FPN)
    est_off_hp = res['offset_adu'] - res['offset_adu'].mean(axis=(1, 2), keepdims=True)
    true_off_hp = (col_off + pix_off) - (col_off + pix_off).mean(axis=(1, 2), keepdims=True)
    r_off_gt = float(np.corrcoef(est_off_hp.ravel(), true_off_hp.ravel())[0, 1])
    r_rn_gt = float(np.corrcoef(res['readnoise_e'].ravel(), true_rn_e.ravel())[0, 1])
    r_col_gt = float(np.corrcoef(res['col_gain_e_per_adu'].ravel(), true_col_gain.ravel())[0, 1])
    r_gain_gt = float(np.corrcoef(res['gain_e_per_adu'].ravel(), true_gain.ravel())[0, 1])

    assert r_off_gt > 0.95, f'offset recovery r={r_off_gt:.3f}'
    assert float(np.corrcoef(est_off_hp[~hot].ravel(), true_off_hp[~hot].ravel())[0, 1]) > 0.96
    assert r_rn_gt > 0.98, f'readnoise recovery r={r_rn_gt:.3f}'
    assert r_col_gt > 0.95, f'col gain recovery r={r_col_gt:.3f}'
    assert r_gain_gt > 0.92, f'pixel gain recovery r={r_gain_gt:.3f}'
    assert d['split_half_r_offset'] > 0.95
    assert d['split_half_r_rn'] > 0.98
    assert d['split_half_r_col_gain'] > 0.90
    assert d['split_half_r_pix_gain'] > 0.80
    # Verify high-RN hot pixels (up to 12 e-) are recovered with zero tail clipping!
    assert np.median(np.abs(res['readnoise_e'][hot] - true_rn_e[hot]) / true_rn_e[hot]) < 0.08
    very_hot = true_rn_e > 7.0
    if very_hot.any():
        ratio = float(np.median(res['readnoise_e'][very_hot] / true_rn_e[very_hot]))
        assert 0.90 < ratio < 1.10, f'very-hot RN tail clipped: ratio={ratio:.3f}'


def test_insitu_scmos_bg_only_high_rn():
    """Background-only mode (no emitter patches) recovers offset + unclipped 10 e- read noise."""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(7)
    torch.manual_seed(7)
    C, H, W = 1, 24, 24
    a0, o0, rn0 = 2.35, 104.0, 0.9
    v0 = (rn0 * a0) ** 2
    true_rn = np.full((C, H, W), 0.9, dtype=np.float32)
    true_rn[0, :4, :4] = 9.5  # extreme noisy/RTN pixels (>10x nominal)
    true_off = (o0 + rng.normal(0.0, 1.5, size=(C, H, W))).astype(np.float32)
    accum = ScmosStreamingAccum(C, H, W, a0=a0, o0=o0, v0=v0, dev=dev, lag=6)
    t_off = torch.as_tensor(true_off, device=dev)
    t_rn = torch.as_tensor(true_rn * a0, device=dev)
    for half in (0, 1):
        for _ in range(4):
            n_fr = 300
            phot = torch.poisson(torch.full((n_fr, C, H, W), 1.5, device=dev))
            raw = t_off[None] + a0 * phot + torch.randn_like(phot) * t_rn[None]
            accum.update_background(raw, torch.zeros_like(raw, dtype=torch.bool), half=half)
    res = fit_scmos_maps(accum)
    hot_est = float(np.median(res['readnoise_e'][0, :4, :4]))
    assert 8.8 < hot_est < 10.2, f'bg_only hot RN={hot_est:.2f} (expected ~9.5)'
    assert res['diagnostics']['split_half_r_rn'] > 0.99
