"""In-situ per-pixel sCMOS calibration (offset, read noise, column ADC gain, pixel PRNU)
from a raw localization movie and its fitted forward model.

Single streaming pass over the movie (sequential disk read + vectorized GPU accumulation):
  1. Emitter-free pixels (dilated mask around all detections) accumulate temporal mean and
     robust lag-T temporal-difference variance -> per-pixel offset FPN and read-noise map.
  2. Clean, isolated, well-fitted on-through emitters render the calibrated PSF forward model
     mu_hat [e-] on GPU and accumulate per-pixel weighted mean-PRNU sufficient statistics plus
     logarithmic signal-bin Photon Transfer Curve (PTC) variance statistics.
  3. Even/odd files are accumulated in parallel halves for built-in split-half validation of
     every estimated map (offset, read noise, column gain, and pixel PRNU).
  4. Hierarchical Empirical-Bayes solver fits
         log(a_p) = log(a_0) + d_col[c, x] + d_pix[c, y, x]   (a_p = 1 / gain_p in ADU/e-)
     jointly from mean-PRNU and PTC variance with shrinkage toward column/sensor means so
     unsampled background pixels never overfit.

Usage (4Pi-SIMCODE):
  python -m simcode.calibration.insitu_scmos --config CONFIG.json --locs_dir PROC_DIR --out OUT.npz
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


PTC_EDGES = (0.0, 5.0, 12.0, 25.0, 50.0, 100.0, 200.0, 400.0)


def _box_blur(x, k=9):
    """Reflect-padded 2D box blur over [C, H, W] tensor."""
    p = k // 2
    y = F.pad(x[None], (p, p, p, p), mode='reflect')
    return F.avg_pool2d(y, k, stride=1)[0]


def _box_blur_1d_x(x, k=9):
    """Reflect-padded 1D box blur along the last (column x) axis."""
    p = k // 2
    y = F.pad(x, (p, p), mode='reflect')
    return F.avg_pool1d(y.reshape(-1, 1, y.shape[-1]), k, stride=1).reshape(x.shape)


def _pearson(a, b, mask=None):
    """Pearson correlation between two arrays over optional boolean mask."""
    if mask is not None:
        a = a[mask]
        b = b[mask]
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 10:
        return float('nan')
    ac = a - a.mean()
    bc = b - b.mean()
    den = math.sqrt(float((ac * ac).sum() * (bc * bc).sum()))
    return float((ac * bc).sum() / den) if den > 1e-18 else float('nan')


class _HalfStats:
    """Sufficient statistics for one split-half on GPU (float64)."""

    def __init__(self, C, H, W, n_bins, dev):
        z = lambda *s: torch.zeros(*s, device=dev, dtype=torch.float64)
        self.bg_n = z(C, H, W)
        self.bg_sum_y = z(C, H, W)
        self.diff_n = z(C, H, W)
        self.diff_sum_d2 = z(C, H, W)
        # Weighted signal regression (y - o_p - a0 * bg_c) vs sig_e
        self.S_n = z(C, H, W)
        self.S_w = z(C, H, W)
        self.S_ws2 = z(C, H, W)
        self.S_wsy = z(C, H, W)
        self.S_wr2 = z(C, H, W)
        # Binned PTC (variance vs expected photoelectrons)
        self.bin_n = z(n_bins, C, H, W)
        self.bin_mu = z(n_bins, C, H, W)
        self.bin_r2 = z(n_bins, C, H, W)

    def add_other(self, o):
        for k in self.__dict__:
            getattr(self, k).add_(getattr(o, k))


class ScmosStreamingAccum:
    """GPU streaming sufficient-statistics accumulator for per-pixel sCMOS calibration."""

    def __init__(self, C, H, W, a0, o0, v0, dev='cuda', ptc_edges=PTC_EDGES,
                 clip_diff_sig=6.0, clip_res_sig=4.0, lag=6):
        self.C, self.H, self.W = int(C), int(H), int(W)
        self.dev = torch.device(dev)
        self.a0 = float(a0)  # ADU / e-
        self.v0 = float(v0)  # ADU^2
        self.lag = int(lag)
        self.clip_diff_sig = float(clip_diff_sig)
        self.clip_res_sig = float(clip_res_sig)
        self.ptc_edges = torch.tensor(ptc_edges, device=self.dev, dtype=torch.float32)
        self.n_bins = len(ptc_edges)
        if torch.is_tensor(o0):
            self.o0_map = o0.to(self.dev, dtype=torch.float32).expand(C, H, W).clone()
        elif isinstance(o0, np.ndarray):
            self.o0_map = torch.as_tensor(o0, device=self.dev, dtype=torch.float32).expand(C, H, W).clone()
        else:
            self.o0_map = torch.full((C, H, W), float(o0), device=self.dev, dtype=torch.float32)
        self.o0_scalar = float(self.o0_map.mean().item())
        # Per-pixel lag-T noise scale [C, H, W] initialized lazily on the first background chunk
        # via robust MAD so high-RN pixels (4-15 e-) are never tail-clipped by scalar sigma_bg.
        self.sigma_d_map = None
        self.halves = (_HalfStats(C, H, W, self.n_bins, self.dev),
                       _HalfStats(C, H, W, self.n_bins, self.dev))

    @torch.no_grad()
    def update_background(self, raw_adu, emit_mask, half=0):
        """Accumulate emitter-free temporal mean and lag-T difference variance.

        raw_adu   : [N_fr, C, H, W] float32 (raw ADU)
        emit_mask : [N_fr, C, H, W] bool (True where emitter is present -> excluded)
        """
        st = self.halves[int(half) & 1]
        free = ~emit_mask
        # Clip extreme single-frame cosmic/hot outliers relative to baseline offset + mild bg
        sigma_bg = math.sqrt(max(self.v0 + self.a0 * self.a0 * 2.0, 1e-6))
        y = raw_adu.float()

        L = self.lag
        if self.sigma_d_map is None and raw_adu.shape[0] > L:
            # Estimate per-pixel lag-T robust scale (MAD / 0.6745 / sqrt(2)) on first chunk
            d0 = (y[L:] - y[:-L]).abs()
            free_d0 = free[L:] & free[:-L]
            d0_nan = torch.where(free_d0, d0, torch.full_like(d0, float('nan')))
            mad_d = torch.nanmedian(d0_nan, dim=0).values  # [C, H, W]
            sig_pix = (1.4826 / math.sqrt(2.0)) * torch.where(torch.isfinite(mad_d), mad_d, torch.full_like(mad_d, sigma_bg))
            self.sigma_d_map = sig_pix.clamp(min=sigma_bg, max=max(25.0 * self.a0, 10.0 * sigma_bg))

        sig_map = self.sigma_d_map if self.sigma_d_map is not None else y.new_full((self.C, self.H, self.W), sigma_bg)
        y_lim = torch.clamp(12.0 * sig_map, min=max(60.0, 15.0 * self.a0))
        ok_y = free & ((y - self.o0_map[None]).abs() < y_lim[None])
        st.bg_n.add_(ok_y.sum(0, dtype=torch.float64))
        st.bg_sum_y.add_(torch.where(ok_y, y, y.new_zeros(())).sum(0, dtype=torch.float64))

        if raw_adu.shape[0] > L:
            d = y[L:] - y[:-L]
            d_lim = (self.clip_diff_sig * math.sqrt(2.0)) * sig_map
            ok_d = ok_y[L:] & ok_y[:-L] & (d.abs() < d_lim[None])
            st.diff_n.add_(ok_d.sum(0, dtype=torch.float64))
            st.diff_sum_d2.add_(torch.where(ok_d, 0.5 * d * d, d.new_zeros(())).sum(0, dtype=torch.float64))

    @torch.no_grad()
    def update_patches(self, y_adu, sig_e, bg_e, ch_idx, py, px, half=0):
        """Accumulate weighted mean-PRNU and binned PTC statistics from clean emitter patches.

        y_adu : [M, P, P] or [N_obs] raw ADU observations
        sig_e : same shape, expected emitter signal [e-] (excludes background)
        bg_e  : same shape (or broadcastable), expected local background [e-]
        ch_idx, py, px : int64 channel, row, col coordinates on [C, H, W]
        """
        st = self.halves[int(half) & 1]
        y = y_adu.reshape(-1).float()
        s = sig_e.reshape(-1).float().clamp(min=0.0)
        b = bg_e.expand_as(sig_e).reshape(-1).float().clamp(min=0.0)
        c = ch_idx.expand_as(sig_e).reshape(-1).long()
        iy = py.expand_as(sig_e).reshape(-1).long()
        ix = px.expand_as(sig_e).reshape(-1).long()

        valid = (iy >= 0) & (iy < self.H) & (ix >= 0) & (ix < self.W) & (s > 0.5)
        if not bool(valid.any()):
            return
        y, s, b = y[valid], s[valid], b[valid]
        c, iy, ix = c[valid], iy[valid], ix[valid]
        flat = (c * self.H + iy) * self.W + ix

        o_p = self.o0_map.reshape(-1)[flat]
        mu = s + b
        var0 = (self.a0 * self.a0) * mu + self.v0
        y_hat = o_p + self.a0 * mu
        res = y - y_hat
        ok = res.abs() < self.clip_res_sig * var0.sqrt()
        if not bool(ok.any()):
            return
        y, s, b, mu, var0, res, o_p, flat = (
            y[ok], s[ok], b[ok], mu[ok], var0[ok], res[ok], o_p[ok], flat[ok]
        )

        # Signal above background in ADU: dy = y - o_p - a0 * b ~= a_p * s
        dy = (y - o_p - self.a0 * b).to(torch.float64)
        s64 = s.to(torch.float64)
        w = (1.0 / var0.clamp(min=1e-6)).to(torch.float64)
        r2 = res.to(torch.float64).square()

        st.S_n.reshape(-1).index_add_(0, flat, torch.ones_like(w))
        st.S_w.reshape(-1).index_add_(0, flat, w)
        st.S_ws2.reshape(-1).index_add_(0, flat, w * s64 * s64)
        st.S_wsy.reshape(-1).index_add_(0, flat, w * s64 * dy)
        st.S_wr2.reshape(-1).index_add_(0, flat, w * r2)

        # Binned PTC accumulation (binned by expected photoelectrons mu)
        bi = torch.bucketize(mu, self.ptc_edges[1:])  # 0 .. n_bins-1
        bf = bi * (self.C * self.H * self.W) + flat
        st.bin_n.reshape(-1).index_add_(0, bf, torch.ones_like(w))
        st.bin_mu.reshape(-1).index_add_(0, bf, mu.to(torch.float64))
        st.bin_r2.reshape(-1).index_add_(0, bf, r2)


def _solve_single_half(st, a0, o0_scalar, v0, tau_col=0.05, tau_pix=0.02,
                       ptc_weight=1.0, highpass_col_gain=True, highpass_pix_gain=True,
                       blur_k=9, n_iters=60):
    """Fit hierarchical Empirical-Bayes sCMOS maps from one _HalfStats object."""
    dev = st.bg_n.device
    C, H, W = st.bg_n.shape

    # 1. Offset FPN + smooth background [C, H, W]
    bg_n = st.bg_n.clamp(min=1.0)
    mean_y = torch.where(st.bg_n > 0, st.bg_sum_y / bg_n, torch.full_like(bg_n, o0_scalar))
    smooth_y = _box_blur(mean_y.float(), k=blur_k).to(torch.float64)
    fpn_o = mean_y - smooth_y
    offset_adu = (o0_scalar + fpn_o).float()
    bg_e = ((smooth_y - o0_scalar) / max(a0, 1e-6)).clamp(min=0.0)

    # 2. Per-pixel read noise from lag-T difference variance minus background shot noise.
    #    Keep decoupled from fitted gain a_fit so spatial PSF/density bias cannot distort RN.
    diff_n = st.diff_n.clamp(min=1.0)
    var_bg = torch.where(st.diff_n > 20, st.diff_sum_d2 / diff_n, torch.full_like(diff_n, v0))
    rn2_adu = (var_bg - (a0 * a0) * bg_e).clamp(min=0.05 * v0)
    rn_e = (rn2_adu.sqrt() / max(a0, 1e-6)).float()

    # 3. Hierarchical Empirical Bayes for log(a_p) = log(a0) + d_col[C,1,W] + d_pix[C,H,W]
    #    using exact mean-PRNU quadratic term + optional binned PTC Gaussian NLL
    S_ws2 = st.S_ws2
    S_wsy = st.S_wsy
    has_patches = bool((S_ws2.sum() > 1e-6) or (st.bin_n.sum() > 0))
    a_mle_mean = torch.where(S_ws2 > 1e-6, S_wsy / S_ws2.clamp(min=1e-6), torch.full_like(S_ws2, a0))

    log_a0 = math.log(max(a0, 1e-6))
    if not has_patches:
        z_col = torch.zeros(C, W, device=dev, dtype=torch.float32)
        z_pix = torch.zeros(C, H, W, device=dev, dtype=torch.float32)
        g0_f = float(1.0 / max(a0, 1e-6))
        return dict(
            offset_adu=offset_adu.cpu().numpy(),
            gain_e_per_adu=np.full((C, H, W), g0_f, dtype=np.float32),
            col_gain_e_per_adu=np.full((C, W), g0_f, dtype=np.float32),
            col_gain_ptc_e_per_adu=np.full((C, W), g0_f, dtype=np.float32),
            readnoise_e=rn_e.cpu().numpy(),
            rn2_adu=rn2_adu.float().cpu().numpy(),
            bg_e=bg_e.float().cpu().numpy(),
            hit_count=st.S_n.float().cpu().numpy(),
            bg_count=st.bg_n.float().cpu().numpy(),
            a_mle_mean=a_mle_mean.float().cpu().numpy(),
            d_col=z_col.cpu().numpy(),
            d_pix=z_pix.cpu().numpy(),
        )

    bin_n = st.bin_n
    bin_ok = bin_n > 0
    bin_mu = torch.where(bin_ok, st.bin_mu / bin_n.clamp(min=1.0), torch.zeros_like(bin_n))
    bin_r2 = torch.where(bin_ok, st.bin_r2 / bin_n.clamp(min=1.0), torch.zeros_like(bin_n))
    v_b = rn2_adu[None]  # [1, C, H, W]

    d_col = torch.zeros(C, 1, W, device=dev, dtype=torch.float64, requires_grad=True)
    d_pix = torch.zeros(C, H, W, device=dev, dtype=torch.float64, requires_grad=True)
    inv_tc2 = 1.0 / (tau_col * tau_col)
    inv_tp2 = 1.0 / (tau_pix * tau_pix)

    opt = torch.optim.LBFGS([d_col, d_pix], lr=1.0, max_iter=n_iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        a = torch.exp((log_a0 + d_col + d_pix).clamp(log_a0 - 0.5, log_a0 + 0.5))
        # Exact weighted mean-PRNU quadratic likelihood: 0.5 * sum_p S_ws2 * (a_p - a_mle)^2
        loss_mean = 0.5 * (S_ws2 * (a - a_mle_mean).square()).sum()
        # Binned PTC variance NLL: 0.5 * sum_{b,p} n_{b,p} * [log(var) + r2 / var]
        if ptc_weight > 0.0:
            var_b = (a * a)[None] * bin_mu + v_b
            loss_ptc = 0.5 * float(ptc_weight) * (bin_n * (var_b.log() + bin_r2 / var_b)).sum()
        else:
            loss_ptc = loss_mean.new_zeros(())
        loss_reg = 0.5 * inv_tc2 * d_col.square().sum() + 0.5 * inv_tp2 * d_pix.square().sum()
        loss = loss_mean + loss_ptc + loss_reg
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        dc = d_col.detach()
        dp = d_pix.detach()
        if highpass_col_gain and W >= 7:
            dc = dc - _box_blur_1d_x(dc.float(), k=7).to(torch.float64)
        if highpass_pix_gain:
            dp = dp - _box_blur(dp.float(), k=5).to(torch.float64)
        a_fit = torch.exp((log_a0 + dc + dp).clamp(log_a0 - 0.5, log_a0 + 0.5))
        a_col = torch.exp((log_a0 + dc[:, 0, :]).clamp(log_a0 - 0.5, log_a0 + 0.5))
        gain_map = (1.0 / a_fit).float()
        col_gain = (1.0 / a_col).float()

        # Diagnostic: PTC-only per-column gain (independent of mean-PRNU!)
        dc_ptc = torch.zeros(C, 1, W, device=dev, dtype=torch.float64, requires_grad=True)
        opt_p = torch.optim.LBFGS([dc_ptc], lr=1.0, max_iter=40, line_search_fn='strong_wolfe')

        def cl_p():
            opt_p.zero_grad()
            ap = torch.exp((log_a0 + dc_ptc).clamp(log_a0 - 0.5, log_a0 + 0.5))
            vb = (ap * ap)[None] * bin_mu + v_b
            lp = 0.5 * (bin_n * (vb.log() + bin_r2 / vb)).sum() + 0.5 * inv_tc2 * dc_ptc.square().sum()
            lp.backward()
            return lp

        with torch.enable_grad():
            opt_p.step(cl_p)
        dc_p = dc_ptc.detach()
        if highpass_col_gain and W >= 7:
            dc_p = dc_p - _box_blur_1d_x(dc_p.float(), k=7).to(torch.float64)
        col_gain_ptc = (1.0 / torch.exp((log_a0 + dc_p[:, 0, :]).clamp(log_a0 - 0.5, log_a0 + 0.5))).float()

    return dict(
        offset_adu=offset_adu.cpu().numpy(),
        gain_e_per_adu=gain_map.cpu().numpy(),
        col_gain_e_per_adu=col_gain.cpu().numpy(),
        col_gain_ptc_e_per_adu=col_gain_ptc.cpu().numpy(),
        readnoise_e=rn_e.cpu().numpy(),
        rn2_adu=rn2_adu.float().cpu().numpy(),
        bg_e=bg_e.float().cpu().numpy(),
        hit_count=st.S_n.float().cpu().numpy(),
        bg_count=st.bg_n.float().cpu().numpy(),
        a_mle_mean=a_mle_mean.float().cpu().numpy(),
        d_col=dc[:, 0, :].float().cpu().numpy(),
        d_pix=dp.float().cpu().numpy(),
    )


def fit_scmos_maps(accum, tau_col=0.05, tau_pix=0.02, ptc_weight=1.0,
                   highpass_col_gain=True, highpass_pix_gain=True, min_hits_val=200):
    """Fit full maps + split-half cross-validation diagnostics from ScmosStreamingAccum."""
    h0 = _solve_single_half(accum.halves[0], accum.a0, accum.o0_scalar, accum.v0,
                            tau_col=tau_col, tau_pix=tau_pix, ptc_weight=ptc_weight,
                            highpass_col_gain=highpass_col_gain, highpass_pix_gain=highpass_pix_gain)
    h1 = _solve_single_half(accum.halves[1], accum.a0, accum.o0_scalar, accum.v0,
                            tau_col=tau_col, tau_pix=tau_pix, ptc_weight=ptc_weight,
                            highpass_col_gain=highpass_col_gain, highpass_pix_gain=highpass_pix_gain)
    tot = _HalfStats(accum.C, accum.H, accum.W, accum.n_bins, accum.dev)
    tot.add_other(accum.halves[0])
    tot.add_other(accum.halves[1])
    full = _solve_single_half(tot, accum.a0, accum.o0_scalar, accum.v0,
                              tau_col=tau_col, tau_pix=tau_pix, ptc_weight=ptc_weight,
                              highpass_col_gain=highpass_col_gain, highpass_pix_gain=highpass_pix_gain)

    well_bg = (h0['bg_count'] > 500) & (h1['bg_count'] > 500)
    well_pix = (h0['hit_count'] >= min_hits_val) & (h1['hit_count'] >= min_hits_val)
    well_col = (h0['hit_count'].sum(1) >= min_hits_val * 5) & (h1['hit_count'].sum(1) >= min_hits_val * 5)

    g0 = 1.0 / accum.a0
    diag = dict(
        nominal_gain=float(g0),
        nominal_offset=float(accum.o0_scalar),
        nominal_rn_e=float(math.sqrt(accum.v0) * g0),
        offset_med=float(np.median(full['offset_adu'])),
        offset_std=float(np.std(full['offset_adu'])),
        rn_e_med=float(np.median(full['readnoise_e'])),
        rn_e_p95=float(np.percentile(full['readnoise_e'], 95)),
        rn_e_p99=float(np.percentile(full['readnoise_e'], 99)),
        rn_e_max=float(np.max(full['readnoise_e'])),
        gain_med=float(np.median(full['gain_e_per_adu'])),
        gain_rel_std_all=float(np.std(full['gain_e_per_adu']) / np.median(full['gain_e_per_adu'])),
        col_gain_rel_std=float(np.std(full['col_gain_e_per_adu']) / np.median(full['col_gain_e_per_adu'])),
        n_well_sampled_px=int(well_pix.sum()),
        n_well_sampled_cols=int(well_col.sum()),
        split_half_r_offset=_pearson(h0['offset_adu'], h1['offset_adu'], well_bg),
        split_half_r_rn=_pearson(h0['readnoise_e'], h1['readnoise_e'], well_bg),
        split_half_r_col_gain=_pearson(h0['col_gain_e_per_adu'], h1['col_gain_e_per_adu'], well_col),
        split_half_r_col_gain_ptc=_pearson(h0['col_gain_ptc_e_per_adu'], h1['col_gain_ptc_e_per_adu'], well_col),
        split_half_r_pix_gain=_pearson(h0['d_pix'], h1['d_pix'], well_pix),
        mean_vs_ptc_r_col=_pearson(full['col_gain_e_per_adu'], full['col_gain_ptc_e_per_adu'], well_col),
    )
    if well_pix.sum() >= 10:
        gp = full['gain_e_per_adu'][well_pix]
        diag['gain_rel_std_sampled'] = float(np.std(gp) / np.median(gp))
    full['diagnostics'] = diag
    return full


@torch.no_grad()
def _build_emitter_mask(C, H, W, n_fr, w_idx, cx_i, cy_i, fr, T=6, mask_r=7, dev='cuda'):
    """Vectorized GPU binary mask [n_fr, C, H, W] around all detections (mapped per channel)."""
    mask = torch.zeros(n_fr, C, H, W, device=dev, dtype=torch.float32)
    if len(w_idx) == 0:
        return mask.bool()
    n_win = n_fr // T
    w_mask = torch.zeros(n_win, C, H, W, device=dev, dtype=torch.float32)
    w_long = w_idx.long()
    cx_l = cx_i.long()
    cy_l = cy_i.long()
    ok_w = (w_long >= 0) & (w_long < n_win) & (cx_l >= 0) & (cx_l < W) & (cy_l >= 0) & (cy_l < H)
    if not bool(ok_w.any()):
        return mask.bool()
    w_long, cx_l, cy_l = w_long[ok_w], cx_l[ok_w], cy_l[ok_w]
    _, ctr, _ = fr.native_centres(cy_l, cx_l)  # ctr: [m, C, 2] = (x, y)
    for ci in range(C):
        ix = ctr[:, ci, 0].long().clamp(0, W - 1)
        iy = ctr[:, ci, 1].long().clamp(0, H - 1)
        flat = (w_long * H + iy) * W + ix
        w_mask[:, ci].reshape(-1).index_fill_(0, flat, 1.0)
    k = 2 * int(mask_r) + 1
    w_mask = F.max_pool2d(w_mask.reshape(n_win * C, 1, H, W), k, stride=1, padding=int(mask_r))
    w_mask = w_mask.reshape(n_win, C, H, W)
    mask[:n_win * T] = w_mask[:, None].expand(n_win, T, C, H, W).reshape(n_win * T, C, H, W)
    return mask > 0.5


@torch.no_grad()
def _render_fourpi_patches(luts, coh, delta, patf, x, y, cx_i, cy_i, z, Phi0, N_tot, bg_c, fr, P, dev):
    """Evaluate exact 4-channel, 6-frame 4Pi-SIMFLUX forward model on GPU for clean on-through emitters.

    Matches FourPiSolve / fourpi_channel conventions exactly:
      g_c = inc + coh * (cos(Phi) * cr - sin(Phi) * ci)
      pos_c = ((x - cx_i) + doff_x, (y - cy_i) + doff_y, z)

    Returns:
      sig_e [m, 6, 4, P, P] expected emitter signal photoelectrons
      bg_4  [m, 1, 4, 1, 1] expected channel background photoelectrons
      ix_c  [m, 4], iy_c [m, 4] integer patch centres in each channel
    """
    from simcode.psf import fourpi_component
    from simcode.processing import fourpi_pattern_phase as PP

    m = len(x)
    T, C = 6, 4
    _, ctr, doff = fr.native_centres(cy_i.long(), cx_i.long())  # ctr [m, C, 2], doff [m, C, 2]
    ix_c = ctr[..., 0].long()
    iy_c = ctr[..., 1].long()
    dx_c = (x - cx_i.float())[:, None] + doff[..., 0]  # [m, 4]
    dy_c = (y - cy_i.float())[:, None] + doff[..., 1]  # [m, 4]

    # Per-frame SIM modulation N_t = (N_tot / T) * (1 + m_t * cos(psi_eff))
    psi_t, m_t, _ = PP.pattern_psi(patf, x.cpu().numpy(), y.cpu().numpy(), dev)
    mod = (1.0 + m_t * torch.cos(psi_t)).clamp(min=0.0)  # [m, T]
    N_t = (N_tot[:, None] / float(T)) * mod              # [m, T]

    # Evaluate 4Pi PSF components for each angle a in {0, 1}
    sig_e = torch.empty(m, T, C, P, P, device=dev, dtype=torch.float32)
    z_col = z[:, None].expand(m, C)
    pos = torch.stack([dx_c, dy_c, z_col], -1)  # [m, 4, 3]
    for ai in range(2):
        lut = luts[ai] if len(luts) > 1 else luts[0]
        phi = Phi0 + float(delta[ai])  # [m]
        cp = torch.cos(phi)[:, None, None]
        sp = torch.sin(phi)[:, None, None]
        g_a = torch.empty(m, C, P, P, device=dev, dtype=torch.float32)
        for ci in range(C):
            inc = fourpi_component(lut, 0, ci, pos[:, ci], False)
            cr = fourpi_component(lut, 1, ci, pos[:, ci], False)
            ci_comp = fourpi_component(lut, 2, ci, pos[:, ci], False)
            g_a[:, ci] = (inc + float(coh) * (cr * cp - ci_comp * sp)).clamp(min=0.0)
        t_sl = slice(0, 3) if ai == 0 else slice(3, 6)
        sig_e[:, t_sl] = N_t[:, t_sl, None, None, None] * g_a[:, None]

    return sig_e, bg_c[:, None, :, None, None], ix_c, iy_c


def calibrate_fourpi_scmos(cfg_path, locs_dir, out_path, max_files=0, chi2_max=1.35,
                           nn_min=6.0, min_photons=1000.0, mask_r=7, dev='cuda',
                           tau_col=0.05, tau_pix=0.02, ptc_weight=1.0, bg_only=False):
    """Single-pass streaming sCMOS calibration on 4Pi-SIMFLUX movie files + solved locs_*.npz."""
    from simcode.setups.fourpi import FourPiSetup
    from simcode.processing.fourpi import Prefetch, settings
    from simcode.intensity_solve.fourpi import lut_of

    c = json.load(open(cfg_path))
    S = FourPiSetup()
    st = settings(c)
    cam = S.camera(c)
    L = S.layout(c)
    P = int(st.patch)
    T = int(st.window)
    h = P // 2

    a0 = 1.0 / float(cam['gain'])
    v0 = (float(cam['readnoise_e']) * a0) ** 2
    o0 = cam['offset']

    # Load 4Pi PSF LUTs (angle 0 and optional angle 1) only when estimating gain/PTC
    luts = None
    if not bg_only:
        luts = [lut_of(st.psf, dev=dev)]
        if getattr(st, 'psf_angle1', None):
            luts.append(lut_of(st.psf_angle1, dev=dev))
    delta = S.delta(c)

    accum = ScmosStreamingAccum(L.C, L.H, L.W, a0=a0, o0=o0, v0=v0, dev=dev, lag=T)

    # Match movie files with solved locs_XXX.npz
    files = S.files(c)
    pairs = []
    for fi in files:
        lp = os.path.join(locs_dir, f'locs_{fi:03d}.npz')
        jp = os.path.join(locs_dir, f'locs_{fi:03d}.json')
        if os.path.isfile(lp) and os.path.isfile(jp):
            pairs.append((fi, lp, jp))
    if max_files > 0:
        pairs = pairs[:max_files]
    if not pairs:
        raise FileNotFoundError(f'No locs_XXX.npz + .json pairs found in {locs_dir}')

    offs_p = torch.arange(-h, h + 1, device=dev, dtype=torch.long)
    oy_p, ox_p = torch.meshgrid(offs_p, offs_p, indexing='ij')  # [P, P]

    t0 = time.time()
    n_emit_used = 0
    for idx_f, (fi, lp, jp) in enumerate(pairs):
        half = idx_f & 1
        meta = json.load(open(jp))
        patf = meta.get('pattern')
        if patf is None:
            continue
        D = np.load(lp)
        w_all = D['w'].astype(np.int64)
        cx_all = D['cx'].astype(np.int64)
        cy_all = D['cy'].astype(np.int64)

        # Clean isolated on-through emitters for gain / PTC
        chi2_dof = D['chi2'] / np.maximum(D['dof'], 1.0)
        clean = (D['good'].astype(bool) & (~D['kin'].astype(bool)) & (chi2_dof < chi2_max)
                 & (D['nn'] > nn_min) & (D['N'] >= min_photons))
        clean_idx = np.nonzero(clean)[0]
        w_cl = w_all[clean_idx]

        fr = S.front(c, fi, dev)
        rd = S.reader(c, S.movie_file(c, fi))
        nfr = (rd.n // T) * T
        plan = [(a0_f, min(a0_f + st.chunk, nfr)) for a0_f in range(0, nfr, st.chunk)]
        pf = Prefetch(rd, plan)
        try:
            for a0_f, a1_f in plan:
                raw_np = pf.read(a0_f, a1_f)  # [N_chunk, C, H, W] uint16
                raw_t = torch.as_tensor(raw_np, device=dev, dtype=torch.float32)
                w0_c, w1_c = a0_f // T, a1_f // T

                # 1. Emitter-free background update
                sel_all = (w_all >= w0_c) & (w_all < w1_c)
                em_mask = _build_emitter_mask(
                    L.C, L.H, L.W, a1_f - a0_f,
                    torch.as_tensor(w_all[sel_all] - w0_c, device=dev),
                    torch.as_tensor(cx_all[sel_all], device=dev),
                    torch.as_tensor(cy_all[sel_all], device=dev),
                    fr, T=T, mask_r=mask_r, dev=dev,
                )
                accum.update_background(raw_t, em_mask, half=half)

                # 2. Clean emitter patches -> mean-PRNU + binned PTC update
                if bg_only:
                    continue
                sel_cl = (w_cl >= w0_c) & (w_cl < w1_c)
                if not bool(sel_cl.any()):
                    continue
                ci_sub = clean_idx[sel_cl]
                n_emit_used += len(ci_sub)
                w_loc = torch.as_tensor(w_all[ci_sub] - w0_c, device=dev, dtype=torch.long)
                x_t = torch.as_tensor(D['x'][ci_sub], device=dev, dtype=torch.float32)
                y_t = torch.as_tensor(D['y'][ci_sub], device=dev, dtype=torch.float32)
                cx_t = torch.as_tensor(cx_all[ci_sub], device=dev, dtype=torch.long)
                cy_t = torch.as_tensor(cy_all[ci_sub], device=dev, dtype=torch.long)
                z_t = torch.as_tensor(D['z'][ci_sub], device=dev, dtype=torch.float32)
                phi_t = torch.as_tensor(D['Phi0'][ci_sub], device=dev, dtype=torch.float32)
                N_t = torch.as_tensor(D['N'][ci_sub], device=dev, dtype=torch.float32)
                bg_t = torch.as_tensor(D['bg'][ci_sub], device=dev, dtype=torch.float32)

                sig_e, bg_4, ix_c, iy_c = _render_fourpi_patches(
                    luts, st.coh, delta, patf, x_t, y_t, cx_t, cy_t, z_t, phi_t, N_t, bg_t, fr, P, dev
                )
                # Gather raw ADU patches [m, T, C, P, P] vectorized on GPU
                m_sub = len(ci_sub)
                t_idx = (w_loc[:, None] * T + torch.arange(T, device=dev)[None])[:, :, None, None, None]  # [m, T, 1, 1, 1]
                c_idx = torch.arange(L.C, device=dev)[None, None, :, None, None]                         # [1, 1, C, 1, 1]
                py_idx = (iy_c[:, None, :, None, None] + oy_p[None, None, None]).clamp(0, L.H - 1)       # [m, 1, C, P, P]
                px_idx = (ix_c[:, None, :, None, None] + ox_p[None, None, None]).clamp(0, L.W - 1)       # [m, 1, C, P, P]
                # Mask out border pixels that got clamped
                in_bounds = ((iy_c[:, None, :, None, None] + oy_p[None, None, None] >= 0)
                             & (iy_c[:, None, :, None, None] + oy_p[None, None, None] < L.H)
                             & (ix_c[:, None, :, None, None] + ox_p[None, None, None] >= 0)
                             & (ix_c[:, None, :, None, None] + ox_p[None, None, None] < L.W))
                y_patch = raw_t[t_idx, c_idx, py_idx, px_idx]  # [m, T, C, P, P]
                sig_e = torch.where(in_bounds, sig_e, torch.zeros_like(sig_e))
                accum.update_patches(
                    y_patch, sig_e, bg_4,
                    c_idx.expand(m_sub, T, L.C, P, P),
                    py_idx.expand(m_sub, T, L.C, P, P),
                    px_idx.expand(m_sub, T, L.C, P, P),
                    half=half,
                )
        finally:
            pf.close()
            if hasattr(rd, 'close'):
                rd.close()
        if (idx_f + 1) % 5 == 0 or idx_f == len(pairs) - 1:
            print(f'[insitu_scmos] {idx_f + 1}/{len(pairs)} files ({n_emit_used:,} clean emitters), {time.time() - t0:.1f}s', flush=True)

    res = fit_scmos_maps(accum, tau_col=tau_col, tau_pix=tau_pix, ptc_weight=ptc_weight)
    res['diagnostics']['n_files'] = len(pairs)
    res['diagnostics']['n_clean_emitters'] = int(n_emit_used)
    res['diagnostics']['elapsed_s'] = float(time.time() - t0)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_d = {k: v for k, v in res.items() if k != 'diagnostics'}
    np.savez_compressed(out_path, **save_d)
    json_path = os.path.splitext(out_path)[0] + '.json'
    with open(json_path, 'w') as f:
        json.dump(res['diagnostics'], f, indent=2)
    print(json.dumps(res['diagnostics'], indent=2), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description='In-situ per-pixel sCMOS calibration from 4Pi movie + solved locs')
    ap.add_argument('--config', required=True)
    ap.add_argument('--locs_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_files', type=int, default=0)
    ap.add_argument('--chi2_max', type=float, default=1.35)
    ap.add_argument('--nn_min', type=float, default=6.0)
    ap.add_argument('--min_photons', type=float, default=1000.0)
    ap.add_argument('--tau_col', type=float, default=0.05)
    ap.add_argument('--tau_pix', type=float, default=0.02)
    ap.add_argument('--ptc_weight', type=float, default=1.0)
    ap.add_argument('--bg_only', action='store_true', help='Skip PSF patch gain fit; estimate offset + read noise only (fast)')
    ap.add_argument('--dev', default='cuda')
    a = ap.parse_args(argv)
    calibrate_fourpi_scmos(
        a.config, a.locs_dir, a.out, max_files=a.max_files,
        chi2_max=a.chi2_max, nn_min=a.nn_min, min_photons=a.min_photons,
        tau_col=a.tau_col, tau_pix=a.tau_pix, ptc_weight=a.ptc_weight,
        bg_only=a.bg_only, dev=a.dev,
    )


if __name__ == '__main__':
    main()
