"""Self-supervised 12-frame real-data refinement of WLS-based 4Pi intensity networks (FourPiIntensityUNet_WLS / FourPiResidWLSNet).

Exploits emitters in real 4Pi NPC movies that remain ON across 4 consecutive T-frame SIM cycles (C0, C1, C2, C3):
  - Cycles A = C1 and B = C2 are strictly interior (no blinking on/off edges) and have ZERO overlapping frames,
    so both frozen 4Pi DetectorNet and FourPiIntensityUNet_WLS see independent shot/read noise and independent
    neighbor blinking on the exact same physical 3D molecule.
  - A fast, exact 1-step Implicit Function Theorem (IFT) differentiable 3D 4Pi-SIMFLUX solver (`diff_fourpi_xyz`)
    maps (Y, Lb) -> (x, y, z, cov_xyz) for cycle A and cycle B separately, matching FourPiSolve bit-for-bit in
    the forward pass while backpropagating exact implicit gradients to both Y and Lb without unrolling the LUT.
  - Collapse-proof loss:
      1. 3D Cross-cycle Gaussian marginal NLL in physical nm^2:
           0.5 * Huber((r_A - r_B)^T (S_A + S_B)^{-1} (r_A - r_B)) + 0.5 * log|S_A + S_B|
         Directly optimizes real 3D DAFL precision (dx, dy, dz) and calibration (zstd_x, zstd_y, zstd_z -> 1.0).
      2. Opposite-cycle frozen-detector unbiasedness + 8-bin SIM-phase & 8-bin 4Pi axial-phase unbiasedness.
      3. 1:1 mixed simulated Sim4Pi anchor batches with robust clipped SIM-frame and 4Pi-channel contrast slopes.
"""
import argparse
import functools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from simcode.detector import prefetch
from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector.sim4pi import Sim4Pi
from simcode.detector.train import torch_backend
from simcode.intensity_solve import fourpi as J4
from simcode.intensity_solve import templates as PI
from simcode.intensity_solve.fourpi_emitter_net import load_fourpi_intensity_net, save_fourpi_intensity_net
from simcode.intensity_solve.train_fourpi_emitter import prepare_4pi, prefetch_source, _target_photons
from simcode.intensity_solve.train_loop import ols_slope as _ols_slope


# ------------------------------------------------------------------------------------------------ differentiable 3D 4Pi IFT solve
def diff_fourpi_xyz(sv, Y, Lb, W, Wsum, dxy_p, z_p, ls_p, sb, Phi0, doff, m, psi, k2=None, th0=None, n_iters=6):
    """Exact 1-step Implicit Function Theorem (IFT) differentiable 3D 4Pi-SIMFLUX solver (mode='on').

    Runs `n_iters` LM steps under no_grad using exact FourPiSolve.model(mode='on') to reach the converged
    optimum th* = [dx, dy, z, F, b0, b1, b2, b3], then applies one differentiable GN/IFT step at th* so:
      - Forward value == exact converged FourPiSolve optimum th*
      - Backward gradients d(th*)/dY and d(th*)/dLb == exact IFT gradients
      - cov_xyz [n, 3, 3] == exact [H(Lb)^{-1}]_{0:3, 0:3}, differentiable w.r.t. Lb.
    """
    n, T, C, K = Y.shape
    dev = Y.device
    if n == 0:
        return Y.new_zeros(0, 3), Y.new_zeros(0, 3, 3), Y.new_zeros(0), Y.new_zeros(0, 8)

    old_k2 = getattr(sv, 'k2', None)
    old_ctx = getattr(sv, '_ctx', None)
    if k2 is not None:
        sv.k2 = k2
    sv._ctx = dict(p0=None, W=W, Wsum=Wsum)

    sp = torch.exp(ls_p.detach().float()).clamp(min=1e-4)
    mu_p = torch.stack([dxy_p[:, 0], dxy_p[:, 1], z_p], 1).detach().float()
    sb_f = sb.detach().float().clamp(min=1e-3)
    z_lo, z_hi = sv.zr
    P_dim = 8  # x, y, z, F, b0, b1, b2, b3
    eyeP = torch.eye(P_dim, device=dev, dtype=torch.float32)[None]

    # Pre-construct constant prior Jacobian [n, 7, 8]
    Jp = torch.zeros(n, 7, P_dim, device=dev, dtype=torch.float32)
    for i in range(3):
        Jp[:, i, i] = 1.0 / sp[:, i]
    for c in range(4):
        Jp[:, 3 + c, 4 + c] = 1.0 / sb_f[:, c]

    # Stabilize Lb diagonal slightly for safe solve_triangular
    ar = torch.arange(K, device=dev)
    d_min = Lb.diagonal(dim1=-2, dim2=-1).abs().clamp(min=1e-4)
    Lb_s = Lb.clone()
    Lb_s[..., ar, ar] = d_min

    # 1. Converge to exact optimum th_star without grad
    with torch.no_grad():
        Yd = Y.detach().float()
        Lbd = Lb_s.detach().float()
        if th0 is not None:
            th = th0.detach().float().clone()
            if th.shape[1] == 4:
                th = torch.cat([th, torch.zeros(n, 4, device=dev)], 1)
            th[:, 2] = th[:, 2].clamp(z_lo + 1e-3, z_hi - 1e-3)
            th[:, 3] = th[:, 3].clamp(min=5.0)
        else:
            Fi = Yd[..., 0].clamp(min=0).sum(2)
            th = torch.cat([
                mu_p[:, :2],
                mu_p[:, 2:3].clamp(z_lo + 0.02, z_hi - 0.02),
                (Fi.mean(1, keepdim=True) / 0.85).clamp(min=5.0),
                torch.zeros(n, 4, device=dev),
            ], 1)

        def _resid_ng(th_):
            pred_, J_ = sv.model(th_, 'on', Phi0, doff, m, psi, fit_phi=False)
            ru_ = torch.linalg.solve_triangular(Lbd, (Yd - pred_)[..., None], upper=False)[..., 0].reshape(n, -1)
            Ju_ = torch.linalg.solve_triangular(Lbd, J_, upper=False).reshape(n, -1, P_dim)
            rp_ = torch.cat([(mu_p - th_[:, :3]) / sp, -th_[:, 4:] / sb_f], 1)
            return torch.cat([ru_, rp_], 1), torch.cat([Ju_, Jp], 1)

        lam = torch.full((n,), 1e-2, device=dev)
        r_ng, J_ng = _resid_ng(th)
        obj = (r_ng ** 2).sum(1)
        for _ in range(n_iters):
            g_ng = torch.einsum('nmp,nm->np', J_ng, r_ng)
            H_ng = torch.einsum('nmp,nmq->npq', J_ng, J_ng)
            Hd = H_ng + lam[:, None, None] * (torch.diagonal(H_ng, dim1=1, dim2=2)[:, :, None] * eyeP + 1e-6 * eyeP)
            st = torch.linalg.solve(Hd, g_ng[..., None])[..., 0]
            st = torch.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)
            tn = th + st
            tn[:, :2] = tn[:, :2].clamp(-3.0, 3.0)
            tn[:, 2] = tn[:, 2].clamp(z_lo, z_hi)
            tn[:, 3] = tn[:, 3].clamp(min=1.0)
            rn, Jn = _resid_ng(tn)
            on = (rn ** 2).sum(1)
            ok = on < obj
            th = torch.where(ok[:, None], tn, th)
            r_ng = torch.where(ok[:, None], rn, r_ng)
            J_ng = torch.where(ok[:, None, None], Jn, J_ng)
            obj = torch.where(ok, on, obj)
            lam = torch.where(ok, lam * 0.3, lam * 5.0).clamp(1e-6, 1e6)

        pred0, J0 = sv.model(th, 'on', Phi0, doff, m, psi, fit_phi=False)

    # Restore sv state
    sv.k2 = old_k2
    sv._ctx = old_ctx

    # 2. Exact 1-step IFT differentiable linear solve at converged th
    r_raw = Y.float() - pred0.detach()
    ru = torch.linalg.solve_triangular(Lb_s, r_raw[..., None], upper=False)[..., 0].reshape(n, -1)
    Ju = torch.linalg.solve_triangular(Lb_s, J0.detach(), upper=False).reshape(n, -1, P_dim)
    rp = torch.cat([(mu_p - th[:, :3]) / sp, -th[:, 4:] / sb_f], 1)
    r_tot = torch.cat([ru, rp], 1)
    J_tot = torch.cat([Ju, Jp], 1)

    H = torch.einsum('nmp,nmq->npq', J_tot, J_tot)
    # Per-parameter relative diagonal jitter (H_zz ~ 1e7 vs H_FF ~ 1e-2 -> never average across parameters!)
    diag_reg = 1e-6 * torch.diag_embed(H.diagonal(dim1=1, dim2=2).clamp(min=1e-6))
    H_reg = H + diag_reg
    g = torch.einsum('nmp,nm->np', J_tot, r_tot)
    # Exact IFT: detach H_reg in the step solve so g~=0 doesn't inject noisy dH^{-1} g; keep H_reg live for cov!
    step_ift = torch.linalg.solve(H_reg.detach(), g[..., None])[..., 0]
    step_ift = torch.nan_to_num(step_ift, nan=0.0, posinf=0.0, neginf=0.0)
    th_diff = th + step_ift
    cov_all = torch.linalg.inv(H_reg)
    cov_xyz = 0.5 * (cov_all[:, :3, :3] + cov_all[:, :3, :3].transpose(1, 2))
    chi2 = ru.square().sum(1)
    return th_diff[:, :3], cov_xyz, chi2, th_diff


# ------------------------------------------------------------------------------------------------ collapse-proof 3D cross-cycle loss
def _robust_sd(x):
    return float(torch.median(x.abs()).item() / 0.67448975) if len(x) else float('nan')


def cross_cycle_loss_4pi(
    rA, covA, rB, covB, r0A, r0B, cxA, cyA, cxB, cyB,
    psiA=None, k2=None, px_nm=128.0, z_period_um=0.257,
    huber_q=20.0, w_det=0.05, w_phase=2.0,
):
    """Collapse-proof 3D 12-frame cross-cycle loss on interior persistent 4Pi emitters.

    rA, rB [n, 3]: local (dx_px, dy_px, z_um) from diff_fourpi_xyz.
    covA, covB [n, 3, 3]: covariance in (px, px, um)^2.
    r0A, r0B [n, 3]: frozen DetectorNet local (dxy_px, z_um).
    """
    n = len(rA)
    if n == 0:
        z = rA.sum() * 0.0
        return z, dict(nll=0.0, dx_nm=float('nan'), dy_nm=float('nan'), dz_nm=float('nan'),
                       zstd_x=float('nan'), zstd_y=float('nan'), zstd_z=float('nan'))

    dev = rA.device
    sc = torch.tensor([px_nm, px_nm, 1000.0], device=dev, dtype=torch.float32)
    offA = torch.stack([cxA.float(), cyA.float(), torch.zeros_like(cxA, dtype=torch.float32)], 1)
    offB = torch.stack([cxB.float(), cyB.float(), torch.zeros_like(cxB, dtype=torch.float32)], 1)
    gA = (offA + rA) * sc                                                  # global [n, 3] in nm
    gB = (offB + rB) * sc
    g0A = (offA + r0A.detach()) * sc
    g0B = (offB + r0B.detach()) * sc

    S_sc = sc[:, None] * sc[None, :]                                       # [3, 3] nm^2 scale
    SA = covA * S_sc[None]
    SB = covB * S_sc[None]
    eye3 = torch.eye(3, device=dev, dtype=torch.float32)[None]
    S = SA + SB + 1e-2 * eye3                                              # floor 0.1 nm SD

    Ls, info = torch.linalg.cholesky_ex(S)
    if bool((info > 0).any()):
        S = S + 1.0 * eye3
        Ls, _ = torch.linalg.cholesky_ex(S)

    d = gA - gB                                                            # [n, 3] nm
    z3 = torch.linalg.solve_triangular(Ls, d[..., None], upper=False)[..., 0]
    q = z3.square().sum(1)                                                 # 3-dof Mahalanobis^2
    logdet = 2.0 * torch.log(Ls.diagonal(dim1=1, dim2=2).clamp(min=1e-6)).sum(1)
    hq = float(huber_q)
    q_rob = torch.where(q <= hq, q, hq + 2.0 * torch.sqrt(hq * q) - 2.0 * hq)
    nll = 0.5 * (q_rob + logdet).mean()

    # Opposite-cycle independent frozen DetectorNet unbiasedness anchor (in normalized units: 25 nm xy, 60 nm z)
    norm_det = torch.tensor([25.0, 25.0, 60.0], device=dev, dtype=torch.float32)
    det_loss = 0.5 * (((gA - g0B) / norm_det).square().mean() + ((gB - g0A) / norm_det).square().mean())

    # Phase-binned unbiasedness: 8-bin 4Pi axial phase (2pi z / z_period) + 8-bin SIM lateral phase (if provided)
    res_g = 0.5 * ((gA - g0A) + (gB - g0B))                                # [n, 3] nm
    z_ph = (2.0 * math.pi * (0.5 * (r0A[:, 2] + r0B[:, 2]).detach()) / float(z_period_um)) % (2.0 * math.pi)
    z_bins = (z_ph / (2.0 * math.pi) * 8.0).long().clamp(0, 7)
    ph_pen = rA.new_zeros(())
    for bi in range(8):
        m = z_bins == bi
        if int(m.sum()) >= 6:
            ph_pen = ph_pen + (res_g[m, 2].mean() / 15.0).square()
    ph_pen = ph_pen / 8.0

    if psiA is not None and k2 is not None:
        k0 = k2[0]
        sim_ph = (k0[0] * r0A[:, 0].detach() + k0[1] * r0A[:, 1].detach() - psiA[:, 0].detach()) % (2.0 * math.pi)
        s_bins = (sim_ph / (2.0 * math.pi) * 8.0).long().clamp(0, 7)
        s_pen = rA.new_zeros(())
        for bi in range(8):
            m = s_bins == bi
            if int(m.sum()) >= 6:
                s_pen = s_pen + (res_g[m, 0].mean() / 12.0).square() + (res_g[m, 1].mean() / 12.0).square()
        ph_pen = ph_pen + s_pen / 8.0

    with torch.no_grad():
        inv_s2 = 1.0 / math.sqrt(2.0)
        dx_nm = _robust_sd(d[:, 0]) * inv_s2
        dy_nm = _robust_sd(d[:, 1]) * inv_s2
        dz_nm = _robust_sd(d[:, 2]) * inv_s2
        sdiag = S.diagonal(dim1=1, dim2=2).clamp(min=1e-4).sqrt()
        zx = _robust_sd(d[:, 0] / sdiag[:, 0])
        zy = _robust_sd(d[:, 1] / sdiag[:, 1])
        zz = _robust_sd(d[:, 2] / sdiag[:, 2])

    total = nll + float(w_det) * det_loss + float(w_phase) * ph_pen
    return total, dict(nll=float(nll.detach()), dx_nm=dx_nm, dy_nm=dy_nm, dz_nm=dz_nm,
                       zstd_x=zx, zstd_y=zy, zstd_z=zz)


# ------------------------------------------------------------------------------------------------ robust Sim4Pi anchor loss
def fourpi_sim_anchor_loss(ro, o_wls, v, w_slope=5.0):
    """Supervised Sim4Pi anchor loss with robust clipped channel contrast slope (no crowded-pair spikes)."""
    ie = v['ie']
    if len(ie) < 2:
        return ro['Y'].sum() * 0.0, dict(nll=0.0, sim_sl=1.0, ch_sl=1.0, zstd=1.0)
    Y = ro['Y'][ie]
    Lb = ro['Lb'][ie]
    W = o_wls['W'][ie]
    Bt = o_wls['Bt'][ie]
    Ystar = J4.project(W, v['mu_star'])
    T, C, K = Y.shape[1:]
    nll, z = J4.block_nll(Y - Ystar, Lb)
    loss_nll = (nll / (T * C * K)).mean()

    nh = _target_photons(Y, Bt)
    ns = _target_photons(Ystar, Bt).detach()
    wt = ns.sum((1, 2))
    we = nh.sum((1, 2))
    ok = (wt > 250.0) & (we > 0.3 * wt) & (we < 3.0 * wt)
    sim_sl = Y.new_tensor(1.0)
    ch_sl = Y.new_tensor(1.0)
    loss_sl = Y.new_zeros(())
    if ok.sum() > 8:
        fe_t = (nh[ok].sum(2) / we[ok, None].clamp(min=1e-6)).clamp(-0.5, 1.5)
        ft_t = (ns[ok].sum(2) / wt[ok, None].clamp(min=1e-6)).clamp(-0.5, 1.5)
        sim_sl = _ols_slope(fe_t.reshape(-1), ft_t.reshape(-1))
        den = ns[ok].sum(2, keepdim=True).clamp(min=20.0)
        ce = ((nh[ok] - nh[ok].mean(2, keepdim=True)) / den).clamp(-1.5, 1.5)
        ct = ((ns[ok] - ns[ok].mean(2, keepdim=True)) / den).clamp(-1.5, 1.5)
        tok = (ns[ok].sum(2) > 0.10 * wt[ok, None])[..., None].expand_as(ct)
        if tok.sum() > 16:
            ch_sl = _ols_slope(ce[tok], ct[tok])
        if w_slope > 0.0:
            loss_sl = 0.5 * ((sim_sl - 1.0).square() + (ch_sl - 1.0).square())
    return loss_nll + w_slope * loss_sl, dict(
        nll=float(loss_nll.detach()),
        sim_sl=float(sim_sl.detach()),
        ch_sl=float(ch_sl.detach()),
        zstd=float(z.detach().std()),
    )


# ------------------------------------------------------------------------------------------------ real 4Pi pair extraction
def _find_4cycle_pairs(locs_npz, max_dxy=0.45, max_dz=0.08, min_N=600.0, max_win=250):
    """Find strictly interior persistent 4-cycle pairs (C0, C1=A, C2=B, C3) from a solved locs_XXX.npz.

    Returns list of (wA, ia_arr, ib_arr) grouped by window wA, subsampled evenly to at most max_win windows.
    """
    from scipy.spatial import cKDTree
    d = np.load(locs_npz)
    w = d['w'].astype(np.int64)
    x = d['x'].astype(np.float64)
    y = d['y'].astype(np.float64)
    z = d['z'].astype(np.float64)
    N = d['N'].astype(np.float64)
    good = d['good'].astype(bool)
    kin = d['kin'].astype(bool)
    order = np.argsort(w, kind='mergesort')
    ws = w[order]
    uniq_w, idx_start, counts = np.unique(ws, return_index=True, return_counts=True)
    by_w = {int(uw): order[s:s + c] for uw, s, c in zip(uniq_w, idx_start, counts)}

    cand_ws = [uw for uw in uniq_w if (uw - 1) in by_w and (uw + 1) in by_w and (uw + 2) in by_w]
    if len(cand_ws) > max_win:
        sel_idx = np.linspace(0, len(cand_ws) - 1, max_win, dtype=int)
        cand_ws = [cand_ws[i] for i in sel_idx]

    win_pairs = []
    for wA in cand_ws:
        i0, i1, i2, i3 = by_w[wA - 1], by_w[wA], by_w[wA + 1], by_w[wA + 2]
        # Keep good non-kinetic molecules in A=C1 and B=C2
        g1 = i1[good[i1] & ~kin[i1] & (N[i1] >= min_N)]
        g2 = i2[good[i2] & ~kin[i2] & (N[i2] >= min_N)]
        if len(g1) < 2 or len(g2) < 2:
            continue
        p1 = np.stack([x[g1], y[g1]], 1)
        p2 = np.stack([x[g2], y[g2]], 1)
        dist, j2 = cKDTree(p2).query(p1, distance_upper_bound=max_dxy)
        ok = np.isfinite(dist)
        if not ok.any():
            continue
        a_idx = g1[ok]
        b_idx = g2[j2[ok]]
        # Mutual uniqueness on b_idx + consistent z (same 4Pi fringe!) & brightness
        _, first = np.unique(b_idx, return_index=True)
        a_idx, b_idx = a_idx[first], b_idx[first]
        dz_ok = np.abs(z[a_idx] - z[b_idx]) <= max_dz
        nrat = N[a_idx] / np.maximum(N[b_idx], 1.0)
        n_ok = (nrat > 0.65) & (nrat < 1.55)
        keep = dz_ok & n_ok
        a_idx, b_idx = a_idx[keep], b_idx[keep]
        if len(a_idx) == 0:
            continue
        # Verify presence in C0 (before A) and C3 (after B) so A and B are strictly interior ON
        d0, _ = cKDTree(np.stack([x[i0], y[i0]], 1)).query(np.stack([x[a_idx], y[a_idx]], 1), distance_upper_bound=max_dxy * 1.3)
        d3, _ = cKDTree(np.stack([x[i3], y[i3]], 1)).query(np.stack([x[b_idx], y[b_idx]], 1), distance_upper_bound=max_dxy * 1.3)
        interior = np.isfinite(d0) & np.isfinite(d3)
        a_idx, b_idx = a_idx[interior], b_idx[interior]
        if len(a_idx) >= 2:
            win_pairs.append((int(wA), a_idx, b_idx))
    return d, win_pairs


@torch.no_grad()
def extract_fourpi_real_pairs(
    cfg_path, process_dir, files, ctx, max_win_per_file=150, max_pairs_per_file=5000,
    min_N=600.0, dev='cuda',
):
    """Extract CPU-cached real 4Pi persistent pairs (A=C1, B=C2) from solved 4Pi NPC files."""
    from simcode.pipeline import acquisition_config as AC
    from simcode.processing import fourpi as P4, fourpi_pattern_phase as PP

    c = AC.load_all(cfg_path)[0]
    S = P4.setup_of(c)
    a = P4.settings(c)
    A, J, calib, stacked = ctx['A'], ctx['J'], ctx['calib'], ctx['stacked']
    T = int(a.window)
    P = int(a.patch)
    h = P // 2
    p_nb = float(getattr(a, 'p_nb', 0.3))
    sb_val = float(a.sb)

    file_groups = []
    tot_pairs = 0
    for fi in files:
        npz_path = Path(process_dir) / f'locs_{fi:03d}.npz'
        js_path = Path(process_dir) / f'locs_{fi:03d}.json'
        if not npz_path.exists() or not js_path.exists():
            print(f'[extract] skipping file {fi:03d} (missing npz/json)', flush=True)
            continue
        summ = json.loads(js_path.read_text())
        pat = summ['pattern']
        k2 = tuple(tuple(pat[f'angle{ai}']['k']) for ai in range(2))
        d_npz, win_pairs = _find_4cycle_pairs(npz_path, min_N=min_N, max_win=max_win_per_file)
        if not win_pairs:
            continue

        rd = S.reader(c, S.movie_file(c, fi))
        fr = S.front(c, fi, dev)
        grids = fr.native_grids()
        XLIM, H, W, C = fr.xlim, fr.H, fr.W, fr.C

        # Accumulate paired per-emitter tensors for this file (same k2!)
        acc = {side: {k: [] for k in (
            'Y0', 'L0', 'W', 'Wsum', 'Bt', 'y', 'mu1', 'own', 'bt',
            'dxy', 'z', 'ls', 'cx', 'cy', 'doff', 'Phi0', 'm', 'psi', 'th0', 'N_ref'
        )} for side in ('A', 'B')}
        n_file = 0

        # Process windows in small batches of 2 pairs (4 windows -> fast field solve)
        for wA, a_idx, b_idx in win_pairs:
            if n_file >= max_pairs_per_file:
                break
            f0 = wA * T
            raw = rd.read(f0, f0 + 2 * T)
            E = fr.to_e(raw).reshape(2, T, C, H, W)
            X = E.reshape(2 * T, C, H, W)
            Rf = fr.registered_stack(X).reshape(2, T * C, H, W) if stacked else fr.registered_sum(X).reshape(2, T, H, W)
            out = A(Rf)
            r = PI.calibrated_rows(out, A, p_nb, calib)
            if not len(r['p']):
                continue
            b = r['b'].long()
            x, y = r['x'].float(), r['y'].float()
            cx = torch.round(x).long().clamp(0, W - 1)
            cy = torch.round(y).long().clamp(0, H - 1)
            _, ctr, doff = fr.native_centres(cy, cx)
            det = dict(
                b=b, x=x, y=y, dxy=torch.stack([x - cx.float(), y - cy.float()], 1),
                z=r['z'].float(), ctr=ctr.long(), doff=doff,
                p=r['p'].float(), N=r['N'].float(), sx=r['sx'].float(), sy=r['sy'].float(), sz=r['sz'].float(),
            )
            b0 = J4.bg_start(A, out, grids[None].expand(2, -1, -1, -1, -1), E, stacked, mode='auto')
            o = J(E, b0, det)
            valid = o['patches']['valid'].reshape(len(b), -1).all(1)
            in_bounds = (det['p'] >= a.p_min) & (cx >= XLIM[0]) & (cx < XLIM[1]) & (cy >= h + 1) & (cy < H - h - 1) & valid

            # Match detected rows in b==0 (A) and b==1 (B) to the persistent pairs (a_idx, b_idx) from locs_npz
            b_np = b.cpu().numpy()
            x_np = x.cpu().numpy()
            y_np = y.cpu().numpy()
            ok_np = in_bounds.cpu().numpy()
            idx_detA = np.nonzero((b_np == 0) & ok_np)[0]
            idx_detB = np.nonzero((b_np == 1) & ok_np)[0]
            if len(idx_detA) == 0 or len(idx_detB) == 0:
                continue

            from scipy.spatial import cKDTree
            xpA, ypA = d_npz['xprior'][a_idx], d_npz['yprior'][a_idx]
            xpB, ypB = d_npz['xprior'][b_idx], d_npz['yprior'][b_idx]
            dA, mA = cKDTree(np.stack([x_np[idx_detA], y_np[idx_detA]], 1)).query(np.stack([xpA, ypA], 1), distance_upper_bound=0.15)
            dB, mB = cKDTree(np.stack([x_np[idx_detB], y_np[idx_detB]], 1)).query(np.stack([xpB, ypB], 1), distance_upper_bound=0.15)
            both = np.isfinite(dA) & np.isfinite(dB)
            if not both.any():
                continue
            ia_det = torch.as_tensor(idx_detA[mA[both]], device=dev, dtype=torch.long)
            ib_det = torch.as_tensor(idx_detB[mB[both]], device=dev, dtype=torch.long)
            a_sel = a_idx[both]
            b_sel = b_idx[both]

            sig_all = torch.stack([det['sx'], det['sy'], det['sz']], 1).clamp(min=1e-6).log()
            for side, idet, isel in (('A', ia_det, a_sel), ('B', ib_det, b_sel)):
                cx_s = cx[idet].cpu().numpy()
                cy_s = cy[idet].cpu().numpy()
                psi_s, m_s, _ = PP.pattern_psi(pat, cx_s.astype(np.float64), cy_s.astype(np.float64), 'cpu')
                # Initial converged 4Pi solution from locs_npz in local crop coordinates
                dx_sol = d_npz['x'][isel] - cx_s
                dy_sol = d_npz['y'][isel] - cy_s
                z_sol = d_npz['z'][isel]
                F_sol = np.maximum(d_npz['N'][isel] / float(T), 5.0)
                th0_s = np.stack([dx_sol, dy_sol, z_sol, F_sol], 1).astype(np.float32)

                s = acc[side]
                s['Y0'].append(o['Y'][idet].float().cpu())
                s['L0'].append(o['L0'][idet].float().cpu())
                s['W'].append(o['W'][idet].half().cpu())
                s['Wsum'].append(o['Wsum'][idet].float().cpu())
                s['Bt'].append(o['Bt'][idet].half().cpu())
                s['y'].append(o['patches']['y'][idet].half().cpu())
                s['mu1'].append(o['mu1'][idet].half().cpu())
                s['own'].append(o['own'][idet].half().cpu())
                s['bt'].append(o['bt'][idet].half().cpu())
                s['dxy'].append(det['dxy'][idet].float().cpu())
                s['z'].append(det['z'][idet].float().cpu())
                s['ls'].append(sig_all[idet].float().cpu())
                s['cx'].append(cx[idet].cpu())
                s['cy'].append(cy[idet].cpu())
                s['doff'].append(doff[idet].float().cpu())
                s['Phi0'].append(torch.as_tensor(d_npz['Phi0'][isel], dtype=torch.float32))
                s['m'].append(m_s.float())
                s['psi'].append(psi_s.float())
                s['th0'].append(torch.as_tensor(th0_s, dtype=torch.float32))
                s['N_ref'].append(torch.as_tensor(d_npz['N'][isel], dtype=torch.float32))
            n_file += len(a_sel)

        del rd
        if n_file > 0:
            fg = dict(
                file_index=fi, k2=k2, sb_val=sb_val, n=n_file,
                A={k: torch.cat(v, 0) for k, v in acc['A'].items()},
                B={k: torch.cat(v, 0) for k, v in acc['B'].items()},
            )
            file_groups.append(fg)
            tot_pairs += n_file
            print(f'[extract] file {fi:03d}: {n_file} interior 4-cycle pairs (total {tot_pairs})', flush=True)
    return file_groups


def _slice_side(side_dict, idx, dev):
    g = lambda k: side_dict[k][idx].to(dev, non_blocking=True)
    o = dict(
        Y=g('Y0').float(), L0=g('L0').float(), Lb=g('L0').float(),
        W=g('W').float(), Wsum=g('Wsum').float(), Bt=g('Bt').float(),
        mu1=g('mu1').float(), own=g('own').float(), bt=g('bt').float(),
        patches=dict(y=g('y').float()),
    )
    det = dict(dxy=g('dxy').float(), z=g('z').float(), ls=g('ls').float())
    aux = dict(
        cx=g('cx'), cy=g('cy'), doff=g('doff').float(), Phi0=g('Phi0').float(),
        m=g('m').float(), psi=g('psi').float(), th0=g('th0').float(), N_ref=g('N_ref').float(),
    )
    return o, det, aux


def _run_real_batch(net, sv, fg, idx, dev, px_nm=128.0, z_period_um=0.257, huber_q=20.0, w_det=0.05, w_phase=2.0, n_iters=6):
    oA, detA, auxA = _slice_side(fg['A'], idx, dev)
    oB, detB, auxB = _slice_side(fg['B'], idx, dev)
    sb = torch.full((len(idx), 4), fg['sb_val'], device=dev, dtype=torch.float32)

    roA = net(oA, detA)
    roB = net(oB, detB)

    rA, covA, chi2A, _ = diff_fourpi_xyz(
        sv, roA['Y'], roA['Lb'], oA['W'], oA['Wsum'], detA['dxy'], detA['z'], detA['ls'],
        sb, auxA['Phi0'], auxA['doff'], auxA['m'], auxA['psi'], k2=fg['k2'], th0=auxA['th0'], n_iters=n_iters,
    )
    rB, covB, chi2B, _ = diff_fourpi_xyz(
        sv, roB['Y'], roB['Lb'], oB['W'], oB['Wsum'], detB['dxy'], detB['z'], detB['ls'],
        sb, auxB['Phi0'], auxB['doff'], auxB['m'], auxB['psi'], k2=fg['k2'], th0=auxB['th0'], n_iters=n_iters,
    )
    r0A = torch.cat([detA['dxy'], detA['z'][:, None]], 1)
    r0B = torch.cat([detB['dxy'], detB['z'][:, None]], 1)
    loss, info = cross_cycle_loss_4pi(
        rA, covA, rB, covB, r0A, r0B, auxA['cx'], auxA['cy'], auxB['cx'], auxB['cy'],
        psiA=auxA['psi'], k2=fg['k2'], px_nm=px_nm, z_period_um=z_period_um,
        huber_q=huber_q, w_det=w_det, w_phase=w_phase,
    )
    info['N_ref'] = 0.5 * (auxA['N_ref'] + auxB['N_ref'])
    info['d_nm'] = (
        (torch.stack([auxA['cx'].float(), auxA['cy'].float(), torch.zeros_like(auxA['cx'], dtype=torch.float32)], 1) + rA.detach())
        - (torch.stack([auxB['cx'].float(), auxB['cy'].float(), torch.zeros_like(auxB['cx'], dtype=torch.float32)], 1) + rB.detach())
    ) * torch.tensor([px_nm, px_nm, 1000.0], device=dev)
    sc = torch.tensor([px_nm, px_nm, 1000.0], device=dev)
    S_sc = sc[:, None] * sc[None, :]
    info['sdiag_nm'] = ((covA.detach() + covB.detach()) * S_sc[None]).diagonal(dim1=1, dim2=2).clamp(min=1e-4).sqrt()
    info['chi2_med'] = float(0.5 * (chi2A.detach().median() + chi2B.detach().median()).item())
    return loss, info


@torch.no_grad()
def evaluate_real_4pi(net, sv, val_groups, dev, batch_size=128, px_nm=128.0, z_period_um=0.257):
    net.eval()
    nlls, ds, sds, ns, chi2s = [], [], [], [], []
    for fg in val_groups:
        N = fg['n']
        for i0 in range(0, N, batch_size):
            idx = torch.arange(i0, min(i0 + batch_size, N))
            _, info = _run_real_batch(net, sv, fg, idx, dev, px_nm=px_nm, z_period_um=z_period_um, n_iters=6)
            nlls.append(info['nll'])
            ds.append(info['d_nm'].cpu())
            sds.append(info['sdiag_nm'].cpu())
            ns.append(info['N_ref'].cpu())
            chi2s.append(info['chi2_med'])
    net.train()
    if not ds:
        return dict(real_nll=float('nan'))
    d = torch.cat(ds, 0)
    sd = torch.cat(sds, 0)
    Nref = torch.cat(ns, 0)
    inv_s2 = 1.0 / math.sqrt(2.0)
    res = dict(
        real_nll=float(np.mean(nlls)),
        real_dx_nm=_robust_sd(d[:, 0]) * inv_s2,
        real_dy_nm=_robust_sd(d[:, 1]) * inv_s2,
        real_dz_nm=_robust_sd(d[:, 2]) * inv_s2,
        real_zx=_robust_sd(d[:, 0] / sd[:, 0]),
        real_zy=_robust_sd(d[:, 1] / sd[:, 1]),
        real_zz=_robust_sd(d[:, 2] / sd[:, 2]),
        real_chi2_med=float(np.median(chi2s)),
        n_val_pairs=int(len(d)),
    )
    for lo, hi, tag in [(1000, 2000, '1_2k'), (2000, 4000, '2_4k'), (4000, 8000, '4_8k')]:
        m = (Nref >= lo) & (Nref < hi)
        if int(m.sum()) >= 30:
            res[f'dafl_{tag}'] = [
                round(_robust_sd(d[m, 0]) * inv_s2, 2),
                round(_robust_sd(d[m, 1]) * inv_s2, 2),
                round(_robust_sd(d[m, 2]) * inv_s2, 2),
            ]
            res[f'cal_{tag}'] = [
                round(_robust_sd(d[m, 0] / sd[m, 0]), 3),
                round(_robust_sd(d[m, 1] / sd[m, 1]), 3),
                round(_robust_sd(d[m, 2] / sd[m, 2]), 3),
            ]
    return res


@torch.no_grad()
def evaluate_sim_4pi(net, J, val_data):
    net.eval()
    nlls, zs, sim_sls, ch_sls = [], [], [], []
    for v in val_data:
        o_wls = J(v['img'], v['b0'], v['det'])
        ro = net(o_wls, v['det'])
        _, info = fourpi_sim_anchor_loss(ro, o_wls, v, w_slope=0.0)
        nlls.append(info['nll'])
        zs.append(info['zstd'])
        sim_sls.append(info['sim_sl'])
        ch_sls.append(info['ch_sl'])
    net.train()
    return dict(
        sim_nll=float(np.mean(nlls)),
        sim_zstd=float(np.mean(zs)),
        sim_sl=float(np.mean(sim_sls)),
        ch_sl=float(np.mean(ch_sls)),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description='12-frame self-supervised real-data refinement of 4Pi intensity net')
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--out')
    a = ap.parse_args(argv)

    cfg = dict(
        seed=20261201, steps=2500, lr=5e-5, weight_decay=1e-4, grad_clip=1.5,
        real_batch=64, w_real=1.0, w_sim=1.0, w_slope=5.0, w_det=0.05, w_phase=2.0, huber_q=20.0,
        log_every=200, eval_every=200, n_iters=6,
        train_files=[2, 3, 4, 5, 6, 7, 8, 9], val_files=[10, 11],
        max_win_per_file=150, max_pairs_per_file=5000, min_N=600.0,
        batch=16, size=64, halo=0, label_min=150.0, photon_label='detected',
        p_nb=0.3, p_joint=0.5, bg_start='auto', solve='field',
        residual_sigma=1.5, lam_max=20.0, huber_tau=3.5, val_batches=6, prefetch_workers=2,
    )
    cfg.update(json.loads(Path(a.config).read_text()))
    if a.steps is not None:
        cfg['steps'] = a.steps
    if a.out is not None:
        cfg['out'] = a.out

    out = Path(cfg['out'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.resolved.json').write_text(json.dumps(cfg, indent=1))

    from simcode.util.proctitle import set_title
    title = cfg.get('title') or 'ref12f 4pi'
    role, *rest = title.split(' ', 1)
    tag = rest[0] if rest else ''
    set_title(role, tag)
    os.environ['SIMCODE_PROCTITLE'] = tag

    torch_backend()
    dev = 'cuda'
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])

    # Load 4Pi processing context (frozen DetectorNet, 0-param FourPiJointIntensitySolve, FourPiSolve)
    from simcode.pipeline import acquisition_config as AC
    from simcode.processing import fourpi as P4
    c_proc = AC.load_all(cfg['npc_config'])[0]
    c_proc['fourpi']['intensity_net'] = None
    ctx = P4.context(c_proc)
    sv = ctx['sv']
    px_nm = float(ctx['px_nm'])
    z_period_um = float(c_proc['fourpi']['z_period_um'])

    # Load starting WLS 4Pi intensity network weights
    net, net_meta = load_fourpi_intensity_net(cfg['init_weights'], dev=dev)
    net.train()
    print(f'[4pi-ref12f] loaded {net_meta["arch"]} from {cfg["init_weights"]} ({sum(p.numel() for p in net.parameters()):,} params)', flush=True)

    # Extract real 4Pi persistent 4-cycle pairs (train & completely held-out val files)
    t_ex = time.time()
    train_groups = extract_fourpi_real_pairs(
        cfg['npc_config'], cfg['process_dir'], cfg['train_files'], ctx,
        max_win_per_file=cfg['max_win_per_file'], max_pairs_per_file=cfg['max_pairs_per_file'],
        min_N=cfg['min_N'], dev=dev,
    )
    val_groups = extract_fourpi_real_pairs(
        cfg['npc_config'], cfg['process_dir'], cfg['val_files'], ctx,
        max_win_per_file=cfg['max_win_per_file'], max_pairs_per_file=cfg['max_pairs_per_file'],
        min_N=cfg['min_N'], dev=dev,
    )
    n_tr_tot = sum(g['n'] for g in train_groups)
    n_va_tot = sum(g['n'] for g in val_groups)
    print(f'[4pi-ref12f] extracted {n_tr_tot} train pairs ({len(train_groups)} files) + {n_va_tot} held-out val pairs ({len(val_groups)} files) in {time.time() - t_ex:.1f}s', flush=True)
    if n_tr_tot < 64 or n_va_tot < 32:
        raise RuntimeError(f'Too few extracted pairs: train={n_tr_tot}, val={n_va_tot}')

    # Setup Sim4Pi anchor (same live_4pi_wide.json & frozen DetectorNet)
    live_d = json.loads(Path(cfg['live']).read_text())
    psf_sim = cfg.get('psf') or live_d['psf']
    psf1_sim = cfg.get('psf_angle1') or live_d.get('psf_angle1')
    lut_sim = J4.lut_of(psf_sim, live_d.get('work'), dev=dev)
    luts_angle_sim = [lut_sim, J4.lut_of(psf1_sim, live_d.get('work'), dev=dev)] if psf1_sim else None
    J_sim = J4.FourPiJointIntensitySolve(
        T=net.T, P=net.P, solve=cfg['solve'],
        residual_sigma=float(cfg['residual_sigma']), lam_max=float(cfg['lam_max']), huber_tau=float(cfg['huber_tau']),
        lut=lut_sim, luts_angle=luts_angle_sim,
    ).to(dev).eval()

    A_sim, _ = load_base(cfg['base'], dev)
    cal_sim = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    S_val = Sim4Pi(cfg['live'], cfg['seed'] + 7, cfg['batch'], size=cfg['size'], halo=cfg['halo'],
                   label_min=cfg['label_min'], photon_label=cfg['photon_label'])
    val_sim = [prepare_4pi(S_val, A_sim, sc, cfg, cal_sim) for sc in S_val.scenes(cfg['val_batches'], seed=cfg['seed'] + 7)]

    # Step 0 baseline evaluation
    ev_r0 = evaluate_real_4pi(net, sv, val_groups, dev, px_nm=px_nm, z_period_um=z_period_um)
    ev_s0 = evaluate_sim_4pi(net, J_sim, val_sim)
    rec0 = dict(step=0, **ev_r0, **ev_s0)
    log_fp = open(out / 'refine.log', 'a')
    log_fp.write(json.dumps(rec0) + '\n')
    log_fp.flush()
    print(
        f'step 0 (init) | REAL nll={ev_r0["real_nll"]:.3f} DAFL=({ev_r0["real_dx_nm"]:.2f},{ev_r0["real_dy_nm"]:.2f},{ev_r0["real_dz_nm"]:.2f})nm '
        f'cal=({ev_r0["real_zx"]:.2f},{ev_r0["real_zy"]:.2f},{ev_r0["real_zz"]:.2f}) '
        f'2-4k={ev_r0.get("dafl_2_4k")} 4-8k={ev_r0.get("dafl_4_8k")} | '
        f'SIM nll={ev_s0["sim_nll"]:.3f} zstd={ev_s0["sim_zstd"]:.2f} sim_sl={ev_s0["sim_sl"]:.3f} ch_sl={ev_s0["ch_sl"]:.3f}',
        flush=True,
    )

    best_nll = ev_r0['real_nll']
    meta = dict(net_meta, refined_12f_4pi=True, init_weights=str(cfg['init_weights']))
    save_fourpi_intensity_net(out / 'fourpi_int_best.pt', net, dict(meta, step=0, val=rec0))

    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    steps = int(cfg['steps'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=cfg['lr'] * 0.1)

    src = functools.partial(prefetch_source, cfg, cfg['seed'] + 101, cfg['batch'])
    def _local():
        S_tr = Sim4Pi(cfg['live'], cfg['seed'] + 101, cfg['batch'], size=cfg['size'], halo=cfg['halo'],
                      label_min=cfg['label_min'], photon_label=cfg['photon_label'])
        for s_idx, sc in enumerate(S_tr.training_scenes(steps, start=0)):
            yield s_idx, prepare_4pi(S_tr, A_sim, sc, cfg, cal_sim)
    stream = prefetch.Stream(cfg, src, 0, steps, _local())

    probs = np.array([g['n'] for g in train_groups], dtype=np.float64)
    probs /= probs.sum()

    t_log = time.time()
    n_log = 0
    try:
        for s_idx, v_sim in stream:
            idx = s_idx + 1
            opt.zero_grad(set_to_none=True)

            # 1. Real 4Pi persistent batch (pick one file group proportionally so k2 is uniform)
            fg = train_groups[int(rng.choice(len(train_groups), p=probs))]
            b_idx = torch.as_tensor(rng.integers(0, fg['n'], size=min(cfg['real_batch'], fg['n'])), dtype=torch.long)
            loss_r, _ = _run_real_batch(
                net, sv, fg, b_idx, dev, px_nm=px_nm, z_period_um=z_period_um,
                huber_q=cfg['huber_q'], w_det=cfg['w_det'], w_phase=cfg['w_phase'], n_iters=cfg['n_iters'],
            )

            # 2. Simulated Sim4Pi anchor batch
            with torch.no_grad():
                o_sim = J_sim(v_sim['img'], v_sim['b0'], v_sim['det'])
            ro_sim = net(o_sim, v_sim['det'])
            loss_s, _ = fourpi_sim_anchor_loss(ro_sim, o_sim, v_sim, w_slope=cfg['w_slope'])

            loss = float(cfg['w_real']) * loss_r + float(cfg['w_sim']) * loss_s
            loss.backward()
            if cfg['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['grad_clip'])
            opt.step()
            sched.step()
            n_log += 1

            if idx % cfg['eval_every'] == 0 or idx == steps:
                dt = (time.time() - t_log) / max(n_log, 1)
                ev_r = evaluate_real_4pi(net, sv, val_groups, dev, px_nm=px_nm, z_period_um=z_period_um)
                ev_s = evaluate_sim_4pi(net, J_sim, val_sim)
                rec = dict(step=idx, lr=float(opt.param_groups[0]['lr']), s_per_step=dt, **ev_r, **ev_s)
                log_fp.write(json.dumps(rec) + '\n')
                log_fp.flush()
                print(
                    f'step {idx:5d} ({dt:.3f}s) | REAL nll={ev_r["real_nll"]:.3f} DAFL=({ev_r["real_dx_nm"]:.2f},{ev_r["real_dy_nm"]:.2f},{ev_r["real_dz_nm"]:.2f})nm '
                    f'cal=({ev_r["real_zx"]:.2f},{ev_r["real_zy"]:.2f},{ev_r["real_zz"]:.2f}) '
                    f'2-4k={ev_r.get("dafl_2_4k")} 4-8k={ev_r.get("dafl_4_8k")} | '
                    f'SIM nll={ev_s["sim_nll"]:.3f} zstd={ev_s["sim_zstd"]:.2f} sim_sl={ev_s["sim_sl"]:.3f} ch_sl={ev_s["ch_sl"]:.3f}',
                    flush=True,
                )
                if ev_r['real_nll'] < best_nll:
                    best_nll = ev_r['real_nll']
                    save_fourpi_intensity_net(out / 'fourpi_int_best.pt', net, dict(meta, step=idx, val=rec))
                t_log = time.time()
                n_log = 0
    finally:
        stream.close()
        log_fp.close()

    save_fourpi_intensity_net(out / 'fourpi_int.pt', net, dict(meta, step=steps))
    print(f'4Pi 12f refinement done -> {out / "fourpi_int_best.pt"}', flush=True)


if __name__ == '__main__':
    main()
