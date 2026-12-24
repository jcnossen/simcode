"""Self-supervised 12-frame real-data refinement of per-emitter intensity networks (IntensityUNet / ResidWLSNet).

Exploits molecules that remain ON across 4 consecutive T-frame SIM cycles (C0, C1, C2, C3):
  - Cycles A = C1 ([T..2T-1]) and B = C2 ([2T..3T-1]) are strictly interior (no blinking on/off edges)
    and have ZERO overlapping frames, so both frozen DetectorNet and the intensity network see 100%
    independent shot/read noise and independent neighbor blinking on the exact same physical molecule.
  - A differentiable batched Gauss-Newton SIMFLUX solver maps (I_hat, L_hat) -> (xy_hat, cov_xy)
    for cycle A and cycle B separately.
  - Collapse-proof loss:
      1. Cross-cycle Gaussian marginal NLL:
           0.5 * Huber((xy_A - xy_B)^T (cov_A + cov_B)^{-1} (xy_A - xy_B)) + 0.5 * log|cov_A + cov_B|
         The +0.5 log|cov_A + cov_B| term prevents variance-inflation collapse (unlike symmetric KL).
      2. Frozen-DetectorNet unbiasedness anchor (opposite-cycle x0 + 8-bin SIM-phase mean residual)
         preventing fringe snapping or phase contraction.
      3. 1:1 mixed simulated anchor batch (exact supervised nll_full + w_slope fraction-slope anchor),
         locking isolated-spot CRLB, zstd = 1.00, and modulation slope = 1.00.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector.tb import gt_ni_crlb
from simcode.position_solve import pattern as PAT
from simcode.processing.common import pattern_frames, region
from . import templates as PI
from . import widefield as WF
from .emitter_net import load_intensity_net, save_intensity_net, NBR_PMIN
from .train_emitter import (
    make_sim, prepare_scene, forward_batch, loss_fn, evaluate, isolated_mask,
)


# ------------------------------------------------------------------------------------------------ differentiable SIMFLUX solve
def diff_simflux_xy(I, L, x0, y0, pt, prior_sig=0.45, n_iters=4, cmult=0.0):
    """Differentiable batched Gauss-Newton SIMFLUX position solve for 1 cycle (no kinetics, interior ON spots).

    I [n, T], L [n, T, T] lower Cholesky factor, x0/y0 [n] frozen detector initial coords (crop px),
    pt [n, T, 5] = (kx, ky, phase, m, rel) in crop coords.
    Returns (xy [n, 2], cov_xy [n, 2, 2], chi2 [n]), differentiable w.r.t. I and L.
    """
    n, T = I.shape
    dev = I.device
    if n == 0:
        return I.new_zeros(0, 2), I.new_zeros(0, 2, 2), I.new_zeros(0)

    Sig = L @ L.transpose(1, 2)
    eyeT = torch.eye(T, device=dev, dtype=torch.float32)[None]
    # Add tiny floor for numerical safety (preserves exact gradients through L)
    diag_floor = (Sig.diagonal(dim1=1, dim2=2).mean(1).clamp(min=1.0) * 1e-4)[:, None, None]
    Sig = Sig + (diag_floor + 1e-2) * eyeT

    x = x0.detach().float()
    y = y0.detach().float()
    with torch.no_grad():
        il0, _, _ = PAT.illum_at(pt, x, y)
        B = ((I.detach().clamp(min=0.0) * il0).sum(1) / il0.square().sum(1).clamp(min=1e-6)).clamp(min=10.0)

    p_inv2 = 1.0 / (float(prior_sig) ** 2)
    eye3 = torch.eye(3, device=dev, dtype=torch.float32)[None]

    for _ in range(n_iters):
        il, dx, dy = PAT.illum_at(pt, x, y)                                  # [n, T]
        mu = B[:, None] * il
        if cmult > 0.0:
            St = Sig + torch.diag_embed((float(cmult) * mu.detach().clamp(min=0.0)) ** 2)
        else:
            St = Sig
        # Cholesky of St for whitening
        Lc, info = torch.linalg.cholesky_ex(St)
        if bool((info > 0).any()):
            St = St + 1e-1 * eyeT
            Lc, _ = torch.linalg.cholesky_ex(St)
        # Design Jacobian J [n, T, 3] for (x, y, B)
        J = torch.stack([B[:, None] * dx, B[:, None] * dy, il], dim=-1)      # [n, T, 3]
        r = I - mu                                                           # [n, T]
        rhs = torch.cat([J, r[..., None]], dim=-1)                           # [n, T, 4]
        W = torch.linalg.solve_triangular(Lc, rhs, upper=False)              # [n, T, 4]
        Jw = W[..., :3]
        rw = W[..., 3]
        H = torch.einsum('nti,ntj->nij', Jw, Jw)                             # [n, 3, 3]
        g = torch.einsum('nti,nt->ni', Jw, rw)                               # [n, 3]
        # Weak lateral prior toward frozen x0, y0 to prevent 2pi fringe hops
        H = H.clone()
        g = g.clone()
        H[:, 0, 0] = H[:, 0, 0] + p_inv2
        H[:, 1, 1] = H[:, 1, 1] + p_inv2
        g[:, 0] = g[:, 0] - p_inv2 * (x - x0.detach())
        g[:, 1] = g[:, 1] - p_inv2 * (y - y0.detach())
        Hd = H + 1e-4 * eye3 * H.diagonal(dim1=1, dim2=2).clamp(min=1.0).mean(1)[:, None, None]
        step = torch.linalg.solve(Hd, g[..., None])[..., 0]
        # Bounded per-iter update for stability
        dxy = step[:, :2].clamp(-0.35, 0.35)
        x = (x + dxy[:, 0]).clamp(x0.detach() - 0.65, x0.detach() + 0.65)
        y = (y + dxy[:, 1]).clamp(y0.detach() - 0.65, y0.detach() + 0.65)
        B = (B + step[:, 2]).clamp(min=5.0)

    # Final exact Hessian & covariance at converged (x, y, B)
    il, dx, dy = PAT.illum_at(pt, x, y)
    mu = B[:, None] * il
    St = Sig + (torch.diag_embed((float(cmult) * mu.detach().clamp(min=0.0)) ** 2) if cmult > 0.0 else 0.0)
    Lc, info = torch.linalg.cholesky_ex(St)
    if bool((info > 0).any()):
        Lc, _ = torch.linalg.cholesky_ex(St + 1e-1 * eyeT)
    J = torch.stack([B[:, None] * dx, B[:, None] * dy, il], dim=-1)
    r = I - mu
    W = torch.linalg.solve_triangular(Lc, torch.cat([J, r[..., None]], dim=-1), upper=False)
    Jw, rw = W[..., :3], W[..., 3]
    H = torch.einsum('nti,ntj->nij', Jw, Jw)
    H = H.clone()
    H[:, 0, 0] = H[:, 0, 0] + p_inv2
    H[:, 1, 1] = H[:, 1, 1] + p_inv2
    H = H + 1e-5 * eye3 * H.diagonal(dim1=1, dim2=2).clamp(min=1.0).mean(1)[:, None, None]
    cov3 = torch.linalg.inv(H)
    cov_xy = 0.5 * (cov3[:, :2, :2] + cov3[:, :2, :2].transpose(1, 2))
    chi2 = rw.square().sum(1)
    return torch.stack([x, y], 1), cov_xy, chi2


def cross_cycle_loss(xyA, covA, xyB, covB, x0A, x0B, ptA, huber_q=16.0, w_det=0.05, w_phase=2.0):
    """Collapse-proof 12-frame cross-cycle loss on interior persistent spots.

    1. Cross-cycle Gaussian marginal NLL: 0.5 * Huber(d^T (S_A + S_B)^{-1} d) + 0.5 * log|S_A + S_B|
    2. Opposite-cycle unbiased frozen-detector anchor: prevents global drift / fringe snapping
    3. 8-bin SIM-phase unbiasedness: penalizes mean(xy - x0) per SIM phase bin
    """
    n = len(xyA)
    if n == 0:
        z = xyA.sum() * 0.0
        return z, dict(nll=0.0, rms_nm=float('nan'), zstd=float('nan'), h3=float('nan'))

    S = covA + covB + 1e-6 * torch.eye(2, device=xyA.device)[None]
    # 2x2 closed-form inverse & log-determinant (fast, rock-solid autograd)
    a, b, c = S[:, 0, 0], S[:, 0, 1], S[:, 1, 1]
    det = (a * c - b * b).clamp(min=1e-10)
    d = xyA - xyB
    dx, dy = d[:, 0], d[:, 1]
    q = (c * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / det
    # Smooth Huber clamp on q so rare blinking/swap outliers cannot corrupt gradients
    hq = float(huber_q)
    q_rob = torch.where(q <= hq, q, hq + 2.0 * torch.sqrt(hq * q) - 2.0 * hq)
    nll = 0.5 * (q_rob + torch.log(det)).mean()

    # Opposite-cycle independent frozen detector anchor (unbiased reference)
    det_loss = 0.5 * ((xyA - x0B.detach()).square().sum(1) + (xyB - x0A.detach()).square().sum(1)).mean() / (0.18 ** 2)

    # Phase-binned unbiasedness against frozen detector (angle 0)
    k0 = ptA[:, 0, :2].detach()
    ph0 = ptA[:, 0, 2].detach()
    psi = (k0[:, 0] * x0A[:, 0].detach() + k0[:, 1] * x0A[:, 1].detach() - ph0) % (2.0 * math.pi)
    bins = (psi / (2.0 * math.pi) * 8.0).long().clamp(0, 7)
    res_x = 0.5 * ((xyA[:, 0] - x0A[:, 0].detach()) + (xyB[:, 0] - x0B[:, 0].detach()))
    res_y = 0.5 * ((xyA[:, 1] - x0A[:, 1].detach()) + (xyB[:, 1] - x0B[:, 1].detach()))
    ph_pen = xyA.new_zeros(())
    for bi in range(8):
        m = bins == bi
        if int(m.sum()) >= 8:
            ph_pen = ph_pen + res_x[m].mean().square() + res_y[m].mean().square()
    ph_pen = ph_pen / 8.0 / (0.10 ** 2)

    with torch.no_grad():
        # Single-cycle lateral precision estimate from half-difference (1/sqrt(2) * RMS(xyA - xyB))
        rms_px = float(torch.sqrt(0.5 * d.square().mean()).item())
        zstd = float(torch.sqrt(0.5 * q.clamp(max=25.0).mean()).item())
        psi_hat = (k0[:, 0] * xyA[:, 0] + k0[:, 1] * xyA[:, 1] - ph0) % (2.0 * math.pi)
        h3 = float((torch.abs(torch.mean(torch.exp(3j * psi_hat))) * 2.0).item())

    total = nll + float(w_det) * det_loss + float(w_phase) * ph_pen
    return total, dict(nll=float(nll.detach()), rms_nm=rms_px * 108.33, zstd=zstd, h3=h3)


# ------------------------------------------------------------------------------------------------ real 12-frame pair extraction
def _match_nearest(xa, ya, xb, yb, max_d=0.6):
    """Mutual nearest-neighbor match between two 2D point sets within max_d px -> (ia, ib) int64 arrays."""
    if len(xa) == 0 or len(xb) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    d2 = (xa[:, None] - xb[None, :]) ** 2 + (ya[:, None] - yb[None, :]) ** 2
    j_of_i = d2.argmin(1)
    i_of_j = d2.argmin(0)
    ii = np.arange(len(xa))
    ok = (i_of_j[j_of_i] == ii) & (d2[ii, j_of_i] <= max_d * max_d)
    return ii[ok], j_of_i[ok]


@torch.no_grad()
def extract_real_blocks(movie_path, calib_path, pattern_path, det_net, sigma_scale, crop=(5, 5, 110),
                        margin=5, n_blocks=400, p_min=0.65, max_d=0.6, dev='cuda'):
    """Sample evenly spaced 24-frame blocks (4 consecutive 6-frame cycles C0..C3) from a real movie and
    return a list of CPU-cached block dicts containing frames_A/B, bgA_A/B, p_map_A/B, cand_A/B, det_A/B,
    and exact pattern tensors pt_A/B for strictly interior persistent spots present across all 4 cycles."""
    from simcode.io.movie import open_movie
    from simcode.processing.common import load_calib

    T = int(det_net.window)
    mov = open_movie(movie_path)
    cal = load_calib(calib_path, dev=dev)
    patt = torch.load(pattern_path, map_location='cpu', weights_only=False)
    X0, Y0, S = region(mov, crop, margin)
    off = torch.tensor(cal['offset'][Y0:Y0 + S, X0:X0 + S], device=dev, dtype=torch.float32)
    rn2 = torch.tensor(cal['rn2'][Y0:Y0 + S, X0:X0 + S], device=dev, dtype=torch.float32)
    gain = float(cal['gain'])

    # Evenly spaced 24-frame (4*T) block starts aligned to T
    max_start = (mov.n - 4 * T) // T * T
    starts = np.linspace(0, max_start, min(n_blocks, max_start // (4 * T) + 1), dtype=np.int64)
    starts = np.unique((starts // T) * T)

    blocks = []
    for f0 in starts:
        raw = mov.read(int(f0), int(f0 + 4 * T), Y0, X0, S)
        fr = (torch.tensor(raw, device=dev, dtype=torch.float32) - off) * gain        # [4T, S, S]
        x4 = fr.reshape(4, T, S, S)
        out = det_net(x4)
        bgA = out[:, 0, 4]
        p_map = out[:, 0, 0]
        if bgA.shape[-2:] != (S, S):
            sc = bgA.shape[-1] // S
            bgA = torch.nn.functional.avg_pool2d(bgA[:, None], sc)[:, 0]
            p_map = torch.nn.functional.max_pool2d(p_map[:, None], sc)[:, 0]
        r_all = PI.calibrated_rows(out, det_net, NBR_PMIN, sigma_scale)

        # Split detections by cycle c in {0, 1, 2, 3}
        cyc = []
        for c_idx in range(4):
            mc = r_all['b'] == c_idx
            cyc.append({k: (v[mc].cpu().numpy() if torch.is_tensor(v) else None) for k, v in r_all.items()})

        # Match C1 <-> C2, and verify presence in C0 (before A) and C3 (after B)
        i1, i2 = _match_nearest(cyc[1]['x'], cyc[1]['y'], cyc[2]['x'], cyc[2]['y'], max_d=max_d)
        if len(i1) == 0:
            continue
        # High-p, consistent brightness, inside crop margin
        p1, p2 = cyc[1]['p'][i1], cyc[2]['p'][i2]
        n1, n2 = cyc[1]['N'][i1], cyc[2]['N'][i2]
        x1, y1 = cyc[1]['x'][i1], cyc[1]['y'][i1]
        x2, y2 = cyc[2]['x'][i2], cyc[2]['y'][i2]
        ok = (p1 >= p_min) & (p2 >= p_min) & (n1 > 100) & (n2 > 100) & ((n1 / np.maximum(n2, 1.0)) > 0.6) & ((n1 / np.maximum(n2, 1.0)) < 1.65)
        ok &= (x1 >= margin) & (x1 < S - margin) & (y1 >= margin) & (y1 < S - margin)
        i1, i2 = i1[ok], i2[ok]
        if len(i1) == 0:
            continue
        # Verify presence in C0 and C3 (strictly interior ON spots)
        if len(cyc[0]['x']) == 0 or len(cyc[3]['x']) == 0:
            continue
        d0 = np.min((cyc[1]['x'][i1, None] - cyc[0]['x'][None, :]) ** 2 + (cyc[1]['y'][i1, None] - cyc[0]['y'][None, :]) ** 2, axis=1)
        d3 = np.min((cyc[2]['x'][i2, None] - cyc[3]['x'][None, :]) ** 2 + (cyc[2]['y'][i2, None] - cyc[3]['y'][None, :]) ** 2, axis=1)
        interior = (d0 <= (max_d * 1.2) ** 2) & (d3 <= (max_d * 1.2) ** 2)
        i1, i2 = i1[interior], i2[interior]
        if len(i1) < 2:
            continue

        # Exact pattern [T, 5] for cycle A (f0+T..f0+2T-1) and cycle B (f0+2T..f0+3T-1)
        ptA_base = pattern_frames(patt, np.arange(f0 + T, f0 + 2 * T), X0, Y0, dev)
        ptB_base = pattern_frames(patt, np.arange(f0 + 2 * T, f0 + 3 * T), X0, Y0, dev)
        mx = torch.tensor(0.5 * (cyc[1]['x'][i1] + cyc[2]['x'][i2]) + X0, device=dev, dtype=torch.float32)
        my = torch.tensor(0.5 * (cyc[1]['y'][i1] + cyc[2]['y'][i2]) + Y0, device=dev, dtype=torch.float32)
        rg = PAT.relmap_factors(patt.get('relmap'), mx, my)
        ptA = PAT.scale_rel(ptA_base[None].expand(len(i1), T, 5), rg).cpu()
        ptB = PAT.scale_rel(ptB_base[None].expand(len(i1), T, 5), rg).cpu()

        def pack_cand(c_dict):
            return {k: torch.from_numpy(c_dict[k]) for k in ('x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz') if c_dict.get(k) is not None}

        blocks.append(dict(
            f0=int(f0),
            frames_A=x4[1].cpu(), frames_B=x4[2].cpu(),
            bgA_A=bgA[1].cpu(), bgA_B=bgA[2].cpu(),
            p_map_A=p_map[1].cpu(), p_map_B=p_map[2].cpu(),
            cand_A=pack_cand(cyc[1]), cand_B=pack_cand(cyc[2]),
            idx_A=torch.from_numpy(i1.astype(np.int64)),
            idx_B=torch.from_numpy(i2.astype(np.int64)),
            pt_A=ptA, pt_B=ptB,
        ))
    return blocks, rn2.cpu(), float(patt.get('cmult', 0.0))


def _collate_real(blk_list, rn2_cpu, dev='cuda'):
    """Collate a mini-batch of real 12-frame blocks into cycle-A and cycle-B batched dicts."""
    B = len(blk_list)
    def build_side(side):
        frames = torch.stack([b[f'frames_{side}'] for b in blk_list]).to(dev)
        bgA = torch.stack([b[f'bgA_{side}'] for b in blk_list]).to(dev)
        p_map = torch.stack([b[f'p_map_{side}'] for b in blk_list]).to(dev)
        keys = list(blk_list[0][f'cand_{side}'].keys())
        cb, pair_idx = [], []
        cols = {k: [] for k in keys}
        off = 0
        for bi, blk in enumerate(blk_list):
            cd = blk[f'cand_{side}']
            nc = len(cd['x'])
            cb.append(torch.full((nc,), bi, dtype=torch.long))
            for k in keys:
                cols[k].append(cd[k])
            pair_idx.append(blk[f'idx_{side}'] + off)
            off += nc
        cand = {k: torch.cat(cols[k]).to(dev) for k in keys}
        cand['b'] = torch.cat(cb).to(dev)
        pidx = torch.cat(pair_idx).to(dev)
        det = {k: v[pidx] for k, v in cand.items()}
        pt = torch.cat([b[f'pt_{side}'] for b in blk_list]).to(dev)
        return dict(frames=frames, bgA=bgA, p_map=p_map, cand=cand, det=det, pt=pt, pidx=pidx,
                    rn2=rn2_cpu[None].expand(B, *rn2_cpu.shape).to(dev))
    return build_side('A'), build_side('B')


def _forward_real_side(net, arch, side_d, wls=None, jf=None, tmpl=None):
    if arch == 'resid_wls':
        # Run joint WLS on p >= 0.5 candidates of the frame, then extract matched pairs
        hi = side_d['cand']['p'] >= 0.5
        hi_idx = torch.nonzero(hi)[:, 0]
        # Map pair indices into hi_idx
        inv = torch.full((len(hi),), -1, device=hi.device, dtype=torch.long)
        inv[hi_idx] = torch.arange(len(hi_idx), device=hi.device)
        sel_in_hi = inv[side_d['pidx']]
        det_hi = {k: v[hi_idx] for k, v in side_d['cand'].items()}
        with torch.no_grad():
            o_wls = wls(side_d['frames'], side_d['bgA'], det_hi, jf, side_d['rn2'], extra=True)
            g, _, _ = WF.JI.stamps(jf.tmpl, det_hi['x'], det_hi['y'], det_hi['z'], None, side_d['frames'].shape[-2:])
        o = net(side_d['frames'], det_hi, o_wls, g)
        return o['I'][sel_in_hi], o['L'][sel_in_hi]
    o = net(side_d['frames'], side_d['det'], side_d['p_map'], tmpl, cand=side_d['cand'], rn2=side_d['rn2'])
    return o['I'], o['L']


def main(argv=None):
    ap = argparse.ArgumentParser(description='12-frame self-supervised real-data intensity refinement')
    ap.add_argument('--weights', required=True, help='Pretrained IntensityUNet or ResidWLSNet .pt')
    ap.add_argument('--base', required=True, help='Frozen DetectorNet .pt')
    ap.add_argument('--sigma_scale', default='')
    ap.add_argument('--movie', required=True, help='Real .tif movie')
    ap.add_argument('--calib', required=True, help='Calibration .psf.zip')
    ap.add_argument('--pattern', required=True, help='Estimated pattern_est.pt from pass 1')
    ap.add_argument('--live', required=True, help='Simulated anchor live args.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--crop', default='5,5,110')
    ap.add_argument('--n_blocks', type=int, default=400)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--real_batch', type=int, default=8)
    ap.add_argument('--sim_batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--w_real', type=float, default=1.0)
    ap.add_argument('--w_sim', type=float, default=1.0)
    ap.add_argument('--w_slope', type=float, default=5.0)
    ap.add_argument('--w_det', type=float, default=0.05)
    ap.add_argument('--w_phase', type=float, default=2.0)
    ap.add_argument('--label_min', type=float, default=200.0)
    ap.add_argument('--log_every', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20261202)
    ap.add_argument('--title', default='ref12f')
    a = ap.parse_args(argv)

    from simcode.util.proctitle import set_title
    set_title('int', a.title)

    dev = 'cuda'
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    crop = tuple(int(v) for v in a.crop.split(','))

    A, _ = load_base(a.base, dev)
    cal = load_scale(a.sigma_scale) if a.sigma_scale else None
    net, info = load_intensity_net(a.weights, dev=dev)
    arch = info['arch']
    print(f'[refine_real_12f] loaded {arch} from {a.weights}', flush=True)

    wls = jf = tmpl = None
    if arch == 'resid_wls':
        wls = WF.JointIntensitySolve(T=info['model'].get('T', 6)).to(dev).eval()
        jf = wls.make_fitter(a.calib, S=wls.S, bg_poly=wls.K, n_irls0=wls.n_irls0, device=dev)
    else:
        tmpl = PI.PSFTemplate(a.calib, P=net.P, device=dev)

    print(f'[refine_real_12f] extracting {a.n_blocks} real 24-frame blocks from {a.movie}...', flush=True)
    blocks, rn2_cpu, cmult = extract_real_blocks(
        a.movie, a.calib, a.pattern, A, cal, crop=crop, n_blocks=a.n_blocks, dev=dev,
    )
    n_pairs_tot = sum(len(b['idx_A']) for b in blocks)
    print(f'[refine_real_12f] extracted {len(blocks)} valid blocks, {n_pairs_tot} interior persistent 12-frame pairs (cmult={cmult:.3f})', flush=True)
    if len(blocks) < 10:
        raise RuntimeError(f'Too few valid real 12-frame blocks ({len(blocks)})')

    # Deterministic 85/15 block split
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(blocks))
    n_val = max(4, int(round(0.15 * len(blocks))))
    val_blocks = [blocks[i] for i in perm[:n_val]]
    tr_blocks = [blocks[i] for i in perm[n_val:]]

    # Simulated anchor stream & validation set
    sim_cfg = dict(live=a.live, size=64, halo=0, label_min=a.label_min, photon_label='detected')
    S_val = make_sim(sim_cfg, a.seed + 7, a.sim_batch)
    val_sim, val_crlb, val_iso = [], [], []
    for sc in S_val.scenes(8, seed=a.seed + 7):
        v = prepare_scene(S_val, A, sc, 0.5, cal, arch)
        val_sim.append(v)
        val_crlb.append(gt_ni_crlb(v['lab'], a.calib, device=dev)[v['ig']])
        val_iso.append(isolated_mask(v['lab'], v['ig'], min_dist_px=8.0))
    S_tr = make_sim(sim_cfg, a.seed, a.sim_batch)
    sim_iter = S_tr.training_scenes(a.steps, start=0)

    @torch.no_grad()
    def eval_real():
        net.eval()
        nlls, rmss, zstds, h3s = [], [], [], []
        for i in range(0, len(val_blocks), a.real_batch):
            sA, sB = _collate_real(val_blocks[i:i + a.real_batch], rn2_cpu, dev)
            IA, LA = _forward_real_side(net, arch, sA, wls=wls, jf=jf, tmpl=tmpl)
            IB, LB = _forward_real_side(net, arch, sB, wls=wls, jf=jf, tmpl=tmpl)
            x0A = torch.stack([sA['det']['x'], sA['det']['y']], 1)
            x0B = torch.stack([sB['det']['x'], sB['det']['y']], 1)
            xyA, covA, _ = diff_simflux_xy(IA, LA, x0A[:, 0], x0A[:, 1], sA['pt'], cmult=cmult)
            xyB, covB, _ = diff_simflux_xy(IB, LB, x0B[:, 0], x0B[:, 1], sB['pt'], cmult=cmult)
            _, st = cross_cycle_loss(xyA, covA, xyB, covB, x0A, x0B, sA['pt'], w_det=a.w_det, w_phase=a.w_phase)
            nlls.append(st['nll']); rmss.append(st['rms_nm']); zstds.append(st['zstd']); h3s.append(st['h3'])
        net.train()
        return dict(real_nll=float(np.mean(nlls)), real_rms_nm=float(np.mean(rmss)),
                    real_zstd=float(np.mean(zstds)), real_h3=float(np.mean(h3s)))

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    log_fp = open(out / 'refine.log', 'a')

    # Step 0 baseline
    ev_r0 = eval_real()
    ev_s0 = evaluate(net, arch, val_sim, val_crlb, val_iso, wls=wls, jf=jf, tmpl=tmpl)
    print(f'step      0 | REAL nll={ev_r0["real_nll"]:.3f} rms={ev_r0["real_rms_nm"]:.2f}nm zstd={ev_r0["real_zstd"]:.2f} H3={ev_r0["real_h3"]:.3f} '
          f'| SIM nll={ev_s0["val_nll"]:.3f} fslope={ev_s0["frac_slope_all"]:.3f} zstd={ev_s0["zscore_std_all"]:.2f}', flush=True)
    log_fp.write(json.dumps(dict(step=0, **ev_r0, **ev_s0)) + '\n'); log_fp.flush()

    best_score = ev_r0['real_nll']
    meta_out = dict(info, refined_12f=dict(source=str(a.weights), movie=str(a.movie), n_blocks=len(blocks), n_pairs=n_pairs_tot))
    save_intensity_net(out / 'emitter_int_best.pt', net, dict(meta_out, step=0))

    net.train()
    t0 = time.time()
    for step in range(1, a.steps + 1):
        # Cosine LR decay
        lr = a.lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(a.steps, 1)))
        for pg in opt.param_groups:
            pg['lr'] = max(lr, a.lr * 0.05)

        opt.zero_grad(set_to_none=True)
        # 1. Real 12-frame cross-cycle loss
        b_idx = rng.choice(len(tr_blocks), size=min(a.real_batch, len(tr_blocks)), replace=False)
        sA, sB = _collate_real([tr_blocks[i] for i in b_idx], rn2_cpu, dev)
        IA, LA = _forward_real_side(net, arch, sA, wls=wls, jf=jf, tmpl=tmpl)
        IB, LB = _forward_real_side(net, arch, sB, wls=wls, jf=jf, tmpl=tmpl)
        x0A = torch.stack([sA['det']['x'], sA['det']['y']], 1)
        x0B = torch.stack([sB['det']['x'], sB['det']['y']], 1)
        xyA, covA, _ = diff_simflux_xy(IA, LA, x0A[:, 0], x0A[:, 1], sA['pt'], cmult=cmult)
        xyB, covB, _ = diff_simflux_xy(IB, LB, x0B[:, 0], x0B[:, 1], sB['pt'], cmult=cmult)
        loss_real, _ = cross_cycle_loss(xyA, covA, xyB, covB, x0A, x0B, sA['pt'], w_det=a.w_det, w_phase=a.w_phase)

        # 2. Simulated supervised anchor loss (locks CRLB + slope = 1.00)
        sc = next(sim_iter)
        v_sim = prepare_scene(S_tr, A, sc, 0.5, cal, arch)
        o_sim = forward_batch(net, arch, v_sim, wls=wls, jf=jf, tmpl=tmpl)
        loss_sim, _ = loss_fn(o_sim, v_sim, w_slope=a.w_slope)

        loss = float(a.w_real) * loss_real + float(a.w_sim) * loss_sim
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()

        if step % a.log_every == 0 or step == a.steps:
            dt = (time.time() - t0) / a.log_every
            ev_r = eval_real()
            ev_s = evaluate(net, arch, val_sim, val_crlb, val_iso, wls=wls, jf=jf, tmpl=tmpl)
            print(f'step {step:6d} ({dt:.3f}s) | REAL nll={ev_r["real_nll"]:.3f} rms={ev_r["real_rms_nm"]:.2f}nm '
                  f'zstd={ev_r["real_zstd"]:.2f} H3={ev_r["real_h3"]:.3f} '
                  f'| SIM nll={ev_s["val_nll"]:.3f} fslope={ev_s["frac_slope_all"]:.3f} zstd={ev_s["zscore_std_all"]:.2f}',
                  flush=True)
            log_fp.write(json.dumps(dict(step=step, **ev_r, **ev_s)) + '\n'); log_fp.flush()
            if ev_r['real_nll'] < best_score and abs(ev_s['frac_slope_all'] - 1.0) < 0.25:
                best_score = ev_r['real_nll']
                save_intensity_net(out / 'emitter_int_best.pt', net, dict(meta_out, step=step, val_real=ev_r, val_sim=ev_s))
            t0 = time.time()

    save_intensity_net(out / 'emitter_int.pt', net, dict(meta_out, step=a.steps))
    log_fp.close()
    print(f'Refinement done -> {out / "emitter_int_best.pt"}', flush=True)


if __name__ == '__main__':
    main()
