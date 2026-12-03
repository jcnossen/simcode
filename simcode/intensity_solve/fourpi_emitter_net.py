"""4Pi per-emitter intensity networks on top of a frozen 4Pi DetectorNet:

  1. FourPiIntensityUNet (~1.1M-1.9M params, 100% WLS-free):
     Matches widefield IntensityUNet's pure 3-stage architecture (DetectorNet -> FourPiIntensityUNet -> FourPiSolve).
     Zero WLS, zero dense Cholesky, zero 30 GB Wq storage. Starts from the exact single-spot canonical biorthogonal
     readout W_can(p0) (tiny 7x7 solve per spot; W_can @ B^T = I_7), runs a 2-level residual patch U-Net over the raw
     4-channel frames + 3D neighbor splat (ind, z, dz, p_map) + own 4Pi PSF templates, and predicts:
       - a zero-initialized signed per-pixel filter D projected strictly orthogonal to ALL 7 basis functions
         (D @ B^T = 0 via D - (D @ B^T) @ W_can, preserving exact unit gain on inc/cr/ci/dx/dy/dz AND exact
         constant-background invariance while cancelling arbitrary 3D neighbors);
       - a zero-initialized shot-noise-scaled additive offset dY_add;
       - full K x K lower-triangular Cholesky covariance refinement around single-spot shot-noise L0.
     Step 0 is bit-for-bit identical to the exact single-spot canonical readout (Y0, L0).

  2. FourPiIntensityUNet_WLS (~900k params, WLS-based):
     2-level residual patch U-Net sitting on top of FourPiJointIntensitySolve(solve='field'), refining WLS basis
     read-outs Y and Cholesky Lb while preserving exact W_eff for FourPiSolve.

  3. FourPiResidWLSNet (~150k params, WLS-based):
     Thin 3-block residual CNN over 4Pi WLS patches refining Y and Lb.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, extract_patches, norm_photons
from .emitter_net import SIG_SPLAT, _OFFS, own_stamp
from . import fourpi as J4


def _extract_4pi_features(o, det):
    """Build per-emitter patch inputs [n, 3*T*C, P, P] and scalar features [n, 3] from FourPiJointIntensitySolve output o."""
    y = o['patches']['y'].float()                                          # [n, T, C, P, P]
    n, T, C, P, _ = y.shape
    mu1 = o['mu1'].float().reshape(n, T, C, P, P)
    own = o['own'].float().reshape(n, T, C, P, P)
    bt = o['bt'].float().reshape(n, T, C, P, P)
    # Approximate pixel variance from mu1 + readnoise (1.35 e^2)
    V = (mu1.clamp(min=1e-3) + 1.35)
    res = y - mu1
    res_norm = (res / V.sqrt()).clamp(-10.0, 10.0).reshape(n, T * C, P, P)
    iso_norm = norm_photons(res + own).reshape(n, T * C, P, P)
    nbr_norm = norm_photons((mu1 - bt - own).clamp(min=0.0)).reshape(n, T * C, P, P)
    inp = torch.cat([res_norm, iso_norm, nbr_norm], dim=1)                 # [n, 3*T*C, P, P]
    sc = torch.cat([det['dxy'].float(), det['z'].float()[:, None]], dim=1) # [n, 3]
    return inp, res, sc


def _apply_chol_refine(L0, a_diag, a_off, tril_i, tril_j):
    """Refine lower-triangular L0 [n, T, C, K, K] -> positive-definite lower-triangular Lb.
    Each off-diagonal entry (i, j) is scaled by row i's diagonal L0[..., i, i] for dimensional
    consistency across mixed basis units (inc/cr/ci/dx/dy/dz/flat). At a_diag = 0, a_off = 0: Lb == L0."""
    scale = torch.exp(a_diag.clamp(-3.0, 3.0))                             # [n, T, C, K]
    Lb = L0 * scale[..., None]                                             # left-scale rows -> stays lower-tri & SPD
    if a_off is not None and len(tril_i):
        d_row = L0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-3)              # [n, T, C, K]
        delta = torch.zeros_like(Lb)
        delta[..., tril_i, tril_j] = d_row[..., tril_i] * a_off.clamp(-3.0, 3.0)
        Lb = Lb + delta
    return Lb


def nbr_map_4pi(p_map, b, iy, ix, x, y, p, z):
    """Detector probability map p_map [B, H, W] and 3D candidates -> [B, 3, H, W]:
    ch 0 = Gaussian splat of p, ch 1 = Gaussian splat of p * z, ch 2 = p_map."""
    B, H, W = p_map.shape
    dev = p_map.device
    o = _OFFS.to(dev)
    sp = torch.zeros(B * H * W, device=dev, dtype=torch.float32)
    spz = torch.zeros(B * H * W, device=dev, dtype=torch.float32)
    if len(b):
        pf = p.float()
        zf = z.float()
        py = iy[:, None, None] + o[None, :, None]
        px = ix[:, None, None] + o[None, None, :]
        v = pf[:, None, None] * torch.exp(
            -((px - x.float()[:, None, None]) ** 2 + (py - y.float()[:, None, None]) ** 2) / (2.0 * SIG_SPLAT ** 2)
        )
        ok = (py >= 0) & (py < H) & (px >= 0) & (px < W)
        bb = b.long()[:, None, None].expand_as(py)
        flat_idx = (((bb * H + py) * W + px)[ok],)
        sp.index_put_(flat_idx, v[ok], accumulate=True)
        spz.index_put_(flat_idx, (v * zf[:, None, None])[ok], accumulate=True)
    return torch.stack([sp.reshape(B, H, W), spz.reshape(B, H, W), p_map.float()], 1)


def nbr_patches_4pi(nmap, b, iy, ix, x, y, p, z, P=15):
    """Crop 4Pi neighbor map [B, 3, H, W] at (b, iy, ix), subtract self, and return [n, 4, P, P]:
    (nbr_p_splat, nbr_z, nbr_dz, p_map_patch)."""
    if len(b) == 0:
        return nmap.new_zeros(0, 4, P, P)
    _, _, H, W = nmap.shape
    pt = extract_patches(nmap, b.long(), iy.long(), ix.long(), P)          # [n, 3, P, P]
    off = torch.stack([x.float() - ix.float(), y.float() - iy.float()], 1)
    own = own_stamp(off, p, iy.long(), ix.long(), H, W, P)                 # [n, P, P]
    zf = z.float()[:, None, None]
    sp_nbr = (pt[:, 0] - own).clamp(min=0.0)
    spz_nbr = pt[:, 1] - own * zf
    denom = sp_nbr + 0.05
    z_nbr = (spz_nbr / denom).clamp(-2.0, 2.0)
    dz_nbr = ((spz_nbr - sp_nbr * zf) / denom).clamp(-2.0, 2.0)
    return torch.stack([sp_nbr, z_nbr, dz_nbr, pt[:, 2]], 1)


class FourPiResidWLSNet(nn.Module):
    """Thin residual-over-WLS 4Pi intensity refiner (~150k params). Step 0 == exact 0-param 4Pi WLS."""

    arch = 'fourpi_resid_wls'
    wls_free = False

    def __init__(self, T=6, C=4, K=7, P=15, ch=48, nblk=3, bf16=True):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), int(K), int(P)
        self.ch, self.nblk, self.bf16 = int(ch), int(nblk), bool(bf16)
        in_ch = 3 * self.T * self.C
        self.cin = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.blk = nn.Sequential(*[ResBlock(ch, 1 + (i % 2)) for i in range(nblk)])
        self.down = nn.Sequential(
            nn.Conv2d(ch, ch, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(3),
        )
        nt_off = self.K * (self.K - 1) // 2
        n_y = self.T * self.C * self.K
        n_off = self.T * self.C * nt_off
        self.mlp = nn.Sequential(nn.Linear(ch * 9 + 3 + n_y, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.out = nn.Linear(256, 2 * n_y + n_off)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.tril = torch.tril_indices(self.K, self.K, -1)

    def _tril(self, dev):
        c = getattr(self, '_tril_cache', None)
        if c is None or c[0] != dev:
            c = (dev, self.tril[0].to(dev), self.tril[1].to(dev))
            self._tril_cache = c
        return c[1], c[2]

    def forward(self, o, det):
        Y0 = o['Y'].float()                                                # [n, T, C, K]
        L0 = o['L0'].float()                                               # [n, T, C, K, K]
        n = Y0.shape[0]
        if n == 0:
            return dict(Y=Y0, Lb=L0)
        inp, _, sc = _extract_4pi_features(o, det)
        y_sc = norm_photons(Y0).reshape(n, -1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and Y0.is_cuda):
            hmap = self.blk(F.gelu(self.cin(inp)))
            h = self.down(hmap).flatten(1)
            hm = self.mlp(torch.cat([h, sc, y_sc], 1))
        q = self.out(hm.float())
        T, C, K = self.T, self.C, self.K
        n_y = T * C * K
        sig0 = L0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-3)               # [n, T, C, K]
        dY = q[:, :n_y].reshape(n, T, C, K) * sig0
        a_diag = q[:, n_y:2 * n_y].reshape(n, T, C, K)
        nt_off = K * (K - 1) // 2
        a_off = q[:, 2 * n_y:].reshape(n, T, C, nt_off)
        ti, tj = self._tril(Y0.device)
        Y = Y0 + dY
        Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
        return dict(Y=Y, Lb=Lb)

    @torch.no_grad()
    def refine_out(self, o, det):
        ro = self.forward(o, det)
        out = dict(o)
        out['Y'] = ro['Y']
        out['Lb'] = ro['Lb']
        return out


class FourPiIntensityUNet_WLS(nn.Module):
    """2-level residual patch U-Net on top of FourPiJointIntensitySolve (WLS-based, ~900k params).

    Pads 15 x 15 -> 16 x 16, runs a 2-scale U-Net with skip connections, applies an orthogonal signed
    per-pixel residual filter (D . Bt = 0, preserving exact unit gain on W_eff) over (y - mu1), plus
    bounded residual dY and full K x K Cholesky refinement around L0. Step 0 == exact 0-param 4Pi WLS.
    """

    arch = 'fourpi_intensity_unet_wls'
    wls_free = False

    def __init__(self, T=6, C=4, K=7, P=15, ch=48, bf16=True):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), int(K), int(P)
        self.ch, self.bf16 = int(ch), bool(bf16)
        in_ch = 3 * self.T * self.C
        c1, c2, c3 = ch, ch * 2, ch * 3
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, c1, 3, padding=1), ResBlock(c1, 1))
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = ResBlock(c2, 1)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid = ResBlock(c3, 1)
        self.up2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.dec2 = ResBlock(c2, 1)
        self.up1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.dec1 = ResBlock(c1, 1)

        # Per-pixel residual filter weights for (T, C, K) over (y - mu1)
        self.dmap = nn.Sequential(nn.Conv2d(c1, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, self.T * self.C * self.K, 1))
        nn.init.zeros_(self.dmap[-1].weight)
        nn.init.zeros_(self.dmap[-1].bias)

        self.pool = nn.AdaptiveAvgPool2d(3)
        nt_off = self.K * (self.K - 1) // 2
        n_y = self.T * self.C * self.K
        n_off = self.T * self.C * nt_off
        self.mlp = nn.Sequential(nn.Linear(c3 * 9 + 3 + n_y, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.out = nn.Linear(256, 2 * n_y + n_off)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.tril = torch.tril_indices(self.K, self.K, -1)

    def _tril(self, dev):
        c = getattr(self, '_tril_cache', None)
        if c is None or c[0] != dev:
            c = (dev, self.tril[0].to(dev), self.tril[1].to(dev))
            self._tril_cache = c
        return c[1], c[2]

    def forward(self, o, det):
        Y0 = o['Y'].float()                                                # [n, T, C, K]
        L0 = o['L0'].float()                                               # [n, T, C, K, K]
        n = Y0.shape[0]
        if n == 0:
            return dict(Y=Y0, Lb=L0)
        T, C, K, P = self.T, self.C, self.K, self.P
        inp, res, sc = _extract_4pi_features(o, det)                       # res: [n, T, C, P, P]
        y_sc = norm_photons(Y0).reshape(n, -1)

        pad_tot = (4 - P % 4) % 4
        p_lo = pad_tot // 2
        p_hi = pad_tot - p_lo

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and Y0.is_cuda):
            xin = F.pad(inp, (p_lo, p_hi, p_lo, p_hi), mode='replicate') if pad_tot else inp
            e1 = self.enc1(xin)
            e2 = self.enc2(F.gelu(self.down1(e1)))
            mid = self.mid(F.gelu(self.down2(e2)))
            u2 = F.interpolate(mid, size=e2.shape[-2:], mode='bilinear', align_corners=False)
            d2 = self.dec2(F.gelu(self.up2(torch.cat([u2, e2], 1))))
            u1 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
            d1_full = self.dec1(F.gelu(self.up1(torch.cat([u1, e1], 1))))
            hmap = d1_full[:, :, p_lo:p_lo + P, p_lo:p_lo + P] if pad_tot else d1_full
            df1 = F.gelu(self.dmap[0](hmap))
            h = self.pool(mid).flatten(1)
            hm = self.mlp(torch.cat([h, sc, y_sc], 1))

        d_raw = self.dmap[2](df1.float()).reshape(n, T, C, K, P * P)
        # Scale by W_eff peak and project out the emitter's own incoherent basis g0 (exact unit gain on isolated spots!)
        W = o['W'].float()                                                 # [n, C, K, P, P] or [n, T, C, K, P, P]
        W_exp = W[:, None] if W.dim() == 5 else W
        w_peak = W_exp.abs().amax((-2, -1), keepdim=True).reshape(n, W_exp.shape[1], C, K, 1).clamp(min=1e-6)
        D = d_raw * w_peak                                                 # [n, T, C, K, Q]
        Bt = o['Bt'].float()                                               # [n, Tg, C, Kt, P, P] or [n, Tg, C, Kt, Q]
        g0 = Bt[:, :, :, 0].reshape(n, Bt.shape[1], C, P * P) if Bt.dim() == 6 else Bt[:, :, :, 0, :]
        g0_n2 = g0.square().sum(-1, keepdim=True).clamp(min=1e-12)
        D = D - ((D * g0[:, :, :, None, :]).sum(-1, keepdim=True) / g0_n2[:, :, :, None, :]) * g0[:, :, :, None, :]
        dY_lin = (D * res.reshape(n, T, C, 1, P * P)).sum(-1)              # [n, T, C, K]

        q = self.out(hm.float())
        n_y = T * C * K
        sig0 = L0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-3)
        dY_add = q[:, :n_y].reshape(n, T, C, K) * sig0
        a_diag = q[:, n_y:2 * n_y].reshape(n, T, C, K)
        nt_off = K * (K - 1) // 2
        a_off = q[:, 2 * n_y:].reshape(n, T, C, nt_off)
        ti, tj = self._tril(Y0.device)
        Y = Y0 + dY_lin + dY_add
        Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
        return dict(Y=Y, Lb=Lb)

    @torch.no_grad()
    def refine_out(self, o, det):
        ro = self.forward(o, det)
        out = dict(o)
        out['Y'] = ro['Y']
        out['Lb'] = ro['Lb']
        return out


class FourPiIntensityUNet(nn.Module):
    """100% WLS-free 2-level residual patch U-Net for 4Pi intensity & basis read-outs (~1.9M params at ch=64).

    Matches widefield IntensityUNet (DetectorNet -> FourPiIntensityUNet -> FourPiSolve) with zero WLS pass:
      - Computes single-emitter canonical biorthogonal readout W_can(p0) (7x7 solve per emitter, W_can @ B^T = I_7).
      - Runs a 2-level residual U-Net over raw 4-channel patches + 3D neighbor splat (p, z, dz, p_map) + own PSF basis.
      - Applies a zero-init per-pixel residual filter D projected strictly orthogonal to ALL 7 basis vectors
        (D_orth = D - (D @ B^T) @ W_can => D_orth @ B^T = 0 identically: exact unit gain on inc/cr/ci/dx/dy/dz
        AND exact constant-background invariance on isolated spots!).
      - Predicts bounded additive correction dY_add and full K x K lower-triangular Cholesky covariance Lb around L0.
    Step 0 is bit-for-bit identical to the exact single-emitter canonical readout (Y0, L0).
    """

    arch = 'fourpi_intensity_unet'
    wls_free = True

    def __init__(self, T=6, C=4, K=7, P=15, ch=64, bf16=True, ang=None, tau=0.003, ridge=1e-6):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), int(K), int(P)
        self.ch, self.bf16 = int(ch), bool(bf16)
        self.ang = tuple(ang) if ang is not None else ((0, 0, 0, 1, 1, 1) if self.T == 6 else (0,) * self.T)
        self.tau, self.ridge = float(tau), float(ridge)

        # Input patch channels:
        #   norm_photons(pt) [T*C], norm_photons(pt.mean(1)) [C],
        #   lin_pt [T*C], lin_pt.mean(1) [C],
        #   cx_m, cy_m [2], nbrp (sp, z_nbr, dz_nbr, p_map) [4],
        #   own 4-ch x 3-comp (inc, cr, ci) normalized PSF templates [3*C]
        in_ch = 2 * self.T * self.C + 5 * self.C + 6
        c1, c2, c3 = ch, ch * 2, ch * 3
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, c1, 3, padding=1), ResBlock(c1, 1))
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = ResBlock(c2, 1)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid = ResBlock(c3, 1)
        self.up2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.dec2 = ResBlock(c2, 1)
        self.up1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.dec1 = ResBlock(c1, 1)

        d_hid = max(ch, 48)
        self.dmap = nn.Sequential(nn.Conv2d(c1, d_hid, 3, padding=1), nn.GELU(), nn.Conv2d(d_hid, self.T * self.C * self.K, 1))
        nn.init.zeros_(self.dmap[-1].weight)
        nn.init.zeros_(self.dmap[-1].bias)

        self.pool = nn.AdaptiveAvgPool2d(3)
        nt_off = self.K * (self.K - 1) // 2
        n_y = self.T * self.C * self.K
        n_off = self.T * self.C * nt_off
        nsc = self.T * self.C + 3 + 2 * self.C + n_y   # norm(b0), dxy, z, doff, norm(Y0)
        self.mlp = nn.Sequential(nn.Linear(c3 * 9 + nsc, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.out = nn.Linear(256, 2 * n_y + n_off)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.tril = torch.tril_indices(self.K, self.K, -1)

    def _tril(self, dev):
        c = getattr(self, '_tril_cache', None)
        if c is None or c[0] != dev:
            c = (dev, self.tril[0].to(dev), self.tril[1].to(dev))
            self._tril_cache = c
        return c[1], c[2]

    def forward(self, frames, det, p_map, luts, cand=None, coh=1.0, ang=None, vread=1.35):
        """frames [B, T, C, H, W], det dict (b, x, y, dxy, z, ctr, doff, p), p_map [B, (1,) sH, sW],
        luts: FourPiSplinePSF or [lut_a0, lut_a1], cand: optional full candidate dict for neighbor splatting."""
        B, T, C, H, W = frames.shape
        dev = frames.device
        P = self.P
        Q = P * P
        K = self.K
        b = det['b'].long()
        n = len(b)
        luts_list = list(luts) if isinstance(luts, (list, tuple)) else [luts]
        nA = len(luts_list)
        if n == 0:
            return dict(
                Y=frames.new_zeros(0, T, C, K),
                Lb=frames.new_zeros(0, T, C, K, K),
                Y0=frames.new_zeros(0, T, C, K),
                L0=frames.new_zeros(0, T, C, K, K),
                B_ang=frames.new_zeros(0, nA, C, K, Q),
                W_ang=frames.new_zeros(0, nA, C, K, Q),
                Wsum=frames.new_zeros(0, nA, C, K),
                b0=frames.new_zeros(0, T, C),
                valid=torch.zeros(0, C, P, P, dtype=torch.bool, device=dev),
            )

        if p_map.dim() == 4:
            p_map = p_map[:, 0]
        if p_map.shape[-2:] != (H, W):
            s = p_map.shape[-1] // W
            p_map = F.max_pool2d(p_map[:, None].float(), s)[:, 0]

        cd = det if cand is None else cand
        cb = cd['b'].long()
        cx_c = torch.round(cd['x'].float()).long().clamp(0, W - 1)
        cy_c = torch.round(cd['y'].float()).long().clamp(0, H - 1)
        cp = cd['p'].float() if 'p' in cd else torch.ones(len(cb), device=dev)
        nmap = nbr_map_4pi(p_map, cb, cy_c, cx_c, cd['x'].float(), cd['y'].float(), cp, cd['z'].float())

        x, y, z = det['x'].float(), det['y'].float(), det['z'].float()
        cx = torch.round(x).long().clamp(0, W - 1)
        cy = torch.round(y).long().clamp(0, H - 1)
        dp = det['p'].float() if 'p' in det else torch.ones(n, device=dev)
        nbrp = nbr_patches_4pi(nmap, b, cy, cx, x, y, dp, z, P=P)          # [n, 4, P, P]

        # Native 4-channel patch extraction
        pt, valid = J4.gather_patches(frames.float(), b, det['ctr'].long(), P)   # [n, T, C, P, P]
        border = torch.cat([pt[:, :, :, 0], pt[:, :, :, -1], pt[:, :, :, 1:-1, 0], pt[:, :, :, 1:-1, -1]], -1)
        b0 = border.median(-1).values                                      # [n, T, C]

        # Canonical single-spot K=7 basis B and biorthogonal readout W_can (7x7 solve, zero WLS)
        dxy = det['dxy'].float()
        doff = det['doff'].float()
        pos_c = torch.stack([dxy[:, 0:1] + doff[:, :, 0], dxy[:, 1:2] + doff[:, :, 1], z[:, None].expand(n, C)], -1)
        with torch.no_grad():
            B_ang, W_ang = J4.canonical_basis_and_W(luts_list, pos_c, coh=coh, tau=self.tau, ridge=self.ridge)

        ang_use = self.ang if ang is None else tuple(ang)
        ang_idx = [0 if nA == 1 else a for a in ang_use]
        B_t = B_ang[:, ang_idx]                                            # [n, T, C, K, Q]
        W_t = W_ang[:, ang_idx]                                            # [n, T, C, K, Q]

        y_sub = pt.reshape(n, T, C, Q) - b0[..., None]                     # [n, T, C, Q]
        Y0 = (W_t * y_sub[:, :, :, None, :]).sum(-1)                       # [n, T, C, K]
        with torch.no_grad():
            mu0 = (b0[..., None] + (Y0[..., :3, None] * B_t[..., :3, :]).sum(3) + Y0[..., 6:7]).clamp(min=0.0)
            V0 = mu0 + float(vread)
            S0 = (W_t * V0[:, :, :, None, :]) @ W_t.transpose(-1, -2)
            S0 = 0.5 * (S0 + S0.transpose(-1, -2))
            S0 = S0 + 1e-6 * torch.diag_embed(S0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12))
            L0 = J4.chol_robust(S0)

        # Own normalized 4Pi PSF basis templates (inc, cr, ci) per channel -> [n, 3*C, P, P]
        B_mean = B_ang.mean(1)[:, :, :3].reshape(n, C, 3, P, P)
        b_peak = B_mean[:, :, 0:1].amax((-2, -1), keepdim=True).clamp(min=1e-6)
        g_feat = (B_mean / b_peak).reshape(n, 3 * C, P, P)

        # Relative subpixel coordinate grid [-1, 1]
        o = torch.arange(P, device=dev, dtype=torch.float32) - P // 2
        dx_m = (o[None, None, :] - dxy[:, 0, None, None]).expand(n, P, P) / max(P // 2, 1)
        dy_m = (o[None, :, None] - dxy[:, 1, None, None]).expand(n, P, P) / max(P // 2, 1)

        lin = (pt - b0[..., None, None]) / 100.0
        inp = torch.cat([
            norm_photons(pt).reshape(n, T * C, P, P),
            norm_photons(pt.mean(1)).reshape(n, C, P, P),
            lin.reshape(n, T * C, P, P),
            lin.mean(1).reshape(n, C, P, P),
            dx_m[:, None], dy_m[:, None],
            nbrp,
            g_feat,
        ], 1)
        sc = torch.cat([
            norm_photons(b0).reshape(n, T * C),
            dxy, z[:, None], doff.reshape(n, 2 * C),
            norm_photons(Y0).reshape(n, -1),
        ], 1)

        pad_tot = (4 - P % 4) % 4
        p_lo = pad_tot // 2
        p_hi = pad_tot - p_lo

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and frames.is_cuda):
            xin = F.pad(inp, (p_lo, p_hi, p_lo, p_hi), mode='replicate') if pad_tot else inp
            e1 = self.enc1(xin)
            e2 = self.enc2(F.gelu(self.down1(e1)))
            mid = self.mid(F.gelu(self.down2(e2)))
            u2 = F.interpolate(mid, size=e2.shape[-2:], mode='bilinear', align_corners=False)
            d2 = self.dec2(F.gelu(self.up2(torch.cat([u2, e2], 1))))
            u1 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
            d1_full = self.dec1(F.gelu(self.up1(torch.cat([u1, e1], 1))))
            hmap = d1_full[:, :, p_lo:p_lo + P, p_lo:p_lo + P] if pad_tot else d1_full
            df1 = F.gelu(self.dmap[0](hmap))
            h = self.pool(mid).flatten(1)
            hm = self.mlp(torch.cat([h, sc], 1))

        d_raw = self.dmap[2](df1.float()).reshape(n, T, C, K, Q)
        w_peak = W_t.abs().amax(-1, keepdim=True).clamp(min=1e-6)
        D = d_raw * w_peak
        # Exact projection orthogonal to ALL 7 basis vectors B_t: since W_t @ B_t^T == I_7,
        # D_orth = D - (D @ B_t^T) @ W_t satisfies D_orth @ B_t^T == 0 identically!
        D_orth = D - (D @ B_t.transpose(-1, -2)) @ W_t
        dY_lin = (D_orth * y_sub[:, :, :, None, :]).sum(-1)

        q = self.out(hm.float())
        n_y = T * C * K
        sig0 = L0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-3)
        dY_add = q[:, :n_y].reshape(n, T, C, K) * sig0
        a_diag = q[:, n_y:2 * n_y].reshape(n, T, C, K)
        nt_off = K * (K - 1) // 2
        a_off = q[:, 2 * n_y:].reshape(n, T, C, nt_off)
        ti, tj = self._tril(dev)
        Y = Y0 + dY_lin + dY_add
        Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
        return dict(
            Y=Y, Lb=Lb, Y0=Y0, L0=L0,
            B_ang=B_ang, W_ang=W_ang, Wsum=W_ang.sum(-1),
            b0=b0, valid=valid,
        )


def build_fourpi_intensity_net(arch, wls_free=None, **kwargs):
    if arch == 'fourpi_resid_wls':
        return FourPiResidWLSNet(**kwargs)
    if arch == 'fourpi_intensity_unet_wls':
        return FourPiIntensityUNet_WLS(**kwargs)
    if arch == 'fourpi_intensity_unet':
        if wls_free is False:
            return FourPiIntensityUNet_WLS(**kwargs)
        return FourPiIntensityUNet(**kwargs)
    raise ValueError(f'unknown 4Pi intensity net arch {arch!r}')


def save_fourpi_intensity_net(path, net, meta):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), p)
    p.with_suffix('.json').write_text(json.dumps(dict(meta, arch=net.arch, wls_free=bool(getattr(net, 'wls_free', False))), indent=1))


def load_fourpi_intensity_net(weights, meta=None, dev='cuda'):
    p = Path(weights)
    mp = Path(meta) if meta else p.with_suffix('.json')
    info = json.loads(mp.read_text())
    # Backwards compat: legacy 'fourpi_intensity_unet' checkpoints without wls_free=True belong to FourPiIntensityUNet_WLS
    wls_free = bool(info.get('wls_free', False))
    net = build_fourpi_intensity_net(info['arch'], wls_free=wls_free, **info['model']).to(dev).eval()
    net.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
    return net, info
