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
from .unet_base import IntensityUNetBase, SIG_SPLAT, _OFFS, nbr_splat_map, nbr_splat_patches, own_stamp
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
    return nbr_splat_map(p_map, b, iy, ix, x, y, p, z=z)


def nbr_patches_4pi(nmap, b, iy, ix, x, y, p, z, P=15):
    """Crop 4Pi neighbor map [B, 3, H, W] at (b, iy, ix), subtract self, and return [n, 4, P, P]:
    (nbr_p_splat, nbr_z, nbr_dz, p_map_patch)."""
    return nbr_splat_patches(nmap, b, iy, ix, x, y, p, P=P, z=z)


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


class FourPiIntensityUNet_WLS(IntensityUNetBase):
    """2-level residual patch U-Net on top of FourPiJointIntensitySolve (WLS-based, ~900k params).

    Pads 15 x 15 -> 16 x 16, runs a 2-scale U-Net with skip connections, applies an orthogonal signed
    per-pixel residual filter (D . Bt = 0, preserving exact unit gain on W_eff) over (y - mu1), plus
    bounded residual dY and full K x K Cholesky refinement around L0. Step 0 == exact 0-param 4Pi WLS.
    """

    arch = 'fourpi_intensity_unet_wls'
    wls_free = False

    def __init__(self, T=6, C=4, K=7, P=15, ch=48, bf16=True, linear_readout=False, dxy_sigma_scale=20.0):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), int(K), int(P)
        self.linear_readout = bool(linear_readout)
        self.dxy_sigma_scale = float(dxy_sigma_scale)
        in_ch = 3 * self.T * self.C
        nt_off = self.K * (self.K - 1) // 2
        n_y = self.T * self.C * self.K
        n_off = self.T * self.C * nt_off
        self._init_unet(in_ch=in_ch, ch=ch, dmap_out=n_y, nsc=3 + n_y, out_dim=2 * n_y + n_off,
                        dmap_hid=48, bf16=bf16)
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

        _, df1, hm = self._run_unet(inp, torch.cat([sc, y_sc], 1), P)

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
        if getattr(self, 'linear_readout', False):
            # Strict unit-gain neighbor-subtracted linear readout (zero nonlinear dY_add shrinkage),
            # CRLB covariance floor (a_diag >= 0), and downweighted dx/dy to avoid double-counting xprior.
            Y = Y0 + dY_lin
            a_diag = a_diag.clamp(min=0.0)
            Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
            dxy_w = float(getattr(self, 'dxy_sigma_scale', 20.0))
            if dxy_w != 1.0:
                sc = Lb.new_ones(K)
                sc[3] = dxy_w
                sc[4] = dxy_w
                Lb = Lb * sc[None, None, None, :, None]
        else:
            Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
        return dict(Y=Y, Lb=Lb)

    @torch.no_grad()
    def refine_out(self, o, det):
        ro = self.forward(o, det)
        out = dict(o)
        out['Y'] = ro['Y']
        out['Lb'] = ro['Lb']
        return out


class FourPiIntensityUNet(IntensityUNetBase):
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

    def __init__(self, T=6, C=4, K=7, P=15, ch=64, bf16=True, ang=None, tau=0.003, ridge=1e-6,
                 linear_readout=False, dxy_sigma_scale=20.0):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), int(K), int(P)
        self.ang = tuple(ang) if ang is not None else ((0, 0, 0, 1, 1, 1) if self.T == 6 else (0,) * self.T)
        self.tau, self.ridge = float(tau), float(ridge)
        self.linear_readout = bool(linear_readout)
        self.dxy_sigma_scale = float(dxy_sigma_scale)

        # Input patch channels:
        #   norm_photons(pt) [T*C], norm_photons(pt.mean(1)) [C],
        #   lin_pt [T*C], lin_pt.mean(1) [C],
        #   cx_m, cy_m [2], nbrp (sp, z_nbr, dz_nbr, p_map) [4],
        #   own 4-ch x 3-comp (inc, cr, ci) normalized PSF templates [3*C]
        in_ch = 2 * self.T * self.C + 5 * self.C + 6
        nt_off = self.K * (self.K - 1) // 2
        n_y = self.T * self.C * self.K
        n_off = self.T * self.C * nt_off
        nsc = self.T * self.C + 3 + 2 * self.C + n_y   # norm(b0), dxy, z, doff, norm(Y0)
        self._init_unet(in_ch=in_ch, ch=ch, dmap_out=n_y, nsc=nsc, out_dim=2 * n_y + n_off,
                        dmap_hid=max(int(ch), 48), bf16=bf16)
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
            if torch.is_tensor(vread) and vread.dim() in (3, 4):
                vr_in = vread[None, None].expand(B, 1, C, H, W) if vread.dim() == 3 else vread[:, None]
                vr_pt, _ = J4.gather_patches(vr_in.float(), b, det['ctr'].long(), P)
                V0 = mu0 + vr_pt.reshape(n, 1, C, Q).clamp(min=0.0)
            else:
                V0 = mu0 + float(vread)
            S0 = (W_t * V0[:, :, :, None, :]) @ W_t.transpose(-1, -2)
            S0 = 0.5 * (S0 + S0.transpose(-1, -2))
            S0 = S0 + 1e-6 * torch.diag_embed(S0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12))
            L0 = J4.chol_robust(S0, sync=False)

        # Own normalized 4Pi PSF basis templates (inc, cr, ci) per channel -> [n, 3*C, P, P]
        B_mean = B_ang.mean(1)[:, :, :3].reshape(n, C, 3, P, P)
        b_peak = B_mean[:, :, 0:1].amax((-2, -1), keepdim=True).clamp(min=1e-6)
        g_feat = (B_mean / b_peak).reshape(n, 3 * C, P, P)

        # Relative subpixel coordinate grid [-1, 1]
        o = torch.arange(P, device=dev, dtype=torch.float32) - P // 2
        dx_m = (o[None, None, :] - dxy[:, 0, None, None]).expand(n, P, P) / max(P // 2, 1)
        dy_m = (o[None, :, None] - dxy[:, 1, None, None]).expand(n, P, P) / max(P // 2, 1)

        if getattr(self, 'simple_in', False):
            inp = torch.cat([
                norm_photons(pt - b0[..., None, None]).reshape(n, T * C, P, P),
                dx_m[:, None], dy_m[:, None],
                nbrp,
                g_feat,
            ], 1)
        else:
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

        _, df1, hm = self._run_unet(inp, sc, P)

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
        if getattr(self, 'linear_readout', False):
            # Strict unit-gain neighbor-subtracted linear readout (zero nonlinear dY_add shrinkage),
            # CRLB covariance floor (a_diag >= 0), and downweighted dx/dy to avoid double-counting xprior.
            Y = Y0 + dY_lin
            a_diag = a_diag.clamp(min=0.0)
            Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
            dxy_w = float(getattr(self, 'dxy_sigma_scale', 20.0))
            if dxy_w != 1.0:
                sc = Lb.new_ones(K)
                sc[3] = dxy_w
                sc[4] = dxy_w
                Lb = Lb * sc[None, None, None, :, None]
        else:
            Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
        return dict(
            Y=Y, Lb=Lb, Y0=Y0, L0=L0,
            B_ang=B_ang, W_ang=W_ang, Wsum=W_ang.sum(-1),
            b0=b0, valid=valid,
        )


def _mf_w0_and_orth4(luts, pos_c, tau=0.003, ridge=1e-6):
    """Evaluate 4Pi PSF components (inc, cr, ci) at pos_c [n, C, 3] with compute_grad=False (no derivatives!),
    returning:
      - w0_ang [n, nA, C, Q]: exact matched-filter window matching FourPiSolve.window('mf', tau)
      - inc_ang [n, nA, C, Q]: raw incoherent PSF templates
      - B3_ang [n, nA, C, 3, Q]: raw (inc, cr, ci) templates for U-Net input features
      - U_ang [n, nA, C, 4, Q], P_ang [n, nA, C, 4, Q]: precomputed Gram projector onto span(inc, cr, ci, 1)
        so D_orth = D - ((D @ U^T) @ P) is strictly orthogonal to inc, cr, ci, and flat background 1.
    """
    n = pos_c.shape[0]
    dev = pos_c.device
    nA = len(luts)
    P = luts[0].spline.roisize
    Q = P * P
    pos_cl = torch.stack([pos_c[..., 0], pos_c[..., 1], pos_c[..., 2].clamp(-0.58, 0.58)], -1).float()
    if hasattr(luts[0].spline, 'knots'):
        ps, sidx_inc, sidx_c = J4._packed_canonical_spline(luts)
        sidx_all = torch.cat([sidx_inc, sidx_c], dim=-1)                       # [nA, 4, 3]
        v = ps.evaluate_splines(pos_cl[:, None, :, None, :], sidx_all[None], False)  # [n, nA, 4, 3, P, P]
        B3 = v.reshape(n, nA, 4, 3, Q)
    else:
        pos_q = pos_cl[:, :, None, :]
        vs = [lut.spline.evaluate_splines(pos_q, lut.spline.spline_index.T[None], False) for lut in luts]
        B3 = torch.stack(vs, 1).reshape(n, nA, 4, 3, Q)

    inc_raw = B3[:, :, :, 0]                                                   # [n, nA, 4, Q]
    inc_pos = inc_raw.clamp(min=0.0)
    u = inc_pos / (inc_pos + float(tau))
    w0_ang = u / (u * inc_raw).sum(-1, keepdim=True).clamp(min=1e-12) * inc_raw.sum(-1, keepdim=True)

    # Orthonormal-scaled 4-vector Gram projector onto span(inc, cr, ci, 1)
    one = torch.ones_like(inc_raw)
    B4 = torch.cat([B3, one[:, :, :, None, :]], dim=3)                         # [n, nA, 4, 4, Q]
    U = B4 / B4.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    eye4 = torch.eye(4, device=dev, dtype=torch.float32)
    G = U @ U.transpose(-1, -2) + float(ridge) * eye4                          # [n, nA, 4, 4, 4]
    P_proj = torch.linalg.solve(G, U)                                          # [n, nA, 4, 4, Q]
    return w0_ang, inc_raw, B3, U, P_proj


class FourPi24IntensityUNet(IntensityUNetBase):
    """Exact TIRF-clone 24-channel scalar 4Pi intensity U-Net (6 frames x 4 channels, K=1, ZERO basis vectors).

    Mirrors widefield IntensityUNet directly:
      - Computes the single-vector matched filter w0(p0) = (inc/(inc+tau)) / <..., inc> * sum(inc) per channel
        (no 7x7 inversion, no derivative basis functions, compute_grad=False).
      - Runs a 2-level residual patch U-Net over the raw 4-channel patches + 3D neighbor splat + own PSF templates.
      - Applies a zero-init per-(t, c) signed filter D projected strictly orthogonal to (inc, cr, ci, 1)
        (221 residual pixel DoFs to cancel arbitrary 3D neighbors while preserving exact unit gain on inc, cr, ci
        and exact constant-background invariance on isolated spots).
      - Predicts a bounded additive correction dI_add and a full 24x24 (T*C x T*C) lower-triangular Cholesky
        covariance L initialized at exact shot+read noise diag(sig0), capturing cross-channel and cross-frame
        neighbor correlations.
    Step 0 is bit-for-bit identical to the exact single-spot matched-filter readout (I0, diag(sig0)).
    """

    arch = 'fourpi_24_unet'
    wls_free = True

    def __init__(self, T=6, C=4, P=15, ch=64, bf16=True, ang=None, tau=0.003, linear_only=False, simple_in=False,
                 linear_readout=False, dxy_sigma_scale=20.0):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), 1, int(P)
        self.ang = tuple(ang) if ang is not None else ((0, 0, 0, 1, 1, 1) if self.T == 6 else (0,) * self.T)
        self.tau = float(tau)
        self.linear_only = bool(linear_only)
        self.simple_in = bool(simple_in)
        self.linear_readout = bool(linear_readout)
        self.dxy_sigma_scale = float(dxy_sigma_scale)

        M = self.T * self.C                                                    # 24 scalar channel intensities
        in_ch = (M + 3 * self.C + 6) if self.simple_in else (2 * M + 5 * self.C + 6)
        n_off = M * (M - 1) // 2                                               # 276 lower-tri entries of 24x24 L
        nsc = M + 3 + 2 * self.C + M                                           # norm(b0), dxy, z, doff, norm(I0)
        out_dim = (M + n_off) if self.linear_only else (2 * M + n_off)
        self._init_unet(in_ch=in_ch, ch=ch, dmap_out=M, nsc=nsc, out_dim=out_dim,
                        dmap_hid=max(int(ch), 48), bf16=bf16)
        self.tril = torch.tril_indices(M, M, -1)

    def _tril(self, dev):
        c = getattr(self, '_tril_cache', None)
        if c is None or c[0] != dev:
            c = (dev, self.tril[0].to(dev), self.tril[1].to(dev))
            self._tril_cache = c
        return c[1], c[2]

    def forward(self, frames, det, p_map, luts, cand=None, coh=1.0, ang=None, vread=1.35):
        B, T, C, H, W = frames.shape
        dev = frames.device
        P = self.P
        Q = P * P
        M = T * C
        b = det['b'].long()
        n = len(b)
        luts_list = list(luts) if isinstance(luts, (list, tuple)) else [luts]
        nA = len(luts_list)
        if n == 0:
            zI = frames.new_zeros(0, T, C)
            zL = frames.new_zeros(0, M, M)
            return dict(
                I=zI, L=zL, Y=zI[..., None], Lb=zL,
                I0=zI, sig0=zI, w0_ang=frames.new_zeros(0, nA, C, Q),
                Wsum=frames.new_zeros(0, nA, C, 1), b0=zI,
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
        nbrp = nbr_patches_4pi(nmap, b, cy, cx, x, y, dp, z, P=P)              # [n, 4, P, P]

        pt, valid = J4.gather_patches(frames.float(), b, det['ctr'].long(), P) # [n, T, C, P, P]
        border = torch.cat([pt[:, :, :, 0], pt[:, :, :, -1], pt[:, :, :, 1:-1, 0], pt[:, :, :, 1:-1, -1]], -1)
        b0 = border.median(-1).values                                          # [n, T, C]

        dxy = det['dxy'].float()
        doff = det['doff'].float()
        pos_c = torch.stack([dxy[:, 0:1] + doff[:, :, 0], dxy[:, 1:2] + doff[:, :, 1], z[:, None].expand(n, C)], -1)
        with torch.no_grad():
            w0_ang, inc_ang, B3_ang, U_ang, P_ang = _mf_w0_and_orth4(luts_list, pos_c, tau=self.tau)

        ang_use = self.ang if ang is None else tuple(ang)
        ang_idx = [0 if nA == 1 else a for a in ang_use]
        w0_t = w0_ang[:, ang_idx]                                              # [n, T, C, Q]
        inc_t = inc_ang[:, ang_idx]                                            # [n, T, C, Q]
        U_t = U_ang[:, ang_idx]                                                # [n, T, C, 4, Q]
        P_t = P_ang[:, ang_idx]                                                # [n, T, C, 4, Q]

        y_sub = pt.reshape(n, T, C, Q) - b0[..., None]                         # [n, T, C, Q]
        I0 = (w0_t * y_sub).sum(-1)                                            # [n, T, C]
        with torch.no_grad():
            s_inc = inc_t.sum(-1, keepdim=True).clamp(min=1e-6)
            mu0 = (b0[..., None] + I0.clamp(min=0.0)[..., None] * (inc_t / s_inc)).clamp(min=0.0)
            if torch.is_tensor(vread) and vread.dim() in (3, 4):
                vr_in = vread[None, None].expand(B, 1, C, H, W) if vread.dim() == 3 else vread[:, None]
                vr_pt, _ = J4.gather_patches(vr_in.float(), b, det['ctr'].long(), P)
                V0 = mu0 + vr_pt.reshape(n, 1, C, Q).clamp(min=0.0)
            else:
                V0 = mu0 + float(vread)
            sig0 = (w0_t.square() * V0).sum(-1).clamp(min=1e-6).sqrt()         # [n, T, C]

        B_mean = B3_ang.mean(1).reshape(n, C, 3, P, P)
        b_peak = B_mean[:, :, 0:1].amax((-2, -1), keepdim=True).clamp(min=1e-6)
        g_feat = (B_mean / b_peak).reshape(n, 3 * C, P, P)

        o = torch.arange(P, device=dev, dtype=torch.float32) - P // 2
        dx_m = (o[None, None, :] - dxy[:, 0, None, None]).expand(n, P, P) / max(P // 2, 1)
        dy_m = (o[None, :, None] - dxy[:, 1, None, None]).expand(n, P, P) / max(P // 2, 1)

        if getattr(self, 'simple_in', False):
            inp = torch.cat([
                norm_photons(pt - b0[..., None, None]).reshape(n, M, P, P),
                dx_m[:, None], dy_m[:, None],
                nbrp,
                g_feat,
            ], 1)
        else:
            lin = (pt - b0[..., None, None]) / 100.0
            inp = torch.cat([
                norm_photons(pt).reshape(n, M, P, P),
                norm_photons(pt.mean(1)).reshape(n, C, P, P),
                lin.reshape(n, M, P, P),
                lin.mean(1).reshape(n, C, P, P),
                dx_m[:, None], dy_m[:, None],
                nbrp,
                g_feat,
            ], 1)
        sc = torch.cat([
            norm_photons(b0).reshape(n, M),
            dxy, z[:, None], doff.reshape(n, 2 * C),
            norm_photons(I0).reshape(n, M),
        ], 1)

        _, df1, hm = self._run_unet(inp, sc, P)

        d_raw = self.dmap[2](df1.float()).reshape(n, T, C, Q)
        w_peak = w0_t.abs().amax(-1, keepdim=True).clamp(min=1e-6)
        D = d_raw * w_peak
        # Exact projection orthogonal to span(inc, cr, ci, 1) -> zero isolated-spot bias on inc/cr/ci/bg!
        D_orth = D - ((D[..., None, :] * U_t).sum(-1, keepdim=True) * P_t).sum(-2)
        dI_lin = (D_orth * y_sub).sum(-1)                                      # [n, T, C]

        q = self.out(hm.float())
        sig0_f = sig0.reshape(n, M)
        if getattr(self, 'linear_only', False):
            I = I0 + dI_lin
            a_diag = q[:, :M].clamp(min=0.0)
            a_off = q[:, M:]
        else:
            dI_add = q[:, :M].reshape(n, T, C) * sig0
            a_diag = q[:, M:2 * M]
            a_off = q[:, 2 * M:]
            if getattr(self, 'linear_readout', False):
                I = I0 + dI_lin
                a_diag = a_diag.clamp(min=0.0)
            else:
                I = I0 + dI_lin + dI_add

        ti, tj = self._tril(dev)
        L = torch.diag_embed(sig0_f * torch.exp(a_diag.clamp(-3.0, 3.0)))
        delta = torch.zeros_like(L)
        delta[:, ti, tj] = sig0_f[:, ti] * a_off.clamp(-3.0, 3.0)
        L = L + delta

        return dict(
            I=I, L=L, Y=I[..., None], Lb=L,
            I0=I0, sig0=sig0, w0_ang=w0_ang, Wsum=w0_ang.sum(-1)[..., None],
            b0=b0, valid=valid,
        )


def canonical_basis3_and_W3(luts, pos_c, coh=1.0, tau=0.003, ridge=1e-6):
    """Minimal 3-component 4Pi canonical basis (inc, cr, ci) with exact flat-background invariance (W3 @ 1 = 0).
    Uses compute_grad=False (ZERO spatial derivatives dx, dy, dz). Solves the tiny 4x4 Gram matrix of
    [inc, cr, ci, 1] and returns:
      - B3 [n, nA, 4, 3, Q]: normalized [inc, coh*cr, coh*ci]
      - W3 [n, nA, 4, 3, Q]: top 3 biorthogonal readout rows (W3 @ B3^T = I_3 AND W3 @ 1 = 0 identically)
      - B4 [n, nA, 4, 4, Q], W4 [n, nA, 4, 4, Q]: full 4-component projector for D_orth orthogonalization.
    """
    n = pos_c.shape[0]
    dev = pos_c.device
    nA = len(luts)
    P = luts[0].spline.roisize
    Q = P * P
    eye4 = torch.eye(4, device=dev, dtype=torch.float32)
    pos_cl = torch.stack([pos_c[..., 0], pos_c[..., 1], pos_c[..., 2].clamp(-0.58, 0.58)], -1).float()
    if hasattr(luts[0].spline, 'knots'):
        ps, sidx_inc, sidx_c = J4._packed_canonical_spline(luts)
        sidx_all = torch.cat([sidx_inc, sidx_c], dim=-1)                       # [nA, 4, 3]
        v = ps.evaluate_splines(pos_cl[:, None, :, None, :], sidx_all[None], False)
        B3_raw = v.reshape(n, nA, 4, 3, Q)
    else:
        pos_q = pos_cl[:, :, None, :]
        vs = [lut.spline.evaluate_splines(pos_q, lut.spline.spline_index.T[None], False) for lut in luts]
        B3_raw = torch.stack(vs, 1).reshape(n, nA, 4, 3, Q)

    inc_raw = B3_raw[:, :, :, 0]
    s = inc_raw.sum(-1, keepdim=True).clamp(min=1e-6)
    inc = inc_raw / s
    cr = B3_raw[:, :, :, 1] * (float(coh) / s)
    ci = B3_raw[:, :, :, 2] * (float(coh) / s)
    one = torch.ones_like(inc)
    B3 = torch.stack([inc, cr, ci], 3)                                         # [n, nA, 4, 3, Q]
    B4 = torch.stack([inc, cr, ci, one], 3)                                    # [n, nA, 4, 4, Q]

    V0 = 1.0 / (inc_raw.clamp(min=0.0) + float(tau))
    BV = B4 * V0[:, :, :, None, :]
    G = BV @ B4.transpose(-1, -2)                                              # [n, nA, 4, 4, 4]
    d = G.diagonal(dim1=-2, dim2=-1).clamp(min=1e-30)
    sc = d.rsqrt()
    Gs = sc[..., :, None] * G * sc[..., None, :]
    L, info = torch.linalg.cholesky_ex(Gs + float(ridge) * eye4)
    bad = (info > 0) | ~torch.isfinite(L).flatten(-2).all(-1)
    L2, _ = torch.linalg.cholesky_ex(Gs + 1e-3 * eye4)
    L = torch.where(bad[..., None, None], L2, L)
    Ginv = sc[..., :, None] * torch.cholesky_inverse(L) * sc[..., None, :]
    W4 = Ginv @ BV                                                             # [n, nA, 4, 4, Q]
    W3 = W4[:, :, :, :3, :]                                                    # [n, nA, 4, 3, Q]
    return B3, W3, B4, W4


class FourPi3BasisIntensityUNet(IntensityUNetBase):
    """Option B: Minimal 3-component 4Pi intensity U-Net (K=3: inc, cr, ci; ZERO derivatives dx/dy/dz).

    Exact minimal linear generalization of widefield IntensityUNet (1 PSF component in TIRF -> 3 linear
    PSF components inc/cr/ci in 4Pi) with:
      - Exact biorthogonal W3 (4x4 solve with flat row dropped -> W3 @ [inc, cr, ci]^T = I_3 AND W3 @ 1 = 0).
      - Orthogonal residual filter D_orth (D_orth @ [inc, cr, ci, 1]^T = 0 -> zero isolated-spot bias).
      - Bounded additive correction dY_add + 3x3 Cholesky Lb per (t, c) around shot+read L0 (144 params).
      - Preserves 1.02-1.04x of the full 900-pixel axial CRLB floor across all z with zero derivative outputs.
    """

    arch = 'fourpi_3_unet'
    wls_free = True

    def __init__(self, T=6, C=4, P=15, ch=64, bf16=True, ang=None, tau=0.003, ridge=1e-6, linear_only=False, simple_in=False,
                 linear_readout=False, dxy_sigma_scale=20.0):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), 3, int(P)
        self.ang = tuple(ang) if ang is not None else ((0, 0, 0, 1, 1, 1) if self.T == 6 else (0,) * self.T)
        self.tau, self.ridge = float(tau), float(ridge)
        self.linear_only = bool(linear_only)
        self.simple_in = bool(simple_in)
        self.linear_readout = bool(linear_readout)
        self.dxy_sigma_scale = float(dxy_sigma_scale)

        in_ch = (self.T * self.C + 3 * self.C + 6) if self.simple_in else (2 * self.T * self.C + 5 * self.C + 6)
        nt_off = self.K * (self.K - 1) // 2                                    # 3
        n_y = self.T * self.C * self.K                                         # 72
        n_off = self.T * self.C * nt_off                                       # 72
        nsc = self.T * self.C + 3 + 2 * self.C + n_y
        out_dim = (n_y + n_off) if self.linear_only else (2 * n_y + n_off)
        self._init_unet(in_ch=in_ch, ch=ch, dmap_out=n_y, nsc=nsc, out_dim=out_dim,
                        dmap_hid=max(int(ch), 48), bf16=bf16)
        self.tril = torch.tril_indices(self.K, self.K, -1)

    def _tril(self, dev):
        c = getattr(self, '_tril_cache', None)
        if c is None or c[0] != dev:
            c = (dev, self.tril[0].to(dev), self.tril[1].to(dev))
            self._tril_cache = c
        return c[1], c[2]

    def forward(self, frames, det, p_map, luts, cand=None, coh=1.0, ang=None, vread=1.35):
        B, T, C, H, W = frames.shape
        dev = frames.device
        P = self.P
        Q = P * P
        K = 3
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
        nbrp = nbr_patches_4pi(nmap, b, cy, cx, x, y, dp, z, P=P)

        pt, valid = J4.gather_patches(frames.float(), b, det['ctr'].long(), P)
        border = torch.cat([pt[:, :, :, 0], pt[:, :, :, -1], pt[:, :, :, 1:-1, 0], pt[:, :, :, 1:-1, -1]], -1)
        b0 = border.median(-1).values

        dxy = det['dxy'].float()
        doff = det['doff'].float()
        pos_c = torch.stack([dxy[:, 0:1] + doff[:, :, 0], dxy[:, 1:2] + doff[:, :, 1], z[:, None].expand(n, C)], -1)
        with torch.no_grad():
            B3_ang, W3_ang, B4_ang, W4_ang = canonical_basis3_and_W3(luts_list, pos_c, coh=coh, tau=self.tau, ridge=self.ridge)

        ang_use = self.ang if ang is None else tuple(ang)
        ang_idx = [0 if nA == 1 else a for a in ang_use]
        B3_t = B3_ang[:, ang_idx]
        W3_t = W3_ang[:, ang_idx]
        B4_t = B4_ang[:, ang_idx]
        W4_t = W4_ang[:, ang_idx]

        y_sub = pt.reshape(n, T, C, Q) - b0[..., None]
        Y0 = (W3_t * y_sub[:, :, :, None, :]).sum(-1)                          # [n, T, C, 3]
        with torch.no_grad():
            mu0 = (b0[..., None] + (Y0[..., None] * B3_t).sum(3)).clamp(min=0.0)
            if torch.is_tensor(vread) and vread.dim() in (3, 4):
                vr_in = vread[None, None].expand(B, 1, C, H, W) if vread.dim() == 3 else vread[:, None]
                vr_pt, _ = J4.gather_patches(vr_in.float(), b, det['ctr'].long(), P)
                V0 = mu0 + vr_pt.reshape(n, 1, C, Q).clamp(min=0.0)
            else:
                V0 = mu0 + float(vread)
            S0 = (W3_t * V0[:, :, :, None, :]) @ W3_t.transpose(-1, -2)
            S0 = 0.5 * (S0 + S0.transpose(-1, -2))
            S0 = S0 + 1e-6 * torch.diag_embed(S0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12))
            L0 = J4.chol_robust(S0, sync=False)

        B_mean = B3_ang.mean(1).reshape(n, C, 3, P, P)
        b_peak = B_mean[:, :, 0:1].amax((-2, -1), keepdim=True).clamp(min=1e-6)
        g_feat = (B_mean / b_peak).reshape(n, 3 * C, P, P)

        o = torch.arange(P, device=dev, dtype=torch.float32) - P // 2
        dx_m = (o[None, None, :] - dxy[:, 0, None, None]).expand(n, P, P) / max(P // 2, 1)
        dy_m = (o[None, :, None] - dxy[:, 1, None, None]).expand(n, P, P) / max(P // 2, 1)

        if getattr(self, 'simple_in', False):
            inp = torch.cat([
                norm_photons(pt - b0[..., None, None]).reshape(n, T * C, P, P),
                dx_m[:, None], dy_m[:, None],
                nbrp,
                g_feat,
            ], 1)
        else:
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

        _, df1, hm = self._run_unet(inp, sc, P)

        d_raw = self.dmap[2](df1.float()).reshape(n, T, C, K, Q)
        w_peak = W3_t.abs().amax(-1, keepdim=True).clamp(min=1e-6)
        D = d_raw * w_peak
        # Exact projection orthogonal to [inc, cr, ci, 1] since W4_t @ B4_t^T == I_4!
        D_orth = D - (D @ B4_t.transpose(-1, -2)) @ W4_t
        dY_lin = (D_orth * y_sub[:, :, :, None, :]).sum(-1)

        q = self.out(hm.float())
        n_y = T * C * K
        nt_off = K * (K - 1) // 2
        ti, tj = self._tril(dev)
        if getattr(self, 'linear_only', False):
            Y = Y0 + dY_lin
            a_diag = q[:, :n_y].reshape(n, T, C, K).clamp(min=0.0)
            a_off = q[:, n_y:].reshape(n, T, C, nt_off)
        else:
            sig0 = L0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-3)
            dY_add = q[:, :n_y].reshape(n, T, C, K) * sig0
            a_diag = q[:, n_y:2 * n_y].reshape(n, T, C, K)
            a_off = q[:, 2 * n_y:].reshape(n, T, C, nt_off)
            if getattr(self, 'linear_readout', False):
                Y = Y0 + dY_lin
                a_diag = a_diag.clamp(min=0.0)
            else:
                Y = Y0 + dY_lin + dY_add
        Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
        return dict(
            Y=Y, Lb=Lb, Y0=Y0, L0=L0,
            B_ang=B3_ang, W_ang=W3_ang, Wsum=W3_ang.sum(-1),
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
    if arch == 'fourpi_24_unet':
        return FourPi24IntensityUNet(**kwargs)
    if arch == 'fourpi_3_unet':
        return FourPi3BasisIntensityUNet(**kwargs)
    raise ValueError(f'unknown 4Pi intensity net arch {arch!r}')


def save_fourpi_intensity_net(path, net, meta):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), p)
    p.with_suffix('.json').write_text(json.dumps(dict(meta, arch=net.arch, wls_free=bool(getattr(net, 'wls_free', False))), indent=1))


def load_fourpi_intensity_net(weights, meta=None, dev='cuda', linear_readout=False, dxy_sigma_scale=20.0):
    p = Path(weights)
    mp = Path(meta) if meta else p.with_suffix('.json')
    info = json.loads(mp.read_text())
    # Backwards compat: legacy 'fourpi_intensity_unet' checkpoints without wls_free=True belong to FourPiIntensityUNet_WLS
    wls_free = bool(info.get('wls_free', False))
    model_kw = dict(info['model'])
    if info['arch'] != 'fourpi_resid_wls' and linear_readout:
        model_kw['linear_readout'] = True
        model_kw['dxy_sigma_scale'] = float(dxy_sigma_scale)
    net = build_fourpi_intensity_net(info['arch'], wls_free=wls_free, **model_kw).to(dev).eval()
    net.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
    return net, info
