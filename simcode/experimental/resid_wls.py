"""ResidWLSNet (arch 'resid_wls'): the joint WLS intensity solve followed by a small correction network.

JointIntensitySolve fits all emitters of a window together (I_WLS, sig_WLS, mu_WLS, fitted_bg, V_WLS). A small CNN
(139,593 parameters with the default arguments) then predicts, all zero-initialised so that step 0 equals WLS exactly:
  - a signed per-frame filter D_t orthogonal to the emitter PSF (D_t . g = 0) applied to the WLS image residual
    (Y - mu_WLS), which keeps unit intensity slope on isolated spots while cancelling neighbour crosstalk, bad pixels
    and PSF mismatch;
  - a shot-noise-scaled additive offset c * dI;
  - a full T x T lower-triangular Cholesky covariance L, starting at diag(sig_WLS).

Kept for its joint solve, as an experiment and for comparisons. The default intensity model is IntensityUNet
(simcode.intensity_solve.emitter_net); build and load this one through build_intensity_net / load_intensity_net there.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, extract_patches, norm_photons
from simcode.intensity_solve import templates as PI
from simcode.intensity_solve.unet_base import _crop_center


class ResidWLSNet(nn.Module):
    """Thin residual-over-WLS per-emitter intensity refiner (139,593 params by default). Zero-initialized: step 0 = exact WLS."""

    arch = 'resid_wls'

    def __init__(self, T=6, P=15, ch=32, nblk=3, bf16=True):
        super().__init__()
        self.T = int(T)
        self.P = int(P)
        self.ch = int(ch)
        self.nblk = int(nblk)
        self.bf16 = bool(bf16)
        in_ch = 3 * self.T + 4  # res_norm (T), iso_norm (T), nbr_norm (T), g_norm (1), ve_log (1), cx (1), cy (1)
        self.cin = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.blk = nn.Sequential(*[ResBlock(ch, 1 + (i % 2)) for i in range(nblk)])
        self.dmap = nn.Sequential(nn.Conv2d(ch, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, self.T, 1))
        nn.init.zeros_(self.dmap[-1].weight)
        nn.init.zeros_(self.dmap[-1].bias)
        self.down = nn.Sequential(
            nn.Conv2d(ch, ch, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(3),
        )
        # scalar inputs: norm(I_wls) [T], log(sig_wls) [T], norm(bg_t) [T], off [2], z [1], log1p(vif) [T], ovl [T]
        nsc = 5 * self.T + 3
        self.mlp = nn.Sequential(nn.Linear(ch * 9 + nsc, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        nt = self.T * (self.T + 1) // 2  # diag (T) + lower off-diag (T*(T-1)/2)
        self.out = nn.Linear(128, self.T + nt)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.tril = torch.tril_indices(self.T, self.T, -1)

    def _diag_idx(self, dev):
        c = getattr(self, '_idx_cache', None)
        if c is None or c[0] != dev:
            c = (dev, torch.arange(self.T, device=dev), self.tril[0].to(dev), self.tril[1].to(dev))
            self._idx_cache = c
        return c[1:]

    def forward(self, frames, det, o_wls, g_stamps):
        """frames [B, T, H, W], det dict (b, x, y, z, ...), o_wls from JointIntensitySolve(..., extra=True),
        g_stamps [n, 1 or T, S, S] (normalized PSF templates from o0['stamps']).
        Returns dict(I [n, T], L [n, T, T], sig [n, T], bg_t [n, T], dI [n, T])."""
        B, T, H, W = frames.shape
        dev = frames.device
        b = det['b'].long()
        n = len(b)
        if n == 0:
            z0 = frames.new_zeros(0, T)
            return dict(I=z0, L=frames.new_zeros(0, T, T), sig=z0, bg_t=z0, dI=z0)

        P = self.P
        x, y, z = det['x'].float(), det['y'].float(), det['z'].float()
        cx, cy, off = PI.patch_centres(x, y, H, W)
        I_wls = o_wls['I'].float()
        sig_wls = o_wls['sig'].float().clamp(min=1e-3)
        bg_t = o_wls['bg_t'].float()
        vif = o_wls['vif'].float().clamp(min=1.0)
        ovl = o_wls['overlap'].float().clamp(min=0.0)

        mu_img = o_wls['mu'].float().reshape(B, T, H, W)
        V_img = o_wls['V'].float().reshape(B, T, H, W).clamp(min=1e-3)
        fbg_img = o_wls['fitted_bg'].float().reshape(B, T, H, W)
        ve_img = o_wls['ve_ratio'].float().reshape(B, 1, H, W)

        res_img = frames.float() - mu_img
        res_p = extract_patches(res_img, b, cy, cx, P)                               # [n, T, P, P]
        V_p = extract_patches(V_img, b, cy, cx, P).clamp(min=1e-3)
        res_norm = (res_p / V_p.sqrt()).clamp(-10.0, 10.0)

        g_p = _crop_center(g_stamps.float(), P)                                      # [n, 1 or T, P, P]
        if g_p.dim() == 3:
            g_p = g_p[:, None]
        own_sig = I_wls[:, :, None, None] * g_p                                      # [n, T, P, P]
        iso_p = res_p + own_sig                                                      # isolated emitter signal
        nbr_p = (extract_patches(mu_img - fbg_img, b, cy, cx, P) - own_sig).clamp(min=0.0)
        ve_p = torch.log1p(extract_patches(ve_img, b, cy, cx, P).clamp(min=0.0))     # [n, 1, P, P]

        g_mean = g_p.mean(1, keepdim=True)
        g_norm = g_mean / g_mean.amax((2, 3), keepdim=True).clamp(min=1e-6)

        o = torch.arange(P, device=dev, dtype=torch.float32) - P // 2
        dx_m = (o[None, None, :] - off[:, 0, None, None]).expand(n, P, P) / max(P // 2, 1)
        dy_m = (o[None, :, None] - off[:, 1, None, None]).expand(n, P, P) / max(P // 2, 1)

        inp = torch.cat([res_norm, norm_photons(iso_p), norm_photons(nbr_p), g_norm, ve_p, dx_m[:, None], dy_m[:, None]], 1)
        sc = torch.cat([
            norm_photons(I_wls),
            torch.log(sig_wls.clamp(min=1.0)),
            norm_photons(bg_t),
            off,
            z[:, None],
            torch.log1p(vif),
            ovl.clamp(max=10.0),
        ], 1)

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and frames.is_cuda):
            hmap = self.blk(F.gelu(self.cin(inp)))
            d1 = F.gelu(self.dmap[0](hmap))
            h = self.down(hmap).flatten(1)
            hm = self.mlp(torch.cat([h, sc], 1))

        d_raw = self.dmap[2](d1.float())                                             # [n, T, P, P]
        q = self.out(hm.float())                                                     # [n, T + nt]

        # Orthogonal signed filter over WLS residual: D_t . g = 0 => exact unit gain on isolated spots
        gg = (g_p * g_p).sum((2, 3), keepdim=True).clamp(min=1e-12)
        w0_peak = (g_p / gg).amax((2, 3), keepdim=True)
        D = d_raw * w0_peak
        D = D - ((D * g_p).sum((2, 3), keepdim=True) / gg) * g_p
        dI_lin = (D * res_p).sum((2, 3))                                             # [n, T]

        c_scale = sig_wls.clamp(min=3.0)
        dI_add = c_scale * q[:, :T]
        dI = dI_lin + dI_add
        I = I_wls + dI

        ld = q[:, T:2 * T]
        od = q[:, 2 * T:]
        L = torch.zeros(n, T, T, device=dev, dtype=torch.float32)
        ar, t0, t1 = self._diag_idx(dev)
        L[:, ar, ar] = sig_wls * torch.exp(ld.clamp(-3.0, 3.0))
        L[:, t0, t1] = c_scale.mean(1, keepdim=True) * od
        sig = (L * L).sum(-1).sqrt()
        return dict(I=I, L=L, sig=sig, bg_t=bg_t, dI=dI)
