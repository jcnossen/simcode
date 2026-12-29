"""Per-emitter neural intensity estimator on top of a frozen DetectorNet (widefield / TIRF):

  IntensityUNet (arch 'intensity_unet', the default model): per-emitter residual U-Net, no WLS pass. Predicts
  per-frame intensities I_0..I_{T-1}, local per-frame background bg_t and a full T x T Cholesky factor L from a
  P x P patch + neighbor splat of the OTHER DetectorNet candidates, using the exact unit-gain readout w_t . g = 1
  (positive modulated template w + orthogonal signed residual D_t).

build_intensity_net / save_intensity_net / load_intensity_net also build and load the experimental ResidWLSNet
(arch 'resid_wls', joint WLS solve + zero-initialised correction network), which lives in simcode.experimental.resid_wls.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from simcode.layers.blocks import extract_patches, norm_photons
from . import templates as PI
from .unet_base import (
    IntensityUNetBase,
    SIG_SPLAT,
    _OFFS,
    _crop_center,
    nbr_splat_map,
    nbr_splat_patches,
    own_stamp,
)

NBR_PMIN = 0.2


def nbr_map(p_map, b, iy, ix, x, y, p):
    """Detector probability map p_map [B, H, W] and candidates (b, iy, ix, x, y, p) -> [B, 2, H, W]:
    channel 0 = Gaussian splat (sigma 0.5 px) of all candidates weighted by p, channel 1 = p_map."""
    return nbr_splat_map(p_map, b, iy, ix, x, y, p, z=None)


def nbr_patches(nbr, b, iy, ix, x, y, p, P=21):
    """Crop neighbor maps [B, 2, H, W] at (b, iy, ix) and subtract each candidate's own splat."""
    return nbr_splat_patches(nbr, b, iy, ix, x, y, p, P=P, z=None)


class IntensityUNet(IntensityUNetBase):
    """Per-emitter 2-level residual U-Net intensity estimator (~900k params, no WLS pass).

    Pads the P x P patch (default 21 x 21) to a multiple of 4 (24 x 24) for a clean 2-level U-Net
    encoder-decoder with skip connections, crops back to P x P, and applies the exact unit-gain
    readout w_t . g = 1 (positive template modulation + orthogonal signed per-frame filter D_t),
    local per-frame background bg_t, bounded residual c * dI, and full T x T Cholesky covariance L.
    """

    arch = 'intensity_unet'

    def __init__(self, T=6, P=21, ch=48, bf16=True, use_rn=False, linear_only=False):
        super().__init__()
        self.T = int(T)
        self.P = int(P)
        self.use_rn = bool(use_rn)
        self.linear_only = bool(linear_only)
        if self.linear_only:
            # Stripped-down unified linear estimator:
            #   norm(pt - b0) [T], cx, cy [2], nbr [2], g_norm [1][, log1p(rn2)]
            #   NO duplicate mean/lin inputs, NO wmap, NO dbg, NO dI_add, strict a_diag >= 0 CRLB floor.
            in_ch = self.T + (6 if self.use_rn else 5)
            nsc = self.T + 3 + self.T   # norm(b0) [T], off [2], z [1], norm(I0) [T]
            nt = self.T * (self.T + 1) // 2
            self._init_unet(in_ch=in_ch, ch=ch, dmap_out=self.T, nsc=nsc, out_dim=nt,
                            dmap_hid=32, bf16=bf16, with_wmap=False)
        else:
            in_ch = 2 * self.T + (8 if self.use_rn else 7)  # norm(pt), norm(mean), lin, lin_mean, cx, cy, nbr(2), g_norm[, log1p(rn2)]
            nsc = self.T + 3        # norm(b0) [T], off [2], z [1]
            nt = self.T * (self.T + 1) // 2
            self._init_unet(in_ch=in_ch, ch=ch, dmap_out=self.T, nsc=nsc, out_dim=self.T + nt + self.T,
                            dmap_hid=32, bf16=bf16, with_wmap=True)
        self.tril = torch.tril_indices(self.T, self.T, -1)

    def _diag_idx(self, dev):
        c = getattr(self, '_idx_cache', None)
        if c is None or c[0] != dev:
            c = (dev, torch.arange(self.T, device=dev), self.tril[0].to(dev), self.tril[1].to(dev))
            self._idx_cache = c
        return c[1:]

    def forward(self, frames, det, p_map, tmpl, cand=None, rn2=None):
        B, T, H, W = frames.shape
        dev = frames.device
        b = det['b'].long()
        n = len(b)
        if n == 0:
            z0 = frames.new_zeros(0, T)
            return dict(I=z0, L=frames.new_zeros(0, T, T), sig=z0, bg_t=z0, Ilin=z0)

        P = self.P
        if p_map.shape[-2:] != (H, W):
            s = p_map.shape[-1] // W
            p_map = F.max_pool2d(p_map[:, None].float(), s)[:, 0]

        cd = det if cand is None else cand
        cb = cd['b'].long()
        cx_c, cy_c, _ = PI.patch_centres(cd['x'].float(), cd['y'].float(), H, W)
        nmap = nbr_map(p_map, cb, cy_c, cx_c, cd['x'].float(), cd['y'].float(), cd['p'].float())

        x, y, z = det['x'].float(), det['y'].float(), det['z'].float()
        cx, cy, off = PI.patch_centres(x, y, H, W)
        pt = extract_patches(frames.float(), b, cy, cx, P)
        nbrp = nbr_patches(nmap, b, cy, cx, x, y, det['p'].float(), P=P)

        rn2_pt = None
        if self.use_rn:
            if rn2 is None:
                rn2_pt = frames.new_zeros(n, 1, P, P)
            elif torch.is_tensor(rn2) and rn2.dim() == 3:
                rn2_pt = extract_patches(rn2.float()[:, None], b, cy, cx, P)
            elif torch.is_tensor(rn2) and rn2.dim() == 2:
                rn2_pt = extract_patches(rn2.float()[None, None].expand(B, 1, H, W), b, cy, cx, P)
            else:
                val = float(rn2.item() if torch.is_tensor(rn2) else rn2)
                rn2_pt = frames.new_full((n, 1, P, P), max(val, 0.0))

        with torch.no_grad():
            g = tmpl(off, z)
        g = _crop_center(g.float(), P)
        g_2d = g.mean(1) if g.dim() == 4 else g
        g_norm = (g_2d / g_2d.amax((1, 2), keepdim=True).clamp(min=1e-6))[:, None]

        flat = pt.reshape(n, T, -1)
        border = torch.cat([pt[:, :, 0], pt[:, :, -1], pt[:, :, 1:-1, 0], pt[:, :, 1:-1, -1]], -1)
        b0 = border.median(-1).values
        lvl = b0.mean(1)[:, None, None, None]
        o = torch.arange(P, device=dev, dtype=torch.float32) - P // 2
        dx = o[None, None, :] - off[:, 0, None, None]
        dy = o[None, :, None] - off[:, 1, None, None]
        cx_m = dx.expand(n, P, P) / max(P // 2, 1)
        cy_m = dy.expand(n, P, P) / max(P // 2, 1)

        if getattr(self, 'linear_only', False):
            # Positive inverse-variance matched filter w0 on (y - b0) (exact unit gain on g, zero negative-ring
            # aberration loss!) + orthogonal signed residual filter D_orth perp to span(g, 1) (exact unit gain
            # AND exact constant-background invariance for D_orth!).
            Q = P * P
            g_flat = g_2d.reshape(n, Q)
            one_flat = torch.ones_like(g_flat)
            B2 = torch.stack([g_flat, one_flat], 1)                                  # [n, 2, Q]
            rn2_flat = rn2_pt[:, 0].reshape(n, Q).clamp(min=0.0) if self.use_rn else torch.zeros(n, Q, device=dev)
            iv = 1.0 / (b0.clamp(min=0.0).mean(1)[:, None] + rn2_flat + 1.0)         # [n, Q]
            g_iv = g_flat * iv
            w0 = g_iv / (g_iv * g_flat).sum(-1, keepdim=True).clamp(min=1e-12)       # [n, Q], w0 . g == 1
            BV = B2 * iv[:, None, :]                                                 # [n, 2, Q]
            G2 = BV @ B2.transpose(-1, -2)                                           # [n, 2, 2]
            det2 = (G2[:, 0, 0] * G2[:, 1, 1] - G2[:, 0, 1] * G2[:, 1, 0]).clamp(min=1e-18)
            W2 = torch.stack([
                (G2[:, 1, 1:2] * BV[:, 0] - G2[:, 0, 1:2] * BV[:, 1]) / det2[:, None],
                (-G2[:, 1, 0:1] * BV[:, 0] + G2[:, 0, 0:1] * BV[:, 1]) / det2[:, None],
            ], 1)                                                                    # [n, 2, Q]
            flat_sub = flat - b0[..., None]
            I0 = (w0[:, None, :] * flat_sub).sum(-1)                                 # [n, T]
            with torch.no_grad():
                mu0 = (b0[..., None] + I0.clamp(min=0.0)[..., None] * g_flat[:, None, :]).clamp(min=0.0)
                V0 = mu0 + rn2_flat[:, None, :]
                sig0 = (w0[:, None, :].square() * V0).sum(-1).clamp(min=1.0).sqrt()  # [n, T]

            parts = [norm_photons(pt - b0[..., None, None]), cx_m[:, None], cy_m[:, None], nbrp, g_norm]
            if self.use_rn:
                parts.append(torch.log1p(rn2_pt.clamp(min=0.0)) / 3.0)
            inp = torch.cat(parts, 1)
            sc = torch.cat([norm_photons(b0), off, z[:, None], norm_photons(I0)], 1)

            _, df1, hm = self._run_unet(inp, sc, P)
            d = self.dmap[2](df1.float()).reshape(n, T, Q)
            q = self.out(hm.float())

            D = d * w0.abs().amax(-1, keepdim=True)[:, None].clamp(min=1e-6)
            # Exact projection orthogonal to span(g, 1): since W2 @ B2^T == I_2, D_orth @ B2^T == 0 identically!
            D_orth = D - (D @ B2.transpose(-1, -2)) @ W2
            Ilin = I0 + (D_orth * flat_sub).sum(-1)

            a_diag = q[:, :T].clamp(min=0.0, max=3.0)
            a_off = q[:, T:].clamp(-3.0, 3.0)
            L = torch.zeros(n, T, T, device=dev, dtype=torch.float32)
            ar, t0, t1 = self._diag_idx(dev)
            L[:, ar, ar] = sig0 * torch.exp(a_diag)
            L[:, t0, t1] = sig0[:, t0] * a_off
            sig = (L * L).sum(-1).sqrt()
            return dict(I=Ilin, L=L, sig=sig, bg_t=b0, Ilin=Ilin)

        lin = (pt - lvl) / 100.0
        parts = [
            norm_photons(pt), norm_photons(pt.mean(1, keepdim=True)),
            lin, lin.mean(1, keepdim=True),
            cx_m[:, None], cy_m[:, None], nbrp, g_norm,
        ]
        if self.use_rn:
            parts.append(torch.log1p(rn2_pt.clamp(min=0.0)) / 3.0)
        inp = torch.cat(parts, 1)
        sc = torch.cat([norm_photons(b0), off, z[:, None]], 1)

        hmap, df1, hm = self._run_unet(inp, sc, P)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and frames.is_cuda):
            m1 = F.gelu(self.wmap[0](hmap))

        m = self.wmap[2](m1.float())[:, 0]
        d = self.dmap[2](df1.float())
        q = self.out(hm.float())

        if self.use_rn:
            iv = 1.0 / (b0.clamp(min=0.0).mean(1)[:, None, None] + rn2_pt[:, 0].clamp(min=0.0) + 1.0)
            g_iv = g_2d * iv
            gg_iv = (g_iv * g_2d).sum((1, 2), keepdim=True).clamp(min=1e-12)
            w0 = g_iv / gg_iv
            w = w0 * torch.exp(m.clamp(-5.0, 5.0))
            w = w / (w * g_2d).sum((1, 2), keepdim=True).clamp(min=1e-12)
            D = d * w0.amax((1, 2), keepdim=True)[:, None]
            D = D - (D * g_2d[:, None]).sum((2, 3), keepdim=True) * w0[:, None]
            wt = w[:, None] + D
        else:
            gg = (g_2d * g_2d).sum((1, 2), keepdim=True).clamp(min=1e-12)
            w0 = g_2d / gg
            w = w0 * torch.exp(m.clamp(-5.0, 5.0))
            w = w / (w * g_2d).sum((1, 2), keepdim=True).clamp(min=1e-12)
            D = d * w0.amax((1, 2), keepdim=True)[:, None]
            D = D - ((D * g_2d[:, None]).sum((2, 3), keepdim=True) / gg[:, None]) * g_2d[:, None]
            wt = w[:, None] + D

        nt = T * (T + 1) // 2
        dbg = q[:, T + nt:T + nt + T]
        bg = b0 + dbg * (b0.abs() + 1.0).sqrt()
        Ilin = (wt.reshape(n, T, -1) * (flat - bg[..., None])).sum(-1)
        if self.use_rn:
            rn_var = (wt.square() * rn2_pt.clamp(min=0.0)).sum((2, 3)).mean(1, keepdim=True)
            c = (Ilin.clamp(min=0.0).sum(1, keepdim=True) / T + bg.clamp(min=0.0).mean(1, keepdim=True) * 9.0 + rn_var).sqrt().clamp(min=3.0)
        else:
            c = (Ilin.clamp(min=0.0).sum(1, keepdim=True) / T + bg.clamp(min=0.0).mean(1, keepdim=True) * 9.0).sqrt().clamp(min=3.0)
        dI = q[:, :T]
        ld = q[:, T:2 * T]
        od = q[:, 2 * T:T + nt]
        L = torch.zeros(n, T, T, device=dev, dtype=torch.float32)
        ar, t0, t1 = self._diag_idx(dev)
        L[:, ar, ar] = c * torch.exp(ld.clamp(-4.0, 4.0)) * 1.5
        L[:, t0, t1] = c * od
        I = Ilin + c * dI
        sig = (L * L).sum(-1).sqrt()
        return dict(I=I, L=L, sig=sig, bg_t=bg, Ilin=Ilin)


def build_intensity_net(arch, **kwargs):
    if arch == 'resid_wls':
        from simcode.experimental.resid_wls import ResidWLSNet
        return ResidWLSNet(**kwargs)
    if arch == 'emitter_net':
        raise ValueError("intensity net arch 'emitter_net' (FullEmitterIntNet) was removed on 2026-12-07; "
                         "commit 5cef8bd4 is the last one that has it")
    if arch == 'intensity_unet':
        return IntensityUNet(**kwargs)
    if arch == 'direct_int':
        from .direct_int import DirectIntNet
        return DirectIntNet(**kwargs)
    if arch == 'hybrid_int':
        from .hybrid_int import HybridIntNet
        return HybridIntNet(**kwargs)
    if arch in ('intensity_estim', 'framewise_int'):
        from .intensity_estim import IntensityEstimator
        return IntensityEstimator(**kwargs)
    if arch in ('intensity_estim_4pi', 'framewise_int_4pi'):
        from .intensity_estim_4pi import IntensityEstimator4Pi
        return IntensityEstimator4Pi(**kwargs)
    raise ValueError(f'unknown intensity net arch {arch!r}')


def save_intensity_net(path, net, meta):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), p)
    m = dict(meta, arch=net.arch)
    p.with_suffix('.json').write_text(json.dumps(m, indent=1))


def load_intensity_net(weights, meta=None, dev='cuda'):
    p = Path(weights)
    mp = Path(meta) if meta else p.with_suffix('.json')
    info = json.loads(mp.read_text())
    arch = info['arch']
    net = build_intensity_net(arch, **info['model']).to(dev).eval()
    net.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
    return net, info
