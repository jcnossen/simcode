"""Shared 2-level residual U-Net core and neighbor-splat helpers for widefield (TIRF) and 4Pi intensity networks.

Both ``IntensityUNet`` (widefield/TIRF) and ``FourPiIntensityUNet`` / ``FourPiIntensityUNet_WLS`` (4Pi)
inherit from ``IntensityUNetBase``, which registers the exact encoder/decoder/MLP modules directly on
``self`` so existing checkpoints remain 100 % state_dict compatible while sharing one optimized
forward path (including channels_last bilinear upsampling, ~63x faster than NCHW on Ampere+ GPUs).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, extract_patches

SIG_SPLAT = 0.5
_OFFS = torch.arange(-3, 4, dtype=torch.long)


def _crop_center(g, P):
    """Center-crop [..., S, S] PSF stamp to [..., P, P] (or zero-pad if S < P)."""
    S = g.shape[-1]
    if S == P:
        return g
    if S > P:
        o = (S - P) // 2
        return g[..., o:o + P, o:o + P].contiguous()
    pad = (P - S) // 2
    return F.pad(g, (pad, P - S - pad, pad, P - S - pad))


def own_stamp(off, p, iy, ix, H, W, P=21):
    """Candidate's own Gaussian splat stamp in patch coordinates [n, P, P]."""
    n = len(p)
    h = P // 2
    dev = off.device
    o = _OFFS.to(dev)
    v = p.float()[:, None, None] * torch.exp(
        -((o[None, None, :] - off[:, 0, None, None]) ** 2 + (o[None, :, None] - off[:, 1, None, None]) ** 2)
        / (2.0 * SIG_SPLAT ** 2)
    )
    ok = (
        ((iy[:, None, None] + o[None, :, None]) >= 0) & ((iy[:, None, None] + o[None, :, None]) < H)
        & ((ix[:, None, None] + o[None, None, :]) >= 0) & ((ix[:, None, None] + o[None, None, :]) < W)
    )
    st = torch.zeros(n, P, P, device=dev, dtype=torch.float32)
    st[:, h - 3:h + 4, h - 3:h + 4] = v * ok
    return st


def nbr_splat_map(p_map, b, iy, ix, x, y, p, z=None):
    """Detector probability map p_map [B, H, W] and candidates -> neighbor splat tensor:
      - z is None (widefield/TIRF): [B, 2, H, W] = (p_splat, p_map)
      - z is not None (4Pi 3D):     [B, 3, H, W] = (p_splat, p*z_splat, p_map)
    """
    B, H, W = p_map.shape
    dev = p_map.device
    o = _OFFS.to(dev)
    sp = torch.zeros(B * H * W, device=dev, dtype=torch.float32)
    spz = torch.zeros(B * H * W, device=dev, dtype=torch.float32) if z is not None else None
    if len(b):
        pf = p.float()
        py = iy[:, None, None] + o[None, :, None]
        px = ix[:, None, None] + o[None, None, :]
        v = pf[:, None, None] * torch.exp(
            -((px - x.float()[:, None, None]) ** 2 + (py - y.float()[:, None, None]) ** 2) / (2.0 * SIG_SPLAT ** 2)
        )
        ok = (py >= 0) & (py < H) & (px >= 0) & (px < W)
        bb = b.long()[:, None, None].expand_as(py)
        flat_idx = (((bb * H + py) * W + px)[ok],)
        sp.index_put_(flat_idx, v[ok], accumulate=True)
        if spz is not None:
            spz.index_put_(flat_idx, (v * z.float()[:, None, None])[ok], accumulate=True)
    if spz is not None:
        return torch.stack([sp.reshape(B, H, W), spz.reshape(B, H, W), p_map.float()], 1)
    return torch.stack([sp.reshape(B, H, W), p_map.float()], 1)


def nbr_splat_patches(nmap, b, iy, ix, x, y, p, P=21, z=None):
    """Crop neighbor splat map at (b, iy, ix) and subtract each candidate's own splat:
      - z is None:     [n, 2, P, P] = (nbr_p_splat, p_map)
      - z is not None: [n, 4, P, P] = (nbr_p_splat, nbr_z, nbr_dz, p_map)
    """
    out_c = 4 if z is not None else 2
    if len(b) == 0:
        return nmap.new_zeros(0, out_c, P, P)
    _, _, H, W = nmap.shape
    pt = extract_patches(nmap, b.long(), iy.long(), ix.long(), P)
    off = torch.stack([x.float() - ix.float(), y.float() - iy.float()], 1)
    own = own_stamp(off, p, iy.long(), ix.long(), H, W, P)
    sp_nbr = (pt[:, 0] - own).clamp(min=0.0)
    if z is None:
        return torch.stack([sp_nbr, pt[:, 1]], 1)
    zf = z.float()[:, None, None]
    spz_nbr = pt[:, 1] - own * zf
    denom = sp_nbr + 0.05
    z_nbr = (spz_nbr / denom).clamp(-2.0, 2.0)
    dz_nbr = ((spz_nbr - sp_nbr * zf) / denom).clamp(-2.0, 2.0)
    return torch.stack([sp_nbr, z_nbr, dz_nbr, pt[:, 2]], 1)


def _bilinear_up(x, size):
    """Bilinear upsampling via channels_last (~63x faster than NCHW for large N*C on Ampere+ GPUs)."""
    if x.is_cuda:
        return F.interpolate(
            x.to(memory_format=torch.channels_last), size=size, mode='bilinear', align_corners=False
        ).contiguous()
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class IntensityUNetBase(nn.Module):
    """Shared 2-level residual U-Net + bottleneck MLP core for per-emitter intensity estimators.

    Subclasses call ``self._init_unet(...)`` in ``__init__`` and ``self._run_unet(inp, sc, P)`` in
    ``forward``. All submodules are registered directly on ``self`` so checkpoint state_dict keys
    stay identical to ``IntensityUNet``, ``FourPiIntensityUNet``, and ``FourPiIntensityUNet_WLS``.
    """

    def _init_unet(self, in_ch, ch, dmap_out, nsc, out_dim, dmap_hid=32, bf16=True, with_wmap=False, pad_n_mult=0):
        self.ch = int(ch)
        self.bf16 = bool(bf16)
        self.pad_n_mult = int(pad_n_mult)
        c1, c2, c3 = self.ch, self.ch * 2, self.ch * 3
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, c1, 3, padding=1), ResBlock(c1, 1))
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = ResBlock(c2, 1)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid = ResBlock(c3, 1)
        self.up2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.dec2 = ResBlock(c2, 1)
        self.up1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.dec1 = ResBlock(c1, 1)

        if with_wmap:
            self.wmap = nn.Sequential(nn.Conv2d(c1, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))
            nn.init.zeros_(self.wmap[-1].weight)
            nn.init.zeros_(self.wmap[-1].bias)

        self.dmap = nn.Sequential(nn.Conv2d(c1, int(dmap_hid), 3, padding=1), nn.GELU(), nn.Conv2d(int(dmap_hid), dmap_out, 1))
        nn.init.zeros_(self.dmap[-1].weight)
        nn.init.zeros_(self.dmap[-1].bias)

        self.pool = nn.AdaptiveAvgPool2d(3)
        self.mlp = nn.Sequential(nn.Linear(c3 * 9 + int(nsc), 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.out = nn.Linear(256, int(out_dim))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _tril(self, dev):
        c = getattr(self, '_tril_cache', None)
        if c is None or c[0] != dev:
            c = (dev, self.tril[0].to(dev), self.tril[1].to(dev))
            self._tril_cache = c
        return c[1], c[2]

    def _run_unet(self, inp, sc, P):
        """Run padded 2-level U-Net + bottleneck MLP under bf16 autocast -> (hmap, df1, hm).
        Supports channels_last (NHWC) conv execution and optional batch-size bucketing
        (``self.pad_n_mult > 0`` during training) so cuDNN benchmark caches fast TensorCore kernels."""
        n = inp.shape[0]
        pad_n = 0
        mult = int(self.pad_n_mult) if self.training else 0
        if mult > 0 and n > 0:
            rem = n % mult
            if rem:
                pad_n = mult - rem
                inp = F.pad(inp, (0, 0, 0, 0, 0, 0, 0, pad_n))
                sc = F.pad(sc, (0, 0, 0, pad_n))
        pad_tot = (4 - P % 4) % 4
        p_lo = pad_tot // 2
        p_hi = pad_tot - p_lo
        use_cl = inp.is_cuda and self.enc1[0].weight.is_contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and inp.is_cuda):
            xin = F.pad(inp, (p_lo, p_hi, p_lo, p_hi), mode='replicate') if pad_tot else inp
            if use_cl:
                xin = xin.to(memory_format=torch.channels_last)
            e1 = self.enc1(xin)
            e2 = self.enc2(F.gelu(self.down1(e1)))
            mid = self.mid(F.gelu(self.down2(e2)))
            u2 = F.interpolate(mid, size=e2.shape[-2:], mode='bilinear', align_corners=False) if use_cl else _bilinear_up(mid, e2.shape[-2:])
            d2 = self.dec2(F.gelu(self.up2(torch.cat([u2, e2], 1))))
            u1 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False) if use_cl else _bilinear_up(d2, e1.shape[-2:])
            d1_full = self.dec1(F.gelu(self.up1(torch.cat([u1, e1], 1))))
            hmap = d1_full[:, :, p_lo:p_lo + P, p_lo:p_lo + P] if pad_tot else d1_full
            df1 = F.gelu(self.dmap[0](hmap))
            h = self.pool(mid).flatten(1)
            hm = self.mlp(torch.cat([h, sc], 1))
        if pad_n:
            hmap = hmap[:n]
            df1 = df1[:n]
            hm = hm[:n]
        return hmap, df1, hm
