"""4Pi 3-map intensity estimator (IntensityEstimator4Pi, arch 'intensity_estim_4pi', T = 6 frames, C = 4 native channels, d = 3):
the exact 4Pi counterpart of intensity_estim.IntensityEstimator (PSF-free, 3-map decomposition y = bg + own + others + noise).

1. Native unwarped 4-channel frames img [B, T, C, H, W] (no interpolation blur on raw Poisson pixels) + frozen 4Pi DetectorNet shared
   per-frame features Sf [B, T, C_s, H, W] (ch0 coords). A shared 1 x 1 conv reduces Sf -> cs channels in ch0 coords, then warps to
   channels 1..C-1 via native_grids (commutes with 1 x 1 conv; smooth features only) + learned per-channel embedding -> P_{t,c} [cs + 2].
2. Window combiner UNet(T * cp -> cf) runs per native channel c (shared weights across c = 0..3) -> F_c [B, C, cf, H, W].
3. Per-frame/per-channel map head (shared over t and c): [P_{t,c}, F_c] -> non-negative bg_{t,c}, em_{t,c} [B, T, C, H, W] (softplus * s^2).
4. Per-detection cross-channel support head on K x K native patches (K = 17, dil = 2, shared over t = 0..T-1): gathers F_c, P_{t,c},
   bg_{t,c}/s^2, em_{t,c}/s^2, native splat of other detections, exact native sub-pixel offsets (dxy + doff_c), and in-FOV mask for ALL
   C = 4 channels simultaneously -> 3 dilated convs -> own [n, T, C, K, K] (own_mode 'free': softplus * s^2, masked by valid_c).
   I_{t,c} = sum_{u,v} own_{t,c,u,v} [n, T, C].
5. Full (T*C) x (T*C) Cholesky L [n, 24, 24] (exact direct_int.nll_int / FourPiSolve interface).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from . import direct_int as DI
from .intensity_estim import gather_cl
from .hybrid_int import UNet, decode_cov_head, matched_outputs, pixel_nll_from, pixel_var_from


def splat_map_4pi(B, C, H, W, b, ctr, p):
    """Per-channel detection probability splat [B, C, H, W] at native integer centres ctr [n, C, 2]."""
    m = torch.zeros(B, C, H, W, device=p.device)
    if len(b) == 0:
        return m
    ch = torch.arange(C, device=p.device)[None].expand(len(b), C)
    bi = b[:, None].expand(len(b), C)
    cy = ctr[..., 1].clamp(0, H - 1)
    cx = ctr[..., 0].clamp(0, W - 1)
    m.index_put_((bi.reshape(-1), ch.reshape(-1), cy.reshape(-1), cx.reshape(-1)),
                 p.float()[:, None].expand(len(b), C).reshape(-1), accumulate=True)
    return m


def warp_ch0_to_native(feat_ch0, grids):
    """Warp ch0 feature tensor [B, T, D, H, W] to native channels via grids [B, C, H, W, 2] -> [B, T, C, D, H, W].
    Channel 0 is kept untouched (identity); channels 1..C-1 are resampled in one batched grid_sample."""
    B, T, D, H, W = feat_ch0.shape
    C = grids.shape[1]
    if C == 1:
        return feat_ch0[:, :, None]
    g = grids[:, None, 1:].expand(B, T, C - 1, H, W, 2).reshape(B * T * (C - 1), H, W, 2).to(feat_ch0.dtype)
    inp = feat_ch0[:, :, None].expand(B, T, C - 1, D, H, W).reshape(B * T * (C - 1), D, H, W)
    w = F.grid_sample(inp, g, mode='bilinear', padding_mode='border', align_corners=True)
    w = w.reshape(B, T, C - 1, D, H, W)
    return torch.cat([feat_ch0[:, :, None], w], dim=2)


def _expand_rn2(rn2, B, C, H, W, dev):
    t = torch.as_tensor(rn2, device=dev, dtype=torch.float32)
    if t.ndim == 0:
        return t.view(1, 1, 1, 1).expand(B, C, H, W)
    if t.ndim == 2:
        return t[None, None].expand(B, C, H, W)
    if t.ndim == 3:
        if t.shape[0] == C and (B != C or t.shape[1:] == (H, W)):
            return t[None].expand(B, C, H, W)
        return t[:, None].expand(B, C, H, W)
    return t.expand(B, C, H, W)


class IntensityEstimator4Pi(nn.Module):
    arch = 'intensity_estim_4pi'
    wls_free = True

    def __init__(self, T=6, C=4, K=17, cin_det=24, cs=16, ch=(48, 96, 160), cf=32, hc=64, d=3,
                 own_mode='free', A_floor=50., bf16=True, cov_hidden=256, chunk=256, dil=2, per_ch_scale=False,
                 diag_cov=False, red_blocks=0, m_ch=32, cov_pool='mean'):
        super().__init__()
        if own_mode not in ('gate', 'free'):
            raise ValueError(f"own_mode {own_mode!r}: 'gate' or 'free'")
        if cov_pool not in ('mean', 'per_frame'):
            raise ValueError(f"cov_pool {cov_pool!r}: 'mean' or 'per_frame'")
        self.T, self.C, self.K = int(T), int(C), int(K)
        self.cs, self.cf, self.hc, self.d = int(cs), int(cf), int(hc), int(d)
        self.own_mode, self.A_floor, self.bf16, self.chunk = own_mode, float(A_floor), bool(bf16), int(chunk)
        self.cov_pool = str(cov_pool)
        self.pool_dim = self.hc if self.cov_pool == 'mean' else self.T * self.hc
        self.per_ch_scale = bool(per_ch_scale)
        self.P = self.K
        self.kw = dict(T=T, C=C, K=K, cin_det=cin_det, cs=cs, ch=list(ch), cf=cf, hc=hc, d=d,
                       own_mode=own_mode, A_floor=A_floor, bf16=bf16, cov_hidden=cov_hidden, chunk=chunk, dil=dil)
        if self.per_ch_scale:
            self.kw['per_ch_scale'] = True
        self.diag_cov = bool(diag_cov)
        if self.diag_cov:
            self.kw['diag_cov'] = True
        self.red_blocks = int(red_blocks); self.m_ch = int(m_ch)
        if self.red_blocks: self.kw['red_blocks'] = self.red_blocks
        if self.m_ch != 32: self.kw['m_ch'] = self.m_ch
        if self.cov_pool != 'mean': self.kw['cov_pool'] = self.cov_pool
        cp = cs + 2
        self.cp = cp
        self.red = nn.Conv2d(cin_det, cs, 1)
        self.red_res = nn.ModuleList([nn.Sequential(nn.Conv2d(cs, cs, 3, padding=1), nn.GELU(), nn.Conv2d(cs, cs, 3, padding=1)) for _ in range(self.red_blocks)])
        self.ch_emb = nn.Parameter(torch.zeros(self.C, cs))
        nn.init.normal_(self.ch_emb, std=0.02)
        self.comb = UNet(self.T * cp, cf, tuple(ch))
        self.m1 = nn.Conv2d(cp + cf, self.m_ch, 3, padding=1)
        self.m_res = nn.Sequential(nn.Conv2d(self.m_ch, self.m_ch, 3, padding=1), nn.GELU(), nn.Conv2d(self.m_ch, self.m_ch, 3, padding=1)) if self.red_blocks else None
        self.m2 = nn.Conv2d(self.m_ch, 2, 1)
        with torch.no_grad():
            self.m2.bias[1].fill_(-4.0)
        # Per-channel gathered features stacked across all C channels for joint 4-channel disambiguation
        hin = self.C * (cf + cp + 6)                             # per ch: F, dx, dy, splat, valid, P_t, bg_t/s^2, em_t/s^2
        d2, d3 = int(dil), int(dil) ** 2
        self.h1 = nn.Conv2d(hin, hc, 3, padding=1)
        self.h2 = nn.Conv2d(hc, hc, 3, padding=d2, dilation=d2)
        self.h3 = nn.Conv2d(hc, self.C, 3, padding=d3, dilation=d3)
        if own_mode == 'free':
            with torch.no_grad():
                self.h3.bias.fill_(-4.0)
        M = self.T * self.C
        self.M = M
        self.n_off = 0 if self.diag_cov else M * (M - 1) // 2
        self.cov = nn.Sequential(
            nn.Linear(self.pool_dim + M + 1 + self.d + 1 + 1 + 2, cov_hidden), nn.GELU(),
            nn.Linear(cov_hidden, cov_hidden), nn.GELU(),
            nn.Linear(cov_hidden, M + self.n_off),
        )
        nn.init.zeros_(self.cov[-1].weight)
        nn.init.zeros_(self.cov[-1].bias)
        self.register_buffer('tril', torch.tril_indices(M, M, -1), persistent=False)
        nb = len(DI.SLOPE_BINS)
        self.register_buffer('slope_lambda', torch.zeros(nb))
        self.register_buffer('slope_ema', torch.full((nb,), float('nan')))
        self.register_buffer('ctl_frozen', torch.zeros(()))
        self.register_buffer('pre_rms', torch.full((), float('nan')))

    def kwargs(self):
        return dict(self.kw)

    @staticmethod
    def field_scale(img, rn2, per_ch=False):
        if per_ch:
            return torch.sqrt(img.clamp(min=0).mean((1, 3, 4)) + rn2.mean((2, 3))).clamp(min=1.0)
        return torch.sqrt(img.clamp(min=0).mean((1, 2, 3, 4)) + rn2.mean((1, 2, 3))).clamp(min=1.0)

    def field(self, img, rn2, Sf, grids):
        """img [B, T, C, H, W], rn2 [B, C, H, W], Sf [B, T, C_s, H, W], grids [B, C, H, W, 2]
        -> dict bg, em [B, T, C, H, W], F [B, C, cf, H, W], P [B, T, C, cp, H, W], s [B] or [B, C]."""
        B, T, C, H, W = img.shape
        rn2f = _expand_rn2(rn2, B, C, H, W, img.device)
        s = self.field_scale(img.float(), rn2f, per_ch=self.per_ch_scale)
        s_bc = s[:, None, :, None, None] if self.per_ch_scale else s[:, None, None, None, None]
        s2_rn = (s[:, :, None, None] ** 2) if self.per_ch_scale else (s[:, None, None, None] ** 2)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and img.is_cuda):
            r0 = self.red(Sf.reshape(B * T, -1, H, W).to(self.red.weight.dtype if not img.is_cuda else Sf.dtype))
            for blk in self.red_res: r0 = r0 + blk(r0)
            r0 = r0.reshape(B, T, self.cs, H, W)
            r_nat = warp_ch0_to_native(r0, grids) + self.ch_emb[None, None, :, :, None, None].to(r0.dtype)
            yv = (img.float() / s_bc).to(r_nat.dtype)
            rv = (rn2f / s2_rn)[:, None].expand(B, T, C, H, W).to(r_nat.dtype)
            P = torch.cat([r_nat, yv[:, :, :, None], rv[:, :, :, None]], dim=3)           # [B, T, C, cp, H, W]
            P_comb = P.permute(0, 2, 1, 3, 4, 5).reshape(B * C, T * self.cp, H, W)
            Fw = self.comb(P_comb).reshape(B, C, self.cf, H, W)                           # [B, C, cf, H, W]
            Fx = Fw[:, None].expand(B, T, C, self.cf, H, W).reshape(B * T * C, self.cf, H, W)
            Px = P.reshape(B * T * C, self.cp, H, W)
            hm = F.gelu(self.m1(torch.cat([Px, Fx.to(Px.dtype)], dim=1)))
            if self.m_res is not None: hm = hm + self.m_res(hm)
            z = self.m2(hm)
        z = z.float().reshape(B, T, C, 2, H, W)
        s2 = s_bc ** 2
        return dict(bg=F.softplus(z[:, :, :, 0]) * s2, em=F.softplus(z[:, :, :, 1]) * s2,
                    F=Fw.float(), P=P.float(), s=s)

    def _own_logits(self, Fall, b, ctr, off, p):
        """Joint cross-channel per-detection head on a chunk of detections.
        Fall [B*C, cf + T*cp + 2*T + 1, H, W], b [m], ctr [m, C, 2], off [m, C, 2], p [m]
        -> logits q [m, T, C, K, K] (float32), pooled [m, hc], valid [m, C, K, K]."""
        T, C, K, cf, cp = self.T, self.C, self.K, self.cf, self.cp
        m = len(b)
        dev = b.device
        ch = torch.arange(C, device=dev)
        bc = (b[:, None] * C + ch[None]).reshape(m * C)
        g, valid = gather_cl(Fall, bc, ctr.reshape(m * C, 2), K)                          # [m*C, Ctot, K, K], [m*C, K, K]
        g = g.reshape(m, C, -1, K, K)
        valid = valid.reshape(m, C, K, K)
        Fp = g[:, :, :cf]                                                                 # [m, C, cf, K, K]
        Pp = g[:, :, cf:cf + T * cp].reshape(m, C, T, cp, K, K).permute(0, 2, 1, 3, 4, 5) # [m, T, C, cp, K, K]
        bgp = g[:, :, cf + T * cp:cf + T * cp + T].permute(0, 2, 1, 3, 4)                 # [m, T, C, K, K]
        emp = g[:, :, cf + T * cp + T:cf + T * cp + 2 * T].permute(0, 2, 1, 3, 4)         # [m, T, C, K, K]
        spl = g[:, :, -1].clone()                                                         # [m, C, K, K]
        h = K // 2
        spl[:, :, h, h] = (spl[:, :, h, h] - p[:, None]).clamp(min=0)
        o = torch.arange(K, device=dev, dtype=torch.float32) - h
        dx = ((o[None, None, None, :] - off[:, :, 0, None, None]) / h).expand(m, C, K, K)
        dy = ((o[None, None, :, None] - off[:, :, 1, None, None]) / h).expand(m, C, K, K)
        vm = valid.float()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and dev.type == 'cuda'):
            shared = torch.cat([Fp, dx[:, :, None], dy[:, :, None], spl[:, :, None], vm[:, :, None]], dim=2)  # [m, C, cf+4, K, K]
            per_tc = torch.cat([shared[:, None].expand(m, T, C, cf + 4, K, K),
                                Pp, bgp[:, :, :, None], emp[:, :, :, None]], dim=3)       # [m, T, C, cf+cp+6, K, K]
            x = per_tc.reshape(m * T, C * (cf + cp + 6), K, K)
            g1 = F.gelu(self.h1(x))
            g2 = F.gelu(self.h2(g1))
            q = self.h3(g2)
        q = q.float().reshape(m, T, C, K, K)
        g2 = g2.float().reshape(m, T, self.hc, K, K)
        vm_any = vm.mean(1)                                                               # [m, K, K]
        denom = vm_any.sum((-1, -2)).clamp(min=1)
        if self.cov_pool == 'mean':
            pooled = (g2.mean(1) * vm_any[:, None]).sum((-1, -2)) / denom[:, None]
        else:
            pooled = ((g2 * vm_any[:, None, None]).sum((-1, -2)) / denom[:, None, None]).reshape(m, T * self.hc)
        return q, pooled, valid

    def heads(self, fd, det):
        """det: b [n], ctr [n, C, 2], off [n, C, 2], lsig [n, 3], z [n], p [n], splat [B, C, H, W]
        -> own [n, T, C, K, K], I [n, T, C], L [n, M, M], sig [n, T, C], A [n], valid [n, C, K, K], em_s [n, T, C, K, K]."""
        T, C, K, M = self.T, self.C, self.K, self.M
        b, ctr, off = det['b'], det['ctr'], det['off']
        n = len(b)
        dev = b.device
        Bf, _, H, W = fd['F'].shape[0], C, fd['F'].shape[-2], fd['F'].shape[-1]
        s2f = (fd['s'] ** 2)[:, None, :, None, None] if self.per_ch_scale else (fd['s'] ** 2)[:, None, None, None, None]
        # Pack Fall per (B, C) so gather_cl runs once per chunk
        P_bc = fd['P'].permute(0, 2, 1, 3, 4, 5).reshape(Bf * C, T * self.cp, H, W)
        bg_bc = (fd['bg'] / s2f).permute(0, 2, 1, 3, 4).reshape(Bf * C, T, H, W)
        em_bc = (fd['em'] / s2f).permute(0, 2, 1, 3, 4).reshape(Bf * C, T, H, W)
        em_raw_bc = fd['em'].permute(0, 2, 1, 3, 4).reshape(Bf * C, T, H, W)
        Fall = torch.cat([fd['F'].reshape(Bf * C, self.cf, H, W), P_bc, bg_bc, em_bc,
                          det['splat'].reshape(Bf * C, 1, H, W)], dim=1)
        Fall = Fall.to(torch.bfloat16) if (self.bf16 and Fall.is_cuda) else Fall
        if n == 0:
            z0 = fd['em'].new_zeros(0, T, C, K, K)
            return dict(own=z0, I=fd['em'].new_zeros(0, T, C), L=fd['em'].new_zeros(0, M, M),
                        sig=fd['em'].new_zeros(0, T, C),
                        A=fd['em'].new_zeros(0), valid=torch.zeros(0, C, K, K, dtype=torch.bool, device=dev), em_s=z0)
        ch = torch.arange(C, device=dev)
        bc_all = (b[:, None] * C + ch[None]).reshape(n * C)
        emp, valid_all = gather_cl(em_raw_bc, bc_all, ctr.reshape(n * C, 2), K)
        emp = emp.reshape(n, C, T, K, K).permute(0, 2, 1, 3, 4)                           # [n, T, C, K, K]
        valid_all = valid_all.reshape(n, C, K, K)
        qs, ps = [], []
        ck = self.training and torch.is_grad_enabled()
        for i0 in range(0, n, self.chunk):
            sl = slice(i0, i0 + self.chunk)
            args = (Fall, b[sl], ctr[sl], off[sl], det['p'][sl])
            if ck:
                q_, p_, _ = torch.utils.checkpoint.checkpoint(self._own_logits, *args, use_reentrant=False)
            else:
                q_, p_, _ = self._own_logits(*args)
            qs.append(q_); ps.append(p_)
        q = torch.cat(qs, 0)
        pooled = torch.cat(ps, 0)
        s2 = (fd['s'][b] ** 2)[:, None, :, None, None] if self.per_ch_scale else (fd['s'] ** 2)[b][:, None, None, None, None]
        if self.own_mode == 'gate':
            own = emp * torch.sigmoid(q)
        else:
            own = F.softplus(q) * s2
        vm = valid_all.float()[:, None]                                                   # [n, 1, C, K, K]
        own = own * vm
        I = own.sum((-1, -2))                                                             # [n, T, C]
        A = I.detach().mean((1, 2)).clamp(min=self.A_floor)
        If = I.detach().reshape(n, M)
        z_in = det.get('z', I.new_zeros(n)).float()[:, None]
        feat = torch.cat([pooled, torch.log(If.clamp(min=1.) / A[:, None]), torch.log(A / 100.)[:, None],
                          det['lsig'].float(), z_in, det['p'].float()[:, None], off[:, 0].float()], dim=1)
        qh = self.cov(feat)
        L, sig = decode_cov_head(qh, A, M, self.n_off, self.tril, diag_cov=self.diag_cov)
        return dict(own=own, I=I, L=L, sig=sig.reshape(n, T, C), A=A, valid=valid_all, em_s=emp)

    def forward(self, img, rn2, det, Sf, grids):
        fd = self.field(img, rn2, Sf, grids)
        return fd, self.heads(fd, det)


# ------------------------------------------------------------------------------------------------ training data & loss
def prepare_4pi(S, A, sc, p_min, K=17, calibration=None):
    """4Pi Sim4Pi scene -> batch dict for IntensityEstimator4Pi (exact 4Pi counterpart of hybrid_int.prepare)."""
    from .templates import match_rows
    lab = S.labels(sc)
    frames_det = S.window_frames(sc)                                                      # [B, 6, H, W] registered sum
    img = sc['img'].float()                                                               # [B, T, C, H, W] native
    B, T, C, H, W = img.shape
    dev = img.device
    rn2_det = S.window_rn2(sc) if getattr(A, 'use_rn', False) else None
    r, Sf = DI.detector_rows(A, frames_det, p_min, calibration, return_feats=True, rn2=rn2_det)
    grids = S.native_grids(sc)                                                            # [B, C, H, W, 2]
    ie, ig = match_rows(r, lab)
    ie = torch.as_tensor(ie, device=dev, dtype=torch.long)
    ig = torch.as_tensor(ig, device=dev, dtype=torch.long)
    n = len(r['p'])
    b = r['b'].long()
    x, y, z = r['x'].float(), r['y'].float(), r['z'].float()
    cx = torch.round(x).long().clamp(0, W - 1)
    cy = torch.round(y).long().clamp(0, H - 1)
    dxy = torch.stack([x - cx.float(), y - cy.float()], 1)
    _, ctr, doff = S.native_centres(sc, b, cx, cy)                                        # [n, C, 2]
    off = dxy[:, None, :] + doff                                                          # [n, C, 2]
    if sc.get('rn2') is not None:
        rn2 = sc['rn2'].to(device=dev, dtype=torch.float32)
    else:
        smp = S.smp
        rn2_val = float(smp.get('rn', 1.14)) ** 2 + float(smp.get('offerr', 0.2)) ** 2
        rn2 = torch.full((B, C, H, W), rn2_val, device=dev, dtype=torch.float32)
    bg_t = sc['bgmap'].float().expand(B, T, C, H, W).contiguous()
    em_t = (sc['mu'].float() - bg_t).clamp(min=0)
    own = torch.zeros(n, T, C, K, K, device=dev)
    gi = lab['gi'][ig].long()
    if len(ie):
        _, valid_m = DI.gather_patches(img[:, :1], b[ie], ctr[ie], K)                     # [m, C, K, K]
        vm = valid_m.float()                                                              # [m, C, K, K]
        own[ie] = S.own_images(sc, gi, ctr[ie], P=K) * vm[:, None]
    matched = torch.zeros(n, dtype=torch.bool, device=dev)
    matched[ie] = True
    sxyz = torch.stack([r['sx'], r['sy'], r['sz']], 1).float().clamp(min=1e-4)
    det = dict(b=b, ctr=ctr, off=off, lsig=torch.log(sxyz), z=z, p=r['p'].float(),
               splat=splat_map_4pi(B, C, H, W, b, ctr, r['p']))
    It = own[ie].sum((-1, -2))                                                            # [m, T, C]
    G = sc['gt']
    Ni_full = G['T'][gi].float()                                                          # [m, T, C] (17x17 rendered)
    # Local solve metadata for Stage-2 differentiable FourPiSolve.solve_flat
    b_m = b[ie]
    cx_m, cy_m = cx[ie].float(), cy[ie].float()
    pos_true = torch.stack([lab['x'][ig], lab['y'][ig], lab['z'][ig]], 1).float()
    pos_true_local = torch.stack([lab['x'][ig].float() - cx_m, lab['y'][ig].float() - cy_m, lab['z'][ig].float()], 1)
    k2_m = G['k'][gi].float()                                                             # [m, 2, 2]
    ang_idx = torch.tensor([0, 0, 0, 1, 1, 1], device=dev, dtype=torch.long)
    st_idx = torch.tensor([0, 1, 2, 0, 1, 2], device=dev, dtype=torch.long)
    psi_raw = G['psi'][gi].float()[:, ang_idx, st_idx]                                    # [m, 6]
    Xg = cx_m + sc['ox'][b_m].float()
    Yg = cy_m + sc['oy'][b_m].float()
    kk = k2_m[:, ang_idx]                                                                 # [m, 6, 2]
    psi_local = psi_raw - (kk[..., 0] * Xg[:, None] + kk[..., 1] * Yg[:, None])           # [m, 6]
    on_all = (G['q'][gi].float().min(1).values > 0.999).float() if len(gi) else torch.zeros(0, device=dev)
    return dict(img=img, rn2=rn2, S=Sf, grids=grids, bg_t=bg_t, em_t=em_t, det=det, own_t=own,
                ie=ie, gi=gi, It=It, Ni=Ni_full, matched=matched,
                pos_true=pos_true, pos_true_local=pos_true_local,
                pos_det=torch.stack([x, y, z], 1)[ie], dxy=dxy[ie], doff=doff[ie], lsig=det['lsig'][ie], b=b_m,
                Phi0=G['Phi'][gi].float(), delta=G['delta'][gi].float(), k2=k2_m,
                m_dep=G['m'][gi].float(), psi_local=psi_local, on_all=on_all,
                lut_i=sc['scene']['lut_i'][b_m].long() if 'scene' in sc and 'lut_i' in sc['scene'] else torch.zeros(len(ie), device=dev, dtype=torch.long),
                n_det=n, n_gt=len(lab['x']))


def pixel_var_4pi(v, floor=1.0, smooth=True):
    """Observed-frame pixel variance proxy [B, T, C, H, W] (deterministic in inputs -> unbiased weighted MSE)."""
    return pixel_var_from(v['img'], v['rn2'], floor=floor, smooth=smooth)


matched_outputs_4pi = matched_outputs


def map_terms_4pi(fd, ho, v, floor=1.0, norm='sum'):
    """Exact 4Pi counterpart of hybrid_int.map_terms: observed pixel_var, matched-only own & oth, separate fp (weight 0)."""
    var = pixel_var_4pi(v, floor)
    l_bg = 0.5 * ((fd['bg'] - v['bg_t']) ** 2 / var).mean()
    l_em = 0.5 * ((fd['em'] - v['em_t']) ** 2 / var).mean()
    K = ho['own'].shape[-1]
    det = v['det']
    B, T, C, H, W = var.shape
    n = len(det['b'])
    if n == 0:
        z0 = ho['own'].sum() * 0.
        return dict(bg=l_bg, em=l_em, own=z0, oth=z0, fp=z0)
    var_bc = var.permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W)
    ch = torch.arange(C, device=var.device)
    bc_all = (det['b'][:, None] * C + ch[None]).reshape(n * C)
    vs, _ = gather_cl(var_bc, bc_all, det['ctr'].reshape(n * C, 2), K)
    vs = vs.reshape(n, C, T, K, K).permute(0, 2, 1, 3, 4)                                 # [n, T, C, K, K]
    vs = torch.where(vs > 0, vs, torch.full_like(vs, floor + 1.))
    vm = ho['valid'].float()[:, None]                                                     # [n, 1, C, K, K]
    npx = (vm.sum((1, 2, 3, 4)) * T).clamp(min=1)
    npo = npx if norm == 'mean' else torch.full_like(npx, float(T * C))
    ie = v['ie']
    if len(ie):
        l_own = ((0.5 * (ho['own'][ie] - v['own_t'][ie]) ** 2 / vs[ie] * vm[ie]).sum((1, 2, 3, 4)) / npo[ie]).mean()
        em_bc = v['em_t'].permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W)
        bc_m = (det['b'][ie][:, None] * C + ch[None]).reshape(len(ie) * C)
        emt, _ = gather_cl(em_bc, bc_m, det['ctr'][ie].reshape(len(ie) * C, 2), K)
        emt = emt.reshape(len(ie), C, T, K, K).permute(0, 2, 1, 3, 4)
        oth_t = (emt - v['own_t'][ie]).clamp(min=0)
        oth = (ho['em_s'][ie] - ho['own'][ie]).clamp(min=0)
        l_oth = ((0.5 * (oth - oth_t) ** 2 / vs[ie] * vm[ie]).sum((1, 2, 3, 4)) / npx[ie]).mean()
    else:
        l_own = ho['own'].sum() * 0.
        l_oth = ho['own'].sum() * 0.
    unm = ~v['matched'] if 'matched' in v else None
    if unm is not None and bool(unm.any()):
        l_fp = ((0.5 * (ho['own'][unm]) ** 2 / vs[unm] * vm[unm]).sum((1, 2, 3, 4)) / npx[unm]).mean()
    else:
        l_fp = ho['own'].sum() * 0.
    return dict(bg=l_bg, em=l_em, own=l_own, oth=l_oth, fp=l_fp)


def pixel_nll_4pi(fd, v):
    return pixel_nll_from(v['img'], fd['bg'], fd['em'], v['rn2'])


def hybrid_loss_4pi(fd, ho, v, w, map_norm='sum'):
    """Exact 4Pi counterpart of hybrid_int.hybrid_loss (without slope, which train_intensity_estim_4pi schedules per bin)."""
    mt = map_terms_4pi(fd, ho, v, norm=map_norm)
    lp = pixel_nll_4pi(fd, v)
    o = matched_outputs_4pi(ho, v)
    M = o['I'].shape[1] * o['I'].shape[2]
    parts = {f'map_{k}': float(x.detach()) for k, x in mt.items()}
    parts['pix_nll'] = float(lp.detach())
    def_w = dict(bg=1.0, em=1.0, own=1.0, oth=1.0, fp=0.0)
    loss = sum(float(w.get(k, def_w[k])) * x for k, x in mt.items())
    wpix = float(w.get('pix', 0.0))
    if wpix > 0:
        loss = loss + wpix * lp
    if len(v['ie']) >= 2:
        zp = DI.prior_z(v['pos_true'], v['pos_det'], v['lsig'])
        nll, _ = DI.nll_int(o, v['It'])
        nlp = (0.5 * zp ** 2 + v['lsig']).sum(1)
        lj = nll.mean() / M + nlp.mean()
        loss = loss + float(w.get('nll', 1.0)) * lj
        parts['joint_nll'] = float(lj.detach())
    return loss, parts
