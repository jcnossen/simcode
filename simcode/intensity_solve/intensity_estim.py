"""'Framewise 3-map' intensity estimator (TIRF-SIM, T frames, C = 1): the 3-map decomposition of hybrid_int (per pixel and frame
y = background + our emitter + other emitters + noise), built on a SHARED PER-FRAME network and a window COMBINER that reuse the frozen
detector's per-frame features.

1. Per-frame features: the frozen DetectorNet's shared per-frame U-Net output S_t (unet_shared, C_s = 24 channels per frame at image
   resolution; computed in the detection pass, direct_int.detector_rows(return_feats=True), detached). A learned 1 x 1 conv (shared
   over frames) reduces S_t to cs channels; + the raw scaled frame y_t / s and the scaled read-noise map rn2 / s^2 -> P_t
   [cs + 2] (s = per-FOV scale sqrt(mean(max(y, 0)) + mean rn2)). Same weights for every frame.
2. Combiner: a small U-Net over the concatenation of the T P_t -> window context features F [cf].
3. Per-frame map head (shared over frames): [P_t, F] -> non-negative bg_t and all-emitter light em_t per pixel (softplus x s^2, e-).
4. Per-detection head on the K x K support, shared over frames (run on n x T): gathered F, P_t (incl. the RAW scaled pixels of frame t),
   bg_t / s^2, em_t / s^2, offset maps to the detection, splat of the other detections, in-FOV mask -> own signal map of frame t:
     own_mode 'gate': own = em x sigmoid(head); 'free': own = softplus(head) x s^2 (others = max(em - own, 0) in the loss)
   I_t = sum over the support of own_t.
5. Covariance: as hybrid_int (L = A diag(D)(1 + N); direct_int.nll_int / position solve).

Outputs and loss: the hybrid_int interfaces (fd = bg, em, s; ho = own, I, L, sig, A, valid, em_s): hybrid_int.hybrid_loss applies.
"""
import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F

from . import direct_int as DI
from .hybrid_int import UNet, decode_cov_head


def gather_cl(field, b, ctr, K):
    """field [B, C, H, W], b [n], ctr [n, 2] (long x, y) -> patches [n, C, K, K] centred on ctr (zero outside the image), valid
    [n, K, K]. Channels-last row gather: the backward is an index_add of C-vectors (fast with many overlapping patches)."""
    B, C, H, W = field.shape
    h = K//2
    fl = F.pad(field, (h, h, h, h)).permute(0, 2, 3, 1).reshape(-1, C)            # [B (H + 2h) (W + 2h), C]
    Wp = W + 2*h
    o = torch.arange(K, device=b.device)
    yy = ctr[:, 1, None] + o[None]; xx = ctr[:, 0, None] + o[None]               # padded coordinates of the window rows / cols [n, K]
    valid = (((yy - h) >= 0) & ((yy - h) < H))[:, :, None] & (((xx - h) >= 0) & ((xx - h) < W))[:, None, :]
    yy = yy.clamp(0, H + 2*h - 1); xx = xx.clamp(0, Wp - 1)
    idx = (b[:, None, None]*(H + 2*h) + yy[:, :, None])*Wp + xx[:, None, :]       # [n, K, K]
    return fl[idx].permute(0, 3, 1, 2), valid


class IntensityEstimator(nn.Module):
    arch = 'intensity_estim'

    def __init__(self, T=6, K=41, cin_det=24, cs=16, ch=(48, 96, 160), cf=32, hc=32, d=2, own_mode='free', A_floor=50., bf16=True,
                 cov_hidden=128, chunk=256, dil=1, diag_cov=False, red_blocks=0, m_ch=32, cov_pool='mean'):
        super().__init__()
        if own_mode not in ('gate', 'free'):
            raise ValueError(f"own_mode {own_mode!r}: 'gate' or 'free'")
        if cov_pool not in ('mean', 'per_frame'):
            raise ValueError(f"cov_pool {cov_pool!r}: 'mean' or 'per_frame'")
        self.chunk = int(chunk)
        self.T, self.K, self.cs, self.cf, self.hc, self.d, self.own_mode, self.A_floor, self.bf16 = \
            int(T), int(K), int(cs), int(cf), int(hc), int(d), own_mode, float(A_floor), bool(bf16)
        self.cov_pool = cov_pool
        self.pool_dim = self.hc if self.cov_pool == 'mean' else self.T * self.hc
        self.kw = dict(T=T, K=K, cin_det=cin_det, cs=cs, ch=list(ch), cf=cf, hc=hc, d=d, own_mode=own_mode, A_floor=A_floor, bf16=bf16,
                       cov_hidden=cov_hidden, chunk=chunk, dil=dil, diag_cov=bool(diag_cov))
        self.red_blocks = int(red_blocks); self.m_ch = int(m_ch)
        if self.red_blocks: self.kw['red_blocks'] = self.red_blocks
        if self.m_ch != 32: self.kw['m_ch'] = self.m_ch
        if self.cov_pool != 'mean': self.kw['cov_pool'] = self.cov_pool
        cp = cs + 2
        self.cp = cp
        self.red = nn.Conv2d(cin_det, cs, 1)
        self.red_res = nn.ModuleList([nn.Sequential(nn.Conv2d(cs, cs, 3, padding=1), nn.GELU(), nn.Conv2d(cs, cs, 3, padding=1)) for _ in range(self.red_blocks)])
        self.comb = UNet(T*cp, cf, tuple(ch))
        self.m1 = nn.Conv2d(cp + cf, self.m_ch, 3, padding=1)
        self.m_res = nn.Sequential(nn.Conv2d(self.m_ch, self.m_ch, 3, padding=1), nn.GELU(), nn.Conv2d(self.m_ch, self.m_ch, 3, padding=1)) if self.red_blocks else None
        self.m2 = nn.Conv2d(self.m_ch, 2, 1)
        with torch.no_grad():          # start near 'no emitter light' (softplus(-4) = 0.018 s^2 per pixel)
            self.m2.bias[1].fill_(-4.0)
        hin = cf + cp + 2 + 4                                 # F, dx, dy, splat of the others, in-FOV mask, P_t, bg_t / s^2, em_t / s^2
        # dil > 1: dilations 1, dil, dil^2 (receptive field 1 + 2 (1 + dil + dil^2) px: 15 px at dil 2 instead of 7)
        d2, d3 = int(dil), int(dil)**2
        self.h1 = nn.Conv2d(hin, hc, 3, padding=1); self.h2 = nn.Conv2d(hc, hc, 3, padding=d2, dilation=d2)
        self.h3 = nn.Conv2d(hc, 1, 3, padding=d3, dilation=d3)
        if own_mode == 'free':         # start near 'no own light' (softplus(-4) s^2 per pixel), not 0.69 s^2 on every support pixel
            with torch.no_grad():
                self.h3.bias.fill_(-4.0)
        self.diag_cov = bool(diag_cov)
        self.n_off = 0 if self.diag_cov else T*(T - 1)//2
        self.cov = nn.Sequential(nn.Linear(self.pool_dim + T + 1 + d + 1 + 2, cov_hidden), nn.GELU(), nn.Linear(cov_hidden, cov_hidden), nn.GELU(),
                                 nn.Linear(cov_hidden, T + self.n_off))
        nn.init.zeros_(self.cov[-1].weight); nn.init.zeros_(self.cov[-1].bias)
        self.register_buffer('tril', torch.tril_indices(T, T, -1), persistent=False)
        nb = len(DI.SLOPE_BINS)
        # slow slope controller state (persistent; train_intensity_estim): per true-photon bin the multiplier and the EMA of the slope;
        # ctl_frozen = 1 once the safety rule froze the multipliers; pre_rms = pre-slope sum_rel_rmse baseline (persists across resume)
        self.register_buffer('slope_lambda', torch.zeros(nb)); self.register_buffer('slope_ema', torch.full((nb,), float('nan')))
        self.register_buffer('ctl_frozen', torch.zeros(())); self.register_buffer('pre_rms', torch.full((), float('nan')))

    def kwargs(self):
        return dict(self.kw)

    field_scale = staticmethod(lambda frames, rn2: torch.sqrt(frames.clamp(min=0).mean((1, 2, 3)) + rn2.mean((1, 2))).clamp(min=1.0))

    def field(self, frames, rn2, Sf):
        """frames [B, T, H, W], rn2 [B, H, W], Sf [B, T, C_s, H, W] (detector features) -> dict bg, em [B, T, H, W] (e-), F [B, cf, H, W],
        P [B, T, cp, H, W], s [B]"""
        B, T, H, W = frames.shape
        s = self.field_scale(frames.float(), rn2.float())
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and frames.is_cuda):
            r = self.red(Sf.reshape(B*T, -1, H, W).to(self.red.weight.dtype if not frames.is_cuda else Sf.dtype))
            for blk in self.red_res: r = r + blk(r)
            yv = (frames.float()/s[:, None, None, None]).reshape(B*T, 1, H, W)
            rv = (rn2.float()/s[:, None, None]**2)[:, None].expand(B, T, H, W).reshape(B*T, 1, H, W)
            P = torch.cat([r, yv.to(r.dtype), rv.to(r.dtype)], 1)                                     # [B*T, cp, H, W]
            Fw = self.comb(P.reshape(B, T*self.cp, H, W))                                              # [B, cf, H, W]
            Fx = Fw[:, None].expand(B, T, self.cf, H, W).reshape(B*T, self.cf, H, W)
            hm = F.gelu(self.m1(torch.cat([P, Fx.to(P.dtype)], 1)))
            if self.m_res is not None: hm = hm + self.m_res(hm)
            z = self.m2(hm)
        z = z.float().reshape(B, T, 2, H, W)
        s2 = (s**2)[:, None, None, None]
        return dict(bg=F.softplus(z[:, :, 0])*s2, em=F.softplus(z[:, :, 1])*s2, F=Fw.float(), P=P.float().reshape(B, T, self.cp, H, W), s=s)

    def _own_logits(self, Fall, b, ctr, off, p, s):
        """per-detection per-frame head on a chunk of detections. Fall [B, cf + T cp + 2 T + 1, H, W]: F, P_t, bg_t / s^2, em_t / s^2,
        splat (channels-last row gather: the backward is a row index_add, not a per-element scatter) -> logits q [m, T, K, K] (float32),
        support-pooled features [m, hc]"""
        T, K, cf, cp = self.T, self.K, self.cf, self.cp
        m = len(b)
        g, valid = gather_cl(Fall, b, ctr, K)                                      # [m, C, K, K], [m, K, K]
        Fp = g[:, :cf]
        Pp = g[:, cf:cf + T*cp].reshape(m, T, cp, K, K)
        bgp = g[:, cf + T*cp:cf + T*cp + T]; emp = g[:, cf + T*cp + T:cf + T*cp + 2*T]
        spl = g[:, -1]
        h = K//2
        spl = spl.clone(); spl[:, h, h] = (spl[:, h, h] - p).clamp(min=0)          # the others only
        o = torch.arange(K, device=b.device, dtype=torch.float32) - h
        dx = ((o[None, None, :] - off[:, 0, None, None])/h).expand(m, K, K)
        dy = ((o[None, :, None] - off[:, 1, None, None])/h).expand(m, K, K)
        vm = valid.float()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and b.is_cuda):
            shared = torch.cat([Fp, dx[:, None], dy[:, None], spl[:, None], vm[:, None]], 1)   # [m, cf + 4, K, K]
            x = torch.cat([shared[:, None].expand(m, T, *shared.shape[1:]), Pp, bgp[:, :, None], emp[:, :, None]], 2)
            x = x.reshape(m*T, -1, K, K)
            g1 = F.gelu(self.h1(x)); g2 = F.gelu(self.h2(g1)); q = self.h3(g2)
        q = q.float().reshape(m, T, K, K)
        g2 = g2.float().reshape(m, T, self.hc, K, K)
        denom = vm.sum((-1, -2)).clamp(min=1)
        if self.cov_pool == 'mean':
            pooled = (g2.mean(1)*vm[:, None]).sum((-1, -2))/denom[:, None]
        else:
            pooled = ((g2*vm[:, None, None]).sum((-1, -2))/denom[:, None, None]).reshape(m, T*self.hc)
        return q, pooled

    def heads(self, fd, det):
        """per detection (det: b, ctr [n, 2], off [n, 2], lsig, p, splat [B, H, W]) -> own [n, T, K, K], I [n, T, 1], L, sig, A, valid, em_s"""
        T, K = self.T, self.K
        b, ctr, off = det['b'], det['ctr'][:, None], det['off']
        n = len(b)
        s2 = (fd['s']**2)[b][:, None, None, None]
        emp, valid = gather_cl(fd['em'], b, ctr[:, 0], K)                            # [n, T, K, K], [n, K, K]
        vm = valid.float()
        Bf = fd['F'].shape[0]
        s2f = (fd['s']**2)[:, None, None, None]
        Fall = torch.cat([fd['F'], fd['P'].reshape(Bf, T*self.cp, *fd['F'].shape[-2:]), fd['bg']/s2f, fd['em']/s2f, det['splat'][:, None]], 1)
        Fall = Fall.to(torch.bfloat16) if (self.bf16 and Fall.is_cuda) else Fall
        qs, ps = [], []
        ck = self.training and torch.is_grad_enabled()
        for i0 in range(0, n, self.chunk):       # chunks of detections, recomputed in the backward (activation memory ~ chunk, not n)
            sl = slice(i0, i0 + self.chunk)
            args = (Fall, b[sl], ctr[sl, 0], off[sl], det['p'][sl], fd['s'])
            q_, p_ = torch.utils.checkpoint.checkpoint(self._own_logits, *args, use_reentrant=False) if ck else self._own_logits(*args)
            qs.append(q_); ps.append(p_)
        q = torch.cat(qs) if qs else emp[:, :, :, :]*0.
        pooled = torch.cat(ps) if ps else emp.new_zeros(0, self.pool_dim)
        if self.own_mode == 'gate':
            own = emp*torch.sigmoid(q)
        else:
            own = F.softplus(q)*s2
        own = own*vm[:, None]
        I = own.sum((-1, -2))                                                          # [n, T]
        A = (I.detach().mean(1)).clamp(min=self.A_floor)
        feat = torch.cat([pooled, torch.log(I.detach().clamp(min=1.)/A[:, None]), torch.log(A/100.)[:, None], det['lsig'].float(),
                          det['p'].float()[:, None], off.float()], 1)
        qh = self.cov(feat)
        L, sig = decode_cov_head(qh, A, T, self.n_off, self.tril, diag_cov=self.diag_cov)
        return dict(own=own, I=I[:, :, None], L=L, sig=sig[:, :, None], A=A, valid=valid, em_s=emp)

    def forward(self, frames, rn2, det, Sf):
        fd = self.field(frames, rn2, Sf)
        return fd, self.heads(fd, det)
