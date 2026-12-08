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
5. Covariance + position coupling: as hybrid_int (L = A diag(D)(1 + N), Cpl; direct_int.nll_int / marginal_chol / position solve).

Outputs and loss: the hybrid_int interfaces (fd = bg, em, s; ho = own, I, L, Cpl, sig, A, valid, em_s): hybrid_int.hybrid_loss applies.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import direct_int as DI
from .hybrid_int import UNet


class FramewiseIntNet(nn.Module):
    arch = 'framewise_int'

    def __init__(self, T=6, K=41, cin_det=24, cs=16, ch=(48, 96, 160), cf=32, hc=32, d=2, own_mode='free', A_floor=50., bf16=True,
                 cov_hidden=128):
        super().__init__()
        if own_mode not in ('gate', 'free'):
            raise ValueError(f"own_mode {own_mode!r}: 'gate' or 'free'")
        self.T, self.K, self.cs, self.cf, self.hc, self.d, self.own_mode, self.A_floor, self.bf16 = \
            int(T), int(K), int(cs), int(cf), int(hc), int(d), own_mode, float(A_floor), bool(bf16)
        self.kw = dict(T=T, K=K, cin_det=cin_det, cs=cs, ch=list(ch), cf=cf, hc=hc, d=d, own_mode=own_mode, A_floor=A_floor, bf16=bf16,
                       cov_hidden=cov_hidden)
        cp = cs + 2
        self.cp = cp
        self.red = nn.Conv2d(cin_det, cs, 1)
        self.comb = UNet(T*cp, cf, tuple(ch))
        self.m1 = nn.Conv2d(cp + cf, 32, 3, padding=1); self.m2 = nn.Conv2d(32, 2, 1)
        with torch.no_grad():          # start near 'no emitter light' (softplus(-4) = 0.018 s^2 per pixel)
            self.m2.bias[1].fill_(-4.0)
        hin = cf + cp + 2 + 4                                 # F, P_t, bg_t / s^2, em_t / s^2, dx, dy, splat of the others, in-FOV mask
        self.h1 = nn.Conv2d(hin, hc, 3, padding=1); self.h2 = nn.Conv2d(hc, hc, 3, padding=1); self.h3 = nn.Conv2d(hc, 1, 3, padding=1)
        if own_mode == 'free':         # start near 'no own light' (softplus(-4) s^2 per pixel), not 0.69 s^2 on every support pixel
            with torch.no_grad():
                self.h3.bias.fill_(-4.0)
        nT = T*(T - 1)//2
        self.n_off = nT
        self.cov = nn.Sequential(nn.Linear(hc + T + 1 + d + 1 + 2, cov_hidden), nn.GELU(), nn.Linear(cov_hidden, cov_hidden), nn.GELU(),
                                 nn.Linear(cov_hidden, T + nT + T*d))
        nn.init.zeros_(self.cov[-1].weight); nn.init.zeros_(self.cov[-1].bias)
        self.register_buffer('tril', torch.tril_indices(T, T, -1), persistent=False)
        nb = len(DI.SLOPE_BINS)
        # slow slope controller state (persistent; train_framewise): per true-photon bin the multiplier and the EMA of the slope;
        # ctl_frozen = 1 once the safety rule froze the multipliers
        self.register_buffer('slope_lambda', torch.zeros(nb)); self.register_buffer('slope_ema', torch.full((nb,), float('nan')))
        self.register_buffer('ctl_frozen', torch.zeros(()))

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
            yv = (frames.float()/s[:, None, None, None]).reshape(B*T, 1, H, W)
            rv = (rn2.float()/s[:, None, None]**2)[:, None].expand(B, T, H, W).reshape(B*T, 1, H, W)
            P = torch.cat([r, yv.to(r.dtype), rv.to(r.dtype)], 1)                                     # [B*T, cp, H, W]
            Fw = self.comb(P.reshape(B, T*self.cp, H, W))                                              # [B, cf, H, W]
            Fx = Fw[:, None].expand(B, T, self.cf, H, W).reshape(B*T, self.cf, H, W)
            z = self.m2(F.gelu(self.m1(torch.cat([P, Fx.to(P.dtype)], 1))))
        z = z.float().reshape(B, T, 2, H, W)
        s2 = (s**2)[:, None, None, None]
        return dict(bg=F.softplus(z[:, :, 0])*s2, em=F.softplus(z[:, :, 1])*s2, F=Fw.float(), P=P.float().reshape(B, T, self.cp, H, W), s=s)

    def heads(self, fd, det):
        """per detection (det: b, ctr [n, 2], off [n, 2], lsig, p, splat [B, H, W]) -> own [n, T, K, K], I [n, T, 1], L, Cpl, sig, A, valid, em_s"""
        T, K = self.T, self.K
        b, ctr, off = det['b'], det['ctr'][:, None], det['off']
        n = len(b)
        s2 = (fd['s']**2)[b][:, None, None, None]
        Fp, valid = DI.gather_patches(fd['F'][:, :, None], b, ctr, K)               # [n, cf, 1, K, K]
        Pp = DI.gather_patches(fd['P'].reshape(fd['P'].shape[0], T*self.cp, *fd['P'].shape[-2:])[:, :, None], b, ctr, K)[0][:, :, 0]
        Pp = Pp.reshape(n, T, self.cp, K, K)
        bgp = DI.gather_patches(fd['bg'][:, :, None], b, ctr, K)[0][:, :, 0]         # [n, T, K, K]
        emp = DI.gather_patches(fd['em'][:, :, None], b, ctr, K)[0][:, :, 0]
        spl = DI.gather_patches(det['splat'][:, None, None], b, ctr, K)[0][:, 0, 0]
        h = K//2
        spl = spl.clone(); spl[:, h, h] = (spl[:, h, h] - det['p']).clamp(min=0)    # the others only
        o = torch.arange(K, device=b.device, dtype=torch.float32) - h
        dx = ((o[None, None, :] - off[:, 0, None, None])/h).expand(n, K, K)
        dy = ((o[None, :, None] - off[:, 1, None, None])/h).expand(n, K, K)
        vm = valid[:, 0].float()
        shared = torch.cat([Fp[:, :, 0], dx[:, None], dy[:, None], spl[:, None], vm[:, None]], 1)       # [n, cf + 4, K, K]
        x = torch.cat([shared[:, None].expand(n, T, *shared.shape[1:]), Pp, (bgp/s2)[:, :, None], (emp/s2)[:, :, None]], 2)
        x = x.reshape(n*T, -1, K, K)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and x.is_cuda):
            g1 = F.gelu(self.h1(x)); g2 = F.gelu(self.h2(g1)); q = self.h3(g2)
        q = q.float().reshape(n, T, K, K); g2 = g2.float().reshape(n, T, self.hc, K, K)
        if self.own_mode == 'gate':
            own = emp*torch.sigmoid(q)
        else:
            own = F.softplus(q)*s2
        own = own*vm[:, None]
        I = own.sum((-1, -2))                                                          # [n, T]
        A = (I.detach().mean(1)).clamp(min=self.A_floor)
        pooled = (g2.mean(1)*vm[:, None]).sum((-1, -2))/vm.sum((-1, -2)).clamp(min=1)[:, None]
        feat = torch.cat([pooled, torch.log(I.detach().clamp(min=1.)/A[:, None]), torch.log(A/100.)[:, None], det['lsig'].float(),
                          det['p'].float()[:, None], off.float()], 1)
        qh = self.cov(feat)
        Dg = torch.exp((qh[:, :T] - 1.5).clamp(-7., 3.))
        N = torch.zeros(n, T, T, device=b.device)
        N[:, self.tril[0], self.tril[1]] = qh[:, T:T + self.n_off]
        ar = torch.arange(T, device=b.device)
        N[:, ar, ar] = 1.
        L = A[:, None, None]*Dg[:, :, None]*N
        Cpl = A[:, None, None]*qh[:, T + self.n_off:].reshape(n, T, self.d)
        sig = torch.sqrt((L*L).sum(-1) + (Cpl*Cpl).sum(-1))
        return dict(own=own, I=I[:, :, None], L=L, Cpl=Cpl, sig=sig[:, :, None], A=A, valid=valid[:, 0], em_s=emp)

    def forward(self, frames, rn2, det, Sf):
        fd = self.field(frames, rn2, Sf)
        return fd, self.heads(fd, det)
