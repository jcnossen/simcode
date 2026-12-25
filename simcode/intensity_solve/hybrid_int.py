"""'3-map hybrid' intensity estimator (TIRF-SIM, T frames, C = 1): per pixel and frame y = background + our emitter + other emitters +
noise.

1. A full-field U-Net on the T-frame window (inputs: frames / s and rn2 / s^2, s = per-FOV scale sqrt(mean(max(y, 0)) + mean rn2); no PSF
   template, no detector z) gives per pixel a non-negative background map bg [T], a non-negative all-emitter light map em [T] (the sum of
   ALL emitters' noiseless light) (both softplus x s^2, photoelectrons) and a feature map F [cf].
2. Per detection of the frozen detection network: F, bg / s^2, em / s^2 gathered on a K x K support centred on the rounded detection
   position, + offset maps to the detection's sub-pixel position, a splat map of the OTHER detections (their p at their rounded
   positions) and the in-FOV mask -> a light head (3 convs) -> own signal map [T, K, K]:
     own_mode 'gate' (default): own = em_support x sigmoid(head)  (0 <= own <= em: others = em - own >= 0 by construction)
     own_mode 'free'          : own = softplus(head) x s^2, others = max(em - own, 0)
   I_t = sum over the support of own_t (a fixed sum).
3. Covariance: a small MLP on support-pooled head features (+ log I_t / A, log A, detector log sigmas, p, sub-pixel offset) gives the
   T x T Cholesky factor L = A diag(D) (1 + N) and the position coupling Cpl [T, d] (A = mean_t I_t, detached, floor A_floor), the
   parametrisation of direct_int.DirectIntNet: direct_int.nll_int / marginal_chol / the position solve apply unchanged.

Truth (SimWindow + AcquisitionSim.record_em / record_psf, prepare()): bg = the window's background maps, em = the noiseless all-emitter
light (noiseless frame = em + bg), own = gt['phot'][:, t] x the emitter's rendered PSF stamp of frame t's pattern angle (as _add_stamps)
shifted to the support, inside the FOV; It = sum of own over the support (in-support, in-FOV photons; the share of the detected photons
outside is logged); unmatched detections get a ZERO own map (they teach the head to give 0; no NLL).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import direct_int as DI


def _block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(), nn.Conv2d(co, co, 3, padding=1),
                         nn.GroupNorm(8, co), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin, cout, ch=(32, 64, 128)):
        super().__init__()
        self.enc = nn.ModuleList()
        c = cin
        for co in ch:
            self.enc.append(_block(c, co)); c = co
        self.mid = _block(ch[-1], ch[-1])
        self.up = nn.ModuleList(); self.dec = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.up.append(nn.Conv2d(c, co, 1)); self.dec.append(_block(2*co, co)); c = co
        self.out = nn.Conv2d(c, cout, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1:
                skips.append(x); x = F.avg_pool2d(x, 2)
        x = self.mid(x)
        for up, dec in zip(self.up, self.dec):
            s = skips.pop()
            x = up(F.interpolate(x, size=s.shape[-2:], mode='bilinear', align_corners=False))
            x = dec(torch.cat([x, s], 1))
        return self.out(x)


def decode_cov_head(qh, A, M, n_off, d, tril, diag_cov=False, no_coupling=False):
    """Decode covariance + position-coupling MLP output qh -> (L [n, M, M], Cpl [n, M, d], sig [n, M])."""
    n = qh.shape[0]
    dev = qh.device
    Dg = torch.exp((qh[:, :M] - 1.5).clamp(-7., 3.))
    Af = A[:, None, None]
    if diag_cov:
        L = torch.diag_embed(A[:, None] * Dg)
    else:
        N = torch.zeros(n, M, M, device=dev)
        N[:, tril[0], tril[1]] = qh[:, M:M + n_off]
        ar = torch.arange(M, device=dev)
        N[:, ar, ar] = 1.
        L = Af * (Dg[:, :, None] * N)
    if no_coupling:
        Cpl = qh.new_zeros(n, M, d)
    else:
        Cpl = Af * qh[:, M + n_off:].reshape(n, M, d)
    sig = torch.sqrt((L * L).sum(-1) + (Cpl * Cpl).sum(-1))
    return L, Cpl, sig


class HybridIntNet(nn.Module):
    arch = 'hybrid_int'

    def __init__(self, T=6, K=41, ch=(32, 64, 128), cf=24, hc=32, d=2, own_mode='gate', A_floor=50., bf16=True, cov_hidden=128):
        super().__init__()
        if own_mode not in ('gate', 'free'):
            raise ValueError(f"own_mode {own_mode!r}: 'gate' or 'free'")
        self.T, self.K, self.cf, self.hc, self.d, self.own_mode, self.A_floor, self.bf16 = int(T), int(K), int(cf), int(hc), int(d), own_mode, float(A_floor), bool(bf16)
        self.kw = dict(T=T, K=K, ch=list(ch), cf=cf, hc=hc, d=d, own_mode=own_mode, A_floor=A_floor, bf16=bf16, cov_hidden=cov_hidden)
        self.unet = UNet(T + 1, 2*T + cf, tuple(ch))
        with torch.no_grad():          # start near 'no emitter light' (softplus(-4) = 0.018 s^2 per pixel) instead of 0.69 s^2 on every pixel
            self.unet.out.bias[T:2*T].fill_(-4.0)
        hin = cf + 2*T + 4                                        # F, bg / s^2, em / s^2, dx, dy, splat of the others, in-FOV mask
        self.h1 = nn.Conv2d(hin, hc, 3, padding=1); self.h2 = nn.Conv2d(hc, hc, 3, padding=1); self.h3 = nn.Conv2d(hc, T, 3, padding=1)
        nT = T*(T - 1)//2
        self.n_off = nT
        self.cov = nn.Sequential(nn.Linear(hc + T + 1 + d + 1 + 2, cov_hidden), nn.GELU(), nn.Linear(cov_hidden, cov_hidden), nn.GELU(),
                                 nn.Linear(cov_hidden, T + nT + T*d))
        nn.init.zeros_(self.cov[-1].weight); nn.init.zeros_(self.cov[-1].bias)
        self.register_buffer('tril', torch.tril_indices(T, T, -1), persistent=False)
        nb = len(DI.SLOPE_BINS)
        # adaptive bias controller state (persistent: saved / resumed with the weights): per true-photon bin the multipliers of the
        # fraction-slope and window-sum-ratio penalties and the running (EMA over steps) measurements they follow
        self.register_buffer('slope_lambda', torch.zeros(nb)); self.register_buffer('slope_ema', torch.full((nb,), float('nan')))
        self.register_buffer('ratio_lambda', torch.zeros(nb)); self.register_buffer('ratio_ema', torch.full((nb,), float('nan')))

    def kwargs(self):
        return dict(self.kw)

    @staticmethod
    def field_scale(frames, rn2):
        return torch.sqrt(frames.clamp(min=0).mean((1, 2, 3)) + rn2.mean((1, 2))).clamp(min=1.0)          # [B]

    def field(self, frames, rn2):
        """frames [B, T, H, W], rn2 [B, H, W] (e^2) -> dict bg, em [B, T, H, W] (float32, e-), F [B, cf, H, W], s [B]"""
        T = self.T
        s = self.field_scale(frames.float(), rn2.float())
        x = torch.cat([frames.float()/s[:, None, None, None], (rn2.float()/s[:, None, None]**2)[:, None]], 1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and frames.is_cuda):
            z = self.unet(x)
        z = z.float()
        s2 = (s**2)[:, None, None, None]
        return dict(bg=F.softplus(z[:, :T])*s2, em=F.softplus(z[:, T:2*T])*s2, F=z[:, 2*T:], s=s)

    def heads(self, fd, det):
        """per detection: det dict b [n], ctr [n, 2] (rounded x, y), off [n, 2] (sub-pixel offset), lsig [n, d], p [n], splat
        [B, H, W] (p of all detections at their rounded positions) -> own [n, T, K, K], I [n, T], L, Cpl, sig, A, valid [n, K, K], em_s"""
        T, K = self.T, self.K
        b, ctr, off = det['b'], det['ctr'][:, None], det['off']
        n = len(b)
        s2 = (fd['s']**2)[b][:, None, None, None]
        Fp, valid = DI.gather_patches(fd['F'][:, :, None], b, ctr, K)               # [n, cf, 1, K, K]
        bgp = DI.gather_patches(fd['bg'][:, :, None], b, ctr, K)[0][:, :, 0]         # [n, T, K, K]
        emp = DI.gather_patches(fd['em'][:, :, None], b, ctr, K)[0][:, :, 0]
        spl = DI.gather_patches(det['splat'][:, None, None], b, ctr, K)[0][:, 0, 0]
        h = K//2
        spl = spl.clone(); spl[:, h, h] = (spl[:, h, h] - det['p']).clamp(min=0)    # the others only
        o = torch.arange(K, device=b.device, dtype=torch.float32) - h
        dx = ((o[None, None, :] - off[:, 0, None, None])/h).expand(n, K, K)
        dy = ((o[None, :, None] - off[:, 1, None, None])/h).expand(n, K, K)
        vm = valid[:, 0].float()
        x = torch.cat([Fp[:, :, 0], bgp/s2, emp/s2, dx[:, None], dy[:, None], spl[:, None], vm[:, None]], 1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and x.is_cuda):
            g1 = F.gelu(self.h1(x)); g2 = F.gelu(self.h2(g1)); q = self.h3(g2)
        q = q.float(); g2 = g2.float()
        if self.own_mode == 'gate':
            own = emp*torch.sigmoid(q)
        else:
            own = F.softplus(q)*s2
        own = own*vm[:, None]
        I = own.sum((-1, -2))                                                          # [n, T]
        A = (I.detach().mean(1)).clamp(min=self.A_floor)
        pooled = (g2*vm[:, None]).sum((-1, -2))/vm.sum((-1, -2)).clamp(min=1)[:, None]
        feat = torch.cat([pooled, torch.log(I.detach().clamp(min=1.)/A[:, None]), torch.log(A/100.)[:, None], det['lsig'].float(),
                          det['p'].float()[:, None], off.float()], 1)
        qh = self.cov(feat)
        L, Cpl, sig = decode_cov_head(qh, A, T, self.n_off, self.d, self.tril)
        return dict(own=own, I=I[:, :, None], L=L, Cpl=Cpl, sig=sig[:, :, None], A=A, valid=valid[:, 0], em_s=emp)

    def forward(self, frames, rn2, det):
        fd = self.field(frames, rn2)
        return fd, self.heads(fd, det)


# ------------------------------------------------------------------------------------------------ data
def splat_map(B, H, W, b, ctr, p):
    m = torch.zeros(B, H, W, device=p.device)
    m.index_put_((b, ctr[:, 1].clamp(0, H - 1), ctr[:, 0].clamp(0, W - 1)), p.float(), accumulate=True)
    return m


def own_targets(sc, gi, ctr, K, T0, T):
    """true own signal maps [m, T, K, K] of labels gi (scene gt index) on supports centred at ctr [m, 2] (rounded x, y): gt['phot'] of
    the window frames x the recorded PSF stamp of the frame's pattern angle (steps // 3, as AcquisitionSim._add_stamps), shifted by the
    offset of the emitter's rounded position to the support centre (unmasked: the FOV mask is applied by the caller)"""
    g = sc['gt']
    R = g['psf_img'].shape[-1]; hr = R//2; h = K//2
    xr, yr = torch.round(g['x'][gi]).long(), torch.round(g['y'][gi]).long()
    o = torch.arange(K, device=gi.device) - h
    sx = (ctr[:, 0] - xr)[:, None] + o[None] + hr; sy = (ctr[:, 1] - yr)[:, None] + o[None] + hr
    ok = ((sy >= 0) & (sy < R))[:, :, None] & ((sx >= 0) & (sx < R))[:, None, :]
    m = len(gi)
    idx = (torch.arange(m, device=gi.device)[:, None, None], sy.clamp(0, R - 1)[:, :, None], sx.clamp(0, R - 1)[:, None, :])
    st0 = g['psf_img'][gi][idx]*ok; st1 = g['psf_img1'][gi][idx]*ok
    fov = g['fov'][gi].long()
    second = (sc['steps'][fov][:, T0:T0 + T] // 3 != 0)                              # [m, T]
    phot = g['phot'][gi][:, T0:T0 + T]
    return phot[:, :, None, None]*torch.where(second[:, :, None, None], st1[:, None], st0[:, None])


def prepare(S, A, sc, p_min, K=41, calibration=None, feats=False):
    """TIRF SimWindow scene (rs.record_psf, rs.record_em on) -> batch dict for HybridIntNet: frames, rn2, truth maps, all detections
    at p >= p_min (matched: true own map, It, position truth; unmatched: zero own map). feats: also 'S' = the detector's shared
    per-frame features [B, T, C_s, H, W] of the same detection pass (framewise_int)."""
    from .templates import match_rows
    lab = S.labels(sc)
    frames = S.window_frames(sc)
    B, T, H, W = frames.shape
    dev = frames.device
    r = DI.detector_rows(A, frames, p_min, calibration, return_feats=feats)
    if feats:
        r, Sf = r
    ie, ig = match_rows(r, lab)
    ie = torch.as_tensor(ie, device=dev, dtype=torch.long); ig = torch.as_tensor(ig, device=dev, dtype=torch.long)
    n = len(r['p'])
    b = r['b'].long(); x, y = r['x'].float(), r['y'].float()
    ctr = torch.stack([torch.round(x).long(), torch.round(y).long()], 1)
    off = torch.stack([x - ctr[:, 0].float(), y - ctr[:, 1].float()], 1)
    rn2 = (sc['rn'][:, 0].float()**2) if sc.get('rn') is not None else torch.zeros(B, H, W, device=dev)
    T0 = S.mid*S.T
    em = sc['em'].float() if sc.get('render_slice') is not None else sc['em'][:, T0:T0 + T].float()
    bg = DI.window_bg(S, sc)
    own = torch.zeros(n, T, K, K, device=dev)
    _, valid = DI.gather_patches(frames[:, :, None], b, ctr[:, None], K)
    vm = valid[:, 0].float()
    gi = lab['gi'][ig].long()
    if len(ie):
        own[ie] = own_targets(sc, gi, ctr[ie], K, T0, T)*vm[ie][:, None]
    matched = torch.zeros(n, dtype=torch.bool, device=dev); matched[ie] = True
    det = dict(b=b, ctr=ctr, off=off, lsig=torch.log(torch.stack([r['sx'], r['sy']], 1).float().clamp(min=1e-4)), p=r['p'].float(),
               splat=splat_map(B, H, W, b, ctr, r['p']))
    Ni = lab['Ni'][ig].float()
    out = dict(frames=frames, rn2=rn2, bg_t=bg, em_t=em, det=det, own_t=own, ie=ie, gi=gi, It=own[ie].sum((-1, -2))[:, :, None],
               Ni=Ni, matched=matched, pos_true=torch.stack([lab['x'][ig], lab['y'][ig]], 1).float(),
               pos_det=torch.stack([x, y], 1)[ie], lsig=det['lsig'][ie], b=b[ie], n_det=n, n_gt=len(lab['x']))
    if feats:
        out['S'] = Sf
    return out


# ------------------------------------------------------------------------------------------------ loss
def pixel_var_from(y, rn2, floor=1.0, smooth=True):
    """Observed-frame pixel variance proxy for TIRF [B, T, H, W] or 4Pi [B, T, C, H, W] (deterministic in inputs)."""
    y = y.float().clamp(min=0)
    if smooth:
        shape = y.shape
        H, W = shape[-2], shape[-1]
        y = F.avg_pool2d(y.reshape(-1, 1, H, W), 3, stride=1, padding=1, count_include_pad=False).reshape(shape)
    return y + rn2.float()[:, None] + floor


def pixel_var(v, floor=1.0, smooth=True):
    """Observed-frame pixel variance proxy (noise units of the map terms) [B, T, H, W].
    Deterministic function of the inputs (frames, rn2) so weighted MSE has E[u_true | y] as its
    exact unbiased minimizer (a target-dependent denominator bg_t + em_t biases the minimizer
    strictly downward via negative covariance between u_true and 1 / var)."""
    return pixel_var_from(v['frames'], v['rn2'], floor=floor, smooth=smooth)


def map_terms(fd, ho, v, floor=1.0, norm='mean'):
    """per-pixel supervised terms (0.5 residual^2 / pixel_var, mean per pixel): full-field bg and em,
    and on matched detections: own and others on the in-FOV support pixels (mean per detection, then over
    detections). Unmatched detections are reported separately in 'fp' (per-pixel mean, default weight 0) so
    they do not pull matched own-map intensities downward against joint_nll.
    norm 'sum': the matched own term summed over the support pixels per frame (mean over frames and detections)
    instead of the mean per pixel; others and fp stay per pixel."""
    var = pixel_var(v, floor)
    l_bg = 0.5*((fd['bg'] - v['bg_t'])**2/var).mean()
    l_em = 0.5*((fd['em'] - v['em_t'])**2/var).mean()
    K = ho['own'].shape[-1]
    det = v['det']
    vs = DI.gather_patches(var[:, :, None], det['b'], det['ctr'][:, None], K)[0][:, :, 0]
    vs = torch.where(vs > 0, vs, torch.full_like(vs, floor + 1.))
    vm = ho['valid'].float()[:, None]
    T = ho['own'].shape[1]
    npx = (vm.sum((1, 2, 3))*T).clamp(min=1)                                     # in-FOV support pixels x frames
    npo = npx if norm == 'mean' else torch.full_like(npx, float(T))                # own: per pixel | per frame
    ie = v['ie']
    if len(ie):
        l_own = ((0.5*(ho['own'][ie] - v['own_t'][ie])**2/vs[ie]*vm[ie]).sum((1, 2, 3))/npo[ie]).mean()
        emt = DI.gather_patches(v['em_t'][:, :, None], det['b'][ie], det['ctr'][ie][:, None], K)[0][:, :, 0]
        oth_t = (emt - v['own_t'][ie]).clamp(min=0)
        oth = (ho['em_s'][ie] - ho['own'][ie]).clamp(min=0)
        l_oth = ((0.5*(oth - oth_t)**2/vs[ie]*vm[ie]).sum((1, 2, 3))/npx[ie]).mean()
    else:
        l_own = ho['own'].sum()*0.
        l_oth = ho['own'].sum()*0.
    unm = ~v['matched'] if 'matched' in v else None
    if unm is not None and bool(unm.any()):
        l_fp = ((0.5*(ho['own'][unm])**2/vs[unm]*vm[unm]).sum((1, 2, 3))/npx[unm]).mean()
    else:
        l_fp = ho['own'].sum()*0.
    return dict(bg=l_bg, em=l_em, own=l_own, oth=l_oth, fp=l_fp)


def pixel_nll_from(y, bg, em, rn2):
    """Gaussian likelihood of raw frames y under mu = bg + em, variance mu + rn2 (works for TIRF 4D and 4Pi 5D)."""
    mu = bg + em
    var = mu.clamp(min=0) + rn2[:, None] + 1e-2
    return (0.5*(y - mu)**2/var + 0.5*torch.log(var)).mean()


def pixel_nll(fd, v):
    """Gaussian likelihood of the raw frames under mu = bg + em, variance mu + rn2 (mean per pixel).
    Diagnostic only by default (w['pix'] = 0): minimizing this against the noisy input frames causes
    bg + em to fit pixel noise and biases mu downward through 0.5 log(var)."""
    return pixel_nll_from(v['frames'], fd['bg'], fd['em'], v['rn2'])


def matched_outputs(ho, v):
    ie = v['ie']
    return {k: ho[k][ie] for k in ('I', 'L', 'Cpl', 'sig', 'A')}


def hybrid_loss(fd, ho, v, w, adaptive=None, net=None, slope_cfg=None, map_norm='mean'):
    """total loss and parts. w: dict of weights bg, em, own, oth (default 1), fp (default 0), pix (default 0),
    nll (default 1), slope / ratio (fixed-weight mode when adaptive is None); map_norm: map_terms norm of the own term."""
    mt = map_terms(fd, ho, v, norm=map_norm)
    lp = pixel_nll(fd, v)
    o = matched_outputs(ho, v)
    T = o['I'].shape[1]
    parts = {f'map_{k}': float(x.detach()) for k, x in mt.items()}
    parts['pix_nll'] = float(lp.detach())
    def_w = dict(bg=1.0, em=1.0, own=1.0, oth=1.0, fp=0.0)
    loss = sum(float(w.get(k, def_w[k]))*x for k, x in mt.items())
    wpix = float(w.get('pix', 0.0))
    if wpix > 0:
        loss = loss + wpix*lp
    if len(v['ie']) >= 2:
        zp = DI.prior_z(v['pos_true'], v['pos_det'], v['lsig'])
        nll, _ = DI.nll_int(o, v['It'], zp)
        nlp = (0.5*zp**2 + v['lsig']).sum(1)
        lj = nll.mean()/T + nlp.mean()
        loss = loss + float(w.get('nll', 1.0))*lj
        parts['joint_nll'] = float(lj.detach())
    sc = slope_cfg or {}
    w_slope = float(w.get('slope', 0.0))
    w_ratio = float(w.get('ratio', 0.0))
    need_slope = (adaptive is not None) or (w_slope > 0)
    need_ratio = ((adaptive is not None) and bool(sc.get('ratio', True))) or (w_ratio > 0)
    # Call DDP-reduced binned stats unconditionally across all ranks whenever enabled (handles len(ie) < 2 cleanly without deadlock)
    if need_slope:
        slope, ok = DI.binned_slope(o['I'], v['It'], sc.get('bins', DI.SLOPE_BINS), int(sc.get('min_count', 32)),
                                    reduce=sc.get('reduce', True), norm=sc.get('norm', 'est'),
                                    floor=float(sc.get('floor', 0.1)), return_slopes=True)
        if adaptive is not None:
            ls = adaptive.loss(net.slope_lambda, slope, ok)
            if sc.get('update', True):
                adaptive.update(net.slope_lambda, slope, ok, net.slope_ema, float(sc.get('ema_beta', 0.9)))
        else:
            ls = w_slope*((slope - 1.)**2*ok).sum()/ok.sum().clamp(min=1)
        loss = loss + ls
        parts['slope_loss'] = float(ls.detach())
        parts.update({f'slope_b{i}': (float(x) if bool(k) else float('nan')) for i, (x, k) in enumerate(zip(slope.detach().tolist(), ok.tolist()))})
    if need_ratio:
        ratio, okr = DI.binned_sum_ratio(o['I'], v['It'], sc.get('bins', DI.SLOPE_BINS), int(sc.get('min_count', 32)),
                                         reduce=sc.get('reduce', True))
        # window-sum scale penalty on log(ratio) (= (ratio - 1)^2 near 1; bounded gradient for far-off ratios early in training)
        lratio = torch.log(ratio.clamp(min=1e-3))
        if adaptive is not None:
            lr_ = adaptive.loss(net.ratio_lambda, lratio + 1., okr)
            if sc.get('update', True):
                adaptive.update(net.ratio_lambda, ratio, okr, net.ratio_ema, float(sc.get('ema_beta', 0.9)))
        else:
            lr_ = w_ratio*(lratio**2*okr).sum()/okr.sum().clamp(min=1)
        loss = loss + lr_
        parts['ratio_loss'] = float(lr_.detach())
        parts.update({f'ratio_b{i}': (float(x) if bool(k) else float('nan')) for i, (x, k) in enumerate(zip(ratio.detach().tolist(), okr.tolist()))})
    return loss, parts
