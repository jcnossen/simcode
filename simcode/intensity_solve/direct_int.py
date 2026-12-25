"""Direct intensity estimator (baseline): per-detection intensities read out directly by a network on raw patches of a frozen
detection network's detections. One model for both modalities; the only difference is C = camera channels per frame:
  TIRF-SIM  T = 6 frames, C = 1 (the camera frame, patch centred on round(x), round(y) of the detection);
  4Pi       T = 6 frames, C = 4 native channel crops, each patch centred on the detection's position mapped through the channel's
            registration (Sim4Pi.native_centres: ctr_c = round(map_c(round x, round y)), the emitter at dxy + doff_c from the centre).
No PSF template and no linear solve: the network outputs the values.

Inputs per detection, per (frame t, channel c) token (P x P patch, P = 17 default):
  * raw patch y (photoelectrons) and the read-noise variance rn2 of the same pixels (the scene's map, or a scalar);
  * b0[t, c] = robust local background: the median of the patch's border ring (outer `ring` pixel rows / columns, valid pixels only);
  * pixel channels: x = (y - b0) / sqrt(max(b0, 0) + rn2) (noise-scaled), xs = Q (y - b0) / A (photon-scaled, Q = 10: an emitter's
    peak ~ 1), the offsets (dx, dy) of every pixel from the detection's sub-pixel position (/ (P // 2)), the valid-pixel mask;
  * token scalars: log(max(b0, 0) + 1), log(rn2 at the centre), log(A / 100), the sub-pixel offset (2), the detection's log position
    sigmas (log sx, sy [, log sz]: d values) and p. The detection network's z is NOT an input (biased on real data).
  * A = the photon scale of the detection = mean over (t, c) of sum_patch (y - b0) (valid pixels), floored at A_floor (50).
Architecture: a shared small CNN encoder per patch (the same weights for every token) -> + linear(scalars) + learned frame and
channel embeddings -> a pre-norm transformer encoder over the T C tokens (nlayer layers) -> per-token heads (u, v, s) and a pooled
head (mean over the tokens) for the covariance and the coupling block.
Outputs (zero-initialised heads: step 0 = I_tc = A, bg = b0, diagonal covariance):
  I[t, c]  = A (1 + u[t, c])                                    (photoelectrons per frame and channel, 'detected' units)
  bg[t, c] = b0 + sqrt(max(b0, 0) + rn2) v[t, c]                (photoelectrons / px / frame at the emitter), with a DIAGONAL sd
  sd_bg    = sqrt(max(b0, 0) + rn2) exp(s - 2)
  L        Cholesky of the intensity covariance given the position error, K = T C: cov 'full' (default): L = A diag(D) (1 + N),
           D = exp(clamp(q_d - 1.5, -7, 3)), N strictly lower (K (K - 1) / 2 outputs); cov 'lowrank': S = A^2 (diag(D^2) + V V^T),
           V [K, rank], L = chol(S).
  Cpl      coupling block [K, d] between the detection network's standardised position error z_p = (pos_true - pos_det) / sigma_det
           and the intensities (as PatchIntNet joint=True): I_true = I + Cpl z_p + L e; Cpl = A q_c, zero-initialised.
  sig      marginal sds of I: sqrt(diag(L L^T + Cpl Cpl^T)).
Loss (dint_loss): joint Gaussian NLL of (position error, intensities) = nll(I | z_p) / K + the prior's NLL (constant in the network,
as pint_loss) + w_bg x the Gaussian NLL of the true background per (t, c) (diagonal), mean over the matched detections.
The constant of the intensity NLL is pint's (- K / 2 log(mean_tc max(I_true, 0) + 30)): only a reporting offset.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

Q_SIG = 10.          # photon-scaled pixel channel: Q (y - b0) / A
NPIX_IN = 5          # x, xs, dx, dy, valid


def ring_mask(P, width=2, device=None):
    """[P, P] bool: the outer `width` pixel rows / columns of a P x P patch"""
    o = torch.arange(P, device=device)
    e = torch.minimum(o, P - 1 - o)
    return (e[:, None] < width) | (e[None, :] < width)


def border_median(y, valid, width=2):
    """robust local background per (t, c): median of the patch border ring over the valid pixels. y [n, T, C, P, P], valid
    [n, C, P, P] -> [n, T, C]; a token without a valid ring pixel falls back to the median of its valid pixels (else 0)."""
    n, T, C, P, _ = y.shape
    rm = ring_mask(P, width, y.device)
    v = valid.bool()[:, None].expand(n, T, C, P, P)
    m1 = (v & rm).reshape(n, T, C, -1)
    yf = y.reshape(n, T, C, -1).float()
    b = torch.nanmedian(torch.where(m1, yf, torch.full_like(yf, float('nan'))), -1).values
    if torch.isnan(b).any():
        b2 = torch.nanmedian(torch.where(v.reshape(n, T, C, -1), yf, torch.full_like(yf, float('nan'))), -1).values
        b = torch.where(torch.isnan(b), torch.nan_to_num(b2, nan=0.), b)
    return b


@torch.no_grad()
def scale_inputs(y, rn2, valid, off, ring=2, A_floor=50.):
    """per-patch scaling (module doc). y [n, T, C, P, P] photoelectrons, rn2 broadcastable to y (e^2), valid [n, C, P, P],
    off [n, C, 2] (emitter position - patch centre, px) -> dict pix [n, T, C, 5, P, P], b0 [n, T, C], rn2c [n, T, C] (centre pixel),
    sbg [n, T, C] = sqrt(max(b0, 0) + rn2c), A [n]."""
    n, T, C, P, _ = y.shape
    y = y.float()
    rn2 = torch.as_tensor(rn2, dtype=torch.float32, device=y.device).expand_as(y)
    vm = valid.float()[:, None].expand(n, T, C, P, P)
    b0 = border_median(y, valid, ring)
    h = P//2
    rn2c = rn2[..., h, h]
    r = (y - b0[..., None, None])*vm
    A = r.sum((-1, -2)).mean((1, 2)).clamp(min=A_floor)
    x = r/torch.sqrt(b0.clamp(min=0)[..., None, None] + rn2).clamp(min=1e-3)
    xs = Q_SIG*r/A[:, None, None, None, None]
    o = torch.arange(P, device=y.device, dtype=torch.float32) - h
    dx = (o[None, None, None, :] - off[:, :, 0, None, None])/h                   # [n, C, 1->P, P]
    dy = (o[None, None, :, None] - off[:, :, 1, None, None])/h
    dx, dy = dx.expand(n, C, P, P), dy.expand(n, C, P, P)
    pix = torch.stack([x, xs, dx[:, None].expand(n, T, C, P, P), dy[:, None].expand(n, T, C, P, P), vm], 3)
    return dict(pix=pix, b0=b0, rn2c=rn2c, sbg=torch.sqrt(b0.clamp(min=0) + rn2c).clamp(min=1e-3), A=A)


class _Res(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1); self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n1 = nn.GroupNorm(8, ch); self.n2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n2(self.c1(F.gelu(self.n1(x))))))


class PatchEncoder(nn.Module):
    """shared CNN per patch [m, 5, P, P] -> [m, dm]"""
    def __init__(self, cin=NPIX_IN, ch=48, ch2=96, dm=192):
        super().__init__()
        self.stem = nn.Conv2d(cin, ch, 3, padding=1)
        self.b1 = nn.Sequential(_Res(ch), _Res(ch))
        self.down = nn.Conv2d(ch, ch2, 3, stride=2, padding=1)
        self.b2 = nn.Sequential(_Res(ch2), _Res(ch2))
        self.pool = nn.AdaptiveAvgPool2d(3)
        self.fc = nn.Linear(ch2*9, dm)

    def forward(self, x):
        h = self.b1(self.stem(x))
        h = self.b2(self.down(F.gelu(h)))
        return self.fc(self.pool(F.gelu(h)).flatten(1))


class DirectIntNet(nn.Module):
    """direct intensity estimator (module doc). forward(d) with d = dict y [n, T, C, P, P], rn2 (broadcastable), valid [n, C, P, P],
    off [n, C, 2], lsig [n, d] (log position sigmas of the detection network), p [n]."""
    def __init__(self, T=6, C=1, P=17, d=2, ch=48, ch2=96, dm=192, nlayer=3, nhead=4, cov='full', rank=4, A_floor=50., ring=2,
                 bf16=True):
        super().__init__()
        if cov not in ('full', 'lowrank'):
            raise ValueError(f"cov {cov!r}: 'full' or 'lowrank'")
        self.T, self.C, self.P, self.d, self.K = int(T), int(C), int(P), int(d), int(T)*int(C)
        self.cov, self.rank, self.A_floor, self.ring, self.bf16 = cov, int(rank), float(A_floor), int(ring), bool(bf16)
        self.kw = dict(T=T, C=C, P=P, d=d, ch=ch, ch2=ch2, dm=dm, nlayer=nlayer, nhead=nhead, cov=cov, rank=rank, A_floor=A_floor,
                       ring=ring, bf16=bf16)
        self.enc = PatchEncoder(NPIX_IN, ch, ch2, dm)
        self.nsc = 5 + self.d + 1                             # log b0, log rn2, log A, off x / y | log sigmas, p
        self.sc = nn.Linear(self.nsc, dm)
        self.emb_t = nn.Parameter(torch.zeros(self.T, dm)); self.emb_c = nn.Parameter(torch.zeros(self.C, dm))
        nn.init.normal_(self.emb_t, std=0.02); nn.init.normal_(self.emb_c, std=0.02)
        layer = nn.TransformerEncoderLayer(dm, nhead, 4*dm, dropout=0., activation='gelu', batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, nlayer, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dm)
        self.tok = nn.Linear(dm, 3)                            # u, v, s per token
        K = self.K
        self.n_off = K*(K - 1)//2 if cov == 'full' else K*self.rank
        self.pool = nn.Sequential(nn.Linear(dm, dm), nn.GELU())
        self.head = nn.Linear(dm, K + self.n_off + K*self.d)   # log D | off-diagonal (or V) | Cpl
        for m in (self.tok, self.head):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.register_buffer('tril', torch.tril_indices(K, K, -1), persistent=False)

    arch = 'direct_int'

    def kwargs(self):
        return dict(self.kw)

    def forward(self, d):
        y = d['y']
        n, T, C, P, _ = y.shape
        if (T, C, P) != (self.T, self.C, self.P):
            raise ValueError(f'DirectIntNet(T={self.T}, C={self.C}, P={self.P}): patches {tuple(y.shape)}')
        K, dev = self.K, y.device
        s = scale_inputs(y, d['rn2'], d['valid'], d['off'], self.ring, self.A_floor)
        A, b0, sbg = s['A'], s['b0'], s['sbg']
        lsig = d['lsig'].float()
        tsc = torch.cat([torch.log(b0.clamp(min=0) + 1.)[..., None], torch.log(s['rn2c'].clamp(min=1e-3))[..., None],
                         torch.log(A/100.)[:, None, None, None].expand(n, T, C, 1),
                         d['off'].float()[:, None].expand(n, T, C, 2),
                         lsig[:, None, None].expand(n, T, C, self.d), d['p'].float()[:, None, None, None].expand(n, T, C, 1)], -1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and y.is_cuda):
            h = self.enc(s['pix'].reshape(n*K, NPIX_IN, P, P)).reshape(n, T, C, -1)
            h = h + self.sc(tsc) + self.emb_t[None, :, None] + self.emb_c[None, None, :]
            h = self.mix(h.reshape(n, K, -1))
        h = self.norm(h.float())
        qt = self.tok(h)                                                       # [n, K, 3]
        qh = self.head(self.pool(h.mean(1)))
        u, v, sb = qt[..., 0].reshape(n, T, C), qt[..., 1].reshape(n, T, C), qt[..., 2].reshape(n, T, C)
        I = A[:, None, None]*(1. + u)
        bg = b0 + sbg*v
        sd_bg = sbg*torch.exp((sb - 2.).clamp(-8., 6.))
        Dg = torch.exp((qh[:, :K] - 1.5).clamp(-7., 3.))
        Af = A[:, None, None]
        ar = torch.arange(K, device=dev)
        if self.cov == 'full':
            N = torch.zeros(n, K, K, device=dev)
            N[:, self.tril[0], self.tril[1]] = qh[:, K:K + self.n_off]
            N[:, ar, ar] = 1.
            L = Af*Dg[:, :, None]*N
        else:
            V = qh[:, K:K + self.n_off].reshape(n, K, self.rank)
            S = torch.diag_embed(Dg**2) + V@V.transpose(1, 2)
            L = Af*torch.linalg.cholesky(S)
        Cpl = Af*qh[:, K + self.n_off:].reshape(n, K, self.d)
        sig = torch.sqrt((L*L).sum(-1) + (Cpl*Cpl).sum(-1)).reshape(n, T, C)
        return dict(I=I, bg=bg, sd_bg=sd_bg, L=L, Cpl=Cpl, sig=sig, A=A, b0=b0, sbg=sbg)


# ------------------------------------------------------------------------------------------------ loss
def forward_subst(L, e):
    """z = L^-1 e, L [n, K, K] lower triangular (explicit substitution, as patch_int.forward_subst)"""
    from .templates import forward_subst as fs
    return fs(L, e)


def prior_z(pos_true, pos_det, lsig):
    """standardised position error of the detection network z_p = (true - det) / sigma [n, d]"""
    return (pos_true - pos_det)/lsig.exp()


def nll_int(o, It, zp):
    """intensity NLL given the position error (joint conditional part) [n] and the whitened residual [n, K]"""
    n, K = It.shape[0], o['L'].shape[1]
    r = (It - o['I']).reshape(n, K) - (o['Cpl']*zp[:, None, :]).sum(-1)
    z = forward_subst(o['L'], r)
    nll = (0.5*(z**2).sum(1) + torch.log(o['L'].diagonal(dim1=1, dim2=2).abs().clamp(min=1e-6)).sum(1)
           - 0.5*K*torch.log(It.reshape(n, K).clamp(min=0).mean(1) + 30.))
    return nll, z


def marginal_chol(o):
    S = o['L']@o['L'].transpose(1, 2) + o['Cpl']@o['Cpl'].transpose(1, 2)
    return torch.linalg.cholesky(S + 1e-6*torch.eye(S.shape[-1], device=S.device)*S.diagonal(dim1=1, dim2=2).mean(1)[:, None, None])


def nll_bg(o, bgt):
    """diagonal Gaussian NLL of the true background per (t, c) [n, T, C] (log sd relative to sbg: a scale-free constant)"""
    r = (bgt - o['bg'])/o['sd_bg']
    return 0.5*r**2 + torch.log(o['sd_bg']/o['sbg'])


def dint_loss(o, It, bgt, pos, w_bg=1.0, red=None):
    """loss of the direct intensity estimator (module doc). It [n, T, C] true detected photons, bgt [n, T, C] true background,
    pos = (pos_true [n, d], pos_det [n, d], lsig [n, d]). red: ddp.Reducer (means over the emitters of all ranks) -> loss, parts"""
    K = o['L'].shape[1]
    zp = prior_z(*pos)
    nll, _ = nll_int(o, It, zp)
    nlp = (0.5*zp**2 + pos[2]).sum(1)
    lb = nll_bg(o, bgt).mean((1, 2))
    mean = red.mean if red is not None else (lambda x: x.mean())
    m, mp, mb = mean(nll), mean(nlp), mean(lb)
    loss = m/K + mp + w_bg*mb
    return loss, dict(nll=float(m.detach()), nll_p=float(mp.detach()), nll_bg=float(mb.detach()),
                      C_rel=float((o['Cpl'].detach()/o['A'][:, None, None]).pow(2).mean().sqrt()), zp_rms=float(zp.detach().pow(2).mean().sqrt()))


SLOPE_BINS = (150., 400., 700., 1000., 1500.)


def _global_sum(x):
    """sum over the DDP ranks, differentiable (identity without an initialised process group)"""
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        from torch.distributed.nn.functional import all_reduce
        return all_reduce(x)
    return x


def binned_slope(I, It, bins=SLOPE_BINS, min_count=32, reduce=True, norm='est', floor=0.1, return_slopes=False):
    """fraction-slope term (train_emitter.loss_fn's anchor, per bin of the true window photons): in each bin [bins[i], bins[i + 1])
    (last bin open) the OLS slope of the estimated on the true per-token fractions (tokens k = frames x channels) over ALL emitters of
    the bin: the selection depends on the truth only (an estimate-dependent filter such as train_emitter's 'estimated sum > 0.2 x
    truth' lets the network drop hard emitters out of the term by collapsing their window sum: seen in tirf_v2_slope, 9 % of the
    emitters with est / true sum < 0.2). Fractions: norm 'est' = I_k / max(sum_k I_k, floor x true sum) (scale-free; the floor keeps a
    collapsed sum finite and penalised), 'true' = I_k / true sum (also anchors the window scale). term = mean over the bins with
    >= min_count emitters (counted over all DDP ranks when reduce) of (slope - 1)^2; the OLS sums are global over the ranks
    (differentiable all_reduce). I, It [n, ...] -> term (scalar tensor), slopes [len(bins)] (nan: bin below min_count)"""
    n = I.shape[0]
    e = I.flatten(1).float(); t = It.flatten(1).float()
    K = e.shape[1]
    ws, wt = e.sum(1), t.sum(1)
    if norm == 'est':
        den = torch.maximum(ws, floor*wt)
    elif norm == 'true':
        den = wt
    else:
        raise ValueError(f"norm {norm!r}: 'est' or 'true'")
    good = wt > 0
    fe = e/den.clamp(min=1e-6)[:, None]; ft = t/wt.clamp(min=1e-6)[:, None]
    edges = list(bins) + [float('inf')]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (good & (wt >= lo) & (wt < hi)).float()[:, None]
        mt = m.expand(n, K)
        rows.append(torch.stack([mt.sum(), (mt*ft).sum(), (mt*fe).sum(), (mt*ft*fe).sum(), (mt*ft*ft).sum(), m.sum()]))
    Sx = torch.stack(rows)                                                    # [nbin, 6]
    if reduce:
        Sx = _global_sum(Sx)
    N, St, Se, Ste, Stt, ne = Sx.unbind(1)
    cov = Ste - St*Se/N.clamp(min=1.)
    var = Stt - St*St/N.clamp(min=1.)
    slope = cov/var.clamp(min=1e-9)
    ok = (ne.detach() >= min_count) & (var.detach() > 1e-9)
    if return_slopes:          # differentiable per-bin slopes and the valid-bin mask (adaptive per-bin weights)
        return slope, ok
    term = ((slope - 1.)**2*ok).sum()/ok.sum().clamp(min=1)
    return term, torch.where(ok, slope, torch.full_like(slope, float('nan'))).detach()


class AdaptiveSlope:
    """constraint-style per-bin weights of the slope term: loss = sum_b lam_b (slope_b - 1)^2 over the valid bins; after each step
    lam_b <- clamp(lam_b + eta (|slope_b - 1| - tol), lam_min, lam_max) (dual ascent: rises while the bin is outside the tolerance,
    relaxes inside). lam is a tensor the caller keeps (e.g. a model buffer: saved / resumed with the weights; identical on all DDP
    ranks because the slopes are global)."""
    def __init__(self, tol=0.02, eta=1.0, lam_min=0.0, lam_max=100.0):
        self.tol, self.eta, self.lam_min, self.lam_max = float(tol), float(eta), float(lam_min), float(lam_max)

    def loss(self, lam, slope, ok):
        return (lam.detach().clone()*(slope - 1.)**2*ok).sum()/ok.sum().clamp(min=1)          # clone: update() changes lam in place before backward

    @torch.no_grad()
    def update(self, lam, slope, ok, ema=None, beta=0.9):
        """ema (optional tensor, nan = no measurement yet): running EMA over steps of the measured value; the multiplier then follows
        the EMA (less step noise) instead of the single-step value"""
        val = slope.detach()
        if ema is not None:
            new = torch.where(torch.isnan(ema), val, beta*ema + (1 - beta)*val)
            ema.copy_(torch.where(ok, new, ema))
            val = ema
        step = self.eta*((val - 1.).abs() - self.tol)
        lam.copy_(torch.where(ok, (lam + step).clamp(self.lam_min, self.lam_max), lam))
        return lam


def binned_sum_ratio(I, It, bins=SLOPE_BINS, min_count=32, reduce=True):
    """window-sum scale per bin of the true window photons (truth-only selection): ratio_b = sum of the estimated window sums / sum of
    the true ones over the emitters of the bin (global over the DDP ranks, differentiable) -> ratio [nbin], ok [nbin]"""
    n = I.shape[0]
    ws, wt = I.flatten(1).float().sum(1), It.flatten(1).float().sum(1)
    edges = list(bins) + [float('inf')]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ((wt >= lo) & (wt < hi)).float()
        rows.append(torch.stack([(m*ws).sum(), (m*wt).sum(), m.sum()]))
    Sx = torch.stack(rows)
    if reduce:
        Sx = _global_sum(Sx)
    se, st, ne = Sx.unbind(1)
    ok = (ne.detach() >= min_count) & (st.detach() > 0)
    return se/st.clamp(min=1e-6), ok


# ------------------------------------------------------------------------------------------------ data (TIRF-SIM / 4Pi scenes)
def gather_patches(field, b, ctr, P):
    """field [B, T', C', H, W] (T' / C' = 1 broadcast), b [n], ctr [n, C, 2] (long x, y) -> [n, T', C, P, P] (zero outside), valid
    [n, C, P, P] (joint_fourpi.gather_patches; a C' = 1 field is read at every channel centre)"""
    from .fourpi import gather_patches as gp
    if field.shape[2] == 1 and ctr.shape[1] > 1:
        field = field.expand(-1, -1, ctr.shape[1], -1, -1)
    return gp(field, b, ctr, P)


def centre_values(field, b, ctr):
    """field [B, T', C', H, W] at the patch centres ctr [n, C, 2] -> [n, T', C]"""
    B, T, C0, H, W = field.shape
    C = ctr.shape[1]
    cx, cy = ctr[..., 0].clamp(0, W - 1), ctr[..., 1].clamp(0, H - 1)                # [n, C]
    ch = torch.arange(C, device=field.device).clamp(max=C0 - 1)
    return field[b[:, None, None], torch.arange(T, device=field.device)[None, :, None], ch[None, None, :], cy[:, None, :], cx[:, None, :]]


def detector_rows(A, frames, p_min, calibration=None, return_feats=False):
    """frozen DetectorNet (bf16 autocast on CUDA, as train_emitter.prepare_scene) -> calibrated detection rows at p >= p_min.
    return_feats: also the detector's shared per-frame U-Net features [B, T, C_s, H, W] (bf16 on CUDA, detached) of the same pass
    (A.forward = to_global_coords(apply_output_scaling(head(unet_combiner(unet_shared(per-frame input))))), identical output)."""
    from .templates import calibrated_rows
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=frames.is_cuda):
            if return_feats:
                B, T, H, W = frames.shape
                sf = A.unet_shared(A.prepare_input(frames).reshape(B*T, 1, H, W))
                out = A.to_global_coords(A.apply_output_scaling(A.head(A.unet_combiner(sf.reshape(B, -1, H, W)))))
                feats = sf.reshape(B, T, -1, H, W).detach()
            else:
                out = A(frames)
        out = out.float()
    r = calibrated_rows(out, A, p_min, calibration)
    return (r, feats) if return_feats else r


def window_bg(S, sc):
    """true per-frame background maps of the input window [B, T, H, W] (SimWindow scenes; render_slice aware)"""
    if sc.get('render_slice') is not None:
        return sc['bg'].float()
    return sc['bg'][:, S.mid*S.T:(S.mid + 1)*S.T].float()


def prepare_tirf(S, A, sc, p_min, P=17, calibration=None, keep_all=False):
    """TIRF-SIM scene (SimWindow) -> per-detection batch of the matched detections (module doc; d = 2: x, y). keep_all: also the unmatched
    detections' inputs (eval)."""
    from .templates import match_rows
    lab = S.labels(sc)
    frames = S.window_frames(sc)
    r = detector_rows(A, frames, p_min, calibration)
    ie, ig = match_rows(r, lab)
    dev = frames.device
    ie = torch.as_tensor(ie, device=dev, dtype=torch.long); ig = torch.as_tensor(ig, device=dev, dtype=torch.long)
    if keep_all:          # every detection; the truth columns stay on the matched ones (matched [n] mask, label index lab_i, -1 = none)
        return _tirf_all(S, sc, r, ie, ig, lab, frames, P)
    b = r['b'][ie].long(); x, y = r['x'][ie].float(), r['y'][ie].float()
    cx, cy = torch.round(x).long(), torch.round(y).long()
    ctr = torch.stack([cx, cy], 1)[:, None]                                        # [n, 1, 2]
    off = torch.stack([x - cx.float(), y - cy.float()], 1)[:, None]
    yp, valid = gather_patches(frames[:, :, None], b, ctr, P)
    rn2 = gather_patches((sc['rn'].float()**2)[:, :, None], b, ctr, P)[0] if sc.get('rn') is not None else torch.tensor(0., device=dev)
    bgt = centre_values(window_bg(S, sc)[:, :, None], b, ctr)                      # [n, T, 1]
    sx, sy = r['sx'][ie].float(), r['sy'][ie].float()
    out = dict(y=yp, rn2=rn2, valid=valid, off=off, lsig=torch.log(torch.stack([sx, sy], 1).clamp(min=1e-4)), p=r['p'][ie].float(),
               It=lab['Ni'][ig].float()[:, :, None], bgt=bgt, pos_true=torch.stack([lab['x'][ig], lab['y'][ig]], 1).float(),
               pos_det=torch.stack([x, y], 1), b=b, gi=lab['gi'][ig].long(), ctr=ctr, z_det=r['z'][ie].float(),
               n_det=len(r['p']), n_gt=len(lab['x']))
    return out


def _tirf_all(S, sc, r, ie, ig, lab, frames, P):
    """prepare_tirf(keep_all=True): network inputs of ALL detections + matched mask / label index (the matched rows' truth: lab_i)"""
    dev = frames.device
    n = len(r['p'])
    b = r['b'].long(); x, y = r['x'].float(), r['y'].float()
    cx, cy = torch.round(x).long(), torch.round(y).long()
    ctr = torch.stack([cx, cy], 1)[:, None]
    off = torch.stack([x - cx.float(), y - cy.float()], 1)[:, None]
    yp, valid = gather_patches(frames[:, :, None], b, ctr, P)
    rn2 = gather_patches((sc['rn'].float()**2)[:, :, None], b, ctr, P)[0] if sc.get('rn') is not None else torch.tensor(0., device=dev)
    matched = torch.zeros(n, dtype=torch.bool, device=dev); matched[ie] = True
    lab_i = torch.full((n,), -1, dtype=torch.long, device=dev); lab_i[ie] = ig
    sx, sy = r['sx'].float(), r['sy'].float()
    return dict(y=yp, rn2=rn2, valid=valid, off=off, lsig=torch.log(torch.stack([sx, sy], 1).clamp(min=1e-4)), p=r['p'].float(),
                pos_det=torch.stack([x, y], 1), b=b, ctr=ctr, z_det=r['z'].float(), matched=matched, lab_i=lab_i,
                gi=torch.where(matched, lab['gi'][lab_i.clamp(min=0)].long(), torch.full_like(lab_i, -1)), n_det=n, n_gt=len(lab['x']))


def prepare_fourpi(S, A, sc, p_min, P=17, calibration=None):
    """4Pi scene (Sim4Pi) -> per-detection batch of the matched detections (d = 3: x, y, z; native channel patches; truth = the
    simulator's rendered photons per frame and channel gt['T'] (17 x 17 render support), bg = the native per-channel bg map at the
    patch centre, rn2 = rn^2 + offerr^2 of the live args (the per-pixel read noise and the static offset error of the native pixels))."""
    from .templates import match_rows
    lab = S.labels(sc)
    r = detector_rows(A, S.window_frames(sc), p_min, calibration)
    ie, ig = match_rows(r, lab)
    img = sc['img'].float()
    dev = img.device
    ie = torch.as_tensor(ie, device=dev, dtype=torch.long); ig = torch.as_tensor(ig, device=dev, dtype=torch.long)
    b = r['b'][ie].long(); x, y = r['x'][ie].float(), r['y'][ie].float()
    cx, cy = torch.round(x).long(), torch.round(y).long()
    _, ctr, doff = S.native_centres(sc, b, cx, cy)
    off = torch.stack([x - cx.float(), y - cy.float()], 1)[:, None] + doff
    yp, valid = gather_patches(img, b, ctr, P)
    smp = S.smp
    rn2 = torch.tensor(float(smp.get('rn', 1.14))**2 + float(smp.get('offerr', 0.2))**2, device=dev)
    bgt = centre_values(sc['bgmap'].float().expand_as(img), b, ctr)              # [n, 6, 4]
    gi = lab['gi'][ig].long()
    sxyz = torch.stack([r['sx'][ie], r['sy'][ie], r['sz'][ie]], 1).float()
    return dict(y=yp, rn2=rn2, valid=valid, off=off, lsig=torch.log(sxyz.clamp(min=1e-4)), p=r['p'][ie].float(),
                It=sc['gt']['T'][gi].float(), bgt=bgt,
                pos_true=torch.stack([lab['x'][ig], lab['y'][ig], lab['z'][ig]], 1).float(),
                pos_det=torch.stack([x, y, r['z'][ie].float()], 1), b=b, gi=gi, ctr=ctr, z_det=r['z'][ie].float(),
                n_det=len(r['p']), n_gt=len(lab['x']))


def net_inputs(v):
    return {k: v[k] for k in ('y', 'rn2', 'valid', 'off', 'lsig', 'p')}


def loss_of(net, v, w_bg, red=None):
    o = net(net_inputs(v))
    return (*dint_loss(o, v['It'], v['bgt'], (v['pos_true'], v['pos_det'], v['lsig']), w_bg, red), o)


def subset(v, k):
    """rows k (bool / index) of a prepared batch (per-detection tensors only)"""
    n = len(v['p'])
    return {key: (val[k] if torch.is_tensor(val) and val.dim() > 0 and val.shape[0] == n else val) for key, val in v.items()}
