"""Physics-only 4Pi joint intensity solve (0 learned parameters).

Joint weighted least-squares read-out for the four 4Pi interference channels with an output interface
that FourPiSolve (simcode/position_solve/fourpi.py) models exactly:
  1. Pass 0 (3 IRLS iterations, Poisson + read noise, scalar offset per frame/channel — no affine plane).
  2. Empirical-Bayes excess variance (0 parameters, frame-symmetric per channel):
       lambda_c(k) = clip(smooth(mean_t e_{0,t,c}^2)(k) - 1, 0, lam_max),
       var_extra_c(k) = mean_t(mu_{0,t,c} + v_read) * lambda_c(k),
     plus frame-symmetric Huber guard w_H for single-pixel outliers.
  3. Field-wide (default, solve='field') or per-detection local (solve='local') weighted least squares
     returning basis coefficients Y [n, T, C, K], effective windows W_eff, and exact sandwich Cholesky
     covariance Lb = L0 = chol(S).
"""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.psf import fourpi_component
from .widefield import spd_solve, sanitize_bgA, residual_excess_variance

BASIS = ('inc', 'cr', 'ci', 'dx', 'dy', 'dz')
EXPORT = BASIS + ('flat',)
VREAD = 1.14 ** 2 + 0.2 ** 2
BG_STARTS = ('auto', 'window')


def lut_of(psf, work=None, dev='cuda', backend=None):
    """Load a 4Pi PSF JSON/state as a 15x15 FourPiSplinePSF LUT on dev."""
    from simcode.psf import fourpi_spline, fourpi_state
    return fourpi_spline(fourpi_state(psf, work), 15, z_range=(-0.6, 0.6), device=dev, backend=backend)


def psf_use(psf):
    """Processing settings prescribed by a 4Pi PSF JSON (notes.use, e.g. delta_deg / coh), or None."""
    try:
        return json.loads(Path(psf).read_text()).get('notes', {}).get('use')
    except (OSError, ValueError, TypeError):
        return None


# ------------------------------------------------------------------------------------------------ geometry
def gather_patches(field, b, ctr, P):
    """field [B, T, C, H, W], b [n], ctr [n, C, 2] (x, y, long) -> patches [n, T, C, P, P] (zero outside), valid [n, C, P, P]."""
    B, T, C, H, W = field.shape
    h = P // 2
    o = torch.arange(P, device=field.device) - h
    X = ctr[:, :, 0, None] + o[None, None]
    Y = ctr[:, :, 1, None] + o[None, None]
    vx = (X >= 0) & (X < W)
    vy = (Y >= 0) & (Y < H)
    valid = (vy[:, :, :, None] & vx[:, :, None, :])
    Xc, Yc = X.clamp(0, W - 1), Y.clamp(0, H - 1)
    ch = torch.arange(C, device=field.device)
    tt = torch.arange(T, device=field.device)
    out = field[b[:, None, None, None, None], tt[None, :, None, None, None], ch[None, None, :, None, None],
                Yc[:, None, :, :, None], Xc[:, None, :, None, :]]
    return out * valid[:, None].to(out.dtype), valid


def paint(field_shape, b, ctr, patches, dev):
    """Sum patches [n, T, C, P, P] at ctr into a field [B, T, C, H, W] (clipped)."""
    B, T, C, H, W = field_shape
    n, _, _, P, _ = patches.shape
    out = torch.zeros(field_shape, device=dev)
    if n == 0:
        return out
    h = P // 2
    o = torch.arange(P, device=dev) - h
    X = ctr[:, :, 0, None] + o[None, None]
    Y = ctr[:, :, 1, None] + o[None, None]
    ok = ((Y >= 0) & (Y < H))[:, :, :, None] & ((X >= 0) & (X < W))[:, :, None, :]
    bb = b[:, None, None, None, None].expand(n, T, C, P, P)
    tt = torch.arange(T, device=dev)[None, :, None, None, None].expand(n, T, C, P, P)
    cc = torch.arange(C, device=dev)[None, None, :, None, None].expand(n, T, C, P, P)
    yy = Y.clamp(0, H - 1)[:, None, :, :, None].expand(n, T, C, P, P)
    xx = X.clamp(0, W - 1)[:, None, :, None, :].expand(n, T, C, P, P)
    out.index_put_((bb.reshape(-1), tt.reshape(-1), cc.reshape(-1), yy.reshape(-1), xx.reshape(-1)),
                   (patches * ok[:, None]).reshape(-1), accumulate=True)
    return out


def neighbours(b, x, y, M=6, r=11.5):
    """Up to M other detections of the same window with L_inf ch0 distance < r -> idx [n, M] (long, -1 = none)."""
    n = len(b)
    if n == 0 or M == 0:
        return torch.full((n, M), -1, dtype=torch.long, device=b.device)
    from scipy.spatial import cKDTree
    pts = np.stack([x.detach().cpu().numpy() + b.cpu().numpy() * 100000.0, y.detach().cpu().numpy()], 1)
    d, q = cKDTree(pts).query(pts, k=min(M + 1, n), p=np.inf, distance_upper_bound=r)
    d = d.reshape(n, -1)
    q = q.reshape(n, -1)
    self_ = q == np.arange(n)[:, None]
    ok = np.isfinite(d) & ~self_
    out = np.full((n, M), -1, np.int64)
    for j in range(n):
        v = q[j][ok[j]][:M]
        out[j, :len(v)] = v
    return torch.as_tensor(out, device=b.device)


def window_slots(b, B):
    """Slot of every detection within its window (0 .. count - 1) [n] and largest count per window."""
    if len(b) == 0:
        return b.clone(), 0
    order = torch.argsort(b, stable=True)
    cnt = torch.bincount(b, minlength=B)
    start = torch.cumsum(cnt, 0) - cnt
    slot = torch.empty_like(b)
    slot[order] = torch.arange(len(b), device=b.device) - start[b[order]]
    return slot, int(cnt.max())


def field_pairs(b, ctr, P, margin=6):
    """Ordered overlapping pairs (j, i), i != j, within the same window -> pj, pi [np], s [np, C, 2] = ctr_i - ctr_j."""
    dev = ctr.device
    n = len(b)
    if n < 2:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return z, z, torch.zeros(0, ctr.shape[1], 2, dtype=torch.long, device=dev)
    from scipy.spatial import cKDTree
    c0 = ctr[:, 0].double().cpu().numpy()
    pts = np.stack([c0[:, 0] + b.cpu().numpy() * 1e6, c0[:, 1]], 1)
    pr = cKDTree(pts).query_pairs(P - 1 + margin, p=np.inf, output_type='ndarray')
    if len(pr) == 0:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return z, z, torch.zeros(0, ctr.shape[1], 2, dtype=torch.long, device=dev)
    pr = torch.as_tensor(pr, device=dev, dtype=torch.long)
    pj = torch.cat([pr[:, 0], pr[:, 1]])
    pi = torch.cat([pr[:, 1], pr[:, 0]])
    s = ctr[pi].long() - ctr[pj].long()
    ok = (s.abs().amax(-1) < P).any(-1)
    o = torch.argsort(pj[ok] * n + pi[ok])
    return pj[ok][o], pi[ok][o], s[ok][o]


def shift_cols(Bsrc, s, P):
    """Columns Bsrc [np, Tg, C, k, P*P] of detection i sampled on detection j's patch grid (s = ctr_i - ctr_j)."""
    npair, Tg, C, k, Q = Bsrc.shape
    o = torch.arange(P, device=Bsrc.device)
    sx = o[None, None, :] - s[..., 0, None]
    sy = o[None, None, :] - s[..., 1, None]
    vx = (sx >= 0) & (sx < P)
    vy = (sy >= 0) & (sy < P)
    src = (sy.clamp(0, P - 1)[..., :, None] * P + sx.clamp(0, P - 1)[..., None, :]).reshape(npair, 1, C, 1, Q)
    m = (vy[..., :, None] & vx[..., None, :]).reshape(npair, 1, C, 1, Q)
    return torch.gather(Bsrc, 4, src.expand(-1, Tg, -1, k, -1)) * m


def chol_robust(S, sync=True):
    """Cholesky of covariance blocks S [..., K, K] with fallback relative diagonal jitter for near-collinear blocks.
    When sync=False, uses a single branchless fallback with zero CUDA->CPU synchronization."""
    L, info = torch.linalg.cholesky_ex(S)
    d = S.diagonal(dim1=-2, dim2=-1).abs().clamp(min=1e-12)
    if not sync:
        bad = (info > 0) | ~torch.isfinite(L).flatten(-2).all(-1)
        L2, _ = torch.linalg.cholesky_ex(S + 1e-3 * torch.diag_embed(d))
        return torch.where(bad[..., None, None], L2, L)
    for eps in (1e-4, 1e-3, 1e-2):
        bad = (info > 0) | ~torch.isfinite(L).flatten(-2).all(-1)
        if not bool(bad.any()):
            break
        L2, info2 = torch.linalg.cholesky_ex(S + eps * torch.diag_embed(d))
        L = torch.where(bad[..., None, None], L2, L)
        info = torch.where(bad, info2, info)
    return L


def frame_channel_fractions(frames):
    """Per-(frame, channel) share f_tc [B, T, C] of the window background from per-crop medians (sums to 1 over T x C)."""
    B, T, C = frames.shape[:3]
    lv = frames.float().reshape(B, T, C, -1).median(-1).values.clamp(min=1e-3)
    return lv / lv.sum((1, 2), keepdim=True)


def native_bg_start_window(bgA, grids, frames, sanitize=True):
    """Warp DetectorNet's window background map bgA [B, H, W] into each native channel and scale by f_tc -> [B, T, C, H, W]."""
    B, T, C, H, W = frames.shape
    bg_use = sanitize_bgA(bgA.float()) if sanitize else bgA.float()
    f = frame_channel_fractions(frames)
    out = torch.zeros(B, T, C, H, W, device=frames.device)
    for c in range(C):
        wc = F.grid_sample(bg_use[:, None], grids[:, c], mode='bilinear', padding_mode='border', align_corners=True)
        out[:, :, c] = wc * f[:, :, c, None, None]
    return out


def bg_start(A, out, grids, frames, stacked=False, mode='auto'):
    """Background start b0 [B, T, C, H, W] from DetectorNet output (warped window bg map x f_tc)."""
    if mode not in BG_STARTS:
        raise ValueError(f"bg_start {mode!r}: one of {BG_STARTS}")
    bgA = out[:, 0, 4]
    if bgA.shape[-2:] != frames.shape[-2:]:
        s = bgA.shape[-1] // frames.shape[-1]
        bgA = F.avg_pool2d(bgA[:, None], s)[:, 0]
    return native_bg_start_window(bgA, grids, frames)


def model_image(a, G):
    """sum_k a_k G_k: a [n, T, C, k], G [n, Tg, C, k, Q] -> [n, T, C, Q]."""
    return (a[..., None] * G).sum(3)


# ------------------------------------------------------------------------------------------------ solver
class FourPiJointIntensitySolve(nn.Module):
    """0-parameter physics 4Pi joint intensity solver (pass-0 IRLS + empirical-Bayes residual WLS + sandwich covariance)."""

    def __init__(self, T=6, C=4, P=15, basis=BASIS, export_flat=True, nb_basis=('inc', 'cr', 'ci'), M=6, nb_r=11.5,
                 n_irls0=3, ridge=1e-6, eps=1e-3, vread=VREAD, solve='field',
                 residual_sigma=1.5, lam_max=20.0, huber_tau=3.5, ang=None, pattern_frames=None,
                 lut=None, luts_angle=None, vread_map=None):
        super().__init__()
        if solve not in ('local', 'field'):
            raise ValueError(f"solve {solve!r}: 'local' or 'field'")
        for k in tuple(basis) + tuple(nb_basis):
            if k not in BASIS:
                raise ValueError(f'basis {k!r}: one of {BASIS}')
        if basis[0] != 'inc':
            raise ValueError("basis[0] must be 'inc' (the photon read-out Y[..., 0])")
        self.solve_mode = solve
        self.T, self.C, self.P = int(T), int(C), int(P)
        self.M, self.nb_r, self.n_irls0 = int(M), float(nb_r), int(n_irls0)
        self.basis, self.nb_basis, self.export_flat = tuple(basis), tuple(nb_basis), bool(export_flat)
        self.Kt, self.Kn = len(self.basis), len(self.nb_basis)
        self.K = self.Kt + (1 if self.export_flat else 0)
        self.ncol = self.Kt + self.M * self.Kn + 1     # scalar offset per (frame, channel) — no affine plane
        self.ridge, self.eps, self.vread = float(ridge), float(eps), float(vread)
        self.residual_sigma = float(residual_sigma)
        self.lam_max = float(lam_max)
        self.huber_tau = float(huber_tau)
        if self.huber_tau < 0:
            raise ValueError('huber_tau must be >= 0')
        self.nw = 1                                    # strictly frame-shared weights per channel
        self.lut = lut                                 # 4Pi LUT (simcode.psf.fourpi_spline)
        self.luts_angle = list(luts_angle) if luts_angle is not None else None
        self.vread_map = vread_map
        if ang is not None:
            self.ang = tuple(int(a) for a in ang)
        elif pattern_frames is not None:
            aos = [0] * self.T
            for a_idx, row in enumerate(pattern_frames):
                for fr_idx in row:
                    aos[int(fr_idx)] = a_idx
            self.ang = tuple(aos)
        else:
            self.ang = (0, 0, 0, 1, 1, 1)[:self.T] if self.T == 6 else (0,) * self.T

    def kwargs(self):
        return dict(T=self.T, C=self.C, P=self.P, solve=self.solve_mode, basis=list(self.basis),
                    export_flat=self.export_flat, nb_basis=list(self.nb_basis), M=self.M, nb_r=self.nb_r,
                    n_irls0=self.n_irls0, vread=self.vread, residual_sigma=self.residual_sigma,
                    lam_max=self.lam_max, huber_tau=self.huber_tau)

    # -------------------------------------------------------------- templates and design
    def frame_luts(self):
        if self.luts_angle is None:
            return [self.lut]
        return [self.luts_angle[a] for a in self.ang]

    @torch.no_grad()
    def templates(self, dxy, z, doff, which):
        """[n, Tg, C, len(which), P, P]: 4Pi channel PSF basis at (dxy + doff_c, z), normalized by sum_patch inc."""
        n = len(z)
        C, P = self.C, self.P
        luts = self.frame_luts()
        out = torch.zeros(n, len(luts), C, len(which), P, P, device=z.device)
        if n == 0:
            return out
        zc = z.clamp(-0.58, 0.58)
        done = {}
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            for g, lut in enumerate(luts):
                if id(lut) in done:
                    out[:, g] = out[:, done[id(lut)]]
                    continue
                done[id(lut)] = g
                for c in range(C):
                    pos = torch.stack([dxy[:, 0] + doff[:, c, 0], dxy[:, 1] + doff[:, c, 1], zc], 1)
                    v, gx, gy, gz = fourpi_component(lut, 0, c, pos, True)
                    s = v.sum((-1, -2), keepdim=True).clamp(min=1e-6)
                    cols = {'inc': v, 'dx': gx, 'dy': gy, 'dz': 0.1 * gz}
                    if 'cr' in which:
                        cols['cr'] = fourpi_component(lut, 1, c, pos)
                    if 'ci' in which:
                        cols['ci'] = fourpi_component(lut, 2, c, pos)
                    out[:, g, c] = torch.stack([cols[k] / s for k in which], 1)
        return out

    @torch.no_grad()
    def design(self, det, nbr):
        """Local design G [n, Tg, C, ncol, P*P] (target basis | M neighbours x nb_basis | scalar 1) and Bt."""
        n = len(det['z'])
        C, P, M = self.C, self.P, self.M
        dev = det['z'].device
        Bt = self.templates(det['dxy'], det['z'], det['doff'], self.basis)
        Tg = Bt.shape[1]
        cols = [Bt.reshape(n, Tg, C, self.Kt, P * P)]
        if M:
            ii = nbr.clamp(min=0)
            have = (nbr >= 0)
            if 'nb_tmpl' in det:
                Bn_src = det['nb_tmpl']
            else:
                Bn_own = (Bt[:, :, :, [self.basis.index(k) for k in self.nb_basis]]
                          if set(self.nb_basis) <= set(self.basis)
                          else self.templates(det['dxy'], det['z'], det['doff'], self.nb_basis))
                Bn_src = Bn_own[ii]
            s = (det['nb_ctr'] if 'nb_ctr' in det else det['ctr'][ii]) - det['ctr'][:, None]
            o = torch.arange(P, device=dev)
            sx = o[None, None, None, :] - s[..., 0, None]
            sy = o[None, None, None, :] - s[..., 1, None]
            vx = (sx >= 0) & (sx < P)
            vy = (sy >= 0) & (sy < P)
            src = (sy.clamp(0, P - 1)[..., :, None] * P + sx.clamp(0, P - 1)[..., None, :]).reshape(n, M, 1, C, 1, P * P)
            m = (vy[..., :, None] & vx[..., None, :]).reshape(n, M, 1, C, 1, P * P) & have[:, :, None, None, None, None]
            Bs = torch.gather(Bn_src.reshape(n, M, Tg, C, self.Kn, P * P), 5, src.expand(-1, -1, Tg, -1, self.Kn, -1)) * m
            cols.append(Bs.permute(0, 2, 3, 1, 4, 5).reshape(n, Tg, C, M * self.Kn, P * P))
        cols.append(torch.ones(n, Tg, C, 1, P * P, device=dev))
        return torch.cat(cols, 3), Bt

    def ls(self, G, y, bt, Wp):
        """Per (n, t, c): a = (G W G^T)^-1 G W (y - bt)."""
        G = G.expand(-1, Wp.shape[1], -1, -1, -1)
        Gw = G * Wp[:, :, :, None, :]
        A = torch.einsum('ntckq,ntcjq->ntckj', Gw, G)
        r = torch.einsum('ntckq,ntcq->ntck', Gw, y - bt)
        dA = A.diagonal(dim1=-2, dim2=-1)
        empty = (dA <= 1e-12 * dA.amax(-1, keepdim=True).clamp(min=1e-30)).to(A.dtype)
        A = A + torch.diag_embed(empty * dA.amax(-1, keepdim=True).clamp(min=1e-12))
        a, L = spd_solve(A, r, self.ridge)
        return a, L, Gw

    def rows(self):
        r = list(range(self.Kt))
        if self.export_flat:
            r.append(self.ncol - 1)
        return r

    # -------------------------------------------------------------- weights (0 parameters)
    @torch.no_grad()
    def _residual_weights(self, frames, mu0f):
        """Frame-shared 0-parameter empirical-Bayes weights Vf [B, T, C, H, W], var_extra, ve_ratio."""
        mu0w = mu0f.mean(1, keepdim=True).expand_as(mu0f)
        v_base = mu0w.clamp(min=self.eps) + self.vread
        return residual_excess_variance(
            frames, mu0f, v_base,
            sigma_s=self.residual_sigma, lam_max=self.lam_max, huber_tau=self.huber_tau,
        )

    # -------------------------------------------------------------- local solve
    @torch.no_grad()
    def pass0(self, G, y, b0, valid):
        mu = b0.clamp(min=self.eps)
        for _ in range(max(1, self.n_irls0)):
            Wp = valid / (mu.clamp(min=self.eps) + self.vread)
            a, _, _ = self.ls(G, y, b0, Wp)
            mu = b0 + model_image(a, G)
        return mu, a

    @torch.no_grad()
    def solve_core(self, det, nbr, yq, bt, Wp, a_head=None, G=None, Bt=None, veq=None):
        """Local solve from data, background and weight patches yq / bt / Wp [n, T, C, P*P]."""
        n, T, C, Q = yq.shape
        P = self.P
        if G is None:
            G, Bt = self.design(det, nbr)
        a, L, Gw = self.ls(G, yq, bt, Wp)
        rows = self.rows()
        Ainv = torch.cholesky_inverse(L)
        Weff = torch.einsum('ntckj,ntcjq->ntckq', Ainv[..., rows, :], Gw)
        Y = a[..., rows]
        mu1 = bt + model_image(a, G)
        V = mu1.clamp(min=self.eps) + self.vread + (veq if veq is not None else 0.0)
        S = torch.einsum('ntckq,ntcjq->ntckj', Weff * V[:, :, :, None], Weff)
        S = S + 1e-6 * torch.diag_embed(S.diagonal(dim1=-2, dim2=-1))
        L0 = chol_robust(S)
        own = model_image(a[..., :self.Kt], G[:, :, :, :self.Kt])
        Wx, Wsx = Weff.reshape(n, T, C, self.K, P, P), Weff.sum(-1)
        if G.shape[1] == 1:
            Wx, Wsx = Wx[:, 0], Wsx[:, 0]
        return dict(Y=Y, W=Wx, Wsum=Wsx, S=S, L0=L0, Lb=L0,
                    a_head=torch.zeros(n, T + C * self.K, device=yq.device),
                    a_all=a, mu1=mu1, bt=bt, Wp=Wp, Bt=Bt, own=own, G=G)

    @torch.no_grad()
    def forward(self, frames, b0, det, nbr=None):
        """frames / b0 [B, T, C, H, W], det dict -> read-outs Y, effective windows W, exact sandwich Lb = L0."""
        if self.solve_mode == 'field':
            return self.forward_field(frames, b0, det)
        frames, b0 = frames.float(), b0.float()
        b = det['b'].long()
        if nbr is None:
            nbr = neighbours(b, det['x'], det['y'], self.M, self.nb_r)
        P = self.P
        y, valid = gather_patches(frames, b, det['ctr'], P)
        b0p, _ = gather_patches(b0, b, det['ctr'], P)
        n, T, C = y.shape[:3]
        Q = P * P
        G, Bt = self.design(det, nbr)
        mu0, a0 = self.pass0(G, y.reshape(n, T, C, Q), b0p.reshape(n, T, C, Q), valid[:, None].float().reshape(n, 1, C, Q))
        own0 = model_image(a0[..., :self.Kt], G[:, :, :, :self.Kt]).reshape(n, T, C, P, P)
        ownf = paint(frames.shape, b, det['ctr'], own0, frames.device)
        mu0f = b0 + ownf
        Vf, var_extra, ve_ratio = self._residual_weights(frames, mu0f)
        Vf_p, _ = gather_patches(Vf, b, det['ctr'], P)
        ve_p, _ = gather_patches(var_extra.expand_as(frames), b, det['ctr'], P)
        vf = valid[:, None].float().reshape(n, 1, C, Q)
        o = self.solve_core(det, nbr, y.reshape(n, T, C, Q), b0p.reshape(n, T, C, Q),
                            Vf_p.reshape(n, T, C, Q) * vf, G=G, Bt=Bt, veq=ve_p.reshape(n, T, C, Q))
        o.update(bgmap=b0, nbr=nbr, Y0=a0[..., :1], var_extra=var_extra, ve_ratio=ve_ratio,
                 patches=dict(y=y, b0p=b0p, mu0p=mu0.reshape(n, T, C, P, P), valid=valid))
        return o

    # -------------------------------------------------------------- field-wide solve (default)
    def field_geometry(self, det, B, H, W):
        """Per-batch geometry for field-wide solve (target columns + 1 scalar offset per frame/channel)."""
        n = len(det['z'])
        C, P = self.C, self.P
        Q = P * P
        dev = det['z'].device
        b = det['b'].long()
        ctr = det['ctr'].long()
        Bt = self.templates(det['dxy'], det['z'], det['doff'], self.basis)
        Tg = Bt.shape[1]
        cols = [Bt.reshape(n, Tg, C, self.Kt, Q)]
        if self.export_flat:
            cols.append(torch.ones(n, Tg, C, 1, Q, device=dev))
        Bj = torch.cat(cols, 3)
        kd = Bj.shape[3]
        slot, Dmax = window_slots(b, B)
        U = Dmax * kd + 1                              # +1 scalar background offset per (frame, channel)
        R = slot[:, None] * kd + torch.arange(kd, device=dev)[None]
        rows_loc = torch.as_tensor(self.rows_field(), device=dev)
        pj, pi, s = field_pairs(b, ctr, P)
        Bs = shift_cols(Bj[pi], s, P) if len(pj) else Bj.new_zeros(0, Tg, C, kd, Q)
        pp = torch.ones(n, C, 1, Q, device=dev)
        fp = torch.ones(1, H * W, device=dev)
        return dict(n=n, B=B, H=H, W=W, b=b, ctr=ctr, Bj=Bj, Bt=Bt, kd=kd, slot=slot, Dmax=Dmax, U=U, R=R,
                    Rexp=slot[:, None] * kd + rows_loc[None], Pi=torch.arange(U - 1, U, device=dev),
                    pj=pj, pi=pi, s=s, Bs=Bs, pp=pp, fp=fp)

    def rows_field(self):
        return list(range(self.Kt)) + ([self.Kt] if self.export_flat else [])

    def field_system(self, g, Vf, Rf=None, chunk=1024):
        """Normal matrix A [B, T, C, U, U] (and RHS r [B, T, C, U] if Rf is given)."""
        B, T, C, H, W = Vf.shape
        n, kd, U, P = g['n'], g['kd'], g['U'], self.P
        Q = P * P
        b, R, Pi = g['b'], g['R'], g['Pi']
        Bj = g['Bj'].expand(n, T, C, kd, Q)
        Vp = gather_patches(Vf, b, g['ctr'], P)[0].reshape(n, T, C, Q)
        BV = Bj * Vp[:, :, :, None]
        A = Vf.new_zeros(B, U, U, T, C)
        p3 = lambda X: X.permute(0, 3, 4, 1, 2)
        if n:
            A.index_put_((b[:, None, None], R[:, :, None], R[:, None, :]), p3(BV @ Bj.transpose(-1, -2)), accumulate=True)
            Ajp = BV @ g['pp'][:, None].transpose(-1, -2)
            A.index_put_((b[:, None, None], R[:, :, None], Pi[None, None, :]), p3(Ajp), accumulate=True)
            A.index_put_((b[:, None, None], Pi[None, :, None], R[:, None, :]), p3(Ajp.transpose(-1, -2)), accumulate=True)
            pj, pi = g['pj'], g['pi']
            for k0 in range(0, len(pj), chunk):
                sl = slice(k0, k0 + chunk)
                Ac = BV[pj[sl]] @ g['Bs'][sl].transpose(-1, -2)
                A.index_put_((b[pj[sl]][:, None, None], R[pj[sl]][:, :, None], R[pi[sl]][:, None, :]), p3(Ac), accumulate=True)
        fp = g['fp']
        App = torch.einsum('btcq,pq,rq->bprtc', Vf.reshape(B, T, C, H * W), fp, fp)
        A.index_put_((torch.arange(B, device=Vf.device)[:, None, None], Pi[None, :, None], Pi[None, None, :]), App, accumulate=True)
        A = A.permute(0, 3, 4, 1, 2)
        if Rf is None:
            return A
        Rp = gather_patches(Rf, b, g['ctr'], P)[0].reshape(n, T, C, Q)
        r = Vf.new_zeros(B, U, T, C)
        if n:
            r.index_put_((b[:, None], R), (Bj @ Rp[..., None])[..., 0].permute(0, 3, 1, 2), accumulate=True)
        r.index_put_((torch.arange(B, device=Vf.device)[:, None], Pi[None, :]),
                     torch.einsum('btcq,pq->bptc', Rf.reshape(B, T, C, H * W), fp), accumulate=True)
        return A, r.permute(0, 2, 3, 1)

    def field_ls(self, A, r, inverse=True):
        if A.shape[-1] > 1500 and A.shape[1] > 1:
            # Slice over independent time frames T to cut peak VRAM 6x on ultra-dense frames (bit-identical)
            us_l, ainv_l = [], []
            for t in range(A.shape[1]):
                ut, ait = self.field_ls(A[:, t:t + 1], r[:, t:t + 1], inverse=inverse)
                us_l.append(ut)
                if inverse:
                    ainv_l.append(ait)
            return torch.cat(us_l, 1), (torch.cat(ainv_l, 1) if inverse else None)
        d = A.diagonal(dim1=-2, dim2=-1)
        empty = d <= 1e-12 * d.amax(-1, keepdim=True).clamp(min=1e-30)
        A = A + torch.diag_embed(empty.to(A.dtype))
        s = torch.where(empty, torch.ones_like(d), d).clamp(min=1e-30).rsqrt()
        As = s[..., :, None] * A * s[..., None, :]
        us, L = spd_solve(As, r * s, self.ridge)
        Ainv = s[..., :, None] * torch.cholesky_inverse(L) * s[..., None, :] if inverse else None
        return us * s, Ainv

    def field_model(self, g, u, shape, own_only=False):
        B, T, C, H, W = shape
        n, kd, P = g['n'], g['kd'], self.P
        up = u.permute(0, 3, 1, 2)
        a = up[g['b'][:, None], g['R']].permute(0, 2, 3, 1)
        Bj = g['Bj'].expand(n, T, C, kd, P * P)
        own = (a[..., :self.Kt, None] * Bj[..., :self.Kt, :]).sum(3).reshape(n, T, C, P, P)
        allp = (a[..., None] * Bj).sum(3).reshape(n, T, C, P, P)
        f = paint(shape, g['b'], g['ctr'], own if own_only else allp, u.device)
        if not own_only:
            f = f + torch.einsum('btcp,pq->btcq', u[..., g['Pi']], g['fp']).reshape(B, T, C, H, W)
        return f, own

    @torch.no_grad()
    def field_pass0(self, g, y, b0):
        mu = b0.clamp(min=self.eps)
        for _ in range(max(1, self.n_irls0)):
            Vf = 1.0 / (mu.clamp(min=self.eps) + self.vread)
            A, r = self.field_system(g, Vf, Vf * (y - b0))
            u, _ = self.field_ls(A, r, inverse=False)
            model, own = self.field_model(g, u, y.shape)
            mu = b0 + model
        return mu, u, own

    def field_windows(self, g, Ainv, Vf, chunk=1024):
        B, T, C, H, W = Vf.shape
        n, P = g['n'], self.P
        Q = P * P
        b, R, Rexp, Pi = g['b'], g['R'], g['Rexp'], g['Pi']
        Ap = Ainv.permute(0, 3, 4, 1, 2)
        p5 = lambda X: X.permute(0, 3, 4, 1, 2)
        h = p5(Ap[b[:, None, None], Rexp[:, :, None], R[:, None, :]]) @ g['Bj']
        lhs_p = p5(Ap[b[:, None, None], Rexp[:, :, None], Pi[None, None, :]])
        rhs_p = g['pp'][:, None]
        # Elementwise outer product avoids PyTorch cuBLAS bug on high-density (..., r, 1) @ (..., 1, Q)
        h = h + (lhs_p * rhs_p if lhs_p.shape[-1] == 1 and rhs_p.shape[-2] == 1 else (lhs_p @ rhs_p))
        pj, pi = g['pj'], g['pi']
        for k0 in range(0, len(pj), chunk):
            sl = slice(k0, k0 + chunk)
            hc = Ap[b[pj[sl]][:, None, None], Rexp[pj[sl]][:, :, None], R[pi[sl]][:, None, :]].permute(0, 3, 4, 1, 2) @ g['Bs'][sl]
            h = h.index_add(0, pj[sl], hc)
        Vp = gather_patches(Vf, b, g['ctr'], P)[0].reshape(n, T, C, Q)
        return h * Vp[:, :, :, None]

    def field_rows(self, g, M):
        Mp = M.permute(0, 3, 4, 1, 2)
        return Mp[g['b'][:, None, None], g['Rexp'][:, :, None], g['Rexp'][:, None, :]].permute(0, 3, 4, 1, 2)

    def field_gram(self, g, Ainv, M):
        if M.shape[-1] > 1500 and M.shape[1] > 1:
            return torch.cat([self.field_gram(g, Ainv[:, t:t + 1], M[:, t:t + 1]) for t in range(M.shape[1])], 1)
        d = M.diagonal(dim1=-2, dim2=-1)
        empty = d <= 1e-12 * d.amax(-1, keepdim=True).clamp(min=1e-30)
        M = M + torch.diag_embed(empty.to(M.dtype))
        sc = torch.where(empty, torch.ones_like(d), d).clamp(min=1e-30).sqrt()
        Ms = M / (sc[..., :, None] * sc[..., None, :])
        I = torch.eye(M.shape[-1], device=M.device)
        Ls, info = torch.linalg.cholesky_ex(Ms + 1e-7 * I)
        for eps in (1e-6, 1e-5, 1e-4, 1e-3):
            bad = (info > 0) | ~torch.isfinite(Ls).flatten(-2).all(-1)
            if not bool(bad.any()):
                break
            L2, i2 = torch.linalg.cholesky_ex(Ms + eps * I)
            Ls = torch.where(bad[..., None, None], L2, Ls)
            info = torch.where(bad, i2, info)
        X = Ls.transpose(-1, -2) @ (sc[..., :, None] * Ainv)
        return self.field_rows(g, X.transpose(-1, -2) @ X)

    def field_response(self, o, X):
        """Read-outs of an image X [B, T, C, H, W] through the full-field effective windows of every detection -> [n, T, C, K]."""
        if o.get('Ainv') is None:
            raise RuntimeError('field_response requires dense Ainv; set J.use_cc = False before calling J(...)')
        g = o['geo']
        _, r = self.field_system(g, o['Vf'], o['Vf'] * X)
        u = (o['Ainv'] @ r[..., None])[..., 0]
        return u.permute(0, 3, 1, 2)[g['b'][:, None], g['Rexp']].permute(0, 2, 3, 1)

    def field_chunks(self, b, B):
        cnt = torch.bincount(b, minlength=B).cpu().numpy() if len(b) else np.zeros(B, int)
        if getattr(self, 'use_cc', True) and B > 1 and int(cnt.max()) >= 40:
            return [[w] for w in range(B)]
        budget = float(getattr(self, 'field_mem_gb', 4.0)) * 1e9
        kd = self.Kt + (1 if self.export_flat else 0)
        cost = 12 * 4 * self.T * self.C * (cnt * kd + 1.0) ** 2
        if cost.sum() <= budget or B == 1:
            return [list(range(B))]
        out, cur, acc = [], [], 0.0
        for w in range(B):
            if cur and acc + cost[w] > budget:
                out.append(cur)
                cur, acc = [], 0.0
            cur.append(w)
            acc += cost[w]
        out.append(cur)
        return out

    @torch.no_grad()
    def forward_field(self, frames, b0, det):
        frames, b0 = frames.float(), b0.float()
        B = frames.shape[0]
        chunks = self.field_chunks(det['b'].long(), B)
        if len(chunks) == 1:
            return self._forward_field(frames, b0, det)
        dets, outs = [], []
        for ch in chunks:
            chv = torch.as_tensor(ch, device=frames.device)
            remap = torch.full((B,), -1, dtype=torch.long, device=frames.device)
            remap[chv] = torch.arange(len(ch), device=frames.device)
            sel = torch.nonzero(remap[det['b'].long()] >= 0)[:, 0]
            dc = {k: (v[sel] if torch.is_tensor(v) and v.dim() and len(v) == len(det['b']) else v) for k, v in det.items()}
            dc['b'] = remap[det['b'].long()[sel]]
            dets.append((chv, sel, dc))
            outs.append(self._forward_field(frames[chv], b0[chv], dc))
        n = len(det['b'])
        order = torch.cat([sel for _, sel, _ in dets])
        inv = torch.empty_like(order)
        inv[order] = torch.arange(n, device=order.device)
        out = {}
        for k, v in outs[0].items():
            if k in ('bgmap', 'var_extra', 've_ratio'):
                out[k] = torch.zeros(B, *v.shape[1:], device=v.device, dtype=v.dtype)
                for (chv, _, _), o in zip(dets, outs):
                    out[k][chv] = o[k]
            elif k == 'patches':
                out[k] = {kk: torch.cat([o[k][kk] for o in outs])[inv] for kk in v}
            elif torch.is_tensor(v) and v.dim() and k not in ('Ainv', 'Vf'):
                out[k] = torch.cat([o[k] for o in outs])[inv]
            elif k == 'n_unknowns':
                out[k] = max(o[k] for o in outs)
            elif k == 'n_pairs':
                out[k] = sum(o[k] for o in outs)
        out['chunks'] = [dict(windows=chv, geo=o['geo'], Ainv=o['Ainv'], Vf=o['Vf']) for (chv, _, _), o in zip(dets, outs)]
        return out

    @torch.no_grad()
    def _forward_field_cc(self, frames, b0, det):
        """Exact connected-component block Cholesky + rank-1 Schur complement for B=1 dense windows.
        Mathematically equivalent to dense _forward_field without allocating U x U matrices."""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        B, T, C, H, W = frames.shape
        assert B == 1
        P = self.P
        Q = P * P
        dev = frames.device
        g = self.field_geometry(det, 1, H, W)
        n, kd = g['n'], g['kd']
        if n == 0:
            return self._forward_field_dense(frames, b0, det)

        pj_np = g['pj'].cpu().numpy()
        pi_np = g['pi'].cpu().numpy()
        adj = csr_matrix((np.ones(len(pj_np), np.int8), (pj_np, pi_np)), shape=(n, n))
        nc, labels = connected_components(adj, directed=False)
        comp_members = [[] for _ in range(nc)]
        for i_em, lb in enumerate(labels):
            comp_members[lb].append(i_em)

        buckets = {}
        for mem in comp_members:
            m = len(mem)
            pad = m if m <= 4 else (8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else (64 if m <= 64 else m))))
            buckets.setdefault(pad, []).append(mem)

        em_to_loc = np.zeros((n, 3), dtype=np.int64)
        bucket_list = []
        for bid, (pad, grps) in enumerate(sorted(buckets.items())):
            G_n = len(grps)
            em_idx = np.full((G_n, pad), -1, dtype=np.int64)
            for gi, mem in enumerate(grps):
                for li, e_id in enumerate(mem):
                    em_idx[gi, li] = e_id
                    em_to_loc[e_id] = (bid, gi, li)
            bucket_list.append((pad, G_n, torch.as_tensor(em_idx, device=dev)))

        pair_b = [[] for _ in range(len(bucket_list))]
        for idx_p, (ej, ei) in enumerate(zip(pj_np, pi_np)):
            bid, gi, lj = em_to_loc[ej]
            _, _, li = em_to_loc[ei]
            pair_b[bid].append((idx_p, gi, lj, li))
        pair_tensors = []
        for lst in pair_b:
            if lst:
                arr = np.array(lst, dtype=np.int64)
                pair_tensors.append(tuple(torch.as_tensor(arr[:, k], device=dev) for k in range(4)))
            else:
                pair_tensors.append(None)

        Bj = g['Bj'].expand(n, T, C, kd, Q)
        pp = g['pp'][:, None]
        b_zero, ctr, Bs = g['b'], g['ctr'], g['Bs']
        rk = torch.arange(kd, device=dev)
        rows_loc = self.rows_field()

        def build_blocks(Vf, Rf=None):
            Vp = gather_patches(Vf, b_zero, ctr, P)[0].reshape(n, T, C, Q)
            BV = Bj * Vp[:, :, :, None]
            D_diag = BV @ Bj.transpose(-1, -2)
            c_em = (BV @ pp.transpose(-1, -2))[..., 0]
            s_bg = Vf.reshape(T, C, H * W).sum(-1)
            n_pairs = len(g['pj'])
            D_off = None
            if n_pairs:
                offs = []
                for k0 in range(0, n_pairs, 1024):
                    sl = slice(k0, k0 + 1024)
                    offs.append(BV[g['pj'][sl]] @ Bs[sl].transpose(-1, -2))
                D_off = torch.cat(offs, 0)
            D_list = []
            for bid, (pad, G_n, em_t) in enumerate(bucket_list):
                mU = pad * kd
                Db = torch.zeros((G_n, mU, mU, T, C), device=dev, dtype=Vf.dtype)
                gi_v, li_v = torch.nonzero(em_t >= 0, as_tuple=True)
                e_v = em_t[gi_v, li_v]
                r0 = li_v[:, None] * kd + rk[None, :]
                Db[gi_v[:, None, None], r0[:, :, None], r0[:, None, :]] = D_diag[e_v].permute(0, 3, 4, 1, 2)
                pt = pair_tensors[bid]
                if pt is not None:
                    p_idx, p_gi, p_lj, p_li = pt
                    rj = p_lj[:, None] * kd + rk[None, :]
                    ri = p_li[:, None] * kd + rk[None, :]
                    Db.index_put_((p_gi[:, None, None], rj[:, :, None], ri[:, None, :]),
                                  D_off[p_idx].permute(0, 3, 4, 1, 2), accumulate=True)
                D_list.append(Db.permute(0, 3, 4, 1, 2))
            if Rf is None:
                return D_list, c_em, s_bg
            Rp = gather_patches(Rf, b_zero, ctr, P)[0].reshape(n, T, C, Q)
            r_em = (Bj @ Rp[..., None])[..., 0]
            r_bg = Rf.reshape(T, C, H * W).sum(-1)
            return D_list, c_em, s_bg, r_em, r_bg

        def solve_blocks(D_list, c_em, s_bg, r_em, r_bg, need_inv=False):
            z_em = torch.empty((n, T, C, kd), device=dev, dtype=c_em.dtype)
            x_em = torch.empty((n, T, C, kd), device=dev, dtype=c_em.dtype)
            Dinv_list = [] if need_inv else None
            for bid, (pad, G_n, em_t) in enumerate(bucket_list):
                Db = D_list[bid]
                mU = pad * kd
                gi_v, li_v = torch.nonzero(em_t >= 0, as_tuple=True)
                e_v = em_t[gi_v, li_v]
                d = Db.diagonal(dim1=-2, dim2=-1)
                empty = d <= 1e-12 * d.amax(-1, keepdim=True).clamp(min=1e-30)
                Db_reg = Db + torch.diag_embed(empty.to(Db.dtype))
                sc = torch.where(empty, torch.ones_like(d), d).clamp(min=1e-30).rsqrt()
                As = sc[..., :, None] * Db_reg * sc[..., None, :]
                rhs = torch.zeros((G_n, pad, kd, T, C, 2), device=dev, dtype=c_em.dtype)
                rhs[gi_v, li_v, :, :, :, 0] = c_em[e_v].permute(0, 3, 1, 2)
                rhs[gi_v, li_v, :, :, :, 1] = r_em[e_v].permute(0, 3, 1, 2)
                rhs = rhs.reshape(G_n, mU, T, C, 2).permute(0, 2, 3, 1, 4)
                eye = torch.eye(mU, device=dev, dtype=As.dtype)
                L, info = torch.linalg.cholesky_ex(As + self.ridge * eye)
                for eps in (1e-5, 1e-4, 1e-3, 1e-2):
                    bad = (info > 0) | ~torch.isfinite(L).flatten(-2).all(-1)
                    if not bool(bad.any()):
                        break
                    L2, i2 = torch.linalg.cholesky_ex(As + eps * eye)
                    L = torch.where(bad[..., None, None], L2, L)
                    info = torch.where(bad, i2, info)
                sol = torch.cholesky_solve(rhs * sc[..., None], L) * sc[..., None]
                sol_u = sol.reshape(G_n, T, C, pad, kd, 2)
                z_em[e_v] = sol_u[gi_v, :, :, li_v, :, 0]
                x_em[e_v] = sol_u[gi_v, :, :, li_v, :, 1]
                if need_inv:
                    Dinv_list.append(sc[..., :, None] * torch.cholesky_inverse(L) * sc[..., None, :])
            schur = (s_bg * (1.0 + self.ridge) - (c_em * z_em).sum((0, 3))).clamp(min=1e-12)
            u_bg = (r_bg - (z_em * r_em).sum((0, 3))) / schur
            u_em = x_em - z_em * u_bg[None, :, :, None]
            return u_em, u_bg, z_em, schur, Dinv_list

        # Pass 0 IRLS
        mu = b0.clamp(min=self.eps)
        u_em0 = None
        for _ in range(max(1, self.n_irls0)):
            Vf0 = 1.0 / (mu.clamp(min=self.eps) + self.vread)
            Dl, ce, sb, re, rb = build_blocks(Vf0, Vf0 * (frames - b0))
            u_em0, u_bg0, _, _, _ = solve_blocks(Dl, ce, sb, re, rb, need_inv=False)
            allp0 = (u_em0[..., None] * Bj).sum(3).reshape(n, T, C, P, P)
            mu = b0 + paint(frames.shape, b_zero, ctr, allp0, dev) + u_bg0[None, :, :, None, None]

        Vf, var_extra, ve_ratio = self._residual_weights(frames, mu)
        Dl, ce, sb, re, rb = build_blocks(Vf, Vf * (frames - b0))
        u_em, u_bg, z_em, schur, Dinv_list = solve_blocks(Dl, ce, sb, re, rb, need_inv=True)
        Y = u_em[..., rows_loc]
        inv_s = 1.0 / schur

        # Exact effective windows Weff
        h = torch.zeros((n, T, C, len(rows_loc), Q), device=dev, dtype=Vf.dtype)
        z_patch = (z_em[..., None] * Bj).sum(3) - 1.0
        if len(g['pj']):
            for k0 in range(0, len(g['pj']), 1024):
                sl = slice(k0, k0 + 1024)
                z_patch = z_patch.index_add(0, g['pj'][sl], (z_em[g['pi'][sl]][..., None] * Bs[sl]).sum(3))
        h = h + (z_em[..., rows_loc] * inv_s[None, :, :, None])[..., None] * z_patch[:, :, :, None, :]
        for bid, (pad, G_n, em_t) in enumerate(bucket_list):
            Dinv = Dinv_list[bid].reshape(G_n, T, C, pad, kd, pad, kd)
            gi_v, li_v = torch.nonzero(em_t >= 0, as_tuple=True)
            e_v = em_t[gi_v, li_v]
            h[e_v] = h[e_v] + Dinv[gi_v, :, :, li_v, :, li_v, :][..., rows_loc, :] @ Bj[e_v]
            pt = pair_tensors[bid]
            if pt is not None:
                p_idx, p_gi, p_lj, p_li = pt
                for k0 in range(0, len(p_idx), 1024):
                    sl = slice(k0, k0 + 1024)
                    D_pair = Dinv[p_gi[sl], :, :, p_lj[sl], :, p_li[sl], :][..., rows_loc, :]
                    h = h.index_add(0, g['pj'][p_idx[sl]], D_pair @ Bs[p_idx[sl]])
        Vp = gather_patches(Vf, b_zero, ctr, P)[0].reshape(n, T, C, Q)
        Weff = h * Vp[:, :, :, None]

        # Exact model1, own, and guaranteed-PSD block-Cholesky sandwich S
        own = (u_em[..., :self.Kt, None] * Bj[..., :self.Kt, :]).sum(3).reshape(n, T, C, P, P)
        allp = (u_em[..., None] * Bj).sum(3).reshape(n, T, C, P, P)
        mu1f = b0 + paint(frames.shape, b_zero, ctr, allp, dev) + u_bg[None, :, :, None, None]
        Vf_var = mu1f.clamp(min=self.eps) + self.vread + var_extra.expand_as(frames)
        Ml, mc, ms = build_blocks(Vf * Vf * Vf_var)

        w_em = torch.empty_like(z_em)
        dw_em = torch.empty_like(z_em)
        S = torch.empty((n, T, C, len(rows_loc), len(rows_loc)), device=dev, dtype=Vf.dtype)
        for bid, (pad, G_n, em_t) in enumerate(bucket_list):
            Mb = Ml[bid]
            Dinv = Dinv_list[bid]
            mU = pad * kd
            gi_v, li_v = torch.nonzero(em_t >= 0, as_tuple=True)
            e_v = em_t[gi_v, li_v]
            zb = torch.zeros((G_n, pad, kd, T, C), device=dev, dtype=Vf.dtype)
            zb[gi_v, li_v] = z_em[e_v].permute(0, 3, 1, 2)
            zb = zb.reshape(G_n, mU, T, C).permute(0, 2, 3, 1)
            cb = torch.zeros((G_n, pad, kd, T, C), device=dev, dtype=Vf.dtype)
            cb[gi_v, li_v] = mc[e_v].permute(0, 3, 1, 2)
            cb = cb.reshape(G_n, mU, T, C).permute(0, 2, 3, 1)
            wb = (Mb @ zb[..., None])[..., 0] - cb
            dwb = (Dinv @ wb[..., None])[..., 0]
            w_em[e_v] = wb.reshape(G_n, T, C, pad, kd)[gi_v, :, :, li_v, :]
            dw_em[e_v] = dwb.reshape(G_n, T, C, pad, kd)[gi_v, :, :, li_v, :]
            # Guaranteed-PSD bucket sandwich: X = L_M^T @ (sc_M * Dinv), S_i = X_i^T @ X_i
            dm = Mb.diagonal(dim1=-2, dim2=-1)
            em_m = dm <= 1e-12 * dm.amax(-1, keepdim=True).clamp(min=1e-30)
            Mb_reg = Mb + torch.diag_embed(em_m.to(Mb.dtype))
            sc_m = torch.where(em_m, torch.ones_like(dm), dm).clamp(min=1e-30).sqrt()
            Ms = Mb_reg / (sc_m[..., :, None] * sc_m[..., None, :])
            eye_m = torch.eye(mU, device=dev, dtype=Ms.dtype)
            Lm, im = torch.linalg.cholesky_ex(Ms + 1e-7 * eye_m)
            for eps in (1e-6, 1e-5, 1e-4, 1e-3):
                bad = (im > 0) | ~torch.isfinite(Lm).flatten(-2).all(-1)
                if not bool(bad.any()):
                    break
                L2, i2 = torch.linalg.cholesky_ex(Ms + eps * eye_m)
                Lm = torch.where(bad[..., None, None], L2, Lm)
                im = torch.where(bad, i2, im)
            Xb = Lm.transpose(-1, -2) @ (sc_m[..., :, None] * Dinv)           # [G_n, T, C, mU, mU]
            Xb_u = Xb.reshape(G_n, T, C, mU, pad, kd)
            Xe = Xb_u[gi_v, :, :, :, li_v][..., rows_loc]                     # [nv, T, C, mU, K]
            S[e_v] = Xe.transpose(-1, -2) @ Xe

        w_bg = (mc * z_em).sum((0, 3)) - ms
        q = ((z_em * w_em).sum((0, 3)) - w_bg).clamp(min=0.0)
        zi = z_em[..., rows_loc]
        dwi = dw_em[..., rows_loc]
        S = (S
             + inv_s[None, :, :, None, None] * (dwi[..., :, None] * zi[..., None, :] + zi[..., :, None] * dwi[..., None, :])
             + (q * inv_s * inv_s)[None, :, :, None, None] * (zi[..., :, None] * zi[..., None, :]))
        S = 0.5 * (S + S.transpose(-1, -2))
        S = S + 1e-6 * torch.diag_embed(S.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12))
        L0 = chol_robust(S)

        yq, valid = gather_patches(frames, b_zero, ctr, P)
        mu1 = gather_patches(mu1f, b_zero, ctr, P)[0].reshape(n, T, C, Q)
        btp = gather_patches(b0, b_zero, ctr, P)[0].reshape(n, T, C, Q)
        cnt = torch.bincount(g['pj'], minlength=n) if len(g['pj']) else torch.zeros(n, dtype=torch.long, device=dev)
        nbr = (torch.where(torch.arange(self.M, device=dev)[None] < cnt[:, None].clamp(max=self.M), 0, -1)
               if self.M else torch.full((n, 0), -1, dtype=torch.long, device=dev))
        ownq = own.reshape(n, T, C, Q)
        Wx, Wsx = Weff.reshape(n, T, C, self.K, P, P), Weff.sum(-1)
        if g['Bt'].shape[1] == 1:
            Wx, Wsx = Wx[:, 0], Wsx[:, 0]
        return dict(
            Y=Y, W=Wx, Wsum=Wsx, S=S, L0=L0, Lb=L0,
            a_head=torch.zeros(n, T + C * self.K, device=dev),
            Bt=g['Bt'], own=ownq, mu1=mu1, bt=btp, Wp=Vp, bgmap=b0, nbr=nbr,
            Y0=u_em0[..., :1],
            patches=dict(y=yq, valid=valid), geo=g, Ainv=None, Vf=Vf,
            n_unknowns=g['U'], n_pairs=len(g['pj']),
            var_extra=var_extra, ve_ratio=ve_ratio,
        )

    @torch.no_grad()
    def _forward_field(self, frames, b0, det):
        if frames.shape[0] == 1 and len(det['b']) >= 40 and getattr(self, 'use_cc', True) and not getattr(self, 'field_diag', False):
            return self._forward_field_cc(frames, b0, det)
        return self._forward_field_dense(frames, b0, det)

    @torch.no_grad()
    def _forward_field_dense(self, frames, b0, det):
        B, T, C, H, W = frames.shape
        P = self.P
        Q = P * P
        g = self.field_geometry(det, B, H, W)
        mu0f, u0, _ = self.field_pass0(g, frames, b0)
        Vf, var_extra, ve_ratio = self._residual_weights(frames, mu0f)
        n = g['n']
        A, r = self.field_system(g, Vf, Vf * (frames - b0))
        u, Ainv = self.field_ls(A, r)
        up = u.permute(0, 3, 1, 2)
        Y = up[g['b'][:, None], g['Rexp']].permute(0, 2, 3, 1)
        Weff = self.field_windows(g, Ainv, Vf)
        model1, own = self.field_model(g, u, frames.shape)
        mu1f = b0 + model1
        Vf_var = mu1f.clamp(min=self.eps) + self.vread + var_extra.expand_as(frames)
        S = self.field_gram(g, Ainv, self.field_system(g, Vf * Vf * Vf_var))
        S = S + 1e-6 * torch.diag_embed(S.diagonal(dim1=-2, dim2=-1))
        L0 = chol_robust(S)
        trunc = None
        if getattr(self, 'field_diag', False):
            E = self.field_gram(g, Ainv, self.field_system(g, Vf * Vf)).diagonal(dim1=-2, dim2=-1)
            trunc = (1 - Weff.pow(2).sum(-1) / E.clamp(min=1e-30)).clamp(min=0)
        yq, valid = gather_patches(frames, g['b'], g['ctr'], P)
        mu1 = gather_patches(mu1f, g['b'], g['ctr'], P)[0].reshape(n, T, C, Q)
        btp = gather_patches(b0, g['b'], g['ctr'], P)[0].reshape(n, T, C, Q)
        Vp = gather_patches(Vf, g['b'], g['ctr'], P)[0].reshape(n, T, C, Q)
        cnt = torch.bincount(g['pj'], minlength=n) if len(g['pj']) else torch.zeros(n, dtype=torch.long, device=frames.device)
        nbr = (torch.where(torch.arange(self.M, device=frames.device)[None] < cnt[:, None].clamp(max=self.M), 0, -1)
               if self.M else torch.full((n, 0), -1, dtype=torch.long, device=frames.device))
        ownq = own.reshape(n, T, C, Q)
        Wx, Wsx = Weff.reshape(n, T, C, self.K, P, P), Weff.sum(-1)
        if g['Bt'].shape[1] == 1:
            Wx, Wsx = Wx[:, 0], Wsx[:, 0]
        out = dict(
            Y=Y, W=Wx, Wsum=Wsx, S=S, L0=L0, Lb=L0,
            a_head=torch.zeros(n, T + C * self.K, device=frames.device),
            Bt=g['Bt'], own=ownq, mu1=mu1, bt=btp, Wp=Vp, bgmap=b0, nbr=nbr,
            Y0=u0.permute(0, 3, 1, 2)[g['b'][:, None], g['R'][:, :1]].permute(0, 2, 3, 1),
            patches=dict(y=yq, valid=valid), geo=g, Ainv=Ainv, Vf=Vf,
            n_unknowns=g['U'], n_pairs=len(g['pj']),
            var_extra=var_extra, ve_ratio=ve_ratio,
        )
        if trunc is not None:
            out['trunc_l2'] = trunc
        return out


# ------------------------------------------------------------------------------------------------ helpers
_PACKED_CAN_CACHE = {}


def _packed_canonical_spline(luts):
    """Stack [lut_a0, lut_a1, ...] via IndexedSplines (cached by object ids) for single-call multi-angle eval."""
    from torch_psf.spline import IndexedSplines
    key = tuple(id(lt) for lt in luts)
    cached = _PACKED_CAN_CACHE.get(key)
    if cached is not None:
        return cached
    bank = IndexedSplines([lt.spline for lt in luts], axis='angle')
    # bank.axes == ('angle', 'phase', 'channel') -> select phase=0 (inc) and phase=1:3 (cr, ci), permute -> [nA, 4, k]
    sidx_inc = bank.select(phase=slice(0, 1), channel=slice(0, 4)).permute(0, 2, 1).contiguous()   # [nA, 4, 1]
    sidx_c = bank.select(phase=slice(1, 3), channel=slice(0, 4)).permute(0, 2, 1).contiguous()     # [nA, 4, 2]
    res = (bank, sidx_inc, sidx_c)
    _PACKED_CAN_CACHE[key] = res
    return res


def canonical_basis_and_W(luts, pos_c, coh=1.0, tau=0.003, ridge=1e-6):
    """Single-emitter K=7 basis B [n, nA, 4, 7, Q] and biorthogonal readout W_can [n, nA, 4, 7, Q]
    at per-channel positions pos_c [n, 4, 3] = (off_x + doff_x, off_y + doff_y, z).

    Matches FourPiJointIntensitySolve.templates conventions:
      - z clamped to [-0.58, 0.58] um,
      - [inc, cr, ci, dx, dy, 0.1 * dz] normalized by s = sum_px(inc) per channel so Y[..., 0] is in
        channel photons (and Y[..., 0].sum(2) is total photons across all 4 channels),
      - basis vector 6 is flat 1.0, so W_can @ B^T == I_7 identically (exact constant-bg invariance on k=0..5).
    Zero CUDA->CPU syncs; evaluates derivatives only on the incoherent component and stacks all angles in one call.
    """
    n = pos_c.shape[0]
    dev = pos_c.device
    nA = len(luts)
    P = luts[0].spline.roisize
    Q = P * P
    K = 7
    eye = torch.eye(K, device=dev, dtype=torch.float32)
    pos_cl = torch.stack([pos_c[..., 0], pos_c[..., 1], pos_c[..., 2].clamp(-0.58, 0.58)], -1).float()
    if hasattr(luts[0].spline, 'knots'):
        ps, sidx_inc, sidx_c = _packed_canonical_spline(luts)
        # pos_inc: [n, 1, 4, 1, 3] (stride-0 along nA); sidx_inc: [1, nA, 4, 1] -> [n, nA, 4, 1, P, P]
        pos_inc = pos_cl[:, None, :, None, :]
        v0, gx0, gy0, gz0 = ps.evaluate_splines(pos_inc, sidx_inc[None], True)
        vc = ps.evaluate_splines(pos_inc, sidx_c[None], False)                # [n, nA, 4, 2, P, P]
        inc_raw = v0[:, :, :, 0].reshape(n, nA, 4, Q)
        cr_raw = vc[:, :, :, 0].reshape(n, nA, 4, Q)
        ci_raw = vc[:, :, :, 1].reshape(n, nA, 4, Q)
        gx_raw = gx0[:, :, :, 0].reshape(n, nA, 4, Q)
        gy_raw = gy0[:, :, :, 0].reshape(n, nA, 4, Q)
        gz_raw = gz0[:, :, :, 0].reshape(n, nA, 4, Q)
    else:
        pos_q = pos_cl[:, :, None, :]
        vs, gxs, gys, gzs = [], [], [], []
        for lut in luts:
            Sp = lut.spline
            v_, gx_, gy_, gz_ = Sp.evaluate_splines(pos_q, Sp.spline_index.T[None], True)
            vs.append(v_); gxs.append(gx_); gys.append(gy_); gzs.append(gz_)
        v = torch.stack(vs, 1); gx = torch.stack(gxs, 1); gy = torch.stack(gys, 1); gz = torch.stack(gzs, 1)
        inc_raw = v[:, :, :, 0].reshape(n, nA, 4, Q)
        cr_raw = v[:, :, :, 1].reshape(n, nA, 4, Q)
        ci_raw = v[:, :, :, 2].reshape(n, nA, 4, Q)
        gx_raw = gx[:, :, :, 0].reshape(n, nA, 4, Q)
        gy_raw = gy[:, :, :, 0].reshape(n, nA, 4, Q)
        gz_raw = gz[:, :, :, 0].reshape(n, nA, 4, Q)

    s = inc_raw.sum(-1, keepdim=True).clamp(min=1e-6)                         # [n, nA, 4, 1]
    inc = inc_raw / s
    cr = cr_raw * (float(coh) / s)
    ci = ci_raw * (float(coh) / s)
    dx = gx_raw / s
    dy = gy_raw / s
    dz = 0.1 * gz_raw / s
    one = torch.ones_like(inc)
    B = torch.stack([inc, cr, ci, dx, dy, dz, one], 3)                        # [n, nA, 4, 7, Q]

    V0 = 1.0 / (inc_raw.clamp(min=0.0) + float(tau))                          # [n, nA, 4, Q]
    BV = B * V0[:, :, :, None, :]
    G = BV @ B.transpose(-1, -2)                                              # [n, nA, 4, 7, 7]
    d = G.diagonal(dim1=-2, dim2=-1).clamp(min=1e-30)
    sc = d.rsqrt()
    Gs = sc[..., :, None] * G * sc[..., None, :]
    L, info = torch.linalg.cholesky_ex(Gs + ridge * eye)
    bad = (info > 0) | ~torch.isfinite(L).flatten(-2).all(-1)
    L2, _ = torch.linalg.cholesky_ex(Gs + 1e-3 * eye)
    L = torch.where(bad[..., None, None], L2, L)
    Ginv = sc[..., :, None] * torch.cholesky_inverse(L) * sc[..., None, :]
    W_can = Ginv @ BV                                                         # [n, nA, 4, 7, Q]
    return B, W_can


def project(W, img):
    """Apply effective windows W ([n, T, C, K, P, P] or frame-shared [n, C, K, P, P]) to img [n, T, C, P, P] -> [n, T, C, K]."""
    return torch.einsum('nckpq,ntcpq->ntck', W, img) if W.dim() == 5 else torch.einsum('ntckpq,ntcpq->ntck', W, img)


def block_nll(r, Lb):
    """Gaussian NLL of r [n, T, C, K] under block-Cholesky Lb [n, T, C, K, K] -> nll [n], whitened z [n, T, C, K].
    Uses explicit forward substitution (matching simcode.intensity_solve.templates.forward_subst) so backward
    does not invoke PyTorch's Triton bmm_outer_product kernel (which requires ptxas on PATH)."""
    K = r.shape[-1]
    zs = []
    for k in range(K):
        s = r[..., k]
        if k:
            s = s - (Lb[..., k, :k] * torch.stack(zs, -1)).sum(-1)
        zs.append(s / Lb[..., k, k].clamp(min=1e-12))
    z = torch.stack(zs, -1)
    ld = torch.log(Lb.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12)).sum(-1)
    return (0.5 * z.pow(2).sum(-1) + ld).sum((1, 2)), z


def neighbour_record(det, nbr):
    """Per-detection geometry of neighbours for re-solving stored patches."""
    ii = nbr.clamp(min=0)
    have = nbr >= 0
    return dict(nb_dxy=det['dxy'][ii], nb_z=det['z'][ii], nb_doff=det['doff'][ii],
                nb_shift=(det['ctr'][ii] - det['ctr'][:, None]).to(torch.int16), nb_have=have)


def stored_det(J, dxy, z, doff, rec):
    """Build det dict / nbr for FourPiJointIntensitySolve.solve_core from stored neighbour geometry."""
    n, M = rec['nb_have'].shape
    C = doff.shape[1]
    det = dict(dxy=dxy, z=z, doff=doff, ctr=torch.zeros(n, C, 2, dtype=torch.long, device=z.device))
    nbr = torch.where(rec['nb_have'], torch.zeros_like(rec['nb_have'], dtype=torch.long),
                      torch.full_like(rec['nb_have'], -1, dtype=torch.long))
    if M:
        Tn = J.templates(rec['nb_dxy'].reshape(n * M, 2), rec['nb_z'].reshape(n * M),
                         rec['nb_doff'].reshape(n * M, C, 2), J.nb_basis)
        det['nb_tmpl'] = Tn.reshape(n, M, *Tn.shape[1:])
        det['nb_ctr'] = rec['nb_shift'].long()
    return det, nbr
