"""Per-file SIM pattern and 4Pi phase field of the 4Pi pipelines (network and classical), estimated in situ from the
candidates themselves (no calibration sample):

  SIM pattern   slot_z / refine_k / emitter_phase (per-emitter 3-step solve; global k and step phases from the slot DFT),
                repattern_xy (pattern of a file from per-frame intensities at given positions; depth: single-window median
                or the two-window cross-cycle estimate, option),
                pattern_psi (per-candidate, per-frame pattern phase and depth in local patch coordinates)
  4Pi phase     phase_field: Phi0(x, y, t) = tile map M(x, y) + block drift d(t), by alternating circular means

Per emitter e, angle a (frames 3a .. 3a+2 of the window): I_j = B + C cos psi_j + S sin psi_j (3 equations, exact),
phi_e = atan2(S, C) = the pattern phase seen by the emitter, m_e = sqrt(C^2 + S^2) / B. Plane-wave model:
phi_e = k_a . r_e. Global k, psi_j: maximise sum_j |Z_j|^2, Z_j = <(I_j / mean - 1) exp(-i k . r)>, psi_j = -arg Z_j.
"""
import numpy as np


def slot_z(I3, X, k):
    m = I3.mean(1, keepdims=True)
    r = I3 / m - 1
    return 2 * (r * np.exp(-1j * (X @ k))[:, None]).mean(0)


def refine_k(I3, X, k0, span=0.05, n=41, rounds=2):
    """Exact separable BLAS-accelerated 2D grid search maximizing sum_j |slot_z(I3, X, k)|^2."""
    k = np.array(k0, float)
    if len(X) == 0:
        return k
    r = (I3 / I3.mean(1, keepdims=True) - 1.0).astype(np.float32)
    x0 = np.asarray(X[:, 0], np.float64)
    x1 = np.asarray(X[:, 1], np.float64)
    for rd in range(rounds):
        sp = span / (8 ** rd)
        dgrid = np.linspace(-sp, sp, n)
        step = float(dgrid[1] - dgrid[0]) if n > 1 else 0.0
        # Multiplicative recurrence on complex64 BLAS GEMM: 3 trig calls per round instead of n*n
        e_base = np.exp(-1j * (X @ (k - sp)))
        sx = np.exp(-1j * (step * x0)).astype(np.complex64)
        sy = np.exp(-1j * (step * x1)).astype(np.complex64)
        Ey = np.empty((n, len(X)), dtype=np.complex64)
        Ey[0] = 1.0
        for iy in range(1, n):
            Ey[iy] = Ey[iy - 1] * sy
        re_cur = (r * e_base[:, None]).astype(np.complex64)
        best_s = -1.0
        best_ij = (0, 0)
        for ix in range(n):
            Z = Ey @ re_cur
            sc = (Z.real * Z.real + Z.imag * Z.imag).sum(1)
            iy = int(np.argmax(sc))
            if float(sc[iy]) > best_s:
                best_s = float(sc[iy])
                best_ij = (ix, iy)
            if ix + 1 < n:
                re_cur *= sx[:, None]
        k = k + np.array([dgrid[best_ij[0]], dgrid[best_ij[1]]])
    return k


def emitter_phase(I3, psi):
    """I3 [n,3], psi [3] -> phi [n], m [n], B [n] (exact 3-step solve)"""
    M = np.stack([np.ones(3), np.cos(psi), np.sin(psi)], 1)       # [3,3]
    sol = I3 @ np.linalg.inv(M).T                                   # [n,3]: B, C, S
    B, C, S = sol.T
    return np.arctan2(S, C), np.hypot(C, S) / np.where(np.abs(B) > 1e-6, B, np.nan), B


def emitter_bz(I3, psi):
    """I3 [n,3], psi [3] -> B [n], Z = C + iS [n] (the exact 3-step solve of emitter_phase as a complex amplitude)"""
    M = np.stack([np.ones(3), np.cos(psi), np.sin(psi)], 1)
    sol = I3 @ np.linalg.inv(M).T
    return sol[:, 0], sol[:, 1] + 1j * sol[:, 2]


def window_pairs(X, w, r=1.0):
    """pairs (i1, i2) of rows in consecutive windows (w, w + 1: photon-disjoint frames) within r px: the same emitter seen twice
    (nearest neighbour in window w + 1, each row of window w + 1 used at most once)"""
    from scipy.spatial import cKDTree
    if len(X) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    big = 1e4 * (1 + max(np.abs(X).max(), 1.0))
    P = np.c_[X, w * big]
    d, j = cKDTree(P).query(np.c_[X, (w + 1) * big], distance_upper_bound=r)
    ok = np.isfinite(d)
    i1, i2 = np.nonzero(ok)[0], j[ok]
    _, first = np.unique(i2, return_index=True)
    return i1[first], i2[first]


def cross_depth(I3a, I3b, psi):
    """two-window cross-cycle depth (simcode/processing/pattern_estimation.fit_depth): m^2 = sum Re(Z1 conj Z2) / sum B1 B2 over pairs
    of the same emitter in photon-disjoint windows; the noise of the two windows is independent, so (unlike the single-window
    |Z| / B, biased upward by noise for dim emitters) it is unbiased up to the ratio-of-sums. -> m (sqrt of max(m^2, 0)), n pairs"""
    B1, Z1 = emitter_bz(I3a, psi); B2, Z2 = emitter_bz(I3b, psi)
    g = (B1 > 0) & (B2 > 0)
    if not g.any():
        return float('nan'), 0
    m2 = np.real(Z1[g] * np.conj(Z2[g])).sum() / (B1[g] * B2[g]).sum()
    return float(np.sqrt(max(m2, 0.0))), int(g.sum())


DEPTHS = ('median', 'cross')


def repattern_xy(I, X, ref, sel, depth='median', w=None):
    """slot-DFT pattern estimate of a file from per-frame intensities I [n,6] at positions X [n,2] (rows sel): k refined
    around the reference ref['angle<a>']['k'], step phases psi from the slot DFT, depth = median per-emitter 3-step
    modulation, R = coherence of the per-emitter phases against the plane wave.
    depth 'cross' (option, 2026-11-28; needs the window index w [n]): the depth used ('m') is the two-window cross-cycle estimate
    (cross_depth) on the pairs of sel rows of the same emitter in consecutive windows (window_pairs, 1 px); m_median (the single-window
    median, biased upward by noise for dim emitters) is reported alongside, with m_cross and n_pairs. pattern_psi uses 'm' when
    present, else m_median ('median', the default: unchanged)."""
    if depth not in DEPTHS:
        raise ValueError(f'pattern depth {depth!r}: one of {DEPTHS}')
    if depth == 'cross' and w is None:
        raise ValueError("pattern depth 'cross' needs the window index w")
    out = dict(n=int(sel.sum()))
    if depth == 'cross':
        isel = np.nonzero(sel)[0]
        p1, p2 = window_pairs(X[isel], np.asarray(w)[isel].astype(np.int64))
    for a in range(2):
        I3 = I[sel, 3 * a:3 * a + 3]
        k = refine_k(I3, X[sel], np.array(ref[f'angle{a}']['k']), span=0.02, n=21)
        psi = -np.angle(slot_z(I3, X[sel], k)); ph, mm, _ = emitter_phase(I3, psi)
        out[f'angle{a}'] = dict(k=k.tolist(), psi_deg=np.degrees(psi).tolist(), m_median=float(np.nanmedian(np.clip(mm, 0, 1.5))),
                                 R=float(np.abs(np.mean(np.exp(1j * (ph - X[sel] @ k))))))
        if depth == 'cross':
            mc, npair = cross_depth(I3[p1], I3[p2], psi)
            out[f'angle{a}'].update(m_cross=mc, n_pairs=npair, m=mc if np.isfinite(mc) else out[f'angle{a}']['m_median'])
    return out


def pattern_psi(pat, cx, cy, dev):
    """per-candidate per-frame phases psi_eff [n,6] for local coordinates, depth m [n,6], main-axis k (2)"""
    import torch
    psi, m, kk = [], [], []
    for a in range(2):
        A = pat[f'angle{a}']
        k = np.array(A['k']); ps = np.radians(A['psi_deg'])
        kr = k[0] * cx + k[1] * cy
        for s in range(3):
            psi.append(ps[s] - kr); m.append(np.full(len(cx), A.get('m', A['m_median'])))
        kk.append(k[a])
    return (torch.tensor(np.stack(psi, 1), device=dev, dtype=torch.float32),
            torch.tensor(np.stack(m, 1), device=dev, dtype=torch.float32), tuple(kk))


def phase_field(X, Y, W, phi, wgt, tile=12.0, msmooth=1.0, tblk=50, nit=4, H=200, Wd=360):
    """Phi0 = M(x, y) + d(t) by alternating circular means. Returns a function (x, y, w) -> Phi0 and diagnostics"""
    from scipy import ndimage as ndi
    tx = np.clip((X / tile).astype(int), 0, int(Wd / tile)); ty = np.clip((Y / tile).astype(int), 0, int(H / tile))
    nx, ny = int(Wd / tile) + 1, int(H / tile) + 1
    tid = ty * nx + tx
    tb = (W // tblk).astype(int); nb = int(tb.max()) + 1
    d = np.zeros(nb); M = np.zeros((ny, nx))
    z = np.exp(1j * phi) * wgt
    for _ in range(nit):
        r = z * np.exp(-1j * d[tb])
        Gr = np.bincount(tid, weights=r.real, minlength=ny * nx).reshape(ny, nx)
        Gi = np.bincount(tid, weights=r.imag, minlength=ny * nx).reshape(ny, nx)
        M = np.angle(ndi.gaussian_filter(Gr, msmooth) + 1j * ndi.gaussian_filter(Gi, msmooth))
        r = z * np.exp(-1j * M[ty, tx])
        Br = np.bincount(tb, weights=r.real, minlength=nb)
        Bi = np.bincount(tb, weights=r.imag, minlength=nb)
        d = np.angle(ndi.gaussian_filter1d(Br, 1.0) + 1j * ndi.gaussian_filter1d(Bi, 1.0))
    res = np.angle(np.exp(1j * (phi - M[ty, tx] - d[tb])))
    R = float(np.abs(np.sum(wgt * np.exp(1j * res))) / np.sum(wgt))

    def f(x, y, w):
        ix = np.clip((x / tile).astype(int), 0, nx - 1); iy = np.clip((y / tile).astype(int), 0, ny - 1)
        return M[iy, ix] + d[np.clip(w // tblk, 0, nb - 1).astype(int)]
    return f, dict(R=R, M=M, d=d, tile=tile, tblk=tblk, res=res)
