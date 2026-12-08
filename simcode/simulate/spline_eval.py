"""Fast value-only evaluation of a torch-psf cubic-spline bank for the training simulators (bit-identical to
SplinePSF.evaluate_splines(pos, indices, grad=False, knots) with the separable backend).

torch-psf gathers each emitter's knot block [4, Lw, Lw] with index_select on a materialised int64 index of the same size
(4 Lw^2 = 113k entries per stamp for the S = 4 TIRF calibration: ~9 GB of index traffic for the ~10k stamps of a 32-FOV training
batch). Here the block is read through a strided view of the knot bank (one window per (spline, z0, v0, u0) start) indexed with
four [N] index vectors, which copies exactly the same values; the z / x / y contractions are torch-psf's own (_render_sep), in the
same chunks, so the result is bit-identical (tests/test_spline_eval.py) and ~1.5x faster on the TIRF bank.
"""
import torch


def knot_windows(spl, K):
    """strided view of a knot bank K [nk, nz, nv, nu] (contiguous): [nk, nz - 3, nv - Lw + 1, nu - Lw + 1, 4, Lw, Lw], element
    [i, z, v, u] = K[i, z:z + 4, v:v + Lw, u:u + Lw] (no copy)"""
    nk, nz, nv, nu = K.shape
    Lw = spl.Lw
    st = K.stride()
    return K.as_strided((nk, nz - 3, nv - Lw + 1, nu - Lw + 1, 4, Lw, Lw), (st[0], st[1], st[2], st[3], st[1], st[2], st[3]))


def supported(spl):
    return getattr(spl, 'backend', None) == 'sep' and hasattr(spl, '_render_sep') and hasattr(spl, 'pat')


@torch.no_grad()
def evaluate_values(spl, pos, indices, knots=None):
    """= spl.evaluate_splines(pos, indices, False, knots) (separable backend): pos [..., 3] (x, y px offsets, z um), indices
    broadcastable to pos[..., 0] -> [..., roisize, roisize]"""
    K = (spl.knots if knots is None else knots).contiguous()
    if not supported(spl):
        return spl.evaluate_splines(pos, indices, False, K)
    indices = torch.as_tensor(indices, device=spl.dev)
    batch = torch.broadcast_shapes(pos.shape[:-1], indices.shape)
    shape = (*batch, spl.roisize, spl.roisize)
    base = pos
    for dim in range(pos.dim() - 1):          # as evaluate_splines: weights once per distinct position
        if pos.shape[dim] > 1 and pos.stride(dim) == 0:
            base = base.narrow(dim, 0, 1)
    src = base.reshape(-1, 3).to(spl.dtype)
    rows = torch.arange(len(src), device=src.device).reshape(base.shape[:-1]).expand(batch).reshape(-1)
    w_src = spl._weights(spl._knot_coords(src)[0], False)
    pos = pos.expand(*batch, 3).reshape(-1, 3)
    ids = indices.expand(batch).reshape(-1)
    chunk = max(1, spl.chunk_elems // (4 * spl.Lw ** 2))
    Wv = knot_windows(spl, K)
    parts = []
    for p, i, r in zip(pos.split(chunk), ids.split(chunk), rows.split(chunk)):
        if len(p) == 0:
            continue
        _, i0 = spl._knot_coords(p)
        sub = Wv[i, i0[:, 0], i0[:, 1], i0[:, 2]]                           # [n, 4, Lw, Lw] = the index_select block
        wz, wy, wx = (x[r] for x in w_src)
        parts.append(spl._render_sep(sub, wz, wy, wx, None, False))
    if not parts:
        return K.reshape(-1)[:0].reshape(shape)
    return torch.cat(parts).reshape(shape)
