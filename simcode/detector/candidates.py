"""Detection rules: network per-pixel grid (p, mu, sigma) -> emitters. Pure torch (GPU), deterministic, no learned parts.

Grid G (dict of tensors, all [B, H, W]): p, x, y (px, absolute: pixel centre = integer), z (um), sx, sy, sz, N, sN, bg.
Every rule returns rows: dict b, iy, ix (the pixel that represents the emitter), p (>= p_min), x, y, z, sx, sy, sz, N, sN, bg; the
caller thresholds p (rule(...) takes p_min, a lower bound only: the final threshold is a free choice).

Rules
  merge      offset-aware merging (the pipeline's rule): every pixel with p > cand_th is a candidate with its own predicted (x, y, z). Candidates whose
                      predicted positions coincide (lateral distance <= sqrt(r0^2 + k^2 (s_i^2 + s_j^2)), z gate likewise, 5 x 5 pixel
                      neighbourhood) are one emitter: greedy in decreasing p, a seed takes all not yet taken candidates inside its gate.
                      p = sum of the cluster's p (clamped to 1), position / photons = p-weighted (or precision-weighted) mean;
                      sigma of the merged value = the same weighted mean of the members' sigmas (the members' predictions come from
                      the same pixels, i.e. fully correlated estimates: averaging them does not shrink the uncertainty).
                      Candidates with distinct predicted positions stay separate even in adjacent pixels.
  decode     DECODE's SpatialIntegration (3 x 3 non-maximum suppression, p summed over the cross neighbourhood, clamped to 1,
                      parameters of the maximum pixel) with raw_th 0.5, DECODE's native rule (for comparisons with DECODE).
The rules 'v1' (nms with raw_th 0.05), merge_soft and merge2 were removed (docs/DESIGN_HISTORY.md).
"""
import torch
import torch.nn.functional as F

EXTRA = ()


def layout(channels):
    """-> n parameters of a detection-network output with `channels` = 1 + 2 n channels (3D: 11 -> 5)."""
    return (int(channels) - 1)//2


def grid_from_output(out, model=None):
    """DetectorNet output [B, 1, 1 + 2 n, H, W] (p, mu x y z bg N, sigma ...; 3D) -> grid G."""
    o = out[:, 0]
    n = layout(o.shape[1])
    G = dict(p=o[:, 0])
    for i, nm in enumerate(['x', 'y', 'z', 'bg', 'N']):
        G[nm] = o[:, 1 + i]; G['s' + nm] = o[:, 1 + n + i]
    return G


def _shift(t, dy, dx, fill=0):
    """out[..., y, x] = t[..., y + dy, x + dx], `fill` outside."""
    H, W = t.shape[-2:]
    out = torch.full_like(t, fill)
    y0, y1, x0, x1 = max(0, -dy), min(H, H - dy), max(0, -dx), min(W, W - dx)
    if y1 > y0 and x1 > x0:
        out[..., y0:y1, x0:x1] = t[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return out


def aggregate_p(p, raw_th, split_th=0.6):
    """DECODE SpatialIntegration._nms (norm_sum). p [B, H, W] -> aggregated p [B, H, W]."""
    clip = torch.where(p > raw_th, p, torch.zeros_like(p))[:, None]
    mask1 = torch.eq(p[:, None], F.max_pool2d(clip, 3, 1, padding=1)).float()
    filt = torch.tensor([[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]], device=p.device)[None, None]
    conv = F.conv2d(p[:, None], filt, padding=1)
    mask2 = (p*(1 - mask1[:, 0]) > split_th).float()[:, None]
    return torch.clamp(mask1*conv + mask2*conv, 0., 1.)[:, 0]


_NAMES = ['x', 'y', 'z', 'sx', 'sy', 'sz', 'N', 'sN', 'bg']


def _rows(G, pa, mask, vals=None):
    b, iy, ix = torch.nonzero(mask, as_tuple=True)
    r = dict(b=b, iy=iy, ix=ix, p=pa[b, iy, ix])
    for nm in _NAMES:
        r[nm] = (G[nm] if vals is None else vals[nm])[b, iy, ix]
    return r


def nms(G, raw_th=0.5, p_min=None, split_th=0.6):
    """DECODE's spatial integration (raw_th 0.5: DECODE's native rule, 'decode')."""
    pa = aggregate_p(G['p'], raw_th)
    return _rows(G, pa, pa > raw_th if p_min is None else (pa > raw_th) & (pa >= p_min))


def _gate(G, R, r0, k, rz):
    """-> list of (dy, dx), d2 [n_off, B, H, W] (normalised squared distance to the neighbour at (dy, dx); 1 = gate edge)."""
    offs = [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if (dy, dx) != (0, 0)]
    s2 = 0.5*(G['sx']**2 + G['sy']**2)
    sz2 = G['sz']**2
    d2 = []
    for dy, dx in offs:
        xj, yj, zj = (_shift(G[n], dy, dx) for n in ('x', 'y', 'z'))
        s2j, sz2j = _shift(s2, dy, dx), _shift(sz2, dy, dx)
        d2.append(((G['x'] - xj)**2 + (G['y'] - yj)**2)/(r0**2 + k**2*(s2 + s2j)) + (G['z'] - zj)**2/(rz**2 + k**2*(sz2 + sz2j)))
    return offs, torch.stack(d2)


def _unfold_nb(t, R, fill=0.0):
    """[B, H, W] float32 -> [B, (2R+1)^2, H, W] unfolded neighbourhood with constant `fill` padding."""
    B, H, W = t.shape
    K = 2 * R + 1
    tp = F.pad(t.unsqueeze(1), (R, R, R, R), mode='constant', value=fill)
    return F.unfold(tp, kernel_size=K).view(B, K * K, H, W)


def _merge(G, cand_th, r0, k, rz, R, weight, iters, p_min, stop_every=1):
    """stop_every: the greedy loop tests for 'no candidate left' every stop_every iterations after the first (an iteration without a
    candidate left changes nothing, so the output does not depend on it; 1 = leave as soon as possible)."""
    p = G['p']
    B, H, W = p.shape
    K = 2 * R + 1
    K2 = K * K
    c0 = K2 // 2
    offs = [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if (dy, dx) != (0, 0)]
    nb_idx = [i for i in range(K2) if i != c0]
    nb_t = torch.tensor(nb_idx, device=p.device, dtype=torch.long)

    cand = p > cand_th
    s2 = 0.5 * (G['sx'] ** 2 + G['sy'] ** 2)
    sz2 = G['sz'] ** 2

    # Unfold x, y, z, s2, sz2, cand, p in ONE batched float32 unfold call: [B, 7, K2-1, H, W]
    geom = torch.stack([G['x'], G['y'], G['z'], s2, sz2, cand.float(), torch.where(cand, p, torch.full_like(p, -1.0))], 1)
    gp = F.pad(geom, (R, R, R, R), mode='constant', value=0.0)
    gnb = F.unfold(gp, kernel_size=K).view(B, 7, K2, H, W)[:, :, nb_t]
    dx2 = (G['x'][:, None] - gnb[:, 0]) ** 2 + (G['y'][:, None] - gnb[:, 1]) ** 2
    dz2 = (G['z'][:, None] - gnb[:, 2]) ** 2
    d2 = dx2 / (r0 ** 2 + k ** 2 * (s2[:, None] + gnb[:, 3])) + dz2 / (rz ** 2 + k ** 2 * (sz2[:, None] + gnb[:, 4]))
    cand_nb = gnb[:, 5] > 0.5
    p_nb = torch.where(cand_nb, gnb[:, 6], torch.full_like(gnb[:, 6], -1.0))
    link = cand[:, None] & cand_nb & (d2 <= 1.0)

    # Exact deterministic tie-break in pure int64/float32 (higher p wins; on tie, smaller linear pixel id wins)
    ids = torch.arange(B * H * W, device=p.device, dtype=torch.long).view(B, H, W)
    delta_id = torch.tensor([dy * W + dx for dy, dx in offs], device=p.device, dtype=torch.long)[None, :, None, None]
    ids_nb = ids[:, None] + delta_id
    p_self = torch.where(cand, p, torch.full_like(p, -1.0))
    key_gt = (p_nb > p_self[:, None]) | ((p_nb == p_self[:, None]) & (ids_nb < ids[:, None]))

    # Greedy seeds: a candidate is a seed when no not-yet-taken linked candidate has a higher key; a seed takes all its linked candidates
    U = cand.clone()
    owner = torch.full_like(ids, -1)
    seeds = torch.zeros_like(cand)
    neg1_f = torch.tensor(-1.0, device=p.device, dtype=p.dtype)
    for it in range(iters):
        if it > 0 and (it % stop_every == 0) and not bool(U.any()):
            break
        U_nb = _unfold_nb(U.float(), R, 0.0)[:, nb_t] > 0.5
        higher = (link & U_nb & key_gt).any(1)
        S = U & ~higher
        S_nb = _unfold_nb(S.float(), R, 0.0)[:, nb_t] > 0.5
        cand_p = torch.where(link & S_nb, p_nb, neg1_f)
        # Row-major nb_idx means smaller j has smaller linear id; torch.max returns first maximum -> exact tie-break
        best_nb_p, best_nb_j = cand_p.max(1)
        best_nb_id = ids_nb.gather(1, best_nb_j.unsqueeze(1)).squeeze(1)
        self_p = torch.where(S, p_self, neg1_f)
        use_nb = (best_nb_p > self_p) | ((best_nb_p == self_p) & (best_nb_p >= 0.0) & (best_nb_id < ids))
        bid = torch.where(use_nb, best_nb_id, torch.where(S, ids, torch.full_like(ids, -1)))
        new = U & (bid >= 0)
        owner = torch.where(new, bid, owner)
        U = U & ~new
        seeds = seeds | S

    seeds = seeds | U                                     # leftovers (iteration cap): own clusters
    owner = torch.where(U, ids, owner)
    pw = p * cand.float()
    prec = weight == 'prec'

    # Local per-batch pixel ids fit exactly in float32 for H*W <= 16M
    base_b = (torch.arange(B, device=p.device, dtype=torch.long) * (H * W))[:, None, None]
    owner_loc = torch.where(owner >= 0, owner - base_b, torch.full_like(owner, -1)).float()
    ids_loc = (ids - base_b).float()
    owner_nb = _unfold_nb(owner_loc, R, -1.0)[:, nb_t]
    pw_nb = _unfold_nb(pw, R, 0.0)[:, nb_t]

    w_all = torch.zeros(B, K2, H, W, device=p.device, dtype=p.dtype)
    w_all[:, c0] = pw * seeds.float()
    w_all[:, nb_t] = (link & (owner_nb == ids_loc[:, None])).float() * pw_nb * seeds[:, None].float()
    psum = w_all.sum(1)

    fields = ['x', 'y', 'z', 'N', 'bg', 'sx', 'sy', 'sz', 'sN']
    stk = torch.stack([G[nm] for nm in fields], 1)
    sp = F.pad(stk, (R, R, R, R), mode='constant', value=0.0)
    snb = F.unfold(sp, kernel_size=K).view(B, 9, K2, H, W)

    vals = {}
    if not prec:
        w0 = psum.clamp(min=1e-12)
        avg = (snb * w_all[:, None]).sum(2) / w0[:, None]
        for i, nm in enumerate(fields):
            vals[nm] = avg[:, i]
    else:
        sig_map = dict(x=5, y=6, z=7, N=8)
        for i, nm in enumerate(['x', 'y', 'z', 'N', 'bg']):
            v_nb = snb[:, i]
            if nm in sig_map:
                sg_nb = snb[:, sig_map[nm]]
                w = w_all / sg_nb.clamp(min=1e-4) ** 2
                w0 = w.sum(1).clamp(min=1e-12)
                vals[nm] = (w * v_nb).sum(1) / w0
                vals['s' + nm] = (w * sg_nb).sum(1) / w0
            else:
                w0 = psum.clamp(min=1e-12)
                vals[nm] = (w_all * v_nb).sum(1) / w0
    for nm in _NAMES:
        vals.setdefault(nm, G[nm])

    pc = psum.clamp(0.0, 1.0)
    mask = seeds & (pc >= (0.0 if p_min is None else p_min)) & (psum > 0)
    return _rows(G, pc, mask, vals)


def merge(G, cand_th=0.03, r0=0.5, k=1.0, rz=0.3, R=2, weight='p', iters=12, p_min=None):
    """offset-aware merging, hard assignment (see module docstring). r0 px / rz um: gate widths at zero sigma, k: sigma multiplier."""
    return _merge(G, cand_th, r0, k, rz, R, weight, iters, p_min)


RULES = dict(merge=merge)


def detect(G, rule='merge', p_min=None, **kw):
    """rule: 'merge' or 'decode' (nms raw_th 0.5, DECODE's native rule)."""
    if rule == 'decode': return nms(G, 0.5, p_min, **kw)
    if rule not in RULES:
        raise ValueError(f"detection rule {rule!r}: 'merge' or 'decode' (the rules 'v1', merge_soft and merge2 were removed, docs/DESIGN_HISTORY.md)")
    return RULES[rule](G, p_min=p_min, **kw)
