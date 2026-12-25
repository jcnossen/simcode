"""Isolated six-frame TIRF-SIM and 4Pi-SIMFLUX examples for the solve-stage auxiliary loss.

One always-on emitter per field, random pattern phase, Poisson noise. The Fisher
information matrix is built directly for all parameters (position x, y[, z],
total detected photons N, and one flat background b_m per exposure/channel) and
inverted directly to obtain the exact Poisson CRLB variances.
"""
import math

import torch

from simcode.position_solve import pattern
from . import direct_int as DI
from . import hybrid_int as HI


def split_batch(cfg):
    """Reserve the nearest whole number of fields, keeping at least one of each."""
    f = cfg.get('iso_fraction', 0.)
    if f == 0:
        return cfg['batch'], 0
    if cfg['stage'] != 'solve' or cfg['photon_label'] != 'detected' or cfg['model'].get('T', 6) != 6:
        raise ValueError('iso_fraction requires six-frame solve training with detected photon labels')
    if not 0 < f < 1 or cfg['batch'] < 2:
        raise ValueError('iso_fraction must be between 0 and 1 and batch must be at least 2')
    lo, hi = cfg['iso_photons']
    if (not 0 < lo < hi < math.inf or not 0 < cfg['iso_weight'] < math.inf
            or type(cfg['iso_val_per_bin']) is not int or cfg['iso_val_per_bin'] < 1):
        raise ValueError('Expected increasing positive iso_photons and positive iso_weight and iso_val_per_bin')
    n = min(cfg['batch'] - 1, max(1, round(cfg['batch'] * f)))
    return cfg['batch'] - n, n


def poisson_crlb(pos_derivs, signal, bg, N):
    """Exact Poisson CRLB variances from the full Fisher information matrix.

    Builds and directly inverts the full (d + 1 + M) x (d + 1 + M) Poisson Fisher
    information matrix for parameters theta = (x, y[, z], N, b_0, ..., b_{M-1}),
    where M is the number of exposures/channels (6 for TIRF, 24 for 4Pi), N is
    the total expected detected photons across all M exposures/channels, and b_m
    is the flat background per pixel in exposure/channel m.

    Parameters
    ----------
    pos_derivs : sequence of Tensor, each [B, M, H, W]
        Partial derivatives d(signal)/dx, d(signal)/dy [, d(signal)/dz].
    signal : Tensor [B, M, H, W]
        Expected emitter photoelectrons per exposure/channel m = 0..M-1.
    bg : Tensor [B, M]
        Expected flat background photoelectrons/pixel in each exposure/channel.
    N : Tensor [B]
        Total expected detected photons across all M exposures/channels.

    Returns
    -------
    Tensor [B, d]
        CRLB variances (sigma_CRLB^2) for the d position coordinates.
    """
    B, M, H, W = signal.shape
    d = len(pos_derivs)
    n_pix = H * W
    inv_mu = (signal + bg[..., None, None]).double().reshape(B, M, n_pix).reciprocal()
    d_N = signal.double() / N.double()[:, None, None, None]
    J_sig = torch.stack([*[t.double() for t in pos_derivs], d_N], dim=-1).reshape(B, M, n_pix, d + 1)

    F = torch.zeros(B, d + 1 + M, d + 1 + M, device=signal.device, dtype=torch.float64)
    wJ = J_sig * inv_mu[..., None]
    F[:, :d + 1, :d + 1] = torch.einsum('bmpi,bmpj->bij', wJ, J_sig)
    F_sb = wJ.sum(dim=2).transpose(1, 2)                              # [B, d + 1, M]
    F[:, :d + 1, d + 1:] = F_sb
    F[:, d + 1:, :d + 1] = F_sb.transpose(1, 2)
    F[:, d + 1:, d + 1:] = torch.diag_embed(inv_mu.sum(dim=2))
    return torch.linalg.inv(F).diagonal(dim1=1, dim2=2)[:, :d].float()


def poisson_variance(signal, dx, dy, bg, N=None):
    """Diagonal xy CRLB (px^2) for [B, 6, H, W] signal and derivatives."""
    if N is None:
        N = signal.sum(dim=(1, 2, 3)).clamp(min=1e-6)
    return poisson_crlb((dx, dy), signal, bg, N)


# ------------------------------------------------------------------------------------------------ TIRF-SIM (2D)
@torch.no_grad()
def simulate(sim, size, N, cfg, generator):
    """Draw isolated TIRF-SIM fields from the live simulator calibration, without changing its RNG."""
    n, dev = len(N), N.device
    def rand(*shape):
        return torch.rand(*shape, generator=generator, device=dev)

    centre = size // 2
    xy = centre + 6 * (rand(n, 2) - .5)
    anchor = xy.round()
    z = torch.full_like(xy[:, :1], cfg['iso_z_um'])
    if not sim.zmin <= cfg['iso_z_um'] <= sim.zmax:
        raise ValueError('iso_z_um outside the calibrated simulator range')
    pos = torch.cat((xy - anchor, z), 1)
    models = sim.psf_angle or [sim.psf]
    images = [p.render(pos, grad=True) for p in models]
    # Repeat each angle for its three exposures. The average PSF is used
    # for all six when the calibration has no angle-specific PSFs.
    g, gx, gy = [torch.stack([v[i] for v in images], 1).float().repeat_interleave(6 // len(models), 1)
                 for i in range(3)]
    radius = g.shape[-1] // 2
    if radius < 8 or size < 24 or g.shape[-1] % 2 == 0:
        raise ValueError('Isolated training requires an odd PSF width >= 17 and a field width >= 24')
    pt = torch.zeros(n, 6, 5, device=dev)
    k = 2 * math.pi * cfg['px_nm'] / 224.
    pt[:, :3, 0] = k
    pt[:, 3:, 1] = k
    pt[..., 2] = 2 * math.pi * (rand(n, 2).repeat_interleave(3, 1) + torch.arange(3, device=dev).repeat(2) / 3)
    pt[..., 3], pt[..., 4] = .9, 1 / 6
    q, qx, qy = [t[..., None, None] for t in pattern.illum_at(pt, *xy.unbind(1))]
    scale = N[:, None, None, None] / (g * q).sum((1, 2, 3), keepdim=True)
    signal = scale * q * g
    bg = torch.where(rand(n, 1) < .5, 1., 1. + 5. * rand(n, 6))
    roi = slice(radius - 8, radius + 8)
    var = poisson_crlb(((scale * (qx * g + q * gx))[..., roi, roi],
                        (scale * (qy * g + q * gy))[..., roi, roi]),
                       signal[..., roi, roi], bg, N)
    # As in the dense simulator, the photon label precedes the field crop.
    pad = max(0, radius + 4 - centre)
    side = size + 2 * pad
    mu = bg[..., None, None].expand(n, 6, side, side).clone()
    offset = torch.arange(-radius, radius + 1, device=dev) + pad
    x, y = (anchor.long()[..., None] + offset).unbind(1)
    mu[torch.arange(n, device=dev)[:, None, None], :, y[:, :, None], x[:, None, :]] += signal.movedim(1, -1)
    return torch.poisson(mu[:, :, pad:pad+size, pad:pad+size], generator=generator), xy, pt, var


@torch.no_grad()
def prepare(sim, size, detector, calibration, cfg, seed, n, validation=False):
    """Use frozen detector outputs. Match at most one row per field within one pixel."""
    gen = torch.Generator(device=sim.dev).manual_seed(seed)
    lo, hi = cfg['iso_photons']
    u = torch.rand(n, device=sim.dev, generator=gen)
    if validation:
        u = (torch.arange(n, device=sim.dev) % 4 + u) / 4
    N = lo * (hi / lo)**u
    frames, xy, pt, var = simulate(sim, size, N, cfg, gen)
    threshold = cfg['p_val'] if validation else cfg['p_min_train']
    rn2 = frames.new_zeros(n, size, size)
    rows, feats = DI.detector_rows(detector, frames, threshold, calibration, return_feats=True,
                                   rn2=rn2 if getattr(detector, 'use_rn', False) else None)
    b = rows['b'].long()
    pos = torch.stack([rows['x'], rows['y']], 1).float()
    ctr = pos.round().long()
    lsig = torch.stack([rows['sx'], rows['sy']], 1).float().clamp_min(1e-4).log()
    det = dict(b=b, ctr=ctr, off=pos-ctr, lsig=lsig, p=rows['p'].float(),
               splat=HI.splat_map(n, size, size, b, ctr, rows['p']))
    dist = (pos - xy[b]).square().sum(1)
    # Stable nearest match, including ties and fields with no detections.
    nearest = dist.new_ones(n).scatter_reduce_(0, b, dist, 'amin')
    ids = torch.arange(len(b), device=b.device)
    candidates = torch.where((dist < 1) & (dist == nearest[b]), ids, len(b))
    best = b.new_full((n,), len(b)).scatter_reduce_(0, b, candidates, 'amin')
    ie = best[best < len(b)]
    match = b[ie]
    return dict(frames=frames, rn2=rn2, S=feats, det=det, ie=ie,
                pos_det=pos[ie], lsig=lsig[ie], pos_true=xy[match], pt=pt[match], var=var[match],
                bins=(4*u).long().clamp_max(3), match=match)


def mixed_forward(net, dense, iso):
    """One DDP forward, with the original dense targets and losses kept separate."""
    nb = len(dense['frames'])
    nd = len(dense['det']['b'])
    det = {k: torch.cat((v, iso['det'][k] + nb if k == 'b' else iso['det'][k]))
           for k, v in dense['det'].items()}
    def cat(key):
        return torch.cat((dense[key], iso[key]))
    fd, ho = net(cat('frames'), cat('rn2'), det, cat('S'))
    return ({k: t[:nb] for k, t in fd.items()}, {k: t[:nd] for k, t in ho.items()},
            {k: t[nd:] for k, t in ho.items()})


def errors(ho, v, cfg, training):
    """Untrimmed squared errors on matched rows, including wrong-fringe estimates."""
    from .eval_position import solve_input, DEFAULT_CAL
    from simcode.position_solve import widefield, widefield_diff
    ie = v['ie']
    if not len(ie):
        return ho['I'][:0, :2, 0]
    o = solve_input(ho['I'][ie, :, 0], ho['L'][ie], v['pos_det'], v['lsig'])
    solve = widefield_diff.solve_emitters_diff if training else widefield.solve_emitters
    opts = dict(polish=cfg['solve_polish']) if training else {}
    result = solve(o, v['pt'], torch.arange(len(ie), device=ie.device), dict(DEFAULT_CAL, cmult=0.),
                   kin=cfg['solve_kin'], **opts)
    return (result['r'] - v['pos_true']).square()


@torch.no_grad()
def evaluate(net, batches, cfg):
    """Report untrimmed RMSE / RMS bound and detection counts in four log photon bins."""
    all_bins, matched, e2, var = [], [], [], []
    for v in batches:
        _, ho = net(v['frames'], v['rn2'], v['det'], v['S'])
        all_bins.append(v['bins'])
        matched.append(v['bins'][v['match']])
        e2.append(errors(ho, v, cfg, False))
        var.append(v['var'])
    bins, m, e2, var = map(torch.cat, (all_bins, matched, e2, var))
    res = dict(iso_n=len(m), iso_total=len(bins))
    for i in range(4):
        mask = m == i
        res[f'iso_n_b{i}'] = int(mask.sum())
        res[f'iso_total_b{i}'] = int((bins == i).sum())
        if mask.any():
            res[f'iso_ratio_b{i}'] = float((e2[mask].mean() / var[mask].mean()).sqrt())
    if len(m):
        res['iso_loss'] = float((e2 / var).mean())
        res['iso_ratio'] = float((e2.mean() / var.mean()).sqrt())
    return res


# ------------------------------------------------------------------------------------------------ 4Pi-SIMFLUX (3D)
@torch.no_grad()
def simulate_4pi(sim, size, N, cfg, generator, delta_rng=(-16.0, -8.0), delta_deg=None):
    """Draw isolated 6-frame 4-channel 4Pi-SIMFLUX fields from the live simulator calibration.

    Uses the unperturbed nominal 4Pi PSF spline (sim.luts[0], and sim.luts_a1[0] if present),
    identity channel registration, flat per-(frame, channel) background, and pure Poisson noise.
    Computes the exact 3D Poisson CRLB (var [n, 3] for x, y in px^2 and z in um^2) by directly
    building and inverting the full 28x28 Fisher matrix for (x, y, z, N, b_0..b_23).
    """
    n, dev = len(N), N.device
    C = sim.C
    def rand(*shape):
        return torch.rand(*shape, generator=generator, device=dev)

    centre = size // 2
    xy = centre + 6 * (rand(n, 2) - .5)
    anchor = xy.round()
    zlo, zhi = [float(v) for v in cfg.get('iso_z_range', (-0.4, 0.4))]
    z = zlo + (zhi - zlo) * rand(n)                                   # [n] um
    pos = torch.stack([xy[:, 0] - anchor[:, 0], xy[:, 1] - anchor[:, 1], z], dim=1)  # [n, 3]

    # Evaluate nominal 4Pi PSF spline(s) with exact analytic derivatives (dx, dy, dz)
    luts = [sim.luts[0]] if sim.luts_a1 is None else [sim.luts[0], sim.luts_a1[0]]
    Phi0 = 2 * math.pi * rand(n)                                      # [n]
    if delta_deg is not None:
        delta = torch.full((n,), math.radians(float(delta_deg)), device=dev)
    else:
        d0, d1 = float(delta_rng[0]), float(delta_rng[1])
        delta = torch.deg2rad(d0 + (d1 - d0) * rand(n))
    g_list, gx_list, gy_list, gz_list = [], [], [], []
    pc = pos[:, None, None, :].expand(n, C, 1, 3)
    evals = []
    for lut in luts:
        Sp = lut.spline
        idx = Sp.spline_index.T[None]                                 # [1, C, 3]
        evals.append(Sp.evaluate_splines(pc, idx, True))              # (v, gx, gy, gz) each [n, C, 3, P, P]
    if len(evals) == 1:
        evals.append(evals[0])
    for a_i, (v, gx_, gy_, gz_) in enumerate(evals):
        ph = Phi0 + (delta if a_i == 1 else 0.0)                      # [n]
        cp = torch.cos(ph)[:, None, None, None]
        sp = torch.sin(ph)[:, None, None, None]
        comb = lambda t: t[:, :, 0] + cp * t[:, :, 1] - sp * t[:, :, 2]
        g_list.append(comb(v).float())
        gx_list.append(comb(gx_).float())
        gy_list.append(comb(gy_).float())
        gz_list.append(comb(gz_).float())
    # Stack 2 angles and repeat each angle for its 3 phase steps -> [n, 6, C, P, P]
    g = torch.stack(g_list, 1).repeat_interleave(3, 1)
    gx = torch.stack(gx_list, 1).repeat_interleave(3, 1)
    gy = torch.stack(gy_list, 1).repeat_interleave(3, 1)
    gz = torch.stack(gz_list, 1).repeat_interleave(3, 1)
    P = g.shape[-1]
    radius = P // 2
    if radius < 7 or size < 24 or P % 2 == 0:
        raise ValueError(f'Isolated 4Pi training requires odd PSF width >= 15 and size >= 24, got P={P}, size={size}')

    # 6-frame SIM illumination: 2 orientations x 3 phase steps
    k0 = sim._k0_cells[0].to(device=dev, dtype=torch.float32)         # [2, 2]
    k2 = k0[None].expand(n, 2, 2).clone()
    ang = torch.tensor([0, 0, 0, 1, 1, 1], device=dev, dtype=torch.long)
    kk = k2[:, ang]                                                   # [n, 6, 2]
    psi = 2 * math.pi * (rand(n, 2).repeat_interleave(3, 1) + torch.arange(3, device=dev).repeat(2) / 3)
    m_dep = torch.full((n,), 0.9, device=dev)
    arg = kk[..., 0] * xy[:, None, 0] + kk[..., 1] * xy[:, None, 1] - psi
    q = (1.0 + m_dep[:, None] * torch.cos(arg))[:, :, None, None, None]
    qx = (-m_dep[:, None] * kk[..., 0] * torch.sin(arg))[:, :, None, None, None]
    qy = (-m_dep[:, None] * kk[..., 1] * torch.sin(arg))[:, :, None, None, None]

    scale = N[:, None, None, None, None] / (g * q).sum((1, 2, 3, 4), keepdim=True)
    signal = scale * q * g                                            # [n, 6, C, P, P]
    bg = torch.where(rand(n, 1, 1) < .5, 1., 1. + 5. * rand(n, 6, C)) # [n, 6, C]
    M = 6 * C
    var = poisson_crlb(
        ((scale * (qx * g + q * gx)).reshape(n, M, P, P),
         (scale * (qy * g + q * gy)).reshape(n, M, P, P),
         (scale * (q * gz)).reshape(n, M, P, P)),
        signal.reshape(n, M, P, P), bg.reshape(n, M), N,
    )                                                                 # [n, 3]

    pad = max(0, radius + 4 - centre)
    side = size + 2 * pad
    mu = bg[..., None, None].expand(n, 6, C, side, side).clone()
    offset = torch.arange(-radius, radius + 1, device=dev) + pad
    x_idx, y_idx = (anchor.long()[..., None] + offset).unbind(1)      # [n, P]
    # Paint signal [n, 6, C, P, P] into mu [n, 6, C, side, side]
    bi = torch.arange(n, device=dev)[:, None, None]
    mu[bi, :, :, y_idx[:, :, None], x_idx[:, None, :]] += signal.permute(0, 3, 4, 1, 2)
    img = torch.poisson(mu[..., pad:pad + size, pad:pad + size], generator=generator)
    xyz = torch.stack([xy[:, 0], xy[:, 1], z], dim=1)                 # [n, 3]
    meta = dict(Phi0=Phi0, delta=delta, k2=k2, m_dep=m_dep, psi=psi)
    return img, xyz, meta, var


@torch.no_grad()
def prepare_4pi(S, size, detector, calibration, cfg, seed, n, validation=False):
    """Build an isolated 4Pi batch matching FramewiseIntNet4Pi and _solve_4pi_batch interfaces."""
    from .framewise_int_4pi import splat_map_4pi
    sim = S.sim
    dev = sim.dev
    C = sim.C
    gen = torch.Generator(device=dev).manual_seed(seed)
    lo, hi = cfg['iso_photons']
    u = torch.rand(n, device=dev, generator=gen)
    if validation:
        u = (torch.arange(n, device=dev) % 4 + u) / 4
    N = lo * (hi / lo) ** u
    img, xyz, meta, var = simulate_4pi(
        sim, size, N, cfg, gen,
        delta_rng=S.smp.get('delta_rng', (-16.0, -8.0)),
        delta_deg=S.smp.get('delta_deg'),
    )
    # Identity registration: ch0 registered sum = sum over C channels; identity sampling grids
    frames_det = img.sum(dim=2)                                       # [n, 6, size, size]
    threshold = cfg['p_val'] if validation else cfg['p_min_train']
    rn2 = img.new_zeros(n, C, size, size)
    rn2_det = img.new_zeros(n, size, size)
    rows, Sf = DI.detector_rows(detector, frames_det, threshold, calibration, return_feats=True,
                                rn2=rn2_det if getattr(detector, 'use_rn', False) else None)
    b = rows['b'].long()
    x, y, z_det = rows['x'].float(), rows['y'].float(), rows['z'].float()
    cx = torch.round(x).long().clamp(0, size - 1)
    cy = torch.round(y).long().clamp(0, size - 1)
    dxy = torch.stack([x - cx.float(), y - cy.float()], dim=1)
    ctr = torch.stack([cx, cy], dim=1)[:, None, :].expand(-1, C, 2).contiguous()
    off = dxy[:, None, :].expand(-1, C, 2).contiguous()
    sxyz = torch.stack([rows['sx'], rows['sy'], rows['sz']], dim=1).float().clamp_min(1e-4)
    lsig = torch.log(sxyz)
    det = dict(b=b, ctr=ctr, off=off, lsig=lsig, z=z_det, p=rows['p'].float(),
               splat=splat_map_4pi(n, C, size, size, b, ctr, rows['p']))
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, size, device=dev),
                            torch.linspace(-1.0, 1.0, size, device=dev), indexing='ij')
    grids = torch.stack([xx, yy], dim=-1)[None, None].expand(n, C, size, size, 2).contiguous()

    # Match nearest detection per field within 1 px laterally (matching TIRF rule)
    dist = (x - xyz[b, 0]).square() + (y - xyz[b, 1]).square()
    nearest = dist.new_ones(n).scatter_reduce_(0, b, dist, 'amin')
    ids = torch.arange(len(b), device=dev)
    candidates = torch.where((dist < 1.0) & (dist == nearest[b]), ids, len(b))
    best = b.new_full((n,), len(b)).scatter_reduce_(0, b, candidates, 'amin')
    ie = best[best < len(b)]
    match = b[ie]
    cx_m, cy_m = cx[ie].float(), cy[ie].float()
    pos_true_local = torch.stack([xyz[match, 0] - cx_m, xyz[match, 1] - cy_m, xyz[match, 2]], dim=1)
    k2_m = meta['k2'][match]
    ang = torch.tensor([0, 0, 0, 1, 1, 1], device=dev, dtype=torch.long)
    kk = k2_m[:, ang]
    psi_local = meta['psi'][match] - (kk[..., 0] * cx_m[:, None] + kk[..., 1] * cy_m[:, None])
    return dict(
        img=img, rn2=rn2, S=Sf, grids=grids, det=det, ie=ie, match=match,
        pos_det=torch.stack([x, y, z_det], dim=1)[ie], dxy=dxy[ie],
        doff=torch.zeros(len(ie), C, 2, device=dev), lsig=lsig[ie],
        pos_true_local=pos_true_local, Phi0=meta['Phi0'][match], delta=meta['delta'][match],
        k2=k2_m, m_dep=meta['m_dep'][match], psi_local=psi_local,
        lut_i=torch.zeros(len(ie), device=dev, dtype=torch.long),
        var=var[match], bins=(4 * u).long().clamp_max(3),
    )


def mixed_forward_4pi(net, dense, iso):
    """One DDP forward for FramewiseIntNet4Pi, keeping dense and isolated outputs separate."""
    nb = len(dense['img'])
    nd = len(dense['det']['b'])
    det = {k: torch.cat((v, iso['det'][k] + nb if k == 'b' else iso['det'][k]))
           for k, v in dense['det'].items()}
    def cat(key):
        return torch.cat((dense[key], iso[key]))
    fd, ho = net(cat('img'), cat('rn2'), det, cat('S'), cat('grids'))
    return ({k: t[:nb] for k, t in fd.items()}, {k: t[:nd] for k, t in ho.items()},
            {k: t[nd:] for k, t in ho.items()})


def errors_4pi(ho, v, sv_bank, cfg, training):
    """Untrimmed 3D squared errors (dx^2, dy^2, dz^2) on matched isolated 4Pi rows."""
    from .train_framewise_4pi import _solve_4pi_batch
    ie = v['ie']
    if not len(ie):
        return ho['I'][:0, :3, 0]
    o_iso = dict(I=ho['I'][ie], L=ho['L'][ie])
    res = _solve_4pi_batch(sv_bank, o_iso, v, slice(None), cfg, diff=training)
    return (res['th'] - v['pos_true_local']).square()


@torch.no_grad()
def evaluate_4pi(net, batches, sv_bank, cfg):
    """Report untrimmed 3D / xy / z RMSE / RMS CRLB and detection counts in four log photon bins."""
    all_bins, matched, e2, var = [], [], [], []
    for v in batches:
        _, ho = net(v['img'], v['rn2'], v['det'], v['S'], v['grids'])
        all_bins.append(v['bins'])
        matched.append(v['bins'][v['match']])
        e2.append(errors_4pi(ho, v, sv_bank, cfg, training=False))
        var.append(v['var'])
    bins, m, e2, var = map(torch.cat, (all_bins, matched, e2, var))
    res = dict(iso_n=len(m), iso_total=len(bins))
    for i in range(4):
        mask = m == i
        res[f'iso_n_b{i}'] = int(mask.sum())
        res[f'iso_total_b{i}'] = int((bins == i).sum())
        if mask.any():
            res[f'iso_ratio_b{i}'] = float((e2[mask] / var[mask]).mean().sqrt())
            res[f'iso_ratio_xy_b{i}'] = float((e2[mask, :2].mean() / var[mask, :2].mean()).sqrt())
            res[f'iso_ratio_z_b{i}'] = float((e2[mask, 2].mean() / var[mask, 2].mean()).sqrt())
    if len(m):
        res['iso_loss'] = float((e2 / var).mean())
        res['iso_ratio'] = float((e2 / var).mean().sqrt())
        res['iso_ratio_xy'] = float((e2[:, :2].mean() / var[:, :2].mean()).sqrt())
        res['iso_ratio_z'] = float((e2[:, 2].mean() / var[:, 2].mean()).sqrt())
    return res
