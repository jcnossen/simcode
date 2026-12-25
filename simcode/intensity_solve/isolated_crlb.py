"""Isolated six-frame TIRF-SIM examples for the solve-stage auxiliary loss.

One always-on emitter per field, known z, random phase, Poisson noise. The
Fisher calculation uses the same per-angle PSFs and illumination as rendering.
Its nuisance parameters are brightness and one background per exposure.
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


def poisson_variance(signal, dx, dy, bg):
    """Diagonal xy CRLB (px²) for [B,6,H,W] signal and derivatives.

    Eliminate the six additive offsets by weighted centering within each
    frame, then invert the 3x3 information for x, y and log brightness.
    """
    w = (signal + bg[..., None, None]).flatten(2).double().reciprocal()
    jac = torch.stack((dx, dy, signal), -1).flatten(2, 3).double()
    jac = jac - (jac * w[..., None]).sum(2, keepdim=True) / w.sum(2, keepdim=True)[..., None]
    a = (jac * w.sqrt()[..., None]).flatten(1, 2)
    fisher = a.transpose(1, 2) @ a
    return torch.linalg.inv(fisher).diagonal(dim1=1, dim2=2)[:, :2].float()


@torch.no_grad()
def simulate(sim, size, photons, cfg, generator):
    """Draw isolated fields from the live simulator calibration, without changing its RNG."""
    n, dev = len(photons), photons.device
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
    # Log brightness is a free nuisance, so the mass normalization need
    # not be differentiated (its derivative lies in the brightness column).
    scale = photons[:, None, None, None] / (g * q).sum((1, 2, 3), keepdim=True)
    signal = scale * q * g
    bg = torch.where(rand(n, 1) < .5, 1., 1. + 5. * rand(n, 6))
    roi = slice(radius - 8, radius + 8)
    var = poisson_variance(signal[..., roi, roi], (scale * (qx * g + q * gx))[..., roi, roi],
                           (scale * (qy * g + q * gy))[..., roi, roi], bg)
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
    photons = lo * (hi / lo)**u
    frames, xy, pt, var = simulate(sim, size, photons, cfg, gen)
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
    return dict(frames=frames, rn2=frames.new_zeros(n, size, size), S=feats, det=det, ie=ie,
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
    o = solve_input(ho['I'][ie, :, 0], ho['L'][ie], ho['Cpl'][ie], v['pos_det'], v['lsig'])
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
