"""Per-photon-bin rescale of the sigmas of a detection network (2026-11-25), fitted on held-out simulated scenes.

The base network's z uncertainty is too small (rms z-score ~2.3 on the m1809 SIM scenes). A model folder can carry a rescale json
(model.json key "v1net_sigma_scale"), applied to the network outputs of every detection before the pass-1 rows are formed
(processing/v1net_front.V1Front):
  {"bin": "N", "edges": [0, 200, ...] (window photons of the network, detected photons), "sz": [f_0, ...] (one factor per bin),
   optional "sx" / "sy" / "sNi" (same form), "fit": {...} (how it was fitted), "note": ...}
Factor of a detection = the factor of its bin (no interpolation). Only the keys present are applied.
The 2-D factors per [photon bin][crowding bin] (key "crowd") were removed (docs/DESIGN_HISTORY.md): a json with them is refused.

Fit (python -m simcode.v1net.sigma_scale --model <v1net.pt> --live <args.json> --out <json>): scenes of simcode.v1net.sim6.Sim6 (the training
recipe, a seed not used in training, photon_label 'detected'), the pipeline's detection rule (infer.window_rows, default rule, p >= p_min),
one-to-one matching per window (Hungarian, sqrt((dxy / 250 nm)^2 + (dz / 500 nm)^2) <= 1, as v1net_m1809/scripts/sim_eval6.py), matched
emitters with true z in [zlo, zhi]; factor per bin = the 68.27 % quantile of |error / sigma| (robust sigma-equivalent of the z-score;
the rms z-score is reported next to it, before and after, on a second, independent set of scenes).
4Pi-SIMFLUX (2026-11-27): --live a 4Pi live args json (scene 'fourpi'): simcode.v1net.sim4pi.Sim4Pi6 scenes at 64 px, 128 nm pixels,
bins FOURPI_EDGES, true z in [-0.45, 0.45] um; the z-only calibration of the final design (--keys sz, the default)."""
import json, os
import numpy as np

KEYS = ('sx', 'sy', 'sz', 'sNi')
DEFAULT_EDGES = (0, 200, 400, 700, 1000, 1500, 2500, 1e9)
FOURPI_EDGES = (0, 400, 800, 1500, 2500, 4000, 6000, 1e9)        # 4Pi-SIMFLUX detection network: window photons of all four channels


def load(spec):
    if isinstance(spec, dict): return spec
    return json.load(open(spec))


def factors(S, key, n):
    """factor per detection of key (tensor / array n = the bin variable)"""
    import torch
    e = torch.as_tensor(np.asarray(S['edges'], np.float64)[1:-1], dtype=n.dtype, device=n.device)
    f = torch.as_tensor(np.asarray(S[key], np.float64), dtype=n.dtype, device=n.device)
    return f[torch.bucketize(n, e, right=True)]


def apply(S, d):
    """d: window_rows dict (tensors) -> d with the sigmas of the keys in S rescaled"""
    n = d[S.get('bin', 'N')].float()
    d = dict(d)
    if 'crowd' in S or any(k in S and np.ndim(S[k]) == 2 for k in KEYS):
        raise ValueError('sigma_scale: 2-D crowding factors (key crowd) were removed (docs/DESIGN_HISTORY.md); use a 1-D calibration')
    if 'xyz_matrix' in S:
        raise ValueError('sigma_scale: the matrix calibration (xyz_matrix) of the full-covariance head was removed (docs/DESIGN_HISTORY.md)')
    for k in KEYS:
        if k in S and d.get(k) is not None:
            f = factors(S, k, n)
            d[k] = d[k] * (f[:, None] if d[k].ndim == 2 else f)
    return d


# ---------------------------------------------------------------------------------------------------- fit
def calibration_batches(source, nb, seed, dev, net, plain, label_min):
    if plain:
        from simcode.plain.simulate import plain_packet
        from .train import packet_to_batch, plain_labels
        for q in source.packets(nb, seed=seed):
            frames, targets = packet_to_batch(plain_packet(q, label_min), label_min, dev)
            yield frames, plain_labels(targets, net.param_names)
    else:
        use_rn = bool(getattr(net, 'use_rn', False))
        for sc in source.scenes(nb, seed=seed):
            f = source.window_frames(sc).to(dev)
            inp = (f, source.window_rn2(sc).to(dev)) if use_rn else f
            yield inp, source.labels(sc)


def _collect(net, S, nb, seed, p_min, dev, plain=False, label_min=150., px_nm=108.33):
    import torch
    from scipy.optimize import linear_sum_assignment
    from . import infer
    PX = px_nm
    E = {k: [] for k in ('N', 'zt', 'Nt', 'ex', 'ey', 'ez', 'sx', 'sy', 'sz', 'eI', 'sI')}
    nwin = ngt = ndet = 0
    for f_win, labels in calibration_batches(S, nb, seed, dev, net, plain, label_min):
        lab = {k: v.cpu().numpy() for k, v in labels.items()}
        with torch.no_grad():
            out = net(*f_win) if isinstance(f_win, tuple) else net(f_win)
            d = infer.window_rows(out, p_min=p_min, model=net)
        d = {k: v.float().cpu().numpy() if hasattr(v, 'cpu') else v for k, v in d.items()}
        B = (f_win[0] if isinstance(f_win, tuple) else f_win).shape[0]; nwin += B; ngt += len(lab['x']); ndet += len(d['x'])
        for w in range(B):
            gi = np.nonzero(lab['fov'] == w)[0]; ri = np.nonzero(d['b'] == w)[0]
            if not len(gi) or not len(ri): continue
            dxy = np.hypot(lab['x'][gi][:, None] - d['x'][ri][None], lab['y'][gi][:, None] - d['y'][ri][None]) * PX
            if plain:
                dxy = np.hypot(117.*(lab['x'][gi, None] - d['x'][None, ri]), 127.*(lab['y'][gi, None] - d['y'][None, ri]))
            dz = np.abs(lab['z'][gi][:, None] - d['z'][ri][None]) * 1e3
            c = np.sqrt((dxy / 250.) ** 2 + (dz / 500.) ** 2); c[c > 1] = 1e6
            a_, b_ = linear_sum_assignment(c); ok = c[a_, b_] < 1e5
            g, r = gi[a_[ok]], ri[b_[ok]]
            E['N'].append(d['N'][r]); E['zt'].append(lab['z'][g]); E['Nt'].append(lab['N'][g])
            E['ex'].append(d['x'][r] - lab['x'][g]); E['ey'].append(d['y'][r] - lab['y'][g]); E['ez'].append(d['z'][r] - lab['z'][g])
            for k in ('sx', 'sy', 'sz'): E[k].append(d[k][r])
            shape = (len(g), net.window)          # no per-frame intensities: position sigmas only
            E['eI'].append(np.full(shape, np.nan)); E['sI'].append(np.ones(shape))
    E = {k: np.concatenate(v) for k, v in E.items()}
    E['_counts'] = dict(windows=nwin, gt=ngt, det=ndet, matched=int(len(E['N'])))
    return E


def _q68(z):
    return float(np.quantile(np.abs(z), 0.6827)) if len(z) else float('nan')


def _stats(E, S, edges, zr):
    """per bin: n, robust (q68) and rms z-scores of x, y, z, Ni, with the rescale S applied (None = raw)"""
    m0 = (E['zt'] >= zr[0]) & (E['zt'] <= zr[1])
    bins = np.clip(np.searchsorted(np.asarray(edges[1:-1]), E['N'], side='right'), 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = m0 & (bins == b)
        r = dict(bin=[edges[b], edges[b + 1]], n=int(m.sum()))
        for nm, e, s in (('x', E['ex'], E['sx']), ('y', E['ey'], E['sy']), ('z', E['ez'], E['sz']), ('Ni', E['eI'], E['sI'])):
            key = 's' + nm if nm != 'Ni' else 'sNi'
            f = 1.0 if (S is None or key not in S) else S[key][b]
            z = (e[m] / (s[m] * f)).ravel()
            r[f'q68_{nm}'] = _q68(z); r[f'rms_{nm}'] = float(np.sqrt(np.mean(z ** 2))) if len(z) else float('nan')
        out.append(r)
    m = m0
    tot = {}
    for nm, e, s in (('x', E['ex'], E['sx']), ('y', E['ey'], E['sy']), ('z', E['ez'], E['sz'])):
        key = 's' + nm
        f = 1.0 if (S is None or key not in S) else np.asarray(S[key])[bins[m]]
        z = e[m] / (s[m] * f)
        tot[f'q68_{nm}'] = _q68(z); tot[f'rms_{nm}'] = float(np.sqrt(np.mean(z ** 2)))
    return out, tot


def main(argv=None):
    import argparse, torch
    ap = argparse.ArgumentParser(description='fit the per-photon-bin sigma rescale of a detection network on held-out simulated scenes')
    ap.add_argument('--model', required=True, help='detector.pt (detector.json next to it)')
    ap.add_argument('--live', required=True, help='args.json of the training scenes (the run config "live")')
    ap.add_argument('--out', required=True)
    ap.add_argument('--keys', default='sz', help='comma-separated factors (sx, sy, sz); default sz (the final design: z only)')
    ap.add_argument('--nb', type=int, default=150, help='batches of 16 windows per set (fit set + an independent check set)')
    ap.add_argument('--seed', type=int, default=777001, help='scene seed of the fit set (check set: seed + 1); not a training seed')
    ap.add_argument('--p_min', type=float, default=0.63, help='detections used: p >= p_min (the tables\' selection)')
    ap.add_argument('--zr', default=None, help='true-z range of the matched emitters (um); default 0,0.45 (4Pi scenes: -0.45,0.45)')
    ap.add_argument('--edges', default=None, help='comma-separated N-hat bin edges (default DEFAULT_EDGES; 4Pi scenes: FOURPI_EDGES)')
    ap.add_argument('--label_min', type=float, default=150.0)
    a = ap.parse_args(argv)
    from simcode.util.proctitle import set_title; set_title('det-sigscale')
    from . import infer
    from .sim import SimWindow
    dev = 'cuda'
    net, meta = infer.load_model(a.model, None, dev)
    plain = meta.get('scene') == 'plain'
    from .sim4pi import is_fourpi, Sim4Pi
    fourpi = is_fourpi(a.live)
    if fourpi:
        from .sim4pi import load_args
        live_spec = load_args(a.live)
        cfg_p = os.path.join(os.path.dirname(os.path.abspath(a.model)), 'config.resolved.json')
        if os.path.exists(cfg_p) and not live_spec.get('sim', {}).get('rn_maps'):
            cfg_m = json.load(open(cfg_p))
            if cfg_m.get('rn_maps'):
                live_spec = json.loads(json.dumps(live_spec))
                live_spec.setdefault('sim', {})['rn_maps'] = list(cfg_m['rn_maps']) if isinstance(cfg_m['rn_maps'], (list, tuple)) else [cfg_m['rn_maps']]
                if 'rn_map_prob' in cfg_m:
                    live_spec.setdefault('sample', {})['rn_map_prob'] = float(cfg_m['rn_map_prob'])
        S_src = Sim4Pi(live_spec, a.seed, 16, size=64, halo=0, label_min=a.label_min, photon_label=meta.get('photon_label', 'detected'))
    elif plain:
        from simcode.plain.simulate import PlainSMLMStream
        S_src = PlainSMLMStream(a.live, a.seed, 16, size=40, halo=0)
    else:
        S_src = SimWindow(a.live, a.seed, 16, size=40, halo=0, label_min=a.label_min, photon_label=meta.get('photon_label', 'model'))
    zr = tuple(float(v) for v in (a.zr or ('-0.45,0.45' if fourpi else '0,0.45')).split(','))
    edges = [float(v) for v in a.edges.split(',')] if a.edges else list(FOURPI_EDGES if fourpi else DEFAULT_EDGES)
    pxn = 128.0 if fourpi else 108.33
    Ef = _collect(net, S_src, a.nb, a.seed, a.p_min, dev, plain, a.label_min, pxn)
    Ec = _collect(net, S_src, a.nb, a.seed + 1, a.p_min, dev, plain, a.label_min, pxn)
    keys = [k for k in a.keys.split(',') if k]
    S = dict(bin='N', edges=edges)
    raw_f, _ = _stats(Ef, None, edges, zr)
    for k in keys:
        nm = k[1:] if k != 'sNi' else 'Ni'
        f = [r[f'q68_{nm}'] if r['n'] >= 50 else float('nan') for r in raw_f]
        f = np.asarray(f); good = np.isfinite(f)
        f = np.interp(np.arange(len(f)), np.nonzero(good)[0], f[good])          # bins with < 50 matches: the neighbouring factor
        S[k] = [float(v) for v in f]
    before, tot_b = _stats(Ec, None, edges, zr); after, tot_a = _stats(Ec, S, edges, zr)
    S['fit'] = dict(model=os.path.abspath(a.model), live=os.path.abspath(a.live), seeds=[a.seed, a.seed + 1], batches=a.nb, p_min=a.p_min,
                    z_range_um=list(zr), label_min=a.label_min, photon_label=meta.get('photon_label'), counts_fit=Ef['_counts'], counts_check=Ec['_counts'],
                    rule='factor = 68.27 % quantile of |error / sigma| per bin of the network window photons N (fit set); check set = independent scenes',
                    check_before=before, check_after=after, check_total_before=tot_b, check_total_after=tot_a)
    S['note'] = ('per-photon-bin factors of the detection network\'s sigmas (simcode/detector/sigma_scale.py), applied at inference; bin variable N = the network\'s '
                 'window photons (detected photons); keys applied: ' + ', '.join(keys))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(S, open(a.out, 'w'), indent=1)
    print('factors', {k: np.round(S[k], 3).tolist() for k in keys})
    for nm in ('x', 'y', 'z'):
        print(f'{nm}: z-score (check set) q68 {tot_b["q68_" + nm]:.2f} -> {tot_a["q68_" + nm]:.2f}, rms {tot_b["rms_" + nm]:.2f} -> {tot_a["rms_" + nm]:.2f}')
    for b, c in zip(before, after):
        print(b['bin'], b['n'], ' '.join(f'{nm} {b["q68_" + nm]:.2f}/{b["rms_" + nm]:.2f}->{c["q68_" + nm]:.2f}/{c["rms_" + nm]:.2f}' for nm in ('x', 'y', 'z', 'Ni')))


if __name__ == '__main__':
    main()
