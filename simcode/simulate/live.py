"""Live plain-SMLM training scenes and 3-frame packet layout (used by plain-SMLM detector training)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

EDGES = [0, 100, 200, 500, 1000, 2000, 5000, np.inf]


def packet(path, threshold):
    if isinstance(path, dict):
        return _packet(path, 'live packet', threshold)
    with np.load(path, allow_pickle=False) as p:
        return _packet(p, path, threshold)


def _packet(p, path, threshold):
    if (('photon_unit' in p and str(p['photon_unit']) != 'detected photoelectrons') or
            ('z_unit' in p and str(p['z_unit']) != 'um')):
        raise ValueError(f'{path}: unsupported photon or z units')
    frames, bg, halo = p['frames'], p['bg'], int(p['halo'])
    b, t, h, w = frames.shape
    if t != 3 or p['target_frames'].tolist() != [1] or bg.shape != frames.shape:
        raise ValueError(f'{path}: expected three context frames and centre-frame background and labels')
    if h != w or halo < 0 or 2 * halo >= h:
        raise ValueError(f'{path}: invalid supervised square')
    x, y = p['gt_x'], p['gt_y']
    phot = p['gt_phot'][:, 1]
    fov = p['gt_fov']
    emitter_ids = p['gt_id'] if 'gt_id' in p else np.arange(len(fov))
    if len(np.unique(emitter_ids)) != len(fov):
        raise ValueError(f'{path}: emitter IDs must be unique within the packet')
    if np.any((fov < 0) | (fov >= b)):
        raise ValueError(f'{path}: invalid emitter FOV')
    inside = ((x.round() >= halo) & (x.round() < w - halo) &
              (y.round() >= halo) & (y.round() < h - halo))
    eligible = inside & (p['gt_onf'][:, 1] >= float(p['min_on']))
    matched = eligible & (phot >= threshold)
    labelled = p['gt_label']
    counts = np.stack([np.histogram(phot[m], EDGES)[0] for m in
                       (labelled, matched, inside & (phot >= threshold))])
    if not np.array_equal(matched, labelled):
        raise ValueError(f'{path}: label IDs differ {np.flatnonzero(matched != labelled)[:20].tolist()}, '
                         f'threshold {threshold}, min_phot {float(p["min_phot"])}; '
                         f'bins {EDGES[:-1]}, counts {counts[0].tolist()} vs {counts[1].tolist()}')
    ids = np.flatnonzero(eligible)
    targets = np.stack((phot[ids], x[ids] - halo, y[ids] - halo, p['gt_z'][ids] * 1000), axis=1)
    return SimpleNamespace(frames=frames, bg=bg[:, 1, halo:h - halo, halo:w - halo],
                           ids=emitter_ids[ids], fov=fov[ids], targets=targets, labels=emitter_ids[labelled],
                           photons=phot[labelled], halo=halo, size=h - 2 * halo, counts=counts)


class Live:
    """Live plain-SMLM scene stream from a stored plain stage config."""
    def __init__(self, args_json, seed, batch=None, size=None, halo=None, bg=None):
        import torch
        from simcode.plain.simulate import make_sim, RANGES
        a = json.loads(Path(args_json).read_text())
        c = a['config']
        e = c['emitter']
        d = c['detector']
        self.halo = int(e.get('halo', 0) if halo is None else halo)
        self.batch = int(batch or e['batch'])
        self.size = int(e['size'] if size is None else size)
        if bg is not None:
            c = dict(c, sim=dict(c.get('sim') or {}, bg=list(bg)))
        self.sim = make_sim(c, self.size, self.halo)
        self.min_on, self.min_phot = float(d['min_on']), float(d['min_phot'])
        self.target_frame = self.sim.T // 2
        self.z_range_px = tuple(map(self.sim.z_px, self.sim.p['zr']))
        self.noise = dict(camera='emccd', **c['camera'])
        self.generator_seed = seed
        sim_bg = (c.get('sim') or {}).get('bg') or RANGES['bg']
        self.bg_range = tuple(map(float, sim_bg))
        torch.manual_seed(seed)

    def _scene_packet(self, scene):
        import torch
        from simcode.simulate.targets import label_mask
        gt = scene['gt']
        t = self.target_frame
        truth = dict(gt, onf=gt['onf'][:, t:t + 1], phot=gt['phot'][:, t:t + 1])
        arrays = {k: scene[k] for k in ('frames', 'bg', 'rn', 'illum_input', 'patt', 'illum') if torch.is_tensor(scene.get(k))}
        arrays.update({'gt_' + k: v for k, v in gt.items() if torch.is_tensor(v)})
        arrays.setdefault('gt_id', torch.arange(len(gt['x']), dtype=torch.int64))
        arrays['gt_z_px'] = self.sim.z_px(gt['z'])
        arrays['gt_label'] = label_mask(truth, *scene['frames'].shape[-2:], self.min_on, self.min_phot, self.halo)
        return dict(target_frames=np.array([t]), min_on=np.array(self.min_on), min_phot=np.array(self.min_phot),
                    halo=np.array(self.halo), z_range_px=np.array(self.z_range_px),
                    photon_unit=np.array('detected photoelectrons'), z_unit=np.array('um'),
                    id_scope=np.array('packet'), noise=np.array(json.dumps(self.noise)),
                    **{k: v.detach().cpu().numpy() for k, v in arrays.items()})

    def packets(self, n, seed=None):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        for _ in range(n):
            with torch.no_grad():
                q = self._scene_packet(self.sim.scene(self.batch))
            yield q
