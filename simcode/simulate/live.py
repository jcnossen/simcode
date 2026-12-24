"""Live training scenes of SIMCODE, drawn from a stored stage config, and their packets (the layout of the DECODE replay).

  Live      plain-SMLM scenes of a plain stage (args.json with 'config'; simulate.scenes.plain_scene_source)
  SimLive   widefield / SIM scenes of the pass-1 recipe (a widefield stage's args.json; simulate.scenes.sim_scene_source): the
            scene source of v1net.sim6.Sim6, i.e. of the detection network, the joint intensity solve, bn_recal and sigma_scale
  packet    one batch as the DECODE packet (frames, centre-frame background, labels; checks SIMCODE's label rule = DECODE's)
Also used by the DECODE baseline trainer examples/baselines/decode_replay.py. Frames and photons in detected photoelectrons, z in um.
"""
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
    if h != w or halo < 0 or 2*halo >= h:
        raise ValueError(f'{path}: invalid supervised square')
    x, y = p['gt_x'], p['gt_y']
    phot = p['gt_phot'][:, 1]
    fov = p['gt_fov']
    emitter_ids = p['gt_id'] if 'gt_id' in p else np.arange(len(fov))
    if len(np.unique(emitter_ids)) != len(fov):
        raise ValueError(f'{path}: emitter IDs must be unique within the packet')
    if np.any((fov < 0) | (fov >= b)):
        raise ValueError(f'{path}: invalid emitter FOV')
    inside = ((x.round() >= halo) & (x.round() < w-halo) &
              (y.round() >= halo) & (y.round() < h-halo))
    eligible = inside & (p['gt_onf'][:, 1] >= float(p['min_on']))
    decode = eligible & (phot >= threshold)  # PhotonFilter.forward in the fork
    labelled = p['gt_label']
    counts = np.stack([np.histogram(phot[m], EDGES)[0] for m in
                       (labelled, decode, inside & (phot >= threshold))])
    if not np.array_equal(decode, labelled):
        raise ValueError(f'{path}: label IDs differ {np.flatnonzero(decode != labelled)[:20].tolist()}, '
                         f'DECODE threshold {threshold}, SIMCODE {float(p["min_phot"])}; '
                         f'bins {EDGES[:-1]}, SIMCODE {counts[0].tolist()}, DECODE {counts[1].tolist()}')
    ids = np.flatnonzero(eligible)
    targets = np.stack((phot[ids], x[ids]-halo, y[ids]-halo, p['gt_z'][ids]*1000), axis=1)
    return SimpleNamespace(frames=frames, bg=bg[:, 1, halo:h-halo, halo:w-halo],
                           ids=emitter_ids[ids], fov=fov[ids], targets=targets, labels=emitter_ids[labelled],
                           photons=phot[labelled], halo=halo, size=h-2*halo,
                           counts=counts)


class Live:
    """Scenes of a SIMCODE plain stage, drawn live: the simulator and labels of its stored config (args.json)."""
    def __init__(self, args_json, seed, batch=None, size=None, halo=None, bg=None):
        """bg: override of the background range (photoelectrons / px / frame); default: the stored config's sim.bg (the range SIMCODE trained on).
        size / halo: the supervised square and the context border simulated around it (default: the stored config's, 64 + 16).
        The scene distribution (emitter density per area, photons, background, PSF) is the config's whatever the geometry: a smaller
        size / halo 0 simulates the same scenes on a smaller frame."""
        import torch
        from simcode.plain.simulate import make_sim
        from simcode.simulate.scenes import plain_scene_source
        a = json.loads(Path(args_json).read_text())
        c = a['config']
        e = c['emitter']
        self.halo, self.batch = int(e.get('halo', 0) if halo is None else halo), int(batch or e['batch'])
        self.size = int(e['size'] if size is None else size)
        from simcode.plain.simulate import RANGES
        if bg is not None:
            c = dict(c, sim=dict(c.get('sim') or {}, bg=list(bg)))
        self.source = plain_scene_source(c, make_sim(c, self.size, self.halo))
        self.generator_seed = seed
        sim_bg = (c.get('sim') or {}).get('bg') or RANGES['bg']      # the nominal background range of the scenes (photoelectrons / px / frame), SIMCODE's own
        self.bg_range = tuple(map(float, sim_bg))
        torch.manual_seed(seed)

    def packets(self, n, seed=None):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        from simcode.simulate.scenes import scene_packet
        for _ in range(n):
            with torch.no_grad():                      # leave no_grad before yielding: the consumer trains
                q = scene_packet(self.source, self.source.batch(self.batch), self.halo)
            yield q


class SimLive(Live):
    """Widefield / SIM scenes of SIMCODE's pass-1 emitter recipe (simcode.simulate.scenes.sim_scene_source, emitter=True), drawn
    live from a widefield stage's args.json (the emitter's, or the detector's: simulator, PSF file, photon scale, bright tail).

    The DECODE view follows the paper's m1809 DECODE (dec_common.VARIANTS / train_v3.py presets m1809v6): the pattern-free sum of the
    6-frame SIM cycle is ONE DECODE frame, and the three channels are three consecutive sums (18 simulated frames, DECODE's
    channels_in 3); the supervised window is the centre sum. The scene is SIMCODE's own (same simulator, PSF, camera, brightness
    noise, photon scale), only simulated over 3 windows so that the context exists. The label rule is SIMCODE's, applied to the
    centre window: >= 1 frame on, >= min_phot (60) window photons, round(x), round(y) inside the supervised square.
    Frames and photons are in detected photoelectrons (SIMCODE units); z in um.
    movie_frames (2026-12-07, default 0 = the 3 windows above): n > 0 simulates WINDOW + n + WINDOW frames per scene instead (one
    window of blinking context on each side of an n-frame movie; detector.sim.SimWindow cuts the input windows from it). packet()
    needs the 3-window scene.
    """
    WINDOW, NWIN = 6, 3
    label_min = 60.

    def __init__(self, args_json, seed, batch=None, calib=None, size=None, halo=None, bg=None, movie_frames=0):
        import torch
        from simcode import config
        from simcode.simulate.scenes import sim_scene_source
        from simcode.simulate.batches import TrainingBatches, parse_bnoise, BGR
        a = json.loads(Path(args_json).read_text())
        pf = a.get('pattern_frames')
        if pf is not None:
            self.WINDOW = sum(len(row) for row in pf)
        # the detector's halo is 0; the pass-1 emitter trains with halo 16 (supervised 64 x 64 square, 16 px context)
        self.halo = int(a.get('halo') or 16) if halo is None else int(halo)
        self.size = int(a.get('size', 64)) if size is None else int(size)
        self.batch = int(batch or a.get('batch', 16))
        side = self.size + 2*self.halo
        calib = calib or a['calib']
        # background range per frame: the override (bg, per window sum), else the stage's own --bgr, else the generator default
        bgr = ([v/self.WINDOW for v in bg] if bg is not None else
               tuple(map(float, a['bgr'].split(','))) if a.get('bgr') else None)
        movie_frames = int(movie_frames or 0)
        if movie_frames and movie_frames < self.WINDOW:
            raise ValueError(f'movie_frames {movie_frames}: 0 (one window per scene) or >= the window length {self.WINDOW}')
        self.gen = TrainingBatches(side, side, 2*self.WINDOW + movie_frames if movie_frames else self.WINDOW*self.NWIN,
                                   seed=int(a.get('seed', 0)), bgr=bgr,
                                   calib=[config.resolve(c) for c in str(calib).split(',')],
                                   bnoise=parse_bnoise(a.get('bnoise', '')), photon_scale=float(a.get('photon_scale', 1.)),
                                   bright_tail=not a.get('no_bright_tail', False), preset=a.get('preset'),
                                   pattern_frames=pf)
        e = SimpleNamespace(dens=a.get('dens') or '0.0005,0.04', tau=a.get('tau') or '15,80',
                            med=a.get('med') or '40,2500', pair_frac=float(a.get('pair_frac', .25)), bnoise=a.get('bnoise', ''))
        self.source = sim_scene_source(e, self.gen)
        self.min_on, self.label_min = self.source.min_on, self.source.min_phot
        self.photon_scale = self.gen.photon_scale
        self.bg_range = tuple(self.WINDOW*v for v in self.gen.bgr or BGR)        # per 6-frame sum: the per-frame range x 6
        self.generator_seed = seed
        torch.manual_seed(seed)

    def packet(self, scene):
        """DECODE packet (the layout of packet) of one simulated scene of 3 windows."""
        import torch
        W, N = self.WINDOW, self.NWIN
        def tn(v): return v.detach().cpu().numpy()
        def windows(v, reduce=torch.sum):            # [..., N*W, H, W] -> [..., N, H, W]
            return reduce(v.reshape(*v.shape[:-3], N, W, *v.shape[-2:]), -3)
        gt = scene['gt']
        frames, bg = tn(windows(scene['frames'])), tn(windows(scene['bg']))
        phot = tn(gt['phot'].reshape(-1, N, W).sum(-1))
        onf = tn(gt['onf'].reshape(-1, N, W).sum(-1))
        h, w = frames.shape[-2:]
        x, y = tn(gt['x']), tn(gt['y'])
        mid = N//2
        label = ((np.round(x) >= self.halo) & (np.round(x) < w-self.halo) & (np.round(y) >= self.halo) & (np.round(y) < h-self.halo)
                 & (phot[:, mid] >= self.label_min) & (onf[:, mid] >= self.min_on))
        return dict(frames=frames.astype(np.float32), bg=bg.astype(np.float32), halo=self.halo, target_frames=np.array([mid]),
                    gt_x=x, gt_y=y, gt_z=tn(gt['z']), gt_phot=phot, gt_fov=tn(gt['fov']), gt_id=np.arange(len(x)), gt_onf=onf,
                    min_on=self.min_on, min_phot=self.label_min, gt_label=label)

    def packets(self, n, seed=None):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        for _ in range(n):
            with torch.no_grad():
                scene = self.source.batch(self.batch)
            yield self.packet(scene)
