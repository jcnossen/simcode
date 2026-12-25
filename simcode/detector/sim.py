"""Live SIM scenes as T-frame-window batches for DetectorNet and the intensity network (calls TrainingBatches directly)."""
import json
from pathlib import Path

import torch

from .model import build_targets


def _parse_range(val, name):
    if val is None or val == '':
        raise ValueError(f'SimWindow: explicit {name!r} is required in the live training config')
    if isinstance(val, (int, float)):
        v = float(val)
        return (v, v)
    if isinstance(val, str):
        parts = [float(x) for x in val.split(',')]
    else:
        parts = [float(x) for x in val]
    if len(parts) == 1:
        return (parts[0], parts[0])
    if len(parts) == 2 and 0 < parts[0] <= parts[1]:
        return (parts[0], parts[1])
    raise ValueError(f'SimWindow: invalid {name!r} = {val!r}')


class SimWindow:
    """Live SIM scenes as T-frame-window batches for DetectorNet and intensity networks (calls TrainingBatches directly)."""
    def __init__(self, args_json, seed, batch=16, size=40, halo=0, device='cuda', label_min=None, photon_label='model', movie_frames=0):
        """label_min: window-photon cut of the labels (None: 60); photon_label 'model' | 'detected';
        movie_frames: 0 = one T-frame window per scene; n >= T = n-frame movie scenes."""
        if photon_label not in ('model', 'detected'):
            raise ValueError(f"photon_label {photon_label!r}: 'model' or 'detected'")
        from simcode import config
        from simcode.simulate.batches import TrainingBatches, parse_bnoise, BRIGHT_TAIL
        a = args_json if isinstance(args_json, dict) else json.loads(Path(args_json).read_text())
        pf = a.get('pattern_frames')
        self.T = sum(len(row) for row in pf) if pf is not None else 6
        self.photon_label = photon_label
        self.halo = int(a.get('halo') or 16) if halo is None else int(halo)
        self.size = int(a.get('size', 64)) if size is None else int(size)
        self.batch = int(batch or a.get('batch', 16))
        self.seed, self.device = int(seed), device
        self.movie_frames = int(movie_frames or 0)
        if self.movie_frames and self.movie_frames < self.T:
            raise ValueError(f'movie_frames {self.movie_frames}: 0 (one window per scene) or >= {self.T}')
        self.mid = 0
        side = self.size + 2 * self.halo
        bgr = _parse_range(a['bgr'], 'bgr') if a.get('bgr') else None
        calibs = [config.resolve(c) for c in str(a['calib']).split(',')]
        self.dens = _parse_range(a.get('dens') or '0.0005,0.04', 'dens')
        self.tau_r = _parse_range(a.get('tau'), 'tau')
        self.med = _parse_range(a.get('med') or '40,2500', 'med')
        self._bright_tail = BRIGHT_TAIL
        T_sim = self.movie_frames or self.T
        self.gen = TrainingBatches(
            side, side, T_sim, seed=int(a.get('seed', 0)), bgr=bgr, calib=calibs,
            bnoise=parse_bnoise(a.get('bnoise', '')), photon_scale=float(a.get('photon_scale', 1.0)),
            bright_tail=not a.get('no_bright_tail', False), pattern_frames=pf,
            photon_med=a.get('photon_med'), k=a.get('k'),
        )
        self.min_on = 1.0
        self.min_phot = 60.0 if label_min is None else float(label_min)
        self.label_min = self.min_phot
        for rs in self.gen.all_rs():
            rs.render_slice = None
            if photon_label == 'detected':
                rs.record_psf_sum = True

    def _batch(self, n):
        return self.gen.emitter_batch(
            n, dens=self.dens, tau_r=self.tau_r, med_photons=self.med,
            paper=True, bright_tail=self._bright_tail,
        )

    def window_starts(self, step=None):
        """Start frames (within the rendered part of a movie scene) of its T-frame windows: 0, step, 2 step, ... while start + T <=
        movie_frames. step None = T // 2, the window step of inference (processing.front.WidefieldFront): the pattern cycle has T frames
        and a scene starts at pattern step 0 or T / 2 (acquisition.pattern), so every window then starts at pattern step 0 or T / 2, the
        step orders of the one-window scenes and of inference. Any other step (1 = every start) also gives step orders that inference
        never produces."""
        step = max(1, self.T // 2) if step is None else int(step)
        if step < 1:
            raise ValueError(f'window_step {step}: must be >= 1')
        return list(range(0, self.movie_frames - self.T + 1, step))

    def window_frames(self, scene, start=0):
        """The T-frame input window [B, T, H, W] (float32) of a simulated scene: the centre window; of a movie scene the window that
        begins `start` frames into the rendered part."""
        if scene.get('render_slice') is not None:
            return scene['frames'][:, start:start + self.T].float()
        return scene['frames'][:, self.mid * self.T + start:(self.mid + 1) * self.T + start].float()

    def window_rn2(self, scene):
        """Per-pixel read-noise variance map [B, H, W] (float32, e^2) of a simulated scene."""
        f = self.window_frames(scene)
        if scene.get('rn') is not None:
            return scene['rn'][:, 0].float() ** 2
        return torch.zeros(f.shape[0], f.shape[-2], f.shape[-1], device=f.device, dtype=torch.float32)

    def seeded_scene(self, n, seed):
        """One simulator call of n scenes on its own seeded CPU / CUDA stream (the caller's RNG state is restored)."""
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            with torch.no_grad():
                return self._batch(n)

    def scenes(self, n, seed=None):
        with torch.random.fork_rng():
            torch.manual_seed(self.seed if seed is None else seed)
            for _ in range(n):
                with torch.no_grad():
                    sc = self._batch(self.batch)
                yield sc

    def mixed_scene(self, groups):
        raise ValueError('SimWindow: mix_presets > 1 is removed; every FOV already draws its own wide variation (use mix_presets=1)')

    def training_scenes(self, n, start=0, mix=1):
        """Each absolute update owns its CPU/CUDA stream, including stochastic target construction.
        A saved step is sufficient to resume. Validation length and logging cannot advance the next step.
        """
        with torch.random.fork_rng():
            for step in range(start, start + n):
                # Odd stride permutes 64-bit seeds. The low 32 bits also vary for CUDA.
                torch.manual_seed((self.seed + 0x517cc1b7 + step * 0x9e3779b1) % (1 << 63))
                with torch.no_grad():
                    scene = self._batch(self.batch) if mix == 1 else self.mixed_scene(mix)
                yield scene

    def labels(self, scene, start=0):
        """Flat per-emitter labels of the centre window: dict fov, x, y, z, N, Ni [n, T], bg, onf, bgi [n, T] (per-frame bg at the pixel),
        rn2 (read-noise variance at the pixel, e^2), gi (index of the label in scene['gt'], as Sim4Pi) (+ N_model and psf_sum [n, T] with photon_label 'detected') (tensors on the scene's device).
        start (movie scenes): the labels of the window that begins `start` frames into the rendered part, by the same rule on that
        window's own T frames (photons, on-frames, psf_sum, background)."""
        g, h, T = scene['gt'], self.halo, self.T
        t0 = self.mid * T + start                           # first frame of the window in the simulated scene (gt['phot'], gt['onf'])
        rs = scene.get('render_slice')
        r0 = t0 if rs is None else t0 - rs.start            # ... and in the rendered arrays (frames, bg, gt['psf_sum'])
        sl, rl = slice(t0, t0 + T), slice(r0, r0 + T)
        bg_win = scene['bg'][:, rl]
        side = scene['frames'].shape[-1]
        phot = g['phot'][:, sl]
        n_model = phot.sum(1)
        if self.photon_label == 'detected':
            psf_win = g['psf_sum'][:, rl]
            phot = phot * psf_win
        n = phot.sum(1)
        onf = g['onf'][:, sl].sum(1)
        xr, yr = g['x'].round(), g['y'].round()
        keep = (xr >= h) & (xr < side - h) & (yr >= h) & (yr < side - h) & (n >= self.min_phot) & (onf >= self.min_on)
        ki = torch.nonzero(keep)[:, 0]
        def sel(v): return v.index_select(0, ki)
        bgmap = bg_win.sum(1)
        fov = sel(g['fov']).long()
        xi, yi = sel(xr).long().clamp(0, side - 1), sel(yr).long().clamp(0, side - 1)
        out = dict(fov=fov, x=sel(g['x']), y=sel(g['y']), z=sel(g['z']), N=sel(n), Ni=sel(phot), onf=sel(onf),
                   bg=bgmap[fov, yi, xi], gi=ki.float())
        # per-frame background at the emitter's pixel [n, 6] and the read-noise variance there [n] (the per-frame intensity CRLB of tb.py)
        out['bgi'] = bg_win[fov, :, yi, xi]
        if scene.get('rn') is not None:
            out['rn2'] = scene['rn'][fov, 0, yi, xi].float()**2
        if self.photon_label == 'detected':
            out['N_model'] = sel(n_model)
            out['psf_sum'] = sel(psf_win)          # [n, 6] detected / model photons per frame
        return out

    @staticmethod
    def pad(lab, b):
        """Flat labels -> padded [B, S, ...] tensors + active mask."""
        fov = lab['fov']
        order = torch.argsort(fov, stable=True)
        fov = fov[order]
        counts = torch.bincount(fov, minlength=b)
        s = max(1, int(counts.max()))
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(len(fov), device=fov.device) - start[fov]
        out = {}
        for k, v in lab.items():
            if k == 'fov':
                continue
            t = torch.zeros((b, s, *v.shape[1:]), dtype=torch.float32, device=v.device)
            t[fov, pos] = v[order].float()
            out[k] = t
        act = torch.zeros(b, s, device=fov.device)
        act[fov, pos] = 1.
        return act, out

    def angles(self, scene):
        """[B, T] pattern angle of every frame of the input window."""
        T = self.T
        st = scene['steps'][:, self.mid * T:(self.mid + 1) * T].long()
        aos = getattr(self.gen, 'angle_of_step', None)
        if aos is not None:
            return torch.as_tensor(aos, device=st.device, dtype=torch.long)[st]
        return (st // 3).long()

    def supervised_grid(self, tensor):
        h = self.halo
        return tensor[..., h:-h, h:-h] if h else tensor

    def make(self, scene, return_rn=False):
        """-> (frames [B, T, H, W] or (frames, rn2 [B, H, W]), targets (x, y, z, bg, N))"""
        lab = self.labels(scene)
        frames = self.window_frames(scene)
        act, p = self.pad(lab, len(frames))
        xyz = torch.stack([p['x'], p['y'], p['z']], -1)
        inp = (frames, self.window_rn2(scene)) if return_rn else frames
        return inp, build_targets(act, xyz, p['bg'], p['N'])
