"""Live SIM scenes (the m1809 SIMCODE recipe) as 6-frame-window batches for the detection network (V1Net) and the joint intensity solve.

The scene is exactly simcode.simulate.live.SimLive's (simcode.simulate.batches.TrainingBatches + simulate.scenes.sim_scene_source,
the stage's stored args.json: v4 per-axis PSF with heights 0..0.7 um, photon_scale 0.8, bgr 0.5-4 / frame, dens 0.0025-0.2, 6 pattern frames
per window with the DMD modulation): 3 windows are simulated (emitter blinking context), the CENTRE window's 6 raw frames are the input.
Labels (SimLive.packet's rule): round(x), round(y) inside the supervised square, window photons >= min_phot (60) and >= min_on frames on.
Live args key "preset" (2026-11-26, optional): absent = the two presets, one per batch (unchanged); "wide" = one training regime, every FOV
drawing its own preset-dependent settings from ranges covering both (simcode.simulate.batches.TrainingBatches preset, acquisition.WIDE).
Units: frames / photons / bg in detected photoelectrons; x, y px (pixel centre = integer), z um; N = 6-frame window sum, N_i = frame i
(photoelectrons that frame, incl. the pattern modulation and the on/off state; gt['phot'] of the simulator), bg = the centre-window background
map summed over the 6 frames at the emitter's pixel.
photon_label (2026-11-24): 'model' (default; the above, the PSF model's total photons) | 'detected': N and N_i are the photons the
simulator puts into the image, gt['phot'] x the mass of the emitter's rendered PSF on the render support (exact per emitter and frame:
AcquisitionSim.record_psf_sum; the v4 PSFs hold ~0.93 of the model photons at z = 0 and ~0.49 at z = 0.7 um on 41 x 41). The label cut
label_min then applies to the detected window photons (an image-visibility cut); the labels also carry N_model (the model-total N).
The FOV crop is not counted (a label next to the FOV edge keeps its full on-support photons).
Movie scenes (2026-12-07, movie_frames > 0; the epoch pools of intensity_solve.epoch_pool): one scene = T context frames, movie_frames
rendered frames, T context frames; T-frame windows are cut from the rendered part (window_starts) and every window gets the labels of
the rule above applied to its own T frames (labels(scene, start)).
"""
import torch

from .model import build_targets


class SimWindow:
    """Live SIM scenes as T-frame-window batches for DetectorNet and JointIntensitySolve (supports any number of pattern frames T)."""
    def __init__(self, args_json, seed, batch=16, size=40, halo=0, device='cuda', label_min=None, photon_label='model', movie_frames=0):
        """label_min: window-photon cut of the labels (None: the SimLive rule, 60); photon_label 'model' | 'detected';
        movie_frames: 0 = one input window per scene (the centre of 3 simulated windows); n >= T = movie scenes of T + n + T frames, the
        middle n rendered (module doc)"""
        if photon_label not in ('model', 'detected'):
            raise ValueError(f"photon_label {photon_label!r}: 'model' or 'detected'")
        self.photon_label = photon_label
        from simcode.simulate.live import SimLive
        self.live = SimLive(args_json, seed, batch, size=size, halo=halo, movie_frames=movie_frames)
        self.T = int(getattr(self.live.gen, 'n_frames', 6))
        self.mid = 1          # index of the (first) input window in the scene, in windows: one window of blinking context before it
        self.movie_frames = int(movie_frames or 0)
        self.halo, self.size, self.batch, self.seed, self.device = self.live.halo, self.live.size, self.live.batch, seed, device
        self.min_on, self.min_phot = self.live.min_on, self.live.label_min if label_min is None else float(label_min)
        self.label_min = self.min_phot
        for rs in self.live.gen.all_rs():
            rs.render_slice = slice(self.mid * self.T, self.mid * self.T + (self.movie_frames or self.T))
            if photon_label == 'detected':
                rs.record_psf_sum = True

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
                return self.live.source.batch(n)

    def scenes(self, n, seed=None):
        with torch.random.fork_rng():
            torch.manual_seed(self.seed if seed is None else seed)
            for _ in range(n):
                with torch.no_grad():
                    sc = self.live.source.batch(self.batch)
                yield sc

    def mixed_scene(self, groups):
        """Draw independent background and modulation settings for each preset subgroup."""
        if getattr(getattr(self.live, 'gen', None), 'preset', None) == 'wide':
            raise ValueError("mix_presets with the 'wide' preset: every FOV already draws its own settings (use mix_presets 1)")
        if type(groups) is not int or not 2 <= groups <= self.batch:
            raise ValueError('mix_presets must be an integer between 2 and batch, or 1 to disable')
        scenes = []
        first = torch.randint(2, ()).item()
        presets = ('0.5nM', '2.5nM')
        for i in range(groups):
            n = self.batch // groups + int(i < self.batch % groups)
            scenes.append(self.live.source.batch(n, preset=presets[(first + i) % 2]))
        offset = 0
        gt = []
        for sc in scenes:
            gt.append(dict(sc['gt'], fov=sc['gt']['fov'] + offset))
            offset += sc['nb']
        combined = dict(nb=offset, gt={k: torch.cat([g[k] for g in gt]) for k in gt[0]})
        for k, v in scenes[0].items():
            if torch.is_tensor(v):
                combined[k] = torch.cat([s[k] for s in scenes])
            elif k not in ('gt', 'nb'):
                combined[k] = [s[k] for s in scenes for _ in range(s['nb'])]
        return combined

    def training_scenes(self, n, start=0, mix=1):
        """Each absolute update owns its CPU/CUDA stream, including stochastic target construction.
        A saved step is sufficient to resume. Validation length and logging cannot advance the next step.
        """
        with torch.random.fork_rng():
            for step in range(start, start + n):
                # Odd stride permutes 64-bit seeds. The low 32 bits also vary for CUDA.
                torch.manual_seed((self.seed + 0x517cc1b7 + step * 0x9e3779b1) % (1 << 63))
                with torch.no_grad():
                    scene = self.live.source.batch(self.batch) if mix == 1 else self.mixed_scene(mix)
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
        aos = getattr(self.live.gen, 'angle_of_step', None)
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
