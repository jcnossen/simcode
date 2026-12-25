"""
Training batches from the acquisition simulator (simcode/simulate/acquisition.py), one generator class TrainingBatches:
  emitter_batch       the pass-1 scenes (the scenes of simulate/scenes.sim_scene_source: the detection network and the joint
                      intensity solve), widened ranges:
    preset per batch ('0.5nM' or '2.5nM' pattern / camera / emitter-variation model, PSF jitter on)
    ON density log-uniform dens (default 0.0005-0.06 per frame per px), on-time log-uniform 2-80 frames
    per-frame photons (full on, mean illumination) log-uniform 40-6000: half the FOVs per emitter over the full range,
    half with a per-FOV median x lognormal(0.5); paper=True: the paper-matched photons (paper_bright) instead
    close pairs: pair_frac of the events get a partner at 0.5-3 px
    bg level log-uniform 1-30 ph/px/frame; mode per FOV group: flat / struct (sd up to 40 %) / fluct (scale 0-1.5)
    depth randomised in [0.5, 1.0]
TrainingBatches(..., p_std=None) = the pass-1 setup (the presets' intensity noise, the SIMCODE pattern only); p_std = a share
in [0, 1] = the pass-2 setup of the removed pass-2 networks (frame_sd 0.09 and the generic pattern draw of acquisition.AcquisitionSim
in a share 1 - p_std of the FOVs; no caller now).
Emitter height z (3D emitter network, 2026-11-14): Z_UNIF of the emitters uniform over Z_RANGE_UM, the rest the presets'
lognormal (median 50-55 nm), both with the TIRF brightness factor; z of the GT in px relative to the calibration's focal
plane: z_target_px. A calibration with fitted spot heights (emitter_z_quantiles_um, 2026-11-15) replaces this draw by its own
height distribution, over its own range, without the TIRF factor (AcquisitionSim.draw_z / tirf_factor; no flag: the
calibration's heights are used when it has them).
GT set for the loss: emitters inside the image with >= 0.5 on-frames and >= 50 window photons.
Brightness noise (bnoise = (c, c_a), 2026-11-18; None = the presets / pass-2 values above): the emitter brightness variation of
the simulator, c = the relative per-frame scatter (the solve's c: Sigma = Sigma_net + c^2 diag(mu^2), solve/brightness_noise_fit)
and c_a = the sd of a per-orientation brightness factor (a simulator knob only: the solve's per-orientation term c_a^2 mu mu^T
was removed 2026-11-19; the retrains use c_a = 0). In
AcquisitionSim.scene an emitter's frame photons carry mult = ea[angle] x (1 + step_sd n_step) x (1 + frame_sd n_frame), ea =
exp(ang_sd n_a) / mean_a: within a 6-frame window every step occurs once, so step and frame factors are both independent per
frame (relative sd sqrt(step_sd^2 + frame_sd^2) = c), and the per-angle factor's contrast ea_0 - ea_1 ~ ang_sd (n_0 - n_1) has the
variance 2 ang_sd^2 of the solve's angle contrast 2 c_a^2 (the common part is the brightness). So frame_sd = c, step_sd = 0,
ang_sd = c_a in every preset.
c may be a range (c_lo, c_hi) (flag 'c_lo:c_hi,c_a', 2026-11-19): c is then drawn uniformly in it once per batch (pick), so a
network is trained over the brightness-noise range measured on the data (the pass-1 networks; pass 2 at the dataset's own c).
"""
import math
import torch
from simcode.simulate.acquisition import AcquisitionSim, lu, WIDE

dev = 'cuda'
# emitter heights of the training data (um above the coverslip). From the calibrations of the paper data (TIRF depth 82 nm,
# emitter median 55 nm): at 0.3 um the excitation is exp(-(0.3 - 0.055) / 0.082) = 5 % of the median emitter's and the
# collected PSF fraction 0.58 of the one at the coverslip (archive-2026-11-15:analysis/z3d/psf_zscan.py), i.e. < 40 photons per window for the
# paper's photon distribution: no detectable emitter lies above, so the network's z range is [0, 0.3] um.
Z_RANGE_UM = (0.0, 0.3)
Z_UNIF = 0.5


BGR = (1.0, 30.0)                            # default scene background range, photoelectrons / px / frame (log-uniform)
BRIGHT_TAIL = (0.1, 2000.0, 20000.0)         # (frac, lo, hi) window photons of the bright-tail draw (emitter_batch bright_tail)


def parse_bnoise(s):
    """'c,c_a' or 'c_lo:c_hi,c_a' (trainer flag --bnoise) -> (c, c_a) with c a number or a range (c_lo, c_hi) (drawn uniformly
    per batch); '' / None -> None (the presets' brightness noise)"""
    if not s: return None
    p = str(s).split(',')
    if len(p) != 2: raise ValueError(f'--bnoise c,c_a or c_lo:c_hi,c_a expected, got {s!r}')
    c = tuple(float(x) for x in p[0].split(':')); ca = float(p[1])
    if len(c) not in (1, 2) or min(c + (ca,)) < 0 or (len(c) == 2 and c[1] < c[0]):
        raise ValueError(f'--bnoise c,c_a or c_lo:c_hi,c_a expected (values >= 0, c_lo <= c_hi), got {s!r}')
    return (c[0] if len(c) == 1 else c, ca)


def z_target_px(z_um, sim):
    """emitter height (um above the coverslip) -> the network's z: px of the lateral pixel size relative to the focal plane of
    the PSF calibration (torch_psf DATASET_FORMAT; z_px = (z - focus_um) / pixelsize_um)"""
    return (z_um - sim.focus) / sim.c['pixelsize_um']


class TrainingBatches:
    def __init__(self, H=64, W=64, T=6, seed=0, calib=None, p_std=None, bnoise=None, photon_scale=1., bright_tail=True, bgr=None,
                 preset='wide', pattern_frames=None, photon_med=None, k=None):
        if not calib:
            raise ValueError('TrainingBatches: explicit calib path(s) are required')
        self.preset = 'wide'
        self.pattern_frames = [[int(v) for v in row] for row in pattern_frames] if pattern_frames is not None else None
        if self.pattern_frames is not None:
            self.n_frames = sum(len(row) for row in self.pattern_frames)
            aos = [0] * self.n_frames
            for a_idx, row in enumerate(self.pattern_frames):
                for fr_idx in row:
                    aos[int(fr_idx)] = a_idx
            self.angle_of_step = aos
        else:
            self.n_frames = 6
            self.angle_of_step = [0, 0, 0, 1, 1, 1]
        self.bgr = None if bgr is None else tuple(float(v) for v in bgr)
        if self.bgr is not None and not (0 < self.bgr[0] <= self.bgr[1]): raise ValueError('bgr must be 0 < lo <= hi')
        self.photon_scale = float(photon_scale)
        if not math.isfinite(self.photon_scale) or self.photon_scale <= 0:
            raise ValueError("photon_scale must be finite and positive")
        self.bright_tail = bright_tail
        self.photon_med = tuple(float(v) for v in photon_med) if photon_med is not None else PHOTON_MED
        self.calibs = [calib] if isinstance(calib, str) else list(calib)
        sim_over = dict(zmax=Z_RANGE_UM[1], z_unif=Z_UNIF)
        if k is not None:
            sim_over['k'] = k
        self.sims = [AcquisitionSim(calib=c, H=H, W=W, T=T, seed=seed, **sim_over) for c in self.calibs]
        torch.cuda.empty_cache()
        self.rs = self.sims[0]; self.ci = 0
        if self.pattern_frames is not None:
            for rs in self.all_rs():
                rs.p['pattern_frames'] = self.pattern_frames
        self.H, self.W, self.T = H, W, T
        self.p_std = p_std
        if p_std is not None:
            if not 0.0 <= p_std <= 1.0: raise ValueError(f'p_std {p_std}: the share of standard-pattern FOVs must be in [0, 1]')
            for rs in self.all_rs():
                rs.p['frame_sd'] = 0.09
                rs.p_std = float(p_std)
        self.bnoise, self.c_range = None, None
        if bnoise is not None:
            c0 = bnoise[0]
            if isinstance(c0, (tuple, list)):
                self.c_range = (float(c0[0]), float(c0[1])); c0 = 0.5 * (self.c_range[0] + self.c_range[1])
            self.bnoise = (float(c0), float(bnoise[1]))
            for rs in self.all_rs():
                rs.p['frame_sd'], rs.p['step_sd'], rs.p['ang_sd'] = self.bnoise[0], 0.0, self.bnoise[1]

    def heights(self):
        """Emitter-height draw per calibration (for the run record)."""
        out = []
        for r in self.sims:
            out.append('lognormal' if r.zq is None else dict(p=[round(float(v), 4) for v in r.zq[0]], z_um=[round(float(v), 4) for v in r.zq[1]],
                                                             clip_um=r.zclip, z_render_um=[round(r.zmin, 3), round(r.zmax, 3)]))
        return out

    def all_rs(self):
        return list(self.sims)

    def pick(self):
        """Pick an AcquisitionSim (sampling calib when multiple are given and drawing per-batch c when c_range is set)."""
        if self.c_range is not None:
            c = self.c_range[0] + (self.c_range[1] - self.c_range[0]) * torch.rand(1).item()
            for rs in self.all_rs(): rs.p['frame_sd'] = c
        if len(self.sims) > 1:
            self.ci = int(torch.randint(0, len(self.sims), (1,)).item())
        else:
            self.ci = 0
        self.rs = self.sims[self.ci]
        return self.rs

    def _scene(self, rs, nb, em, **background):
        if self.photon_scale != 1.:
            em['bright'] = em['bright'] * self.photon_scale
        return rs.scene(nb, em=em, **background)

    def emitter_batch(self, nb, dens=(0.0005, 0.06), photons=(40.0, 6000.0), bgr=None,
              med_photons=None, em_photons=None, paper=False, tau_r=(15.0, 80.0), bright_tail=None, preset=None):
        """Unified per-FOV wide training batch (uniform 2D emitter positions, stationary exponential blinking)."""
        rs = self.pick()
        g = lambda *s: torch.rand(*s, device=dev)
        save = dict(rs.p)
        over = rs.wide_draw(nb)
        if self.bnoise is not None: over.pop('ang_sd')
        dep = 0.5 + 0.5 * g(nb)
        over['depth'] = (dep, (dep + 0.03).clamp(max=1.0))
        rs.p.update(over)
        try:
            d = lu(*dens, nb); tau = lu(*tau_r, nb)
            med = lu(*(med_photons or photons), nb)
            em = rs.emitters(nb, dens=d, tau=tau, bright=med)
            N = len(em['fov'])
            per_em = (g(nb) < 0.5)[em['fov']]
            b_em = lu(*(em_photons or photons), N) * rs.tirf_factor(em['z'])
            em['bright'] = torch.where(per_em, b_em, em['bright']).clamp(photons[0] * 0.3, photons[1] * 3)
            if paper:
                em['bright'] = window_bright(nb, em['fov'], em['z'], rs, med0=lu(*self.photon_med, nb))
            if self.bright_tail and bright_tail is not None and bright_tail[0] > 0:
                sel = torch.rand(N, device=dev) < bright_tail[0]
                bt = lu(bright_tail[1], bright_tail[2], N) / 6.0 * rs.tirf_factor(em['z'])
                em['bright'] = torch.where(sel, bt, em['bright'])
            u = g(nb)
            mode = (u >= 0.2).long() + (u >= 0.5).long()         # 0 flat, 1 struct, 2 fluct
            b0 = lu(*(bgr or self.bgr or BGR), nb)
            sdf = 0.4 * g(nb)
            o = self._scene(rs, nb, em, bgmode=mode, bg=b0, bg_sd=sdf * b0, bg_hp=0.05 * g(nb) * b0, fluct=1.5 * g(nb) * (b0 / 11.7).sqrt())
        finally:
            rs.p.clear(); rs.p.update(save)
        o['preset'] = 'wide'; o['bgmode'] = 'per-FOV'; o['bgmode_fov'] = mode
        o['wide'] = {k: v for k, v in over.items() if torch.is_tensor(v)}
        if len(self.sims) > 1: o['calib_i'] = self.ci
        return o


PHOTON_MED = (450.0, 800.0)
PHOTON_SD, PHOTON_CLIP = 0.55, (80.0, 5000.0)


def window_bright(nb, fov, z, rs, jitter=(0.7, 1.4), med0=None, sd=None):
    """Per-frame brightness from a per-emitter log-normal 6-frame window photon draw."""
    m0 = lu(*PHOTON_MED, nb) if med0 is None else med0
    sd = PHOTON_SD if sd is None else sd
    med = m0 * lu(*jitter, nb) if jitter else (m0 if torch.is_tensor(m0) else torch.full((nb,), m0, device=dev))
    N = len(fov)
    W = (med[fov] * torch.exp(sd * torch.randn(N, device=dev))).clamp(*PHOTON_CLIP)
    return W / 6.0 * rs.tirf_factor(z)


paper_bright = window_bright


