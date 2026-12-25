"""
Experiment-matched simulator. Wraps simcode/simulate/simulator.py (PSF rendering, calibration) without
editing it. Everything is taken from existing calibration / summary files only (no movie is read):
  PSF       calibrated PSF (simcode.psf.calib_psf: the integrated cubic B-spline of the calibration's vectorial model;
            analysis/calib_0.5nM.json); per-emitter PSF jitter = one of NPSF perturbed PSFs (psf_perturbation.build_psf)
            (width x U(0.97, 1.03), Zernike jitter 0.008 waves, focus +-15 nm; psfcheck: 2-3 % coherent residual)
  pattern   k of the estimated patterns (pattern8 / pipeline pattern_est: pitch 2.070 px, angles 1.17-1.22 / 91.35 deg),
            randomized: rotation +-0.05 deg, pitch +-0.1 %; step spacing 2.09-2.11 rad (measured, not exactly 2 pi / 3);
            depth per preset; step relint and angle ratio per preset; within-window phase drift eps(t) random walk
            0.25 nm / frame (measured eps rms 4.5-7 nm over 10^5 frames, smooth); random global phases.
            Pass-2 training (simulate/batches.TrainingBatches, AcquisitionSim.p_std): the generic draw AcquisitionSim._generic (any pitch / orientation / phases /
            frame order / depth / power) in a share 1 - p_std of the FOVs, the SIMCODE pattern above in the others
  estimate  the pattern the localizer gets (patt_est): per-angle common phase error sd 0.06 rad (~2.1 nm), per-step
            0.01 rad, linear phase-field ramp across the FOV up to +-0.08 rad (pattern_compare k_field 1.4-3.8 nm rms),
            depth error sd 0.02, relint error sd 0.02
  camera    gain 0.56 e/ADU (+ per-FOV gain error sd 1 %), per-pixel read-noise maps (camera_maps_0.5nM /
            hd/camera_maps_2p5nM_m2), per-pixel residual offset error sd 0.3 ADU, ADU rounding
  bg        per-angle levels, static smooth structure (two scales) matched to bgstats.json (median / spatial sd),
            temporal fluctuation (hybrid25 bgmap_steps: global AR(1) sd 2.7 %, smooth field sd 1.8 ph, corr length
            4.3 px, lag-1 0.5) -- scaled for the 0.5 nM presets
  emitters  Poisson DNA-PAINT events (ON density per frame per px), on-time lognormal (median tau), z lognormal
            (median ~50 nm, clipped 0-200 nm), brightness lognormal x TIRF exp(-z / 82 nm), per-emitter angle factor
            [2026-11-15: a calibration with fitted spot heights (emitter_z_quantiles_um, in-situ PSF v2: the fits not
            pinned at the fit limits) sets z instead: piecewise-linear inverse CDF of its quantiles (height_quantiles),
            clipped to its emitter_z_range_um (the v2 calibrations: 0-0.40 um), render range widened to it, no TIRF factor
            (tirf_factor); the read-noise map is the calibration's camera map]
            (log-sd ang_sd: 0.14 0.5nM / 0.20 2.5nM / U(0.14, 0.20) wide; normalised over the two angles), per-emitter per-step factor
            (sd step_sd 0.07), per-frame multiplicative jitter (sd frame_sd 0.10) [the values of iteration 27 below; the original
            0.18 / 0.05 / 0.03 were superseded; batches.TrainingBatches bnoise replaces them by a measured c, c_a];
            geometry: uniform or microtubule-like smooth filaments (fraction per preset)
Ground truth gt['phot'] [N,T] = the actual per-frame photons (all factors included).
Presets: '0.5nM' (0.5 nM / 1809_2-like, low density), '2.5nM' (2.5 nM movie-2-like); 'wide' (2026-11-26, opt-in): per-FOV draws
covering both (WIDE, AcquisitionSim.wide_draw).
Iteration 27 (critic review 26): fine static bg scaled to the measured high-pass sd, PSF rendered on 41 x 41, filament
density per area, frame_sd 0.10, halo jitter (0-5 % in a sigma-4 px component), fluct amplitude reduced (x0.15 / x0.35 of
the measured upper estimate: at full amplitude the pf front-end found 36-44 % false positives and 2-3x the real
low-photon detection fraction); dens / bg_sd re-tuned uncapped (validate_sim k = 1500, real-like crop + selection). Values were tuned against
the real-output statistics realstats.json with the development scripts realstats.py / validate_sim.py. Those ran the legacy
pattern-free + hybrid (pixel-fit) front-end on real and simulated windows; that front-end is not part of simcode, so the
tuning check is not reproducible here. Snapshots of its statistics and of the final sim-vs-real tables:
analysis/results/realism/ (realstats.json, validate_{0.5,2.5}nM_final.txt). The realism check against the simcode front-end
itself (pretrain_detector_pass1 + pretrain_emitter_pass1 + pattern solve, same statistics on real and sim pass-1 outputs) is archive-2026-11-15:analysis/figures/scorecard.py
(-> realism_scorecard.png).
API: AcquisitionSim(preset, H, W, T).scene(nb, em=None, **overrides) -> scene dict (frames, illum, patt, gt; + patt_est,
illum_est, shift_est, bg_static); .emitters(nb, **kw) -> em dict.
(2026-11-10/11 critic 37 #2, opt-in; absent keys = unchanged, no extra random draws) smooth illumination envelope across the
FOV, measured on the real movies (archive-2026-11-15:analysis/evalproto/envmap.py): keys env_x0 / env_y0 (centre px), env_s1 / env_s2
(Gaussian sd px along the principal axes), env_th (angle rad of axis 1) -> AcquisitionSim.envelope(x, y) = exp(-0.5 q) normalized to
geometric mean 1 over the 5-115 px crop (multiply emitter brightness by it); env_bg = fraction of the static bg that follows
the envelope (background(): st x (1 - env_bg + env_bg En), En = envelope normalized to mean 1 over the crop; FOV-mean bg kept).
"""
from simcode.util.repeatable import cumsum, multinomial
import json, math
import numpy as np, torch
from simcode import config as _cfg

dev = 'cuda'
_M = lambda f: _cfg.model('insitu/' + f)
PRESETS = {
    '0.5nM': dict(calib=_M('calib_0.5nM.json'), cam=_M('camera_maps_0.5nM.npz'),
                  k=[[3.03634, 0.06331], [-0.07080, 3.03422]], spacing=(2.09, 2.11), depth=(0.93, 0.955), depth_sd=0.015,
                  relint=(1.0, 1.0), angle_ratio=(0.96, 1.10), step_rel_sd=0.03,
                  bg=6.1, bg_sd=0.5, bg_hp=0.25, bg_ang=(1.03, 0.97), fluct=0.15, dens=0.0085, tau=65.0, bright=140.0, bright_sd=0.4,
                  z_med=0.050, z_sd=0.45, struct_frac=0.5, ang_sd=0.14, step_sd=0.07, frame_sd=0.10, halo=0.05),
    '2.5nM': dict(calib=_M('calib_0.5nM.json'), cam=_M('camera_maps_2p5nM_m2.npz'),
                  k=[[3.03503, 0.06479], [-0.07334, 3.03187]], spacing=(2.088, 2.118), depth=(0.76, 0.80), depth_sd=0.03,
                  relint=(1.10, 0.90), angle_ratio=(1.0, 1.0), step_rel_sd=0.02,
                  bg=10.8, bg_sd=3.0, bg_hp=0.45, bg_ang=(1.09, 0.91), fluct=0.35, dens=0.024, tau=65.0, bright=185.0, bright_sd=0.35,
                  z_med=0.055, z_sd=0.40, struct_frac=0.85, ang_sd=0.2, step_sd=0.07, frame_sd=0.10, halo=0.05),
}
# 'wide' preset (2026-11-26; opt-in, TrainingBatches(preset='wide') / live args key "preset": "wide"): ONE training regime instead of
# the two presets above. Every FOV of a batch draws its own value of each setting in which the two presets differ, uniformly from
# a range that covers both (k: a convex mix of the two measured pattern wave vectors; per-angle pairs (relint, bg_ang) as (a, 2 - a)).
# The other settings are the presets' common values (PRESETS['0.5nM'], identical in both: frame_sd, step_sd, halo, tau, calib; the
# camera map, heights and TIRF factor come from the calibration when it has them). AcquisitionSim.wide_draw; applied by
# TrainingBatches.emitter_batch (which also draws the depth, background mode, fluctuation amplitude and paper photon median per FOV).
WIDE = dict(k_mix=(0.0, 1.0), spacing=(2.088, 2.118), depth_sd=(0.015, 0.03), relint0=(0.90, 1.10), angle_ratio=(0.96, 1.10),
            step_rel_sd=(0.02, 0.03), bg_ang0=(0.91, 1.09), ang_sd=(0.14, 0.20), struct_frac=(0.50, 0.85))
PX_NM = 108.33
_BANK_WARNED = False      # AcquisitionSim._get_packed_bank: the fallback warning was printed
# Generic illumination-pattern draw of the pass-2 training (simulate/batches.TrainingBatches; AcquisitionSim._generic, AcquisitionSim.p_std): ranges of pitch (px),
# orientations (deg from +x), angle separation (deg), frame -> slot order probabilities (cycle, perm, inter), per-angle depth,
# per-slot / per-angle power factors (2026-11-13 out/p2generic, pgen_v1; the only pass-2 training draw since 2026-11-14)
GENERIC = dict(pitch=(1.8, 4.0), pitch_ang=0.03, ang0=(-40.0, 40.0), ang1=(50.0, 130.0), sep=(60.0, 120.0),
               order=(0.4, 0.4, 0.2), depth=(0.5, 1.0), rel=(0.8, 1.25), rel_ang=(0.8, 1.25))


from simcode.simulate.common import lu as _lu, smooth_field as _smooth_field


def lu(lo, hi, *n):
    return _lu(lo, hi, *n, device=dev)


def smooth_field(n, H, W, sig):
    return _smooth_field(n, H, W, sig, device=dev)


def height_quantiles(c):
    """emitter-height distribution of a calibration dict (2026-11-15 rule: the training heights come from the calibration when it
    has them): its emitter_z_quantiles_um {'q05': z, ...} (fitted heights of the in-situ PSF spots, um) as the nodes
    (probabilities [m], heights [m]) of a piecewise-linear inverse CDF, extended to probability 0 and 1 with the slope of the
    outer segments (so q05 / q95 are not point masses). None without quantiles."""
    q = c.get('emitter_z_quantiles_um')
    if not q: return None
    pz = sorted((float(k[1:]) / 100.0, float(v)) for k, v in q.items())
    P = [a for a, _ in pz]; Z = [b for _, b in pz]
    if len(P) < 2: raise ValueError(f'emitter_z_quantiles_um needs >= 2 quantiles: {q}')
    if any(b < a for a, b in zip(Z, Z[1:])): raise ValueError(f'emitter_z_quantiles_um not monotonic: {q}')
    if P[0] > 0:
        Z.insert(0, Z[0] - P[0] * (Z[1] - Z[0]) / (P[1] - P[0])); P.insert(0, 0.0)
    if P[-1] < 1:
        Z.append(Z[-1] + (1 - P[-1]) * (Z[-1] - Z[-2]) / (P[-1] - P[-2])); P.append(1.0)
    return torch.tensor(P, device=dev), torch.tensor(Z, device=dev)


def interp1(u, P, Z):
    """piecewise-linear interpolation of the nodes (P, Z) (P increasing, covering [0, 1]) at u"""
    i = (torch.searchsorted(P, u.contiguous(), right=True) - 1).clamp(0, len(P) - 2)
    w = (u - P[i]) / (P[i + 1] - P[i]).clamp(min=1e-12)
    return Z[i] + w * (Z[i + 1] - Z[i])


class AcquisitionSim:
    def __init__(self, preset='0.5nM', H=64, W=64, T=6, npsf=4, psf_jitter=True, seed=0, psf_roi=41, zmax=0.2,
                 render_slice=None, fast_scatter=False, **over):
        self.p = dict(PRESETS['0.5nM' if preset == 'wide' else preset], **over); self.preset = preset
        # emitter heights from the calibration (2026-11-15): a calibration with fitted spot heights (emitter_z_quantiles_um) sets
        # the height distribution (height_quantiles / draw_z) and widens the render range to it; None = the presets' TIRF draw
        from simcode.simulate.simulator import Simulator
        from simcode import psf as _spsf
        c = _spsf.read_calib(_cfg.resolve(self.p['calib']))
        self.zq = height_quantiles(c)
        # physical range of the drawn heights (calibration key emitter_z_range_um, e.g. [0, 0.40]; draws are clipped to it)
        self.zclip = [float(v) for v in c['emitter_z_range_um']] if (self.zq is not None and c.get('emitter_z_range_um')) else None
        zmin = 0.0
        if self.zq is not None:
            zlo, zhi = self.zclip if self.zclip else (float(self.zq[1][0]), float(self.zq[1][-1]))
            zmin = min(0.0, math.floor(zlo / 0.01 + 1e-6) * 0.01)
            zmax = max(zmax, math.ceil(zhi / 0.01 - 1e-6) * 0.01)
        # PSF rendered on a 41 x 41 ROI (critic review 26 #3: 19 % of the real PSF energy lies outside 11 x 11, 8 % beyond 21 x 21)
        # zmax: top of the rendered emitter heights (um; within simcode.psf.SPLINE z_range); the training generator (simulate/batches.TrainingBatches) uses Z_RANGE_UM
        self.sim = Simulator(self.p['calib'], H=H, W=W, T=T, device=dev, psf_roi=psf_roi, zmax=zmax, zmin=zmin)
        self.H, self.W, self.T = H, W, T
        # pattern draw: None = the SIMCODE (DMD) pattern of the preset (pass-1 training, gate scenes, sim movies); a number in
        # [0, 1) = the generic pass-2 training draw with this share of FOVs keeping the SIMCODE pattern (set by simulate/batches.TrainingBatches)
        self.p_std = None
        # record_psf_sum (2026-11-24, V1Net 'detected' photon labels): scene() also returns gt['psf_sum'] [N, T], the mass of each frame's
        # rendered PSF on the R x R render support (= the share of gt['phot'] that is put into the image before the FOV crop)
        self.record_psf_sum = False
        self.render_slice = render_slice
        self.fast_scatter = bool(fast_scatter)
        # record_psf (opt-in, eval only, no extra random draws): scene() also returns gt['psf_img'] [N, R, R], the rendered (unit-photon)
        # PSF stamp of every emitter as put into the image (bank variant and halo jitter included; centred on round(x), round(y); zero for
        # emitters not on in the rendered frames), and gt['psf_img1'] for the second pattern angle of a per-angle PSF (else = psf_img):
        # the noiseless own image in frame t = gt['phot'][:, t] x that frame's stamp (direct intensity estimator CRLB)
        self.record_psf = False
        # record_em (opt-in, no extra random draws): scene() also returns 'em' [nb, T_r, H, W], the noiseless all-emitter light of the
        # rendered frames (photoelectrons; the noiseless frame is em + bg)
        self.record_em = False
        self.zmin, self.zmax = self.sim.zmin, self.sim.zmax; self.focus = self.sim.focus
        # per-pixel read noise: the calibration's camera maps when it has them (2026-11-15, as its gain / offset), else the preset's
        self.rn_map = (self.sim.rn_map.float() if self.sim.rn_map is not None
                       else torch.tensor(np.load(self.p['cam'])['readnoise_e'], device=dev).float())
        # Larger context windows (2026-11-21) can exceed the measured camera patch. Continue
        # its read-noise amplitudes periodically and allow every original origin on a short axis.
        # scene() still draws independent noise at each pixel and uses its original random crop.
        mh, mw = self.rn_map.shape
        if H > mh or W > mw:
            eh = H + mh - 1 if H > mh else mh
            ew = W + mw - 1 if W > mw else mw
            self.rn_map = self.rn_map.repeat((eh+mh-1)//mh, (ew+mw-1)//mw)[:eh, :ew]
        # PSF bank (simcode.psf.calib_psf models; per-angle calibrations: a pair (angle 0, angle 1) per entry): the calibration's
        # PSF, then npsf - 1 jittered PSFs (psf_perturbation.build_psf: width, focus, Zernikes), drawn per emitter by scene()
        ang = self.sim.psf_angle is not None
        self.psfs = [tuple(self.sim.psf_angle) if ang else self.sim.psf]
        if psf_jitter and npsf > 1:
            from simcode.simulate.psf_perturbation import build_psf
            g = torch.Generator().manual_seed(1234 + seed)
            nz = len(self.sim.c['zernike_waves'])
            for i in range(npsf - 1):
                u = torch.rand(2, generator=g)
                # (2026-11-10 simreal2) opt-in jitter widths: psf_wr (width range, 0.06), psf_fr (focus range um, 0.03), psf_zs (Zernike sd waves, 0.008)
                w = 1.0 + self.p.get('psf_wr', 0.06) * (float(u[0]) - 0.5); fs = (float(u[1]) - 0.5) * self.p.get('psf_fr', 0.03)
                zd = (torch.randn(nz, generator=g) * self.p.get('psf_zs', 0.008)).to(dev)
                self.psfs.append(build_psf(self.sim, w, zd, fs))

    def wide_draw(self, nb):
        """per-FOV settings of the 'wide' preset (WIDE) -> overrides of self.p (tensors [nb, ...]) for one batch"""
        u = lambda r, *s: r[0] + (r[1] - r[0]) * torch.rand(*s, device=dev)
        k05, k25 = (torch.tensor(PRESETS[q]['k'], device=dev) for q in ('0.5nM', '2.5nM'))
        a = u(WIDE['k_mix'], nb)[:, None, None]
        r0 = u(WIDE['relint0'], nb); b0 = u(WIDE['bg_ang0'], nb)
        return dict(k=k05 + (k25 - k05) * a, spacing=u(WIDE['spacing'], nb, 2, 1), depth_sd=u(WIDE['depth_sd'], nb, 1),
                    relint=torch.stack([r0, 2 - r0], 1), angle_ratio=WIDE['angle_ratio'], step_rel_sd=u(WIDE['step_rel_sd'], nb, 1),
                    bg_ang=torch.stack([b0, 2 - b0], 1), ang_sd=u(WIDE['ang_sd'], nb), struct_frac=u(WIDE['struct_frac'], nb))

    # ----------------------------------------------------------------------------------------------- emitters
    def emitters(self, nb, dens=None, tau=None, struct_frac=None, bright=None, margin=6, pair_frac=0.0,
                 pair_sep=(0.5, 3.0), pair_curr=False, fil_pts_in=None, use_sites=True):
        # (2026-11-10 simreal2, opt-in; defaults unchanged) fil_pts_in: reuse these filament curves [nb, nfil, ns, 2] (e.g. a dim-binder
        # population on the same microtubules); preset keys fil_on (fraction of events on a filament, 0.85), fil_w (filament
        # width sd nm, 12), fil_resample (redraw the filament point up to 12 times when it falls outside the canvas instead of
        # placing the event uniformly), fil_L (filament length px, 256)
        p = self.p; H, W, T = self.H, self.W, self.T
        g = lambda *s: torch.rand(*s, device=dev)
        dens = p['dens'] if dens is None else dens
        d = torch.as_tensor(dens, device=dev, dtype=torch.float32).expand(nb).clone() if not torch.is_tensor(dens) or dens.dim() == 0 else dens
        tau = torch.full((nb,), p['tau'] if tau is None else tau, device=dev) if tau is None or not torch.is_tensor(tau) else tau
        area = (H + 2 * margin) * (W + 2 * margin)
        # per-event on-time lognormal around tau (sd 0.5): mean events start rate from the mean on-time
        # (2026-11-10/11 evaluation protocol, opt-in; absent = unchanged draws) heavy on-time tail: a fraction tau_tf of the
        # events has mean on-time tau x tau_tm; the start rate is scaled so that the ON density stays `dens`
        tf, tm = float(p.get('tau_tf', 0.0)), float(p.get('tau_tm', 1.0))
        mix = tf > 0 and tm != 1.0
        t_lo = -6 * tau * (max(tm, 1.0) if mix else 1.0)
        n_ev = torch.poisson(d * area * (T - t_lo) / tau / ((1 - tf + tf * tm) if mix else 1.0)).long()
        fov = torch.repeat_interleave(torch.arange(nb, device=dev), n_ev); N = len(fov)
        t0 = t_lo[fov] + (T - t_lo[fov]) * g(N)
        dur = -torch.log(g(N).clamp(min=1e-9)) * tau[fov]
        if mix:
            dur = torch.where(g(N) < tf, dur * tm, dur)
        t1 = t0 + dur
        keep = (t1 > 0) & (t0 < T); fov, t0, t1 = fov[keep], t0[keep], t1[keep]; N = len(fov)
        x = -margin + (W + 2 * margin) * g(N); y = -margin + (H + 2 * margin) * g(N)
        sf = p['struct_frac'] if struct_frac is None else struct_frac
        structured = g(nb) < sf
        fil_pts, fil_struct = None, structured & False
        if structured.any() and N:
            # microtubule-like: nfil smooth curves (random-walk direction, persistence ~ 20 px), emitters within 12 nm
            # filament length per area fixed (0.22 px / px^2 = 5 filaments of 256 px in a 76 x 76 px canvas), independent
            # of the FOV size (critic review 26 #1)
            L = float(p.get('fil_L', 256.0)); ns = 128
            nfil = max(1, int(round(p.get('fil_density', 0.22) * (W + 2 * margin) * (H + 2 * margin) / L)))
            p0 = torch.stack([-margin + (W + 2 * margin) * g(nb, nfil), -margin + (H + 2 * margin) * g(nb, nfil)], -1)
            th0 = g(nb, nfil) * 2 * math.pi
            dth = cumsum(torch.randn(nb, nfil, ns, device=dev) * 0.12, -1) + th0[..., None]
            step = L / ns
            pts = p0[..., None, :] + cumsum(torch.stack([torch.cos(dth), torch.sin(dth)], -1) * step, -2) - L / 2 * torch.stack([torch.cos(th0), torch.sin(th0)], -1)[..., None, :]
            if fil_pts_in is not None:
                pts = fil_pts_in.to(dev); nfil = pts.shape[1]; ns = pts.shape[2]
            fi = torch.randint(0, nfil, (N,), device=dev); s = g(N) * (ns - 1)
            si = s.floor().long(); fr = (s - si)[:, None]
            P0 = pts[fov, fi, si]; P1 = pts[fov, fi, (si + 1).clamp(max=ns - 1)]
            q = P0 + (P1 - P0) * fr + torch.randn(N, 2, device=dev) * (p.get('fil_w', 12.0) / PX_NM)
            inside = (q[:, 0] > -margin) & (q[:, 0] < W + margin) & (q[:, 1] > -margin) & (q[:, 1] < H + margin)
            if p.get('fil_resample', False):
                for _ in range(12):
                    o_ = ~inside
                    if not o_.any(): break
                    fi2 = torch.randint(0, nfil, (N,), device=dev); s2 = g(N) * (ns - 1); si2 = s2.floor().long(); fr2 = (s2 - si2)[:, None]
                    Q0 = pts[fov, fi2, si2]; Q1 = pts[fov, fi2, (si2 + 1).clamp(max=ns - 1)]
                    q2 = Q0 + (Q1 - Q0) * fr2 + torch.randn(N, 2, device=dev) * (p.get('fil_w', 12.0) / PX_NM)
                    q = torch.where(o_[:, None], q2, q)
                    inside = (q[:, 0] > -margin) & (q[:, 0] < W + margin) & (q[:, 1] > -margin) & (q[:, 1] < H + margin)
            use = structured[fov] & inside & (g(N) < p.get('fil_on', 0.85))
            x = torch.where(use, q[:, 0], x); y = torch.where(use, q[:, 1], y)
            fil_pts, fil_struct = pts, structured
        if pair_frac > 0 and N:
            pi = torch.nonzero(g(N) < pair_frac)[:, 0]; M = len(pi)
            if M:
                sep = pair_sep[0] + (pair_sep[1] - pair_sep[0]) * g(M); th = g(M) * 2 * math.pi
                if pair_curr:   # curriculum: half the partners at 1.5-2.5 px, 30 % of the directions along a pattern k
                    sep = torch.where(g(M) < 0.5, 1.5 + g(M), sep)
                    along = g(M) < 0.3
                    th = torch.where(along, torch.randint(0, 4, (M,), device=dev).float() * (math.pi / 2) + 0.021 + 0.05 * torch.randn(M, device=dev), th)
                tp = tau[fov[pi]]
                pt0 = -tp + (T - 0.5 + tp) * g(M); pt1 = pt0 + 0.5 - torch.log(g(M).clamp(min=1e-9)) * tp
                fov = torch.cat([fov, fov[pi]]); t0 = torch.cat([t0, pt0]); t1 = torch.cat([t1, pt1])
                x = torch.cat([x, x[pi] + sep * torch.cos(th)]); y = torch.cat([y, y[pi] + sep * torch.sin(th)])
                ok = (x > -margin) & (x < W + margin) & (y > -margin) & (y < H + margin)
                fov, t0, t1, x, y = fov[ok], t0[ok], t1[ok], x[ok], y[ok]; N = len(fov)
        site = None
        if use_sites and p.get('site_ev', 0) > 0 and N:
            x, y, site, z_site, site_info = self._sites(nb, fov, t0, x, y, fil_pts, fil_struct, margin)
        z = self.draw_z(N)
        if site is not None:
            z = z_site[site]
        Bm = p['bright'] if bright is None else bright
        Bm = torch.as_tensor(Bm, device=dev, dtype=torch.float32)
        Bm = Bm[fov] if Bm.dim() == 1 else Bm
        br = Bm * torch.exp(p['bright_sd'] * torch.randn(N, device=dev)) * self.tirf_factor(z)
        out = dict(fov=fov, x=x, y=y, z=z, bright=br, t0=t0, t1=t1, fil_pts=fil_pts, fil_struct=fil_struct)
        if site is not None:
            out['site'] = site; out.update(site_info)
        return out

    def draw_z(self, n):
        """emitter heights (um) [n]: lognormal (median z_med, log-sd z_sd) clipped to [0, zmax]; with the key z_unif (the 3D
        training generator simulate/batches.TrainingBatches) that fraction of the emitters is uniform over [0, zmax] instead, so the z output of
        the head is trained over the whole height range of the TIRF data. The brightness follows from z (TIRF factor).
        A calibration with fitted heights (self.zq, height_quantiles) replaces all of this: z = its piecewise-linear inverse CDF
        at u ~ U(0, 1) (one uniform draw per emitter; z_unif does not apply), clipped to the calibration's emitter_z_range_um."""
        p = self.p
        if self.zq is not None:
            z = interp1(torch.rand(n, device=dev), *self.zq)
            return z.clamp(*self.zclip) if self.zclip else z
        z = (p['z_med'] * torch.exp(p['z_sd'] * torch.randn(n, device=dev))).clamp(0.0, self.zmax)
        fu = float(p.get('z_unif', 0.0))
        if fu > 0:
            z = torch.where(torch.rand(n, device=dev) < fu, self.zmax * torch.rand(n, device=dev), z)
        return z

    def tirf_factor(self, z):
        """brightness factor of an emitter at height z (um): the TIRF excitation exp(-(z - z_med) / tirf) for the presets' height
        draw; 1 for heights from the calibration (they are the fitted apparent heights of the measured spots, whose photon
        distribution the photon ranges already describe: a factor on them would count the height twice)"""
        if self.zq is not None:
            return torch.ones_like(z)
        return torch.exp(-(z - self.p['z_med']) / self.sim.tirf)

    def _sites(self, nb, fov, t0, x, y, fil_pts, fil_struct, margin):
        """(2026-11-10/11 evaluation protocol, opt-in via preset key site_ev > 0; never called otherwise) discrete DNA-PAINT
        docking sites with repeated binding: n_site = N_events / site_ev sites per batch (same geometry as the events:
        filaments with fil_on / fil_w / fil_resample, uniform otherwise); each event is assigned to a site active at its start
        (probability ~ per-site weight, lognormal log-sd site_wsd); per-site activity window (exponential length, mean site_L
        frames; 0 = whole movie); event position = site + N(0, site_jit nm) (true dye position, GT); z drawn per SITE.
        Returns x, y, site index [N], z_site [n_site], dict(site_x, site_y, site_z, site_fov, site_a, site_b)."""
        p = self.p; H, W, T = self.H, self.W, self.T
        g = lambda *s: torch.rand(*s, device=dev)
        N = len(fov)
        ns_f = torch.bincount(fov, minlength=nb).float() / float(p['site_ev'])
        n_s = torch.poisson(ns_f).long().clamp(min=1)
        sfov = torch.repeat_interleave(torch.arange(nb, device=dev), n_s); M = len(sfov)
        sx = -margin + (W + 2 * margin) * g(M); sy = -margin + (H + 2 * margin) * g(M)
        if fil_pts is not None and bool(fil_struct.any()):
            nfil, ns = fil_pts.shape[1], fil_pts.shape[2]
            q = torch.zeros(M, 2, device=dev); inside = torch.zeros(M, dtype=torch.bool, device=dev)
            for it in range(13 if p.get('fil_resample', False) else 1):
                fi = torch.randint(0, nfil, (M,), device=dev); s = g(M) * (ns - 1); si = s.floor().long(); fr = (s - si)[:, None]
                Q0 = fil_pts[sfov, fi, si]; Q1 = fil_pts[sfov, fi, (si + 1).clamp(max=ns - 1)]
                q2 = Q0 + (Q1 - Q0) * fr + torch.randn(M, 2, device=dev) * (p.get('fil_w', 12.0) / PX_NM)
                q = torch.where(inside[:, None], q, q2)
                inside = (q[:, 0] > -margin) & (q[:, 0] < W + margin) & (q[:, 1] > -margin) & (q[:, 1] < H + margin)
            use = fil_struct[sfov] & inside & (g(M) < p.get('fil_on', 0.85))
            sx = torch.where(use, q[:, 0], sx); sy = torch.where(use, q[:, 1], sy)
        w = torch.exp(p.get('site_wsd', 0.0) * torch.randn(M, device=dev))
        L = p.get('site_L', 0.0)
        if L > 0:
            Ls = -torch.log(g(M).clamp(min=1e-9)) * L
            sa = -Ls + (T + Ls) * g(M); sb = sa + Ls
        else:
            sa = torch.full((M,), -1e9, device=dev); sb = torch.full((M,), 1e9, device=dev)
        # per-FOV weighted site draw (cumulative weights, offset by the FOV's first site), rejection on activity at t0
        first = cumsum(n_s, 0) - n_s
        cw = torch.zeros(M, device=dev)
        for b in range(nb):
            a_, c_ = int(first[b]), int(first[b] + n_s[b])
            cw[a_:c_] = cumsum(w[a_:c_], 0) / w[a_:c_].sum()
        site = torch.full((N,), -1, dtype=torch.long, device=dev)
        t0c = t0.clamp(0, T)
        for it in range(200):
            todo = torch.nonzero(site < 0)[:, 0]
            if len(todo) == 0: break
            fb = fov[todo]; u = g(len(todo))
            # searchsorted within each FOV's block of cw (global offset trick: cw + FOV index is increasing)
            key = cw + sfov.float()
            j = torch.searchsorted(key.contiguous(), (u + fb.float()).contiguous()).clamp(max=M - 1)
            ok = (sa[j] <= t0c[todo]) & (sb[j] > t0c[todo]) & (sfov[j] == fb)
            site[todo[ok]] = j[ok]
        miss = site < 0
        if miss.any():      # no active site found: fallback strictly within each emitter's own FOV (rare)
            idx_m = torch.nonzero(miss)[:, 0]; fb_m = fov[idx_m]
            off_m = (g(len(idx_m)) * n_s[fb_m].float()).long().clamp(min=0)
            off_m = torch.minimum(off_m, (n_s[fb_m] - 1).clamp(min=0))
            site[idx_m] = (first[fb_m] + off_m).clamp(max=M - 1)
        jit = p.get('site_jit', 0.0) / PX_NM
        x = sx[site] + jit * torch.randn(N, device=dev); y = sy[site] + jit * torch.randn(N, device=dev)
        z_site = self.draw_z(M)
        return x, y, site, z_site, dict(site_x=sx, site_y=sy, site_z=z_site, site_fov=sfov, site_a=sa, site_b=sb, site_w=w)

    # ----------------------------------------------------------------------------------------------- pattern
    def _generic(self, nb, k, phi, m, rel, steps):
        """generic illumination patterns of the pass-2 training (2026-11-13 out/p2generic; ranges GENERIC), so the pass-2 networks
        accept an arbitrary measured pattern. Per FOV, with probability 1 - p_std (else the SIMCODE draw of pattern() is kept):
          pitch    common pitch log-uniform pitch (px) x per-angle factor U(1 +- pitch_ang)
          angles   orientation of angle 0 U(ang0) deg, of angle 1 U(ang1) deg with the separation in sep (rejection, 16 tries,
                   fallback ang0 + 90); the sectors keep angle 0 within 45 deg of x and angle 1 within 45 deg of y, as
                   solve/pattern.angle_index / illumination.angle_of (|kx| > |ky|) and the solver require
          k sign   random sign per angle of k (the phase is negated with it: same illumination, other quadrature convention)
          phase    every slot's phase U(0, 2 pi) (no step structure: any step size / direction / irregular steps)
          order    frame -> slot assignment, probabilities (cycle, perm, inter): cycle = the SIMCODE order rolled by U{0..5};
                   perm = random permutation of the 6 slots; inter = interleaved 0,3,1,4,2,5 rolled by U{0..5}.
                   angle = slot // 3 stays true, so every steps // 3 user (bg_ang, phase field, emitter angle factor, per-angle
                   PSF, estimate errors) remains consistent
          depth    per-angle depth U(depth), + N(0, 0.005) per slot
          rel / rel_ang  per-slot and per-angle power factors log-uniform, normalised to mean 1 over the slots"""
        G = GENERIC
        g = lambda *s: torch.rand(*s, device=dev)
        U = lambda r, *s: r[0] + (r[1] - r[0]) * g(*s)
        LU = lambda r, *s: torch.exp(math.log(r[0]) + (math.log(r[1]) - math.log(r[0])) * g(*s))
        gm = g(nb) >= self.p_std                                                               # generic FOVs
        pit = LU(G['pitch'], nb, 1) * (1 + (2 * g(nb, 2) - 1) * G['pitch_ang'])                # [nb,2]
        th0 = torch.deg2rad(U(G['ang0'], nb))
        sep = G['sep']
        c1 = torch.deg2rad(U(G['ang1'], nb, 16))
        d1 = torch.rad2deg(c1 - th0[:, None]); okc = (d1 >= sep[0]) & (d1 <= sep[1])
        th1 = torch.where(okc.any(1), c1.gather(1, okc.float().argmax(1, keepdim=True))[:, 0], th0 + math.pi / 2)
        th = torch.stack([th0, th1], 1)
        kg = torch.stack([torch.cos(th), torch.sin(th)], -1) * (2 * math.pi / pit)[..., None]   # [nb,2,2]
        kg = kg * torch.where(g(nb, 2) < 0.5, -1.0, 1.0)[..., None]
        phg = g(nb, 6) * 2 * math.pi
        mg = (U(G['depth'], nb, 2).repeat_interleave(3, 1) + torch.randn(nb, 6, device=dev) * 0.005).clamp(0, 1)
        rg = LU(G['rel'], nb, 6) * LU(G['rel_ang'], nb, 2).repeat_interleave(3, 1)
        rg = rg / rg.mean(1, keepdim=True)
        T = steps.shape[1]; ar = torch.arange(T, device=dev)
        pr = torch.tensor(G['order'], device=dev, dtype=torch.float32)
        mode = multinomial(pr / pr.sum(), nb)                            # 0 cycle, 1 perm, 2 inter
        roll = torch.randint(0, 6, (nb, 1), device=dev)
        s_cyc = (roll + ar[None]) % 6
        s_perm = torch.argsort(g(nb, 6), 1)[:, :T]
        s_int = torch.tensor([0, 3, 1, 4, 2, 5], device=dev)[(roll + ar[None]) % 6]
        stg = torch.where((mode == 0)[:, None], s_cyc, torch.where((mode == 1)[:, None], s_perm, s_int))
        w1, w2, w3 = gm[:, None], gm[:, None, None], gm[:, None]
        return (torch.where(w2, kg, k), torch.where(w1, phg, phi), torch.where(w1, mg, m), torch.where(w1, rg, rel),
                torch.where(w3, stg, steps))

    def pattern(self, nb, exact_est=False):
        p = self.p; T = self.T; H, W = self.H, self.W
        g = lambda *s: torch.rand(*s, device=dev)
        pf_cfg = p.get('pattern_frames')
        if pf_cfg is None:
            pf_rows = [[0, 1, 2], [3, 4, 5]]
        else:
            pf_rows = [[int(v) for v in row] for row in pf_cfg]
        n_ang = len(pf_rows)
        n_cyc = sum(len(row) for row in pf_rows)
        # Map each orientation/step to canonical slot index 0..n_cyc-1
        angle_of_slot = [a for a, row in enumerate(pf_rows) for _ in row]
        slot_of_frame = [0] * n_cyc
        offset = 0
        for a_idx, row in enumerate(pf_rows):
            for j_idx, fr_idx in enumerate(row):
                slot_of_frame[int(fr_idx)] = offset + j_idx
            offset += len(row)
        k0 = p['k'] if torch.is_tensor(p['k']) else torch.tensor(p['k'], device=dev)
        if k0.shape[-2] != n_ang:
            # Generate evenly spaced orientations at the mean |k| when custom n_ang != len(k0)
            km = float(k0.float().norm(dim=-1).mean())
            angs = [a * math.pi / n_ang for a in range(n_ang)]
            k0 = torch.tensor([[km * math.cos(th), km * math.sin(th)] for th in angs], device=dev, dtype=torch.float32)
        rot = (g(nb, n_ang) - 0.5) * 2 * math.radians(0.05); sc = 1 + (g(nb, n_ang) - 0.5) * 2e-3
        k = torch.stack([k0[..., 0] * torch.cos(rot) - k0[..., 1] * torch.sin(rot),
                         k0[..., 0] * torch.sin(rot) + k0[..., 1] * torch.cos(rot)], -1) * sc[..., None]   # [nb,n_ang,2]
        sp = p['spacing'] if torch.is_tensor(p['spacing']) else p['spacing'][0] + (p['spacing'][1] - p['spacing'][0]) * g(nb, n_ang, 1)
        if sp.shape[-2] != n_ang:
            sp = sp.mean(-2, keepdim=True).expand(nb, n_ang, 1)
        phi_list = []
        phi0 = g(nb, n_ang, 1) * 2 * math.pi
        for a_idx, row in enumerate(pf_rows):
            ns = len(row)
            step_sp = (2 * math.pi / ns) if ns != 3 else sp[:, a_idx:a_idx + 1, 0]
            phi_list.append(phi0[:, a_idx, :] + torch.arange(ns, device=dev) * step_sp)
        phi = torch.cat(phi_list, 1)                                                                         # [nb,n_cyc]
        if torch.is_tensor(p['depth'][0]):
            dm = torch.cat([p['depth'][min(a_idx, len(p['depth']) - 1)][:, None].expand(nb, len(row)) for a_idx, row in enumerate(pf_rows)], 1)
        else:
            dm = torch.tensor([p['depth'][min(a_idx, len(p['depth']) - 1)] for a_idx, row in enumerate(pf_rows) for _ in row], device=dev)
        m = (dm + torch.randn(nb, 1, device=dev) * p['depth_sd'] + torch.randn(nb, n_cyc, device=dev) * 0.005).clamp(0, 1)
        ar = p['angle_ratio'][0] + (p['angle_ratio'][1] - p['angle_ratio'][0]) * g(nb)
        if torch.is_tensor(p['relint']):
            idx_a = [min(a, p['relint'].shape[1] - 1) for a in angle_of_slot]
            base = p['relint'][:, idx_a]
        else:
            base = torch.tensor([p['relint'][min(a, len(p['relint']) - 1)] for a in angle_of_slot], device=dev)
        if n_ang == 2:
            ar_f = torch.cat([ar.sqrt()[:, None].expand(nb, len(pf_rows[0])), ar.rsqrt()[:, None].expand(nb, len(pf_rows[1]))], 1)
        else:
            ar_f = torch.ones(nb, n_cyc, device=dev)
        rel = base * ar_f
        rel = rel * (1 + torch.randn(nb, n_cyc, device=dev) * p['step_rel_sd'])
        rel = rel / rel.mean(1, keepdim=True)
        stride_start = max(1, n_cyc // max(n_ang, 1))
        step0 = torch.randint(0, max(n_ang, 1), (nb,), device=dev) * stride_start
        steps = (step0[:, None] + torch.arange(T, device=dev)[None]) % n_cyc
        if pf_cfg is not None:
            steps = torch.tensor(slot_of_frame, device=dev, dtype=torch.long)[steps]
        gen = self.p_std is not None
        if gen and n_cyc == 6 and n_ang == 2:
            k, phi, m, rel, steps = self._generic(nb, k, phi, m, rel, steps)
        angle = torch.tensor(angle_of_slot, device=dev, dtype=torch.long)[steps]
        kk = k[torch.arange(nb, device=dev)[:, None], angle]                                    # [nb,T,2]
        if gen:
            eps = cumsum(torch.randn(nb, T, device=dev), 1) * (0.25 / PX_NM) * kk.norm(dim=-1)
        else:
            eps = cumsum(torch.randn(nb, T, device=dev), 1) * (0.25 / PX_NM * 2 * math.pi / 2.07)
        ph = phi.gather(1, steps) + eps; mm = m.gather(1, steps); rr = rel.gather(1, steps)
        patt = torch.stack([kk[..., 0], kk[..., 1], ph, mm, rr], -1)                             # [nb,T,5]
        # estimate errors
        pe = patt.clone()
        e_ang = torch.zeros(nb, n_ang, device=dev); ramp = torch.zeros(nb, n_ang, 2, device=dev)
        if not exact_est:
            e_ang = torch.randn(nb, n_ang, device=dev) * 0.06
            pe[..., 2] = ph + e_ang.gather(1, angle) + torch.randn(nb, T, device=dev) * 0.01 - eps + eps.mean(1, keepdim=True)
            pe[..., 3] = (mm + torch.randn(nb, 1, device=dev) * 0.02).clamp(0, 1)
            pe[..., 4] = rr * (1 + torch.randn(nb, T, device=dev) * 0.02)
            ramp = (g(nb, n_ang, 2) - 0.5) * 2 * 0.08 / (H / 2)
            gr = ramp[torch.arange(nb, device=dev)[:, None], angle]
            cx, cy = (W - 1) / 2, (H - 1) / 2
            pe[..., 0] = kk[..., 0] + gr[..., 0]; pe[..., 1] = kk[..., 1] + gr[..., 1]
            pe[..., 2] = pe[..., 2] + gr[..., 0] * cx + gr[..., 1] * cy
        shift = torch.linalg.lstsq(k, e_ang[..., None]).solution[..., 0] if n_ang != 2 else torch.linalg.solve(k, e_ang[..., None])[..., 0]
        return dict(patt=patt, patt_est=pe, steps=steps, angle=angle, k=k, shift_est=shift)

    # ----------------------------------------------------------------------------------------------- background
    def _env_raw(self, x, y):
        p = self.p
        dx, dy = x - p['env_x0'], y - p['env_y0']
        c, s_ = math.cos(p['env_th']), math.sin(p['env_th'])
        u = c * dx + s_ * dy; v = -s_ * dx + c * dy
        return torch.exp(-0.5 * (u ** 2 / p['env_s1'] ** 2 + v ** 2 / p['env_s2'] ** 2))

    def _env_grid(self):
        g = torch.arange(5, 115, device=dev, dtype=torch.float32) + 0.5
        gy, gx = torch.meshgrid(g, g, indexing='ij')
        return self._env_raw(gx, gy)

    def envelope(self, x, y):
        """(critic 37 #2, opt-in) illumination envelope factor at emitter positions (geometric mean 1 over the 5-115 crop);
        None when the env_* keys are absent"""
        if 'env_s1' not in self.p: return None
        return self._env_raw(x, y) / torch.exp(torch.log(self._env_grid()).mean())

    def background(self, nb, steps, bg=None, bg_sd=None, fluct=None, mode='struct', bg_hp=None):
        """mode 'flat' | 'struct' | 'fluct', or a per-FOV tensor [nb] of codes 0 / 1 / 2 (the same three modes; 'wide' preset)"""
        p = self.p; H, W, T = self.H, self.W, steps.shape[1]
        codes = mode if torch.is_tensor(mode) else None
        if codes is not None: mode = 'mixed'
        b0 = torch.as_tensor(p['bg'] if bg is None else bg, device=dev, dtype=torch.float32).expand(nb).reshape(nb, 1, 1)
        sd = p['bg_sd'] if bg_sd is None else bg_sd
        if torch.is_tensor(sd): sd = sd.reshape(nb, 1, 1)
        fl = p['fluct'] if fluct is None else fluct
        if mode == 'flat':
            st = b0.expand(nb, H, W)
        else:
            # static structure: large-scale field (sigma 8 px, sd bg_sd) + PSF-scale fine field (sigma 2.5 px) scaled to the
            # measured high-pass sd (bgstats spatial_std_hp 0.28 / 0.54 ph, an upper bound: the temporal median keeps some
            # emitter light) -- critic review 26 #1: the old 0.6-weight fine field put ~2 ph/px of PSF-like structure in
            hp = p.get('bg_hp', 0.0) if bg_hp is None else bg_hp
            if torch.is_tensor(hp): hp = hp.reshape(nb, 1, 1)
            st = (b0 + sd * smooth_field(nb, H, W, 8.0) + hp * smooth_field(nb, H, W, 2.5)).clamp(min=0.3) * torch.ones(1, H, W, device=dev)
            if 'env_s1' in p and p.get('env_bg', 0.0) > 0:   # (critic 37 #2, opt-in) bg fraction following the envelope
                yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32) + 0.5, torch.arange(W, device=dev, dtype=torch.float32) + 0.5, indexing='ij')
                En = self._env_raw(xx, yy) / self._env_grid().mean()
                st = st * (1 - p['env_bg'] + p['env_bg'] * En)
            if codes is not None:
                st = torch.where((codes == 0)[:, None, None], b0.expand(nb, H, W), st)
        if torch.is_tensor(p['bg_ang']):      # per-FOV per-angle factors [nb, 2] ('wide' preset)
            af = p['bg_ang'].gather(1, steps // 3) * (1 + 0.01 * torch.randn(nb, T, device=dev))
        else:
            af = torch.tensor(p['bg_ang'], device=dev)[steps // 3] * (1 + 0.01 * torch.randn(nb, T, device=dev))
        stat = st[:, None] * af[..., None, None]
        if mode in ('flat', 'struct'):
            return stat, stat
        fl = torch.as_tensor(fl, device=dev, dtype=torch.float32).expand(nb).reshape(nb, 1, 1, 1)
        if codes is not None:
            fl = fl * (codes == 2).float().reshape(nb, 1, 1, 1)
        gl = torch.zeros(nb, T, device=dev); F = torch.zeros(nb, T, H, W, device=dev)
        a1, a2 = 0.4, 0.5
        gl[:, 0] = torch.randn(nb, device=dev); F[:, 0] = smooth_field(nb, H, W, 4.3)
        for t in range(1, T):
            gl[:, t] = a1 * gl[:, t - 1] + math.sqrt(1 - a1 ** 2) * torch.randn(nb, device=dev)
            F[:, t] = a2 * F[:, t - 1] + math.sqrt(1 - a2 ** 2) * smooth_field(nb, H, W, 4.3)
        bt = stat * (1 + 0.027 * fl * gl[..., None, None]) + 1.8 * fl * F
        return bt.clamp(min=0.3), stat

    # ----------------------------------------------------------------------------------------------- render
    def _get_packed_bank(self):
        """Lazily pack self.psfs into a single IndexedSplines bank for zero-loop, zero-sync GPU rendering."""
        bank = getattr(self, '_packed_bank', False)
        if bank is not False:
            return bank
        try:
            from torch_psf.spline import IndexedSplines, SplinePSF
            ang = isinstance(self.psfs[0], tuple)
            flat = [m for p in self.psfs for m in (p if ang else (p,))]
            if flat and all(isinstance(m, SplinePSF) for m in flat):
                bank = (IndexedSplines(flat, axis='psf'), ang)
            else:
                bank = None
        except Exception as e:
            bank = None
            global _BANK_WARNED
            if not _BANK_WARNED:      # once per process: the fallback is the slower per-PSF render loop of scene()
                _BANK_WARNED = True
                print(f'AcquisitionSim: the packed spline bank could not be built ({type(e).__name__}: {e}); '
                      f'rendering with the slower per-PSF path', flush=True)
        self._packed_bank = bank
        return bank

    def _packed_eval(self, pos, member):
        """the packed bank's PSF stamps of positions pos [..., 3] for bank members member (broadcast) = bank.evaluate(pos, member),
        bit for bit; with fast_spline (default True) through simulate.spline_eval (strided knot-window gather, ~1.5x faster on
        the S = 4 TIRF banks), the member -> knot-volume map and the default-response volumes built once and cached."""
        bank, _ = self._packed_bank
        if not getattr(self, 'fast_spline', True):
            return bank.evaluate(pos, member)
        fe = getattr(self, '_fast_eval', None)
        if fe is None:
            from .spline_eval import supported
            spl = bank.spline
            if not supported(spl):
                fe = False
            elif all(m.spline_index.numel() == 1 for m in bank.members):
                fe = (spl, spl.knots.contiguous(), bank.starts + torch.stack([m.spline_index.reshape(()) for m in bank.members]))
            else:          # = IndexedSplines.evaluate's bank of default-response volumes (constant: built once)
                vol = torch.stack([m.default_volume(spl.knots[sl]) for m, sl in zip(bank.members, bank.slices)]).contiguous()
                fe = (spl, vol, torch.arange(len(bank.members), device=spl.knots.device))
            self._fast_eval = fe
        if fe is False:
            return bank.evaluate(pos, member)
        from .spline_eval import evaluate_values
        spl, K, mp = fe
        return evaluate_values(spl, pos, mp[member], K)

    @staticmethod
    def _add_stamps(img, cx, cy, fov, phot, steps, psf, psf1=None, fast_scatter=False):
        """Add overlapping emitter stamps to their camera frames on GPU."""
        if len(cx) == 0:
            return
        _, frames, height, width = img.shape
        side = psf.shape[-1]
        offsets = torch.arange(side, device=img.device)
        footprint = (offsets[:, None] * width + offsets).flatten()
        stamp_origin = (fov * frames * height + cy) * width + cx
        frame_offset = torch.arange(frames, device=img.device) * height * width
        emitters_per_chunk = max(1, (2 ** 23) // (frames * side * side))
        use_i64 = (not fast_scatter) and img.is_cuda and not torch.are_deterministic_algorithms_enabled()
        scale = float(1 << 20)
        acc = torch.zeros(img.numel(), device=img.device, dtype=torch.int64) if use_i64 else None
        for start in range(0, len(cx), emitters_per_chunk):
            chunk = slice(start, start + emitters_per_chunk)
            origin = stamp_origin[chunk, None] + frame_offset
            indices = origin[:, :, None] + footprint
            stamps = psf[chunk].flatten(1)[:, None, :]
            if psf1 is not None:
                first_axis = (steps[fov[chunk]] // 3 == 0)[:, :, None]
                stamps = torch.where(first_axis, stamps, psf1[chunk].flatten(1)[:, None, :])
            values = phot[chunk, :, None] * stamps
            idx, val = indices.flatten(), values.flatten()
            if use_i64:
                # Integer addition is associative/commutative: bit-exact deterministic without sorting or CPU-GPU sync.
                acc.index_add_(0, idx, torch.round(val * scale).to(torch.int64))
            else:
                img.view(-1).index_add_(0, idx, val)
        if use_i64:
            img.view(-1).add_(acc.float(), alpha=1.0 / scale)

    def scene(self, nb, em=None, bgmode='fluct', exact_est=False, emitter_var=True, cam_err=None, psf_var=None, **kw):
        cam_err = emitter_var if cam_err is None else cam_err
        psf_var = emitter_var if psf_var is None else psf_var
        H, W, T = self.H, self.W, self.T
        p = self.p
        bgkw = {k_: kw.pop(k_) for k_ in ('bg', 'bg_sd', 'fluct', 'bg_hp') if k_ in kw}
        em = self.emitters(nb, **kw) if em is None else em
        fov, x, y, z, bright, t0, t1 = (em[k_] for k_ in ('fov', 'x', 'y', 'z', 'bright', 't0', 't1')); N = len(fov)
        fr = torch.arange(T, device=dev, dtype=torch.float32)
        onf = (torch.minimum(t1[:, None], fr[None] + 1) - torch.maximum(t0[:, None], fr[None])).clamp(0, 1)
        P = self.pattern(nb, exact_est)
        patt, steps = P['patt'], P['steps']
        pt_e = patt[fov]
        il = pt_e[..., 4] * (1 + pt_e[..., 3] * torch.cos(pt_e[..., 0] * x[:, None] + pt_e[..., 1] * y[:, None] - pt_e[..., 2]))
        mult = torch.ones(N, T, device=dev)
        if emitter_var and N:
            ang = (steps // 3)[fov]
            asd = p['ang_sd'][fov][:, None] if torch.is_tensor(p['ang_sd']) else p['ang_sd']      # per FOV ('wide' preset) or scalar
            ea = torch.exp(asd * torch.randn(N, 2, device=dev)); ea = ea / ea.mean(1, keepdim=True)
            es = 1 + p['step_sd'] * torch.randn(N, 6, device=dev)
            mult = ea.gather(1, ang) * es.gather(1, steps[fov]) * (1 + p['frame_sd'] * torch.randn(N, T, device=dev))
            mult = mult.clamp(min=0.2)
        phot = bright[:, None] * il * onf * mult
        yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
        mk = lambda q: q[..., 4, None, None] * (1 + q[..., 3, None, None] * torch.cos(q[..., 0, None, None] * xx + q[..., 1, None, None] * yy - q[..., 2, None, None]))

        # Optional render_slice (e.g. centre 6-frame window of 18-frame blinking context): only render active emitters & needed frames!
        fr_sl = self.render_slice
        steps_r = steps[:, fr_sl] if fr_sl is not None else steps
        phot_r = phot[:, fr_sl] if fr_sl is not None else phot
        onf_r = onf[:, fr_sl] if fr_sl is not None else onf
        T_r = steps_r.shape[1]

        sim = self.sim; R = sim.R; hr = R // 2; margin = 6
        img = torch.zeros(nb, T_r, H + 2 * (margin + hr) + 2, W + 2 * (margin + hr) + 2, device=dev)
        xr_, yr_ = x, y
        psf_sum_out = torch.zeros(N, T_r, device=dev) if self.record_psf_sum else None
        rec = bool(getattr(self, 'record_psf', False))
        psf_img_out = torch.zeros(N, sim.R, sim.R, device=dev) if rec else None
        psf_img1_out = torch.zeros(N, sim.R, sim.R, device=dev) if rec else None
        if N > 0:
            act_idx = torch.nonzero(onf_r.sum(1) > 0)[:, 0] if fr_sl is not None else None
            if act_idx is not None:
                xa, ya, za, fova, phota = xr_[act_idx], yr_[act_idx], z[act_idx], fov[act_idx], phot_r[act_idx]
            else:
                xa, ya, za, fova, phota = xr_, yr_, z, fov, phot_r
            Na = len(xa)
            if Na > 0:
                grp = torch.randint(0, len(self.psfs) if psf_var else 1, (Na,), device=dev)
                ang = isinstance(self.psfs[0], tuple)
                packed = self._get_packed_bank()
                if packed is not None:
                    bank, is_ang = packed
                    pos = torch.stack([xa - torch.round(xa), ya - torch.round(ya), za.clamp(sim.zmin, sim.zmax)], 1)
                    with torch.no_grad():
                        if is_ang:
                            idx_ab = torch.stack([2 * grp, 2 * grp + 1], 1)
                            out_p = self._packed_eval(pos[:, None, :], idx_ab)
                            psf, psf1 = out_p[:, 0], out_p[:, 1]
                        else:
                            psf = self._packed_eval(pos, grp)
                            psf1 = None
                else:
                    psf = torch.zeros(Na, R, R, device=dev)
                    psf1 = torch.zeros(Na, R, R, device=dev) if ang else None
                    for gi, pm in enumerate(self.psfs):
                        m_ = grp == gi
                        if m_.any():
                            psf[m_] = sim.render_psf(xa[m_], ya[m_], za[m_], pm[0] if ang else pm)
                            if ang: psf1[m_] = sim.render_psf(xa[m_], ya[m_], za[m_], pm[1])
                hmax = p.get('halo', 0.0) if emitter_var else 0.0
                if hmax > 0:
                    o_ = torch.arange(R, device=dev, dtype=torch.float32) - R // 2
                    fx_, fy_ = xa - torch.round(xa), ya - torch.round(ya)
                    gb = torch.exp(-0.5 * (((o_[None, None, :] - fx_[:, None, None]) ** 2 + (o_[None, :, None] - fy_[:, None, None]) ** 2) / 16.0))
                    gb = gb / gb.sum((1, 2), keepdim=True) * psf.sum((1, 2), keepdim=True)
                    hh = hmax * torch.rand(Na, 1, 1, device=dev)
                    psf = (1 - hh) * psf + hh * gb
                    if ang: psf1 = (1 - hh) * psf1 + hh * gb
                if rec:
                    ia = act_idx if act_idx is not None else slice(None)
                    psf_img_out[ia] = psf; psf_img1_out[ia] = psf1 if ang else psf
                if self.record_psf_sum:
                    ps_a = psf.sum((1, 2))[:, None].expand(Na, T_r)
                    if ang:
                        ps_a = torch.where(((steps_r // 3)[fova] == 0), ps_a, psf1.sum((1, 2))[:, None])
                    if act_idx is not None:
                        psf_sum_out[act_idx] = ps_a
                    else:
                        psf_sum_out = ps_a.contiguous()
                cx = torch.round(xa).long() + margin + 1; cy = torch.round(ya).long() + margin + 1
                self._add_stamps(img, cx, cy, fova, phota, steps_r, psf, psf1 if ang else None,
                                 fast_scatter=bool(self.fast_scatter))
        off = margin + hr + 1
        img = img[:, :, off:off + H, off:off + W]
        em_img = img if getattr(self, 'record_em', False) else None
        bgt, bst = self.background(nb, steps_r, mode=bgmode, **bgkw)
        mu = img + bgt
        Hm, Wm = self.rn_map.shape
        oy_ = torch.randint(0, Hm - H + 1, (nb,)).tolist(); ox_ = torch.randint(0, Wm - W + 1, (nb,)).tolist()
        rn = torch.stack([self.rn_map[y0:y0 + H, x0:x0 + W] for y0, x0 in zip(oy_, ox_)])
        flip = torch.rand(nb, device=dev) < 0.5
        rn = torch.where(flip[:, None, None], rn.flip(-1), rn)[:, None]
        e = torch.poisson(mu) + torch.randn_like(mu) * rn
        gain = sim.gain
        adu = torch.round(e / gain + sim.offset).clamp(0, 65535)
        if cam_err:   # residual offset error (static per pixel) and gain error of the conversion
            adu = adu - 0.3 * torch.randn(nb, 1, H, W, device=dev)
            gain = gain * (1 + 0.01 * torch.randn(nb, 1, 1, 1, device=dev))
        frames = (adu - sim.offset) * gain
        gt = dict(fov=fov, x=x, y=y, z=z, bright=bright, t0=t0, t1=t1, onf=onf, phot=phot)
        if self.record_psf_sum:
            gt['psf_sum'] = psf_sum_out.contiguous()
        if rec:
            gt['psf_img'], gt['psf_img1'] = psf_img_out, psf_img1_out
        out = dict(frames=frames, illum=mk(patt[:, fr_sl] if fr_sl is not None else patt),
                   illum_est=mk(P['patt_est'][:, fr_sl] if fr_sl is not None else P['patt_est']),
                   patt=patt, patt_est=P['patt_est'], shift_est=P['shift_est'],
                   rn=rn, bg=bgt, bg_static=bst, steps=steps, gt=gt, nb=nb)
        if fr_sl is not None:
            out['render_slice'] = fr_sl
        if em_img is not None:          # record_em (opt-in, no extra draws): noiseless light of ALL emitters [nb, T_r, H, W] (e-), mu = em + bg
            out['em'] = em_img
        return out
