"""
Training / test simulator of the plain-SMLM mode (no illumination pattern; constant excitation): windows of T frames
(3: the frame t and its two neighbours) of nb fields of view, H x W px.

  emitters   blinking (dSTORM): Poisson on-events per FOV with continuous on-intervals [t0, t1) (exponential duration,
             mean on-time tau frames), the exact per-frame on-fraction; a fraction p_reblink of the events blinks on again
             at the same position after an exponential gap (mean gap_mean frames), so the context frames hold the same
             emitter, a gap, or a different emitter at the same place; close pairs (pair_frac, 0.3 .. 3 px, own timing);
             positions uniform or on smooth random filaments (microtubule-like; a share struct_frac of the FOVs);
             z uniform over zr (um, the PSF's z: nominal stage position relative to the bead focus for the astigmatic
             PSFs of simcode/plain/psf.py)
  photons    per-FOV median log-uniform phot (photoelectrons per full frame), per-emitter log-normal (sd phot_sd), per-frame
             jitter frame_sd
  PSF        a bank of measured spline PSFs (simcode.psf.calib_psf of plain psf.zip files; per-emitter draw with the bank
             weights) and a per-emitter extra Gaussian blur, sigma in blur_px (PSF-mismatch jitter)
  background per-FOV level log-uniform bg (e-/px/frame), smooth spatial structure (bg_sd relative, two scales), per-frame
             global AR(1) fluctuation (bg_fluct relative)
  camera     EMCCD (excess noise): n ~ Poisson(mu) photoelectrons -> EM register Gamma(n, adu_per_e) ADU -> read noise
             N(0, rn_adu) -> + offset, ADU rounding; per-FOV gain error (gain_err relative) and offset error (off_err ADU);
             the frames are converted back to photoelectrons with the nominal gain / offset (as the real movie)
Ground truth gt: fov, x, y (px, pixel-centre convention), z (um), bright, t0, t1, onf [N,T], phot [N,T] (actual photons).
API: PlainSim(psfs, weights, H, W, T, **ranges).scene(nb, **overrides) -> dict(frames [nb,T,H,W] e-, bg [nb,T,H,W], gt, nb, rn)
"""
from simcode.util.repeatable import cumsum, multinomial
import math
import torch
import torch.nn.functional as F
from simcode import psf as spsf

dev = 'cuda'
# defaults of the plain-SMLM training ranges (the Tubulin-A647-3D challenge movie: 110 detections / frame on 324 x 271 px,
# photons 725 / 2482 / 6942 at 5 / 50 / 95 %, bg 10 / 23 / 56 e-/px, z -0.65 .. +0.35 um; out/plain_smlm/DESIGN.md)
RANGES = dict(dens=(3e-4, 1.5e-2), tau=(0.7, 5.0), p_reblink=0.15, gap_mean=1.5, pair_frac=0.1, pair_sep=(0.3, 3.0),
              struct_frac=0.5, fil_density=0.22, fil_w_nm=12.0, zr=(-0.75, 0.75), phot=(400.0, 6000.0), phot_sd=0.5,
              phot_clip=(60.0, 60000.0), frame_sd=0.1, bg=(6.0, 80.0), bg_sd=0.25, bg_hp=0.04, bg_fluct=0.03,
              blur_px=(0.0, 0.3), adu_per_e=17.0, offset=400.0, rn_adu=4.5, gain_err=0.04, off_err=1.5, pixel_nm=117.6)
BLUR_LEVELS = 4                     # the blur jitter is applied in this many discrete levels over blur_px


from simcode.psf import blur as _blur
from simcode.simulate.common import lu as _lu, smooth_field as _smooth_field


def lu(r, *n):
    lo, hi = r
    return _lu(lo, hi, *n, device=dev)


def uni(r, *n):
    return r[0] + (r[1] - r[0]) * torch.rand(*n, device=dev)


def smooth_field(n, H, W, sig):
    return _smooth_field(n, H, W, sig, device=dev)


def gauss_blur(img, s):
    """[N,R,R] blurred by a Gaussian of s px (s > 0), sum kept"""
    x = _blur(img, s, padding='replicate', truncate=3.0, ceil=True)
    return x * (img.sum((1, 2), keepdim=True) / x.sum((1, 2), keepdim=True).clamp(min=1e-12))


class PlainSim:
    def __init__(self, psfs, weights=None, H=64, W=64, T=3, roi=23, **ranges):
        unknown = set(ranges) - set(RANGES)
        if unknown: raise ValueError(f'unknown PlainSim ranges {sorted(unknown)}')
        self.p = dict(RANGES, **ranges)
        self.H, self.W, self.T, self.R = H, W, T, roi
        self.paths = list(psfs) if isinstance(psfs, (list, tuple)) else [psfs]
        self.bank = [spsf.calib_psf(p, roi, device=dev, z_range=tuple(self.p['zr'])) for p in self.paths]
        w = torch.tensor(weights if weights is not None else [1.0] * len(self.bank), dtype=torch.float32)
        self.w = (w / w.sum()).to(dev)
        self.psf = self.bank[0]

    def z_px(self, z_um):
        """z in px of the lateral pixel (the networks' z unit), from um"""
        return z_um * 1000.0 / self.p['pixel_nm']

    # ------------------------------------------------------------------------------------------------ emitters
    def _filament_xy(self, nb, fov, margin):
        p = self.p; H, W = self.H, self.W
        L = 256.0; ns = 128
        nfil = max(1, int(round(p['fil_density'] * (W + 2 * margin) * (H + 2 * margin) / L)))
        p0 = torch.stack([-margin + (W + 2 * margin) * torch.rand(nb, nfil, device=dev),
                          -margin + (H + 2 * margin) * torch.rand(nb, nfil, device=dev)], -1)
        th0 = torch.rand(nb, nfil, device=dev) * 2 * math.pi
        dth = cumsum(torch.randn(nb, nfil, ns, device=dev) * 0.12, -1) + th0[..., None]
        d = torch.stack([torch.cos(dth), torch.sin(dth)], -1) * (L / ns)
        pts = p0[..., None, :] + cumsum(d, -2) - L / 2 * torch.stack([torch.cos(th0), torch.sin(th0)], -1)[..., None, :]
        N = len(fov)
        fi = torch.randint(0, nfil, (N,), device=dev); s = torch.rand(N, device=dev) * (ns - 1)
        si = s.floor().long(); fr = (s - si)[:, None]
        P0 = pts[fov, fi, si]; P1 = pts[fov, fi, (si + 1).clamp(max=ns - 1)]
        return P0 + (P1 - P0) * fr + torch.randn(N, 2, device=dev) * (p['fil_w_nm'] / p['pixel_nm'])

    def emitters(self, nb, dens=None, tau=None, phot=None, margin=6):
        p = self.p; H, W, T = self.H, self.W, self.T
        d = lu(p['dens'], nb) if dens is None else torch.as_tensor(dens, device=dev, dtype=torch.float32).expand(nb).clone()
        ta = lu(p['tau'], nb) if tau is None else torch.as_tensor(tau, device=dev, dtype=torch.float32).expand(nb).clone()
        Bm = lu(p['phot'], nb) if phot is None else torch.as_tensor(phot, device=dev, dtype=torch.float32).expand(nb).clone()
        area = (H + 2 * margin) * (W + 2 * margin)
        t_lo = -6 * ta
        n_ev = torch.poisson(d * area * (T - t_lo) / ta).long()
        fov = torch.repeat_interleave(torch.arange(nb, device=dev), n_ev); N = len(fov)
        t0 = t_lo[fov] + (T - t_lo[fov]) * torch.rand(N, device=dev)
        t1 = t0 - torch.log(torch.rand(N, device=dev).clamp(min=1e-9)) * ta[fov]
        x = -margin + (W + 2 * margin) * torch.rand(N, device=dev); y = -margin + (H + 2 * margin) * torch.rand(N, device=dev)
        st = torch.rand(nb, device=dev) < p['struct_frac']
        if st.any() and N:
            q = self._filament_xy(nb, fov, margin)
            use = st[fov] & (q[:, 0] > -margin) & (q[:, 0] < W + margin) & (q[:, 1] > -margin) & (q[:, 1] < H + margin) \
                  & (torch.rand(N, device=dev) < 0.85)
            x = torch.where(use, q[:, 0], x); y = torch.where(use, q[:, 1], y)
        z = uni(p['zr'], N)
        br = (Bm[fov] * torch.exp(p['phot_sd'] * torch.randn(N, device=dev))).clamp(*p['phot_clip'])
        # re-blinks: a second on-interval of the same emitter after a gap
        rb = torch.nonzero(torch.rand(N, device=dev) < p['p_reblink'])[:, 0]
        if len(rb):
            g0 = t1[rb] - torch.log(torch.rand(len(rb), device=dev).clamp(min=1e-9)) * p['gap_mean']
            g1 = g0 - torch.log(torch.rand(len(rb), device=dev).clamp(min=1e-9)) * ta[fov[rb]]
            fov = torch.cat([fov, fov[rb]]); x = torch.cat([x, x[rb]]); y = torch.cat([y, y[rb]]); z = torch.cat([z, z[rb]])
            br = torch.cat([br, br[rb]]); t0 = torch.cat([t0, g0]); t1 = torch.cat([t1, g1])
        # close pairs with their own timing
        N = len(fov)
        pi = torch.nonzero(torch.rand(N, device=dev) < p['pair_frac'])[:, 0]; M = len(pi)
        if M:
            sep = uni(p['pair_sep'], M); th = torch.rand(M, device=dev) * 2 * math.pi
            tp = ta[fov[pi]]
            pt0 = -tp + (T + tp) * torch.rand(M, device=dev); pt1 = pt0 + 0.3 - torch.log(torch.rand(M, device=dev).clamp(min=1e-9)) * tp
            fov = torch.cat([fov, fov[pi]]); t0 = torch.cat([t0, pt0]); t1 = torch.cat([t1, pt1])
            x = torch.cat([x, x[pi] + sep * torch.cos(th)]); y = torch.cat([y, y[pi] + sep * torch.sin(th)])
            z = torch.cat([z, uni(p['zr'], M)])
            br = torch.cat([br, (Bm[fov[-M:]] * torch.exp(p['phot_sd'] * torch.randn(M, device=dev))).clamp(*p['phot_clip'])])
        keep = (t1 > 0) & (t0 < T) & (x > -margin) & (x < W + margin) & (y > -margin) & (y < H + margin)
        return dict(fov=fov[keep], x=x[keep], y=y[keep], z=z[keep], bright=br[keep], t0=t0[keep], t1=t1[keep])

    # ------------------------------------------------------------------------------------------------ render
    def render(self, nb, em, margin=6):
        """noise-free emitter images [nb,T,H,W] and the per-frame photons [N,T]"""
        p = self.p; H, W, T, R = self.H, self.W, self.T, self.R
        fov, x, y, z = em['fov'], em['x'], em['y'], em['z']; N = len(fov)
        fr = torch.arange(T, device=dev, dtype=torch.float32)
        onf = (torch.minimum(em['t1'][:, None], fr[None] + 1) - torch.maximum(em['t0'][:, None], fr[None])).clamp(0, 1)
        phot = em['bright'][:, None] * onf * (1 + p['frame_sd'] * torch.randn(N, T, device=dev)).clamp(min=0.3)
        hr = R // 2
        img = torch.zeros(nb, T, H + 2 * (margin + hr) + 2, W + 2 * (margin + hr) + 2, device=dev)
        if N:
            pos = torch.stack([x - torch.round(x), y - torch.round(y), z], 1)
            grp = multinomial(self.w, N) if len(self.bank) > 1 else torch.zeros(N, dtype=torch.long, device=dev)
            psf = torch.zeros(N, R, R, device=dev)
            with torch.no_grad():
                for gi, pm in enumerate(self.bank):
                    m = grp == gi
                    if m.any(): psf[m] = pm.render(pos[m])
            b0, b1 = p['blur_px']
            if b1 > 0:
                lvl = torch.randint(0, BLUR_LEVELS, (N,), device=dev)
                for li in range(BLUR_LEVELS):
                    s = b0 + (b1 - b0) * li / (BLUR_LEVELS - 1)
                    m = lvl == li
                    if s > 0 and m.any(): psf[m] = gauss_blur(psf[m], s)
            cx = torch.round(x).long() + margin + 1; cy = torch.round(y).long() + margin + 1
            oy, ox = torch.meshgrid(torch.arange(R, device=dev), torch.arange(R, device=dev), indexing='ij')
            iy = (cy[:, None, None] + oy).reshape(N, -1); ix = (cx[:, None, None] + ox).reshape(N, -1)
            Hp, Wp = img.shape[-2:]
            lin = fov[:, None, None] * T * Hp * Wp + torch.arange(T, device=dev)[None, :, None] * Hp * Wp + (iy * Wp + ix)[:, None, :]
            img.view(-1).index_add_(0, lin.reshape(-1), (phot[:, :, None] * psf.reshape(N, 1, -1)).reshape(-1))
        off = margin + hr + 1
        return img[:, :, off:off + H, off:off + W], onf, phot

    def background(self, nb, bg=None):
        p = self.p; H, W, T = self.H, self.W, self.T
        b0 = (lu(p['bg'], nb) if bg is None else torch.as_tensor(bg, device=dev, dtype=torch.float32).expand(nb)).reshape(nb, 1, 1)
        st = (b0 * (1 + p['bg_sd'] * smooth_field(nb, H, W, 8.0) + p['bg_hp'] * smooth_field(nb, H, W, 2.5))).clamp(min=0.3 * b0)
        a = 0.5; gl = torch.zeros(nb, T, device=dev); gl[:, 0] = torch.randn(nb, device=dev)
        for t in range(1, T): gl[:, t] = a * gl[:, t - 1] + math.sqrt(1 - a * a) * torch.randn(nb, device=dev)
        return st[:, None] * (1 + p['bg_fluct'] * gl)[..., None, None]

    def camera(self, mu):
        """EMCCD chain (module doc) -> frames in photoelectrons (nominal conversion)"""
        p = self.p; nb = mu.shape[0]
        G = p['adu_per_e'] * (1 + p['gain_err'] * torch.randn(nb, 1, 1, 1, device=dev))
        n = torch.poisson(mu.clamp(min=0))          # (Catmull-Rom pixel tables can ring slightly below 0)
        amp = torch.where(n > 0, torch._standard_gamma(n.clamp(min=1e-3)), torch.zeros_like(n)) * G
        adu = torch.round(amp + p['rn_adu'] * torch.randn_like(mu) + p['offset']
                          + p['off_err'] * torch.randn(nb, 1, 1, 1, device=dev)).clamp(0, 65535)
        return (adu - p['offset']) / p['adu_per_e']

    def scene(self, nb, em=None, bg=None, **kw):
        em = self.emitters(nb, **kw) if em is None else em
        img, onf, phot = self.render(nb, em)
        b = self.background(nb, bg)
        frames = self.camera(img + b)
        gt = dict(em, onf=onf, phot=phot)
        return dict(frames=frames, bg=b, gt=gt, nb=nb, rn=torch.full((1, 1, 1, 1), self.p['rn_adu'] / self.p['adu_per_e'], device=dev))


def make_sim(c, size, halo=0):
    """the PlainSim of a plain config c (simcode/plain/config.py) for a size x size supervised square with a halo of context"""
    from simcode.plain import config as pconf
    if size < 1 or halo < 0:
        raise ValueError("size must be positive and halo nonnegative")
    size += 2 * halo
    return PlainSim(c['psf'], c['psf_weights'], size, size, c['window'], **pconf.sim_kw(c))


PLAIN_EDGES = [0, 100, 200, 500, 1000, 2000, 5000, float('inf')]


def plain_packet(path, threshold):
    """Validate and unpack a 3-frame plain-SMLM training packet (dict or .npz path)."""
    import numpy as np
    if isinstance(path, dict):
        return _unpack_plain_packet(path, 'plain packet', threshold)
    with np.load(path, allow_pickle=False) as p:
        return _unpack_plain_packet(p, path, threshold)


def _unpack_plain_packet(p, path, threshold):
    import numpy as np
    from types import SimpleNamespace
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
    counts = np.stack([np.histogram(phot[m], PLAIN_EDGES)[0] for m in
                       (labelled, matched, inside & (phot >= threshold))])
    if not np.array_equal(matched, labelled):
        raise ValueError(f'{path}: label IDs differ {np.flatnonzero(matched != labelled)[:20].tolist()}, '
                         f'threshold {threshold}, min_phot {float(p["min_phot"])}; '
                         f'bins {PLAIN_EDGES[:-1]}, counts {counts[0].tolist()} vs {counts[1].tolist()}')
    ids = np.flatnonzero(eligible)
    targets = np.stack((phot[ids], x[ids] - halo, y[ids] - halo, p['gt_z'][ids] * 1000), axis=1)
    return SimpleNamespace(frames=frames, bg=bg[:, 1, halo:h - halo, halo:w - halo],
                           ids=emitter_ids[ids], fov=fov[ids], targets=targets, labels=emitter_ids[labelled],
                           photons=phot[labelled], halo=halo, size=h - 2 * halo, counts=counts)


class PlainSMLMStream:
    """Live plain-SMLM (non-SIM) training scene stream from a stored plain config."""
    def __init__(self, args_json, seed, batch=None, size=None, halo=None, bg=None):
        import json
        from pathlib import Path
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
        import json
        import numpy as np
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
        if seed is not None:
            torch.manual_seed(seed)
        for _ in range(n):
            with torch.no_grad():
                q = self._scene_packet(self.sim.scene(self.batch))
            yield q
