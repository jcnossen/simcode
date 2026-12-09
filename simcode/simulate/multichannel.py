"""MultiChannelAcquisitionSim: experiment-matched full-scene simulator of a multi-channel acquisition (the 4Pi-SIMFLUX
set-up: 4 interference channels; the analogue of simcode/simulate/acquisition.py for one channel), for the training of
the 4Pi detector and the simulated 4Pi movies.

A batch = B scenes of H x W px (ch0 grid), T frames (patterns=True: T = 6 = 2 angles x 3 steps; patterns=False, plain
4Pi: any T, one 4Pi phase for all frames, e.g. T = 1), C channels (C = the channels of the PSF table, 4 for the 4Pi LUT).
Each channel is rendered in its OWN crop coordinates through the registration map of the scene's cell (a CellSpec: map
json (a PolyMap: simcode/channels/registration.py) with its crop size, the field the scene origin is drawn in, the
background level per channel, the SIM wave vectors; the 4Pi-SIMFLUX cells MT / NPC: fourpi_sf_cells(work)), so
the front end's code path (registered sum by bilinear warp for the detector; unwarped channel patches at mapped
positions for the head) is the real one.

Emitters (per scene): density log-uniform `dens` ON emitters / um^2 / frame; a mix of uniform random emitters,
filament-like lines (label radius 20 nm, tilted in z), NPC-like rings (8 corners, two rings 50 nm apart in z) and close
pairs (0.3-3 px, dz up to +-0.3 um). z in `zr`. Kinetics inside the window (on-through, start / end in the window; T = 1:
the on fraction of the frame), per-event photon rate log-normal around `F_med` e/frame (sd log `F_sd`, clipped to `F_rng`).
Pattern: k from the measured value +- 0.3 %, step phases 120 deg +- 3 deg, the phase at every position arbitrary (a
per-scene offset uniform over 2 pi: the v3 lesson), depth 0.6-0.95. patterns=False: no SIM modulation (plain 4Pi; the
same random draws, so the scenes are otherwise those of patterns=True).
4Pi phase field: smooth random field over the scene (+- phase_field_deg, 60) + per-scene offset uniform over 2 pi,
per-angle offset delta_a in [-16, -8] deg (patterns only).
Registration error (reg_shift_sd px, reg_lin_sd; default 0 = none): per scene and channel c >= 1 a random shift and
linear distortion of the TRUE registration, drawn from a separate generator (the other draws are unchanged); the
channels are rendered through the true map, the detector input (registered sum) and the returned crop origins use the
nominal map, as a front end with an estimated map does.
PSF: a bank of LUTs (the fitted model + perturbations: blur, Noll 6, inter-pair phase, tau, coherence), one per scene.
Background per channel: measured levels x log-uniform(0.5, 2), smooth structure +-30 %, slow per-frame fluctuation.
Camera: Poisson + Gaussian read noise (rn, 1.14 e) + per-pixel offset error (offerr, 0.2 e), output in e (offset-subtracted, x gain).
Returns dict:
  img [B,T,4,H,W] channel crops (e), origin [B,4,2] (crop origin of each channel, channel px), det_in [B,T,H,W]
  (registered 4-channel sum per frame; det=False: None), and per emitter-window GT lists: b, x, y (ch0 px in the scene),
  z, Nt [T], q [T], Phi (4Pi phase at the emitter), T [T,C], C [T,C] (read-out targets as in simulate/fourpi_patches.py).
candidate_patches(S, ...): emitter-network training samples from a scene batch (the GT emitters as candidates, detection
jitter, the real neighbours and backgrounds), in the format of FourPiPatchSim.sample.
"""
import json, math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from simcode.psf import fourpi_spline, fourpi_component



@dataclass
class CellSpec:
    """one acquisition (cell) of the scene simulator: registration map json and the crop size it was made for, the field
    [x0, x1) x [y0, y1) (ch0 crop px) the scene origin is drawn in, the measured background per channel (e/px/frame),
    the SIM wave vectors per angle (rad/px; None without patterns)"""
    name: str
    regmap: str
    W: int
    H: int
    xlim: tuple
    ylim: tuple
    bg: tuple
    k0: tuple = None


def fourpi_sf_cells(work):
    """the 4Pi-SIMFLUX cells (MT = Cell03, NPC = Cell07): in-situ maps of the 4Pi work folder `work`, 360 x 200 crops"""
    P4 = work
    BG = {'MT': (0.42, 1.06, 0.54, 1.17), 'NPC': (0.41, 0.93, 0.51, 1.15)}
    K0 = {'MT': ((3.839, -0.024), (0.003, 3.851)), 'NPC': ((3.826, -0.028), (0.013, 3.845))}
    return [CellSpec(c, f'{P4}/smlm/reg/reg_insitu_{c}.json', 360, 200, (60, 300), (0, 200), BG[c], K0[c]) for c in ('MT', 'NPC')]


class TorchMap:
    """the inverse of a registration map (PolyMap) in torch: ch0 crop coords -> channel c crop coords"""
    def __init__(self, pm, dev):
        self.order, self.norm = pm.order, pm.norm
        self.ci = {int(c): torch.tensor(v, device=dev, dtype=torch.float32) for c, v in pm.ci.items()}
        self.cf = {int(c): torch.tensor(v, device=dev, dtype=torch.float32) for c, v in pm.cf.items()}

    def feats(self, x, y):
        cx, cy, sx, sy = self.norm
        u, v = (x - cx) / sx, (y - cy) / sy
        if self.order == 2:
            return torch.stack([torch.ones_like(u), v, v * v, u, u * v, u * u], -1)
        if self.order == 1:
            return torch.stack([torch.ones_like(u), v, u], -1)
        return torch.stack([u ** i * v ** j for i in range(self.order + 1) for j in range(self.order + 1 - i)], -1)

    def __call__(self, c, x, y):
        if c == 0: return x, y
        Fm = self.feats(x, y) @ self.ci[c]
        return Fm[..., 0], Fm[..., 1]

    def fwd(self, c, x, y):
        """channel c crop coords -> ch0 crop coords (the forward map of the PolyMap)"""
        if c == 0: return x, y
        Fm = self.feats(x, y) @ self.cf[c]
        return Fm[..., 0], Fm[..., 1]


def cell_map(spec, dev):
    from simcode.channels.registration import PolyMap
    return TorchMap(PolyMap.load(spec.regmap, size=(spec.W, spec.H)), dev)


def perturbed_states(st, n, rng, gamma_rng=(0.75, 1.1)):
    """PSF jitter bank: the fitted state and n - 1 perturbations with the measured field-dependence magnitudes;
    gamma_rng: range of the uniform factor on the coherence gamma (2026-11-27 option; default = the original range)"""
    out = [st]
    for i in range(n - 1):
        s = json.loads(json.dumps(st))
        s['blur_px2'] = max(0.05, s['blur_px2'] + rng.uniform(-0.08, 0.08))
        zt, zb = list(s['zt']), list(s['zb']); i6 = s['meta']['zidx'].index(6)
        dn = rng.uniform(-0.012, 0.012); zt[i6] += dn; zb[i6] -= dn; s['zt'], s['zb'] = zt, zb
        e = math.radians(rng.uniform(-8, 8)); s['phi'] = [s['phi'][0], s['phi'][1] + e, s['phi'][2], s['phi'][3] + e]
        t = np.array(s['tau']) * np.exp(rng.uniform(-0.08, 0.08, 4)); s['tau'] = (t / t.sum()).tolist()
        s['gamma'] = float(np.clip(s['gamma'] * rng.uniform(*gamma_rng), 0.05, 0.98))
        out.append(s)
    return out


class MultiChannelAcquisitionSim:
    def __init__(self, psf_state, H=64, W=64, cells=None, n_psf=6, P=17, dev='cuda', seed=0, wsd=1.0, sub=2,
                 patterns=True, phase_field_deg=60.0, reg_shift_sd=0.0, reg_lin_sd=0.0, T=6, zlut=(-0.6, 0.6), work=None,
                 gamma_rng=(0.75, 1.1), psf_state_angle1=None, rn_maps=None):
        """cells: list of CellSpec (or of cell names of the work folder), or None: the 4Pi-SIMFLUX cells of the 4Pi work folder `work` (fourpi_sf_cells); T frames
        per window (patterns: 6); zlut: z range of the PSF tables; gamma_rng: coherence factor range of the PSF bank
        (perturbed_states); psf_state_angle1: the PSF of the second SIM angle (an excitation-angle dependent PSF; its bank uses
        the same perturbation draws), None = one PSF for both angles"""
        if cells is None and not work: raise ValueError('MultiChannelAcquisitionSim: give cells, or work (the 4Pi work folder) for the 4Pi-SIMFLUX cells')
        if patterns and T != 6: raise ValueError('MultiChannelAcquisitionSim: the SIM pattern needs T = 6 (2 angles x 3 steps)')
        self.H, self.W, self.dev, self.P, self.wsd, self.T = H, W, dev, P, wsd, T
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self._cpu_rng = np.random.default_rng(seed)
        rng = np.random.default_rng(seed)
        self.luts = [fourpi_spline(s, P, z_range=tuple(zlut), oversample=sub, device=dev) for s in perturbed_states(psf_state, n_psf, rng, gamma_rng)]
        self.luts_a1 = None if psf_state_angle1 is None else \
            [fourpi_spline(s, P, z_range=tuple(zlut), oversample=sub, device=dev)
             for s in perturbed_states(psf_state_angle1, n_psf, np.random.default_rng(seed), gamma_rng)]
        for _lt in self.luts:
            if hasattr(_lt, 'spline') and hasattr(_lt.spline, 'backend'):
                _lt.spline.backend = 'sep'
        if self.luts_a1 is not None:
            for _lt in self.luts_a1:
                if hasattr(_lt, 'spline') and hasattr(_lt.spline, 'backend'):
                    _lt.spline.backend = 'sep'
        if cells is not None and all(isinstance(c, str) for c in cells):     # names: the work folder's cells of these names
            names = list(cells); cells = [c for c in fourpi_sf_cells(work) if c.name in names]
            if len(cells) != len(names): raise ValueError(f'MultiChannelAcquisitionSim: cells {names} not all in {work}')
        cells = fourpi_sf_cells(work) if cells is None else list(cells)
        self.spec = {c.name: c for c in cells}
        self.cells = [c.name for c in cells]
        self.reg = {c.name: cell_map(c, dev) for c in cells}
        self.C = self.luts[0].n_channels
        self.ang = (0, 0, 0, 1, 1, 1) if patterns else (0,) * T        # angle index (pattern orientation, 4Pi offset delta_a) of every frame
        self.patterns, self.phase_field_deg, self.reg_shift_sd, self.reg_lin_sd = patterns, phase_field_deg, reg_shift_sd, reg_lin_sd
        self.g_reg = torch.Generator(device=dev).manual_seed(seed + 7919)

        # Pre-stack per-cell constants & registration matrices on dev (zero Python loops / zero syncs in sample)
        self._xlim_lo = torch.tensor([c.xlim[0] for c in cells], device=dev, dtype=torch.float32)
        self._xlim_hi = torch.tensor([c.xlim[1] - W for c in cells], device=dev, dtype=torch.float32)
        self._ylim_lo = torch.tensor([c.ylim[0] for c in cells], device=dev, dtype=torch.float32)
        self._ylim_hi = torch.tensor([c.ylim[1] - H for c in cells], device=dev, dtype=torch.float32)
        self._k0_cells = torch.tensor([c.k0 if c.k0 is not None else ((0.0, 0.0), (0.0, 0.0)) for c in cells], device=dev, dtype=torch.float32)
        self._bg_cells = torch.tensor([c.bg for c in cells], device=dev, dtype=torch.float32)
        regs = [self.reg[c.name] for c in cells]
        self._reg_order = regs[0].order
        self._reg_same_order = all(r.order == self._reg_order for r in regs)
        self._reg_norm = torch.tensor([r.norm for r in regs], device=dev, dtype=torch.float32)  # [n_cells, 4]
        if self._reg_same_order and self.C > 1:
            self._reg_ci = torch.stack([torch.stack([r.ci[c] for c in range(1, self.C)], 0) for r in regs], 0).contiguous()  # [n_cells, NC-1, F, 2]
            self._reg_cf = torch.stack([torch.stack([r.cf[c] for c in range(1, self.C)], 0) for r in regs], 0).contiguous()  # [n_cells, NC-1, F, 2]
        else:
            self._reg_ci = None
            self._reg_cf = None

        # Pack all PSF variants & angles into one IndexedSplines bank for single-call batched evaluation
        from torch_psf.spline import IndexedSplines
        angs = sorted(set(self.ang))
        self._angs = angs
        self._ang_map = torch.tensor([angs.index(a) for a in self.ang], device=dev, dtype=torch.long)
        n_psf_tot = len(self.luts)
        all_splines = [lt.spline for lt in self.luts]
        if self.luts_a1 is not None:
            all_splines += [lt.spline for lt in self.luts_a1]
        self._packed_bank = IndexedSplines(all_splines, axis='psf')
        # bank.spline_index has shape [n_members, 3 (phase), C]; permute -> [n_members, C, 3]
        idx_mc = self._packed_bank.spline.spline_index[:, :3, :self.C].permute(0, 2, 1)
        a_idxs = [idx_mc[n_psf_tot:] if (a == 1 and self.luts_a1 is not None) else idx_mc[:n_psf_tot] for a in angs]
        self._packed_sidx = torch.stack(a_idxs, dim=1).contiguous()                                # [n_psf, nA, C, 3]
        self._packed_spl = self._packed_bank.spline
        self._o_P = torch.arange(P, device=dev)
        self._grid_yy, self._grid_xx = torch.meshgrid(
            torch.arange(H, device=dev, dtype=torch.float32),
            torch.arange(W, device=dev, dtype=torch.float32), indexing='ij',
        )
        self._bg_yy = self._grid_yy / H
        self._bg_xx = self._grid_xx / W
        self._rn_maps = None
        if rn_maps:
            paths = [rn_maps] if isinstance(rn_maps, (str, np.ndarray, torch.Tensor)) else list(rn_maps)
            maps = []
            for p in paths:
                if isinstance(p, str):
                    z = np.load(p)
                    arr = z['readnoise_e'] if 'readnoise_e' in z else z['readnoise']
                else:
                    arr = np.asarray(p, dtype=np.float32)
                maps.append(torch.as_tensor(arr, device=dev, dtype=torch.float32))
            self._rn_maps = maps

    def _map_all_channels(self, ci_idx, x, y):
        """Batched nominal inverse map across cells and channels 0..C-1:
        ci_idx [M], x/y [M, ...] -> (xc, yc) each [M, ..., C] with zero Python loops and zero pow()."""
        M = ci_idx.shape[0]
        tail = x.shape[1:]
        norm = self._reg_norm[ci_idx].view(M, *([1] * len(tail)), 4)
        u = (x - norm[..., 0]) / norm[..., 2]
        v = (y - norm[..., 1]) / norm[..., 3]
        if self._reg_order == 2:
            feats = torch.stack([torch.ones_like(u), v, v * v, u, u * v, u * u], -1)
        elif self._reg_order == 1:
            feats = torch.stack([torch.ones_like(u), v, u], -1)
        else:
            feats = torch.stack([u ** i * v ** j for i in range(self._reg_order + 1) for j in range(self._reg_order + 1 - i)], -1)
        # feats: [M, *tail, F]; _reg_ci[ci_idx]: [M, NC-1, F, 2]
        mat = self._reg_ci[ci_idx]                                                         # [M, NC-1, F, 2]
        S = int(np.prod(tail)) if tail else 1
        F_dim = feats.shape[-1]
        if S == 1:
            # [M, 1, 1, F] @ [M, NC-1, F, 2] -> [M, NC-1, 2]
            xy13 = (feats.view(M, 1, 1, F_dim) @ mat).squeeze(2)
        else:
            # bmm: [M, S, F] @ [M, F, (NC-1)*2] -> [M, S, NC-1, 2]
            mat_b = mat.permute(0, 2, 1, 3).reshape(M, F_dim, (self.C - 1) * 2)
            xy13 = torch.bmm(feats.reshape(M, S, F_dim), mat_b).view(M, *tail, self.C - 1, 2)
        xc = torch.cat([x.unsqueeze(-1), xy13[..., 0]], -1)
        yc = torch.cat([y.unsqueeze(-1), xy13[..., 1]], -1)
        return xc, yc

    def _emitters_cpu(self, n_scene, dens_np, zr, kind=None):
        """Zero-sync emitter coordinate generator in NumPy -> single H2D transfer (x, y, z, sb) on self.dev."""
        rng = self._cpu_rng
        H, W = self.H, self.W
        area = H * W * 0.128 ** 2
        zr0, zr1 = float(zr[0]), float(zr[1])
        kd = {'uniform': 0.1, 'filament': 0.5, 'ring': 0.75, 'pair': 0.9}.get(kind, None) if kind else None
        ns = rng.poisson(dens_np * area * 1.6) + 1
        kinds = rng.random(n_scene) if kd is None else np.full(n_scene, kd)
        xs, ys, zs, sbs = [], [], [], []
        for b in range(n_scene):
            n = int(ns[b])
            ku = float(kinds[b])
            if kind == 'npc':
                npore = int(rng.poisson(2.3 * area)) + 1
                cx = rng.uniform(-2, W + 2, npore); cy = rng.uniform(-2, H + 2, npore)
                cz = rng.uniform(zr0 + 0.03, zr1 - 0.03, npore)
                k = rng.integers(0, 16, n); p = rng.integers(0, npore, n)
                a = 2 * math.pi * (k % 8) / 8 + (k // 8) * 0.12 + 0.05 * rng.standard_normal(n)
                r = 0.0537 / 0.128
                x = cx[p] + r * np.cos(a); y = cy[p] + r * np.sin(a); z = cz[p] + np.where(k // 8 == 0, -0.025, 0.025)
            elif ku < 0.35:
                x = rng.uniform(-4, W + 4, n); y = rng.uniform(-4, H + 4, n); z = rng.uniform(zr0, zr1, n)
            elif ku < 0.65:
                nf = int(rng.uniform(1, 5))
                fx, fy, fz = [], [], []
                k = max(1, n // nf)
                rr = 0.020 / 0.128
                mHW = max(H, W)
                for _ in range(nf):
                    x0 = rng.uniform(0, W); y0 = rng.uniform(0, H); th = rng.uniform(0, math.pi)
                    s = rng.uniform(-1.0, 1.0, k) * mHW
                    za, zb_ = rng.uniform(zr0, zr1, 2)
                    ang = rng.uniform(0, 2 * math.pi, k)
                    ct, st_ = math.cos(th), math.sin(th)
                    ca, sa = np.cos(ang), np.sin(ang)
                    fx.append(x0 + s * ct - rr * ca * st_)
                    fy.append(y0 + s * st_ + rr * ca * ct)
                    fz.append(za + (zb_ - za) * (s / mHW + 1.0) * 0.5 + 0.020 * sa)
                x, y, z = np.concatenate(fx), np.concatenate(fy), np.concatenate(fz)
            elif ku < 0.85:
                npore = max(1, n // 6)
                cx = rng.uniform(0, W, npore); cy = rng.uniform(0, H, npore)
                cz = rng.uniform(zr0 + 0.03, zr1 - 0.03, npore)
                k = rng.integers(0, 16, n); p = rng.integers(0, npore, n)
                a = 2 * math.pi * (k % 8) / 8 + (k // 8) * 0.12 + 0.05 * rng.standard_normal(n)
                r = 0.0537 / 0.128
                x = cx[p] + r * np.cos(a); y = cy[p] + r * np.sin(a); z = cz[p] + np.where(k // 8 == 0, -0.025, 0.025)
            else:
                m = max(1, n // 2)
                x0 = rng.uniform(0, W, m); y0 = rng.uniform(0, H, m); z0 = rng.uniform(zr0, zr1, m)
                d = np.exp(rng.uniform(math.log(0.3), math.log(3.0), m))
                th = rng.uniform(0, 2 * math.pi, m)
                dz = rng.uniform(-0.3, 0.3, m)
                x = np.concatenate([x0, x0 + d * np.cos(th)])
                y = np.concatenate([y0, y0 + d * np.sin(th)])
                z = np.concatenate([z0, np.clip(z0 + dz, zr0, zr1)])
            xs.append(x); ys.append(y); zs.append(np.clip(z, zr0, zr1))
            sbs.append(np.full(len(x), b, dtype=np.int64))
        xyz = np.stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)], 1).astype(np.float32)
        sb_np = np.concatenate(sbs)
        xyz_t = torch.from_numpy(xyz).to(self.dev, non_blocking=True)
        sb_t = torch.from_numpy(sb_np).to(self.dev, non_blocking=True)
        return xyz_t[:, 0], xyz_t[:, 1], xyz_t[:, 2], sb_t

    # ---- random helpers
    def u(self, n, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(n, device=self.dev, generator=self.g)

    def lu(self, n, lo, hi):
        return torch.exp(self.u(n, math.log(lo), math.log(hi)))

    def emitters(self, n_scene, dens, zr, kind=None):
        """emitter positions per scene: list of (x, y, z) tensors (ch0 px within the scene, um)"""
        H, W = self.H, self.W
        area = H * W * 0.128 ** 2
        out = []
        for b in range(n_scene):
            n = int(torch.poisson(torch.tensor(float(dens[b]) * area * 1.6, device=self.dev), generator=self.g).item()) + 1
            kd = {'uniform': 0.1, 'filament': 0.5, 'ring': 0.75, 'pair': 0.9}.get(kind, None) if kind else None
            kind_u = self.u(1).item() if kd is None else kd
            if kind == 'npc':      # real NPC geometry: pores at 2.3 / um^2 (v5 NPC footprint), the ON emitters on random corners of them
                npore = int(torch.poisson(torch.tensor(2.3 * area, device=self.dev), generator=self.g).item()) + 1
                cx, cy, cz = self.u(npore, -2, W + 2), self.u(npore, -2, H + 2), self.u(npore, zr[0] + 0.03, zr[1] - 0.03)
                k = torch.randint(0, 16, (n,), device=self.dev, generator=self.g); p = torch.randint(0, npore, (n,), device=self.dev, generator=self.g)
                a = 2 * math.pi * (k % 8) / 8 + (k // 8) * 0.12 + 0.05 * torch.randn(n, device=self.dev, generator=self.g)
                r = 0.0537 / 0.128
                x = cx[p] + r * torch.cos(a); y = cy[p] + r * torch.sin(a); z = cz[p] + torch.where(k // 8 == 0, -0.025, 0.025)
            elif kind_u < 0.35:      # uniform
                x = self.u(n, -4, W + 4); y = self.u(n, -4, H + 4); z = self.u(n, *zr)
            elif kind_u < 0.65:    # filaments
                nf = int(self.u(1, 1, 5).item())
                xs, ys, zs = [], [], []
                for f in range(nf):
                    k = max(1, n // nf)
                    x0, y0 = self.u(1, 0, W).item(), self.u(1, 0, H).item(); th = self.u(1, 0, math.pi).item()
                    s = self.u(k, -1.0, 1.0) * max(H, W)
                    za, zb_ = self.u(2, *zr).tolist()
                    ang = self.u(k, 0, 2 * math.pi); rr = 0.020 / 0.128
                    xs.append(x0 + s * math.cos(th) - rr * torch.cos(ang) * math.sin(th))
                    ys.append(y0 + s * math.sin(th) + rr * torch.cos(ang) * math.cos(th))
                    zs.append(za + (zb_ - za) * (s / max(H, W) + 1) / 2 + 0.020 * torch.sin(ang))
                x, y, z = torch.cat(xs), torch.cat(ys), torch.cat(zs)
            elif kind_u < 0.85:    # NPC-like rings
                npore = max(1, n // 6)
                cx, cy, cz = self.u(npore, 0, W), self.u(npore, 0, H), self.u(npore, zr[0] + 0.03, zr[1] - 0.03)
                k = torch.randint(0, 16, (n,), device=self.dev, generator=self.g); p = torch.randint(0, npore, (n,), device=self.dev, generator=self.g)
                a = 2 * math.pi * (k % 8) / 8 + (k // 8) * 0.12 + 0.05 * torch.randn(n, device=self.dev, generator=self.g)
                r = 0.0537 / 0.128
                x = cx[p] + r * torch.cos(a); y = cy[p] + r * torch.sin(a); z = cz[p] + torch.where(k // 8 == 0, -0.025, 0.025)
            else:                # close pairs
                m = max(1, n // 2)
                x0, y0, z0 = self.u(m, 0, W), self.u(m, 0, H), self.u(m, *zr)
                d = self.lu(m, 0.3, 3.0); th = self.u(m, 0, 2 * math.pi)
                dz = self.u(m, -0.3, 0.3)
                x = torch.cat([x0, x0 + d * torch.cos(th)]); y = torch.cat([y0, y0 + d * torch.sin(th)])
                z = torch.cat([z0, (z0 + dz).clamp(*zr)])
            out.append((x, y, z.clamp(*zr)))
        return out

    def kinetics(self, n, p_through):
        T = self.T
        t = torch.arange(T, device=self.dev, dtype=torch.float32)
        mode = self.u(n)
        ton = torch.where(mode < p_through, torch.full((n,), -10.0, device=self.dev), self.u(n, -1, T))
        toff = torch.where(mode < p_through, torch.full((n,), 20.0, device=self.dev), self.u(n, 0, T + 1))
        half = (mode >= p_through) & (mode < p_through + (1 - p_through) / 2)
        toff = torch.where(half, torch.full((n,), 20.0, device=self.dev), toff)
        ton = torch.where(mode >= p_through + (1 - p_through) / 2, torch.full((n,), -10.0, device=self.dev), ton)
        return (torch.minimum(t[None] + 1, toff[:, None]) - torch.maximum(t[None], ton[:, None])).clamp(0, 1)

    def sample(self, B=8, dens=(0.01, 2.0), zr=(-0.4, 0.4), F_med=450.0, F_rng=(60.0, 6000.0), p_through=0.5,
               rn=1.14, offerr=0.2, kind=None, delta_deg=None, ksum=1, F_sd=0.6, bg_rng=(0.5, 2.0), det=True, phase=None,
               delta_rng=None, bg_angle_lr=None, bg_angle_scale=(-0.5, 1.5), bright_jit=0.0, rn_map_prob=0.85):
        """vectorised over scenes: one LUT evaluation per (PSF variant, channel, angle), one scatter per (channel, frame).
        bg_rng: range of the log-uniform factor on the cell's background levels; det=False: no detector input;
        delta_rng (deg): uniform range of the per-scene 4Pi phase offset of angle 1 (default U(-16, -8); delta_deg fixes it);
        bg_angle_lr (4 values, 2026-11-27): photoselected background, log(angle-1 / angle-0 level) per channel, scaled per scene by
        U(bg_angle_scale) and split symmetrically (angle 0: exp(-a lr / 2), angle 1: exp(+a lr / 2)); None: the same level for both angles;
        phase = dict(phi_off (rad), cxy (4)): the same 4Pi phase field in every scene (simulated movies; drawn otherwise)"""
        dev, H, W, P, NC, T_ = self.dev, self.H, self.W, self.P, self.C, self.T
        h = P // 2; pad = h + 2
        # Draw per-scene cell index, density, and emitter coordinates on CPU -> ZERO CUDA->CPU syncs!
        dsc_np = np.exp(self._cpu_rng.uniform(math.log(dens[0]), math.log(dens[1]), B)).astype(np.float32)
        ci_np = self._cpu_rng.integers(0, len(self.cells), B, dtype=np.int64)
        dsc = torch.from_numpy(dsc_np).to(dev, non_blocking=True)
        ci = torch.from_numpy(ci_np).to(dev, non_blocking=True)
        cell = [self.cells[int(c)] for c in ci_np]
        lo_x, hi_x = self._xlim_lo[ci], self._xlim_hi[ci]
        ox = (lo_x + (hi_x - lo_x) * torch.rand(B, device=dev, generator=self.g)).floor()
        lo_y, hi_y = self._ylim_lo[ci], self._ylim_hi[ci]
        oy = (lo_y + (hi_y - lo_y) * torch.rand(B, device=dev, generator=self.g)).floor()
        x, y, z, sb = self._emitters_cpu(B, dsc_np, zr, kind)
        n = len(x)
        # per-scene parameters
        k0 = self._k0_cells[ci] * (1 + self.u(B * 2, -0.003, 0.003)).reshape(B, 2, 1)
        psi = (2 * math.pi * torch.arange(3, device=dev) / 3)[None, None] + self.u(B * 2, 0, 2 * math.pi).reshape(B, 2, 1) \
            + torch.deg2rad(self.u(B * 6, -3, 3)).reshape(B, 2, 3)
        mdep = self.u(B, 0.6, 0.95)
        lut_i = (self.u(B) * len(self.luts)).long().clamp(max=len(self.luts) - 1)
        cxy = self.u(B * 4, -1, 1).reshape(B, 4); phi_off = self.u(B, 0, 2 * math.pi)
        if phase is not None:
            cxy = torch.tensor(phase['cxy'], device=dev, dtype=torch.float32)[None].expand(B, 4).contiguous()
            phi_off = torch.full((B,), float(phase['phi_off']), device=dev)
        drng = (-16, -8) if delta_rng is None else tuple(delta_rng)
        delta = torch.deg2rad(self.u(B, *drng)) if delta_deg is None else torch.full((B,), math.radians(delta_deg), device=dev)
        bgl = self._bg_cells[ci] * self.lu(B * NC, *bg_rng).reshape(B, NC)
        if bg_angle_lr is not None:     # per-angle channel levels [B, T, NC] (photoselected background)
            asc = self.u(B, *bg_angle_scale)[:, None, None]*torch.tensor(bg_angle_lr, device=dev, dtype=torch.float32)[None, None]
            sgn = torch.tensor([-0.5 if a == 0 else 0.5 for a in self.ang], device=dev)[None, :, None]
            bgt = bgl[:, None, :]*torch.exp(sgn*asc)
        else:
            bgt = bgl[:, None, :].expand(B, T_, NC)
        if ksum != 1:   # K summed windows (real dense data by summing): K x background, sqrt(K) read noise, K x offset error
            bgl = bgl * ksum; bgt = bgt * ksum; rn = rn * math.sqrt(ksum); offerr = offerr * ksum
        # per emitter
        X, Y = x + ox[sb], y + oy[sb]
        if self.patterns:
            ang = torch.tensor([0, 0, 0, 1, 1, 1], device=dev); st = torch.tensor([0, 1, 2, 0, 1, 2], device=dev)
            kk = k0[sb][:, ang]                                                                # [n,6,2]
            Pt = 1 + mdep[sb, None] * torch.cos(kk[..., 0] * X[:, None] + kk[..., 1] * Y[:, None] - psi[sb][:, ang, st])
        else:
            Pt = torch.ones(n, T_, device=dev)                                                 # plain 4Pi (no SIM)
        q = self.kinetics(n, p_through)
        Fr = (F_med * torch.exp(F_sd * torch.randn(n, device=dev, generator=self.g))).clamp(*F_rng)
        Nt = Fr[:, None] * q * Pt
        c4 = cxy[sb]
        Phi = phi_off[sb] + math.radians(self.phase_field_deg) * (c4[:, 0] * x / W + c4[:, 1] * y / H + c4[:, 2] * (x / W) * (y / H))
        # channel positions and crop origins (batched across all cells & channels, zero syncs)
        rerr = self.registration_error(B)
        if self._reg_ci is not None:
            cx0, cy0 = self._map_all_channels(ci, ox, oy)                                      # [B, NC]
            origin = torch.stack([torch.round(cx0), torch.round(cy0)], -1)                     # [B, NC, 2]
            xc_e, yc_e = self._map_all_channels(ci[sb], X, Y)                                  # [n, NC]
            if rerr is not None:
                for c in range(1, NC):
                    xc_e[:, c], yc_e[:, c] = self.perturb(rerr, c, sb, xc_e[:, c], yc_e[:, c])
            lx = xc_e - origin[sb, :, 0]
            ly = yc_e - origin[sb, :, 1]
        else:
            origin = torch.zeros(B, NC, 2, device=dev)
            lx = torch.zeros(n, NC, device=dev); ly = torch.zeros(n, NC, device=dev)
            for cname in set(cell):
                msc = torch.tensor([c == cname for c in cell], device=dev); me = msc[sb]
                reg = self.reg[cname]
                for c in range(NC):
                    xc, yc = reg(c, X[me], Y[me])
                    if rerr is not None and c > 0: xc, yc = self.perturb(rerr, c, sb[me], xc, yc)
                    cx0, cy0 = reg(c, ox[msc], oy[msc])
                    origin[msc, c, 0] = torch.round(cx0); origin[msc, c, 1] = torch.round(cy0)
                    lx[me, c] = xc - origin[sb[me], c, 0]; ly[me, c] = yc - origin[sb[me], c, 1]

        # Single-call batched PSF evaluation across ALL n emitters, ALL LUT variants, ALL angles, ALL channels!
        Hp, Wp = H + 2 * pad, W + 2 * pad
        img = torch.zeros(B, T_, NC, Hp, Wp, device=dev)
        o_ = self._o_P
        angs = self._angs
        nA = len(angs)
        ix_all = torch.round(lx); iy_all = torch.round(ly)                                     # [n, NC]
        dx_all = lx - ix_all; dy_all = ly - iy_all                                             # [n, NC]
        pos_nc = torch.stack([dx_all, dy_all, z[:, None].expand(-1, NC)], -1)                  # [n, NC, 3]
        # pos_s0: [n, 1, NC, 1, 3] (stride-0 along nA and 3 components); sidx: [n, nA, NC, 3]
        sidx = self._packed_sidx[lut_i[sb]]
        if getattr(self, 'fast_spline', True):      # bit-identical strided knot-window gather (simulate/spline_eval.py)
            from .spline_eval import evaluate_values
            comps = evaluate_values(self._packed_spl, pos_nc[:, None, :, None, :], sidx)        # [n, nA, NC, 3, P, P]
        else:
            comps = self._packed_spl.evaluate_splines(pos_nc[:, None, :, None, :], sidx, False)    # [n, nA, NC, 3, P, P]
        # Coherent 4Pi combination over angles: [n, nA, NC, P, P]
        a_off = torch.tensor([1.0 if a else 0.0 for a in angs], device=dev, dtype=torch.float32)  # [nA]
        ph = Phi[:, None] + delta[sb, None] * a_off[None, :]                                   # [n, nA]
        g_own = (comps[:, :, :, 0]
                 + torch.cos(ph)[:, :, None, None, None] * comps[:, :, :, 1]
                 - torch.sin(ph)[:, :, None, None, None] * comps[:, :, :, 2])                  # [n, nA, NC, P, P]
        ex = (o_[None, None, None, :] - h).float() - dx_all[:, :, None, None]
        ey = (o_[None, None, :, None] - h).float() - dy_all[:, :, None, None]
        w_all = torch.exp(-(ex ** 2 + ey ** 2) / (2 * self.wsd ** 2))                          # [n, NC, P, P]
        ang_map = self._ang_map
        gs_a = g_own.sum((-1, -2))                                                             # [n, nA, NC]
        gw_a = (g_own * w_all[:, None]).sum((-1, -2))                                          # [n, nA, NC]
        if bright_jit > 0:
            bj = float(bright_jit)
            jit_tc = torch.exp(bj * torch.randn(n, T_, NC, device=dev, generator=self.g) - 0.5 * bj * bj)
            Nt_tc = Nt[:, :, None] * jit_tc                                                    # [n, T_, NC]
        else:
            Nt_tc = Nt[:, :, None].expand(n, T_, NC)
        T = Nt_tc * gs_a[:, ang_map]                                                           # [n, T_, NC]
        C = Nt_tc * gw_a[:, ang_map]                                                           # [n, T_, NC]

        # Single batched scatter_add_ over all (n, T_, NC, P, P)
        Yi = (iy_all.long() + pad)[:, :, None, None] + (o_[None, None, :, None] - h)           # [n, NC, P, 1]
        Xi = (ix_all.long() + pad)[:, :, None, None] + (o_[None, None, None, :] - h)           # [n, NC, 1, P]
        okf = ((Yi >= 0) & (Yi < Hp) & (Xi >= 0) & (Xi < Wp)).float()                          # [n, NC, P, P]
        sp_idx = Yi.clamp(0, Hp - 1) * Wp + Xi.clamp(0, Wp - 1)                                # [n, NC, P, P]
        c_idx = torch.arange(NC, device=dev)[None, None, :, None, None]
        t_idx = torch.arange(T_, device=dev)[None, :, None, None, None]
        b_idx = sb[:, None, None, None, None]
        flat_idx = ((((b_idx * T_ + t_idx) * NC + c_idx) * Hp * Wp) + sp_idx[:, None]).reshape(-1)
        vals = (g_own[:, ang_map] * Nt_tc[:, :, :, None, None] * okf[:, None]).reshape(-1)
        img.reshape(-1).scatter_add_(0, flat_idx, vals)

        img = img[..., pad:pad + H, pad:pad + W]
        yy, xx = self._bg_yy, self._bg_xx
        a1, a2, a3 = self.u(B * NC, -0.3, 0.3).reshape(B, 1, NC, 1, 1), self.u(B * NC, 0, 2 * math.pi).reshape(B, 1, NC, 1, 1), self.u(B * NC, 0.3, 1.5).reshape(B, 1, NC, 1, 1)
        struct = 1 + a1 * torch.sin(2 * math.pi * a3 * xx + a2) * torch.cos(2 * math.pi * a3 * yy)
        fl = 1 + 0.05 * torch.randn(B, T_, NC, 1, 1, device=dev, generator=self.g)
        lam = img + bgt[:, :, :, None, None] * struct * fl
        rn2_out = None
        if self._rn_maps:
            rn_px = torch.empty(B, NC, H, W, device=dev, dtype=torch.float32)
            for b_i in range(B):
                if float(self._cpu_rng.random()) < float(rn_map_prob):
                    mp = self._rn_maps[int(self._cpu_rng.integers(0, len(self._rn_maps)))]
                    _, Hm, Wm = mp.shape
                    y0 = int(self._cpu_rng.integers(0, max(1, Hm - H + 1)))
                    x0 = int(self._cpu_rng.integers(0, max(1, Wm - W + 1)))
                    crop = mp[:, y0:y0 + H, x0:x0 + W]
                    if bool(self._cpu_rng.integers(0, 2)):
                        crop = torch.flip(crop, (-1,))
                    if bool(self._cpu_rng.integers(0, 2)):
                        crop = torch.flip(crop, (-2,))
                    rn_px[b_i] = crop
                else:
                    vals_c = torch.as_tensor(self._cpu_rng.uniform(0.7, 2.0, NC).astype(np.float32), device=dev)
                    rn_px[b_i] = vals_c[:, None, None]
            if ksum != 1:
                rn_px = rn_px * math.sqrt(ksum)
            obs = torch.poisson(lam.clamp(min=0), generator=self.g) + rn_px[:, None] * torch.randn(lam.shape, device=dev, generator=self.g) \
                + offerr * torch.randn(B, 1, NC, H, W, device=dev, generator=self.g)
            rn2_out = rn_px * rn_px + offerr * offerr
        else:
            obs = torch.poisson(lam.clamp(min=0), generator=self.g) + rn * torch.randn(lam.shape, device=dev, generator=self.g) \
                + offerr * torch.randn(B, 1, NC, H, W, device=dev, generator=self.g)
        det_in = self.register_sum(obs, origin, ox, oy, cell) if det else None
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        G = dict(b=sb[inside], x=x[inside], y=y[inside], z=z[inside], Nt=Nt[inside], q=q[inside], Phi=Phi[inside], T=T[inside],
                 C=C[inside], lx=lx[inside], ly=ly[inside], delta=delta[sb[inside]], psi=psi[sb[inside]], k=k0[sb[inside]],
                 m=mdep[sb[inside]], X=X[inside], Y=Y[inside], F=Fr[inside], g_own=g_own[inside])
        if bright_jit > 0:
            G['Nt_tc'] = Nt_tc[inside]
        scene = dict(k=k0, psi=psi, m=mdep, cxy=cxy, phi_off=phi_off, delta=delta, lut_i=lut_i)
        if not self.patterns: G['m'] = torch.zeros_like(G['m'])
        out_d = dict(img=obs, mu=lam, origin=origin, ox=ox, oy=oy, cell=cell, ci=ci, det_in=det_in, gt=G, dens=dsc, bg=bgl, scene=scene,
                     bgmap=bgt[:, :, :, None, None] * struct * fl)
        if rn2_out is not None:
            out_d['rn2'] = rn2_out
        return out_d

    def candidate_patches(self, S, P=15, jit=0.35, min_photons=150.0, nb_r=7.0, max_n=None):
        """emitter-network training samples from a scene batch S (sample()): every GT emitter inside the scene with >=
        min_photons in the window is a candidate at the pixel nearest to its position + detection jitter (sd jit px);
        per channel the P x P patch of the scene at round(nominal map(candidate)) (as ChannelFront.patches). The format
        of FourPiPatchSim.sample: img [n,T,4,P,P], mu0 [n,T,4,P,P] (the candidate's own expected image, exactly as
        rendered), bg [n,T,4,P,P] (background), x, y (emitter - candidate pixel, ch0 px), z, Phi0, F (full-on photons /
        frame), q, Nt, m = eps = 0 (no pattern), doff [n,4,2], T, C, nnb (other emitters with >= min_photons / 3 within
        nb_r px). Plain 4Pi scenes only."""
        if self.patterns: raise NotImplementedError('candidate_patches: plain 4Pi scenes (patterns=False) only')
        dev, H, W, NC = self.dev, self.H, self.W, self.C
        G = S['gt']; h = P // 2; Pl = self.P; hl = Pl // 2
        b = G['b']; n0 = len(b)
        tot = G['Nt'].sum(1)
        g = self.g
        cx = torch.round(G['x'] + jit * torch.randn(n0, device=dev, generator=g)); cy = torch.round(G['y'] + jit * torch.randn(n0, device=dev, generator=g))
        ok = (tot >= min_photons)
        mxy = torch.zeros(n0, NC, 2, device=dev)
        for cname in set(S['cell']):
            me = torch.tensor([S['cell'][int(i)] == cname for i in range(len(S['cell']))], device=dev)[b]
            reg = self.reg[cname]
            for c in range(NC):
                xc, yc = reg(c, cx[me] + S['ox'][b[me]], cy[me] + S['oy'][b[me]])
                mxy[me, c, 0] = xc - S['origin'][b[me], c, 0]; mxy[me, c, 1] = yc - S['origin'][b[me], c, 1]
        ctr = torch.round(mxy); doff = mxy - ctr
        ok &= ((ctr[..., 0] >= h) & (ctr[..., 0] < W - h) & (ctr[..., 1] >= h) & (ctr[..., 1] < H - h)).all(1)
        idx = torch.nonzero(ok)[:, 0]
        if max_n is not None and len(idx) > max_n: idx = idx[torch.randperm(len(idx), device=dev, generator=g)[:max_n]]
        n = len(idx); bi = b[idx]; ctr = ctr[idx].long(); doff = doff[idx]
        o = torch.arange(P, device=dev) - h
        Yi = ctr[:, :, 1, None] + o[None, None]; Xi = ctr[:, :, 0, None] + o[None, None]           # [n,C,P]
        tt = torch.arange(self.T, device=dev); ch = torch.arange(NC, device=dev)
        ix = (bi[:, None, None, None, None], tt[None, :, None, None, None], ch[None, None, :, None, None], Yi[:, None, :, :, None], Xi[:, None, :, None, :])
        img = S['img'][ix]; bg = S['bgmap'][ix]
        # the candidate's own expected image: the scene's stamp (centred on round(lx)) shifted into the patch
        mu0 = torch.zeros(n, self.T, NC, P, P, device=dev)
        lx, ly, z = G['lx'][idx], G['ly'][idx], G['z'][idx]
        ang = torch.tensor(self.ang, device=dev)
        for li in range(len(self.luts)):
            me = S['scene']['lut_i'][bi] == li
            if not me.any(): continue
            k = torch.nonzero(me)[:, 0]; lut = self.luts[li]
            for c in range(NC):
                rx, ry = torch.round(lx[k, c]), torch.round(ly[k, c])
                pos = torch.stack([lx[k, c] - rx, ly[k, c] - ry, z[k]], 1)
                inc, cr, cim = (fourpi_component(lut, k, c, pos) for k in range(3))
                sx = (ctr[k, c, 0] - rx.long())[:, None] + o[None] + hl; sy = (ctr[k, c, 1] - ry.long())[:, None] + o[None] + hl   # stamp index of the patch pixels
                vx = (sx >= 0) & (sx < Pl); vy = (sy >= 0) & (sy < Pl)
                gi = (torch.arange(len(k), device=dev)[:, None, None], sy.clamp(0, Pl - 1)[:, :, None], sx.clamp(0, Pl - 1)[:, None, :])
                msk = (vy[:, :, None] & vx[:, None, :]).float()
                for a in sorted(set(self.ang)):
                    ph = (G['Phi'][idx][k] + (G['delta'][idx][k] if a else 0.0))[:, None, None]
                    gimg = (inc + torch.cos(ph) * cr - torch.sin(ph) * cim)[gi] * msk
                    for t in [t for t in range(self.T) if self.ang[t] == a]:
                        mu0[k, t, c] = G['Nt'][idx][k, t, None, None] * gimg
        # neighbours (other emitters of the scene within nb_r px, ch0)
        d2 = (G['x'][idx, None] - G['x'][None]) ** 2 + (G['y'][idx, None] - G['y'][None]) ** 2
        same = (b[idx, None] == b[None]) & (d2 < nb_r ** 2) & (d2 > 1e-8) & (tot[None] >= min_photons / 3)
        x = G['x'][idx] - cx[idx]; y = G['y'][idx] - cy[idx]
        return dict(img=img, mu0=mu0, bg=bg, x=x, y=y, z=z, Phi0=G['Phi'][idx], F=G['F'][idx], q=G['q'][idx], Nt=G['Nt'][idx],
                    m=torch.zeros(n, device=dev), eps=torch.zeros(n, 2, device=dev), doff=doff, T=G['T'][idx], C=G['C'][idx],
                    nnb=same.sum(1), b=bi)

    @staticmethod
    def phase_at(scene, b, x, y, H, W, phase_field_deg=60.0):
        """4Pi phase field value of scene b at scene ch0 position (x, y) (as rendered)"""
        c4 = scene['cxy'][b]
        return scene['phi_off'][b] + math.radians(phase_field_deg) * (c4[:, 0] * x / W + c4[:, 1] * y / H + c4[:, 2] * (x / W) * (y / H))

    def registration_error(self, B):
        """per scene and channel: shift (2) and linear terms (4) of the registration error, or None"""
        if self.reg_shift_sd <= 0 and self.reg_lin_sd <= 0: return None
        g, dev = self.g_reg, self.dev
        return dict(shift=self.reg_shift_sd * torch.randn(B, self.C, 2, device=dev, generator=g),
                    lin=self.reg_lin_sd * torch.randn(B, self.C, 2, 2, device=dev, generator=g))

    def perturb(self, e, c, b, x, y):
        """true channel-c coordinates = nominal + shift + lin . ((x, y) - crop centre) / crop half size"""
        cx, cy, sx, sy = next(iter(self.reg.values())).norm
        u, v = (x - cx) / sx, (y - cy) / sy
        L = e['lin'][b, c]
        return (x + e['shift'][b, c, 0] + L[:, 0, 0] * u + L[:, 0, 1] * v,
                y + e['shift'][b, c, 1] + L[:, 1, 0] * u + L[:, 1, 1] * v)

    def register_sum(self, obs, origin, ox, oy, cell):
        """registered channel sum per frame on the ch0 grid (bilinear warp with the nominal map, as ChannelFront.registered_sum)"""
        B, T_, C_, H, W = obs.shape
        yy, xx = torch.meshgrid(torch.arange(H, device=self.dev, dtype=torch.float32), torch.arange(W, device=self.dev, dtype=torch.float32), indexing='ij')
        out = obs[:, :, 0].clone()
        for b in range(B):
            reg = self.reg[cell[b]]
            for c in range(1, C_):
                xc, yc = reg(c, xx + ox[b], yy + oy[b])
                gx = (xc - origin[b, c, 0]) / (W - 1) * 2 - 1; gy = (yc - origin[b, c, 1]) / (H - 1) * 2 - 1
                grid = torch.stack([gx, gy], -1)[None].expand(T_, -1, -1, -1)
                out[b] += F.grid_sample(obs[b, :, c:c + 1], grid, mode='bilinear', padding_mode='border', align_corners=True)[:, 0]
        return out
