"""Live 4Pi-SIMFLUX scenes as 6-frame-window batches for the SIMCODE detection network (V1Net) and the 4Pi joint intensity solve:
the Sim6 interface (simcode.v1net.sim6) on the full-scene multichannel simulator (simcode.simulate.multichannel.MultiChannelAcquisitionSim).

Optional "psf_angle1": the PSF of the second SIM angle (excitation-angle dependent 4Pi PSF; default: "psf" for both angles).
Live args json (the 4Pi counterpart of the widefield live args; one wide preset, every scene draws all variations):
  {"scene": "fourpi", "psf": <4Pi PSF json or name>, "work": <4Pi work folder with smlm/reg/reg_insitu_{MT,NPC}.json>,
   "input": "sum" | "stacked", "min_on": 1.0,
   "sim": {MultiChannelAcquisitionSim kwargs: n_psf, gamma_rng, reg_shift_sd, reg_lin_sd, phase_field_deg, zlut, P},
   "sample": {sample() kwargs: dens, zr, F_med, F_sd, F_rng, p_through, bg_rng, rn, offerr}}
Detection-network input (frames): 'sum' = the registered 4-channel sum per frame [B, 6, H, W] (the det4pi input, ChannelFront.registered_sum);
'stacked' = the 4 registered channels per frame [B, 24, H, W] (plane t * 4 + c). The per-frame background target (bg_frames) is the
registered true background in the same layout. Units: detected photoelectrons; x, y ch0 px of the scene (pixel centre = integer),
z um (the 4Pi LUT's z).
Labels (photon_label 'detected', the default): N = photons rendered into the four channel crops in the window (gt['T'] summed over
frames and channels: the simulator's 17 x 17 render support), Ni [n, 6] per frame; 'model': N = sum_t Nt (the PSF model's photons).
Kept: round(x), round(y) inside the supervised square, N >= label_min, on-time sum_t q >= min_on frames.
Joint-solve helpers: native_centres (channel-crop patch centres and sub-pixel rests of detections, as ChannelFront.patches),
bg_to_native (registered per-frame background maps -> per-channel native maps), own_images (the noiseless own image of labelled
emitters in given native patches).
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import build_targets
from .sim import SimWindow


def load_args(args):
    a = args if isinstance(args, dict) else json.loads(Path(args).read_text())
    if a.get('scene') != 'fourpi':
        raise ValueError(f"live args {args}: scene 'fourpi' expected")
    return a


def is_fourpi(args):
    """True for a 4Pi live args json (key scene = 'fourpi')"""
    try:
        return json.loads(Path(args).read_text()).get('scene') == 'fourpi'
    except (OSError, ValueError, TypeError):
        return False


class Sim4Pi:
    def __init__(self, args_json, seed, batch=16, size=64, halo=0, device='cuda', label_min=150., photon_label='detected', need_bg=True, **_):
        from simcode.simulate.multichannel import MultiChannelAcquisitionSim
        from simcode.psf import fourpi_state
        if photon_label not in ('model', 'detected'):
            raise ValueError(f"photon_label {photon_label!r}: 'model' or 'detected'")
        a = load_args(args_json)
        self.args, self.photon_label = a, photon_label
        self.input = a.get('input', 'sum')
        if self.input not in ('sum', 'stacked'):
            raise ValueError(f"input {self.input!r}: 'sum' or 'stacked'")
        self.halo, self.size, self.batch, self.seed, self.device = int(halo), int(size), int(batch), int(seed), device
        self.need_bg = bool(need_bg)
        self.min_phot = float(150. if label_min is None else label_min); self.label_min = self.min_phot
        self.min_on = float(a.get('min_on', 1.0))
        self.mid = 0
        side = self.size + 2*self.halo
        sim = dict(a.get('sim', {}))
        for k in ('gamma_rng', 'zlut'):
            if k in sim: sim[k] = tuple(sim[k])
        pa1 = fourpi_state(a['psf_angle1'], a.get('work')) if a.get('psf_angle1') else None      # excitation-angle dependent PSF
        self.sim = MultiChannelAcquisitionSim(fourpi_state(a['psf'], a.get('work')), H=side, W=side, seed=self.seed, dev=device,
                                              work=a['work'], psf_state_angle1=pa1, **sim)
        self.T = int(getattr(self.sim, 'T', 6))
        self.smp = {k: (tuple(v) if isinstance(v, list) else v) for k, v in a.get('sample', {}).items()}
        self.n_planes = self.T * (4 if self.input == 'stacked' else 1)

    def window_frames(self, scene):
        """Return the window input planes [B, n_planes, H, W] (float32)."""
        return scene['frames'].float()

    def window_rn2(self, scene):
        """Registered read-noise variance map matching window_frames: [B, H, W] ('sum') or [B, T*C, H, W] ('stacked')."""
        if 'rn2_det' in scene:
            return scene['rn2_det']
        img = scene['img']
        B, T_, C_, H, Wd = img.shape
        dev = img.device
        if scene.get('rn2') is not None:
            rn2_4ch = scene['rn2'].to(device=dev, dtype=torch.float32)
        else:
            rn2_val = float(self.smp.get('rn', 1.14)) ** 2 + float(self.smp.get('offerr', 0.2)) ** 2
            rn2_4ch = torch.full((B, C_, H, Wd), rn2_val, device=dev, dtype=torch.float32)
        reg = self.register_stack(rn2_4ch[:, None], scene)[:, 0]
        if self.input == 'sum':
            out = reg.sum(1)
        else:
            out = reg[:, None].expand(B, T_, C_, H, Wd).reshape(B, T_ * C_, H, Wd)
        scene['rn2_det'] = out
        return out

    # ------------------------------------------------------------------ scenes
    def _reseed(self, s):
        s_i = int(s) % (1 << 63)
        self.sim.g.manual_seed(s_i)
        self.sim.g_reg.manual_seed((int(s) + 7919) % (1 << 63))
        self.sim._cpu_rng = np.random.default_rng(s_i)

    def batch_scene(self, B=None):
        with torch.no_grad():
            S = self.sim.sample(B=B or self.batch, det=False, **self.smp)
            st = self.register_stack(S['img'], S)
            if self.need_bg:
                bst = self.register_stack(S['bgmap'].expand_as(S['img']), S)
                if self.input == 'sum':
                    S['frames'], S['bg'] = st.sum(2), bst.sum(2)
                else:
                    b, t, c, h, w = st.shape
                    S['frames'], S['bg'] = st.reshape(b, t*c, h, w), bst.reshape(b, t*c, h, w)
            else:
                if self.input == 'sum':
                    S['frames'] = st.sum(2)
                else:
                    b, t, c, h, w = st.shape
                    S['frames'] = st.reshape(b, t*c, h, w)
                S['bg'] = None
            S['det_in'] = st.sum(2)
            S['nb'] = S['img'].shape[0]
        return S

    def scenes(self, n, seed=None):
        self._reseed(self.seed if seed is None else seed)
        for _ in range(n):
            yield self.batch_scene()

    def training_scenes(self, n, start=0, mix=1):
        """each absolute update owns its stream (resumable from a saved step), as Sim6.training_scenes; mix must be 1 (one wide
        preset: every scene draws all variations)"""
        if mix != 1:
            raise ValueError('Sim4Pi: mix_presets 1 (the wide preset draws every variation per scene)')
        for step in range(start, start + n):
            self._reseed(self.seed + 0x517cc1b7 + step*0x9e3779b1)
            yield self.batch_scene()

    def register_stack(self, X, S):
        """[B, T, C, H, W] channel crops -> [B, T, C, H, W] in ch0 coordinates (single batched grid_sample across all B & C)."""
        B, T_, C_, H, Wd = X.shape
        dev = X.device
        if 'ci' in S and self.sim._reg_ci is not None and C_ > 1:
            xx = self.sim._grid_xx if (H == self.sim.H and Wd == self.sim.W) else torch.arange(Wd, device=dev, dtype=torch.float32)[None].expand(H, Wd)
            yy = self.sim._grid_yy if (H == self.sim.H and Wd == self.sim.W) else torch.arange(H, device=dev, dtype=torch.float32)[:, None].expand(H, Wd)
            xxb = xx[None] + S['ox'][:, None, None]                                                # [B, H, W]
            yyb = yy[None] + S['oy'][:, None, None]                                                # [B, H, W]
            xc, yc = self.sim._map_all_channels(S['ci'], xxb, yyb)                                 # [B, H, W, C]
            # Channels 1..C-1 -> one single batched grid_sample of size B*(C-1)*T_!
            gx = (xc[..., 1:] - S['origin'][:, None, None, 1:, 0]) / (Wd - 1) * 2 - 1              # [B, H, W, C-1]
            gy = (yc[..., 1:] - S['origin'][:, None, None, 1:, 1]) / (H - 1) * 2 - 1
            grid = torch.stack([gx, gy], -1).permute(0, 3, 1, 2, 4)                                # [B, C-1, H, W, 2]
            grid = grid[:, None].expand(B, T_, C_ - 1, H, Wd, 2).reshape(B * T_ * (C_ - 1), H, Wd, 2)
            inp = X[:, :, 1:].float().reshape(B * T_ * (C_ - 1), 1, H, Wd)
            warped = F.grid_sample(inp, grid, mode='bilinear', padding_mode='border', align_corners=True).reshape(B, T_, C_ - 1, H, Wd)
            return torch.cat([X[:, :, :1].float(), warped], dim=2)
        yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(Wd, device=dev, dtype=torch.float32), indexing='ij')
        out = X.clone()
        for cname in set(S['cell']):
            bi = [b for b, cn in enumerate(S['cell']) if cn == cname]
            bt = torch.tensor(bi, device=dev, dtype=torch.long)
            Bc = len(bi)
            reg = self.sim.reg[cname]
            xxb = xx[None] + S['ox'][bt, None, None]
            yyb = yy[None] + S['oy'][bt, None, None]
            for c in range(1, C_):
                xc, yc = reg(c, xxb, yyb)
                gx = (xc - S['origin'][bt, c, 0, None, None]) / (Wd - 1) * 2 - 1
                gy = (yc - S['origin'][bt, c, 1, None, None]) / (H - 1) * 2 - 1
                grid = torch.stack([gx, gy], -1)[:, None].expand(Bc, T_, H, Wd, 2).reshape(Bc * T_, H, Wd, 2)
                inp = X[bt, :, c:c + 1].float().reshape(Bc * T_, 1, H, Wd)
                out[bt, :, c] = F.grid_sample(inp, grid, mode='bilinear', padding_mode='border', align_corners=True).reshape(Bc, T_, H, Wd)
        return out

    # ------------------------------------------------------------------ labels / targets (Sim6 interface)
    def labels(self, scene):
        g, h = scene['gt'], self.halo
        side = scene['frames'].shape[-1]
        Ni = g['T'].sum(2) if self.photon_label == 'detected' else g['Nt']
        n = Ni.sum(1)
        onf = g['q'].sum(1)
        xr, yr = g['x'].round(), g['y'].round()
        keep = (xr >= h) & (xr < side - h) & (yr >= h) & (yr < side - h) & (n >= self.min_phot) & (onf >= self.min_on)
        fov = g['b'][keep].long()
        xi, yi = xr[keep].long().clamp(0, side - 1), yr[keep].long().clamp(0, side - 1)
        out = dict(fov=fov, x=g['x'][keep], y=g['y'][keep], z=g['z'][keep], N=n[keep], Ni=Ni[keep], onf=onf[keep],
                   gi=torch.nonzero(keep)[:, 0].float())
        if scene.get('bg') is not None:
            bgr = scene['bg'].reshape(scene['bg'].shape[0], self.T, -1, side, side).sum(2)      # registered sum per frame [B, T, H, W]
            out['bg'] = bgr.sum(1)[fov, yi, xi]
            out['bgi'] = bgr[fov, :, yi, xi]
        if scene.get('rn2') is not None:
            rdet = self.window_rn2(scene)
            rsum = rdet if self.input == 'sum' else rdet.reshape(rdet.shape[0], self.T, -1, side, side)[:, 0].sum(1)
            out['rn2'] = rsum[fov, yi, xi]
        else:
            out['rn2'] = torch.full_like(out['N'], 4*(self.smp.get('rn', 1.14)**2 + self.smp.get('offerr', 0.2)**2))
        if self.photon_label == 'detected':
            out['N_model'] = g['Nt'][keep].sum(1)
        return out

    pad = staticmethod(SimWindow.pad)

    def supervised_grid(self, tensor):
        h = self.halo
        return tensor[..., h:-h, h:-h] if h else tensor

    def angles(self, scene):
        B = scene['frames'].shape[0]
        a = torch.tensor([0, 0, 0, 1, 1, 1], device=scene['frames'].device)
        if self.input == 'stacked':
            a = a.repeat_interleave(4)
        return a[None].expand(B, -1).long()

    def make(self, scene, return_rn=False):
        lab = self.labels(scene)
        frames = scene['frames'].float()
        act, p = self.pad(lab, len(frames))
        xyz = torch.stack([p['x'], p['y'], p['z']], -1)
        inp = (frames, self.window_rn2(scene)) if return_rn else frames
        return inp, build_targets(act, xyz, p['bg'], p['N'])

    # ------------------------------------------------------------------ joint-solve helpers
    def native_centres(self, scene, b, cx, cy):
        """detections of scene windows b at integer ch0 pixels (cx, cy) -> mxy [n, C, 2] (channel-crop position of the candidate
        pixel through the nominal map), ctr = round(mxy) (long), doff = mxy - ctr (ChannelFront.patches geometry)"""
        C = self.sim.C; n = len(b); dev = cx.device
        if n == 0:
            z0 = torch.zeros(0, C, 2, device=dev)
            return z0, z0.long(), z0
        if 'ci' in scene and self.sim._reg_ci is not None:
            X = cx.float() + scene['ox'][b]
            Y = cy.float() + scene['oy'][b]
            xc, yc = self.sim._map_all_channels(scene['ci'][b], X, Y)                              # [n, C]
            mxy = torch.stack([xc - scene['origin'][b, :, 0], yc - scene['origin'][b, :, 1]], -1)  # [n, C, 2]
            ctr = torch.round(mxy)
            return mxy, ctr.long(), mxy - ctr
        mxy = torch.zeros(n, C, 2, device=dev)
        for cname in set(scene['cell']):
            me = torch.tensor([scene['cell'][int(i)] == cname for i in range(len(scene['cell']))], device=dev)[b]
            if not me.any(): continue
            reg = self.sim.reg[cname]
            X = cx[me].float() + scene['ox'][b[me]]; Y = cy[me].float() + scene['oy'][b[me]]
            for c in range(C):
                xc, yc = reg(c, X, Y)
                mxy[me, c, 0] = xc - scene['origin'][b[me], c, 0]; mxy[me, c, 1] = yc - scene['origin'][b[me], c, 1]
        ctr = torch.round(mxy)
        return mxy, ctr.long(), mxy - ctr

    def native_grids(self, scene):
        """[B, C, H, W, 2] grid_sample grids: every native pixel of channel c -> its ch0 scene position (forward map), normalised"""
        img = scene['img']; B, _, C, H, Wd = img.shape; dev = img.device
        yy = self.sim._grid_yy if (H == self.sim.H and Wd == self.sim.W) else torch.arange(H, device=dev, dtype=torch.float32)[:, None].expand(H, Wd)
        xx = self.sim._grid_xx if (H == self.sim.H and Wd == self.sim.W) else torch.arange(Wd, device=dev, dtype=torch.float32)[None].expand(H, Wd)
        if 'ci' in scene and getattr(self.sim, '_reg_cf', None) is not None and C > 1:
            ci_idx = scene['ci']                                                                   # [B]
            norm = self.sim._reg_norm[ci_idx].view(B, 1, 1, 1, 4)                                  # [B, 1, 1, 1, 4]
            xc = xx[None, None] + scene['origin'][:, :, 0, None, None]                             # [B, C, H, W]
            yc = yy[None, None] + scene['origin'][:, :, 1, None, None]
            # ch0: identity map
            x0_0 = (xc[:, :1] - scene['ox'][:, None, None, None]) / (Wd - 1) * 2 - 1
            y0_0 = (yc[:, :1] - scene['oy'][:, None, None, None]) / (H - 1) * 2 - 1
            g0 = torch.stack([x0_0, y0_0], -1)                                                     # [B, 1, H, W, 2]
            # ch1..C-1: batched forward polynomial map
            u = (xc[:, 1:] - norm[..., 0]) / norm[..., 2]                                          # [B, C-1, H, W]
            v = (yc[:, 1:] - norm[..., 1]) / norm[..., 3]
            if self.sim._reg_order == 2:
                feats = torch.stack([torch.ones_like(u), v, v * v, u, u * v, u * u], -1)
            elif self.sim._reg_order == 1:
                feats = torch.stack([torch.ones_like(u), v, u], -1)
            else:
                feats = torch.stack([u ** i * v ** j for i in range(self.sim._reg_order + 1)
                                     for j in range(self.sim._reg_order + 1 - i)], -1)
            cf = self.sim._reg_cf[ci_idx]                                                          # [B, C-1, F, 2]
            xy0 = torch.einsum('bchwf,bcfk->bchwk', feats, cf)                                     # [B, C-1, H, W, 2]
            gx = (xy0[..., 0] - scene['ox'][:, None, None, None]) / (Wd - 1) * 2 - 1
            gy = (xy0[..., 1] - scene['oy'][:, None, None, None]) / (H - 1) * 2 - 1
            return torch.cat([g0, torch.stack([gx, gy], -1)], dim=1)
        G = torch.zeros(B, C, H, Wd, 2, device=dev)
        for b in range(B):
            reg = self.sim.reg[scene['cell'][b]]
            for c in range(C):
                x0, y0 = reg.fwd(c, xx + scene['origin'][b, c, 0], yy + scene['origin'][b, c, 1])
                G[b, c, ..., 0] = (x0 - scene['ox'][b])/(Wd - 1)*2 - 1; G[b, c, ..., 1] = (y0 - scene['oy'][b])/(H - 1)*2 - 1
        return G

    def own_images(self, scene, gi, ctr, P=15):
        """noiseless own image of GT emitters gi (indices into scene['gt']) in the native P x P patches centred at ctr [n, C, 2]
        (long, channel-crop px) -> [n, T, C, P, P] (photoelectrons; uses cached g_own from sample() when available)."""
        from simcode.psf import fourpi_component
        sim, G = self.sim, scene['gt']
        dev = ctr.device; n = len(gi); C = sim.C; T_ = sim.T; h = P//2; Pl = sim.P; hl = Pl//2
        out = torch.zeros(n, T_, C, P, P, device=dev)
        if n == 0: return out
        if 'g_own' in G:
            o = torch.arange(P, device=dev) - h
            rx = torch.round(G['lx'][gi]).long(); ry = torch.round(G['ly'][gi]).long()
            g_all = G['g_own'][gi]                                                                 # [n, nA, C, Pl, Pl]
            nt_tc = G.get('Nt_tc')
            angs = sorted(set(sim.ang))
            ni = torch.arange(n, device=dev)[:, None, None]
            for c in range(C):
                sx = (ctr[:, c, 0] - rx[:, c])[:, None] + o[None] + hl
                sy = (ctr[:, c, 1] - ry[:, c])[:, None] + o[None] + hl
                vx = (sx >= 0) & (sx < Pl); vy = (sy >= 0) & (sy < Pl)
                msk = (vy[:, :, None] & vx[:, None, :]).float()
                iy_c = sy.clamp(0, Pl - 1)[:, :, None]; ix_c = sx.clamp(0, Pl - 1)[:, None, :]
                for ai, a in enumerate(angs):
                    gimg = g_all[:, ai, c][ni, iy_c, ix_c] * msk
                    for t in [t for t in range(T_) if sim.ang[t] == a]:
                        nt_t = nt_tc[gi, t, c, None, None] if nt_tc is not None else G['Nt'][gi, t, None, None]
                        out[:, t, c] = nt_t * gimg
            return out
        bi = G['b'][gi]; o = torch.arange(P, device=dev) - h
        lx, ly, z = G['lx'][gi], G['ly'][gi], G['z'][gi]
        for li in range(len(sim.luts)):
            me = scene['scene']['lut_i'][bi] == li
            if not me.any(): continue
            k = torch.nonzero(me)[:, 0]; lut = sim.luts[li]
            for c in range(C):
                rx, ry = torch.round(lx[k, c]), torch.round(ly[k, c])
                pos = torch.stack([lx[k, c] - rx, ly[k, c] - ry, z[k]], 1)
                comps = {0: [fourpi_component(lut, q, c, pos) for q in range(3)]}
                if sim.luts_a1 is not None:
                    comps[1] = [fourpi_component(sim.luts_a1[li], q, c, pos) for q in range(3)]
                sx = (ctr[k, c, 0] - rx.long())[:, None] + o[None] + hl; sy = (ctr[k, c, 1] - ry.long())[:, None] + o[None] + hl
                vx = (sx >= 0) & (sx < Pl); vy = (sy >= 0) & (sy < Pl)
                ix = (torch.arange(len(k), device=dev)[:, None, None], sy.clamp(0, Pl - 1)[:, :, None], sx.clamp(0, Pl - 1)[:, None, :])
                msk = (vy[:, :, None] & vx[:, None, :]).float()
                for a in sorted(set(sim.ang)):
                    inc, cr, cim = comps[a if a in comps else 0]
                    ph = (G['Phi'][gi][k] + (G['delta'][gi][k] if a else 0.0))[:, None, None]
                    gimg = (inc + torch.cos(ph)*cr - torch.sin(ph)*cim)[ix]*msk
                    for t in [t for t in range(T_) if sim.ang[t] == a]:
                        nt_t = G['Nt_tc'][gi][k, t, c, None, None] if 'Nt_tc' in G else G['Nt'][gi][k, t, None, None]
                        out[k, t, c] = nt_t*gimg
        return out


def scene_source(args_json, seed, batch, **kw):
    """the scene source of a live args json: Sim4Pi for a 4Pi json (scene 'fourpi'), else widefield SimWindow"""
    if is_fourpi(args_json):
        return Sim4Pi(args_json, seed, batch, **kw)
    return SimWindow(args_json, seed, batch, **kw)


# per-angle (photoselected) 4Pi PSF of NPC Cell07, model Ct (analysis/fourpi_psf_angle, RESULT 2026-11-27): to be used ONLY with delta 2.85 deg
# and coherence 1.221 (the production -13.9 deg stood in for the missing photoselection)
PSF_ANGLE = ('/mnt/data/dmdsf/simcode2_out/fourpi_psf_angle/psf/NPC_pol_angCt_a0.json', '/mnt/data/dmdsf/simcode2_out/fourpi_psf_angle/psf/NPC_pol_angCt_a1.json')
DELTA_ANGLE_DEG, COH_ANGLE = 2.846, 1.2209
# photoselected background (RESULT 2026-11-27, NPC): log(angle-1 / angle-0 level) per channel (pol-0 = channels 0, 2; pol-1 = 1, 3)
BG_ANGLE_LR = (math.log(0.36/0.45), math.log(0.99/0.91), math.log(0.43/0.53), math.log(1.13/1.05))


def wide_preset(psf, work, input='sum', psf_angle1=None, coh=1.3, delta_deg=None):
    """the wide 4Pi preset (DESIGN_4PI_v2 section 2) as a live args dict. psf_angle1: the second SIM angle's PSF (per-angle,
    photoselected PSF: then delta_deg is the PSF's fitted offset and the per-angle background shift is drawn). The coherence factor
    range of the PSF bank keeps its placement relative to the real in-situ contrast coh: (0.75, 1.4) x coh / 1.3 (coh 1.3: the original
    range; per-angle PSF coh 1.221: (0.70, 1.32)); the 4Pi offset delta is drawn in delta_deg +- 4 deg (default -12 +- 4, the original)."""
    sc = coh/1.3
    sample = dict(dens=[0.03, 0.8], zr=[-0.5, 0.5], F_med=450.0, F_sd=0.6, F_rng=[60.0, 6000.0], p_through=0.5,
                  bg_rng=[0.5, 2.0], rn=1.14, offerr=0.2)
    if delta_deg is not None:
        sample['delta_rng'] = [delta_deg - 4.0, delta_deg + 4.0]
    if psf_angle1:
        sample.update(bg_angle_lr=list(BG_ANGLE_LR), bg_angle_scale=[-0.5, 1.5])
    out = dict(scene='fourpi', psf=psf, work=work, input=input, min_on=1.0,
               sim=dict(n_psf=6, gamma_rng=[round(0.75*sc, 3), round(1.4*sc, 3)], reg_shift_sd=0.05, reg_lin_sd=0.02, phase_field_deg=60.0,
                        zlut=[-0.6, 0.6]),
               sample=sample,
               _note='4Pi wide preset (DESIGN_4PI_v2 section 2): densest measured NPC tile 0.62 candidates / um^2 / window; coherence bank '
                     f'(0.75, 1.4) x coh / 1.3 around the in-situ contrast coh {coh}' + (
                         f'; per-angle PSF ({psf_angle1}) with delta {delta_deg} +- 4 deg and photoselected background' if psf_angle1 else ''))
    if psf_angle1:
        out['psf_angle1'] = psf_angle1
    return out
