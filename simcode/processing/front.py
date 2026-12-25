"""Unified widefield pass-1 front-end: DetectorNet (offset-aware candidate merging + optional per-photon-bin sigma_scale)
+ 0-parameter physics JointIntensitySolve (pass-0 IRLS + empirical-Bayes residual WLS + exact sandwich variance).

Supports any window length T = net.window (any number of excitation pattern frames per cycle).
No Stage-2 weights are required — only DetectorNet weights + PSF calibration (optional int_cfg JSON/dict can override
p_joint, bg_poly, residual_sigma, lam_max, huber_tau, allow_neg_trough, or psf).
"""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from simcode.processing.common import region

DET_CAND_PMIN = 0.2
PHOT_RATIO = 0.70          # detected / model photons at typical TIRF heights (scaled in pattern estimation)


def read_paths(filename, keys):
    """Preserve existing cwd-relative paths and resolve other paths beside the declaring JSON."""
    source = Path(filename)
    cfg = json.loads(source.read_text())
    for key in keys:
        if cfg.get(key):
            path = Path(cfg[key])
            local = source.parent / path
            cfg[key] = str((path if path.exists() else local).resolve())
    return cfg


def intensity_config(filename):
    """Read an optional intensity-solve config JSON, resolving any file paths ('psf', 'calib', 'base', 'weights', 'meta')."""
    return read_paths(filename, ('psf', 'calib', 'base', 'weights', 'meta'))


class WidefieldFront:
    """Single widefield pass-1 front-end combining DetectorNet and JointIntensitySolve (0-param WLS, IntensityUNet, or the experimental ResidWLSNet)."""

    def __init__(self, weights, int_cfg=None, meta=None, dev='cuda', px_nm=108.33, rule=None, sigma_scale=None,
                 window_step=None, calib=None):
        from simcode.detector import infer, sigma_scale as SS
        self.net, self.meta = infer.load_model(weights, meta, dev)
        self.SS = SS
        self.sscale = SS.load(sigma_scale) if sigma_scale else None
        self.infer, self.dev, self.px_nm = infer, dev, px_nm
        self.rule, self.rule_kw = infer.parse_rule(rule)
        self.T = int(self.net.window)
        self.window_step = int(window_step) if window_step is not None else max(1, self.T // 2)
        unets = [getattr(self.net, k, None) for k in ('unet_shared', 'unet_combiner')]
        self.stride = max((2 ** len(u.encoders) for u in unets if u is not None), default=4)

        C = {}
        if int_cfg is not None:
            C = intensity_config(int_cfg) if isinstance(int_cfg, (str, os.PathLike)) else dict(int_cfg)
        mode = str(C.get('mode', 'physics'))
        if mode == 'emitter_net':
            raise ValueError("WidefieldFront intensity mode 'emitter_net' (FullEmitterIntNet) was removed on 2026-12-07; "
                             "use 'intensity_unet', 'framewise_int', 'resid_wls', or 'physics'")
        if mode not in ('physics', 'resid_wls', 'intensity_unet', 'framewise_int'):
            raise ValueError(f"WidefieldFront intensity mode {mode!r}: expected 'physics', 'resid_wls', 'intensity_unet', or 'framewise_int'")
        self.cfg = dict(
            mode=mode,
            bg_poly=int(C.get('bg_poly', 1)),
            residual_sigma=float(C.get('residual_sigma', 1.5)),
            lam_max=float(C.get('lam_max', 20.0)),
            huber_tau=float(C.get('huber_tau', 3.5)),
            p_joint=float(C.get('p_joint', 0.5)),
            allow_neg_trough=bool(C.get('allow_neg_trough', True)),
        )
        if C.get('weights'):
            self.cfg['weights'] = str(C['weights'])
        psf_path = calib or C.get('psf') or C.get('calib')
        if psf_path:
            self.cfg['psf'] = str(psf_path)
        self.p_joint = self.cfg['p_joint']
        self.C = None
        self.JFc = None
        self.int_net = None
        self.int_meta = None
        self.tmpl = None
        self.stats = dict(n_unconverged=0, n=0, n_lowp=0)

        if mode == 'framewise_int':
            from simcode.intensity_solve.emitter_net import load_intensity_net
            self.int_net, self.int_meta = load_intensity_net(C['weights'], C.get('meta'), dev=dev)
        elif psf_path is not None:
            if mode in ('physics', 'resid_wls'):
                from simcode.intensity_solve import widefield as WF
                self.C = WF.JointIntensitySolve(
                    T=self.T,
                    bg_poly=self.cfg['bg_poly'],
                    residual_sigma=self.cfg['residual_sigma'],
                    lam_max=self.cfg['lam_max'],
                    huber_tau=self.cfg['huber_tau'],
                ).to(dev).eval()
                self.JFc = self.C.make_fitter(psf_path, S=self.C.S, bg_poly=self.C.K, n_irls0=self.C.n_irls0, device=dev)
            if mode in ('resid_wls', 'intensity_unet'):
                from simcode.intensity_solve.emitter_net import load_intensity_net
                self.int_net, self.int_meta = load_intensity_net(C['weights'], C.get('meta'), dev=dev)
                if mode == 'intensity_unet':
                    from simcode.intensity_solve import templates as PI
                    self.tmpl = PI.PSFTemplate(psf_path, P=self.int_net.P, device=dev)

    def _detector_forward(self, frames):
        """Run DetectorNet; for framewise_int also return shared per-frame U-Net features [B, T, C_s, H, W] from the same pass."""
        if self.cfg['mode'] == 'framewise_int':
            B, T, H, W = frames.shape
            sf = self.net.unet_shared(self.net.prepare_input(frames).reshape(B * T, 1, H, W))
            out = self.net.to_global_coords(self.net.apply_output_scaling(self.net.head(self.net.unet_combiner(sf.reshape(B, -1, H, W)))))
            return out, sf.reshape(B, T, -1, H, W).detach()
        return self.net(frames), None

    def _solve_intensities(self, frames, bgA, p_map, d, d_raw, rn2, S_feats=None):
        n = len(d['b']); dev = frames.device; T = frames.shape[1]
        if self.cfg['mode'] == 'framewise_int':
            from simcode.intensity_solve import hybrid_int as HI
            B, _, H, W = frames.shape
            b = d['b'].long()
            x = d['x'].float(); y = d['y'].float()
            cx = torch.round(x).long(); cy = torch.round(y).long()
            ctr = torch.stack([cx, cy], 1)
            off = torch.stack([x - cx.float(), y - cy.float()], 1)
            lsig = torch.log(torch.stack([d['sx'], d['sy']], 1).float().clamp(min=1e-4))
            p = d['p'].float()
            det = dict(b=b, ctr=ctr, off=off, lsig=lsig, p=p, splat=HI.splat_map(B, H, W, b, ctr, p))
            rn2b = rn2[None].expand(B, H, W) if rn2.ndim == 2 else rn2
            fd, ho = self.int_net(frames, rn2b, det, S_feats)
            bg_t = fd['bg'][b, :, cy.clamp(0, H - 1), cx.clamp(0, W - 1)].float()
            return ho['I'][:, :, 0].float(), ho['L'].float(), bg_t, ho['Cpl'].float()
        if self.cfg['mode'] == 'intensity_unet':
            det_all = {k: d_raw[k] for k in ('b', 'x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz')}
            o = self.int_net(frames, det_all, p_map, self.tmpl, cand=det_all, rn2=rn2)
            return o['I'].float(), o['L'].float(), o['bg_t'].float(), None
        hi = d['p'] >= self.p_joint
        ih = torch.nonzero(hi)[:, 0]; il = torch.nonzero(~hi)[:, 0]
        I = torch.zeros(n, T, device=dev); L = torch.zeros(n, T, T, device=dev); bg_t = torch.zeros(n, T, device=dev)
        rn2b = rn2[None].expand(frames.shape[0], *rn2.shape)
        det = {k: d_raw[k][ih] for k in ('b', 'x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz')}
        o = self.C(frames, bgA, det, self.JFc, rn2b, extra=True)
        self.stats['n_unconverged'] += o['n_unconverged']
        if self.cfg['mode'] == 'resid_wls' and len(ih):
            from simcode.intensity_solve import irls as JI
            g, _, _ = JI.stamps(self.JFc.tmpl, det['x'], det['y'], det['z'], None, frames.shape[-2:])
            ro = self.int_net(frames, det, o, g)
            I[ih] = ro['I'].float(); L[ih] = ro['L'].float(); bg_t[ih] = ro['bg_t'].float()
        else:
            I[ih] = o['I'].float(); L[ih] = o['L'].float(); bg_t[ih] = o['bg_t'].float()
        if len(il):
            Io, vo = self.C.own_readout(o, frames, d['b'][il], d['x'][il], d['y'][il], d['z'][il], self.JFc)
            I[il] = Io; L[il] = torch.diag_embed(vo.clamp(min=1e-6).sqrt())
            _, _, H, W = frames.shape
            cx = torch.round(d['x'][il].float()).long().clamp(0, W - 1)
            cy = torch.round(d['y'][il].float()).long().clamp(0, H - 1)
            bg_t[il] = o['fitted_bg'][d['b'][il], :, cy, cx].float()
        self.stats['n_lowp'] += int(len(il))
        return I, L, bg_t, None

    @staticmethod
    def _extract_bgA(out, frames):
        bgA = out[:, 0, 4]
        if bgA.shape[-2:] != frames.shape[-2:]:
            s = bgA.shape[-1] // frames.shape[-1]
            bgA = torch.nn.functional.avg_pool2d(bgA[:, None], s)[:, 0]
        return bgA

    @torch.no_grad()
    def intensities(self, frames, d, d_raw, ctx):
        """Per-frame intensity read-out (0-param WLS, ResidWLSNet, IntensityUNet, or FramewiseIntNet)."""
        if self.C is None and self.int_net is None:
            raise NotImplementedError('WidefieldFront requires calib (or int_cfg with psf) unless intensities() is overridden')
        bgA = (ctx.get('bgA') if ctx.get('bgA') is not None else ctx.pop('_bgA', None)) if isinstance(ctx, dict) else None
        p_map = (ctx.get('p_map') if ctx.get('p_map') is not None else ctx.pop('_p_map', None)) if isinstance(ctx, dict) else None
        S_feats = (ctx.get('S_feats') if ctx.get('S_feats') is not None else ctx.pop('_S_feats', None)) if isinstance(ctx, dict) else None
        mode = self.cfg['mode']
        if bgA is None or (mode == 'intensity_unet' and p_map is None) or (mode == 'framewise_int' and S_feats is None):
            out, sf = self._detector_forward(frames)
            if bgA is None:
                bgA = self._extract_bgA(out, frames)
            if p_map is None:
                p_map = out[:, 0, 0]
            if S_feats is None:
                S_feats = sf
        self.stats['n'] += len(d['b'])
        d = dict(d)
        I, L, bg_t, Cpl = self._solve_intensities(frames, bgA, p_map, d, d_raw, ctx['rn2'], S_feats=S_feats)
        d['Ni'] = I; d['L'] = L
        d['sNi'] = (L * L).sum(-1).sqrt()
        d['bg_t'] = bg_t
        if Cpl is not None:
            d['C'] = Cpl
        return d

    @torch.no_grad()
    def run_chunk(self, movie, cal, f0, f1, crop=(5, 5, 110), margin=5, pad=None, batch=16, timing=None):
        dev = self.dev; T = self.T; step = self.window_step
        if pad is None:
            pad = 2 * T
        timing = timing if timing is not None else {}
        sync = (lambda: torch.cuda.synchronize()) if str(dev).startswith('cuda') else (lambda: None)
        X0, Y0, S = region(movie, crop, margin)
        pad_s = (-S) % self.stride
        own0, own1 = f0, min(f1, movie.n)
        l0 = max(f0 - pad, 0) // T * T; l1 = min(own1 + pad, movie.n)
        t_ = time.time()
        mov = movie.read(l0, l1, Y0, X0, S)
        off = torch.tensor(cal['offset'][Y0:Y0 + S, X0:X0 + S], device=dev)
        frames = (torch.tensor(mov, device=dev) - off) * cal['gain']
        if pad_s:
            frames = torch.nn.functional.pad(frames[:, None], (0, pad_s, 0, pad_s), mode='replicate')[:, 0]
        sync(); timing['read'] = timing.get('read', 0) + time.time() - t_
        F = frames.shape[0]
        starts = list(range(0, F - T + 1, step))
        x0c, y0c, szc = crop
        zpx = 1e3 / cal.get('px_nm', self.px_nm)
        zfocus = float(cal['focus'])
        tc_mid = 0.5 * (T - 1)
        tc_lo, tc_hi = tc_mid - 0.5 * step, tc_mid + 0.5 * step
        rows = []
        rn2_t = torch.tensor(cal['rn2'][Y0:Y0 + S, X0:X0 + S], device=dev)
        if pad_s:
            rn2_t = torch.nn.functional.pad(rn2_t[None, None], (0, pad_s, 0, pad_s), mode='replicate')[0, 0]
        ctx = dict(rn2=rn2_t, X0=X0, Y0=Y0)
        t_net = time.time()
        for bi in range(0, len(starts), batch):
            st = starts[bi:bi + batch]
            x = torch.stack([frames[s0:s0 + T] for s0 in st])
            out, S_feats = self._detector_forward(x)
            batch_ctx = dict(ctx, bgA=self._extract_bgA(out, x), p_map=out[:, 0, 0], S_feats=S_feats)
            d = self.infer.window_rows(out, DET_CAND_PMIN, self.rule, self.rule_kw, model=self.net)
            d_raw = d
            if self.sscale is not None:
                d = self.SS.apply(self.sscale, d)
            if len(d['b']):
                d = self.intensities(x, d, d_raw, batch_ctx)
            b = d['b']
            if len(b) == 0:
                continue
            I = d['Ni']
            Ip = I.clamp(min=0)
            tc = (Ip * torch.arange(T, device=dev).float()[None]).sum(1) / Ip.sum(1).clamp(min=1e-3)
            ws = (torch.tensor(st, device=dev) + l0)[b]
            central = (tc >= tc_lo) & (tc < tc_hi)
            central |= (ws == l0) & (tc < tc_lo)
            central |= (ws == l0 + starts[-1]) & (tc >= tc_hi)
            gx, gy = d['x'] + X0, d['y'] + Y0
            inside = (gx >= x0c) & (gx < x0c + szc) & (gy >= y0c) & (gy < y0c + szc)
            fabs = ws.float() + tc
            out_m = central & inside & (fabs >= own0) & (fabs < own1)
            n = len(b); z0 = torch.zeros(n, device=dev)
            L = d['L'] if d.get('L') is not None else torch.diag_embed(d['sNi'])
            bgf = d['bg_t'].mean(1) if d.get('bg_t') is not None else d['bg'] / T
            r = dict(wstart=ws, x=gx, y=gy, sx=d['sx'], sy=d['sy'], z=(d['z'] - zfocus) * zpx, sz=d['sz'] * zpx, bzx=z0, bzy=z0, p=d['p'],
                     phot=I.sum(1), phot_t=I, I=I, sI=L.square().sum(-1).sqrt(), bg=bgf, L=L, C=torch.zeros(n, T, 2, device=dev),
                     out=out_m, tc=tc, frame=fabs, x_det=d.get('x_det', d['x']) + X0, y_det=d.get('y_det', d['y']) + Y0,
                     N_net=d['N'], sN_net=d['sN'])
            if 'C' in d:
                r['C'] = d['C']
                r['sI'] = (L.square().sum(-1) + d['C'].square().sum(-1)).sqrt()
            rows.append({k_: v.float() if v.is_floating_point() else v for k_, v in r.items()})
        if rows:
            R = {key: torch.cat([r[key] for r in rows]).cpu().numpy() for key in rows[0]}
            R['wstart'] = R['wstart'].astype(np.int64)
        else:
            scalars = 'x y sx sy z sz bzx bzy p phot bg tc frame x_det y_det N_net sN_net'.split()
            R = {key: np.empty(0, np.float32) for key in scalars}
            for key, shape in dict(phot_t=(T,), I=(T,), sI=(T,), L=(T, T), C=(T, 2)).items():
                R[key] = np.empty((0, *shape), np.float32)
            R.update(wstart=np.empty(0, np.int64), out=np.empty(0, bool))
        sync(); timing['net'] = timing.get('net', 0) + time.time() - t_net
        return R, dict(X0=X0, Y0=Y0, S=S, own=(own0, own1), loaded=(l0, l1))
