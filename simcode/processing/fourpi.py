"""Unified 4Pi-SIMCODE processing (4Pi-SIMFLUX and plain 4Pi).

Single unified front-end matching widefield SIMCODE v2:
  1. Detection (simcode.detector.DetectorNet) on registered 4-channel sum or stacked channels -> offset-aware merge + sigma_scale.
  2. Joint intensity solve (FourPiIntensityUNet WLS-free or FourPiJointIntensitySolve) -> K read-outs per frame & channel.
  3. SIM pattern estimation (4Pi-SIMFLUX; skipped for plain 4Pi) + spatiotemporal 4Pi phase field Phi_0(x, y, t).
  4. Explicit 4Pi 3D position solve (simcode.position_solve.fourpi.FourPiSolve) + optional structural period unwrapping.

Supports single-GPU or multi-GPU (--gpus 0 2) execution with a SINGLE sequential disk reader feeding all GPU workers
via zero-copy shared memory (avoiding spinning-HDD seek contention across files), and shards Stages A, C, D, and E
across all GPUs with exact deterministic single-GPU parity.
"""
import argparse
import json
import os
import queue
import threading
import time
import traceback
from multiprocessing import shared_memory
from types import SimpleNamespace

import numpy as np
import torch

from simcode.channels.front import nn_dist
from simcode.processing import fourpi_pattern_phase as PP
from simcode.position_solve.fourpi import FourPiSolve, kin_starts
from simcode.io.movie import Prefetch
from simcode.io.work import Units, atomic_json

dev = 'cuda'


def settings(c):
    """Processing settings of a resolved config: its 'fourpi' section + acquisition name."""
    return SimpleNamespace(**c['fourpi'], cell=c['name'])


def setup_of(c):
    from simcode.setups import get
    return get(c['setup'])


def _configure_cuda_backend():
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False


def context(c, device=None):
    """Load DetectorNet + FourPiJointIntensitySolve / FourPiIntensityUNet + sigma_scale + FourPiSolve on `device`."""
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve, lut_of, psf_use
    from simcode.detector.infer import load_base
    from simcode.detector.sigma_scale import load as load_scale
    d = dev if device is None else device
    f = c['fourpi']
    det_path = f.get('detector')
    if not det_path:
        raise ValueError(f"{c['name']}: fourpi.detector is required")
    if not f.get('psf'):
        raise ValueError(f"{c['name']}: fourpi.psf is required")
    A, _ = load_base(det_path, d)
    T = int(f['window'])
    if A.window not in (T, 4 * T):
        raise ValueError(f"{c['name']}: DetectorNet window {A.window} incompatible with fourpi.window={T}")
    vread_scalar = float(c['camera']['readnoise_e']) ** 2 + 0.2 ** 2
    vread_map = None
    if c['camera'].get('readnoise_map'):
        with np.load(c['camera']['readnoise_map']) as rf:
            rn_arr = (rf['readnoise_e'] if 'readnoise_e' in rf else rf['rn']).astype(np.float32)
        vread_map = torch.as_tensor(rn_arr ** 2 + 0.2 ** 2, device=d, dtype=torch.float32)
    lut = lut_of(f['psf'], dev=d, backend='sep')
    luts_angle = [lut, lut_of(f['psf_angle1'], dev=d, backend='sep')] if f.get('psf_angle1') else None
    J = FourPiJointIntensitySolve(
        T=T, P=int(f['patch']),
        solve=f.get('solve', 'field'),
        residual_sigma=float(f.get('residual_sigma', 1.5)),
        lam_max=float(f.get('lam_max', 20.0)),
        huber_tau=float(f.get('huber_tau', 3.5)),
        vread=vread_scalar,
        lut=lut,
        luts_angle=luts_angle,
        vread_map=vread_map,
    ).to(d).eval()
    cal = f.get('sigma_scale')
    pat0 = None
    if f.get('pattern') and f.get('pattern_ref'):
        with open(f['pattern_ref']) as fp:
            pat0 = json.load(fp)
    sv = FourPiSolve(lut, (('inc', 0.0),) * J.K, coh_scale=f['coh'], luts_angle=luts_angle,
                     **setup_of(c).solve_kw(c, None))
    use = psf_use(f['psf']) or {}
    for k in ('delta_deg', 'coh'):
        if k in use and abs(float(f.get(k, use[k])) - float(use[k])) > 1e-3:
            print(f"{c['name']}: WARNING fourpi.{k} = {f.get(k)} but PSF prescribes {use[k]}", flush=True)
    int_net = None
    if f.get('intensity_net'):
        from simcode.intensity_solve.fourpi_emitter_net import load_fourpi_intensity_net
        lin_ro = bool(f.get('linear_readout', False))
        dxy_sc = float(f.get('dxy_sigma_scale', 20.0))
        int_net, int_meta = load_fourpi_intensity_net(
            f['intensity_net'], dev=d, linear_readout=lin_ro, dxy_sigma_scale=dxy_sc,
        )
        if getattr(int_net, 'arch', '') in ('intensity_estim_4pi', 'framewise_int_4pi') and A.window == 4 * T:
            raise ValueError(f"{c['name']}: intensity_estim_4pi requires a summed-channel DetectorNet (window={T}), got stacked window={A.window}")
        if torch.cuda.is_available() and str(d).startswith('cuda'):
            int_net = int_net.to(memory_format=torch.channels_last)
        mode_tag = 'WLS-free' if getattr(int_net, 'wls_free', False) else 'WLS'
        if getattr(int_net, 'linear_readout', False):
            mode_tag += f'+lin(dxy*{getattr(int_net, "dxy_sigma_scale", 20.0):g})'
        print(f"{c['name']} [{d}]: loaded 4Pi intensity net {int_meta['arch']} ({mode_tag}) from {f['intensity_net']}", flush=True)
        sv.configure_for_net(int_net, use_wcan_lut=bool(f.get('use_wcan_lut', False)))
    M = dict(bg_start='auto', psf=f['psf'], psf_use=use, intensity_net=f.get('intensity_net'))
    return dict(A=A, J=J, int_net=int_net, meta=M, calib=load_scale(cal) if cal else None, stacked=(A.window == 4 * T),
                pat0=pat0, sv=sv, px_nm=c['optics']['pixel_um'] * 1000, dev=d,
                luts_use=[lut] if luts_angle is None else list(luts_angle),
                vread_arg=vread_map if vread_map is not None else vread_scalar)


class _DiskStream:
    """Stream large per-candidate arrays to temporary files and memory-map them back to avoid host RAM OOM."""

    def __init__(self, tmp_dir, prefix, disk_keys):
        self.tmp_dir = tmp_dir
        self.prefix = prefix
        self.disk_keys = set(disk_keys)
        self.fps = {}
        self.meta = {}
        self.paths = []
        os.makedirs(tmp_dir, exist_ok=True)

    def append(self, k, arr):
        arr = np.ascontiguousarray(arr)
        if k not in self.fps:
            p = os.path.join(self.tmp_dir, f'{self.prefix}_{k}.bin')
            self.paths.append(p)
            self.fps[k] = open(p, 'wb')
            self.meta[k] = [arr.dtype, arr.shape[1:], 0]
        self.fps[k].write(arr.tobytes())
        self.meta[k][2] += arr.shape[0]

    def finalize(self):
        out = {}
        for k, fp in self.fps.items():
            fp.close()
            dt, tail, n = self.meta[k]
            p = os.path.join(self.tmp_dir, f'{self.prefix}_{k}.bin')
            out[k] = np.memmap(p, dtype=dt, mode='r', shape=(n, *tail)) if n > 0 else np.zeros((0, *tail), dtype=dt)
        self.fps.clear()
        return out

    def cleanup(self):
        for fp in self.fps.values():
            try:
                fp.close()
            except OSError:
                pass
        self.fps.clear()
        for p in self.paths:
            try:
                os.remove(p)
            except OSError:
                pass
        self.paths.clear()


def _stage_a_keys(wls_free, field, is_fw4=False):
    if wls_free and is_fw4:
        return ('w', 'cx', 'cy', 'doff', 'Y', 'Lb', 'ah', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn', 'bgc')
    if wls_free:
        return ('w', 'cx', 'cy', 'doff', 'Y', 'Lb', 'Wsum', 'ah', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn', 'bgc')
    if field:
        return ('w', 'cx', 'cy', 'doff', 'Y', 'Lb', 'Wq', 'Wscale', 'Wsum', 'ah', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn', 'bgc')
    return ('w', 'cx', 'cy', 'doff', 'img', 'bt', 'Wp', 'ah', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn', 'bgc',
            'nb_dxy', 'nb_z', 'nb_doff', 'nb_shift', 'nb_have')


def _stage_a_chunk(raw, a0, fr, ctx, a, grids=None, on_host_consumed=None):
    """Run Stage A (camera e- conversion + registration + DetectorNet + intensity net/WLS) on one chunk `raw`.
    Calls `on_host_consumed()` immediately after `raw` has been copied to GPU memory (so shared-memory slots
    are freed before GPU network compute finishes)."""
    from simcode.intensity_solve import templates as PI, fourpi as J4
    A, J, calib, stacked = ctx['A'], ctx['J'], ctx['calib'], ctx['stacked']
    d = ctx.get('dev', dev)
    int_net = ctx.get('int_net')
    wls_free = bool(int_net is not None and getattr(int_net, 'wls_free', False))
    is_fw4 = bool(int_net is not None and getattr(int_net, 'arch', '') in ('intensity_estim_4pi', 'framewise_int_4pi'))
    field = (not wls_free) and (getattr(J, 'solve_mode', 'local') == 'field')
    sv = ctx['sv']
    P, XLIM, H, W, C = fr.P, fr.xlim, fr.H, fr.W, fr.C
    T = int(a.window); h = P // 2
    p_nb = getattr(a, 'p_nb', 0.3)
    jb = int(getattr(a, 'joint_batch', 4))
    if wls_free:
        jb = max(jb, 8)
    keys = _stage_a_keys(wls_free, field, is_fw4=is_fw4)
    acc = {k: [] for k in keys}
    luts_use = ctx.get('luts_use') or ([J.lut] if getattr(J, 'luts_angle', None) is None else list(J.luts_angle))
    with torch.no_grad():
        E = fr.to_e(raw)
        if on_host_consumed is not None:
            on_host_consumed()
        nW = E.shape[0] // T
        if nW == 0:
            return None
        rn2_det_base = None
        if getattr(A, 'use_rn', False):
            v4 = (J.vread_map if getattr(J, 'vread_map', None) is not None
                  else torch.full((C, H, W), float(J.vread), device=d, dtype=torch.float32)).to(device=d, dtype=torch.float32)
            w_ch = torch.as_tensor(fr.weights, device=d, dtype=torch.float32).view(1, C, 1, 1)
            if stacked:
                rn2_det_base = fr.registered_stack(v4[None] * w_ch)[0]                         # [C, H, W] (var scaled by w^2)
            else:
                rn2_det_base = fr.registered_sum(v4[None] * w_ch)[0]                           # [H, W]
        En = E[:nW * T].reshape(nW, T, C, H, W)
        for s0 in range(0, nW, jb):
            Eb = En[s0:s0 + jb]; nb = len(Eb)
            X = Eb.reshape(nb * T, C, H, W)
            Rf = fr.registered_stack(X).reshape(nb, T * C, H, W) if stacked else fr.registered_sum(X).reshape(nb, T, H, W)
            rn2_det = None
            if rn2_det_base is not None:
                rn2_det = (rn2_det_base[None, None].expand(nb, T, C, H, W).reshape(nb, T * C, H, W)
                           if stacked else rn2_det_base)
            if is_fw4:
                out, Sf = A.forward_with_features(Rf, rn2_det)
                Sf = Sf.detach()
            else:
                out = A(Rf, rn2_det)
                Sf = None
            r = PI.calibrated_rows(out, A, p_nb, calib)
            if not len(r['p']):
                continue
            b = r['b'].long(); x, y = r['x'].float(), r['y'].float()
            cx = torch.round(x).long().clamp(0, W - 1); cy = torch.round(y).long().clamp(0, H - 1)
            _, ctr, doff = fr.native_centres(cy, cx)
            det = dict(b=b, x=x, y=y, dxy=torch.stack([x - cx.float(), y - cy.float()], 1), z=r['z'].float(), ctr=ctr.long(), doff=doff,
                       p=r['p'].float(), N=r['N'].float(), sx=r['sx'].float(), sy=r['sy'].float(), sz=r['sz'].float())
            dd = nn_dist(b, cx, cy)
            if is_fw4:
                from simcode.intensity_solve.intensity_estim_4pi import splat_map_4pi
                if grids is None:
                    grids = fr.native_grids()
                pre = (det['p'] >= a.p_min) & (cx >= XLIM[0]) & (cx < XLIM[1]) & (cy >= h + 1) & (cy < H - h - 1)
                kp_idx = torch.nonzero(pre)[:, 0]
                if not len(kp_idx):
                    continue
                vread_arg = J.vread_map if getattr(J, 'vread_map', None) is not None else J.vread
                splat = splat_map_4pi(nb, C, H, W, b, det['ctr'], det['p'])
                fd = int_net.field(Eb, vread_arg, Sf, grids[None].expand(nb, -1, -1, -1, -1))
                det_t = {kk: vv[kp_idx] for kk, vv in det.items()}
                sig = torch.stack([det_t['sx'], det_t['sy'], det_t['sz']], 1).clamp(min=1e-4)
                det_fw = dict(b=det_t['b'], ctr=det_t['ctr'], off=det_t['dxy'][:, None] + det_t['doff'],
                              lsig=sig.log(), z=det_t['z'], p=det_t['p'], splat=splat)
                ho = int_net.heads(fd, det_fw)
                valid = ho['valid'].reshape(len(kp_idx), -1).all(1)
                kp2 = valid & (ho['I'].sum((1, 2)) >= a.min_photons)
                k = torch.nonzero(kp2)[:, 0]
                if not len(k):
                    continue
                b_t, cx_t, cy_t, doff_t, dd_t = det_t['b'], cx[kp_idx], cy[kp_idx], det_t['doff'], dd[kp_idx]
                c_idx = torch.arange(C, device=d)[None]
                bgc = fd['bg'][b_t[:, None], :, c_idx, det_t['ctr'][:, :, 1].clamp(0, H - 1),
                               det_t['ctr'][:, :, 0].clamp(0, W - 1)].mean(2)  # [m, C]
                ah = torch.zeros(len(kp_idx), T + C * sv.K, device=d)
                vals = (('w', b_t + s0 + a0 // T), ('cx', cx_t), ('cy', cy_t), ('doff', doff_t), ('ah', ah),
                        ('dxy', det_t['dxy']), ('z', det_t['z']), ('ls', sig.log()), ('I', ho['I'].sum(2)),
                        ('pdet', det_t['p']), ('nn', dd_t), ('bgc', bgc),
                        ('Y', ho['I'][..., None]), ('Lb', ho['L']))
            elif wls_free:
                pre = (det['p'] >= a.p_min) & (cx >= XLIM[0]) & (cx < XLIM[1]) & (cy >= h + 1) & (cy < H - h - 1)
                kp_idx = torch.nonzero(pre)[:, 0]
                if not len(kp_idx):
                    continue
                det_t = {kk: vv[kp_idx] for kk, vv in det.items()}
                vread_arg = ctx.get('vread_arg', J.vread_map if getattr(J, 'vread_map', None) is not None else J.vread)
                o = int_net(Eb, det_t, out[:, 0, 0], luts_use, cand=det, coh=1.0, ang=sv.ang, vread=vread_arg)
                valid = o['valid'].reshape(len(kp_idx), -1).all(1)
                kp2 = valid & (o['Y'][..., 0].sum((1, 2)) >= a.min_photons)
                k = torch.nonzero(kp2)[:, 0]
                if not len(k):
                    continue
                b_t, cx_t, cy_t, doff_t, dd_t = det_t['b'], cx[kp_idx], cy[kp_idx], det_t['doff'], dd[kp_idx]
                sig = torch.stack([det_t['sx'], det_t['sy'], det_t['sz']], 1).clamp(min=1e-6)
                ang_idx = [0 if o['Wsum'].shape[1] == 1 else ag for ag in sv.ang]
                Wsx = o['Wsum'][:, ang_idx]
                ah = torch.zeros(len(kp_idx), T + C * int_net.K, device=d)
                vals = (('w', b_t + s0 + a0 // T), ('cx', cx_t), ('cy', cy_t), ('doff', doff_t), ('ah', ah),
                        ('dxy', det_t['dxy']), ('z', det_t['z']), ('ls', sig.log()), ('I', o['Y'][..., 0].sum(2)),
                        ('pdet', det_t['p']), ('nn', dd_t), ('bgc', o['b0'].mean(1)),
                        ('Y', o['Y']), ('Lb', o['Lb']), ('Wsum', Wsx))
            else:
                if grids is None:
                    grids = fr.native_grids()
                b0 = J4.bg_start(A, out, grids[None].expand(nb, -1, -1, -1, -1), Eb, stacked, mode=ctx['meta'].get('bg_start', 'auto'))
                o = J(Eb, b0, det)
                if int_net is not None:
                    o = int_net.refine_out(o, det)
                valid = o['patches']['valid'].reshape(len(b), -1).all(1)
                kp = ((det['p'] >= a.p_min) & (cx >= XLIM[0]) & (cx < XLIM[1]) & (cy >= h + 1) & (cy < H - h - 1) & valid
                      & (o['Y'][..., 0].sum((1, 2)) >= a.min_photons))
                k = torch.nonzero(kp)[:, 0]
                if not len(k):
                    continue
                sig = torch.stack([det['sx'], det['sy'], det['sz']], 1).clamp(min=1e-6)
                common = (('w', b + s0 + a0 // T), ('cx', cx), ('cy', cy), ('doff', doff), ('ah', o['a_head']), ('dxy', det['dxy']), ('z', det['z']),
                          ('ls', sig.log()), ('I', o['Y'][..., 0].sum(2)), ('pdet', det['p']), ('nn', dd), ('bgc', o['bt'].mean((1, 3))))
                if field:
                    Wx = o['W'] if o['W'].dim() == 6 else o['W'][:, None].expand(-1, T, -1, -1, -1, -1)
                    Wsx = o['Wsum'] if o['Wsum'].dim() == 4 else o['Wsum'][:, None].expand(-1, T, -1, -1)
                    wsc = Wx.abs().amax((-1, -2)).clamp(min=1e-30)
                    vals = common + (('Y', o['Y']), ('Lb', o['Lb']), ('Wq', (Wx / wsc[..., None, None]).half()), ('Wscale', wsc), ('Wsum', Wsx))
                else:
                    rec = J4.neighbour_record(det, o['nbr'])
                    vals = common + (('img', o['patches']['y'].half()), ('bt', o['bt'].half()), ('Wp', o['Wp'].half()),
                                     *[(kk, rec[kk]) for kk in ('nb_dxy', 'nb_z', 'nb_doff', 'nb_shift', 'nb_have')])
            for kk, v in vals:
                acc[kk].append(v[k].cpu().numpy())
    if not acc['w']:
        return None
    return {k: np.concatenate(v) for k, v in acc.items()}


def _build_chunk_out(R, a, ctx, wls_free, field):
    """Build chunk_out(j) closure moving candidate slice j onto ctx['dev']."""
    from simcode.intensity_solve import fourpi as J4
    d = ctx.get('dev', dev)
    J = ctx['J']
    T = int(a.window); C = 4; Q = int(a.patch) ** 2

    def chunk_out(j):
        g = lambda k: torch.tensor(np.asarray(R[k][j]), device=d)
        m = len(j)
        if wls_free:
            dxy_ = g('dxy').float(); z_ = g('z').float()
            o = dict(bgc=g('bgc').float(), cs=torch.exp(g('ah').float()).mean(1))
            out_d = dict(Y=g('Y'), Lb=g('Lb'), dxy=dxy_, z=z_, ls=g('ls').float(),
                         p0=torch.stack([dxy_[:, 0], dxy_[:, 1], z_], 1))
            if 'Wsum' in R:
                out_d['Wsum'] = g('Wsum')
                out_d['sb'] = torch.full((m, 4), a.sb, device=d)
            return out_d, o
        if field:
            Wx = g('Wq').float() * g('Wscale')[..., None, None]
            o = dict(bgc=g('bgc').float(), cs=torch.exp(g('ah').float()).mean(1))
            return dict(Y=g('Y'), Lb=g('Lb'), dxy=g('dxy').float(), z=g('z').float(), ls=g('ls').float(), W=Wx, Wsum=g('Wsum'),
                        sb=torch.full((m, 4), a.sb, device=d)), o
        rec = dict(nb_dxy=g('nb_dxy').float(), nb_z=g('nb_z').float(), nb_doff=g('nb_doff').float(), nb_shift=g('nb_shift'), nb_have=g('nb_have'))
        det, nbr = J4.stored_det(J, g('dxy').float(), g('z').float(), g('doff').float(), rec)
        with torch.no_grad():
            o = J.solve_core(det, nbr, g('img').float().reshape(m, T, C, Q), g('bt').float().reshape(m, T, C, Q),
                             g('Wp').float().reshape(m, T, C, Q), a_head=g('ah').float())
        o['bgc'] = g('bgc').float(); o['cs'] = torch.exp(g('ah').float()).mean(1)
        return dict(Y=o['Y'], Lb=o['Lb'], dxy=det['dxy'], z=det['z'], ls=g('ls').float(), W=o['W'], Wsum=o['Wsum'],
                    sb=torch.full((m, 4), a.sb, device=d)), o

    return chunk_out


def _run_solver(sv, int_net, a, wls_free, oo, *args, **kw):
    if wls_free:
        if getattr(int_net, 'arch', '') == 'fourpi_24_unet':
            polish_iters = int(getattr(a, 'polish_iters', 0))
            return sv.solve_mf(oo, *args, polish_iters=polish_iters, tau=getattr(int_net, 'tau', 0.003), **kw)
        if getattr(int_net, 'arch', '') == 'fourpi_3_unet':
            polish_iters = int(getattr(a, 'polish_iters', 3))
            return sv.solve_k3(oo, *args, polish_iters=polish_iters, tau=getattr(int_net, 'tau', 0.003),
                               ridge=getattr(int_net, 'ridge', 1e-6), **kw)
        if getattr(int_net, 'arch', '') in ('intensity_estim_4pi', 'framewise_int_4pi'):
            return sv.solve_flat(oo, *args, **kw)
        wcan_tau = getattr(int_net, 'tau', 0.003)
        wcan_ridge = getattr(int_net, 'ridge', 1e-6)
        polish_iters = int(getattr(a, 'polish_iters', 5))
        use_lut = bool(getattr(a, 'use_wcan_lut', False))
        return sv.solve_wcan(oo, *args, polish_iters=polish_iters, tau=wcan_tau, ridge=wcan_ridge, use_lut=use_lut, **kw)
    return sv.solve(oo, *args, **kw)


def _solve_pos_batch(oo, o, Phi0_j, tdoff_j, m_j, psi_j, ctx, a, wls_free, k2=None):
    """Run on-through + kinetic 4Pi position solve on one batch of candidates -> dict of numpy arrays."""
    sv = ctx['sv']
    int_net = ctx.get('int_net')
    d = ctx.get('dev', dev)
    T = int(a.window)
    n_j = len(Phi0_j)
    arg = (Phi0_j, tdoff_j, m_j, psi_j)
    solve_kin = str(getattr(a, 'solve_kin', 'none'))
    if solve_kin not in ('none', 'kinetic', 'best'):
        raise ValueError(f"solve_kin {solve_kin!r}: expected 'none', 'kinetic', or 'best'")
    ron = _run_solver(sv, int_net, a, wls_free, oo, *arg, mode='on', iters=a.iters, Lam=a.z_period_um, zstarts=tuple(a.zstarts), k2=k2)
    run_kin = T > 1 and (solve_kin == 'kinetic' or (solve_kin == 'best' and float(a.dnll) < 1e6))
    if run_kin:
        o2 = dict(oo, z0=ron['th'][:, 2], xy0=ron['th'][:, :2])
        k1, _ = kin_starts({'th': torch.cat([ron['th'][:, :3], oo['Y'][..., 0].sum(2).clamp(min=0) / 0.85], 1)}, m_j, psi_j, sv, k2=k2)
        ton_def = torch.full((n_j, 1), -0.5, device=d)
        toff_def = torch.full((n_j, 1), float(T) + 0.5, device=d)
        rk = dict(
            th=torch.cat([ron['th'][:, :4], ton_def, toff_def, ron['th'][:, 4:]], 1),
            sig=torch.cat([ron['sig'][:, :4], torch.zeros(n_j, 2, device=d), ron['sig'][:, 4:]], 1),
            chi2=ron['chi2'].clone(),
            obj=ron['obj'].clone(),
        )
        need_k = torch.arange(n_j, device=d) if solve_kin == 'kinetic' else torch.nonzero((k1[:, 1] > 0) | (k1[:, 2] < T))[:, 0]
        if len(need_k) > 0:
            o2_k = {kk: (vv[need_k] if torch.is_tensor(vv) else vv) for kk, vv in o2.items()}
            arg_k = (Phi0_j[need_k], tdoff_j[need_k], m_j[need_k], psi_j[need_k])
            rk_sub = _run_solver(sv, int_net, a, wls_free, o2_k, *arg_k, mode='kin', kin0=k1[need_k], iters=a.iters, zstarts=(0.0,), k2=k2)
            better = torch.ones(len(need_k), dtype=torch.bool, device=d) if solve_kin == 'kinetic' else (rk_sub['obj'] < rk['obj'][need_k])
            if bool(better.any()):
                idx_b = need_k[better]
                for kk in ('th', 'sig', 'chi2', 'obj'):
                    rk[kk][idx_b] = rk_sub[kk][better]
    else:
        nan = torch.full((n_j,), float('nan'), device=d)
        rk = dict(th=torch.cat([ron['th'][:, :4], nan[:, None], nan[:, None], ron['th'][:, 4:]], 1), sig=ron['sig'], chi2=nan)
    usek = torch.ones(n_j, dtype=torch.bool, device=d) if (solve_kin == 'kinetic' and T > 1) else ((ron['chi2'] - rk['chi2']) > a.dnll)
    pick = lambda A_, B_: torch.where(usek.reshape(-1, *([1] * (A_.dim() - 1))), A_, B_)
    tw = (torch.minimum(rk['th'][:, 5], torch.tensor(float(T), device=d)) - torch.maximum(rk['th'][:, 4], torch.tensor(0.0, device=d))).clamp(min=0)
    return {
        'th': pick(rk['th'][:, :3], ron['th'][:, :3]).cpu().numpy(),
        'sig': pick(rk['sig'][:, :3], ron['sig'][:, :3]).cpu().numpy(),
        'chi2': pick(rk['chi2'], ron['chi2']).cpu().numpy(),
        'kin': usek.cpu().numpy(),
        'chi2_on': ron['chi2'].cpu().numpy(),
        'chi2_kin': rk['chi2'].cpu().numpy(),
        'N': torch.where(usek, rk['th'][:, 3] * tw, ron['th'][:, 3] * T).cpu().numpy(),
        'ton': rk['th'][:, 4].cpu().numpy(),
        'toff': rk['th'][:, 5].cpu().numpy(),
        'bg': (o['bgc'] + pick(rk['th'][:, -4:], ron['th'][:, -4:]) if oo.get('Wsum') is not None else o['bgc']).cpu().numpy(),
        'cs': o['cs'].cpu().numpy(),
    }


def _estimate_pattern(R, Xp, cx, cy, pat0, a, fi, d):
    """Stage B: load external pattern_file or estimate in-situ SIM pattern using angle-sum ON-balance filter."""
    T = int(a.window)
    n = len(R['w'])
    I = R['I']; mI = I.mean(1)
    if not a.pattern:
        return torch.zeros(n, T, device=d), torch.zeros(n, T, device=d), None, None, np.zeros(n, dtype=bool)
    pf_tpl = getattr(a, 'pattern_file', None)
    if pf_tpl:
        pf_path = pf_tpl.format(fi=fi, cell=a.cell)
        pd_raw = json.load(open(pf_path))
        if 'angle0' in pd_raw:
            patf = dict(pd_raw)
        elif 'pattern' in pd_raw and isinstance(pd_raw['pattern'], dict):
            patf = dict(pd_raw['pattern'])
        elif str(fi) in pd_raw and isinstance(pd_raw[str(fi)], dict) and 'pattern' in pd_raw[str(fi)]:
            patf = dict(pd_raw[str(fi)]['pattern'])
        else:
            raise KeyError(f'pattern_file {pf_path}: expected angle0/angle1 or pattern key')
        selp = np.zeros(n, dtype=bool)
    else:
        # Angle-sum balance filters ON-through emitters without truncating high-modulation SIM troughs
        if T == 6:
            s0, s1 = I[:, :3].sum(1), I[:, 3:6].sum(1)
            on_bal = (np.minimum(s0, s1) / np.maximum(s0 + s1, 1e-6)) > 0.42
            selp = (mI * T > 1500) & (R['nn'] > 6) & on_bal & (I.min(1) >= -0.05 * mI)
        else:
            selp = (mI * T > 1500) & (R['nn'] > 6) & (I.min(1) > 0.25 * mI)
        pdm = getattr(a, 'pattern_depth', 'median')
        patf = PP.repattern_xy(I, Xp, pat0, selp, depth=pdm, w=R['w'] if pdm == 'cross' else None)
    m_ov = getattr(a, 'm_override', None)
    if m_ov is not None:
        for ai in range(2):
            ak = f'angle{ai}'
            if ak in patf:
                patf[ak] = dict(patf[ak], m=float(m_ov[ai] if isinstance(m_ov, (list, tuple)) else m_ov))
    psi, m, _ = PP.pattern_psi(patf, cx, cy, d)
    k2 = tuple(tuple(patf[f'angle{i}']['k']) for i in range(len([k for k in patf if k.startswith('angle')])))
    return psi, m, patf, k2, selp


def process_file(rd, fr, ctx, a, fi, nfr):
    """Single-GPU: DetectorNet + (FourPiIntensityUNet OR FourPiJointIntensitySolve) + pattern/phase + FourPiSolve."""
    J = ctx['J']
    int_net = ctx.get('int_net')
    wls_free = bool(int_net is not None and getattr(int_net, 'wls_free', False))
    P, H, W = fr.P, fr.H, fr.W
    if P != J.P:
        raise ValueError(f'fourpi.patch {P} != FourPiJointIntensitySolve patch {J.P}')
    T = int(a.window)
    plan = [(a0, min(a0 + a.chunk, nfr)) for a0 in range(0, nfr, a.chunk)]
    pf = Prefetch(rd, plan)
    field = (not wls_free) and (getattr(J, 'solve_mode', 'local') == 'field')
    is_fw4 = bool(int_net is not None and getattr(int_net, 'arch', '') in ('intensity_estim_4pi', 'framewise_int_4pi'))
    keys = _stage_a_keys(wls_free, field, is_fw4=is_fw4)
    tmp_dir = os.environ.get('FOURPI_TMP_DIR') or getattr(a, 'tmp_dir', None)
    disk_keys = ('Wq', 'img', 'bt', 'Wp') if (tmp_dir and not wls_free) else ()
    dstream = _DiskStream(tmp_dir, f'{a.cell}_{fi}_{os.getpid()}', disk_keys) if disk_keys else None
    acc = {k: [] for k in keys if k not in disk_keys}
    grids = fr.native_grids() if (not wls_free or is_fw4) else None
    t0 = time.time()
    try:
        for a0, a1 in plan:
            raw = pf.read(a0, a1)
            chunk_r = _stage_a_chunk(raw, a0, fr, ctx, a, grids=grids)
            if chunk_r is None:
                continue
            for kk, arr in chunk_r.items():
                if dstream is not None and kk in dstream.disk_keys:
                    dstream.append(kk, arr)
                else:
                    acc[kk].append(arr)
        pf.close()
        R = {k: np.concatenate(v) if v else np.zeros(0) for k, v in acc.items()}; del acc
        if dstream is not None:
            R.update(dstream.finalize())
        n = len(R['w'])
        tA = time.time() - t0
        mem_keys = (('Y', 'Lb') if is_fw4 else ('Y', 'Lb', 'Wsum')) if wls_free else (('Y', 'Lb', 'Wq', 'Wscale', 'Wsum') if field else ('img', 'bt', 'Wp'))
        mem = sum(R[k].nbytes for k in mem_keys if k in R and k not in disk_keys) / 1e9
        tag_m = 'WLS-free' if wls_free else ('field' if field else 'local')
        print(f'{a.cell} {fi}: {n} candidates ({n / max(nfr // T, 1):.1f} per window), {tag_m} {mem:.2f} GB in RAM, read + detector + intensity {tA:.0f}s', flush=True)

        chunk_out = _build_chunk_out(R, a, ctx, wls_free, field)
        K_out = ctx['sv'].K if wls_free else J.K
        return solve_file(R, chunk_out, K_out, ctx, a, fi, nfr, t0, tA, (H, W), wls_free=wls_free)
    finally:
        if dstream is not None:
            R_local = locals().get('R')
            if isinstance(R_local, dict):
                for k in list(dstream.disk_keys):
                    R_local.pop(k, None)
            dstream.cleanup()


def solve_file(R, chunk_out, K, ctx, a, fi, nfr, t0, tA, HW=None, wls_free=False):
    """Stages B-E of a 4Pi file (single-GPU): pattern estimation, phase field, explicit 4Pi solve, optional unwrapping."""
    d = ctx.get('dev', dev)
    sv, pat0 = ctx['sv'], ctx['pat0']
    int_net = ctx.get('int_net')
    T = int(a.window); H, W = HW
    n = len(R['w']); cx, cy = R['cx'].astype(np.float64), R['cy'].astype(np.float64)
    I = R['I']; Tsum = I.sum(1)
    Xp = np.stack([cx + R['dxy'][:, 0], cy + R['dxy'][:, 1]], 1)
    psi, m, patf, k2, selp = _estimate_pattern(R, Xp, cx, cy, pat0, a, fi, d)
    tdoff = torch.tensor(R['doff'], device=d)

    def _resolve_at(j, z0):
        oo, o = chunk_out(j); jt = torch.tensor(j, device=d)
        r = _run_solver(sv, int_net, a, wls_free, dict(oo, z0=torch.tensor(z0, device=d, dtype=torch.float32)),
                        Phi0[jt], tdoff[jt], m[jt], psi[jt], mode='on', iters=a.iters, zstarts=(0.0,), k2=k2)
        return {k: v.cpu().numpy() for k, v in r.items()}, o['bgc'].cpu().numpy()

    cand = np.nonzero((Tsum > 800) & (R['nn'] > 4))[0]
    if len(cand) > a.nphi:
        cand = np.sort(np.random.default_rng(0).choice(cand, a.nphi, replace=False))
    phi = np.zeros(len(cand)); sphi = np.zeros(len(cand))
    for i in range(0, len(cand), a.batch):
        j = cand[i:i + a.batch]; oo, _ = chunk_out(j); jt = torch.tensor(j, device=d)
        rp = _run_solver(sv, int_net, a, wls_free, oo, torch.zeros(len(j), device=d), tdoff[jt], m[jt], psi[jt],
                         mode='free', fit_phi=True, iters=a.iters, Lam=a.z_period_um, k2=k2)
        phi_col = -5 if oo.get('Wsum') is not None else -1
        phi[i:i + len(j)] = rp['th'][:, phi_col].cpu().numpy(); sphi[i:i + len(j)] = rp['sig'][:, phi_col].cpu().numpy()
    gphi = sphi < 0.8
    f, diag = PP.phase_field(Xp[cand, 0], Xp[cand, 1], R['w'][cand], phi, gphi / np.maximum(sphi, 0.05) ** 2, tile=a.tile, tblk=a.tblk, H=H, Wd=W)
    Phi0 = torch.tensor(f(Xp[:, 0], Xp[:, 1], R['w']), device=d, dtype=torch.float32)
    tC = time.time() - t0 - tA
    pmsg = (f'pattern psi {[np.round(patf[f"angle{i}"]["psi_deg"], 1).tolist() for i in range(2)]} '
            f'm {patf["angle0"].get("m", patf["angle0"].get("m_median", float("nan"))):.2f}/'
            f'{patf["angle1"].get("m", patf["angle1"].get("m_median", float("nan"))):.2f} '
            f'R {patf["angle0"].get("R", float("nan")):.2f}/{patf["angle1"].get("R", float("nan")):.2f} '
            f'({int(selp.sum())} emitters); ') if a.pattern else ''
    print(f'{a.cell} {fi}: {pmsg}phase field R {diag["R"]:.3f} ({int(gphi.sum())} used), {tC:.0f}s', flush=True)
    if a.regions:
        bx = [b for b in json.load(open(a.regions))['boxes'] if b.get('save', True)]
        inb = np.zeros(n, bool)
        for b in bx:
            inb |= (R['cx'] >= b['x0']) & (R['cx'] < b['x1']) & (R['cy'] >= b['y0']) & (R['cy'] < b['y1'])
        ii = np.nonzero(inb)[0]
        R = {k: v[ii] for k, v in R.items()}; n = len(ii); cx, cy = cx[ii], cy[ii]; Xp = Xp[ii]; Tsum = Tsum[ii]; I = I[ii]
        jt_ = torch.tensor(ii, device=d); psi, m, Phi0, tdoff = psi[jt_], m[jt_], Phi0[jt_], tdoff[jt_]
        print(f'{a.cell} {fi}: {n} candidates inside the {len(bx)} boxes', flush=True)

    cols = {k: [] for k in ('th', 'sig', 'chi2', 'kin', 'chi2_on', 'chi2_kin', 'N', 'ton', 'toff', 'bg', 'cs')}
    for i in range(0, n, a.batch):
        j = np.arange(i, min(i + a.batch, n)); oo, o = chunk_out(j); jt = torch.tensor(j, device=d)
        bc = _solve_pos_batch(oo, o, Phi0[jt], tdoff[jt], m[jt], psi[jt], ctx, a, wls_free, k2=k2)
        for k, v in bc.items():
            cols[k].append(v)
        if (i // a.batch) % 10 == 0:
            print(f'{a.cell} {fi}: solved {i + len(j)}/{n}, {time.time() - t0:.0f}s', flush=True)
    C = {k: np.concatenate(v) for k, v in cols.items()}
    return _finalize_output(C, R, cx, cy, Xp, Tsum, Phi0.cpu().numpy(), diag, patf, K, ctx['px_nm'], a, fi, nfr, t0, tA, tC, _resolve_at)


def _finalize_output(C, R, cx, cy, Xp, Tsum, Phi0_np, diag, patf, K, px, a, fi, nfr, t0, tA, tC, resolve_fn):
    T = int(a.window)
    n = len(cx)
    C['wrap'] = np.zeros(n, np.int8)
    if a.unwrap_r_px > 0:
        C['wrap'] = unwrap(C, cx, cy, R['z'], Tsum, a, resolve_fn, T, chi2_cap=max(nY - (4.0 + nb_dof), 1.0) * a.chi2_max)
    nY = T * 4 * K; nb_dof = 4.0 if 'Wsum' in R else 0.0
    dof = np.where(C['kin'], nY - (6.0 + nb_dof), nY - (4.0 + nb_dof)); good = C['chi2'] / dof < a.chi2_max
    ss = a.sig_scale
    out = dict(x=cx + C['th'][:, 0], y=cy + C['th'][:, 1], z=C['th'][:, 2], sx=C['sig'][:, 0] * ss[0], sy=C['sig'][:, 1] * ss[1],
               sz=C['sig'][:, 2] * ss[2], N=C['N'], on=np.ones(n, bool), kin=C['kin'], ton=C['ton'], toff=C['toff'], chi2=C['chi2'],
               dof=dof, good=good, chi2_on=C['chi2_on'], chi2_free=C['chi2_kin'], Phi0=Phi0_np, zprior=R['z'],
               szprior=np.exp(R['ls'][:, 2]), xprior=Xp[:, 0], yprior=Xp[:, 1], cx=R['cx'], cy=R['cy'], w=R['w'], frame=R['w'] * T,
               nn=R['nn'], Tsum=Tsum, pdet=R['pdet'], bg=C['bg'], cs=C['cs'], file_index=fi)
    if a.unwrap_r_px > 0:
        out['wrap'] = C['wrap']; out['zref'] = C['zref']
    g2 = good & (Tsum > 2000) & (Tsum < 4000)
    summ = dict(n=n, per_window=n / max(nfr // T, 1), good_frac=float(good.mean()), kin_frac=float(C['kin'].mean()), field_R=diag['R'],
                chi2_dof_median=float(np.median(C['chi2'] / dof)), pattern={k: patf[k] for k in ('angle0', 'angle1')} if a.pattern else None,
                sig_med_nm_2_4k=[float(np.median(out['sx'][g2]) * px), float(np.median(out['sy'][g2]) * px), float(np.median(out['sz'][g2]) * 1000)],
                coh=a.coh, t_read_network=tA, t_field=tC, t_total=time.time() - t0)
    return out, dict(M=diag['M'], d=diag['d']), summ


def unwrap(C, cx, cy, zprior, Tsum, a, resolve, T, chi2_cap=float('inf'), z_lim=(-0.58, 0.58)):
    """4Pi period unwrapping from local structure (bounded to LUT z-range with chi2 check)."""
    from scipy.spatial import cKDTree
    th = C['th']; X = cx + th[:, 0]; Y = cy + th[:, 1]; z = th[:, 2]; L = a.z_period_um
    ref = (np.abs(z - zprior) < a.unwrap_tol) & (Tsum > 1000) & ~C['kin']
    k = np.zeros(len(z), np.int8); C['zref'] = np.full(len(z), np.nan)
    if ref.sum() < 50:
        return k
    d, q = cKDTree(np.c_[X[ref], Y[ref]]).query(np.c_[X, Y], k=31, distance_upper_bound=a.unwrap_r_px)
    zr = z[ref]; ok = np.isfinite(d) & (d > 1e-6)
    zz = np.where(ok, zr[np.minimum(q, len(zr) - 1)], np.nan)
    cnt = ok.sum(1); zref = np.where(cnt >= 5, np.nanmedian(np.where(cnt[:, None] >= 5, zz, 0.0), 1), np.nan)
    C['zref'] = zref
    kk = np.where(np.isfinite(zref), np.round((zref - z) / L), 0).astype(int)
    kk = np.where(np.abs(kk) <= a.unwrap_kmax, kk, 0)
    redo = np.nonzero((kk != 0) & ~C['kin'] & (np.abs(z - zprior) > a.unwrap_tol))[0]
    for i in range(0, len(redo), a.batch):
        j = redo[i:i + a.batch]
        r, bgc = resolve(j, np.clip(z[j] + kk[j] * L, z_lim[0], z_lim[1]))
        ok_u = np.isfinite(r['chi2']) & np.isfinite(r['th'][:, :3]).all(1) & (r['chi2'] < chi2_cap)
        if not np.any(ok_u):
            continue
        ja = j[ok_u]
        C['th'][ja] = r['th'][ok_u, :3]; C['sig'][ja] = r['sig'][ok_u, :3]
        C['chi2'][ja] = r['chi2'][ok_u]; C['chi2_on'][ja] = r['chi2'][ok_u]
        C['N'][ja] = r['th'][ok_u, 3] * T
        C['bg'][ja] = (bgc[ok_u] + r['th'][ok_u, -4:]) if r['th'].shape[1] >= 8 else bgc[ok_u]
        k[ja] = kk[ja]
    print(f'{a.cell}: unwrap: {len(redo)} rows ({len(redo) / max(len(z), 1):.3f}) solved again one or more 4Pi periods over', flush=True)
    return k


# ------------------------------------------------------------------------------ Single-reader multi-GPU pool
def _gpu_worker(worker_id, gpu_id, c, task_q, res_q, free_slots_q, ctrl_q):
    """Persistent per-GPU worker executing Stage A chunks (from zero-copy SharedMemory) and Stage C/D/E solve batches."""
    shms = {}
    try:
        torch.cuda.set_device(gpu_id)
        _configure_cuda_backend()
        d = f'cuda:{gpu_id}'
        ctx = context(c, device=d)
        st = settings(c)
        S = setup_of(c)
        int_net = ctx.get('int_net')
        J = ctx['J']
        wls_free = bool(int_net is not None and getattr(int_net, 'wls_free', False))
        is_fw4 = bool(int_net is not None and getattr(int_net, 'arch', '') in ('intensity_estim_4pi', 'framewise_int_4pi'))
        field = (not wls_free) and (getattr(J, 'solve_mode', 'local') == 'field')
        K_out = ctx['sv'].K if wls_free else J.K
        res_q.put(('init_ok', worker_id, dict(wls_free=wls_free, is_fw4=is_fw4, field=field, K=K_out, px_nm=ctx['px_nm'])))

        fr = None
        grids = None
        while True:
            # Handle control commands (e.g. set_file) first, else pull work from shared task_q
            try:
                cmd = ctrl_q.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd is not None:
                tag = cmd[0]
                if tag == 'set_file':
                    fi = cmd[1]
                    fr = S.front(c, fi, d)
                    grids = fr.native_grids() if (not wls_free or is_fw4) else None
                    res_q.put(('file_ok', worker_id, (fr.H, fr.W)))
                    continue
                if tag == 'stop':
                    break
            try:
                item = task_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            kind = item[0]
            if kind == 'stage_a':
                _, cid, a0, slot_id, shm_name, shape, dtype_str = item
                if shm_name not in shms:
                    shms[shm_name] = shared_memory.SharedMemory(name=shm_name)
                buf = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shms[shm_name].buf)
                released = [False]

                def _release():
                    if not released[0]:
                        released[0] = True
                        free_slots_q.put(slot_id)

                try:
                    chunk_r = _stage_a_chunk(buf, a0, fr, ctx, st, grids=grids, on_host_consumed=_release)
                finally:
                    _release()
                res_q.put(('stage_a_done', cid, chunk_r))
            elif kind == 'phase':
                _, bid, sub_R, m_np, psi_np, k2 = item
                chunk_out = _build_chunk_out(sub_R, st, ctx, wls_free, field)
                idx = np.arange(len(sub_R['doff']))
                oo, _ = chunk_out(idx)
                tdoff = torch.tensor(sub_R['doff'], device=d)
                mt = torch.tensor(m_np, device=d)
                psit = torch.tensor(psi_np, device=d)
                rp = _run_solver(ctx['sv'], int_net, st, wls_free, oo, torch.zeros(len(idx), device=d), tdoff, mt, psit,
                                 mode='free', fit_phi=True, iters=st.iters, Lam=st.z_period_um, k2=k2)
                phi_col = -5 if oo.get('Wsum') is not None else -1
                res_q.put(('phase_done', bid, rp['th'][:, phi_col].cpu().numpy(), rp['sig'][:, phi_col].cpu().numpy()))
            elif kind == 'solve':
                _, bid, sub_R, phi0_np, m_np, psi_np, k2 = item
                chunk_out = _build_chunk_out(sub_R, st, ctx, wls_free, field)
                idx = np.arange(len(sub_R['doff']))
                oo, o = chunk_out(idx)
                bc = _solve_pos_batch(
                    oo, o,
                    torch.tensor(phi0_np, device=d, dtype=torch.float32),
                    torch.tensor(sub_R['doff'], device=d),
                    torch.tensor(m_np, device=d),
                    torch.tensor(psi_np, device=d),
                    ctx, st, wls_free, k2=k2,
                )
                res_q.put(('solve_done', bid, bc))
            elif kind == 'resolve':
                _, bid, sub_R, z0_np, phi0_np, m_np, psi_np, k2 = item
                chunk_out = _build_chunk_out(sub_R, st, ctx, wls_free, field)
                idx = np.arange(len(sub_R['doff']))
                oo, o = chunk_out(idx)
                r = _run_solver(
                    ctx['sv'], int_net, st, wls_free,
                    dict(oo, z0=torch.tensor(z0_np, device=d, dtype=torch.float32)),
                    torch.tensor(phi0_np, device=d, dtype=torch.float32),
                    torch.tensor(sub_R['doff'], device=d),
                    torch.tensor(m_np, device=d),
                    torch.tensor(psi_np, device=d),
                    mode='on', iters=st.iters, zstarts=(0.0,), k2=k2,
                )
                res_q.put(('resolve_done', bid, {k: v.cpu().numpy() for k, v in r.items()}, o['bgc'].cpu().numpy()))
    except Exception:
        res_q.put(('error', worker_id, traceback.format_exc()))
    finally:
        for shm in shms.values():
            try:
                shm.close()
            except Exception:
                pass


class _FilePrefetcher:
    """Single-thread sequential chunk reader with bounded RAM queue for cross-file HDD overlap."""

    def __init__(self, rd, nfr, chunk, max_chunks=8):
        self.plan = [(a0, min(a0 + chunk, nfr)) for a0 in range(0, nfr, chunk)]
        self.q = queue.Queue(maxsize=max(int(max_chunks), 1))
        self._stop = threading.Event()
        self._rd = rd
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        try:
            for cid, (a0, a1) in enumerate(self.plan):
                if self._stop.is_set():
                    return
                raw = np.ascontiguousarray(self._rd.read(a0, a1))
                while not self._stop.is_set():
                    try:
                        self.q.put(('chunk', cid, a0, raw), timeout=0.2)
                        break
                    except queue.Full:
                        continue
            if not self._stop.is_set():
                self.q.put(('done',))
        except Exception:
            self.q.put(('error', traceback.format_exc()))

    def iter_chunks(self):
        while True:
            item = self.q.get()
            if item[0] == 'done':
                return
            if item[0] == 'error':
                raise RuntimeError(item[1])
            yield item[1], item[2], item[3]

    def close(self):
        self._stop.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._th.join(timeout=5)


class MultiGPUFourPiPool:
    """Single-sequential-reader, multi-GPU worker pool for 4Pi processing.

    A single reader thread reads ONE movie file sequentially from disk into zero-copy SharedMemory slots and
    dispatches chunks to all GPU worker processes in parallel. Stages C (phase field), D (position solve), and
    E (unwrap) are likewise sharded across the same GPU workers with deterministic single-GPU ordering.
    """

    def __init__(self, c, gpus):
        import torch.multiprocessing as mp
        self.c = c
        self.gpus = [int(g) for g in gpus]
        self.n_workers = len(self.gpus)
        self.mp_ctx = mp.get_context('spawn')
        self.task_q = self.mp_ctx.Queue()
        self.res_q = self.mp_ctx.Queue()
        self.free_slots_q = self.mp_ctx.Queue()
        self.ctrl_qs = [self.mp_ctx.Queue() for _ in range(self.n_workers)]
        self.procs = []
        self.shms = []
        self.n_slots = 2 * self.n_workers + 2
        self.pat0 = json.load(open(c['fourpi']['pattern_ref'])) if c['fourpi'].get('pattern') and c['fourpi'].get('pattern_ref') else None
        self.meta = None

    def __enter__(self):
        for wid, gid in enumerate(self.gpus):
            p = self.mp_ctx.Process(
                target=_gpu_worker,
                args=(wid, gid, self.c, self.task_q, self.res_q, self.free_slots_q, self.ctrl_qs[wid]),
                daemon=True,
            )
            p.start()
            self.procs.append(p)
        for _ in range(self.n_workers):
            msg = self.res_q.get()
            if msg[0] == 'error':
                self.close()
                raise RuntimeError(f'GPU worker {msg[1]} failed during init:\n{msg[2]}')
            self.meta = msg[2]
        return self

    def __exit__(self, *exc):
        self.close()

    def _ensure_shms(self, nbytes):
        if self.shms and self.shms[0].size >= nbytes:
            return
        self._close_shms()
        while not self.free_slots_q.empty():
            try:
                self.free_slots_q.get_nowait()
            except queue.Empty:
                break
        for sid in range(self.n_slots):
            shm = shared_memory.SharedMemory(create=True, size=max(int(nbytes), 1))
            self.shms.append(shm)
            self.free_slots_q.put(sid)

    def _close_shms(self):
        for shm in self.shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self.shms.clear()

    def close(self):
        for q in self.ctrl_qs:
            try:
                q.put(('stop',))
            except Exception:
                pass
        for _ in range(self.n_workers):
            try:
                self.task_q.put(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.procs.clear()
        self._close_shms()

    def _sub_dict(self, R, j, keys):
        return {k: np.ascontiguousarray(R[k][j]) for k in keys if k in R}

    def process_file(self, rd, a, fi, nfr, prefetcher=None, on_read_done=None):
        """Process one file with 1 sequential reader thread + N GPU workers (exact single-GPU parity).
        If `prefetcher` (_FilePrefetcher) is given, Stage A consumes its prefetched chunks;
        `on_read_done` (optional callback) is invoked immediately after the last chunk of this file is read
        so the caller can begin sequentially prefetching the next file during Stages B-E."""
        t0 = time.time()
        T = int(a.window)
        wls_free = self.meta['wls_free']
        field = self.meta['field']
        K_out = self.meta['K']
        px = self.meta['px_nm']

        # Tell all GPU workers to load registration map for file `fi`
        for q in self.ctrl_qs:
            q.put(('set_file', fi))
        HW = None
        for _ in range(self.n_workers):
            msg = self.res_q.get()
            if msg[0] == 'error':
                raise RuntimeError(f'GPU worker {msg[1]} error on set_file:\n{msg[2]}')
            HW = msg[2]
        H, W = HW

        # Stage A: ONE sequential disk reader thread -> shared-memory slots -> N GPU workers
        plan = prefetcher.plan if prefetcher is not None else [(a0, min(a0 + a.chunk, nfr)) for a0 in range(0, nfr, a.chunk)]
        reader_err = []

        def _reader_thread():
            try:
                if prefetcher is not None:
                    src = prefetcher.iter_chunks()
                else:
                    src = ((cid, a0, np.ascontiguousarray(rd.read(a0, a1))) for cid, (a0, a1) in enumerate(plan))
                for cid, a0, raw in src:
                    if cid == 0 or (self.shms and raw.nbytes > self.shms[0].size):
                        # First chunk initializes the ring; subsequent chunks are always <= first chunk size
                        self._ensure_shms(raw.nbytes)
                    sid = self.free_slots_q.get()
                    shm = self.shms[sid]
                    dst = np.ndarray(raw.shape, dtype=raw.dtype, buffer=shm.buf)
                    dst[...] = raw
                    self.task_q.put(('stage_a', cid, a0, sid, shm.name, raw.shape, raw.dtype.str))
            except Exception:
                reader_err.append(traceback.format_exc())

        rth = threading.Thread(target=_reader_thread, daemon=True)
        rth.start()
        chunk_results = [None] * len(plan)
        for _ in range(len(plan)):
            msg = self.res_q.get()
            if msg[0] == 'error':
                raise RuntimeError(f'GPU worker {msg[1]} failed in Stage A:\n{msg[2]}')
            chunk_results[msg[1]] = msg[2]
        rth.join()
        if reader_err:
            raise RuntimeError(f'Disk reader failed on file {fi}:\n{reader_err[0]}')
        if on_read_done is not None:
            on_read_done()

        is_fw4 = bool(self.meta.get('is_fw4', False))
        keys = _stage_a_keys(wls_free, field, is_fw4=is_fw4)
        valid_chunks = [cr for cr in chunk_results if cr is not None]
        R = {k: np.concatenate([cr[k] for cr in valid_chunks]) if valid_chunks else np.zeros(0) for k in keys}
        del chunk_results, valid_chunks
        n = len(R['w'])
        tA = time.time() - t0
        mem_keys = (('Y', 'Lb') if is_fw4 else ('Y', 'Lb', 'Wsum')) if wls_free else (('Y', 'Lb', 'Wq', 'Wscale', 'Wsum') if field else ('img', 'bt', 'Wp'))
        mem = sum(R[k].nbytes for k in mem_keys if k in R) / 1e9
        tag_m = 'WLS-free' if wls_free else ('field' if field else 'local')
        print(f'{a.cell} {fi} [1-reader x {self.n_workers}-GPU]: {n} candidates ({n / max(nfr // T, 1):.1f} per window), '
              f'{tag_m} {mem:.2f} GB in RAM, read + detector + intensity {tA:.0f}s', flush=True)

        # Stage B: Pattern estimation on CPU
        cx, cy = R['cx'].astype(np.float64), R['cy'].astype(np.float64)
        I = R['I']; Tsum = I.sum(1)
        Xp = np.stack([cx + R['dxy'][:, 0], cy + R['dxy'][:, 1]], 1)
        psi_t, m_t, patf, k2, selp = _estimate_pattern(R, Xp, cx, cy, self.pat0, a, fi, 'cpu')
        psi_np = psi_t.numpy(); m_np = m_t.numpy()

        solve_keys = (('Y', 'Lb') if is_fw4 else ('Y', 'Lb', 'Wsum')) + ('dxy', 'z', 'ls', 'doff', 'bgc', 'ah') if wls_free else tuple(R.keys())

        # Stage C: Phase field sharded across all N GPU workers
        cand = np.nonzero((Tsum > 800) & (R['nn'] > 4))[0]
        if len(cand) > a.nphi:
            cand = np.sort(np.random.default_rng(0).choice(cand, a.nphi, replace=False))
        phase_batches = [cand[i:i + a.batch] for i in range(0, len(cand), a.batch)]
        for bid, j in enumerate(phase_batches):
            self.task_q.put(('phase', bid, self._sub_dict(R, j, solve_keys), m_np[j], psi_np[j], k2))
        phi_parts = [None] * len(phase_batches); sphi_parts = [None] * len(phase_batches)
        for _ in range(len(phase_batches)):
            msg = self.res_q.get()
            if msg[0] == 'error':
                raise RuntimeError(f'GPU worker {msg[1]} failed in Stage C:\n{msg[2]}')
            phi_parts[msg[1]] = msg[2]; sphi_parts[msg[1]] = msg[3]
        phi = np.concatenate(phi_parts) if phi_parts else np.zeros(0)
        sphi = np.concatenate(sphi_parts) if sphi_parts else np.zeros(0)
        gphi = sphi < 0.8
        f, diag = PP.phase_field(Xp[cand, 0], Xp[cand, 1], R['w'][cand], phi, gphi / np.maximum(sphi, 0.05) ** 2, tile=a.tile, tblk=a.tblk, H=H, Wd=W)
        Phi0_np = f(Xp[:, 0], Xp[:, 1], R['w']).astype(np.float32)
        tC = time.time() - t0 - tA
        pmsg = (f'pattern psi {[np.round(patf[f"angle{i}"]["psi_deg"], 1).tolist() for i in range(2)]} '
                f'm {patf["angle0"].get("m", patf["angle0"].get("m_median", float("nan"))):.2f}/'
                f'{patf["angle1"].get("m", patf["angle1"].get("m_median", float("nan"))):.2f} '
                f'R {patf["angle0"].get("R", float("nan")):.2f}/{patf["angle1"].get("R", float("nan")):.2f} '
                f'({int(selp.sum())} emitters); ') if a.pattern else ''
        print(f'{a.cell} {fi}: {pmsg}phase field R {diag["R"]:.3f} ({int(gphi.sum())} used), {tC:.0f}s', flush=True)

        if a.regions:
            bx = [b for b in json.load(open(a.regions))['boxes'] if b.get('save', True)]
            inb = np.zeros(n, bool)
            for b in bx:
                inb |= (R['cx'] >= b['x0']) & (R['cx'] < b['x1']) & (R['cy'] >= b['y0']) & (R['cy'] < b['y1'])
            ii = np.nonzero(inb)[0]
            R = {k: v[ii] for k, v in R.items()}; n = len(ii); cx, cy = cx[ii], cy[ii]; Xp = Xp[ii]; Tsum = Tsum[ii]
            psi_np, m_np, Phi0_np = psi_np[ii], m_np[ii], Phi0_np[ii]
            print(f'{a.cell} {fi}: {n} candidates inside the {len(bx)} boxes', flush=True)

        # Stage D: Position solve sharded across all N GPU workers (bounded in-flight queue to cap IPC RAM)
        solve_slices = [np.arange(i, min(i + a.batch, n)) for i in range(0, n, a.batch)]
        n_sb = len(solve_slices)
        solve_parts = [None] * n_sb
        max_inflight = 2 * self.n_workers + 2
        sent = 0; done = 0
        while done < n_sb:
            while sent < n_sb and (sent - done) < max_inflight:
                j = solve_slices[sent]
                self.task_q.put(('solve', sent, self._sub_dict(R, j, solve_keys), Phi0_np[j], m_np[j], psi_np[j], k2))
                sent += 1
            msg = self.res_q.get()
            if msg[0] == 'error':
                raise RuntimeError(f'GPU worker {msg[1]} failed in Stage D:\n{msg[2]}')
            solve_parts[msg[1]] = msg[2]
            done += 1
            if done % 10 == 0 or done == n_sb:
                solved_n = sum(len(solve_slices[b_]) for b_ in range(n_sb) if solve_parts[b_] is not None)
                print(f'{a.cell} {fi}: solved {solved_n}/{n}, {time.time() - t0:.0f}s', flush=True)
        C = {k: np.concatenate([p[k] for p in solve_parts]) for k in solve_parts[0]}

        def _resolve_at(j, z0):
            self.task_q.put(('resolve', 0, self._sub_dict(R, j, solve_keys), z0, Phi0_np[j], m_np[j], psi_np[j], k2))
            msg = self.res_q.get()
            if msg[0] == 'error':
                raise RuntimeError(f'GPU worker {msg[1]} failed in Stage E:\n{msg[2]}')
            return msg[2], msg[3]

        return _finalize_output(C, R, cx, cy, Xp, Tsum, Phi0_np, diag, patf, K_out, px, a, fi, nfr, t0, tA, tC, _resolve_at)


def output_units(c, out=None, claim=None, redo=None):
    f = c['fourpi']
    return Units(out or os.path.join(c['out'], 'process'), 'locs', pattern='{stage}_{key:03d}{tag}.npz', tag=f['tag'],
                 claim=f['claim'] if claim is None else claim, redo=f['redo'] if redo is None else redo,
                 min_free_gb=f['min_free_gb'], title=f'4pi {c["name"]}')


def merge_summary(U, keys, path):
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update({str(k): v for k, v in U.records(keys).items()})
    atomic_json(path, old, indent=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('config', help='resolved config json of the pipeline or an acquisition config')
    p.add_argument('--only', default='', help='acquisition name (for configs with multiple acquisitions)')
    p.add_argument('--work', default=None)
    p.add_argument('--data', default=None)
    p.add_argument('--files', type=int, nargs='+', default=None)
    p.add_argument('--nframes', type=int, default=None)
    p.add_argument('--gpus', type=int, nargs='+', default=None, help='GPU indices (2+ uses 1 sequential HDD reader feeding all GPUs)')
    p.add_argument('--claim', type=int, default=None); p.add_argument('--redo', type=int, default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--solve_kin', default=None, choices=('none', 'kinetic', 'best'),
                   help="position-solve kinetics mode: 'none' (always-on, default), 'kinetic', or 'best' (BIC/dnll-selected)")
    p.add_argument('--set', nargs='*', default=[], help='overrides of the fourpi section: key=value (json values)')
    a = p.parse_args(argv)
    from simcode.util.proctitle import set_title; set_title('4pi-process')
    from simcode.pipeline import acquisition_config as AC
    sets = dict((kv.split('=', 1)[0], json.loads(kv.split('=', 1)[1])) for kv in a.set)
    L = AC.load_all(a.config, {k: v for k, v in (('work', a.work), ('data', a.data)) if v is not None},
                    overrides={'fourpi': sets} if sets else None)        # --set before validation (required keys can be given)
    if a.only: L = [c for c in L if c['name'] == a.only]
    if len(L) != 1: raise SystemExit(f'{a.config}: {len(L)} acquisitions; give --only <name>')
    c = L[0]
    if a.nframes is not None: c['fourpi']['nframes'] = a.nframes
    if a.solve_kin is not None: c['fourpi']['solve_kin'] = a.solve_kin
    S = setup_of(c)
    files = a.files or S.files(c)
    U = output_units(c, a.out, a.claim, a.redo)
    fs = os.path.join(U.out, f'locs{c["fourpi"]["tag"]}_summary.json')
    st = settings(c)
    gpus = a.gpus

    if gpus is not None and len(gpus) >= 2:
        todo = list(U.todo(files, order=c['fourpi']['order']))
        if todo:
            prefetch_chunks = int(c['fourpi'].get('prefetch_chunks', 8))
            with MultiGPUFourPiPool(c, gpus) as pool:
                cur_pf = None
                cur_rd = None
                cur_nfr = None
                try:
                    for idx_f, fi in enumerate(todo):
                        if cur_pf is not None:
                            rd, nfr, pf = cur_rd, cur_nfr, cur_pf
                            cur_pf = cur_rd = cur_nfr = None
                        else:
                            rd = S.reader(c, S.movie_file(c, fi))
                            nfr = c['fourpi']['nframes'] or rd.n
                            pf = None

                        next_box = [None, None, None]  # [rd_next, nfr_next, pf_next]

                        def _start_next(i_next=idx_f + 1):
                            if prefetch_chunks > 0 and i_next < len(todo):
                                f_next = todo[i_next]
                                rd_n = S.reader(c, S.movie_file(c, f_next))
                                nfr_n = c['fourpi']['nframes'] or rd_n.n
                                next_box[0] = rd_n
                                next_box[1] = nfr_n
                                next_box[2] = _FilePrefetcher(rd_n, nfr_n, st.chunk, max_chunks=prefetch_chunks)

                        out, fld, summ = pool.process_file(rd, st, fi, nfr, prefetcher=pf, on_read_done=_start_next)
                        cur_rd, cur_nfr, cur_pf = next_box
                        try:
                            import resource
                            summ.update(cpu_maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
                        except ImportError:
                            pass
                        fo = U.save(fi, **out, **fld)
                        U.record(fi, summ); merge_summary(U, files, fs)
                        print(f'{st.cell} {fi}: good {summ["good_frac"]:.3f}, kinetics {summ["kin_frac"]:.3f}, chi2/dof median {summ["chi2_dof_median"]:.2f}, '
                              f'sigma 2-4k e {np.round(summ["sig_med_nm_2_4k"], 2).tolist()} nm, total {summ["t_total"]:.0f}s -> {fo}', flush=True)
                        del out, rd, pf
                finally:
                    if cur_pf is not None:
                        cur_pf.close()
            merge_summary(U, files, fs)
        return

    dev_use = f'cuda:{gpus[0]}' if (gpus is not None and len(gpus) == 1) else dev
    _configure_cuda_backend()
    ctx = None
    for fi in U.todo(files, order=c['fourpi']['order']):
        if ctx is None: ctx = context(c, device=dev_use)
        rd = S.reader(c, S.movie_file(c, fi))
        fr = S.front(c, fi, dev_use)
        nfr = c['fourpi']['nframes'] or rd.n
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(dev_use)
        out, fld, summ = process_file(rd, fr, ctx, st, fi, nfr)
        if torch.cuda.is_available():
            summ['gpu_peak_gb'] = torch.cuda.max_memory_allocated(dev_use) / 1e9
        try:
            import resource
            summ['cpu_maxrss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        except ImportError:
            pass
        fo = U.save(fi, **out, **fld)
        U.record(fi, summ); merge_summary(U, files, fs)
        print(f'{st.cell} {fi}: good {summ["good_frac"]:.3f}, kinetics {summ["kin_frac"]:.3f}, chi2/dof median {summ["chi2_dof_median"]:.2f}, '
              f'sigma 2-4k e {np.round(summ["sig_med_nm_2_4k"], 2).tolist()} nm, total {summ["t_total"]:.0f}s -> {fo}', flush=True)
        del out, rd
    if ctx is not None:
        merge_summary(U, files, fs)


if __name__ == '__main__':
    main()
