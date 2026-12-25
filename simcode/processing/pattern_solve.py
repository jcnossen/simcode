"""Explicit widefield position solve on stored pass-1 rows (stage pass1_solve of processing/run_uncalibrated.py)."""
import json, os, time
import numpy as np, torch
from simcode.processing.common import pattern_frames


def _np(r):
    """Queue the columns on their producing stream, then wait once before exposing the host arrays."""
    cpu = {k: (v.float() if v.is_floating_point() else v).to('cpu', non_blocking=True) for k, v in r.items()}
    for dev in {v.device for v in r.values() if v.is_cuda}:
        torch.cuda.current_stream(dev).synchronize()
    return {k: v.numpy() for k, v in cpu.items()}


def z_inputs(R, idx, tt):
    """z outputs of stored pass-1 rows (columns z, sz, bzx, bzy) -> z, lsz, bz of the solve input."""
    return dict(z=tt(R['z'][idx]), lsz=torch.log(tt(R['sz'][idx])), bz=torch.stack([tt(R['bzx'][idx]), tt(R['bzy'][idx])], 1))


def run_chunk_pattern_solve(R, info, pattern, solve_cal, dev='cuda', solve_batch=16384, timing=None, compile='auto'):
    """Explicit widefield position solve (simcode.position_solve.widefield.solve_emitters) on the `out` pass-1 rows."""
    from simcode.position_solve import widefield as PS
    from simcode.position_solve.pattern import relmap_factors
    timing = timing if timing is not None else {}
    t_ = time.time()
    cal = json.load(open(solve_cal)) if isinstance(solve_cal, str) else dict(solve_cal)
    keep = R['out'].astype(bool)
    X0, Y0 = info['X0'], info['Y0']
    ws = R['wstart'][keep]
    idx_all = np.flatnonzero(keep)
    n = len(idx_all)
    T = int(R['I'].shape[1])
    def tt(a):
        return torch.from_numpy(np.asarray(a)).to(dev, dtype=torch.float32, non_blocking=True)
    uw, inv = np.unique(ws, return_inverse=True)
    PW = pattern_frames(pattern, (uw[:, None] + np.arange(T)[None]).reshape(-1), X0, Y0, dev).reshape(len(uw), T, 5)
    G = {k: tt(R[k][idx_all]) for k in ('I', 'L', 'C', 'x', 'y', 'sx', 'sy', 'x_det', 'y_det')}
    G.update(z_inputs(R, idx_all, tt))
    binv = torch.tensor(inv, device=dev)
    RG = relmap_factors(pattern.get('relmap'), G['x'], G['y'])
    acc = {k: [] for k in ('r', 's_cal', 'kin', 'p', 'q', 'dnll', 'r_map', 'z_hy0', 'sz_cal', 'cov_xz', 'cov_yz', 'z_prior')}
    for c0 in range(0, n, solve_batch):
        sl = slice(c0, c0 + solve_batch)
        o = dict(I=G['I'][sl], L=G['L'][sl], C=G['C'][sl], x=G['x'][sl] - X0, y=G['y'][sl] - Y0, lsxy=torch.log(torch.stack([G['sx'][sl], G['sy'][sl]], 1)),
                 x_det=G['x_det'][sl] - X0, y_det=G['y_det'][sl] - Y0, z=G['z'][sl], lsz=G['lsz'][sl], bz=G['bz'][sl])
        if RG is not None: o['relg'] = RG[sl]
        so = PS.solve_emitters(o, PW, binv[sl], cal, kin=cal.get('kin', os.environ.get('SIMCODE_SOLVE_KIN', 'average')), compile=compile)
        so.update(PS.z_columns(o, so))
        if 'dnll' not in so: so['dnll'] = torch.full_like(so['q'], float('nan'))
        for k in acc: acc[k].append(so.get(k, so['r']))
    r0 = torch.stack([G['x'], G['y']], 1) - torch.tensor(cal['prior_off'], device=dev, dtype=torch.float32)[None]
    sp = torch.stack([G['sx'], G['sy']], 1)
    zn, szn, cvn = PS.z_given_xy(dict(z=G['z'], lsz=G['lsz'], bz=G['bz']), r0, r0, sp)
    net = dict(x_net=r0[:, 0], y_net=r0[:, 1], sx_net=sp[:, 0], sy_net=sp[:, 1], z_net=zn, sz_net=szn,
               cov_xz_net=cvn[:, 1], cov_yz_net=cvn[:, 2])
    solved = {k: torch.cat(v).float() if v else torch.empty((0, 2) if k in ('r', 's_cal', 'r_map') else (0,), device=dev)
              for k, v in acc.items()}
    A = _np(dict(solved, **net))
    out = {}
    out['x_hy0'] = A['r'][:, 0] + X0; out['y_hy0'] = A['r'][:, 1] + Y0
    out['sig_hy0'] = A['s_cal'].mean(1) if n else np.zeros(0, np.float32)
    out['kin_hy'] = A['kin'].astype(np.float32)
    out['fringe_hy'] = np.full(n, np.nan, np.float32)
    out['pf_hy'] = A['p'].astype(np.float32)
    out['chi2_hy'] = A['q'].astype(np.float32)
    out['B_hy'] = np.full(n, np.nan, np.float32); out['Klin_hy'] = np.full(n, np.nan, np.float32)
    out['sx_cal'] = A['s_cal'][:, 0]; out['sy_cal'] = A['s_cal'][:, 1]
    out['q_dof'] = A['q'].astype(np.float32)
    out['phot'] = R['phot'][idx_all].astype(np.float32)
    out['x_prior'] = R['x'][idx_all].astype(np.float32); out['y_prior'] = R['y'][idx_all].astype(np.float32)
    out['dnll'] = A['dnll'].astype(np.float32)
    out['x_map'] = A['r_map'][:, 0] + X0; out['y_map'] = A['r_map'][:, 1] + Y0
    for k in ('z_hy0', 'sz_cal', 'cov_xz', 'cov_yz', 'z_prior'): out[k] = A[k]
    out.update({k: A[k] for k in net})
    out = {k: np.asarray(v, np.float32) for k, v in out.items()}
    if str(dev).startswith('cuda'):
        torch.cuda.synchronize()
    timing['solve'] = timing.get('solve', 0) + time.time() - t_
    out.update(wstart=ws, frame=R['frame'][keep], p=R['p'][keep], I_net=R['I'][keep])
    return out
