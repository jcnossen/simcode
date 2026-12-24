"""
Expert entry point of the SIMCODE v2 pipeline (same flags and file layout as the development pipeline; the user-facing CLI
is `python -m simcode.run`, which calls this module's stages with the production defaults).

  pass1    detection network + joint intensity solve (--v1net, --v1net_int): network per-frame intensities with covariance, per-frame
           bg, pattern-free position prior; candidates p >= cand_pmin are stored     (simcode/processing/v1net_front.py, v1net_alt_front.py)
  pattern  pattern k, per-step phases, depth, relative intensities and the per-angle phase drift eps(t), from the pass-1
           network intensities alone, with the per-orientation intensity map over the field of view, and the brightness noise c
           of the solve on the same clean emitter-windows
           (simcode/processing/pattern_estimation.py; stored in pattern_est.pt, used by every solve of the run)
  pass1_solve  the explicit intensity-domain pattern solve of the pass-1 rows (pass2_est_<f0>.npz, table tag est;
           simcode/processing/pattern_solve.py)
  pass2    pass2_est2_<f0>.npz, table tag est2: a copy of the pass-1 solve with p1_row = the row itself (the final design has no
           second network pass; the pass-2 networks of the earlier designs were removed, docs/DESIGN_HISTORY.md)
The stages run in this order (--stages, default all); each uses the files of the earlier ones (pattern_est.pt: the pattern of
pass1_solve and pass2).
Only the camera maps and the PSF are taken from --calib (in-situ calibration json).
Output region --crop x0,y0,size (px): default the region of the run's pass-1 files if they exist, else the whole frame
(square sensors; otherwise the largest top-left square).

Code path: the fast solve (simcode/solve/solve_fast.py, torch.compile of its LM step when available); the reference solve
(solve/solve.solve_emitters) is the test oracle.

Chunks are the units of the shared work driver (simcode/io/work.py): a finished chunk is skipped (--redo 1 repeats it),
every output is written atomically (a killed run leaves no truncated chunk file), the free disk space is checked before a
chunk starts (--min_free_gb), and each chunk leaves a small record (pass1_<f0>.json ...) from which runtime.json is merged.
With --claim 1 several copies of the same command (one per GPU, python -m simcode.io.launch) share the chunks of the
pass-1 and pass-2 stages; the pattern stage then runs in one of them, after all pass-1 chunks exist.

usage: python -m simcode.processing.run_uncalibrated --movie <tif> --calib <calib.json> --out <dir>
       [--stages pass1,pattern,pass1_solve,pass2] [--crop x0,y0,size] [--nframes N] [--chunk 6000] [--claim 1]
Outputs in --out: pass1_<f0>.npz, pattern_est.pt / pattern_est.json, pass2_<tag>_<f0>.npz, runtime.json, log.txt
"""
import argparse, glob, json, os, time
import numpy as np, torch
from simcode import config


COMPILE = 'auto'          # torch.compile of the solve's LM step when available (simcode/util/compile.py)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--movie', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stages', default='pass1,pattern,pass1_solve,pass2')
    ap.add_argument('--crop', default='')
    ap.add_argument('--margin', type=int, default=5)
    ap.add_argument('--chunk', type=int, default=6000)
    ap.add_argument('--nframes', type=int, default=0)
    ap.add_argument('--nn_min', type=float, default=3.0)
    ap.add_argument('--min_phot', type=float, default=300.0, help='window-photon cut of the clean emitter-windows of the pattern estimation, in '
                    'model photons (the PSF-model total); applied as min_phot x the photon scale of the rows '
                    '(--phot_scale: 1 for those models, V1_PHOT_RATIO for detected photon labels)')
    ap.add_argument('--phot_scale', type=float, default=0.0, help='photon convention of the pass-1 rows relative to model photons (the pattern '
                    'estimation scales its photon constants and --min_phot with it); 0 = auto: 1, or processing/v1net_front.V1_PHOT_RATIO (detected / '
                    'model photons) for detected labels')
    # deprecated (2026-11-19): the pattern stage always estimates the per-orientation intensity map (pattern_estimation.estimate_relmap);
    # 1 = that, 0 is ignored with a warning
    ap.add_argument('--intensity_map', type=int, default=1, choices=(0, 1))
    ap.add_argument('--redo', type=int, default=0)
    ap.add_argument('--claim', type=int, default=0)     # 1: claim each chunk (several workers on one output directory); no prefetch then
    ap.add_argument('--min_free_gb', type=float, default=2.0)   # a chunk is not started with less free space on the output file system
    ap.add_argument('--cal', default='', help="solve calibration json of the pass-1 rows (prior_off, ...; simcode.run writes the model's)")
    ap.add_argument('--cal_pass2', default='', help='solve calibration of a pass-2 model (default --cal)')
    ap.add_argument('--chunk_list', default='')         # explicit chunk starts, e.g. '12000,60000' (default: all)
    ap.add_argument('--solve_batch', type=int, default=16384)
    # the model's networks (simcode/detector + simcode/intensity_solve; processing/front.py)
    ap.add_argument('--detector', '--v1net', dest='detector', default='', help='weights of DetectorNet (detector.pt or v1net.pt)')
    ap.add_argument('--rule', '--v1net_rule', dest='rule', default='', help='candidate extraction rule (simcode.detector.candidates): merge or decode')
    ap.add_argument('--detector_meta', '--v1net_meta', dest='detector_meta', default='', help='metadata json if not next to detector weights')
    ap.add_argument('--sigma_scale', '--v1net_sigma_scale', dest='sigma_scale', default='', help='per-photon-bin sigma_scale json')
    ap.add_argument('--intensity', '--v1net_int', dest='intensity', default='', help='joint intensity solve config json (model.json key intensity)')
    ap.add_argument('--cov_scale_fit', type=int, default=0, choices=(0, 1), help='pattern stage: fit covariance scale a together with brightness noise c')
    ap.add_argument('--batch', '--v1net_batch', dest='batch', type=int, default=16, help='windows per network batch')
    ap.add_argument('--pattern_frames', default='', help='frame-to-angle assignment per cycle, e.g. "0,2,4;1,3,5" or "[[0,2,4],[1,3,5]]" (default: [[0,1,2],[3,4,5]])')
    ap.add_argument('--pitch_px', default='', help='pattern pitch search range lo,hi in pixels (default: 1.6,2.8)')
    ap.add_argument('--per_step_drift', type=int, default=0, choices=(0, 1), help='1: estimate per-step piezo phase drift dphi [T,K] with spatial split-half EB shrinkage')
    ap.add_argument('--depth_vs_nn', type=int, default=0, choices=(0, 1), help='pattern stage: also compute depth-vs-isolation diagnostic')
    ap.add_argument('--allow_neg_trough', type=int, default=-1, help='1: allow negative trough frames in pattern estimation; 0: require all I > 0; -1: auto from intensity json')
    return ap


class _SolveRows:
    """Columns read by the pass-1 pattern solve; the file also stores phot_t (another copy of I), bg and diagnostics."""
    def __init__(self, out):
        self.out = out

    def read(self, f0):
        with np.load(f'{self.out}/pass1_{f0}.npz') as rows:
            keys = ('X0', 'Y0', 'out', 'wstart', 'frame', 'p', 'phot', 'I', 'L', 'C', 'x', 'y',
                    'sx', 'sy', 'x_det', 'y_det', 'z', 'sz', 'bzx', 'bzy')
            return {k: rows[k] for k in keys}


def _solve_chunks(units, chunks):
    """(2026-11-21) Read the next input during the current solve, with the same one-chunk lookahead as the movie."""
    from simcode.io.movie import Prefetch
    reader = _SolveRows(units.out)
    if not units.use_claim:
        reader = Prefetch(reader, [(k,) for k in chunks if not units.done(k) and not units.failed(k)])
    try:
        for f0 in units.todo(chunks):
            yield f0, reader.read(f0)
    finally:
        if not units.use_claim: reader.close()


def photon_scale(a):
    """Conversion for the active pass-1 intensity readout, including pattern-only reruns."""
    if a.phot_scale:
        return a.phot_scale
    det = getattr(a, 'detector', '') or getattr(a, 'v1net', '')
    if not det:
        return 1.
    from pathlib import Path
    from simcode.detector.infer import metadata_path
    from simcode.processing.front import PHOT_RATIO
    meta = Path(metadata_path(config.resolve(det), config.resolve(getattr(a, 'detector_meta', '') or getattr(a, 'v1net_meta', ''))))
    label = json.loads(meta.read_text()).get('photon_label', 'detected')
    return {'model': 1., 'detected': PHOT_RATIO}[label]


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.intensity_map == 0:
        import warnings
        warnings.warn('--intensity_map 0 is deprecated and ignored', stacklevel=2)
    from simcode.util.proctitle import set_title; set_title('pipeline')
    for k in ('calib', 'cal', 'cal_pass2', 'detector', 'detector_meta', 'sigma_scale', 'intensity'):
        setattr(a, k, config.resolve(getattr(a, k)))
    a.phot_scale = photon_scale(a)
    a.movie = os.path.abspath(os.path.expanduser(a.movie))
    from simcode.io.movie import open_movie
    os.makedirs(a.out, exist_ok=True)
    movie = open_movie(a.movie)
    try:
        with open(f'{a.out}/log.txt', 'a') as log:
            _run_stages(a, movie, log)
    finally:
        if hasattr(movie, 'close'):
            movie.close()


def _run_stages(a, movie, log):
    from simcode.processing.common import load_calib, load_pass1_rows, chunk_read_plan
    from simcode.io.movie import Prefetch
    from simcode.io.work import Units, atomic_json, atomic_torch_save
    rt_path = f'{a.out}/runtime.json'
    RT = json.load(open(rt_path)) if os.path.exists(rt_path) else {}
    def say(*s):
        msg = ' '.join(str(v) for v in s); print(msg, flush=True); log.write(msg + '\n'); log.flush()
    units = lambda stage: Units(a.out, stage, claim=a.claim, redo=a.redo, min_free_gb=a.min_free_gb, log=say)
    def save_rt(stage=None, U=None):
        """runtime.json = the set-up entries of this process + the per-chunk records of the stage (merged, never overwritten by
        another worker's partial view)"""
        if U is not None: RT.setdefault(stage, {}).update({str(k): v for k, v in U.records(chunks).items()})
        atomic_json(rt_path, RT, indent=1)
    if a.crop: crop = tuple(int(v) for v in a.crop.split(','))
    elif glob.glob(f'{a.out}/pass1_*.npz'):
        from simcode.table import run_crop
        crop = tuple(int(v) for v in run_crop(a.out))                       # the region of the run's pass-1 files
    else:
        crop = (0, 0, int(min(movie.shape)))                                 # the whole frame
    nf = min(movie.n, a.nframes) if a.nframes else movie.n
    chunks = list(range(0, nf, a.chunk))
    if a.chunk_list: chunks = [int(v) for v in a.chunk_list.split(',')]
    t0 = time.time(); cal = load_calib(a.calib); RT['setup_psf_s'] = time.time() - t0
    say(f'movie {a.movie}: {movie.n} frames ({len(movie.parts)} parts), processing {nf} in {len(chunks)} chunks')
    stages = a.stages.split(',')
    bad = set(stages) - {'pass1', 'pattern', 'pass1_solve', 'pass2'}
    if bad: raise SystemExit(f'unknown stages {sorted(bad)} (pass1, pattern, pass1_solve, pass2)')
    prefetch = not a.claim                       # the next chunk's frames are read in a background thread (io/movie.Prefetch)

    if 'pass1' in stages:
        t0 = time.time()
        if not a.detector:
            raise SystemExit('stage pass1 needs --detector (DetectorNet weights)')
        from simcode.processing.front import WidefieldFront
        p1 = WidefieldFront(a.detector, int_cfg=a.intensity or None, meta=a.detector_meta or None,
                            rule=a.rule, sigma_scale=a.sigma_scale or None, calib=a.calib)
        say(f'pass1: physics JointIntensitySolve: {json.dumps(p1.cfg)}')
        RT['networks_pass1'] = dict(detector=a.detector, cal=a.cal, rule=a.rule or 'default', sigma_scale=a.sigma_scale or None,
                                    intensities=p1.cfg, phot_scale=a.phot_scale, window=p1.T)
        RT['fast'] = dict(batch=a.batch, solve_batch=a.solve_batch)
        torch.cuda.synchronize(); RT['setup_nets_s'] = time.time() - t0
        RT.setdefault('pass1', {})
        U = units('pass1')
        mv1 = movie
        if prefetch:
            mv1 = Prefetch(movie, chunk_read_plan(movie, [f0 for f0 in chunks if not U.done(f0)], a.chunk, nf, crop, a.margin, T=p1.T))
        for f0 in U.todo(chunks):
            tm = {}; t0 = time.time()
            R, info = p1.run_chunk(mv1, cal, f0, min(f0 + a.chunk, nf), crop=crop, margin=a.margin, timing=tm, batch=a.batch)
            tm['total'] = time.time() - t0
            U.save(f0, **R, X0=info['X0'], Y0=info['Y0'], S=info['S'], own=np.array(info['own']),
                   loaded=np.array(info['loaded']), crop=np.array(crop))
            U.record(f0, dict(tm, n_det=int(len(R['x'])), n_out=int(R['out'].sum()), frames=int(min(f0 + a.chunk, nf) - f0)))
            if getattr(p1, 'stats', None) is not None: RT['intensity_stats'] = dict(p1.stats)
            save_rt('pass1', U)
            say(f'pass1 f0={f0}: {len(R["x"])} detections, {int(R["out"].sum())} localizations; ' +
                ' '.join(f'{k} {v:.1f}s' for k, v in tm.items()))
        if prefetch: mv1.close()

    if 'pattern' in stages:
        UP = Units(a.out, 'pattern', pattern='pattern_est.pt', claim=a.claim, redo=not a.claim, log=say)
        for _ in UP.todo(['']):
            from simcode.processing.pattern_estimation import DEFAULT_PITCH_PX, estimate_pattern, estimate_brightness_noise
            t0 = time.time()
            po = json.load(open(a.cal)).get('prior_off')
            R = load_pass1_rows(a.out, chunks, crop, po)
            if po is not None: say(f'pattern: prior_off {po} px removed from the pass-1 priors')
            t_load = time.time() - t0
            t0 = time.time()
            if a.phot_scale != 1.0: say(f'pattern: rows in a photon convention {a.phot_scale:.3f} x model photons: min_phot {a.min_phot:g} -> '
                                        f'{a.min_phot * a.phot_scale:g}, photon weight cap / bins scaled alike')
            allow_neg = (a.allow_neg_trough != 0)
            if a.allow_neg_trough < 0 and a.intensity:
                try:
                    allow_neg = bool(json.load(open(a.intensity)).get('allow_neg_trough', True))
                except Exception:
                    allow_neg = True
            if allow_neg:
                say('pattern: allow_neg_trough=True (unbiased per-angle sum > 0 selection)')
            pitch_px = tuple(float(v) for v in a.pitch_px.split(',')) if a.pitch_px else DEFAULT_PITCH_PX
            P, info, clean = estimate_pattern(R, movie.shape, nn_min=a.nn_min, min_phot=a.min_phot * a.phot_scale, verbose=say, clean_rows=True,
                                              phot_scale=a.phot_scale, allow_neg_trough=allow_neg,
                                              per_step_drift=bool(a.per_step_drift),
                                              pattern_frames=(a.pattern_frames or None), depth_vs_nn=bool(a.depth_vs_nn),
                                              pitch_px=pitch_px)
            t_pat = time.time() - t0; t0 = time.time()
            c, binfo = estimate_brightness_noise(a.out, R, clean, P, a.cal, verbose=say, fit_scale=bool(a.cov_scale_fit))
            P['cmult'] = float(c); info['brightness_noise'] = binfo
            RT['pattern'] = dict(load_s=t_load, estimate_s=t_pat, brightness_noise_s=time.time() - t0, cmult=float(c))
            if a.cov_scale_fit:
                P['cov_scale'] = float(binfo['cov_scale']); RT['pattern']['cov_scale'] = P['cov_scale']
            atomic_json(f'{a.out}/pattern_est.json', info, indent=1, default=float)
            atomic_torch_save(P, f'{a.out}/pattern_est.pt')
            save_rt(); say(f'pattern estimation {RT["pattern"]["estimate_s"]:.1f}s -> {a.out}/pattern_est.pt')

    if 'pass1_solve' in stages:
        pats = [('est', f'{a.out}/pattern_est.pt')]
        for tag, pf in pats:
            Pt = torch.load(pf)
            from simcode.position_solve.widefield import pattern_cal
            scal1 = pattern_cal(a.cal, Pt)
            RT.setdefault(f'pass2_{tag}', {})
            U = units(f'pass2_{tag}')
            for f0, L in _solve_chunks(U, chunks):
                info = dict(X0=int(L['X0']), Y0=int(L['Y0']))
                tm = {}; t0 = time.time()
                from simcode.processing.pattern_solve import run_chunk_pattern_solve
                O = run_chunk_pattern_solve(L, info, Pt, scal1, timing=tm, solve_batch=a.solve_batch, compile=COMPILE)
                tm['total'] = time.time() - t0
                U.save(f0, **O, pattern=pf)
                U.record(f0, tm); save_rt(f'pass2_{tag}', U)
                say(f'pass2 [{tag}] f0={f0}: ' + ' '.join(f'{k} {v:.1f}s' for k, v in tm.items()))
    if 'pass2' in stages and a.detector:
        Pt = f'{a.out}/pattern_est.pt'
        RT.setdefault('pass2_est2', {})
        U = units('pass2_est2')
        for f0 in U.todo(chunks):
            with np.load(f'{a.out}/pass2_est_{f0}.npz') as E, np.load(f'{a.out}/pass1_{f0}.npz') as P1:
                O = {k: E[k] for k in E.files if k != 'pattern'}
                O['p1_row'] = np.flatnonzero(P1['out'].astype(bool)).astype(np.int64)
            assert len(O['p1_row']) == len(O['x_hy0'])
            U.save(f0, **O, pattern=Pt); U.record(f0, {}); save_rt('pass2_est2', U)
            say(f'pass2 [est2] f0={f0}: the pass-1 solve ({len(O["x_hy0"])} localizations)')
    elif 'pass2' in stages:
        raise SystemExit('stage pass2 needs --detector (DetectorNet weights)')
    say('done')


if __name__ == '__main__':
    main()
