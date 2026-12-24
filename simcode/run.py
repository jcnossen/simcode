"""
SIMCODE v2 on a DMD-SIMFLUX DNA-PAINT movie, production settings.

  python -m simcode.run --movie <movie.tif> --calib <in-situ calib.json> --model <model folder> --out <dir>
  python -m simcode.run --dataset 1809_2 --data-root /mnt/data/dmdsf/bn_dnapaint --model <model folder> --out <dir>
                                                    (a paper dataset: movie under --data-root, calibration, crop)

Stages (each skipped if its outputs exist, unless --redo):
  1  pass 1      the detection network on every 6-frame window (start every 3 frames), the merge detection rule, and the joint
                 intensity solve at its detections: per-frame intensities with covariance, bg, pattern-free position prior;
                 candidates with p >= 0.3 are stored (simcode/processing/common.CAND_PMIN; processing/v1net_alt_front.py)
  2  pattern     illumination pattern (k, per-step phase / depth / relative intensity, per-angle phase drift, the
                 per-orientation intensity map over the field of view) estimated from the pass-1 network intensities, and the
                 dataset's brightness noise c (the solve's relative per-frame intensity scatter) from the same clean
                 emitter-windows
  3  solve       explicit intensity-domain pattern solve of the pass-1 rows (posterior over the fringe starts and the
                 non-kinetic / kinetic models, posterior sd) with the model's solve calibration and the estimated c
                 (processing/pattern_solve.py)
  4  pass 2      the 'pass 2' files (table tag est2) = the pass-1 solve (the final design has no second network pass)
  5  tables      the four localization tables (simcode/table.py; the torch_psf Dataset format): locs_p1_net, locs_p1_solve,
                 locs_p2_net, locs_p2_solve (THE RESULT: the pattern solve's position and posterior sd); summary.json. The
                 paper's selection (max(sx, sy) <= 12 nm on the rows with p >= 0.63 inside the crop) is applied when a table
                 is loaded: simcode.dataset.Dataset.select.
Output region: --crop x0,y0,size (px); default the whole frame (square sensors; else the largest top-left square). The
paper datasets (--dataset) carry their crop in models.json '_production'.
Networks and calibrations come from the model (--model, required): the path of a model folder with a model.json (or a name of
simcode/models.json, file names relative to the repository's models folder, simcode/config.py). The model.json entry of a
detection-network model: {"v1net": the detection network's weights (v1net.pt; train6 stage base, recalibrated by bn_recal),
"v1net_json": its v1net.json (default: next to the weights), "v1net_int": the read-out json (int.json, mode "jsolve": the joint
intensity solve jsolve.pt / jsolve.json of simcode.v1net.train_jlearn, solve "soft", allow_neg_trough), "v1net_sigma_scale": the
per-photon-bin sigma factors (simcode/v1net/sigma_scale.py), "cal_sim": optional solve calibration (default v1net.infer.DEFAULT_CAL,
written to <out>/cal_v1net.json)}. There are no single-file overrides: a model with other files is another model folder.
--dataset <name> takes movie, calibration and crop of a paper dataset from the '_production' entry of models.json; its movie path is
relative to the folder given with --data-root (the root of the DMD-SIMFLUX DNA-PAINT data). python -m simcode.pipeline: process.model
= such a folder.
Run record: <out>/run_config.json (+ run_config.yaml), written at the start (status 'running') and completed at the end
('done'): the fully resolved settings, sha256 of the movie / calibration / every model file, code commit, environment,
pattern and selection outcome (simcode/util/runconfig.py; README "Run record").
  python -m simcode.run --config <run_config.json> --out <new dir>     re-run with exactly the settings of a record
Code path: batched network windows (run_uncalibrated --v1net_batch), the exact fast solve, torch.compile of the solve's LM step when
available.
Set CUDA_VISIBLE_DEVICES to choose the GPU; several GPUs: the same command once per GPU with --claim 1
(python -m simcode.io.launch --gpus 1,2 -- python -m simcode.run ... --claim 1): the chunks of pass 1 and pass 2 are
shared between the copies, the stages in between run in one of them.
A 6000-frame 0.5 nM chunk takes ~0.5 min (pass 1 + solve) on an idle RTX 3090.
"""
import argparse, json, os, sys, time
from simcode import config

PROD = config.production()


def _uncal(args):
    from simcode.processing import run_uncalibrated
    run_uncalibrated.main(args)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1].strip(), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='', help='run_config.json of an earlier run (or its directory): re-run with exactly its settings '
                    '(movie, calibration, model files, crop, chunking, selection); arguments given after it override single settings; '
                    'a warning is printed for every input file, git commit or fixed value that differs from the record')
    ap.add_argument('--dataset', default='', help="a paper dataset (models.json '_production': " + ', '.join(PROD['datasets']) + '): '
                    'sets --movie (under --data-root), --calib, --crop (and --model if the dataset names one)')
    ap.add_argument('--data-root', default='', help="with --dataset: the folder the dataset's movie path is relative to "
                    '(e.g. /mnt/data/dmdsf/bn_dnapaint)')
    ap.add_argument('--movie', default='', help='movie .tif (further parts movie_X1.tif ... are found automatically)')
    ap.add_argument('--calib', default='', help='in-situ PSF / camera calibration json (e.g. insitu/calib_1809_2_psf_v2.json)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='', help='the model (required, or from --config): the path of a model folder with a model.json '
                    '(a detection-network model: keys v1net, v1net_int, ...), or a name of simcode/models.json')
    ap.add_argument('--claim', type=int, default=0, help='1: several copies of this command share the chunks (one copy per GPU)')
    ap.add_argument('--min_free_gb', type=float, default=2.0, help='a chunk is not started with less free space on the output file system')
    ap.add_argument('--crop', default='', help='output region x0,y0,size (px); default: the whole frame (a --dataset: its crop)')
    ap.add_argument('--chunk', type=int, default=6000)
    ap.add_argument('--chunk_list', default='', help="process only these chunk starts, e.g. '12000'")
    ap.add_argument('--nframes', type=int, default=0)
    ap.add_argument('--drift', default='', help='optional drift [F,2] px (e.g. DME output): the tables get x_dc, y_dc and the '
                    'selection region uses the corrected positions')
    ap.add_argument('--intensity_map', type=int, default=1, choices=(0, 1), help='deprecated (2026-11-19): the pattern stage always '
                    'estimates the per-orientation intensity map over the field of view (processing/pattern_estimation.estimate_relmap); '
                    '0 is ignored with a warning')
    ap.add_argument('--phot_scale', type=float, default=0.0, help='photon convention of the pass-1 rows relative to the model photons the '
                    'pattern estimation constants were set in (run_uncalibrated --phot_scale): 0 = auto (1, or '
                    'processing/v1net_front.V1_PHOT_RATIO for detected photon labels); e.g. the measured detected / model photon ratio of a data set')
    ap.add_argument('--pattern_frames', default='', help='frame-to-angle assignment per 6-frame cycle, e.g. "0,2,4;1,3,5" or "[[0,2,4],[1,3,5]]" (default: [[0,1,2],[3,4,5]])')
    ap.add_argument('--pitch_px', default='', help='pattern pitch search range lo,hi in pixels (default: 1.6,2.8)')
    ap.add_argument('--title', default='', help='optional process title')
    ap.add_argument('--per_step_drift', type=int, default=0, choices=(0, 1), help='1: enable per-step piezo phase drift dphi [6,K] with spatial EB shrinkage')
    ap.add_argument('--cov_scale_fit', default='model', choices=('model', '0', '1'), help='pattern stage: fit the covariance scale a of the '
                    'network intensity covariance with the brightness noise c (Sigma = a^2 Sigma_net + c^2 diag(mu^2)); model = the model.json '
                    'key pattern_cov_scale (default false: c only, as before)')
    ap.add_argument('--redo', type=int, default=0)
    return ap


def resolve(ap, argv, extra_models=None):
    """arguments -> (a, model dict, pass-1 solve calibration): the dataset, the model's files and the defaults filled in"""
    a = ap.parse_args(argv)
    if a.dataset:
        D = PROD['datasets'].get(a.dataset)
        if D is None: ap.error(f'unknown dataset {a.dataset!r} ({", ".join(PROD["datasets"])})')
        if not (a.model or D['model']): ap.error(f'dataset {a.dataset}: no model is defined for it; give --model')
        if not a.movie and not a.data_root: ap.error(f'--dataset {a.dataset}: give --data-root (the folder its movie {D["movie"]} is in) or --movie')
        a.movie = a.movie or os.path.join(a.data_root, D['movie']); a.calib = a.calib or D['calib']; a.model = a.model or D['model']; a.crop = a.crop or D.get('crop', '')
    if not a.movie or not a.calib: ap.error('--movie and --calib are required (or --dataset)')
    if not a.model: ap.error('--model is required (a name of simcode/models.json or a model folder), or --dataset')
    if extra_models and a.model in extra_models:
        N = dict(extra_models[a.model], name=a.model)
    else:
        try:
            N = config.model_set(a.model)
        except (KeyError, ValueError, OSError) as e:
            ap.error(str(e))
    a.detector = N.get('detector') or N.get('v1net', '')
    a.detector_meta = N.get('detector_json') or N.get('v1net_json', '')
    raw_rule = N.get('rule') if 'rule' in N else N.get('v1net_rule', '')
    a.rule = json.dumps(raw_rule) if isinstance(raw_rule, dict) else raw_rule
    a.sigma_scale = N.get('sigma_scale') or N.get('v1net_sigma_scale', '')
    a.intensity = N.get('intensity') or N.get('v1net_int', '')
    a.cov_scale_fit = int(bool(N.get('pattern_cov_scale', False))) if a.cov_scale_fit == 'model' else int(a.cov_scale_fit)
    if not a.detector:
        ap.error(f'model {N["name"]!r} needs detector weights (model.json key "detector" or legacy "v1net")')
    a.cal_pass2 = N.get('cal_sim_pass2', '')
    return a, N, N.get('cal_sim') or ''


def settings_of(a, cal):
    """Fully resolved settings of a run (run_config.json 'settings')."""
    r = config.resolve
    return dict(dataset=a.dataset, movie=os.path.abspath(os.path.expanduser(a.movie)), calib=r(a.calib), out=os.path.abspath(a.out), model=getattr(a, 'model_name', a.model),
                cal=r(cal), cal_pass2=r(a.cal_pass2), detector=r(a.detector), detector_meta=r(a.detector_meta),
                sigma_scale=r(getattr(a, 'sigma_scale', '')), intensity=r(getattr(a, 'intensity', '')),
                pattern_frames=getattr(a, 'pattern_frames', ''), pitch_px=getattr(a, 'pitch_px', ''),
                per_step_drift=int(getattr(a, 'per_step_drift', 0)),
                cov_scale_fit=a.cov_scale_fit, crop=a.crop, phot_scale=a.phot_scale, chunk=a.chunk, chunk_list=a.chunk_list, nframes=a.nframes,
                drift=os.path.abspath(a.drift) if a.drift else '', claim=a.claim, min_free_gb=a.min_free_gb, redo=a.redo)


def fixed_values():
    """Fixed settings recorded in run_config.json."""
    from simcode.processing import run_uncalibrated as RU, pattern_estimation as PE
    from simcode.processing.common import CAND_PMIN
    from simcode import table as SP
    d = vars(RU.build_parser().parse_args(['--movie', 'x', '--calib', 'x', '--out', 'x']))
    return dict(stages='pass1 (detector + intensity_solve), pattern (+ brightness noise), position_solve, tables',
                cand_pmin=CAND_PMIN, p_good=SP.P_GOOD,
                solve_c='estimated per run with the pattern (pattern_estimation.estimate_brightness_noise; pattern_est.pt cmult)',
                intensity_map='estimated by the pattern stage, used by every solve (pattern_estimation.estimate_relmap)',
                kinetic_model='posterior average of non-kinetic and kinetic fits, BIC penalty 2 ln T (position_solve.widefield.model_average)',
                brightness_noise_rows=PE.BN_NMAX,
                compile=RU.COMPILE,
                margin=d['margin'], nn_min=d['nn_min'], min_phot=d['min_phot'], batch=d['batch'],
                solve_batch=d['solve_batch'], pattern_pitch_search_px=list(PE.DEFAULT_PITCH_PX),
                crop_default='the whole frame (square sensors)',
                tables={k: f'{v} (tag {SP.TABLES[k][0]}, {SP.TABLES[k][1]})' for k, v in SP.TABLE_DOC.items()}, default_table=SP.DEFAULT_TABLE,
                table_format='torch_psf Dataset HDF5',
                selection='applied at load (Dataset.select: max(sx, sy) <= 12 nm, p >= 0.63, inside the crop)', prefetch=True)


def _from_config(path, rest):
    """--config: (argv that reproduces the record + the arguments given after it, the record, legacy overrides, extra models)"""
    from simcode.util import runconfig as RC
    REC = RC.load(path)
    if not REC.get('settings'): raise SystemExit(f'--config {path}: no settings in this record (status {REC.get("status")!r})')
    extra_models = {}
    M = REC.get('model') or {}
    if M.get('name') and M.get('definition') and M['name'] not in config.model_sets():
        extra_models[M['name']] = {k: v for k, v in M['definition'].items() if k not in ('name', 'folder')}
    argv = RC.rerun_argv(REC)
    W = REC.get('overrides') or {}
    if W.get('model') and isinstance(W['model'], dict):
        for name, mdef in W['model'].items():
            extra_models.setdefault(name, mdef)
    if W.get('pitch_px') and '--pitch_px' not in argv:
        argv += ['--pitch_px', ','.join(str(float(v)) for v in W['pitch_px'])]
    if W.get('crop') and '--crop' not in argv:
        argv += ['--crop', ','.join(str(float(v)) for v in W['crop'])]
    if W.get('pattern_frames') and '--pattern_frames' not in argv:
        pf = W['pattern_frames']
        argv += ['--pattern_frames', json.dumps(pf) if isinstance(pf, list) else str(pf)]
    return argv + rest, REC, (W or None), extra_models


def model_files(settings):
    """Metadata and optional intensity config files opened indirectly by WidefieldFront."""
    from simcode.detector.infer import metadata_path
    from simcode.processing.front import intensity_config
    files = {}
    det = settings.get('detector') or settings.get('v1net')
    if det:
        files['detector_meta'] = metadata_path(det, settings.get('detector_meta') or settings.get('v1net_meta'))
    int_cfg = settings.get('intensity') or settings.get('v1net_int')
    if int_cfg:
        alt = intensity_config(int_cfg)
        if alt.get('psf') or alt.get('calib'):
            files['template_psf'] = alt.get('psf') or alt.get('calib')
    return files


def main(argv=None):
    from simcode.util import runconfig as RC
    argv = list(sys.argv[1:] if argv is None else argv); argv0 = list(argv)
    ap = build_parser()
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False); pre.add_argument('--config', default='')
    c, rest = pre.parse_known_args(argv)
    REC = None; W = None; extra_models = None
    if c.config:
        argv, REC, W, extra_models = _from_config(c.config, rest)
    a, N, cal = resolve(ap, argv, extra_models=extra_models)
    if a.intensity_map == 0:
        print('simcode.run: WARNING --intensity_map 0 is deprecated and ignored', file=sys.stderr, flush=True)
    a.model_name = N['name']
    from simcode.util.proctitle import set_title; set_title(a.title or 'run')
    from simcode.io.work import Units, atomic_json
    os.makedirs(a.out, exist_ok=True)
    if a.detector and not cal:
        from simcode.detector.infer import DEFAULT_CAL
        cal = os.path.abspath(os.path.join(a.out, 'cal_detector.json')); atomic_json(cal, DEFAULT_CAL, indent=1)
    S = settings_of(a, cal); FX = fixed_values()
    files = dict(cal=S['cal'], cal_pass2=S['cal_pass2'], detector=S['detector'], sigma_scale=S['sigma_scale'],
                 intensity=S['intensity'])
    files.update(model_files(S))
    rerun_of = None
    if REC is not None:
        warn = RC.verify(REC, fixed=FX)
        for w in warn: print('simcode.run --config: WARNING', w, file=sys.stderr, flush=True)
        cf = c.config if os.path.isfile(c.config) else os.path.join(c.config, RC.NAME)
        rerun_of = dict(config=os.path.abspath(cf), sha256=RC.sha256(cf), status_of_source=REC.get('status'), arguments_after_config=rest, differences=warn)
    RC.log_command(a.out, 'simcode.run', argv0)
    RC.start(a.out, S, FX, RC.model_record(N['name'], N, files), RC.calib_record(a.calib),
             RC.movie_record(a.movie, a.nframes, a.chunk, a.chunk_list, pattern_frames=a.pattern_frames or None),
             overrides=W, rerun_of=rerun_of, argv=argv0)
    try:
        ST = _stages(a, N, cal, Units, atomic_json)
    except BaseException as e:
        RC.finish(a.out, error=f'{type(e).__name__}: {e}')
        raise
    from simcode.util import compile as torch_compile
    RC.finish(a.out, timing=ST, extra=dict(torch_compile_used=torch_compile._STATE.get('ok')))
    print('done', json.dumps(ST), flush=True)


def _stages(a, N, cal, Units, atomic_json):
    t00 = time.time(); ST = {}
    common = ['--movie', a.movie, '--calib', a.calib, '--out', a.out, '--chunk', str(a.chunk), '--redo', str(a.redo),
              '--claim', str(a.claim), '--min_free_gb', str(a.min_free_gb), '--cal', cal]
    if a.detector:
        common += ['--detector', a.detector] + (['--detector_meta', a.detector_meta] if a.detector_meta else []) + (['--rule', a.rule] if getattr(a, 'rule', '') else [])
        common += ['--cal_pass2', a.cal_pass2 or cal] + (['--sigma_scale', a.sigma_scale] if getattr(a, 'sigma_scale', '') else []) \
            + (['--intensity', a.intensity] if getattr(a, 'intensity', '') else [])
    if a.crop: common += ['--crop', a.crop]
    if a.phot_scale: common += ['--phot_scale', repr(float(a.phot_scale))]
    if a.cov_scale_fit: common += ['--cov_scale_fit', '1']
    if getattr(a, 'pattern_frames', ''): common += ['--pattern_frames', str(a.pattern_frames)]
    if getattr(a, 'pitch_px', ''): common += ['--pitch_px', str(a.pitch_px)]
    if getattr(a, 'per_step_drift', 0): common += ['--per_step_drift', '1']
    if a.chunk_list: common += ['--chunk_list', a.chunk_list]
    if a.nframes: common += ['--nframes', str(a.nframes)]
    # 1-2: pass 1 + pattern (the pattern stage only uses the calibration's prior_off, identical in all pass-1 calibrations)
    t0 = time.time()
    need_pat = a.redo or not os.path.exists(f'{a.out}/pattern_est.pt')
    if not need_pat:
        import torch
        if torch.load(f'{a.out}/pattern_est.pt', map_location='cpu', weights_only=False).get('relmap') is None:
            print(f'simcode.run: WARNING the existing {a.out}/pattern_est.pt was made without the intensity map (a run before '
                  '2026-11-19); it is kept (--redo 1 re-estimates it)', file=sys.stderr, flush=True)
    _uncal(common + ['--stages', 'pass1' + (',pattern' if need_pat else '')])
    ST['pass1_pattern_s'] = time.time() - t0
    # 3: pattern solve of the pass-1 rows
    t0 = time.time()
    _uncal(common + ['--stages', 'pass1_solve'])
    ST['solve_s'] = time.time() - t0
    # 4: pass 2
    t0 = time.time()
    _uncal(common + ['--stages', 'pass2'])
    ST['pass2_s'] = time.time() - t0
    # 5: tables (with --claim 1 the tables are written by one of the copies; the others skip them)
    from simcode import table as SP
    from simcode import psf as spsf
    px = spsf.read_calib(config.resolve(a.calib))['pixelsize_um'] * 1e3
    crop = tuple(float(v) for v in a.crop.split(',')) if a.crop else SP.run_crop(a.out)
    from simcode.processing.common import CAND_PMIN
    from simcode.processing.run_uncalibrated import photon_scale
    summ = dict(movie=a.movie, calib=a.calib, model=N['name'], cal_pass1=cal, cal_pass2=a.cal_pass2, cand_pmin=CAND_PMIN,
                photons=f'pass-1 photon scale {photon_scale(a):g} relative to model photons',
                run_config='run_config.json (the complete, resolved settings of this run)')
    wrote = False
    for _ in Units(a.out, 'table', pattern=SP.DEFAULT_TABLE + '.hdf5', claim=a.claim, redo=not a.claim, title=False).todo(['']):
        for name, (info, files) in SP.write_tables(a.out, px, a.drift or None, crop).items():
            summ[name] = {k: v for k, v in info.items() if k != 'columns'}; summ[name]['files'] = files
            summ.setdefault('columns', {})[name] = info['columns']; wrote = True
            print(f'{name}: {info["n_rows"]} rows (the paper\'s selection: {info["n_main"]}, median sigma {info["median_sigma_nm"]:.2f} nm), '
                  f'sel {info["n_sel"]} -> {files}', flush=True)
        summ['default_table'] = SP.DEFAULT_TABLE
    ST['total_s'] = time.time() - t00
    summ['timing'] = ST
    if wrote or not os.path.exists(os.path.join(a.out, 'summary.json')):
        atomic_json(os.path.join(a.out, 'summary.json'), summ, indent=1, default=str)
    return ST


if __name__ == '__main__':
    main(sys.argv[1:])
