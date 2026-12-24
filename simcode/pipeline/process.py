"""Stage f (process): python -m simcode.run on the movie with the dataset's calibration, model, crop, and pitch range."""
import json, os


def model_of(ds):
    """(model argument for simcode.run, model name, model dict with absolute paths or None for models.json)"""
    from simcode import config
    p = ds.c['process']
    name = p['model'] or ds.c['train']['model']
    if name and not os.path.exists(str(name)):
        try:
            config.model_set(name); return name, name, None
        except KeyError:
            pass
    f = name if name and os.path.exists(str(name)) else os.path.join(ds.out, 'train', 'model.json')
    if os.path.isdir(f): f = os.path.join(f, config.MODEL_JSON)
    with open(f) as fp:
        S = json.load(fp)
    base = os.path.dirname(os.path.abspath(f))
    (n, s), = [(k, v) for k, v in S.items() if not k.startswith('_')]
    s = {k: os.path.join(base, v) if isinstance(v, str) and v and not k.startswith('_') and not os.path.isabs(v) else v for k, v in s.items()}
    return os.path.abspath(f), n, s


def argv(ds, out, calib=None, nframes=None, chunk_list=None, model=None):
    p = ds.c['process']
    model_arg, _, _ = model if model is not None else model_of(ds)
    calib = calib or p['calib'] or ds.summary('psf')['calib']
    a = ['--movie', ds.movie, '--calib', calib, '--out', out, '--model', model_arg, '--chunk', p['chunk']]
    pf = ds.c.get('pattern', {}).get('pattern_frames')
    if pf:
        a += ['--pattern_frames', ';'.join(','.join(str(int(x)) for x in row) for row in pf)]
    pitch = tuple(float(v) for v in ds.c['pattern']['pitch_px'])
    if pitch != (1.6, 2.8):
        a += ['--pitch_px', f'{pitch[0]:g},{pitch[1]:g}']
    cr = crop_of(ds)
    if cr: a += ['--crop', ','.join(str(v) for v in cr)]
    n = p['nframes'] if nframes is None else nframes
    if n: a += ['--nframes', n]
    cl = p['chunk_list'] if chunk_list is None else chunk_list
    if cl: a += ['--chunk_list', cl]
    a += ['--title', 'auto-process']
    return a + [str(v) for v in p['extra']]


def crop_of(ds):
    p = ds.c['process']
    if p['crop']: return [float(v) for v in p['crop']]
    from simcode.io.movie import open_movie
    H, W = open_movie(ds.movie).shape[-2:]
    return None if (H, W) == (120, 120) else [5.0, 5.0, float(min(H, W) - 10)]


def cycle_subset(out):
    """row counts of the windows that start at a cycle boundary (frame % 6 == 0): for interleaved acquisitions the windows at
    6c + 3 mix two acquisition cycles (assumption 1); the rows are selected at load (LocalizationPipeline.dataset_pass1 / 2)"""
    from simcode.dataset import Dataset
    r = {}
    for n, p in (('locs_p1_net', 1), ('locs_p2_net', 2)):
        try: L = Dataset.from_run(out, pass_=p, kind='net', info=False)
        except FileNotFoundError: continue
        r[n] = int((L['frame'] % 6 == 0).sum())
    return r


def run(ds):
    import hashlib
    ns = model_of(ds)
    a0 = argv(ds, 'X', model=ns)
    from simcode import config as SC
    calib = SC.resolve(a0[a0.index('--calib') + 1])
    def content(f):                           # a calib json by its text (the keys of earlier runs), a psf.zip by its sha256
        if not os.path.exists(f): return f
        with open(f, 'rb') as fp:
            b = fp.read()
        try: return b.decode()
        except UnicodeDecodeError: return 'sha256:' + hashlib.sha256(b).hexdigest()
    key = hashlib.sha1(json.dumps([a0, content(calib), ns[2]]).encode()).hexdigest()[:10]
    out = os.path.join(ds.dir('process'), 'run_' + key)     # keyed by arguments, calibration and model: chunk files are never stale
    g = ds.gpu(10)
    ds.sh(['-m', 'simcode.run'] + argv(ds, out, model=ns), os.path.join(ds.dir('process'), 'run.log'), gpu=g)
    with open(os.path.join(out, 'summary.json')) as fp:
        S = json.load(fp)
    pe_path = os.path.join(out, 'pattern_est.json')
    if os.path.exists(pe_path):
        with open(pe_path) as fp:
            pe = json.load(fp)
    else:
        pe = {}
    r = dict(run=out, run_config=os.path.join(out, 'run_config.json'), model=ns[1], summary=S)
    if ds.c['process']['cycle_aligned_only']: r['cycle_rows'] = cycle_subset(out)
    chk = []
    pit = _pitch(pe)
    if pit:
        lo, hi = ds.c['pattern']['pitch_px']
        chk.append(dict(name='estimated pitch inside pattern.pitch_px', value=pit, ok=all(lo < v < hi for v in pit)))
    from simcode import table as SP
    n = S.get(SP.DEFAULT_TABLE, {}).get('n_rows', 0)
    chk.append(dict(name='rows > 0', value=n, ok=n > 0))
    r['pattern_pitch_px'] = pit
    return dict(r, checks=chk)


def _pitch(pe):
    try:
        return [float(pe['k'][a]['pitch_px']) for a in ('0', '1')]
    except Exception:
        return None
