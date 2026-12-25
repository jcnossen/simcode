"""
The models of SIMCODE v2 (a "model" = one trained detection network + its joint intensity solve, sigma calibration and solve
calibration) and where their files are.
There are no path settings (no config file, no environment variables): every function takes its paths as arguments and
every tool takes them on the command line (--movie, --out, --model, ...). The one default location is the repository's own
models folder, MODELS = <repo>/models, where the names of shipped networks and calibrations are looked up.

resolve(p) turns a model / calibration name or path into an absolute path: absolute paths and paths that exist relative to
the current directory are kept; otherwise the name is looked up under MODELS (also MODELS/calib and MODELS/insitu).
model_set(name) returns one model: the path of a model folder (model.json + the network and calibration files; simcode/run.py
lists the keys of a detection-network model), or of such a model.json, or a name of simcode/models.json (none is shipped now: the
first design's example models m1809 / g13 were removed with that design, docs/DESIGN_HISTORY.md).
"""
import json, os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = str(REPO / 'models')            # the repository's models folder (shipped networks and calibrations)


def resolve(p):
    """model / calibration name or path -> absolute path (see the module doc); the input unchanged if empty"""
    if not p: return p
    p = os.path.expanduser(str(p))
    if os.path.isabs(p) or os.path.exists(p): return os.path.abspath(p)
    cands = [os.path.join(MODELS, p), os.path.join(MODELS, 'calib', p), os.path.join(MODELS, 'insitu', p)]
    for c in cands:
        if os.path.exists(c): return c
    return cands[0]


def model(name):
    """calibration file shipped in the models folder, e.g. model('insitu/calib_0.5nM.json')"""
    return resolve(name)


# ---- models: the shipped ones are defined in simcode/models.json (next to this file); any other model is a folder
MODELS_FILE = Path(__file__).with_name('models.json')
MODEL_JSON = 'model.json'
_nets = None


def model_sets():
    """the whole models.json (models, '_production')"""
    global _nets
    if _nets is None: _nets = json.load(open(MODELS_FILE))
    return _nets


_REMOVED_MODEL_KEYS = frozenset({'det', 'emitter', 'emitter_pass2', 'cal_real',
                                   'v1net', 'v1net_json', 'v1net_int', 'v1net_sigma_scale', 'v1net_rule'})


def model_folder(path):
    """Load a model folder (or its model.json) -> model dict with absolute file paths, 'name' and 'folder'.
    Canonical keys: detector, detector_json, intensity, sigma_scale, cal_sim, psf."""
    f = os.path.join(path, MODEL_JSON) if os.path.isdir(path) else path
    S = json.load(open(f)); base = os.path.dirname(os.path.abspath(f))
    ent = [(k, v) for k, v in S.items() if not k.startswith('_')]
    if len(ent) != 1: raise ValueError(f'{f}: a model.json defines exactly one model, found {[k for k, _ in ent]}')
    name, M = ent[0]
    bad = sorted(k for k in M if k in _REMOVED_MODEL_KEYS)
    if bad:
        raise ValueError(f'{f}: removed legacy model keys {bad}; use canonical v2 keys (detector, intensity, sigma_scale)')
    ab = lambda v: v if os.path.isabs(v) else os.path.join(base, v)
    d = {}
    for k, v in M.items():
        if k.startswith('_'): continue
        d[k] = ab(v) if isinstance(v, str) and v else v
    d['name'] = name; d['folder'] = base
    return d


def is_model_folder(p):
    """True for a directory with a model.json, or a model.json file"""
    p = os.path.expanduser(str(p))
    return os.path.isfile(os.path.join(p, MODEL_JSON)) or (os.path.isfile(p) and p.endswith('.json'))


def model_set(name):
    """Resolve model name or folder -> dict of its files and name."""
    S = model_sets()
    if name and not name.startswith('_') and name in S:
        d = {k: v for k, v in S[name].items() if not k.startswith('_')}
        d['name'] = name
        return d
    if name and is_model_folder(name): return model_folder(os.path.expanduser(name))
    raise KeyError(f'model {name!r} is neither a model of {MODELS_FILE} ({[k for k in S if not k.startswith("_")]}) nor a folder with a {MODEL_JSON}')


def production():
    """the paper's production recipe ('_production' of models.json): selection, datasets (movie, calib, model)"""
    return model_sets()['_production']
