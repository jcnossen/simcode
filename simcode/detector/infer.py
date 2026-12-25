"""Detection network loading and candidate row extraction: load_base, load_model, metadata_path, DEFAULT_CAL,
parse_rule, window_rows (simcode.detector.candidates, default 'merge')."""
import json
import os
from pathlib import Path
import torch

META_JSON = 'detector.json'

DEFAULT_CAL = dict(box=1.5, mix_T=1.0, prior_off=[0.0, 0.0],
                   note='default position-solve calibration (box / mix_T of the m1809 models, prior_off 0)')


def metadata_path(weights, meta=None):
    """Locate the JSON metadata file alongside a detection-network checkpoint (<stem>.json or detector.json)."""
    if meta:
        return meta
    w = os.path.abspath(weights)
    d = os.path.dirname(w)
    stem = os.path.splitext(w)[0] + '.json'
    if os.path.exists(stem):
        return stem
    return os.path.join(d, META_JSON)


def load_base(path, dev='cuda', meta=None):
    """Load a frozen DetectorNet (eval mode, requires_grad=False) and its metadata dict."""
    from .model import DetectorNet
    M = json.loads(Path(metadata_path(path, meta)).read_text())
    A = DetectorNet(**M['model']).to(dev)
    A.load_state_dict(torch.load(path, map_location=dev))
    A.eval()
    for p in A.parameters():
        p.requires_grad_(False)
    return A, M


def load_model(weights, meta=None, dev='cuda'):
    """Load DetectorNet in eval mode alongside its metadata dict."""
    from .model import DetectorNet
    M = json.load(open(metadata_path(weights, meta)))
    net = DetectorNet(**M['model']).to(dev)
    net.load_state_dict(torch.load(weights, map_location=dev))
    net.eval()
    return net, M


DEFAULT_RULE = 'merge'
DEFAULT_RULE_KW = dict(r0=0.6, k=1.0, cand_th=0.05)


def parse_rule(spec):
    """None / '' -> default ('merge', DEFAULT_RULE_KW); 'name' -> (name, kw); json / dict {'rule': name, ...} -> (name, kw)."""
    if not spec:
        return DEFAULT_RULE, dict(DEFAULT_RULE_KW)
    if isinstance(spec, str) and spec.lstrip().startswith('{'):
        spec = json.loads(spec)
    if isinstance(spec, dict):
        spec = dict(spec)
        return spec.pop('rule'), spec
    return (spec, dict(DEFAULT_RULE_KW) if spec == DEFAULT_RULE else {})


@torch.no_grad()
def window_rows(out, p_min=0.3, rule=None, rule_kw=None, model=None):
    """DetectorNet output [B, 1, 1 + 2 n, H, W] -> candidate dict (b, ix, iy, p, x, y, z, sx, sy, sz, N, sN, bg)."""
    from . import candidates as C
    rule, kw = rule, dict(rule_kw or {})
    if rule is None:
        rule, kw = DEFAULT_RULE, {**DEFAULT_RULE_KW, **kw}
    gs = int(getattr(model, 'grid_scale', 1)) if model is not None else 1
    if rule == 'merge' and gs > 1:
        kw.setdefault('R', 2 * gs)
    G = C.grid_from_output(out, model=model)
    return C.detect(G, rule, p_min=p_min, **kw)
