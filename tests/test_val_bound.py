"""train_direct stage-2 validation data carry the consistent position bound (eval_position.consistent_bound) at the truth (GPU)."""
import json
from pathlib import Path

import pytest
import torch

LIVE = Path('/home/jc/simcode2/out/exp_schemes/wide36_unified/live_wide36.args.json')
META = Path('/home/jc/simcode2/out/intens/tirf_v3_slope/ckpts/direct_int_ema_step10000.json')
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and LIVE.exists() and META.exists()), reason='GPU + wide36 live args / v3 run')


def test_val_data_consistent_bound():
    from simcode.intensity_solve.train_direct import DirectIntensityTask
    from simcode.detector.infer import load_base
    from simcode.detector.sigma_scale import load as load_scale
    m = json.loads(META.read_text())
    t = DirectIntensityTask()
    t.A, _ = load_base(m['base'], 'cuda'); t.cal = load_scale(m['sigma_scale']); t.val_solve = True
    cfg = dict(live=str(LIVE), size=64, halo=0, label_min=200., photon_label='detected', model=dict(P=17), seed=3, batch=4, val_batches=1, p_val=0.5)
    v = t.build_val_data(cfg, dict(dev='cuda', rank=0))[0]
    c = v['crxy']
    ok = torch.isfinite(c).all((1, 2))
    assert ok.float().mean() > 0.9         # nan only where the pattern alone cannot localize (ON within one pattern angle only)
    tr = c[ok].diagonal(dim1=1, dim2=2).sum(1).div(2).sqrt()*108.33
    assert 2 < float(tr.median()) < 40                                    # nm, a sane bound
    assert torch.allclose(c[ok], c[ok].transpose(1, 2), atol=1e-6)
