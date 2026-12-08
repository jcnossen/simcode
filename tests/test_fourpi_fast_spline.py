"""4Pi multichannel simulator: fast_spline (simulate.spline_eval strided gather) on / off gives bit-identical scenes (GPU)."""
import json
import pytest
import torch

from test_fourpi_ddp import PSF, REG_WORK

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='4Pi simulator is CUDA-only')


def test_fourpi_scene_fast_spline_identical(tmp_path):
    from pathlib import Path
    from simcode.detector.sim4pi import Sim4Pi, wide_preset
    if not Path(PSF).exists():
        pytest.skip('4Pi PSF not available')
    f = tmp_path/'live.json'; f.write_text(json.dumps(wide_preset(PSF, REG_WORK)))
    out = {}
    for fast in (False, True):
        S = Sim4Pi(str(f), 5, 2, size=32)
        S.sim.fast_spline = fast
        sc = next(S.training_scenes(1, 0))
        out[fast] = {k: v.clone() for k, v in sc.items() if torch.is_tensor(v)}
    assert out[False].keys() == out[True].keys()
    for k in out[False]:
        assert torch.equal(out[False][k], out[True][k]), k
