"""simcode.simulate.spline_eval.evaluate_values = torch-psf's SplinePSF.evaluate_splines (value, separable backend), bit for bit,
and the TIRF training scenes with AcquisitionSim.fast_spline on / off are identical (GPU part)."""
import time
from pathlib import Path

import pytest
import torch

CALIB = Path(__file__).resolve().parents[1]/'models'/'m1809'/'calib_1809_2_psf_v4_axis.psf.zip'


def _spline(device):
    from simcode.psf import calib_psf
    return calib_psf(str(CALIB), 41, device=device)


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_evaluate_values_bit_identical(device):
    from simcode.simulate.spline_eval import evaluate_values, supported
    spl = _spline(device)
    if not supported(spl):
        pytest.skip('spline backend is not the separable one')
    g = torch.Generator().manual_seed(0)
    n = 37
    pos = torch.stack([torch.rand(n, generator=g) - 0.5, torch.rand(n, generator=g) - 0.5, torch.rand(n, generator=g)*0.7 - 0.05], 1).to(device)
    nk = len(spl.knots)
    ids = torch.randint(0, nk, (n,), generator=g).to(device)
    ref = spl.evaluate_splines(pos, ids, False)
    assert torch.equal(evaluate_values(spl, pos, ids), ref)
    # broadcast positions over a second index axis (the two pattern-angle stamps of one emitter), small chunks
    ids2 = torch.randint(0, nk, (n, 2), generator=g).to(device)
    ce = spl.chunk_elems
    try:
        spl.chunk_elems = 4*spl.Lw**2*5
        ref2 = spl.evaluate_splines(pos[:, None, :], ids2, False)
        assert torch.equal(evaluate_values(spl, pos[:, None, :], ids2), ref2)
    finally:
        spl.chunk_elems = ce
    assert evaluate_values(spl, pos[:0], ids[:0]).shape == (0, 41, 41)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='TIRF simulator is CUDA-only')
def test_tirf_scene_fast_spline_identical():
    from simcode.simulate.acquisition import AcquisitionSim
    out = {}
    for fast in (False, True):
        torch.manual_seed(5)
        rs = AcquisitionSim('0.5nM', 32, 32, 18, seed=1)
        rs.render_slice = slice(6, 12); rs.fast_scatter = True; rs.record_psf_sum = True; rs.fast_spline = fast
        torch.manual_seed(7)
        sc = rs.scene(4)
        out[fast] = (sc['frames'].clone(), sc['gt']['psf_sum'].clone())
        if fast:
            assert isinstance(getattr(rs, '_fast_eval', None), tuple)      # the fast path was taken
    assert torch.equal(out[False][0], out[True][0]) and torch.equal(out[False][1], out[True][1])
