"""TIRF AcquisitionSim render paths (GPU): what is and is not identical.
  * packed IndexedSplines bank vs the per-PSF loop (sim.render_psf): the noiseless emitter light (record_em) and psf_sum are
    bit-identical (measured 2026-12-08);
  * render_slice (active emitters / needed frames only) vs the full 18-frame render sliced afterwards: NOT scene-identical. The
    per-emitter PSF member (psf_var: torch.randint over the PSF bank) and the halo amplitudes are drawn for the active emitters only
    (Na draws instead of N), so the RNG streams differ: the same emitters, positions and photons, a different PSF-variant / halo draw
    per emitter (max |d em| 5.6 % of the peak, window light sum 0.7 %, psf_sum <= 0.005 on one scene). Same distribution: checked
    here on the light statistics of several scenes."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='TIRF simulator is CUDA-only')


def _scene(packed=True, sliced=True, halo=None, seed=7):
    from simcode.simulate.acquisition import AcquisitionSim
    torch.manual_seed(5)
    rs = AcquisitionSim('0.5nM', 32, 32, 18, seed=1)
    if halo is not None:
        rs.p['halo'] = halo
    rs.render_slice = slice(6, 12) if sliced else None
    rs.record_psf_sum = True; rs.record_em = True
    if not packed:
        rs._packed_bank = None
    torch.manual_seed(seed)
    sc = rs.scene(4)
    em = sc['em'] if sliced else sc['em'][:, 6:12]
    ps = sc['gt']['psf_sum'] if sliced else sc['gt']['psf_sum'][:, 6:12]
    on = sc['gt']['onf'][:, 6:12].sum(1) > 0
    return em, ps, on


def test_packed_bank_matches_per_psf_loop():
    em1, ps1, on1 = _scene(packed=True)
    em0, ps0, on0 = _scene(packed=False)
    assert torch.equal(on1, on0)
    assert torch.equal(em1, em0)
    assert torch.equal(ps1, ps0)


def test_render_slice_same_emitters_same_distribution():
    rs_, rf_ = [], []
    for seed in range(6):
        ems, pss, on = _scene(sliced=True, seed=seed)
        emf, psf, onf = _scene(sliced=False, seed=seed)
        assert torch.equal(on, onf)                                       # the same emitters are ON in the window
        rs_.append(pss[on].mean()); rf_.append(psf[on].mean())
        assert abs(float(ems.sum()/emf.sum()) - 1) < 0.03                 # the same photons, up to the PSF-variant draw
    a, b = torch.stack(rs_), torch.stack(rf_)
    assert abs(float(a.mean() - b.mean())) < 3*float(torch.cat([a, b]).std())/6**0.5 + 1e-4
