"""The 'wide' training preset (simcode.simulate.batches.TrainingBatches(preset='wide'), acquisition.WIDE): per-FOV settings inside
the ranges, scenes render, the option is opt-in and refuses the combinations it does not support. The bit-identity of the
default path (no preset) with the code before the option was checked against b6295ed on SimWindow live_v3 scenes (mix 1 and 2)."""
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


@cuda
def test_wide_draws_in_ranges_and_render():
    from simcode.simulate.batches import TrainingBatches, WIDE_PAPER_MED
    from simcode.simulate.acquisition import WIDE
    torch.manual_seed(0)
    g = TrainingBatches(32, 32, 6, preset='wide', bgr=(0.5, 4.0))
    o = g.emitter_batch(12, paper=True)
    assert o['preset'] == 'wide' and o['frames'].shape == (12, 6, 32, 32) and torch.isfinite(o['frames']).all()
    w = o['wide']
    for key, rng in (('spacing', WIDE['spacing']), ('depth_sd', WIDE['depth_sd']), ('step_rel_sd', WIDE['step_rel_sd']),
                     ('ang_sd', WIDE['ang_sd']), ('struct_frac', WIDE['struct_frac'])):
        assert float(w[key].min()) >= rng[0] - 1e-6 and float(w[key].max()) <= rng[1] + 1e-6, key
    assert torch.allclose(w['relint'].sum(1), torch.full((12,), 2.0, device=w['relint'].device))
    assert torch.allclose(w['bg_ang'].sum(1), torch.full((12,), 2.0, device=w['bg_ang'].device))
    assert float(w['bg_ang'][:, 0].min()) >= WIDE['bg_ang0'][0] - 1e-6 and float(w['bg_ang'][:, 0].max()) <= WIDE['bg_ang0'][1] + 1e-6
    assert w['k'].shape == (12, 2, 2)
    assert set(o['bgmode_fov'].tolist()) <= {0, 1, 2}
    assert WIDE_PAPER_MED == (450.0, 800.0)
    # the settings vary per FOV (not one draw per batch)
    assert w['spacing'][:, 0, 0].std() > 0 and w['relint'][:, 0].std() > 0


@cuda
def test_wide_refuses_other_batches_and_mixing():
    from simcode.simulate.batches import TrainingBatches
    g = TrainingBatches(16, 16, 6, preset='wide')
    with pytest.raises(ValueError):
        g.emitter_batch(2, preset='0.5nM')
    with pytest.raises(ValueError):
        TrainingBatches(16, 16, 6, preset='narrow')
