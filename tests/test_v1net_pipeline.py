"""The detection-network model type of the processing pipeline (simcode.run --model <folder with model.json>;
simcode/processing/front.py). Needs a CUDA GPU; a tiny synthetic SIM movie (120 x 120 px, 240 frames, 6-frame pattern).
  folder  a model folder: a randomly initialised small detection network (detector.pt + detector.json, stage base) and a 1-D sigma
          calibration (sigma_scale.json); intensity readout uses the parameter-free physics JointIntensitySolve directly
  front   WidefieldFront.run_chunk: the pass-1 chunk-file columns / shapes
  e2e     simcode.run on the synthetic movie with a stand-in for the detection network's maps (box sums of the movie: centroid position,
          window photons; the trained network is not needed to test the plumbing) and the joint intensity solve as the read-out:
          pass 1 -> pattern estimation -> pattern solve -> 'pass 2' (= the pass-1 solve) -> the four tables; the pattern pitch is
          recovered, the solved positions are closer to the emitters than the prior
  refused stages other than 'base' (the removed DetectorNetI / DetectorNetP2 / DetectorNetD2)
Run: python tests/test_v1net_pipeline.py (or pytest tests)."""
from contextlib import closing
import json, os, sys, tempfile
import numpy as np
import pytest
torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
from simcode import config

CALIB = config.resolve('g13/calib_gauss1.3.psf.zip')
H = 120; NF = 240; PITCH = 2.2
SMALL = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, unet_shared_features=[8, 16], unet_combiner_features=[8, 16, 32],
             unet_combiner_output_features=16, output_head_features=4)


def movie_tif(path, seed=0):
    """sparse blinking emitters excited by a SIM pattern (pitch PITCH px, angles 0 / 90 deg, 3 phase steps each; the modulation at each
    emitter's position), electrons -> ADU with the calibration's maps"""
    from simcode.processing.common import load_calib
    c = load_calib(CALIB)
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :H].astype(np.float32)
    k = 2 * np.pi / PITCH
    e = np.zeros((NF, H, H), np.float32)
    truth = []
    for _ in range(500):
        x0, y0 = r.uniform(12, H - 12, 2); f0 = int(r.integers(0, NF - 30)); dur = int(r.integers(12, 30)); ph = r.uniform(600, 1400)
        g = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.3 ** 2)) / (2 * np.pi * 1.3 ** 2)
        for f in range(f0, f0 + dur):
            s = f % 6; a = s // 3; phi = 2 * np.pi * (s % 3) / 3
            kr = k * (x0 if a == 0 else y0)                  # the excitation at the emitter's position
            e[f] += ph / 6 * 3 * g * (1 + 0.9 * np.cos(kr - phi)) / 2
        truth.append((x0, y0, f0, dur))
    e = r.poisson(e + 2.0).astype(np.float32)
    adu = e / c['gain'] + c['offset'][None]
    import tifffile
    tifffile.imwrite(path, adu.astype(np.uint16))
    return truth


def stand_in_maps(A, x):
    """Stand-in DetectorNet output from box sums of the frames: out [B, 1, 11, H, W] with p = 0.99 at the local maxima
    of the window sum, x, y = background-subtracted centroid of the 9 x 9 box, N = the box sum, sigma 0.15 px."""
    import torch.nn.functional as F
    B, T, h, w = x.shape
    box = lambda v: F.avg_pool2d(v, 3, 1, 1) * 9
    s = x.sum(1, keepdim=True)
    bs = box(s)
    mx = (F.max_pool2d(bs, 5, 1, 2) == bs) & (bs > 600)
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device).float(), torch.arange(w, device=x.device).float(), indexing='ij')
    b9 = lambda v: F.avg_pool2d(v, 9, 1, 4) * 81
    sb = s - 12.
    cx = b9(sb * xx) / b9(sb).clamp(min=1); cy = b9(sb * yy) / b9(sb).clamp(min=1)
    out = torch.zeros(B, 1, 11, h, w, device=x.device)
    out[:, 0, 0] = mx[:, 0].float() * 0.99
    out[:, 0, 1] = cx[:, 0]; out[:, 0, 2] = cy[:, 0]; out[:, 0, 3] = 0.1
    out[:, 0, 4] = 12.0; out[:, 0, 5] = bs[:, 0]
    out[:, 0, 6:8] = 0.15; out[:, 0, 8] = 0.05; out[:, 0, 9] = 1.; out[:, 0, 10] = 20.
    return out, out[:, 0].clone()


def model_folder(d, stage='base'):
    """A detection-network-only model folder (no Stage-2 weights needed); stage != 'base' is refused."""
    from simcode.detector.model import DetectorNet
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(0)
    torch.save(DetectorNet(**SMALL).state_dict(), f'{d}/detector.pt')
    json.dump(dict(model=SMALL, stage=stage, photon_label='detected'), open(f'{d}/detector.json', 'w'))
    json.dump(dict(bin='N', edges=[0, 1000, 1e9], sz=[1.0, 1.0]), open(f'{d}/sigma_scale.json', 'w'))
    json.dump(dict(tiny=dict(detector='detector.pt', detector_json='detector.json', sigma_scale='sigma_scale.json', psf=CALIB)),
              open(f'{d}/model.json', 'w'))
    return d


def test_front_columns(monkeypatch):
    from simcode.detector.model import DetectorNet
    from simcode.processing.front import WidefieldFront
    from simcode.processing.common import load_calib
    from simcode.psf import open_movie
    monkeypatch.setattr(DetectorNet, 'forward', lambda self, x: stand_in_maps(self, x)[0])
    with tempfile.TemporaryDirectory() as d:
        movie_tif(f'{d}/m.tif'); model_folder(f'{d}/model')
        front = WidefieldFront(f'{d}/model/detector.pt', calib=CALIB, sigma_scale=f'{d}/model/sigma_scale.json')
        with closing(open_movie(f'{d}/m.tif')) as movie:
            R, info = front.run_chunk(movie, load_calib(CALIB), 0, 24, crop=(5, 5, 110))
    n = len(R['x']); assert n > 0
    ref = dict(wstart=(), x=(), y=(), sx=(), sy=(), z=(), sz=(), bzx=(), bzy=(), p=(), phot=(), phot_t=(6,), I=(6,), sI=(6,), bg=(), L=(6, 6),
               out=(), tc=(), frame=(), x_det=(), y_det=())      # the columns of the pass-1 chunk files
    for k, s in ref.items():
        assert k in R and R[k].shape == (n, *s), (k, R[k].shape if k in R else None)
    assert np.allclose(R['sI'], np.sqrt((R['L'] ** 2).sum(-1)), rtol=1e-5)
    assert np.isfinite(R['I']).all()
    assert R['wstart'].dtype == np.int64 and R['out'].dtype == bool
    assert info['S'] == 120 and info['own'] == (0, 24)


def test_refused():
    from simcode.detector import infer
    from simcode import run as R
    with tempfile.TemporaryDirectory() as d:
        for st in ('int', 'p2', 'p2det'):
            model_folder(f'{d}/{st}', stage=st)
            with pytest.raises(ValueError, match='stage'):
                infer.load_model(f'{d}/{st}/detector.pt', dev='cpu')
        model_folder(f'{d}/m')
        json.dump(dict(tiny=dict(psf=CALIB)), open(f'{d}/m/model.json', 'w'))            # no detector weights
        with pytest.raises(SystemExit):
            R.resolve(R.build_parser(), ['--movie', 'x.tif', '--calib', CALIB, '--model', f'{d}/m', '--out', f'{d}/o'])


def test_run_end_to_end(monkeypatch):
    from simcode.detector.model import DetectorNet
    from simcode import run as R, table as SP
    monkeypatch.setattr(DetectorNet, 'forward', lambda self, x: stand_in_maps(self, x)[0])
    with tempfile.TemporaryDirectory() as d:
        truth = movie_tif(f'{d}/m.tif'); model_folder(f'{d}/model')
        R.main(['--movie', f'{d}/m.tif', '--calib', CALIB, '--model', f'{d}/model', '--out', f'{d}/out', '--chunk', '240'])
        pe = json.load(open(f'{d}/out/pattern_est.json'))
        k0 = 2 * np.pi / PITCH      # the pixel grid cannot tell k from 2 pi - k without precise sub-pixel positions: either is accepted
        for ang in '01':
            ke = 2 * np.pi / float(pe['k'][ang]['pitch_px'])
            assert min(abs(ke - k0), abs(ke - (2 * np.pi - k0))) < 0.1, pe['k'][ang]
        for t in SP.TABLES:
            T = SP.build_table(f'{d}/out', SP.TABLES[t][0], kind=SP.TABLES[t][1])[0]
            assert len(T['x']) > 100 and T['I'].shape == (len(T['x']), 6) and 'z' in T and 'sx' in T
        T2 = SP.build_table(f'{d}/out', 'est2', kind='solve')[0]; T1 = SP.build_table(f'{d}/out', 'est', kind='solve')[0]
        assert np.allclose(T2['x'], T1['x']) and (T2['p1_index'] == np.arange(len(T2['x']))).all()          # 'pass 2' = the pass-1 solve
        rec = json.load(open(f'{d}/out/run_config.json'))
        assert rec['status'] == 'done' and rec['settings']['detector'].endswith('detector.pt') and 'detector_meta' in rec['model']['files']
        tx = np.array([t[:2] for t in truth])
        def err(T):
            m = T['p'] > 0.9; xy = np.stack([T['x'][m], T['y'][m]], 1)
            return np.sqrt(np.median(((xy[:, None] - tx[None]) ** 2).sum(-1).min(1)))
        e_prior = err(dict(x=T1['x_prior'], y=T1['y_prior'], p=T1['p'])); e_solve = err(T1)
        print('median nearest-emitter distance prior', e_prior, 'solved', e_solve)
        assert e_solve <= e_prior + 0.02


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-x', '-q', '-s']))
