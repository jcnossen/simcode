"""Self-contained end-to-end SIMCODE TIRF-SIM example (global scope, no CLI args).

Demonstrates the complete workflow from settings + calibration to trained models and inference:
  1. Simulate a TIRF-SIM TIFF movie directly using the training data simulator (SimWindow).
  2. Train DetectorNet on simulated 6-frame windows.
  3. Fit per-photon-bin uncertainty calibration (sigma_scale.json).
  4. Train IntensityEstimator Stage 1 (per-frame intensities + covariance, cov_pool='per_frame').
  5. Fine-tune IntensityEstimator Stage 2 through the differentiable position solver (iso_fraction=0.2).
  6. Assemble a standard model folder (model.json + int.json + weights + PSF).
  7. Run simcode.run inference on the simulated movie and load the resulting localizations.

Run directly on a CUDA GPU:
    python examples/train_and_run_tirf.py

The default step counts below are small so the full pipeline finishes in a few minutes as a runnable demo.
For full production training, increase the step counts to the values noted in the comments.
"""
import gc
import json
import shutil
from pathlib import Path

import numpy as np
import tifffile
import torch

from simcode.dataset import Dataset
from simcode.detector import sigma_scale as det_sigma_scale
from simcode.detector import train as det_train
from simcode.detector.sim import SimWindow
from simcode.intensity_solve import train_intensity_estim
from simcode.psf import camera_maps, read_calib
from simcode import run as simcode_run

# ======================================================================================
# 1. ALL SETTINGS (edit here — no CLI arguments)
# ======================================================================================
REPO = Path(__file__).resolve().parent.parent
OUT_DIR = Path('./simcode_tirf_example').resolve()

# Shipped calibrated vectorial PSF + per-pixel sCMOS camera maps (120 x 120 px)
CALIB_PSF = REPO / 'models' / 'm1809' / 'calib_1809_2_psf_v4_axis.psf.zip'

# Simulated test movie settings (generated directly via SimWindow)
MOVIE_SIZE = 120         # px (matches the 120x120 camera maps in CALIB_PSF)
MOVIE_FRAMES = 600       # 100 six-frame SIM cycles
MOVIE_CROP = '10,10,100' # x0,y0,size (px) for inference

# Training budgets (small demo values; comments show full production values)
DET_STEPS = 400          # full training: 120_000
SIGMA_SCALE_BATCHES = 10 # full calibration: 150
INT_S1_STEPS = 300       # full training: 40_000
INT_S2_STEPS = 100       # full fine-tuning: 2_000
BATCH_SIZE = 16
SEED = 20261229

# Live GPU scene simulator config (spatially uniform emitters + exponential blinking)
LIVE_SIM_CONFIG = {
    'calib': str(CALIB_PSF),
    'dens': '0.006,0.05',                  # active emitters per camera pixel
    'tau': [15.0, 60.0],                   # exponential blinking on-time range (frames)
    'bgr': '0.5,15',                       # per-frame background photon range
    'photon_scale': 1.4,
    'no_bright_tail': True,
    'k': [[3.0356, 0.0641], [-0.0721, 3.033]],
    'seed': SEED,
}

# DetectorNet architecture and training config
DETECTOR_MODEL_CONFIG = {
    'window': 6,
    'max_intensity': 20000,
    'max_bg': 100,
    'enable3D': True,
    'input_scale': 0.01,
    'input_offset': 3,
    'unet_shared_features': [24, 48],
    'unet_combiner_features': [32, 64, 128],
    'unet_combiner_output_features': 48,
    'output_head_features': 16,
    'use_rn': True,
}

# IntensityEstimator architecture (per-frame covariance pooling)
INT_MODEL_CONFIG = {
    'K': 25,
    'cin_det': 24,                         # matches DetectorNet unet_shared_features[0]
    'cs': 24,
    'ch': [24, 48, 80],
    'cf': 32,
    'hc': 32,
    'red_blocks': 1,
    'm_ch': 48,
    'cov_pool': 'per_frame',
}

# ======================================================================================
# 2. PREPARE DIRECTORIES AND WRITE LIVE SIMULATOR CONFIG
# ======================================================================================
OUT_DIR.mkdir(parents=True, exist_ok=True)
LIVE_JSON = OUT_DIR / 'live.json'
LIVE_JSON.write_text(json.dumps(LIVE_SIM_CONFIG, indent=2))

DET_DIR = OUT_DIR / 'runs' / 'det'
INT_S1_DIR = OUT_DIR / 'runs' / 'int_s1'
INT_S2_DIR = OUT_DIR / 'runs' / 'int_s2'
MODEL_DIR = OUT_DIR / 'model'
INFER_DIR = OUT_DIR / 'inference'

# ======================================================================================
# 3. SIMULATE A SELF-CONTAINED TIRF-SIM TEST MOVIE
# ======================================================================================
MOVIE_PATH = OUT_DIR / 'sim_movie.tif'
GT_PATH = OUT_DIR / 'sim_ground_truth.npz'

print(f'\n=== [1/7] Simulating {MOVIE_FRAMES}-frame ({MOVIE_SIZE}x{MOVIE_SIZE}) TIRF-SIM movie ===')
cal_meta = read_calib(str(CALIB_PSF))
cam_maps = camera_maps(str(CALIB_PSF))
gain = float(cal_meta['camera']['gain_e_per_adu'])
offset_adu = cam_maps['offset_adu'] if (cam_maps and 'offset_adu' in cam_maps) else float(cal_meta['camera']['offset_adu'])

movie_sim = SimWindow(
    LIVE_SIM_CONFIG,
    seed=SEED + 100,
    batch=1,
    size=MOVIE_SIZE,
    halo=0,
    device='cuda',
    label_min=200.0,
    photon_label='detected',
    movie_frames=MOVIE_FRAMES,
)
scene = next(movie_sim.scenes(1, seed=SEED + 100))
frames_e = scene['frames'][0].detach().cpu().numpy().astype(np.float32)  # [T, H, W] in photo-electrons
frames_adu = np.clip(np.round(frames_e / gain + offset_adu), 0, 65535).astype(np.uint16)
tifffile.imwrite(str(MOVIE_PATH), frames_adu)

gt = scene['gt']
np.savez_compressed(
    str(GT_PATH),
    x=gt['x'].detach().cpu().numpy(),
    y=gt['y'].detach().cpu().numpy(),
    z=gt['z'].detach().cpu().numpy(),
    t0=gt['t0'].detach().cpu().numpy(),
    t1=gt['t1'].detach().cpu().numpy(),
    phot=gt['phot'].detach().cpu().numpy(),
    patt=scene['patt'][0].detach().cpu().numpy(),
)
print(f'Wrote {MOVIE_PATH} {frames_adu.shape} uint16 and {GT_PATH}')

del movie_sim, scene, frames_e, frames_adu
gc.collect()
torch.cuda.empty_cache()

# ======================================================================================
# 4. TRAIN DETECTORNET
# ======================================================================================
print(f'\n=== [2/7] Training DetectorNet ({DET_STEPS} steps) ===')
DET_CFG_PATH = OUT_DIR / 'detector_train.json'
DET_CFG_PATH.write_text(json.dumps({
    'live': str(LIVE_JSON),
    'out': str(DET_DIR),
    'seed': SEED,
    'steps': DET_STEPS,
    'batch': BATCH_SIZE,
    'size': 64,
    'halo': 0,
    'lr': 1e-4,
    'warmup': min(100, DET_STEPS // 2),
    'label_min': 200.0,
    'photon_label': 'detected',
    'val_batches': 4,
    'log_every': max(50, DET_STEPS // 4),
    'save_every': DET_STEPS,
    'tb_image_every': 0,
    'tb_crlb_every': 0,
    'resume': False,
    'model': DETECTOR_MODEL_CONFIG,
}, indent=2))
det_train.main(['--config', str(DET_CFG_PATH)])
# Note: for full production runs, optionally recalibrate BatchNorm running stats via simcode.detector.bn_recal.

gc.collect()
torch.cuda.empty_cache()

# ======================================================================================
# 5. CALIBRATE DETECTOR UNCERTAINTIES (sigma_scale.json)
# ======================================================================================
print(f'\n=== [3/7] Fitting sigma_scale ({SIGMA_SCALE_BATCHES} batches) ===')
SIGMA_SCALE_PATH = DET_DIR / 'sigma_scale.json'
det_sigma_scale.main([
    '--model', str(DET_DIR / 'detector.pt'),
    '--live', str(LIVE_JSON),
    '--out', str(SIGMA_SCALE_PATH),
    '--nb', str(SIGMA_SCALE_BATCHES),
    '--p_min', '0.5',
    '--label_min', '200.0',
])

gc.collect()
torch.cuda.empty_cache()

# ======================================================================================
# 6. TRAIN INTENSITY ESTIMATOR — STAGE 1 (INTENSITY & COVARIANCE)
# ======================================================================================
print(f'\n=== [4/7] Training IntensityEstimator Stage 1 ({INT_S1_STEPS} steps) ===')
INT_S1_CFG_PATH = OUT_DIR / 'int_stage1.json'
INT_S1_CFG_PATH.write_text(json.dumps({
    'base': str(DET_DIR / 'detector.pt'),
    'sigma_scale': str(SIGMA_SCALE_PATH),
    'live': str(LIVE_JSON),
    'out': str(INT_S1_DIR),
    'seed': SEED + 1,
    'stage': 'intensity',
    'steps': INT_S1_STEPS,
    'batch': BATCH_SIZE,
    'val_batch': BATCH_SIZE,
    'val_batches': 4,
    'size': 64,
    'lr': 5e-4,
    'warmup': min(50, INT_S1_STEPS // 4),
    'log_every': max(50, INT_S1_STEPS // 3),
    'ckpt_every': INT_S1_STEPS,
    'save_every': INT_S1_STEPS,
    'resume': False,
    'model': INT_MODEL_CONFIG,
}, indent=2))
train_intensity_estim.main(['--config', str(INT_S1_CFG_PATH)])

gc.collect()
torch.cuda.empty_cache()

# ======================================================================================
# 7. FINE-TUNE INTENSITY ESTIMATOR — STAGE 2 (END-TO-END DIFFERENTIABLE SOLVER)
# ======================================================================================
print(f'\n=== [5/7] Fine-tuning IntensityEstimator Stage 2 ({INT_S2_STEPS} steps, iso_fraction=0.2) ===')
INT_S2_CFG_PATH = OUT_DIR / 'int_stage2.json'
INT_S2_CFG_PATH.write_text(json.dumps({
    'base': str(DET_DIR / 'detector.pt'),
    'sigma_scale': str(SIGMA_SCALE_PATH),
    'live': str(LIVE_JSON),
    'out': str(INT_S2_DIR),
    'init_from': str(INT_S1_DIR / 'intensity_estim_ema.pt'),
    'seed': SEED + 2,
    'stage': 'solve',
    'solve_kin': 'none',
    'iso_fraction': 0.2,
    'iso_val_per_bin': 8,
    'steps': INT_S2_STEPS,
    'batch': BATCH_SIZE,
    'val_batch': BATCH_SIZE,
    'val_batches': 4,
    'size': 64,
    'lr': 1e-4,
    'min_lr': 1e-5,
    'warmup': min(20, INT_S2_STEPS // 4),
    'log_every': max(25, INT_S2_STEPS // 2),
    'ckpt_every': INT_S2_STEPS,
    'save_every': INT_S2_STEPS,
    'resume': False,
    'model': INT_MODEL_CONFIG,
}, indent=2))
train_intensity_estim.main(['--config', str(INT_S2_CFG_PATH)])

gc.collect()
torch.cuda.empty_cache()

# ======================================================================================
# 8. ASSEMBLE MODEL FOLDER (model.json + int.json + weights + PSF)
# ======================================================================================
print(f'\n=== [6/7] Assembling model folder -> {MODEL_DIR} ===')
MODEL_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy2(DET_DIR / 'detector.pt', MODEL_DIR / 'detector.pt')
shutil.copy2(DET_DIR / 'detector.json', MODEL_DIR / 'detector.json')
shutil.copy2(SIGMA_SCALE_PATH, MODEL_DIR / 'sigma_scale.json')
shutil.copy2(INT_S2_DIR / 'intensity_estim_ema.pt', MODEL_DIR / 'intensity_estim.pt')
shutil.copy2(INT_S2_DIR / 'intensity_estim_ema.json', MODEL_DIR / 'intensity_estim.json')
shutil.copy2(CALIB_PSF, MODEL_DIR / 'calib.psf.zip')

(MODEL_DIR / 'int.json').write_text(json.dumps({
    'mode': 'intensity_estim',
    'weights': 'intensity_estim.pt',
    'meta': 'intensity_estim.json',
    'p_joint': 0.5,
    'allow_neg_trough': True,
}, indent=2))

(MODEL_DIR / 'model.json').write_text(json.dumps({
    'tirf_example': {
        'detector': 'detector.pt',
        'detector_json': 'detector.json',
        'sigma_scale': 'sigma_scale.json',
        'intensity': 'int.json',
        'psf': 'calib.psf.zip',
    },
}, indent=2))
print('Model folder contents:', sorted(p.name for p in MODEL_DIR.iterdir()))

# ======================================================================================
# 9. RUN INFERENCE ON THE SIMULATED MOVIE AND INSPECT RESULTS
# ======================================================================================
print(f'\n=== [7/7] Running simcode.run inference -> {INFER_DIR} ===')
if INFER_DIR.exists():
    shutil.rmtree(INFER_DIR)
simcode_run.main([
    '--movie', str(MOVIE_PATH),
    '--calib', str(CALIB_PSF),
    '--model', str(MODEL_DIR),
    '--crop', MOVIE_CROP,
    '--solve_kin', 'none',
    '--out', str(INFER_DIR),
])

ds = Dataset.from_run(str(INFER_DIR))
sel = ds.select(max_precision_nm=16.25, min_score=0.63)
print(f'\nDone! Total localizations: {len(ds):,}, selected (sigma <= 16.25 nm, p >= 0.63): {len(sel):,}')
if len(sel):
    px_nm = float(cal_meta['pixelsize_um']) * 1e3
    sig_nm = np.maximum(sel.crlb[:, 0], sel.crlb[:, 1]) * px_nm
    print(f'Median reported lateral sigma: {np.median(sig_nm):.2f} nm')
