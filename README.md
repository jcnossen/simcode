# SIMCODE

[Open the bead calibration app](https://jcnossen.github.io/simcode/) in a WebGPU-enabled browser.

SIMCODE is a hybrid deep-learning and physics-based localization framework for high-density modulation-enhanced SMLM (**TIRF-SIM / DMD-SIMFLUX** and **4Pi-SIMFLUX**). Instead of asking a neural network to memorize a fixed illumination pattern, SIMCODE splits localization into three stages:

1. **Detection (`DetectorNet`)** — Detects candidate emitters and predicts initial 2D/3D positions and uncertainties from each 6-frame illumination cycle (2 pattern orientations × 3 phase steps).
2. **Per-frame intensity & covariance (`IntensityEstimator` / `IntensityEstimator4Pi`)** — Estimates each emitter's per-frame photon counts and their full covariance across the 6-frame window (and 4 interference channels in 4Pi), accounting for overlapping neighbors, background, and per-pixel sCMOS read noise.
3. **Explicit physics-based position solve** — Estimates the illumination pattern (and 4Pi phase field in 4Pi) directly from the data, then solves each emitter's position and posterior uncertainty analytically from the predicted intensities and covariance.

---

## Installation

Requires Python ≥ 3.10 and a CUDA GPU (tested on Python 3.11 + PyTorch 2.x).

```bash
git clone https://github.com/qnano/simcode
cd simcode
pip install -e .
```

This installs `torch`, `numpy`, `scipy`, `tifffile`, `tensorboard`, `pyyaml`, [`torch-psf`](https://github.com/jcnossen/torch-psf) (PSF models, calibrations, movie I/O), and [`dme`](https://github.com/jcnossen/drift-estimation) (drift estimation). Install `h5py` if you want HDF5 localization tables.

---

## Inference

### 1. TIRF-SIM / Widefield SIM (`simcode.run`)

Run localization on a multi-frame TIFF movie using a calibrated PSF (`.psf.zip` or `.json`) and a trained model folder:

```bash
python -m simcode.run \
  --movie /path/to/movie.tif \
  --calib /path/to/calib.psf.zip \
  --model /path/to/model_dir \
  --crop 5,5,110 \
  --out ./out_run
```

Useful options:
- `--crop x0,y0,size`: square output crop in pixels (defaults to full frame).
- `--pattern_frames "0,1,2;3,4,5"`: frame-to-angle assignment per 6-frame cycle (e.g. `"0,2,4;1,3,5"` for interleaved angles).
- `--solve_kin none|best|kinetic`: within-window blinking model (default `none` = always-on across the 6-frame cycle; `best` = BIC-selected on/off).
- `--drift drift.npy`: optional `[F, 2]` drift curve in pixels to populate drift-corrected columns `x_dc, y_dc`.
- `--claim 1`: share chunks safely across multiple GPUs by launching one worker per GPU:

```bash
python -m simcode.io.launch --gpus 0,1 --log out_run/run -- \
  python -m simcode.run --movie /path/to/movie.tif --calib /path/to/calib.psf.zip \
  --model /path/to/model_dir --out ./out_run --claim 1
```

A model folder passed to `--model` contains a `model.json` pointing to the detector, sigma calibration, intensity network, and PSF:

```json
{
  "my_model": {
    "detector": "detector.pt",
    "detector_json": "detector.json",
    "sigma_scale": "sigma_scale.json",
    "intensity": "int.json",
    "psf": "calib.psf.zip"
  }
}
```

With `int.json`:

```json
{
  "mode": "intensity_estim",
  "weights": "intensity_estim.pt",
  "meta": "intensity_estim.json",
  "p_joint": 0.5,
  "allow_neg_trough": true
}
```

**Outputs in `--out`:**
- `locs_p2_solve.hdf5` — final pattern-solved localizations (plus `locs_p1_*.hdf5` and `locs_p2_net.hdf5`).
- `pattern_est.pt` / `pattern_est.json` — estimated illumination pitch, angle, phases, modulation depth, spatial intensity map, and brightness-noise parameter.
- `run_config.json` / `summary.json` — full reproducibility record (re-run identically with `python -m simcode.run --config out_run/run_config.json --out out_rerun`).

**Loading results in Python:**

```python
from simcode.dataset import Dataset

ds = Dataset.from_run("out_run")
selected = ds.select(max_precision_nm=16.25, min_score=0.63)  # x, y, sx, sy, photons, frame, ...
```

### 2. 4Pi-SIMFLUX (`simcode.processing.fourpi`)

Process a multi-file 4-channel 4Pi-SIMFLUX acquisition using a resolved acquisition config JSON (supporting multi-GPU execution with a single sequential disk reader):

```bash
python -m simcode.processing.fourpi config.json \
  --out ./out_4pi \
  --files 0 1 2 3 \
  --gpus 0 1 2 \
  --solve_kin none
```

For full end-to-end automated calibration and processing (camera maps, registration, in-situ PSF fit, processing, and reports), see `simcode.pipeline`:

```bash
python -m simcode.pipeline simcode/pipeline/configs/fourpi.py \
  --work /path/to/work --data /path/to/raw_movies --gpus 0,1
```

---

## Training

Training is fully simulation-driven on GPU using your calibrated PSF (`.psf.zip` / `.json`) and camera read-noise maps, with spatially uniform emitter placement and stationary exponential blinking (`tau` matched roughly to your dataset's on-time). TIRF-SIM and 4Pi-SIMFLUX follow the exact same 4-step workflow.

### Step 1 — Train DetectorNet

Create a live scene config (`live.json`, specifying your calibrated PSF, density range, background range, read-noise maps, and blinking `tau`) and a detector training config (`detector_run.json` pointing to `live.json`), then run:

```bash
# Single GPU
python -m simcode.detector.train --config detector_run.json --out ./runs/det

# Multi-GPU (DDP)
torchrun --nproc_per_node=3 -m simcode.detector.train --config detector_run.json --out ./runs/det
```

*(For 4Pi, set `"scene": "fourpi"` in `live.json`; the same `simcode.detector.train` entry point handles both TIRF-SIM and 4Pi.)*

### Step 2 — Calibrate Detector Uncertainty (`sigma_scale`)

Fit per-photon-bin uncertainty calibration factors for the frozen detector:

```bash
python -m simcode.detector.sigma_scale \
  --model ./runs/det/detector.pt \
  --live live.json \
  --out ./runs/det/sigma_scale.json
```

### Step 3 — Train Intensity & Covariance Estimator (Stage 1)

Freeze `DetectorNet` and train the per-frame intensity and covariance network (`cov_pool: "per_frame"` pools CNN features independently per frame before the covariance MLP):

```bash
# TIRF-SIM (IntensityEstimator)
torchrun --nproc_per_node=3 -m simcode.intensity_solve.train_intensity_estim \
  --config int_stage1.json --out ./runs/int_s1

# 4Pi-SIMFLUX (IntensityEstimator4Pi)
torchrun --nproc_per_node=3 -m simcode.intensity_solve.train_intensity_estim_4pi \
  --config int_4pi_stage1.json --out ./runs/int_4pi_s1
```

Minimal Stage 1 config structure (`int_stage1.json`):

```json
{
  "base": "./runs/det/detector.pt",
  "sigma_scale": "./runs/det/sigma_scale.json",
  "live": "live.json",
  "steps": 40000,
  "batch": 16,
  "model": { "K": 25, "cov_pool": "per_frame" }
}
```

### Step 4 — End-to-End Position Fine-Tuning (Stage 2)

Fine-tune the intensity/covariance network directly through the differentiable implicit-function-theorem position solver (with an isolated-emitter CRLB fraction `iso_fraction: 0.2` to preserve single-emitter accuracy):

```bash
# TIRF-SIM
torchrun --nproc_per_node=3 -m simcode.intensity_solve.train_intensity_estim \
  --config int_stage2.json --out ./runs/int_s2

# 4Pi-SIMFLUX
torchrun --nproc_per_node=3 -m simcode.intensity_solve.train_intensity_estim_4pi \
  --config int_4pi_stage2.json --out ./runs/int_4pi_s2
```

In `int_stage2.json`, start from the Stage 1 EMA weights (`intensity_estim_ema.pt` for TIRF, `intensity_estim_4pi_ema.pt` for 4Pi) and switch to the solve stage:

```json
{
  "base": "./runs/det/detector.pt",
  "sigma_scale": "./runs/det/sigma_scale.json",
  "live": "live.json",
  "init_from": "./runs/int_s1/intensity_estim_ema.pt",
  "stage": "solve",
  "solve_kin": "none",
  "iso_fraction": 0.2,
  "steps": 2000,
  "lr": 1e-4,
  "model": { "K": 25, "cov_pool": "per_frame" }
}
```

Assemble the resulting `detector.pt`, `detector.json`, `sigma_scale.json`, `intensity_estim_ema.pt` (renamed/symlinked to `intensity_estim.pt`), `intensity_estim_ema.json`, and PSF into a model folder with `model.json` and `int.json` (see **Inference** above).

Monitor any training run in TensorBoard:

```bash
tensorboard --logdir ./runs
```

### Output Structure Overview

```text
runs/
├── det/        detector.pt, detector.json, sigma_scale.json, config.resolved.json, tb/
├── int_s1/     intensity_estim_ema.{pt,json}, intensity_estim_best.{pt,json}, last.ckpt, tb/
└── int_s2/     intensity_estim_ema.{pt,json}, intensity_estim_best.{pt,json}, last.ckpt, tb/

my_model/       model.json, int.json, detector.{pt,json}, sigma_scale.json,
                intensity_estim.{pt,json}, calib.psf.zip

out_run/        locs_p2_solve.hdf5 (main result), locs_p{1,2}_{net,solve}.hdf5,
                pattern_est.{pt,json}, run_config.{json,yaml}, summary.json, pass1_*.npz
```

For a self-contained single-file example (simulating a TIRF-SIM movie, training DetectorNet + IntensityEstimator Stage 1 & 2, assembling a model folder, and running inference), see [`examples/train_and_run_tirf.py`](examples/train_and_run_tirf.py).

---

## Repository Layout

- `simcode/detector/` — `DetectorNet`, candidate extraction, `sigma_scale` calibration, and unified trainer.
- `simcode/intensity_solve/` — `IntensityEstimator` (TIRF), `IntensityEstimator4Pi` (4Pi), trainers, and CRLB evaluation.
- `simcode/position_solve/` — Explicit & differentiable widefield SIM and 4Pi-SIMFLUX position solvers.
- `simcode/processing/` — Chunked inference (`run.py`, `fourpi.py`), pattern estimation, and 4Pi phase-field fitting.
- `simcode/simulate/` — GPU acquisition simulators (`SimWindow`, `MultiChannelAcquisitionSim`) with uniform sampling and exponential blinking.
- `simcode/psf/` — Single integration point for `torch-psf` (vectorial/spline PSF models, calibrations, polarization).
- `simcode/calibration/` & `simcode/pipeline/` — In-situ PSF calibration and end-to-end automated pipeline.
- `examples/` — Standalone simulation, calibration, and training examples.
- `web/` — Browser-based WebGPU bead calibration app.
- `tests/` — Unit and GPU regression tests (`pytest tests`).
