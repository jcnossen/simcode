# Code Duplication Audit & Cleanup (`simcode-dev`)

Audit and cleanup of duplicated / overlapping implementations across `simcode/`, `analysis/`, and `torch_psf`.

---

## Summary of `torch_psf` Additions (`c:\dev\torch-spline-3d`)

Three small, general, backwards-compatible updates were made to `torch_psf` to eliminate duplicate math in `simcode-dev` (note: update the `torch-psf` commit pin in `pyproject.toml` once pushed):

1. **`torch_psf.gaussian.elliptical_gaussian_model` & `fit_gaussian_free_sigma_xy`** (`torch_psf/gaussian.py`)
   - **Why:** `torch_psf.gaussian` already owned the pixel-integrated 1D `erf` Gaussian (`_axis`) and isotropic `fit_gaussian_free_sigma` (`x, y, I, bg, sigma`). `analysis/fourpi/mle.py` duplicated the exact same `_axis` math, Jacobian assembly, clamping, init, and LM solver solely to fit an elliptical 6-parameter Gaussian `(x, y, I, bg, sx, sy)` with optional sCMOS read-noise variance `var`. Putting `elliptical_gaussian_model` and `fit_gaussian_free_sigma_xy` next to `fit_gaussian_free_sigma` in `torch_psf.gaussian` removes all duplicate Gaussian/LM code from `analysis/fourpi/mle.py` and `analysis/fourpi/register.py`.
2. **`torch_psf.detect.blur(..., padding='zero'|'replicate'|'reflect', truncate=4.0, ceil=False, radius=None)`** and **`gaussian_kernel(..., ceil=False, radius=None, dtype=torch.float32)`** (`torch_psf/detect.py`)
   - **Why:** `simcode/channels/front.py`, `simcode/plain/simulate.py`, `simcode/pipeline/spots.py`, and `analysis/plain_smlm/mle_bench.py` each re-implemented separable 1D Gaussian convolution solely for `'replicate'` / `'reflect'` padding or custom kernel radii. Generalizing `torch_psf.detect.blur` with defaults identical to the prior behavior (`padding='zero', truncate=4.0, ceil=False, radius=None`) and float promotion on integer inputs removes all four duplicate implementations cleanly.
3. **`torch_psf.fit.lm_poisson` shifted-observation consistency** (`torch_psf/fit.py`)
   - **Why:** `poisson_nll` clamped `(d + var).clamp_min(0)` while `lm_poisson` computed its gradient with unclamped `(d + v)`, creating an inconsistent objective/gradient whenever `d + v < 0`. Clamping `dv = (d + v).clamp_min(0)` in `lm_poisson` makes the gradient match `poisson_nll` exactly.

---

## 1. Code Duplicating `torch_psf`

### A. PSF Models & Wrappers

| Location | Status | Cleanup |
|---|---|---|
| [`analysis/fourpi/mle.py`](analysis/fourpi/mle.py) | Cleaned | `GaussAstig` delegates 1D pixel-integrated Gaussian math to `torch_psf.gaussian._axis`; `PSFModel` delegates to `torch_psf.fit.model_and_jacobian`; `loglik` and `lm_fit` delegate to `torch_psf.fit.poisson_nll` and `torch_psf.fit.lm_poisson`. |
| [`analysis/fourpi/refit.py`](analysis/fourpi/refit.py) | Cleaned | Replaced broken `from zpsf import knot_spline` with `simcode.psf.SplinePSF` and `simcode.channels.registration.PolyMap`. |
| [`analysis/fourpi/psffit.py`](analysis/fourpi/psffit.py) | Cleaned | Delegated `nll` to `simcode.psf.poisson_nll`. (`SumPSF` remains a lightweight 2-arm incoherent diagnostic wrapper over `VectorialPSF`.) |
| [`analysis/plain_smlm/insitu.py`](analysis/plain_smlm/insitu.py#L174-L183), [`analysis/plain_smlm/psf_v3.py`](analysis/plain_smlm/psf_v3.py#L635-L643) | Kept | Thin 8-line study-specific stage-z adapters (`ZShift`, `FixedZ`). |

### B. Batched Poisson Levenberg–Marquardt MLE & Fisher / CRLB

| Location | Status | Cleanup |
|---|---|---|
| [`analysis/fourpi/mle.py`](analysis/fourpi/mle.py) | Cleaned | `loglik` and `lm_fit` now delegate to `torch_psf.fit.poisson_nll` and `torch_psf.fit.lm_poisson`. |
| [`analysis/fourpi_classical/pixel_lm.py`](analysis/fourpi_classical/pixel_lm.py) | Cleaned | `loglik` delegates to `-simcode.psf.poisson_nll`; collapsed duplicated `lm_poisson` / `lm_poisson_j` loops into one `_lm_core` and `fisher` onto `fisher_j`, preserving exact damping/clamping parity for classical paper tables. |

### C. Multi-Channel Polynomial Registration & Warping

| Location | Status | Cleanup |
|---|---|---|
| [`simcode/channels/registration.py`](simcode/channels/registration.py) | Cleaned | `PolyMap` and `Norm` now share `_poly_feats` powered by `torch_psf.mapping.feature_powers` and `frame_norm`; added `PolyMap.to_channel_maps(device)`. |
| [`simcode/simulate/multichannel.py`](simcode/simulate/multichannel.py) | Cleaned | `TorchMap` now wraps `PolyMap.to_channel_maps(dev)` (`torch_psf.mapping.ChannelMap`), removing duplicate PyTorch polynomial feature code. |
| [`analysis/fourpi/register.py`](analysis/fourpi/register.py), [`analysis/fourpi/reg_npc_shift.py`](analysis/fourpi/reg_npc_shift.py) | Cleaned | Fixed missing `feats` / `PolyMap(..., norm)` using `simcode.channels.registration.Norm` / `pm.norm` and delegated `gauss_fit_rois` to `simcode.psf.fit_gaussian_free_sigma_xy`. |
| [`analysis/fourpi/quickloc.py`](analysis/fourpi/quickloc.py#L22-L39) | Kept | Lightweight CPU SciPy `map_coordinates` warper used by multiprocessing CPU workers in `analysis/fourpi/process.py` and `zcal.py`. |

### D. Separable Gaussian Blur & DoG / Local-Max Spot Detection

| Location | Status | Cleanup |
|---|---|---|
| [`simcode/channels/registration.py`](simcode/channels/registration.py) | Cleaned | `detect_spots` now delegates directly to `simcode.psf.detect_spots(..., noise='mad_frame')`. |
| [`simcode/channels/front.py`](simcode/channels/front.py) | Cleaned | `gauss_kernel` and `blur` delegate to `simcode.psf.gaussian_kernel` / `simcode.psf.blur(..., padding='replicate', truncate=3.0, ceil=True)`. |
| [`simcode/pipeline/spots.py`](simcode/pipeline/spots.py) | Cleaned | Replaced manual Gaussian kernel + `conv2d` with `simcode.psf.blur(d, 1.5, padding='zero', truncate=3.0)`. |
| [`simcode/plain/simulate.py`](simcode/plain/simulate.py) | Cleaned | `gauss_blur` delegates to `simcode.psf.blur(..., padding='replicate', truncate=3.0, ceil=True)`. |
| [`analysis/plain_smlm/mle_bench.py`](analysis/plain_smlm/mle_bench.py) | Cleaned | Removed local `gauss` / `blur`; `detect` delegates to `simcode.psf.blur(..., padding='reflect', truncate=3.0, ceil=True)`. |

---

## 2. Internal Duplication (`simcode/` & `analysis/`)

| Location | Status | Cleanup |
|---|---|---|
| [`simcode/simulate/common.py`](simcode/simulate/common.py), [`acquisition.py`](simcode/simulate/acquisition.py), [`plain/simulate.py`](simcode/plain/simulate.py), [`fourpi_patches.py`](simcode/simulate/fourpi_patches.py), [`multichannel.py`](simcode/simulate/multichannel.py) | Cleaned | Extracted shared `lu`, `smooth_field`, and `sample_kinetics` into `simcode/simulate/common.py`. |
| [`simcode/intensity_solve/unet_base.py`](simcode/intensity_solve/unet_base.py), [`fourpi_emitter_net.py`](simcode/intensity_solve/fourpi_emitter_net.py) | Cleaned | Moved `_tril` onto `IntensityUNetBase` (removing 4 duplicate copies) and factored shared WLS-free 4Pi U-Net prep/readout helpers (`_prep_4pi_patches`, `_vread_variance`, `_build_4pi_unet_inputs`, `_eval_b3_raw`, `_decode_k_head`), cutting ~150 lines with identical math and checkpoint `state_dict` keys. |
| [`simcode/intensity_solve/refine_fourpi_real_12f.py`](simcode/intensity_solve/refine_fourpi_real_12f.py#L36) | Fixed | Fixed broken `_ols_slope` import (now imports `ols_slope as _ols_slope` from `simcode.intensity_solve.train_loop`). |
| [`simcode/pipeline/spots.py`](simcode/pipeline/spots.py#L65-L69) (`write_hdf5`) | Not a duplicate | Writes Picasso-format `/locs` structured arrays, distinct from `Dataset.save_hdf5` (`torch_psf` `/localizations/<field>` format). |
| [`analysis/fourpi/dc.py`](analysis/fourpi/dc.py) | Already clean | Already delegates to `simcode.io.movie.DcimgMovie`, `simcode.channels.layout.ChannelLayout`, and `simcode.setups.fourpi`. |
