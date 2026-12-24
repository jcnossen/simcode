# Code Duplication Audit (`simcode-dev`)

Audit of duplicated or overlapping implementations across `simcode/` and `analysis/`, grouped into:
1. Code duplicating `torch_psf`
2. Internal duplication within `simcode/` and `analysis/`

Note: The `simcode/` package itself funnels PSF calls through [`simcode/psf/__init__.py`](simcode/psf/__init__.py) into `torch_psf`. Most full PSF/MLE re-implementations live in older `analysis/` scripts, while `simcode/` still has overlaps around channel registration/mapping, Gaussian blur/spot detection, simulation helpers, and intensity network variants.

---

## 1. Code Duplicating `torch_psf`

### A. PSF Models & Wrappers

| Location | What it implements | `torch_psf` equivalent | Notes / callers |
|---|---|---|---|
| [`analysis/fourpi/mle.py`](analysis/fourpi/mle.py#L15-L84) | `GaussAstig` (pixel-integrated `erf` elliptical Gaussian + analytic Jacobian) and `PSFModel` (`(x, y, z, N, bg)` Jacobian wrapper) | `torch_psf.gaussian` (`AstigmaticGaussianPSF`, `fit_gaussian_free_sigma`) & `torch_psf.fit.model_and_jacobian` | Called by legacy `analysis/fourpi/{process,register,refit,zcal}.py` |
| [`analysis/fourpi/refit.py`](analysis/fourpi/refit.py#L26-L41) | `LUTPSF` (spline LUT wrapper calling `zpsf.knot_spline`) | `torch_psf.SplinePSF` (`render(pos, grad=True)`) | Legacy (`analysis/baselines/zpsf.py` no longer exists) |
| [`analysis/fourpi/psffit.py`](analysis/fourpi/psffit.py#L22-L74) | `SumPSF` (1- or 2-arm incoherent `VectorialPSF` sum), `varpro_Nbg`, `nll` | `torch_psf.fit` (`solve_linear`, `poisson_nll`), `torch_psf.estimation.fit_tracks`, `torch_psf.FourPiPSF` | Only called by `analysis/fourpi/run_psf.py` |
| [`analysis/plain_smlm/insitu.py`](analysis/plain_smlm/insitu.py#L174-L183), [`analysis/plain_smlm/psf_v3.py`](analysis/plain_smlm/psf_v3.py#L635-L643) | `ZShift`, `FixedZ` ad-hoc PSF wrappers | `torch_psf.ZMode` / `fixed=` in `torch_psf.fit` | Plain-SMLM analysis scripts |

### B. Batched Poisson Levenberg–Marquardt MLE & Fisher / CRLB

| Location | What it implements | `torch_psf` equivalent | Notes |
|---|---|---|---|
| [`analysis/fourpi/mle.py`](analysis/fourpi/mle.py#L87-L126) | `loglik`, `lm_fit` (batched sCMOS-shifted Poisson LM + Fisher/CRLB) | `torch_psf.fit` (`poisson_nll`, `lm_poisson`, `localize`, `fisher`, `crlb`) | Legacy 4Pi scripts |
| [`analysis/fourpi_classical/pixel_lm.py`](analysis/fourpi_classical/pixel_lm.py#L11-L83) | Second independent copy: `loglik`, `lm_poisson`, `lm_poisson_j`, `fisher`, `fisher_j`, `crlb` | `torch_psf.fit` (`lm_poisson`, `fisher`, `crlb`) | Header notes it parallels `torch_psf.fit.lm_poisson` with slightly different damping defaults, kept for classical baseline parity |

### C. Multi-Channel Polynomial Registration & Warping (4 parallel implementations)

`torch_psf.mapping` already provides `ChannelMap` (differentiable PyTorch polynomial maps `to_ref` / `from_ref`), `match_pairs`, `register_points`, and `channel_rois`.

- [`simcode/channels/registration.py`](simcode/channels/registration.py#L13-L58) & [`L387-L414`](simcode/channels/registration.py#L387-L414) — `PolyMap`, `Norm`, `coarse_align`, `match_frames`, `wfit` (NumPy polynomial channel registration inside `simcode/`).
- [`simcode/simulate/multichannel.py`](simcode/simulate/multichannel.py#L68-L94) — `TorchMap` (re-implements `PolyMap`'s inverse polynomial features in PyTorch).
- [`analysis/fourpi/quickloc.py`](analysis/fourpi/quickloc.py#L22-L39) — `Warp` / `affine_warp` (SciPy `map_coordinates` channel warper; also overlaps with [`simcode/channels/front.py`](simcode/channels/front.py)).
- [`analysis/fourpi/register.py`](analysis/fourpi/register.py#L26-L103) — legacy `fit_poly` / `gauss_fit_rois` / `bead_register`.

### D. Separable Gaussian Blur & DoG / Local-Max Spot Detection (5+ copies)

`torch_psf.detect` already provides `gaussian_kernel`, `blur`, `filter_frames`, and `detect_spots`.

- [`simcode/channels/front.py`](simcode/channels/front.py#L24-L34) — `gauss_kernel`, `blur`, and `ChannelFront.detect` (DoG 1.5/5 + 7x7 `max_pool2d` + MAD).
- [`simcode/channels/registration.py`](simcode/channels/registration.py#L106-L129) — custom `detect_spots` (calls `torch_psf.detect.filter_frames`, re-implements NMS/isolation to use per-frame MAD instead of per-chunk MAD).
- [`simcode/pipeline/spots.py`](simcode/pipeline/spots.py#L26-L36) — inline 1D Gaussian blur + temporal median + 7x7 `max_pool2d` + MAD (same pattern as `torch_psf.detect.detect_spots(..., median=True)`).
- [`simcode/plain/simulate.py`](simcode/plain/simulate.py#L57-L66) — `gauss_blur` (separable replicate-padded Gaussian blur, nearly identical to `channels/front.py:blur` and `torch_psf.detect.blur`).
- [`analysis/plain_smlm/mle_bench.py`](analysis/plain_smlm/mle_bench.py#L17-L36) — `gauss`, `blur`, `detect` (same DoG 1.5/5 + 7x7 `max_pool2d` + MAD).
- [`analysis/fourpi/quickloc.py`](analysis/fourpi/quickloc.py#L52-L56) & [`analysis/fourpi/process.py`](analysis/fourpi/process.py) — SciPy/Torch DoG + local-max spot detectors.

### E. Camera / sCMOS Calibration

- [`analysis/fourpi/camera.py`](analysis/fourpi/camera.py) & [`analysis/fourpi/camera_ptc.py`](analysis/fourpi/camera_ptc.py) — legacy 4Pi dark-strip / pattern-matched PTC scripts, overlapping with `torch_psf.camera` (`white_photon_transfer`, `maps_from_movie`, used by [`simcode/pipeline/camera.py`](simcode/pipeline/camera.py) and [`simcode/calibration/camera_maps.py`](simcode/calibration/camera_maps.py)) and [`simcode/calibration/insitu_scmos.py`](simcode/calibration/insitu_scmos.py).

---

## 2. Internal Duplication (`simcode/` & `analysis/` duplicating `simcode/` itself)

- **Simulation utilities:** `lu` and `smooth_field` are copy-pasted nearly verbatim between [`simcode/simulate/acquisition.py`](simcode/simulate/acquisition.py#L86-L96) and [`simcode/plain/simulate.py`](simcode/plain/simulate.py#L40-L55) (and `u` / `lu` are also re-defined as methods in [`simcode/simulate/fourpi_patches.py`](simcode/simulate/fourpi_patches.py) and [`simcode/simulate/multichannel.py`](simcode/simulate/multichannel.py)).
- **4Pi channel cropping & DCIMG helpers:** [`analysis/fourpi/dc.py`](analysis/fourpi/dc.py) hard-codes `X0`, `CW`, `MIRROR`, and `crops()` on top of `DcimgMovie`, duplicating [`simcode/channels/layout.py`](simcode/channels/layout.py) (`ChannelLayout` / `ChannelReader`) and [`simcode/setups/fourpi.py`](simcode/setups/fourpi.py).
- **HDF5 localization writing:** [`simcode/pipeline/spots.py`](simcode/pipeline/spots.py#L65-L69) defines a standalone `write_hdf5` alongside [`simcode/dataset.py`](simcode/dataset.py#L187) (`Dataset.save_hdf5`).
- **4Pi intensity network variants:** [`simcode/intensity_solve/fourpi_emitter_net.py`](simcode/intensity_solve/fourpi_emitter_net.py) holds 5 separate classes (`FourPiResidWLSNet`, `FourPiIntensityUNet_WLS`, `FourPiIntensityUNet`, `FourPi24IntensityUNet`, `FourPi3BasisIntensityUNet`) with substantial repeated patch-prep and readout boilerplate across the 3 WLS-free variants and [`simcode/intensity_solve/emitter_net.py`](simcode/intensity_solve/emitter_net.py) (`IntensityUNet`). Also note [`simcode/experimental/resid_wls.py`](simcode/experimental/resid_wls.py) (`ResidWLSNet`) was moved out of `intensity_solve/` while its 4Pi WLS counterparts remained in `intensity_solve/fourpi_emitter_net.py`.
- **Axial drift helpers:** [`analysis/fourpi/select_curve_npc.py`](analysis/fourpi/select_curve_npc.py#L109) (`pore_zdrift`) and [`analysis/fourpi/showcase_real_mt.py`](analysis/fourpi/showcase_real_mt.py#L68) (`zdrift_curve`) sit alongside [`simcode/util/drift.py`](simcode/util/drift.py#L91) (`zdrift_struct`).
