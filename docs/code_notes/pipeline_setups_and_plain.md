# Comment Insights: `pipeline/`, `setups/`, and `plain/`

Preserved non-trivial insights from **132 `#` comments** across 29 Python files (`pipeline/`: 112, `setups/`: 12, `plain/`: 8) plus 6 comments in `pipeline/configs/1809_2.yaml`. Zero `# noqa`/linter directives and zero URLs exist in `#` comments across these directories.

---

## `simcode/pipeline/`

### `acquisition_config.py` (3 substantive)
- **Idempotent resolution (`L131, L150`):** Resolved configs store an internal `_file` key (also written to `config_resolved.json`); `_read()` pops `_file` so passing an already resolved config back into `load()` is a no-op.
- **PyYAML 1.1 quirk (`L142`):** PyYAML parses an unquoted YAML key `on:` as boolean `True` instead of string `'on'`.

### `camera.py` (2 substantive, 1 trivial)
- **Variance extrapolation without dark frames (`L34, L51`):** Given photon-transfer slope `k`, mean level $L_m$, and mean variance $V_m$, white-noise variance at offset $o$ is $\max(V_m - k(L_m - o), 0)$. Without dark frames, camera offset and read noise are not separately identifiable; offset is estimated as $L_m - (V_m - (\text{rn\_hint}/g)^2) / k$ (the ADU level where variance equals read noise alone).

### `localization_pipeline.py` (22 substantive, 15 trivial)
- **Pre-import CUDA/Triton env (`L24`):** Triton expects the active Python environment's `bin/` directory (`ptxas`) on `PATH`, and `TORCH_DISABLE_NATIVE_JIT=1` is set before importing `torch`.
- **Stage contract (`L32, L422`):** `METHODS` defines the canonical stage order (`camera`, `registration`, `spots`, `cammaps`, `tracks`, `beads`, `psf`, `train`, `process`, `report`); each `Setup` selects a subset via `Setup.stages` and may override any stage with `st_<stage>(pipe)`.
- **Four-rule invalidation contract (`L39–45, L54`):** A completed stage (marked by atomic `<out>/<stage>/summary.json`) reruns if: (1) any setting in `STAGE_SETTINGS[stage]` or the setup's section changes (excluding `gpus`, `name`, `out`), (2) any recorded output file in `<out>/<stage>/` (excluding `summary*`, `*.log`, `*.part`, `*.tmp`) is missing or changed, (3) an upstream stage's `outputs_sha256` changed, or (4) a tracked external input file changed. Files $\le 1$ GiB (`FULL_HASH_MAX`) are hashed by SHA-256; larger files (movies) by `(size, mtime_ns)`.
- **Schema evolution (`LATE_DEFAULTS`, `L51–52`):** Newly introduced config keys whose value reproduces legacy behavior (`psf.pixel_integration='box'`, `train.bgr=None`) are omitted from recorded stage settings so older work directories stay valid.
- **Clean rerun backup & fault isolation (`L86, L230–231, L409–410, L425, L614`):** Because inner stages resume partial artifacts, stale stage directories are moved to `<stage>.previous` (one backup kept) before rerunning. `force=True` bypasses failed non-warning checks; `redo=True` invalidates the stage and all downstream stages. Multi-acquisition CLI runs catch `StageFailed` per acquisition so later acquisitions still execute.
- **Data rules (`L281, L484, L501, L528`):** With `process.cycle_aligned_only=True`, only `frame % 6 == 0` rows are kept so windows do not straddle interleaved acquisition cycles. Spot chunks live in `chunks_<sha1>` keyed by movie + camera + spot-finding params. If `min(camera.map_frames, movie_frames) > spots.maxframe`, camera maps include unmasked frames (emits a warning). Track counts below `2 * psf.nsamples` emit a warning; below `2 * min(psf.nsamples, 8000)` fail the stage.

### `process.py` (4 substantive, 1 trivial)
- **Model path resolution & content-addressed runs (`L22, L82, L88, L93`):** Relative strings inside exported `model.json` files resolve relative to `model.json`'s directory. Processing writes into `process/run_<sha1[:10]>` keyed by CLI argv, calibration content (raw UTF-8 text for JSON, `sha256:<hex>` for `.psf.zip`), model dict, and override wrap JSON to prevent stale chunk reuse.

### `psf_fit.py` (18 substantive, 1 trivial)
- **PSF sampling & pixel integration (`L24–35, L53`):** `FIT_NPUPIL = 64` and `FIT_OVERSAMPLE = 2` are saved into calibration files so downstream renders match fitting. `'box'` averages $2 \times 2$ oversampled points (`psf_v3`); `'exact'` computes the exact band-limited pixel integral (default `psf_v4` since 2026-11-19). `PIXEL_INTEGRATION_NAMES` maps SIMCODE `'box'` and legacy `'spectral'` to `torch_psf`'s `'midpoint'` and `'exact'`; `'midpoint'` is omitted from calibration JSON for backward compatibility.
- **Hash-based track selection & blur chaining (`L182, L200, L213`):** Tracks are ordered by `(sample_hash(key, salt), key)` so small track edits minimally perturb the sample; ties break deterministically by `(first_frame, corner_x, corner_y)`. Fitted blur from an initial fit is carried as fixed blur into downstream fits.
- **Wave-vector sign convention (`L386, L396`):** Track intensity phasors binned on a `0.25 px` grid are 2D-FFT'd in the `pitch_px` annulus and refined by continuous DFT L-BFGS; because `fft2` uses kernel $e^{-i k \cdot r}$, its peak occurs at $k$ for phasors $z \sim e^{+i k \cdot r}$.

### `psf_stage.py` (19 substantive, 5 trivial)
- **Zernike parity mirror twin (`L19`):** `NOLL_M` lists azimuthal order $m$ for Noll indices `5..21`; negating even-$m$ terms and keeping odd-$m$ produces the defocus-mirrored PSF branch (useful because bead z-stack sign can match either branch).
- **Outputs & extra read noise (`L81, L84, L90, L119–124, L212, L216–217`):** `psf_images.npy` has shape `[nz, 2 angles, R, R]`. `psf.readnoise_extra_e` adds white variance in quadrature ($\sqrt{\text{rn}^2 + \text{extra}^2}$) to absorb unmodeled PSF/background error. `write_calib_zip` packages calibration + integrated spline per angle into `calib.psf.zip`.
- **Multi-start blur & refit selection (`L137–140, L153–155, L195–208`):** Including `psf.blur` in multi-start fits avoids missing starts whose blurred fit wins by ~3 nats/sample; selecting winners via frozen-PSF multi-z-start refit on `cb0` (`salt=2`, keeping `cb1` untouched) avoids training-NLL local-z-optimum bias. Sampling-spread draw size is capped at `0.75 * n_cb0` so draws differ, reuses step-4 held-out results for `salt=0` when sizes match, and scales finite-population-corrected SD by $\sqrt{\text{draw\_size} / \text{main\_nsamples}}$.

### `report.py` (1 substantive)
- **DME import hook (`L35`):** `simcode.util.drift.dme_package()` adds the configured DME v2 checkout to `sys.path` before computing drift.

### `pipeline/configs/*.py` & `1809_2.yaml` (27 substantive)
- **`1809_2.py` / `1809_2.yaml`:** DMD-SIMFLUX TIRF-SIM hardware (`NA 1.49` oil, Zyla 4.2 sCMOS, `642 nm`, `108.33 nm/px`, paper gain `0.56` e⁻/ADU vs `0.552` measured on `0.5 nM`, sensor read-noise map from `0.5 nM`); multi-start `['zero', 'f0.1', 'f0.2', 'f0.3', 'a0.1', 'beads']` includes focus-staggered, astigmatism, and bead + mirrored-bead starts.
- **`1809_2_retrain.py`:** Measured real 1809/2 background is `8.6–20.6` e⁻/px per 6-frame sum (`1.4–3.4` e⁻/px/frame, 1–99%); training range `0.5–4.0` e⁻/px/frame covers data with safety margin; density `0.0025–0.2 px^-2` is 5× base for faster training.
- **`example_setup.py`:** `base.freeze()` prevents accidental mutation when deriving acquisitions via `.updated()`; capping `camera.map_frames <= spots.maxframe` keeps camera-map frames inside the spot-masked range.
- **`fourpi.py` / `fourpi_plain.py` / `fourpi_plain_insitu.py`:** Shared 4Pi camera constants `0.23 e-/ADU`, `1.14 e-` read noise, `0.128 um/px`. Plain 4Pi uses `zstarts=[0.0], unwrap_r_px=8.0` to solve inside one 4Pi period first and unwrap from local structure.
- **`tubulin_a647_3d.py`:** `min_on=0.0, min_phot=100.0` matches DECODE's center-frame photon label rule.

---

## `simcode/setups/`

### `setups/fourpi.py` (8 substantive, 4 trivial)
- **Registration modes (`L181, L187`):** `mode='file'` loads the map once to verify readability; `mode='insitu'` intends `CUDA_VISIBLE_DEVICES=''` for CPU fallback.
- **Plain-4Pi training recipe (`TRAIN_DEFAULTS`, `L225–231`):** `MultiChannelAcquisitionSim(patterns=False)` generative parameters: log-normal brightness clipped to `F_rng`, on-through probability `p_through`, log-uniform density across uniform/filaments/NPC rings/close pairs, uniform `z` in `zr` with LUT over `zlut` and prior `±zmax`, structured per-channel background, read noise + offset error, per-scene registration jitter, and perturbed PSF bank of `n_psf` states.

---

## `simcode/plain/`

### `plain/simulate.py` (6 substantive, 2 trivial)
- **Empirical tuning (`L31–32`):** `RANGES` matches SMLM Challenge 2016 `Tubulin-A647-3D` (~110 detections/frame on 324×271 px; 5/50/95% photons `725 / 2482 / 6942`; bg `10 / 23 / 56` e⁻/px; `z` in `-0.65..+0.35 um`).
- **Simulation mechanics (`L37, L121, L128, L188`):** Extra PSF-mismatch blur is quantized to `BLUR_LEVELS = 4` levels for batched convolution; `p_reblink` appends a second on-interval at the same `(x, y, z)` after an exponential gap; `pair_frac` adds nearby emitters with independent timing/`z`/brightness; `mu.clamp(min=0)` before `torch.poisson` guards against slight negative Catmull-Rom spline ringing.
