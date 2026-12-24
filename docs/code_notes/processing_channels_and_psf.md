# Comment Insights: `processing/`, `channels/`, and `psf/`

Preserved non-trivial insights from **133 `#` comments** across 15 files (`processing/`: 45, `channels/`: 41, `psf/`: 47).
- **Linter directives (`1`):** `simcode/psf/__init__.py:459` (`# noqa: E402` — late EOF import to register the `'simcode.fourpi_polarization'` `torch_psf` extension without circular import).
- **URLs in `#` comments:** None.

---

## `simcode/psf/`

### `psf/__init__.py` (31 comments: ~22 substantive, ~9 trivial)
- **Calibration zip sentinels (`L108–109`):** `ZIP_MAPS = '<psf.zip camera arrays>'` indicates camera maps are embedded inside a `psf.zip` archive; `PROVENANCE_KEYS = ('source', 'psf_v2', 'provenance_note')` are calibration JSON keys relocated under `provenance` by `torch_psf`'s converter.
- **Widefield spline contract (`L118–126`):** `SPLINE` spans emitter heights `0–0.4 um` with `zpad = 6` extra planes per side to absorb cubic B-spline prefilter boundary transients, `10 nm` axial spacing, and `4` knots/px (accuracy vs exact vectorial PSF on v4 PSFs: `5.3e-5` of peak at 3 knots/px, `1.7e-5` at 4 knots/px), supporting up to `2 px` lateral offset on a `41×41` ROI (`15 px` on `11×11`). `SPLINE_KIND = (kernel='bspline', integrated=True, backend='sep')` is passed explicitly so upstream `torch-psf` default changes cannot silently alter renders for trained models (`m1809`, `m25`).
- **`torch-psf` pin compatibility (`L128–129`):** Pin `cc0ce45` supports non-square pixels internally but only scalar pixel spacing in `zstack_tif_bytes` TIFF previews (newer `torch-psf` accepts `(dx, dy)` tuples natively).
- **Spline cache & angle semantics (`L143, L154, L221, L240, L253`):** `_SPLINES` caches built `SplinePSF` tables per file/stat/device/(z-range); calibrations without per-angle terms return the same spline for every SIM angle; `null` in `psf.json` denotes an unused term; `integrated_spline` channels store their parent vectorial model in `source`.
- **4Pi spline & state extensions (`L343, L350–354, L363–368, L402, L427`):** `FourPiPSF` strips `torch_psf`'s `'raw'` block; `FOURPI_TABLE_KEYS = ('reg', 'beta', 'spline', 'spline_base')` are SIMCODE-only keys ignored by `torch_psf`; `FOURPI_KIND = (kernel='catmull', integrated=False, backend='conv')` is pinned for trained 4Pi networks. In-situ 4Pi states store per-arm optics under `'arms': {'top'|'bot': {NA, n_med, apod, saf, pupil_phase, pupil_amp}}`. Legacy polarization states use top-level `'polarization'`; newer ones use extension `'simcode.fourpi_polarization'`. Flat spline knots `[3*C, ...]` reshape to `[3 (inc, cr, ci), C, ...]`. Refined spline states transfer deltas onto another vector state via $K + \text{table}(\text{own}) - \text{table}(\text{base})$.

### `psf/beads.py` (11 comments: ~2 substantive, ~9 trivial)
- **Pixel integration pin (`L56–57`):** Sets `pixel_integration='midpoint'` explicitly on the initial `VectorialPSF` because `torch-psf` changed its default from `'box'`/`'midpoint'` to `'exact'` on 2026-11-20; keeping `'midpoint'` reproduces historical bead fits.

### `psf/fourpi_polarization.py` (5 comments: ~2 substantive, ~3 trivial)
- **Legacy `torch-psf` (< 0.7) fallback (`L112, L118`):** Without `FourPiPSF.channel_field_weights`, `PolarizedFourPiPSF` overrides `_forward_ref` and `_forward_channels`. Guarding `getattr(self, 'polarization', None) is None` is also necessary because `FourPiPSF.__init__` triggers a forward call before the subclass assigns `self.polarization`.

---

## `simcode/channels/`

### `channels/layout.py` (1 substantive)
- **Crop tuple convention (`L29`):** `Channel.crop` is `(x0, y0, w, h)` in camera-frame pixels (`x` = column, `y` = row); `None` selects the full frame.

### `channels/front.py` (6 comments: 1 substantive, 5 trivial)
- **Patch origin convention (`L142`):** `self.last_corner` records `[n, C, 2]` integer top-left `(x, y)` coordinates of extracted patches.

### `channels/registration.py` (34 comments: ~26 substantive, ~8 trivial)
- **Coordinate & polynomial convention (`L79`):** Coordinates are in channel-crop pixels (`x` = column, `y` = row, pixel centers at integers); polynomial features are normalized by crop center `(W/2, H/2, W/2, H/2)` matching 4Pi `PolyMap`.
- **Three-stage in-situ registration algorithm (`L61–84, L238, L270, L276, L351, L471, L483–485`):**
  1. Per-channel K-frame sum (`K = 6` for one SIMFLUX cycle, `1` for plain SMLM; sum read-noise variance `VAR = K * rn^2`) DoG `(1.5, 5)` spot detection and astigmatic Gaussian Poisson MLE with CRLB; `d_um` sets nominal `z` scale only. `astig='auto'` falls back to symmetric Gaussian (`sx=sy, gamma=0, z>=0`) unless every channel improves likelihood significantly and has $|\gamma| > 0.05\;\mu\text{m}$ *(note factor-of-2 bug in `slop_audit.md`)*. Deviance filter: $\text{median} + k_{\text{dev}} \max(1.4826\,\text{MAD},\; \text{median}\sqrt{2/\text{roi}^2})$.
  2. Coarse alignment via same-frame displacement histogram (`±40 px`, `0.5 px` bins, `5×5` centroid around peak) across channel flips, followed by mutual-NN matching (no second candidate within `2r`) scheduled `r1 (translation) -> affine -> 1.0 px -> order -> 0.7 px -> order -> 0.7 px`.
  3. Robust weighted polynomial `c -> 0` and separately fitted inverse `0 -> c`; k-fold held-out residual vs CRLB; round-trip error `inv(fwd(p)) - p`; consecutive-window same-channel self-consistency yields empirical precision factor per channel.

---

## `simcode/processing/`

### `processing/common.py` (2 substantive)
- **Stored candidate cut (`L11–12`):** `CAND_PMIN = 0.3` (since 2026-11-10) retains detections below `p = 0.63` needed for phase-calibrated selection.

### `processing/front.py` (1 substantive)
- **Detected/model photon ratio (`L17`):** `PHOT_RATIO = 0.70` approximates the ratio of detected photons to PSF-model total photons at typical TIRF emitter heights for scaling pattern-estimation photon thresholds.

### `processing/run_uncalibrated.py` (10 comments: ~6 substantive, ~4 trivial)
- **Runtime flags (`L39, L59–60, L63–64, L173`):** `COMPILE = 'auto'` enables `torch.compile` on the LM solver step. `--intensity_map` was deprecated on 2026-11-19 (per-orientation illumination map is always estimated; `0` is ignored with a warning). `--claim 1` enables multi-worker chunk claiming and disables background movie prefetch; `--min_free_gb` guards against writing to full disks.

### `processing/pattern_estimation.py` (20 comments: ~16 substantive, ~4 trivial)
- **Spatial neighbor backend (`L52–58`):** `NB_BACKEND = 'hash'` (`simcode/util/spatial_hash`) reproduces `cKDTree` distances identically up to equidistant tie-breaking; `NN_CAP = 5.0` returns `inf` beyond `max(NN_CAP, nn_min)` because all downstream isolation filters use thresholds $\le 5$ px.
- **Wave-vector (`k`) refinement (`L188`):** Coarse FFT peak (bin width $\sim 2\pi / \text{FOV}$) followed by local grid search and L-BFGS on direct DFT power.
- **Per-orientation intensity map (`L344–347, L422, L432–433`):** `RELMAP_PHB` photon bins center photon-dependent network contrast bias; `RELMAP_KNOT_PX = 13.75` px and `RELMAP_SMOOTH = 1e-2` (second-difference P-spline penalty scaled by mean normal-matrix diagonal for sample-size invariance) were tuned by tile cross-validation. Contrast variance model is $\text{Var}(h) \sim a / \text{photons} + v_s$. Subtracting the weighted mean from B-spline coefficients zeros the map mean by the B-spline partition-of-unity property. Held-out check uses a 2-fold checkerboard of 11-px tiles with 5-robust-SD clipped weighted MSE vs constant.
- **Brightness-noise thresholds (`L664–667`):** `BN_NMAX = 120000` evenly subsampled clean emitter-windows; `< 2000` emits a warning; `< 300` skips fitting and falls back to `BN_FALLBACK_C = 0.1` (pre-2026-11-17 fixed calibration value).

### `processing/fourpi.py` (10 comments: ~5 substantive, ~5 trivial)
- **ON-through selection (`L400`):** Angle-sum balance filter $\min(s_0, s_1) / (s_0 + s_1) > 0.42$ keeps ON-through emitters without truncating high-modulation SIM trough frames.
- **Multi-GPU streaming architecture (`L809, L818, L897`):** Uses a single sequential disk-reader thread writing into a `SharedMemory` ring buffer (sized from chunk 0 under the assumption subsequent chunks are no larger) to prevent HDD seek contention; Stage D bounds in-flight batches to `2 * n_workers + 2` to cap IPC RAM.
- **CLI override order (`L958`):** `--set` overrides are applied *before* acquisition config validation so required fields can be supplied on the command line.
