# Comment Insights: Root `simcode/*.py`, `calibration/`, `evaluation/`, `io/`, and `util/`

Preserved non-trivial insights from **144 `#` comments** across 25 files (`_root`: 28, `calibration/`: 53, `evaluation/`: 20, `io/`: 10, `util/`: 33).
- **Linter directives (`2`):**
  - `simcode/evaluation/metrics.py:13` — `# noqa` (import-after-constants; module currently unused).
  - `simcode/util/compile.py:43` — `# noqa: F401` (intentional `import triton` CUDA Inductor backend availability probe).
- **URLs in `#` comments:** None (URLs appear only in docstrings/strings referencing `github.com/jcnossen/drift-estimation`).

---

## Root `simcode/` Modules

### `config.py` (2 substantive)
- **Model resolution (`L18, L37`):** Shipped networks and calibrations live under `<repo>/models` indexed by `simcode/models.json`; external models are passed as directories containing `model.json`.

### `dataset.py` (9 substantive, 3 trivial)
- **Field & metadata mapping (`L55–56, L247, L362`):** v2 table `p` maps to `torch_psf.Dataset` `score`, `I` to `intensities`, and metadata `px_nm` to `pixel_nm`. For 3D networks, axial coordinate `z` (in lateral pixel units relative to calibration focal plane) is appended as `pos[:, 2]`, `sz` as `crlb[:, 2]`, and covariances as `cov = (cov_xy, cov_xz, cov_yz)`. `from_smlmtorch` preserves extra structured-array columns (`chisq`, `group`, `roi_id`, `roipos`, etc.) verbatim.
- **Format & compatibility conventions (`L71, L80, L195, L291, L391`):** `DECODE_FRAME_LABEL = 'window start (pad same, 2026-11-15 fix)'` identifies fixed vs off-by-one DECODE tables. HDF5 compression (`gzip` level 1 + byte shuffle) applies only to columns with `> 4096` elements (faster/smaller than `torch_psf`'s default level 4). `save_hdf5` pulls `FORMAT`, `FORMAT_VERSION`, and `_jsonable` from `torch_psf.dataset`. Tables predating `*_info.json` recording `crop` fall back to reading `crop` from `pass1_0.npz`. `Dataset.load` identifies a `simcode.run` HDF5 table by the presence of both `'tag'` and `'info'` metadata keys.

### `run.py` (2 substantive, 2 trivial)
- **Stage invariants (`L245, L263`):** Pattern estimation uses only the calibration's constant `prior_off`, which is shared across pass-1 calibrations. Under multi-GPU `--claim 1`, one worker claims and writes the final tables while other workers skip.

### `table.py` (10 substantive)
- **Selection & four-table schema (`L58–61`):** Paper selection is $\max(\sigma_x, \sigma_y) \cdot \text{px\_nm} \le 12.0\;\text{nm}$ on rows with $p \ge 0.63$ inside the crop. The four run tables map to `(chunk_tag, kind)`: `locs_p1_net=('est','net')`, `locs_p1_solve=('est','solve')`, `locs_p2_net=('est2','net')`, `locs_p2_solve=('est2','solve')`; `DEFAULT_TABLE = 'locs_p2_solve'`.
- **3D `z`-conditioning contract (`L183, L201–205, L231`):** Pass-1 tables condition the pass-1 3D prior on the table's `(x, y)`; pass-2 tables condition the **linked pass-1 candidate's** 3D prior via `p1_row` (yielding `NaN` when unlinked). Pre-2026-11-14 2D networks have no `z` columns.
- **Column order & logging (`L273, L349`):** `p1_index` must sit immediately after `'disjoint'` in `derived_p2_table` to match `build_table`. Rebuilds log structured settings to `run_config.json['steps']` and append human-readable commands to `command.txt`.

---

## `simcode/calibration/`

### `camera_maps.py` (1 substantive)
- **Emitter masking span (`L33`):** Background estimation masks `frame - 1 .. frame + 6` for 6-frame-window Picasso HDF5 localizations and `wstart - 1 .. wstart + T` for `.npz` detections.

### `extract_tracks.py` (6 substantive, 1 trivial)
- **Track extraction rules (`L13, L15, L33, L70, L72, L89`):** Samples are contiguous `T`-frame slices starting from the first detection (including dark modulation troughs); `--isolation` forbids any other localization within radius over `[track_start - 1, track_end + 1]`. Linking permits a 1-frame gap (`gap in (1, 2)`) for SIM trough dropouts. `open_movie` spans multi-part TIFFs in absolute frame indices, read in 2000-frame blocks to cap RAM.

### `insitu_scmos.py` (~28 substantive, ~17 trivial)
- **Units & statistics (`L75, L81, L98–99, L190, L202–203`):** Inverse gain `a0` is in `ADU / e-`; read-noise variance `v0` is in `ADU^2`. Signal above background is $\Delta y = y - o_p - a_0 b \approx a_p s$. PTC bins `0 .. n_bins - 1` are indexed by `torch.bucketize(mu, ptc_edges[1:])`.
- **High-RN tail-clipping guard & RN decoupling (`L112–113, L127, L133, L217, L225–226`):** Per-pixel lag-`T` robust noise scale $1.4826 / \sqrt{2} \cdot \mathrm{MAD}(|y_{t+L} - y_t|)$ is initialized on chunk 0 so high-read-noise sCMOS pixels (`4–15 e-`) are not clipped by a scalar threshold. Read-noise variance is estimated from lag-`T` difference variance minus background shot noise using nominal `a0` (intentionally decoupled from fitted gain so spatial PSF/density bias cannot corrupt read noise).
- **Hierarchical Empirical Bayes gain model (`L232–233, L275–277, L302`):** $\log a_p = \log a_0 + d_{\text{col}}[C, 1, W] + d_{\text{pix}}[C, H, W]$, combining weighted mean-PRNU quadratic term with binned PTC NLL *(see `slop_audit.md` for a mathematical bug in the PTC term)*, plus a PTC-only per-column diagnostic fit.
- **4Pi forward model (`L439, L444, L486, L525, L581`):** Uses $N_t = (N_{\text{tot}}/T)(1 + m_t \cos\psi_{\text{eff}})$ across 2 angles (`0..2`, `3..5`) on clean isolated on-through emitters; out-of-bounds clamped patch pixels are masked via `in_bounds`.

---

## `simcode/evaluation/`

### `metrics.py` (~13 substantive, ~7 trivial; module currently unused)
- **Block-halves FRC controls (`L25, L59, L63, L67`):** `adj300` pairs adjacent 300-frame blocks `(0,1),(2,3)` of 1200 to match `gap300`'s volume; `gap300` pairs `(0,2),(1,3)` of 1200; `gap600` pairs `(0,3),(1,4),(2,5)` of 1800.
- **Temporal correlation & revisit metrics (`L169, L221, L232, L250–263, L277, L286`):** First overlapping GT window satisfies `w + 6 > t0`. Lag-12 NN (`nn12`) skips one 6-frame window to avoid lag-6 temporal-context leakage. GT error covariance decomposes the disjoint `frame % 6 == 0` sub-grid into lag-6 context (`ctx`), within-event (`event`), cross-event same-site (`site`), and dynamic (`dyn`) components. Lag-averaged NN (`lags=(12, 18, 24, 30, 36)`) uses Poisson event-block bootstrap on a `0.01 nm` grid with Gaussian bin mass scaled by bin width `_HB`.

---

## `simcode/io/`

### `movie.py` (1 substantive)
- **Thread safety on prefetch miss (`L120`):** On a cache miss, `Prefetch` joins the active background reader thread before reading synchronously so two threads never touch the file handle concurrently.

### `work.py` (5 substantive, 4 trivial)
- **Claim takeover & race protocol (`L162, L172, L186, L192, L196`):** Handles unreadable `.claim` files during concurrent writes by sleeping `0.2 s` and re-reading, and handles concurrent stale-claim takeover via atomic `os.rename` failure. `Units.todo()` yields each key at most once per worker, re-checks `done(key)` *after* acquiring the claim to close check-then-claim races, and updates OS process title to `simcode:<stage> <unit>`.

---

## `simcode/util/`

### `compile.py` (4 substantive)
- **Runtime compile fallback (`L43, L52, L85–86`):** Probes `import triton` for Inductor's CUDA backend; first-call compile/codegen failures (e.g., host C compiler errors) fall back to eager execution for the rest of the process under `mode='auto'` or raise under `mode='on'`.

### `config_dict.py` (4 substantive, 3 trivial)
- **Zero-dependency serialization & protocol guards (`L43–44, L79, L230`):** `_plain()` duck-types PyTorch tensors (`detach` + `tolist`) and NumPy arrays/scalars (`tolist` + `dtype`) without importing `torch`/`numpy`. `__getattr__` rejects `__*` dunder lookups immediately for `copy`/`pickle` compatibility; `_repr_pretty_` supports IPython display.

### `runconfig.py` (5 substantive, 6 trivial)
- **Calibration & legacy CLI compatibility (`L236, L469–472`):** `calib_record` handles both JSON and `psf.zip` calibrations via `simcode.psf.read_calib`. `rerun_argv` strips obsolete pre-2026-11-29 CLI flags (`compile_emitter`, `emitter_precision`, v1 file flags, `format`, `subset`, `sigma_max`, `prefetch`, `sig_u`, `cal_kind`) while preserving recorded `crop`.

### `spatial_hash.py` (11 substantive)
- **Memory & grid margins (`L25–27, L40, L96, L122, L128, L146–147`):** GPU memory caps: `BLOCK_POINTS = 8_000_000`, `CAND_CAP = 1 << 24`, `Q_CHUNK = 1 << 20`. The `+3` cell grid margin prevents `-1..+1` neighbor offsets from wrapping across rows or keys (DME convention). Neutral `inf`/`n` values with `scatter_reduce(reduce='amin')` keep empty neighborhoods entirely on GPU without host-sync compaction.
- **Cross-platform floating-point reproducibility (`L140, L158`):** Uses explicit `ddx * ddx + ddy * ddy` rather than `** 2` (because CPU `pow` differs from multiplication) and `np.sqrt(...)` on CPU (because PyTorch CPU `sqrt` is not correctly rounded).
