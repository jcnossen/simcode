# `simcode/` Workarounds, Hacks & Shortcuts

A focused checklist of **easy workarounds, monkeypatches, silent fallbacks, band-aid numerical shortcuts, and legacy shims** found across `simcode/` (distilled from [`slop_audit.md`](slop_audit.md), which also covers standalone bugs and dead code). No source files were modified.

---

## 1. Monkeypatching, Env-Var Smuggling & Runtime Rewriting *(Fixed)*

- [x] **In-memory monkeypatching of `__defaults__`, stdlib `argparse`, and module globals via `AUTO_WRAP`**
  - **Fixed:** Removed `simcode/pipeline/run_with_overrides.py` and `AUTO_WRAP` smuggling (`localization_pipeline.py`, `process.py`, `run.py`); added explicit `--pitch_px` and `--title` CLI flags to `simcode.run` and `run_uncalibrated.py`, `DEFAULT_PITCH_PX` to `pattern_estimation.py`, and non-mutating `extra_models` resolution in `simcode.run.resolve()`.

- [x] **Post-construction attribute monkeypatching across 4Pi processing & solver objects**
  - **Fixed:** Declared `lut`, `luts_angle`, `vread_map` on `FourPiJointIntensitySolve.__init__`; declared `linear_readout`, `dxy_sigma_scale` on 4Pi intensity nets and `load_fourpi_intensity_net`; declared `coh_scale`, `luts_angle`, `k2`, `tab`/`tab_lim`/`tabs_angle` + `configure_for_net()` on `FourPiSolve`; removed `self._ctx` mutation by passing `ctx` and `k2` explicitly through `solve`/`model`/`readout_k`/`pattern`/`kin_starts`; moved global TF32/cuDNN setup out of `context()` into CLI/worker entry points.

- [x] **Global monkeypatch of third-party `torch_psf.psfzip.zstack_tif_bytes` at import time**
  - **Fixed:** Deleted obsolete `_pz.zstack_tif_bytes` monkeypatch in `simcode/psf/__init__.py` (installed/pinned `torch-psf` natively handles `(sx, sy)` tuples).

- [x] **Dummy sentinel tensor + instance-method monkeypatch in `psf_fit.model_from_pt()`**
  - **Fixed:** Added explicit `self.fixed_dipole_M` attribute on `Fit` in `simcode/pipeline/psf_fit.py` handled cleanly by `dip_tensor()`, `n_angles()`, `angle_models()`, and `extras_json()`.

- [x] **Reaching into `ZStackEstimator` private fields to force `'midpoint'` pixel integration**
  - **Fixed:** `simcode/psf/beads.py` builds the starting `VectorialPSF(..., pixel_integration='midpoint')` upfront and passes `start=...` directly to `ZStackEstimator(...)`.

- [x] **Dynamic attribute injection across simulators, templates, and trainers**
  - **Fixed:** Added explicit `backend=` parameter to `fourpi_spline`, `lut_of`, `calib_psf`, and `PSFTemplate` (replacing `.spline.backend = 'sep'` and `.psf.backend = 'sep'`); declared `render_slice` and `fast_scatter` on `AcquisitionSim.__init__`; declared `pad_n_mult` on `IntensityUNetBase._init_unet`; replaced private `ctx['_bgA']`/`ctx['_p_map']` mutation/popping in `WidefieldFront` with a fresh per-batch `batch_ctx` containing documented `bgA`/`p_map` keys (preserving subclass `intensities(frames, d, d_raw, ctx)` compatibility).

- [x] **Import-time `os.environ` mutation and `__init__` repo-tree symlink side effects**
  - **Fixed:** Moved import-time `PATH` / `TORCH_DISABLE_NATIVE_JIT` / `PYTORCH_CUDA_ALLOC_CONF` mutations in `localization_pipeline.py` into `_configure_runtime_env()`, invoked only when launching GPU work or subprocesses (`torch_dev()`, `env()`). *(Note: `LocalizationPipeline.__init__` directory/symlink creation was kept for test compatibility.)*

---

## 2. Subprocess Shelling-Out, CLI Re-Entry & Text Scraping

- [ ] **`run.py` invokes `run_uncalibrated.main()` 3 times by re-serializing parsed args back into CLI string lists**
  - **Where:** `simcode/run.py:53-55, 134-152, 230-262`
  - **Workaround:** Re-builds fake `argv` strings (`repr(float(...))`, `json.dumps(...)`) three times per run (re-parsing args, reopening the movie, and reloading calibrations each time), and parses dummy `['--movie', 'x', '--calib', 'x', '--out', 'x']` plus `estimate_k.__defaults__[0]` in `fixed_values()`.
  - **Proper fix:** Call in-process Python stage functions with a typed config object.

- [ ] **`localization_pipeline.py` shells out to calibration CLIs and scrapes stdout with unchecked regexes**
  - **Where:** `simcode/pipeline/localization_pipeline.py:507-558`; `simcode/calibration/camera_maps.py:15-51`; `simcode/calibration/extract_tracks.py:7-102`
  - **Workaround:** Because `camera_maps.py` and `extract_tracks.py` are script-only modules (and `camera_maps.py:51` strips `corr_offset_density` from its own JSON), the pipeline runs subprocesses and calls `re.search(...).group(1)` on human-readable print output.
  - **Proper fix:** Expose callable Python functions returning structured dicts, with thin CLI wrappers.

- [ ] **Redundant `pass2` stage copies all `pass2_est_*.npz` files on disk solely to satisfy legacy pass-2 filenames**
  - **Where:** `simcode/processing/run_uncalibrated.py:256-268`; `simcode/table.py:238-286`
  - **Workaround:** Copies every pass-1 solve chunk into `pass2_est2_<f0>.npz` just to add `p1_row`, then adds 50 lines in `table.py` (`est2_is_copy` / `derived_p2_table`) to detect that they are copies (which silently returns `False` on 2D runs because `'z_net'` is absent).
  - **Proper fix:** Write `p1_row` directly in `pass1_solve` and read `pass2_est_*.npz` directly in `table.py`.

---

## 3. Silent Fallbacks, Swallowed Exceptions & Fake Placeholders

- [ ] **Silent key-substitution fallback returns `[N, 2]` position array for any missing solver key**
  - **Where:** `simcode/processing/pattern_solve.py:50`
  - **Workaround:** `so.get(k, so['r'])` silently substitutes `so['r']` whenever an expected output key is missing instead of raising `KeyError`.
  - **Proper fix:** Use direct indexing `so[k]`.

- [ ] **Docking-site rejection-sampling fallback teleports emitters across random FOVs**
  - **Where:** `simcode/simulate/acquisition.py:350-352`
  - **Workaround:** Comment claims "nearest-in-time active-window site of the FOV", but code calls `torch.randint(0, M, ...)` across *all* sites of *all* FOVs in the batch.
  - **Proper fix:** Select the nearest-in-time site strictly within each emitter's own FOV slice.

- [ ] **Fake all-zero/minus-one `o['nbr']` matrix and all-zero `ah` tensor built solely to satisfy downstream shape checks**
  - **Where:** `simcode/intensity_solve/fourpi.py:869-870, 920-921`; `simcode/processing/fourpi.py:241`
  - **Workaround:** `_forward_field_*` fabricates `o['nbr']` containing `0`s (where a neighbor exists) and `-1`s—not real neighbor indices—just so `(o['nbr'] >= 0).sum(1)` gives the neighbor count. `processing/fourpi.py` allocates, transfers, and saves an all-zero `ah` array solely so `exp(ah).mean(1)` yields `1.0`.
  - **Proper fix:** Return an explicit `n_nbr` count and emit `cs = np.ones(n)` directly in `wls_free` mode.

- [ ] **Broad `except Exception` catches that hide real errors or corrupt state**
  - **Where:**
    - `simcode/util/compile.py:84-95` — Catches *any* exception from a compiled function (including shape errors or CUDA OOMs), disables `torch.compile`, and executes `fn` a second time.
    - `simcode/pipeline/localization_pipeline.py:149-157` — Swallows `nvidia-smi` errors and pretends every GPU has `1e9` GB free.
    - `simcode/detector/sim4pi.py:40-45` — `is_fourpi(args)` swallows `TypeError` on `dict` inputs and silently routes 4Pi configs to widefield `SimWindow`.
    - `simcode/processing/run_uncalibrated.py:218-222` — Swallows any error reading `--intensity` JSON and silently sets `allow_neg = True`.
    - `simcode/simulate/acquisition.py:554-575` — Catches broad `Exception` on packed PSF bank creation and silently falls back to a slow per-PSF Python loop.
    - `simcode/intensity_solve/fourpi.py:38-41`, `simcode/processing/fourpi.py:694, 760-777`, `simcode/detector/tb.py:117-125`, `simcode/detector/prefetch.py:74-80` — Broad `except Exception` blocks masking bugs or OS incompatibilities.
  - **Proper fix:** Catch narrow, expected exception types and surface failures explicitly.

- [ ] **Unchecked Cholesky retry fallbacks & silent `use_rn` zero-filling**
  - **Where:** `simcode/intensity_solve/irls.py:101-108`, `widefield.py:42-55, 213, 218`, `refine_real_12f.py:77-80, 109-111`, `intensity_solve/fourpi.py:159, 168, 1024`; `simcode/intensity_solve/emitter_net.py:109-118`
  - **Workaround:** Retries failed Cholesky with ad-hoc diagonal jitter and discards the retry's `info` flag (allowing silent NaNs); `IntensityUNet(use_rn=True)` silently feeds zeros when `rn2=None`.
  - **Proper fix:** Centralize one checked SPD solver with per-row fallback, and raise `ValueError` when `use_rn=True` and `rn2 is None`.

- [ ] **Silent overrides & ignored parameters left behind by partial refactors**
  - **Where:**
    - `simcode/setups/fourpi.py:67` (`polish_iters=5` overrides per-architecture defaults `0` and `3` in `processing/fourpi.py:311-325`)
    - `simcode/simulate/live.py:125` (`a.get('halo') or 16` silently turns explicit `halo: 0` into `16`)
    - `simcode/detector/candidates.py:71-74` (`nms` ignores `split_th`) & `infer.py:55-56, 75-77` (`window_rows(out, rule='merge')` uses different defaults than `rule=None`)
    - `simcode/run.py:274` (`redo=not a.claim` inverts `--redo` for table writing)
    - `simcode/processing/fourpi.py:198` (`jb = max(jb, 8)` silently increases user's batch size)
    - `simcode/position_solve/fourpi.py:82, 469, 536` (`wsd`, `crel` ignored; `mode='on'` ignores `xy0`)
    - `simcode/detector/sim4pi.py:49` (`**_` silently drops unknown kwargs like `movie_frames`)
    - `simcode/position_solve/brightness_noise.py:73, 207, 224, 239` (`fast=True` ignored everywhere)
    - `simcode/processing/front.py:66` (`allow_neg_trough` ignored)
  - **Proper fix:** Remove dead args, use `is None` instead of `or`, and default `polish_iters=None`.

---

## 4. Mathematical, Numerical & Physical Shortcuts

- [ ] **Unscaled mixed-unit Hessian workarounds (`pinv` in 4Pi, isotropic `mean(diag)` in TIRF refiner)**
  - **Where:** `simcode/position_solve/fourpi.py:605-606`; `simcode/intensity_solve/refine_real_12f.py:97, 120-121`
  - **Workaround:** Calls float32 `pinv(H)` directly on a Hessian with $10^7$–$10^9$ condition spread (truncating photon eigenvalues), and adds `1e-4 * mean(diag(H)) * I` to a $(x, y, B)$ Hessian (over-damping $H_{BB}$ by 100×–3,000×).
  - **Proper fix:** Diagonally equilibrate $H$ before inversion and use per-parameter relative diagonal damping.

- [ ] **Frozen nominal-gain residuals in binned PTC optimization + post-hoc box-blur subtraction**
  - **Where:** `simcode/calibration/insitu_scmos.py:178-207, 274, 277-280, 293-296`
  - **Workaround:** Avoids accumulating full quadratic sufficient statistics per PTC bin by freezing residuals around nominal `a0` (causing wrong-sign bias when $a_{\text{true}} < a_0$), hard-clamps `log(a)` inside the L-BFGS closure, and subtracts 1D/2D box blurs *after* optimization instead of inside the MAP prior.
  - **Proper fix:** Accumulate sufficient statistics `(n, mu, mu2, dy, dy2, dymu)` per bin, do a two-pass offset/RN update, and put spatial smoothness inside the MAP objective.

- [ ] **Background-only matched-filter variance used as a "CRLB floor" in linear-only `IntensityUNet`**
  - **Where:** `simcode/intensity_solve/emitter_net.py:145-160, 177-182`
  - **Workaround:** Clamps `a_diag >= 0` against `sig0` of the background-only matched filter (up to ~15.5% above the true Poisson CRLB on bright spots), preventing calibrated uncertainties (`zstd = 1`) on bright isolated spots.
  - **Proper fix:** Floor against the actual single-emitter Poisson+read-noise CRLB or exact sandwich variance of `w0 + D_orth`.

- [ ] **Omitting covariance derivatives in widefield LM (`cmult > 0`) and cross-covariance `C` in `brightness_noise.py`**
  - **Where:** `simcode/position_solve/widefield.py:61-71, 94-96`; `simcode/position_solve/brightness_noise.py:86-92, 107-115`
  - **Workaround:** Treats mean-dependent covariance $S_p(\mu)$ as constant in the Jacobian while including it in `cost` (mismatching gradient and objective); drops `o['C']` in residual variance estimation.
  - **Proper fix:** Use an outer IRLS loop or exact score/Fisher derivatives, and include `C` in `brightness_noise.py`.

- [ ] **Zero-padded border median `b0` near FOV edges & `nn_dist` capped at `99.0` px**
  - **Where:** `simcode/intensity_solve/emitter_net.py:127-128`, `fourpi_emitter_net.py:321-323, 548-550, 779-781`; `simcode/channels/front.py:36-51`
  - **Workaround:** Computes patch border median over zero-padded out-of-bounds pixels (collapsing `b0 -> 0` near edges); fills masked distance entries with `99.0` before `.min(1)` (capping true distances $> 99$ px down to `99.0`).
  - **Proper fix:** Use a validity mask (`nanmedian`) for `b0`, and mask distances with `inf` before `.min(1)`.

- [ ] **Float32 tricks that break precision (`targets.assign`, `candidates._merge`, `irls.nnls`, `PixelLayerNorm`, `refine_fourpi_real_12f` fp16 cache)**
  - **Where:**
    - `simcode/simulate/targets.py:42-47` (`tot + 1e-6 * arange(N)` tie-break is erased by float32 rounding)
    - `simcode/detector/candidates.py:161-165` (casts pixel IDs to `float32` for `F.unfold`, breaking above $H \cdot W = 2^{24}$)
    - `simcode/intensity_solve/irls.py:111, 133` (`tol=1e-9` inside float32 NNLS loop without roundoff guard)
    - `simcode/layers/blocks.py:7-13` (disables autocast and casts weight to `x.dtype`, running `layer_norm` in `bf16`)
    - `simcode/intensity_solve/refine_fourpi_real_12f.py:464-470` (stores `W`, `Bt`, `y` in `float16`, risking overflow/underflow)
  - **Proper fix:** Use `float64`/integer indices for tie-breaks/IDs, scale NNLS tolerance to machine epsilon, keep `layer_norm` reductions in `float32`, and keep `W`/`Bt` in `float32`.

- [ ] **Ad-hoc LUT & `z`-range shortcuts in 4Pi solving and unwrapping**
  - **Where:** `simcode/position_solve/fourpi.py:119-264, 560, 613-749`; `simcode/processing/fourpi.py:557-580`; `simcode/intensity_solve/fourpi.py:33, 269, 978`; `simcode/intensity_solve/fourpi_emitter_net.py:440, 662`
  - **Workaround:** Hardcodes `z.clamp(-0.58, 0.58)` instead of reading `lut.z_range`; builds LUTs over `±2.0`/`±2.5` px while LM searches `±3.0` px (flat zero-gradient borders); `unwrap()` clips `z` to `±0.98 µm` (outside `±0.6 µm` LUT) and overwrites solutions without checking `chi2`; `solve_mf`/`solve_k3` default to `polish_iters=0` using a first-order Taylor expansion across `±π` 4Pi fringes.
  - **Proper fix:** Read bounds from `lut.z_range`, match LUT xy span to LM clamp, verify `chi2` on unwrap, and unify the 3 LUT builders/solvers.

- [ ] **Arbitrary batch-packing & hardcoded spatial/channel shortcuts**
  - **Where:** `simcode/intensity_solve/fourpi.py:91, 98-100, 125` (`x + b * 100000.0` offset trick to cram batched windows into one `cKDTree`); `simcode/simulate/fourpi_patches.py:76, 85-88` (keeps known-broken `eps_range=0.3` default despite comment warning it leaks pattern phase); `simcode/intensity_solve/eval_crlb.py:96-101` (`cr_ok * sqrt((T-1)/T)` approximation instead of propagated shape CRLB); `simcode/position_solve/fourpi.py:759-764` (`9`/`-9` sentinels breaking `T > 9`); `simcode/simulate/fourpi_patches.py:44-55` & `multichannel.py:342-351` (`-10`/`20` sentinels breaking `T > 20`); `simcode/processing/fourpi.py:540` (`nY - 8` giving negative `dof = -4` for `T=1, K=1`).
  - **Proper fix:** Group KD-tree queries per window, change `eps_range` default to `math.pi`, use exact propagated shape CRLB, derive sentinels from `T`, and compute exact `dof` inside `FourPiSolve`.

---

## 5. Caching, Locking & Platform-Specific Shortcuts

- [ ] **GPU spline cache keyed by raw Python `id(lut)`**
  - **Where:** `simcode/intensity_solve/fourpi.py:941-957`
  - **Workaround:** Caches packed `IndexedSplines` in a global dict keyed by `tuple(id(lt) for lt in luts)`—risking silent wrong-PSF reuse if a GC'd address is recycled and leaking VRAM forever.
  - **Proper fix:** Use `weakref.WeakKeyDictionary` or attach the bank to the LUT container.

- [ ] **Linux-only process & file I/O shortcuts that break on Windows/macOS**
  - **Where:** `simcode/io/work.py:95-114, 150-173` (`/proc/{pid}/stat` returns `None` on Windows/macOS -> live claims treated as dead and stolen, plus 0-byte `.claim` race deadlock); `simcode/io/movie.py:55-64` (unconditional `os.posix_fadvise` and `os.preadv`); `simcode/util/runconfig.py:72, 341-352` (`os.replace` on an unclosed file handle + 10-second `msvcrt.locking` timeout); `simcode/plain/movie.py:15` (basename-only TIFF offset cache without compression/strip checks).
  - **Proper fix:** Guard OS-specific calls with `hasattr`/platform checks, return `None` ("assume alive") when PID inspection is unavailable, write claims/caches atomically with closed `with open(...)` handles, and key offset caches by `(abspath, size, mtime_ns)`.

- [ ] **Blanket git-commit stage invalidation in `LocalizationPipeline`**
  - **Where:** `simcode/pipeline/localization_pipeline.py:371-376`
  - **Workaround:** Invalidates every widefield/plain stage whenever `git rev-parse HEAD` changes (even unrelated doc commits), while omitting `'movie'`, `'camera'`, and external asset files from actual dependency tracking.
  - **Proper fix:** Remove the blanket git check and track actual stage inputs via `Setup` hooks.

- [ ] **Hardcoded `'cuda'`, single-microscope constants (`108.33 nm`, `117/127 nm`, `0.128 um`), and absolute `/mnt/data/...` paths**
  - **Where:** `simcode/detector/sim4pi.py:298` (`/mnt/data/dmdsf/...`), `simcode/detector/tb.py:10` (`PX_NM = 108.33` corrupting 4Pi TensorBoard RMSE), `simcode/detector/sigma_scale.py:67, 84-85`, `simcode/simulate/multichannel.py` (8× `0.128`), `simcode/processing/pattern_estimation.py:147, 185`, `simcode/position_solve/brightness_noise.py:37`, `simcode/plain/simulate.py:30`, `simcode/simulate/acquisition.py:55`, `simcode/simulate/batches.py:37`, `simcode/simulate/psf_perturbation.py:13`.
  - **Proper fix:** Infer device from input tensors (or pass `device`), read pixel size from calibration/setup metadata, and move server paths into user configs.

- [ ] **Fragile config/serialization shortcuts**
  - **Where:** `simcode/config.py:65-77` (prepends model directory to *every* non-empty string in `model.json`; treats any `.json` file as a model folder); `simcode/psf/__init__.py:427` (compares numeric state dicts via `json.dumps(..., sort_keys=True)`); `simcode/util/runconfig.py:190, 368` (sanitizes dicts via `json.loads(json.dumps(..., default=str))`); `simcode/dataset.py:195` (reaches into private `torch_psf.dataset._jsonable` via `sys.modules`); `simcode/plain/simulate.py:189` (calls private `torch._standard_gamma`); `simcode/util/drift.py:91-108` (pulls in `pandas` solely for two `groupby.median()` calls and zeros sparse blocks before Gaussian smoothing); `simcode/io/work.py` / `util/checkpoint.py` / `util/config_dict.py` / `dataset.py` (4 duplicated atomic-write helpers all using non-unique `path + '.tmp'`).
  - **Proper fix:** Use explicit `PATH_KEYS`, structural numeric equality, public PyTorch/NumPy APIs, and one shared `tempfile.NamedTemporaryFile` + `os.replace` helper.
