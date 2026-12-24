# `simcode/` Audit: Sloppy Decisions, Easy Workarounds & Shortcuts

Read-only audit of all **119 Python files** (24,272 lines) in `simcode/`. **No code logic or comments were modified.**

This audit focuses specifically on places where previous code generation took an easy workaround, bolted on a monkeypatch, left a mathematical/numerical shortcut, introduced silent fallbacks, or drifted between sibling implementations (e.g., widefield TIRF vs. 4Pi, Option A vs. Option B, training vs. inference). Items marked **[prev review]** were also noted in `docs/notes/review_2026-12-07.md`; everything else is new from this audit.

---

## Executive Summary of Major Themes

1. **Mathematical & Numerical Shortcuts (Silent Wrong Answers):** Unscaled mixed-unit Hessians in both 4Pi (`pinv(H)`) and TIRF real-data refinement (`mean(diag(H)) * I`), wrong-sign PTC variance bias in `insitu_scmos.py`, suboptimal background-only variance floor advertised as a "strict CRLB floor" in linear-only `IntensityUNet`, negative degrees of freedom (`-4`) in 4Pi `chi2/dof` gating for `T=1, K=1`, strict inequalities freezing 4Pi kinetic boundaries at integer starts, missing covariance-derivative terms in widefield LM when brightness noise `cmult > 0`, factor-of-2 error in the channel-registration astigmatism test, and a biased `sqrt((T-1)/T)` shape-CRLB formula.
2. **Monkeypatching & Global State Smuggling:** `pipeline/run_with_overrides.py` mutates function `__defaults__`, stdlib `argparse.ArgumentParser.add_argument`, and module globals via an `AUTO_WRAP` JSON environment variable; `processing/fourpi.py` dynamically attaches 10+ attributes onto loaded solver/network objects and mutates global TF32/cuDNN flags; `psf/__init__.py` monkeypatches `torch_psf.psfzip.zstack_tif_bytes` globally at import; `psf_fit.py` monkeypatches instance methods with dummy sentinel tensors; `intensity_solve/fourpi.py` caches GPU spline banks by raw Python `id(lut)`.
3. **Silent Fallbacks, Swallowed Errors & Ignored Arguments:** `pattern_solve.py:50` silently substitutes the `[N, 2]` position array for any missing output key; `acquisition.py:352` claims to pick the nearest-in-time site in the same FOV but actually teleports emitters to random sites across *all* FOVs; `setups/fourpi.py:67` silently overrides per-architecture `polish_iters` (`0` and `3`) with `5`; `processing/fourpi.py` attaches `readnoise_map` onto the WLS solver where it is never read; `candidates.nms()` silently ignores `split_th`; `SimLive` treats explicit `halo=0` as falsy and silently switches it to `16`; `run.py` inverts `--redo` for table writing; `util/compile.py` swallows real runtime bugs/OOMs and executes functions twice.
4. **Incomplete Generalizations & Broken Contracts:** Custom `pattern_frames` is generalized in `AcquisitionSim.pattern()` and `acquisition_config.py` but broken by hardcoded `steps // 3`, `6`-frame, and `2`-angle assumptions across `acquisition.py`, `batches.py`, `psf_fit.py`, `spots.py`, and `insitu_scmos.py`; `SimWindow.mixed_scene()` crashes `SimWindow.labels()` because `render_slice` gets replicated into a `list`; `detector/train.py` silently shifts targets by `halo` in plain mode; `MultiChannelAcquisitionSim` truncates border emitters asymmetrically vs. `AcquisitionSim`; three shipped configs in `pipeline/configs/` fail schema validation.
5. **Cross-Modality & Copy-Paste Drift:** Three 4Pi network classes, three 4Pi LUT builders, and three 4Pi solver wrappers copy-paste hundreds of lines with drifting bounds (`±2.0` vs. `±2.5` vs. `±3.0` px), drifting coherence scaling (`coh`), drifting variance floors (`1.0` vs. `1e-6`), and drifting read-noise defaults (`1.3396` vs. `1.35`). Single-GPU and multi-GPU 4Pi processing duplicate ~130 lines with four behavioral divergences; `detector/ddp.py` and `intensity_solve/train_loop.py` duplicate DDP with 10× different rank seed strides.
6. **Platform & Concurrency Traps:** Linux-only `/proc/<pid>/stat` in `io/work.py` causes live worker claims to be stolen immediately on Windows/macOS; Linux-only `os.posix_fadvise`/`os.preadv` crash `DcimgMovie` on Windows/macOS; multi-GPU 4Pi deadlocks if the disk-reader thread throws an exception; `util/runconfig.py:72` replaces a cache file before flushing/closing the file handle; DDP in `train_emitter.py` can deadlock when one rank gets zero matched emitters.

---

## High Severity — Silent Math/Physics Bugs, Crashes & Data Corruption

### A. Mathematical, Statistical & Physical Shortcuts

1. **Unscaled mixed-unit Hessian passed to `torch.linalg.pinv(H)` corrupts 4Pi position and photon uncertainties**
   - **Where:** `simcode/position_solve/fourpi.py:605-606`
   - **What happens:** The 4Pi parameter vector mixes lateral coordinates (pixels), axial height (micrometers, where 4Pi interference fringes create curvature $H_{zz} \sim 10^7\;\mu\text{m}^{-2}$), photon count (curvature $H_{FF} \sim 10^{-2}$), and channel backgrounds. The eigenvalue spread of the unscaled Gauss-Newton Hessian $H = J^T J$ spans $10^7$–$10^9$. Calling float32 `torch.linalg.pinv(H)` uses default relative cutoff $\text{rtol} \approx 10^{-6}$, silently zeroing eigenvalues below $10^{-6} \lambda_{\max}(H)$ (including the photon direction), producing zero photon uncertainty and biased Schur-complement uncertainties for $(x, y, z)$. Tellingly, `refine_fourpi_real_12f.py:143` documented this exact $H_{zz} \sim 10^7$ vs. $H_{FF} \sim 10^{-2}$ spread, but `FourPiSolve.solve` was never fixed.
   - **Clean fix:** Diagonally equilibrate $H$ via $S = \operatorname{diag}(H)^{-1/2}$ before inversion (`pinv(S H S)` or float64 Cholesky/SVD), then rescale $\Sigma = S (S H S)^{+} S$.

2. **Isotropic Hessian damping in TIRF real-data refiner freezes brightness and corrupts lateral covariance** **[prev review]**
   - **Where:** `simcode/intensity_solve/refine_real_12f.py:97, 120-121`
   - **What happens:** The $3 \times 3$ Hessian over $(x, y, B)$ mixes lateral curvature ($\sim 10^3$–$10^4\;\text{px}^{-2}$) with brightness curvature ($\sim 10^{-4}$–$10^{-3}\;\text{photons}^{-2}$). Adding isotropic damping `1e-4 * mean(diag(H)) * I` injects $\sim 0.1$ into $H_{BB}$ — **100× to 3,000× larger than $H_{BB}$ itself**. This freezes brightness $B$ near its initial guess and breaks Schur-complement marginalization of $B$ in the lateral covariance $\Sigma_{xy}$.
   - **Clean fix:** Parameterize brightness in dimensionless relative units ($\delta B / B$) and use per-parameter relative diagonal damping (`1e-6 * diag(H)`).

3. **Binned Photon-Transfer-Curve (PTC) likelihood in `insitu_scmos.py` has wrong-sign bias when pixel gain differs from nominal**
   - **Where:** `simcode/calibration/insitu_scmos.py:178-207, 277-280, 306-312`
   - **What happens:** During patch accumulation, squared residuals $r^2 = (y - o_p - a_0 \mu)^2$ are frozen around the fixed nominal inverse gain $a_0$, not the fitted inverse gain $a$. Its expectation is $\operatorname{Var}(y) + (a_{\text{true}} - a_0)^2 \mu^2$. Inside the L-BFGS PTC loss $\frac{1}{2} \sum n_b [\log(a^2 \mu_b + v_b) + \overline{r^2}_b / (a^2 \mu_b + v_b)]$, whenever a pixel/column has $a_{\text{true}} < a_0$, the positive bias $(a_{\text{true}} - a_0)^2 \mu^2$ inflates $\overline{r^2}_b$ and pushes the PTC optimizer toward $a > a_0$ — the **opposite sign** of the true gain deviation.
   - **Clean fix:** Accumulate quadratic sufficient statistics per bin ($\sum 1, \sum \mu, \sum \mu^2, \sum \Delta y, \sum \Delta y^2, \sum \Delta y\,\mu$) so $\mathbb{E}[(y - o_p - a\mu)^2]$ is evaluated exactly as a function of $a$ during optimization.

4. **Linear-only TIRF `IntensityUNet` floors uncertainty at a suboptimal matched-filter variance (`sig0`), not the true Poisson CRLB**
   - **Where:** `simcode/intensity_solve/emitter_net.py:145-160, 177-182`
   - **What happens:** Clamping the diagonal Cholesky log-scale `a_diag >= 0` enforces $L_{tt} \ge \sigma_0$ and calls this a "strict CRLB floor". However, $\sigma_0 = \sqrt{\sum_q w_{0,q}^2 (b_0 + I_0^+ g_q + \text{rn}_q^2)}$ is the variance of the **background-only** inverse-variance filter $w_0 \propto g / (\bar{b}_0 + \text{rn}^2 + 1)$, not the Poisson Fisher-weighted filter $g / (\mu_q + \text{rn}_q^2)$. For bright spots ($I_0 g \gg b_0$) with a 2D Gaussian PSF, $\sigma_0$ exceeds the true Poisson CRLB by up to $\sqrt{4/3} - 1 \approx 15.5\%$. Because the learned orthogonal correction $w_0 + D_\perp$ *can* approach the true Poisson CRLB, the `a_diag >= 0` floor mathematically prevents well-calibrated uncertainties (`zstd = 1`) on bright isolated emitters.
   - **Clean fix:** Floor against the true single-emitter Poisson+read-noise CRLB $(\sum_q g_q^2 / (\mu_{0,q} + \text{rn}_q^2))^{-1/2}$ (or the exact sandwich variance of the applied filter $w_0 + D_\perp$).

5. **Strict inequalities in 4Pi kinetic derivatives freeze blinking boundaries (`t_on`, `t_off`) at integer initializations**
   - **Where:** `simcode/position_solve/fourpi.py:432-433, 760-764`
   - **What happens:** In `mode='kin'`, on-fraction derivatives use strict two-sided inequalities `(t_on > t) & (t_on < t + 1)` and `(t_off > t) & (t_off < t + 1)`, while `kin_start` initializes interior `t_on`/`t_off` to exact integer frame indices. At every integer boundary, both inequalities evaluate to `False` for every frame `t`, making the entire `t_on` and `t_off` Jacobian columns identically zero on iteration 0 so Levenberg-Marquardt can never move them.
   - **Clean fix:** Share widefield `pattern.py:22-23`'s half-open subgradient convention (`>=`/`<` and `>`/`<=`) and initialize interior boundaries slightly off-integer.

6. **4Pi `chi2/dof` gate produces negative `dof = -4` for plain 4Pi (`T=1`) with `K=1` (`fourpi_24_unet`)**
   - **Where:** `simcode/processing/fourpi.py:540`
   - **What happens:** `nY = T * 4 * K; dof = np.where(C['kin'], nY - 10.0, nY - 8.0); good = C['chi2'] / dof < a.chi2_max`. For `T=1, K=1`, `nY = 4`, so `dof = -4.0`. Every positive `chi2` divided by `-4.0` is negative (`< chi2_max`), silently accepting **100% of garbage localizations** as `good = True`. The formula also ignores the Gaussian prior pseudo-observations included in `chi2` and still counts downweighted `dx/dy` rows when `linear_readout=True` **[prev review]**.
   - **Clean fix:** Compute exact `dof` inside `FourPiSolve` from the active measurement count, prior count, and parameter count, and assert `dof > 0`.

7. **Coherence (`coh`) scaling mismatch between 4Pi intensity networks and `FourPiSolve`** **[prev review]**
   - **Where:** `simcode/intensity_solve/fourpi_emitter_net.py:330, 509, 556, 787` vs. `simcode/position_solve/fourpi.py:145, 244, 629, 731`
   - **What happens:** `FourPiIntensityUNet` (K=7) and `FourPi3BasisIntensityUNet` (K=3) pass `coh` into the basis/readout builder `canonical_basis*_and_W*`, scaling the biorthogonal coherent readout rows $W_{1:3}$ by $1/\text{coh}$. `FourPiSolve` hardcodes `coh=1.0` when building $W$ and applies `coh_scale` only to the forward PSF templates—causing a $1/\text{coh}$ disagreement whenever $\text{coh} \neq 1$. Meanwhile, `FourPi24IntensityUNet` (Option A) accepts `coh=1.0` and silently ignores it completely.
   - **Clean fix:** Define one convention—build geometric readout weights $W$ with unscaled PSF basis components (`coh=1.0`) everywhere, and apply coherence strictly in the physical forward model.

8. **Widefield LM solver omits covariance-derivative and log-determinant gradient terms when brightness noise `cmult > 0`**
   - **Where:** `simcode/position_solve/widefield.py:61-71, 94-96`
   - **What happens:** When `cmult > 0`, the minimized cost includes $(I_e - \mu)^T S_p(\mu)^{-1} (I_e - \mu) + \log |S_p(\mu)|$ where $S_p(\mu) = \Sigma + \operatorname{diag}((c_{\text{mult}} \mu)^2 + 10^{-6})$. Yet `_eval` computes the Jacobian treating $S_p$ as constant, omitting $\partial S_p^{-1}/\partial p$ and $\partial \log |S_p| / \partial p$. The Gauss-Newton gradient $J^T r$ does not match the gradient of `cost`, causing uphill trial steps, damping blowup, and inconsistent final covariances.
   - **Clean fix:** Either include exact score/Fisher derivatives of $S_p(\mu)$ or hold $S_p$ fixed within each inner LM solve via an outer IRLS loop.

9. **Factor-of-2 bug in channel-registration astigmatism likelihood-ratio test & broken `astig='off'` branch**
   - **Where:** `simcode/channels/registration.py:70, 269-290`
   - **What happens:** Comments specify `> 0.01 nats/spot`, but line 276 checks `(rs.fun - res.fun) > 2 * len(good) * 0.01`. Because `rs.fun` and `res.fun` are already summed negative log-likelihoods (not $2\times$ deviance), multiplying the RHS by 2 doubles the threshold to `0.02 nats/spot`. Worse, setting `astig='off'` runs the full astigmatic fit and then unconditionally raises `ValueError` because `sigma_sym` is only computed inside `if s['astig'] == 'auto':`.
   - **Clean fix:** Remove the stray factor of 2 (or document `0.02` explicitly) and run symmetric-only calibration directly when `astig='off'`.

10. **Biased per-bin `shape_crlb` formula in `eval_crlb.py`**
    - **Where:** `simcode/intensity_solve/eval_crlb.py:96-101`
    - **What happens:** After rescaling per-frame intensities to match the ground-truth window sum, `eval_crlb.py` computes the reference shape CRLB as $\sigma_t \sqrt{(T - 1)/T}$. That formula holds only when all $T$ frames have identical intensity and variance. First-order error propagation gives $\sqrt{(1 - 2 f_t)\sigma_t^2 + f_t^2 \sum_k \sigma_k^2}$ (where $f_t = I_t / \sum_k I_k$), so the flat factor biases SIMFLUX trough frames downward and peak frames upward.
    - **Clean fix:** Compute the exact propagated per-frame shape CRLB formula above.

11. **`torch.where` + `sqrt(0)` NaN-gradient trap in `refine_real_12f.py`**
    - **Where:** `simcode/intensity_solve/refine_real_12f.py:148`
    - **What happens:** `torch.where(q <= hq, q, hq + 2 * torch.sqrt(hq * q) - 2 * hq)` evaluates the gradient of `sqrt(hq * q)` on *all* entries before masking; whenever `q == 0`, `0 * inf = NaN` poisons the batch gradients.
    - **Clean fix:** Clamp inside the square root: `torch.sqrt(hq * q.clamp(min=hq))`.

12. **`brightness_noise.resid_cov` omits the emitter network's intensity-position cross-covariance `C`**
    - **Where:** `simcode/position_solve/brightness_noise.py:86-92, 107-115` vs. `simcode/position_solve/widefield.py:56-58`
    - **What happens:** `widefield.solve_emitters` solves on conditional intensities $I_e = I + C \cdot (r - r_0) / \sigma_p$ with Jacobian $J_m - C / \sigma_p$, but `brightness_noise.py` drops `o['C']` completely when estimating residual variance and brightness noise $c$.
    - **Clean fix:** Include the `C` correction in residuals and Jacobian (or have `solve_emitters` return exact residuals/Jacobians).

13. **`FourPiIntensityUNet_WLS` orthogonal projection violates its own unit-gain contract**
    - **Where:** `simcode/intensity_solve/fourpi_emitter_net.py:149-150, 188-196`
    - **What happens:** The docstring claims $D \cdot B_t = 0$ (exact unit gain on all 7 basis components), but lines 193–196 project out *only* the incoherent template `g0 = Bt[:, :, :, 0]`, leaking coherent interference (`cr`, `ci`), derivatives (`dx`, `dy`, `dz`), and flat background (`1`).
    - **Clean fix:** Project orthogonal to the full 7-component subspace (or retire the superseded WLS class).

14. **`DetectorNet` applies `tanh` to background and photon counts (allowing negative predictions)**
    - **Where:** `simcode/detector/model.py:60-62, 105-109`
    - **What happens:** `tanh_features` includes `bg` and `N`, mapping them to $(-s, +s)$ rather than $[0, s]$, allowing negative predicted backgrounds and photon counts. Meanwhile, `eps_features` are already passed through `sigmoid` `(0, 1)` on line 107, making line 108's `torch.clip(..., min=0)` a no-op that pushes the upper bound to `1.001 * output_scale`.
    - **Clean fix:** Restrict `tanh` to signed spatial offsets `(x, y, z)` and use non-negative activations for `(bg, N)` on next model version (gated for checkpoint compatibility); drop the redundant `clip(min=0)`.

15. **Silent `0`-row boundary bug in `table.phase_thr` selects up to 36 false positives per empty photon band**
    - **Where:** `simcode/table.py:109-125`
    - **What happens:** When no row in a photon band passes `p >= thr`, `q = 0.0`, so `np.quantile(p[m], 1 - q)` returns `max(p[m])`, and `p >= t` selects at least one false-positive localization in every one of the 36 subpixel phase cells.
    - **Clean fix:** Short-circuit with `if q <= 0: continue`.

16. **4Pi border emitter truncation asymmetry creates unlabeled bright emitters at `x in [-0.5, 0)`**
    - **Where:** `simcode/simulate/multichannel.py:482` vs. `simcode/detector/sim4pi.py:165-166`
    - **What happens:** `MultiChannelAcquisitionSim.sample()` keeps ground-truth emitters with `x >= 0 & x < W`, discarding emitters at `x in [-0.5, 0)` even though their nearest pixel is `round(x) = 0` and they render right onto pixel 0—teaching 4Pi detectors with `halo=0` to classify bright border emitters as background (unlike widefield `AcquisitionSim`, which retains margin emitters for symmetric `round(x)` cuts).
    - **Clean fix:** Keep margin emitters in `gt` (matching `AcquisitionSim`) or filter consistently by `0 <= round(x) < W`.

17. **`targets.assign` tie-breaking key (`+ 1e-6 * arange(N)`) is wiped out by `float32` rounding**
    - **Where:** `simcode/simulate/targets.py:42-47`
    - **What happens:** At `tot = 1000` photons, float32 ULP is `6.1e-5` (61× larger than `1e-6`). The tie-breaking term rounds to zero, so equal-brightness colliding emitters tie non-deterministically and silently drop one emitter instead of reassigning it. (Note: `targets.py` also appears dead—zero callers in `simcode/`.)
    - **Clean fix:** Remove `targets.py` if unused, or use `float64` / stable `argsort`.

---

### B. Crashes, Broken Code Paths & Silent Data Corruption

18. **Broken import crashes `refine_fourpi_real_12f.py` immediately on import** **[prev review]**
    - **Where:** `simcode/intensity_solve/refine_fourpi_real_12f.py:36`
    - **What happens:** Imports `_ols_slope` from `train_fourpi_emitter`, which was renamed/moved to `train_loop.ols_slope`.
    - **Clean fix:** Import `ols_slope` from `simcode.intensity_solve.train_loop`.

19. **`pattern_solve.py:50` silently substitutes `[N, 2]` position tensor `so['r']` for any missing output key**
    - **Where:** `simcode/processing/pattern_solve.py:50`
    - **What happens:** `for k in acc: acc[k].append(so.get(k, so['r']))` silently appends the 2-column position array `so['r']` whenever any expected solver output key (`z_hy0`, `sz_cal`, `kin`, `p`, `q`, etc.) is absent, instead of failing fast.
    - **Clean fix:** Use `so[k]` directly.

20. **`AcquisitionSim._sites()` fallback silently teleports emitters across different FOVs**
    - **Where:** `simcode/simulate/acquisition.py:345-352`
    - **What happens:** The comment claims *"no active site found: nearest-in-time active-window site of the FOV (rare)"*, but line 352 executes `torch.randint(0, M, ...)` across *all* sites of *all* FOVs in the batch, silently copying coordinates from unrelated FOVs. Additionally, `key = cw + sfov.float()` collides at FOV boundaries (`1.0 + b == 0.0 + (b + 1)`).
    - **Clean fix:** Find the nearest-in-time site strictly within each emitter's own FOV slice `[first[fb], first[fb] + n_s[fb])`, and space FOV offsets by `2.0 * sfov`.

21. **Custom `pattern_frames` half-implemented — hardcoded `steps // 3`, `6`-frame, and `2`-angle assumptions crash or corrupt non-6-frame runs**
    - **Where:** `simcode/simulate/acquisition.py:465, 535-537, 598, 626-630, 689`; `simcode/simulate/batches.py:182, 226, 255`; `simcode/pipeline/psf_fit.py:138, 374-382`; `simcode/pipeline/spots.py:27`; `simcode/pipeline/localization_pipeline.py:281`; `simcode/pipeline/process.py:71`; `simcode/calibration/insitu_scmos.py:432, 448, 459`
    - **What happens:** `AcquisitionSim.pattern()` and `acquisition_config.py` support arbitrary `pattern_frames`, yet every downstream consumer still hardcodes `steps // 3`, `(N, 2)` / `(N, 6)` variability tensors, `/ 6.0` window-to-frame division, `(frames % 6) // 3`, or `frame % 6 == 0`. Interleaved or 3-angle patterns either crash with index-out-of-bounds or silently apply wrong angles/brightness.
    - **Clean fix:** Thread `P['angle']`, `n_ang`, `n_cyc`, and `slot_of_frame` uniformly through simulation, PSF fitting, spot finding, and sCMOS calibration.

22. **`SimWindow.mixed_scene()` crashes `SimWindow.labels()` whenever `mix_presets >= 2`**
    - **Where:** `simcode/detector/sim.py:99-103, 125-126`
    - **What happens:** `mixed_scene()` blindly turns every non-tensor scene key into a per-FOV `list`, turning `'render_slice': slice(6, 12)` into `[slice(6, 12), ...]`. `labels()` then evaluates `rs.start` and crashes with `AttributeError: 'list' object has no attribute 'start'`.
    - **Clean fix:** Keep scalar/metadata keys like `render_slice` as a single verified value across sub-batches.

23. **`simple_in=True` on `FourPiIntensityUNet` (K=7) crashes with channel mismatch**
    - **Where:** `simcode/intensity_solve/fourpi_emitter_net.py:249-266` vs. `362-369`
    - **What happens:** `forward()` has copy-pasted `if getattr(self, 'simple_in', False):` producing 42 input channels, but `__init__` neither accepts `simple_in` nor adjusts `in_ch` (fixed at 74), crashing immediately in `enc1`.
    - **Clean fix:** Unify shared `__init__` flags and input assembly in a common 4Pi base class.

24. **Plain SMLM training (`detector/train.py`) silently shifts targets by `halo` pixels whenever `halo > 0`**
    - **Where:** `simcode/detector/train.py:26-42, 183-184` vs. `simcode/simulate/live.py:56-57`
    - **What happens:** `live._packet` returns uncropped `frames` (`size + 2*halo`) alongside cropped `bg` (`size`) and targets shifted by `-halo`. `packet_to_batch` clips indices against uncropped `frames.shape` before indexing cropped `bg`, and `train.py` skips cropping network outputs in plain mode—creating a silent `halo`-pixel offset between predictions and targets.
    - **Clean fix:** Clip against `q.bg.shape` and crop network outputs consistently by `halo` in plain mode.

25. **Three shipped pipeline configs fail `acquisition_config` schema validation (breaking tests)** **[prev review]**
    - **Where:** `simcode/pipeline/configs/1809_2_retrain.py:29-36`, `simcode/pipeline/configs/tubulin_a647_3d.py:37-38`, `simcode/pipeline/configs/fourpi_plain_insitu.py:18`
    - **What happens:** All three set removed keys (`train.readout`, `train.nnw`, `fourpi.emitter`, etc.) and immediately raise `KeyError` on `load_all()`.
    - **Clean fix:** Update or archive these configs and enforce a CI test running `acquisition_config.load_all()` over all shipped configs.

26. **Unbounded global spline cache keyed by `id(lut)` risks silent wrong-PSF reuse and GPU memory leaks**
    - **Where:** `simcode/intensity_solve/fourpi.py:941-957`
    - **What happens:** `_PACKED_CAN_CACHE` keys cached GPU spline banks by Python object address `tuple(id(lt) for lt in luts)`. If a LUT is garbage-collected and Python reuses its address for a new LUT, `_packed_canonical_spline` silently returns the stale PSF bank for the wrong optical model; otherwise GPU VRAM leaks indefinitely.
    - **Clean fix:** Use `weakref.WeakKeyDictionary` (or attach the packed bank directly to the LUT container).

27. **Empty-file (`0` candidates) crashes in 4Pi processing**
    - **Where:** `simcode/processing/fourpi.py:451, 480-481, 530, 842, 854-855, 916`
    - **What happens:** Empty runs construct 1D `np.zeros(0)` placeholders instead of `(0, T)`/`(0, 2)` arrays, crashing on `I.sum(1)` and `R['dxy'][:, 0]`; empty `regions` filters crash `np.concatenate([])` and `solve_parts[0]`.
    - **Clean fix:** Build properly shaped empty arrays via a helper and short-circuit cleanly when `n == 0`.

28. **PSF stage silently exports mismatched camera maps and drops `readnoise_extra_e`**
    - **Where:** `simcode/pipeline/psf_stage.py:121-126, 212-217`
    - **What happens:** When `psf.camera_maps=None` (scalar fit), `psf_stage` still copies `cammaps/camera_maps.npz` into `calib.json`/`calib.psf.zip` so downstream inference uses maps never used in fitting. When `psf.readnoise_extra_e > 0`, the extra noise is added in memory only and then the *unmodified* source `.npz` is copied into the exported calibration.
    - **Clean fix:** Only bundle `camera_maps.npz` when enabled (or document explicitly), and write the augmented `readnoise_e` array when `readnoise_extra_e > 0`.

29. **`GMMLoss.forward()` mutates caller's `targets` in place, ignores `self.epsilon` for `sigma`, and syncs GPU-CPU every step**
    - **Where:** `simcode/detector/gmm_loss.py:27, 33, 70-72, 83-86, 98`
    - **What happens:** `targets[..., 1:] *= self.target_scale` mutates the caller's contiguous `targets` tensor in place; `sigma` clamp is hardcoded to `1e-10` (ignoring `self.epsilon`); `bool(prob.detach().mean() < self.gmm_mean_p_th)` forces a CUDA-CPU sync every step when `gmm_components > 0`.
    - **Clean fix:** Multiply out of place, respect `self.epsilon` (or expose explicit `sigma_min`), and avoid per-step host syncs.

30. **Out-of-bounds `IndexError` in `frc_hann` and many-to-one Y-merged duplicate tracks in `extract_tracks.py`**
    - **Where:** `simcode/evaluation/frc.py:63-66`; `simcode/calibration/extract_tracks.py:34-46`
    - **What happens:** `frc_hann` truncates `na = int(ext_a / pix)` downward while keeping `x < ext_a`, causing `(x / pix).astype(int) == na` to raise `IndexError`. `extract_tracks.py` links frames unidirectionally over `gap in (1, 2)` without tracking claimed targets, letting two emitters merge onto the same track tail.
    - **Clean fix:** Filter on `0 <= ix < na` in `frc_hann`; track per-frame `claimed` targets for one-to-one linking in `extract_tracks.py`.

31. **Silent Cholesky failures propagate NaNs/garbage, and EMA resume uses random untrained weights**
    - **Where:** `simcode/intensity_solve/irls.py:101-108`, `widefield.py:42-55, 213, 218`, `refine_real_12f.py:77-80, 109-111`, `train_loop.py:154, 169-171`
    - **What happens:** Multiple `cholesky_ex` retry paths discard the retry's `info` flag and pass invalid factors into triangular solves/inverses. In `train_loop.py`, `ema_net = copy.deepcopy(raw_net)` happens *before* resuming `raw_net.load_state_dict(ck['model'])`: if resuming from a checkpoint without `'ema'` while `ema_decay > 0`, `ema_net` silently starts from random untrained weights.
    - **Clean fix:** Centralize a checked SPD solve helper with per-row fallback, and initialize `ema_net` *after* loading `ck['model']` (defaulting to `ck.get('ema', ck['model'])`).

---

### C. Concurrency, Multi-GPU & Cross-Platform Traps

32. **Multi-GPU `work.py` locking is Linux-only (`/proc/<pid>/stat`), causing live claims to be stolen on Windows/macOS, plus a 0-byte claim deadlock**
    - **Where:** `simcode/io/work.py:95-114, 150-173`
    - **What happens:** `_proc_start(pid)` reads `/proc/{pid}/stat`, returning `None` on Windows/macOS, which makes `claim_owner_alive` return **`False`** for every live local worker—so any second `--claim 1` worker immediately steals active chunks! Also, crashing between `os.open(..., O_CREAT | O_EXCL)` and `json.dump` leaves a 0-byte `.claim` file treated as alive forever, permanently deadlocking all waiting workers. Five unclosed `open(cf)` handles also risk `PermissionError` during `os.rename` on Windows.
    - **Clean fix:** Return `None` ("unknown, assume alive") when `/proc` is unavailable (or use `psutil`/OS APIs); write claims atomically via temp file + link/rename with an empty-file timeout; use `with open(...)`.

33. **Multi-GPU 4Pi pool deadlocks on reader error and races on `SharedMemory` resize**
    - **Where:** `simcode/processing/fourpi.py:627-628, 742-755, 813-838`
    - **What happens:** If `_reader_thread` fails, it appends the error to `reader_err` and exits without pushing anything onto `res_q`, causing the main thread to block forever in `res_q.get()`. If a later chunk exceeds chunk 0's byte size, `_ensure_shms` closes and unlinks all shared-memory segments while workers still hold open handles to them.
    - **Clean fix:** Push an explicit `('reader_error', tb)` message onto `res_q` on failure; size shared memory from the max chunk size upfront (or drain/close worker handles before resizing).

34. **DDP reducer deadlock when a rank has zero matched emitters**
    - **Where:** `simcode/intensity_solve/train_emitter.py:323-325`
    - **What happens:** When `len(ie) == 0`, `step_loss` returns `sum(p.sum() * 0.0 for p in raw_net.parameters())` without calling the DDP-wrapped `net(...)`, desynchronizing PyTorch DDP's autograd reducer across ranks.
    - **Clean fix:** Always run a valid (or coordinated dummy) pass through the DDP wrapper before `backward()`.

35. **File-I/O data-loss & OS-portability bugs (`runconfig.py`, `dataset.py`, `movie.py`, `run.py`, `compile.py`)**
    - **Where:**
      - `simcode/util/runconfig.py:72`: `json.dump(C, open(tmp, 'w')); os.replace(tmp, _CACHE)` replaces `sha256.json` *before* closing/flushing the handle (truncates on Linux, fails silently with `PermissionError` on Windows), and concurrent workers do unlocked read-modify-write.
      - `simcode/util/runconfig.py:218-227`: `files_are_the_models` checks legacy key `'v1net'` against canonical keys, so it vacuously returns `True` always.
      - `simcode/dataset.py:196-218`: `save_hdf5` atomically replaces `path`, then re-opens the *live* file in `'a'` mode to append `/drift` (non-atomic).
      - `simcode/io/movie.py:55-64`: `DcimgMovie.raw()` unconditionally calls Linux-only `os.posix_fadvise` and `os.preadv` (crashes on Windows/macOS) and never closes its `np.memmap`.
      - `simcode/run.py:274`: `redo=not a.claim` forces table rebuilds under `--claim 0 --redo 0` and *skips* table rebuilds under `--claim 1 --redo 1`.
      - `simcode/util/compile.py:84-95`: Broad `except Exception` catches real runtime bugs (shape errors, OOMs), permanently disables `torch.compile`, and runs `fn` a *second* time.
    - **Clean fix:** Use `with open(...)` before `os.replace`, write `/drift` inside the temp HDF5 before `os.replace`, guard `posix_fadvise`/`preadv` with `hasattr`, pass `redo=bool(a.redo)` in `run.py`, and restrict `maybe_compile` fallback strictly to compiler/Inductor/Triton exceptions on the first call.

---

## Medium Severity — Monkeypatches, Silent Overrides, Drift & Fragile Workarounds

### D. Monkeypatching, Env-Var Smuggling & Implicit Contracts

36. **`pipeline/run_with_overrides.py`: global monkeypatching of `__defaults__`, stdlib `argparse`, and module globals via `AUTO_WRAP`** **[prev review]**
    - **Where:** `simcode/pipeline/run_with_overrides.py:14-56`, `simcode/pipeline/process.py:51-60, 90`, `simcode/run.py:161-167, 193-195`
    - **What happens:** Passes pipeline overrides via a temp JSON file in `AUTO_WRAP`, then mutates `estimate_k.__defaults__`, `table.CROP`, `tile_of.__defaults__`, `in_crop.__defaults__`, stdlib `argparse.ArgumentParser.add_argument`, `config.model_sets()`, `acquisition.PRESETS`, and `acquisition.PX_NM` in memory—even though `simcode.run` already accepts `--crop`, `--pattern_frames`, and `--model <folder>` directly, and the training overrides are completely dead. Also, if `--config` re-runs a model whose short `name` collides with `models.json`, `run.py:161` silently skips registration and loads the wrong model.
    - **Clean fix:** Add `--pitch_px` to `simcode.run`, pass all settings as explicit parameters/flags, and delete `run_with_overrides.py` and `AUTO_WRAP`.

37. **Heavy post-construction monkeypatching of `J`, `sv`, `int_net`, `Fit`, `AcquisitionSim`, `IntensityUNetBase`, and `torch_psf`**
    - **Where:**
      - `simcode/processing/fourpi.py:51-55, 79-87, 91-93, 102-104, 111-120, 484` (mutates global TF32/cuDNN; attaches `J.vread_map`—which WLS mode silently ignores!—`J.lut`, `J.luts_angle`, `J.lut.spline.backend='sep'`, `sv.tab_lim`, `sv.coh_scale`, `sv.luts_angle`, `sv.K`, `sv.wins`, `sv.k2`, `int_net.linear_readout`, `int_net.dxy_sigma_scale`; instantiates unused `FourPiJointIntensitySolve` solely as a bag of attributes in `wls_free` mode)
      - `simcode/position_solve/fourpi.py:274, 379, 416, 478, 604` (dangling `self._ctx` holding GPU tensors on `self`, string sentinel `'per_frame'`, ambiguous `W.shape[1] == self.T` dispatch when `nA == T`)
      - `simcode/psf/__init__.py:128-142` (globally monkeypatches `torch_psf.psfzip.zstack_tif_bytes` at import, discarding Y spacing for non-square pixels)
      - `simcode/psf/beads.py:58-59` (reaches into `ZStackEstimator` private fields and overwrites `est.start`)
      - `simcode/pipeline/psf_fit.py:248-252` (sets dummy `F.GAM = 0.0` sentinel and monkeypatches `F.dip_tensor`, breaking `F.extras_json()`)
      - `simcode/detector/sim.py:43-46`, `simcode/simulate/multichannel.py:135-141`, `simcode/intensity_solve/train_emitter.py:279-280` (dynamically injects `rs.render_slice`, `rs.fast_scatter`, `lut.spline.backend='sep'`, `tmpl.psf.backend='sep'`)
      - `simcode/intensity_solve/train_loop.py:150-151` (monkeypatches `raw_net.pad_n_mult` even though `cudnn.benchmark=False` makes it a no-op)
      - `simcode/processing/front.py:134-144, 188-189` (smuggles private `_bgA`/`_p_map` through `ctx`, silently running `self.net(frames)` twice if absent)
    - **Clean fix:** Replace dynamic attributes with explicit constructor/method arguments and immutable config dataclasses; upgrade `torch-psf` pin and remove the `zstack_tif_bytes` monkeypatch.

38. **`simcode/run.py` re-enters `run_uncalibrated.main()` 3 times via re-serialized CLI argv strings, and `localization_pipeline.py` shells out + regex-scrapes stdout** **[prev review]**
    - **Where:** `simcode/run.py:53-55, 134-152, 230-262`; `simcode/pipeline/localization_pipeline.py:507-558`; `simcode/calibration/camera_maps.py:15-51`; `simcode/calibration/extract_tracks.py:7-102`
    - **What happens:** `run.py` re-serializes parsed CLI args back into string lists to invoke `run_uncalibrated.main()` three times and probes `estimate_k.__defaults__[0]` + fake dummy argv in `fixed_values()`. `localization_pipeline.py` shells out to `camera_maps.py`, `extract_tracks.py`, and `beads.py` and uses unchecked `re.search(...).group(1)` on printed stdout strings (`camera_maps.py:51` even strips the metric from its own JSON output).
    - **Clean fix:** Expose clean in-process Python stage functions returning structured dicts, keeping CLIs as thin wrappers.

---

### E. Silent Overrides, Ignored Arguments & Broken Invalidation

39. **`setups/fourpi.py:67` sets `polish_iters=5`, silently overriding per-architecture defaults (`0` for Option A, `3` for Option B)** **[prev review]**
    - **Where:** `simcode/setups/fourpi.py:67` vs. `simcode/processing/fourpi.py:311-325`
    - **Clean fix:** Default `polish_iters=None` in `FourPiSetup.DEFAULTS` and resolve architecture defaults when `None`.

40. **Broken & contradictory stage invalidation in `LocalizationPipeline`**
    - **Where:** `simcode/pipeline/localization_pipeline.py:46-53, 335-355, 371-376`; `simcode/pipeline/process.py:43-60`
    - **What happens:** (1) For `widefield`/`plain` (not `fourpi`), `stale()` invalidates *every* stage on *any* git commit change—contradicting the documented 4-rule contract and making stages permanently stale outside git. (2) `STAGE_SETTINGS['process']` omits `'movie'` and `'camera'`, so editing the movie does not invalidate `process` when `psf.file` is set. (3) `train.model` vs. `process.model` precedence is inverted between `training.py` and `_input_files`, and `_input_files` misses `psf.camera_maps`, `camera.*`, `registration.map`, `process.calib`, and all `fourpi.*` assets. (4) `process.wrap()` mutates `ds.c['process']['crop']` in place mid-stage so `run_config.json` disagrees with `config_resolved.json`.
    - **Clean fix:** Drop the blanket git-commit check, let each `Setup` declare its tracked settings and external input files, unify model precedence, and stop mutating `ds.c` in `process.py`.

41. **Widespread silently ignored arguments and falsy-zero bugs**
    - **Where:**
      - `simcode/detector/candidates.py:71-74` (`nms()` silently ignores `split_th`) & `simcode/detector/infer.py:55-56, 75-77` (`window_rows(out, rule='merge')` silently uses `(0.03, 0.5)` instead of `DEFAULT_RULE_KW` `(0.05, 0.6)`)
      - `simcode/simulate/live.py:125` (`int(a.get('halo') or 16)` silently overrides explicit `halo: 0` with `16`)
      - `simcode/detector/sim4pi.py:40-49, 171-174` (`is_fourpi(dict)` swallows `TypeError` and routes to widefield `SimWindow`; `Sim4Pi.__init__(..., **_)` silently drops unknown kwargs like `movie_frames`)
      - `simcode/position_solve/fourpi.py:82, 469, 536` (`wsd` and `crel` silently ignored; `mode='on'` ignores `o['xy0']`)
      - `simcode/intensity_solve/fourpi.py:190-198, 361` (`bg_start` ignores `A`/`stacked`; `solve_core` ignores `a_head`)
      - `simcode/intensity_solve/emitter_net.py:109-118` (`use_rn=True` with `rn2=None` silently feeds zeros instead of raising)
      - `simcode/position_solve/brightness_noise.py:73, 207, 224, 239` (`fast=True` ignored everywhere)
      - `simcode/processing/common.py:49-57` (`load_calib` ignores `dev` and crashes when `camera_maps` is `None`)
      - `simcode/processing/front.py:66` (`allow_neg_trough` parsed and ignored)
      - `simcode/detector/sim.py:28, 40` (`SimWindow.device` ignored; `acquisition.py`/`batches.py`/`psf_perturbation.py` hardcode `'cuda'`)
      - `simcode/dataset.py:388-389` (`window or 6` silently overrides explicit `0`)
      - `simcode/pipeline/localization_pipeline.py:149-157` (`nvidia-smi` failure silently pretends every GPU has `1e9` GB free)
    - **Clean fix:** Remove dead parameters, use explicit `is None` checks instead of `or`, fail fast on missing required inputs (`rn2`, `is_fourpi(dict)`), and make one single source of truth for merge defaults.

42. **Silent edge-case / truncation bugs in geometry, calibration & numerical routines**
    - **Where:**
      - `simcode/intensity_solve/emitter_net.py:127-128` & `fourpi_emitter_net.py:321-323, 548-550, 779-781`: Border-median background `b0` includes zero-padded out-of-FOV pixels (`valid` mask discarded in 4Pi), collapsing `b0` toward `0` near edges/corners and biasing intensity high.
      - `simcode/channels/front.py:36-51`: `nn_dist` fills masked entries with `far = 99.0` *before* `.min(1)`, silently capping any real nearest-neighbor distance $> 99$ px down to `99.0`!
      - `simcode/processing/common.py:65`: `region()` sizes the square crop using `x0 - X0` while ignoring `y0 - Y0`, silently dropping bottom `y` margin when `x0 < margin <= y0`.
      - `simcode/intensity_solve/irls.py:111, 133`: Float32 NNLS active-set loop uses `tol=1e-9` (100× below float32 machine epsilon) with no roundoff guard inside the loop, risking cycling to the 50-iter cap.
      - `simcode/intensity_solve/widefield.py:98-101`: `residual_excess_variance` averages standardized residuals over `T` frames without multiplying by $\sqrt{T}$, making `huber_tau=3.5` actually $3.5\sqrt{T} \approx 8.6\sigma$ and blind to single-frame cosmic rays/hot pixels.
      - `simcode/intensity_solve/templates.py:96-101` & `emitter_net.py:123`: `PSFTemplate` silently clamps `z` to `(0, 0.7)` µm and breaks on even `P` or `P > R`; `IntensityUNet` silently averages 4D `per_angle` templates (`g.mean(1)`).
      - `simcode/layers/blocks.py:7-13`: `PixelLayerNorm` disables autocast and casts weight to `x.dtype`, silently running `layer_norm` in `bfloat16` instead of `float32`, and crashes if `elementwise_affine=False`.
      - `simcode/processing/fourpi.py:557-580`: `unwrap()` clips shifted `z` to `±0.98 µm` (outside the `±0.6 µm` LUT!) and overwrites solutions without checking `chi2`.
      - `simcode/channels/registration.py:228-234, 572`: Silently truncates `NF % 600` frames and crashes on movies `< 600` frames; collapses per-pixel read-noise maps to a scalar median; omits `cy` in the affine diagnostic weight.
      - `simcode/plain/movie.py:13-50`: `PageStack` caches TIFF offsets by basename only (collides across folders) and memmaps raw bytes without verifying `compression == 1` or single-strip layout.
      - `simcode/calibration/insitu_scmos.py:132-143, 274, 293-296`: Single-pass accumulation uses un-updated nominal `o0_map` and scalar `v0`; `sigma_d_map` from chunk 0 leaks across split-half folds; `|y - o0_map| < 60` clips around `o0` instead of `o0 + bg`; post-hoc box-blur subtraction breaks the MAP objective.
      - `simcode/processing/pattern_estimation.py:242-245, 285, 328, 406-457, 520-522, 588-589`: Unweighted MAD inside WLS IRLS (`fit_steps`), `ddof=1` vs. `ddof=0` mismatch in `fit_step_drift`, half-bin shift for even `smooth` in `denoise_eps_with_drift`, crash on zero good blocks in `fit_eps`, uncentred sparse photon bins in `estimate_relmap`.
      - `simcode/processing/fourpi_pattern_phase.py:17-64, 98-148`: Unguarded `I3.mean(1)` division, arbitrary-order `np.unique` deduplication in `window_pairs`, silent NaN fallback to biased `m_median` in `repattern_xy`, piecewise-constant discontinuous `phase_field`.
    - **Clean fix:** Fix each guard/mask/normalization explicitly as detailed in the subsystem notes; add boundary unit tests.

---

### F. Cross-Modality Drift & Heavy Copy-Paste Duplication

43. **Cross-modality inconsistencies between TIRF (`IntensityUNet`) and 4Pi (`FourPi*IntensityUNet`)** **[prev review]**
    - **Where:** `simcode/intensity_solve/fourpi_emitter_net.py` vs. `simcode/intensity_solve/emitter_net.py` vs. `simcode/intensity_solve/fourpi.py`
    - **What happens:**
      - Variance floor on `sig0^2`: `1.0` in TIRF `linear_only` vs. `1e-6` in 4Pi Option A vs. `1e-6 * diag(S0)` in 4Pi K=7/K=3.
      - Read-noise default: `1.3396` (`VREAD`) in `intensity_solve/fourpi.py:26` vs. hardcoded `1.35` in `fourpi_emitter_net.py` and `train_fourpi_direct.py`.
      - Pixel weighting in baseline matched filter `w0`: TIRF uses data-adaptive `1 / (b0 + rn2 + 1)`; all 4Pi nets use `1 / (inc_pos + 0.003)` ignoring `b0` and `vread`, and none feed `vread` into U-Net inputs.
      - Off-diagonal Cholesky scaling in 4Pi nets scales diagonal by `exp(a_diag)` (down to `0.05×`) while scaling off-diagonals by *unscaled* baseline `L0_diag`, permitting severe ill-conditioning.
      - Stamp scatter determinism: widefield `AcquisitionSim` uses deterministic `int64` fixed-point accumulation while 4Pi `MultiChannelAcquisitionSim` uses non-deterministic float32 `scatter_add_`.
    - **Clean fix:** Align conventions across TIRF and 4Pi explicitly (after user decision per Scientific Discipline Rule #3) and share one `VREAD` constant, one Cholesky parameterization, and one deterministic scatter helper.

44. **3×–4× copy-paste duplication with subtle parameter drift across 4Pi networks, LUT builders, solvers, and processing** **[prev review]**
    - **Where:**
      - `simcode/position_solve/fourpi.py:119-264, 613-749`: Three LUT builders (`build_wcan_tables`, `build_mf_tables`, `build_k3_tables`) use inconsistent xy grids (`xr=3.5/2.5/2.0`, `hx=0.1/0.2`, `hz=0.005/0.01`) while `solve()` clamps `xy` to `±3.0` (hitting flat zero-gradient LUT borders beyond `±2.0`/`±2.5` px!). Three `solve_*` wrappers copy-paste two-phase logic, skip cache validation when `coh_scale`/`tau`/`ridge` change, and `solve_mf`/`solve_k3` default to `polish_iters=0` (relying on a first-order Taylor expansion across `±π` 4Pi fringes!).
      - `simcode/intensity_solve/fourpi_emitter_net.py:276-423, 509-645, 737-875`: ~80 lines of patch/splat/background/feature assembly duplicated 3×.
      - `simcode/processing/fourpi.py:420-531` vs. `789-926`: ~130 lines duplicated between single-GPU and multi-GPU paths (multi-GPU lacks disk-streaming, drops peak-VRAM telemetry, and serializes Stage E unwrap onto one GPU).
      - `simcode/intensity_solve/train_fourpi_direct.py` vs. `train_fourpi_emitter.py` vs. `refine_fourpi_real_12f.py`: Three drifted copies of the SIM/channel slope loss (different photon thresholds `150` vs. `250`), double-evaluation in `evaluate()`, unclamped `cx, cy` in `prepare_4pi`, and `FourPi24` full modulated intensity RMSE mislabeled as `rmse_inc`.
      - `simcode/detector/ddp.py` + `detector/train.py` vs. `intensity_solve/train_loop.py`: Two separate DDP + training loops with 10× different rank seed strides (`1000003` vs. `100003`), conflicting TF32 policies, and per-step GPU syncs in `detector/train.py`.
      - `simcode/simulate/batches.py:97-109, 159-238` & `simcode/simulate/multichannel.py:222-340, 491-586` & `simcode/simulate/fourpi_patches.py:44-55`: Duplicated batch builders (building and immediately discarding 2–3 PSF banks!), duplicated CPU/GPU emitter generators, and copy-pasted `kinetics()` sharing a hardcoded `20.0` frame cap bug.
    - **Clean fix:** Factor shared base classes / parameterized builders and delete superseded duplicate paths.

45. **Hardcoded `'cuda'` device assumptions and single-microscope magic constants (`108.33 nm`, `±0.58 µm`, `117/127 nm`)**
    - **Where:**
      - Hardcoded `'cuda'` (crashes on CPU or wrong GPU): `processing/pattern_estimation.py:147, 185`, `position_solve/brightness_noise.py:37`, `plain/simulate.py:30`, `simulate/acquisition.py:55`, `simulate/batches.py:37`, `simulate/psf_perturbation.py:13`, `intensity_solve/train_fourpi_emitter.py:57`, `intensity_solve/refine_fourpi_real_12f.py:652`, `intensity_solve/eval_crlb.py:244`, `intensity_solve/refine_real_12f.py:362`, `channels/front.py:55`, `channels/registration.py:216, 587`, `psf/__init__.py:146, 157, 180`
      - Hardcoded absolute Linux server path in library code: `simcode/detector/sim4pi.py:298` (`/mnt/data/dmdsf/...`)
      - Hardcoded `PX_NM = 108.33` corrupting 4Pi TensorBoard RMSE by ~18%: `simcode/detector/tb.py:10, 159`; also hardcoded in `refine_real_12f.py:172`, `processing/common.py:10`, `pattern_estimation.py:294`; hardcoded `(117, 127)`/`128`/`108.33` in `detector/sigma_scale.py:67, 84-85`; hardcoded `0.128` 8× in `simulate/multichannel.py`.
      - Hardcoded `z.clamp(-0.58, 0.58)` and `15×15` LUT ignoring configured `z_range`: `intensity_solve/fourpi.py:33, 269, 978`, `fourpi_emitter_net.py:440, 662`.
      - Hardcoded `9`/`-9` sentinel in `position_solve/fourpi.py:759-764` (`kin_start` breaks for `T > 9` or all-dark windows).
      - Hardcoded `2`-angle assumptions in `position_solve/pattern.py:27-43, 97-111`, `brightness_noise.py:118-119`, `position_solve/fourpi.py:394-398`, `intensity_solve/fourpi.py:246`.
    - **Clean fix:** Infer device from input tensors (or explicit `device` parameter); read pixel size, `z_range`, and angle layout from calibration/LUT metadata; move server paths out of library code.

46. **Broken/incomplete APIs, unsafe deserialization, and hidden side effects**
    - **Where:**
      - `simcode/intensity_solve/refine_real_12f.py:85, 114, 152-166, 377-378` & `refine_fourpi_real_12f.py:135-154, 216-231, 464-470`: Both refiners only penalize SIM phase bias on angle 0 (ignoring angle 1), ignore saved `info['wls']` / `info['p_joint']` from checkpoints, leave models in `.train()` after eval, and `refine_real_12f.py` calls `solve_triangular` inside autograd (violating the `ptxas`-free `forward_subst` convention) while `refine_fourpi_real_12f.py` caches `W`/`Bt` in `float16`.
      - `simcode/intensity_solve/irls.py:194-195` & `widefield.py:150-151`: 2D read-noise map `[H, W]` crashes when `B > 1`.
      - `simcode/intensity_solve/fourpi.py:869-870, 920-921`: Returns fake `o['nbr']` filled with `0`s and `-1`s instead of real neighbor indices (to fool `(nbr >= 0).sum(1)` count checks).
      - `simcode/intensity_solve/epoch_pool.py:222-243, 299-302`: Re-pins memory fresh every step for 9 tensors, and calls `fork_rng()` without `devices=[device]` (creating stray CUDA contexts on sibling GPUs under DDP).
      - `simcode/intensity_solve/train_emitter.py:151`, `eval_crlb.py:75`, `refine_real_12f.py:325`: Recompute WLS PSF stamps from scratch right after `wls(..., extra=True)` already computed them.
      - `simcode/pipeline/localization_pipeline.py:24-27, 75-84`: Mutates `os.environ` at import time and writes directories + repo-tree symlinks (`REPO/out/auto/`) inside `__init__`.
      - `simcode/setups/plain.py:14`: `PlainSetup.defaults()` eagerly imports `torch` during pure config loading; `plain/simulate.py:189` calls private `torch._standard_gamma`.
      - `simcode/config.py:65-77`: `model_folder` blindly prepends the model directory path to *every* non-empty string key in `model.json`; `is_model_folder` returns `True` for any `.json` file.
      - `simcode/util/config_dict.py:132-137, 164-172`: `clone()` aliases mutable objects inside lists/tuples, and `freeze()` leaves lists mutable.
      - `simcode/io/movie.py:110-122`: `Prefetch` permanently disables prefetching after a single cache miss.
      - `simcode/io/launch.py:23-32`: Leaks log file handles and orphans GPU child processes on `Ctrl-C`/`SIGTERM`.
      - `simcode/util/runconfig.py:341-352`: Windows `msvcrt.locking` times out after 10 seconds instead of blocking like POSIX `flock`.
      - `simcode/dataset.py:244-254, 291-292`: 3D schema silently flips to 2D if all `z` values are `NaN`; `_run_meta` checks only `pass1_0.npz` (missing crop if chunk 0 wasn't run).
      - `simcode/evaluation/frc.py:24-52, 61-80`: Duplicate `frc`/`frc_hann` implementations; truncates before 5-bin smoothing (zero-padding bias near Nyquist); crashes on empty halves.
      - `simcode/util/spatial_hash.py:18, 46, 55-58, 130`: Advertised `count()` function is missing; `qself=-1` sentinel accidentally indexes `loc[-1]` (excluding point `n-1`); coordinate overflow checks use stripped `assert` and run after multiplication.
      - `simcode/psf/__init__.py:189-218, 301-305, 427`: Opens/parses `psf.zip` up to 3× per `calib_psf` call; compares numeric state dicts via `json.dumps(..., sort_keys=True)`.
      - `simcode/psf/beads.py:49`: `holdout - 2` indexing silently maps `--holdout 1` to `-1` (last stack).
      - `simcode/psf/fourpi_polarization.py:49`: `pol.to(self.delta.dtype)` omits device transfer (crashes on CPU/CUDA mismatch).
      - `simcode/processing/run_uncalibrated.py:150-158, 218-222, 256-268`: `runtime.json` read-once/overwrite race across `--claim 1` workers; bare `except Exception` on `--intensity` JSON; redundant `pass2` stage duplicates all `pass2_est_*.npz` files on disk **[prev review]**.
      - `simcode/table.py:238-286`: `est2_is_copy` checks `'z_net'` so it always returns `False` on 2D runs; `np.load(..., allow_pickle=True)` for legacy drift dicts; `run.py`/`runconfig.py` use `torch.load(..., weights_only=False)`.
      - `simcode/simulate/fourpi_patches.py:76, 85-88, 128`: Keeps known-bad `eps_range=0.3` default (phase-leakage bug documented right in its own comment!) and omits `lam.clamp(min=0)` before `torch.poisson`.
      - `simcode/simulate/multichannel.py:382, 442-445, 486-487, 568`: `perturb()` uses the first cell's normalization for all cells; `z` unclamped into spline; dead `cxy[:, 3]`; random SIM params left in `scene` when `patterns=False`.
      - `simcode/setups/fourpi.py:179-210, 264-279`: Multi-GPU launcher bypasses `processing/fourpi.py`'s shared-memory pool; `pipe.torch_dev(6)` raises before CPU fallback; `FourPiPlainSetup.solve_kw()` defaults `zmax=0.6` vs. `TRAIN_DEFAULTS['zmax']=1.0`.
      - `simcode/util/drift.py:41, 91-108`: `version()` appends malformed `", git "` outside git repos; `zdrift_struct` zeros sparse blocks *before* Gaussian smoothing (biasing neighbors toward 0) and pulls in `pandas` solely for two `groupby.median()` calls.

---

## Low Severity — Dead Code, Stale References, Performance & Hygiene

47. **Dead modules, functions, columns, and bolted-on shims** **[partly prev review]**
    - **Dead modules/classes/functions:** `simcode/evaluation/metrics.py` (348 lines, 0 callers, also has unnormalized truncated-Gaussian bias and global `RNG`), `simcode/util/checkpoint.py` (0 callers in `simcode/`), `simcode/detector/ddp.py` (`Reducer`, `broadcast_module`, `allreduce_grads`, `Context.counts`), `simcode/intensity_solve/templates.py:a_maps`, `simcode/detector/candidates.py` (`EXTRA`, `_shift`, `_gate`), `simcode/simulate/simulator.py:Simulator.sample` (120 lines), `simcode/simulate/multichannel.py` (`emitters`, `candidate_patches`, unreachable `sim4pi.py` fallback loops), `simcode/pipeline/training.py:export_model`, `simcode/util/proctitle.py:auto`, `simcode/util/repeatable.py:upsample_bilinear2`, `simcode/util/drift.py:dme_grid`, `simcode/table.py:tile_of`, `simcode/channels/front.py:last_corner`, `simcode/intensity_solve/train_loop.py:137` (calls read-only `torch_backend()` and discards its return value!).
    - **Dead/duplicated disk output columns:** `pattern_solve.py:63-68` writes permanent-NaN `fringe_hy`/`B_hy`/`Klin_hy` and duplicates `q` as `chi2_hy` and `q_dof`; `processing/front.py:210-214` duplicates `I` as `phot_t` and writes all-zero `bzx`/`bzy`/`C`; `processing/fourpi.py:241, 543-544` allocates all-zero `ah` solely to output `cs=1.0`, hardcodes `on=True` even when `kin=True`, and mislabels `chi2_kin` as `chi2_free`.
    - **Dead solver scaffolding & legacy key sprawl:** Duplicate `B` column at index 3 of `p` and dense no-op `rows`/`okr` scaffolding in `position_solve/widefield.py`; dead `v1net*` double-spelling across `config.py`, `run.py`, `runconfig.py`; dead schema keys in `acquisition_config.py`, `setups/fourpi.py`, `plain/config.py`; `simcode/psf/fourpi_polarization.py` pre-0.7 `torch-psf` private-method fork.
    - **Stale references to deleted modules/docs:** `simcode.v1net`, `simcode.emitter.heldout`, `simcode/solve/*`, `simcode/util/optim.py`, `docs/AUTO_PIPELINE.md`, `docs/DESIGN_HISTORY.md`, and deleted `analysis/fourpi_plain/*` scripts across `pipeline/`, `setups/`, `plain/`, `processing/run_uncalibrated.py`, `position_solve/pattern.py`, and `intensity_solve/irls.py`.

48. **Performance & resource-hygiene workarounds**
    - **Unvectorized loops & per-iteration GPU syncs:** 625-iter Python GPU loop in `pattern_estimation.py:189-195`; 3,362-call Python loop in `fourpi_pattern_phase.py:23-34`; per-iter `bool(keep.all())` GPU sync in `position_solve/fourpi.py:584`; per-iter `bool(U.any())` sync + >10 GB dense `F.unfold` over all pixels in `detector/candidates.py:114-176`; per-step `float(lv.detach())` sync in `detector/train.py:226-232`; `x + b * 100000.0` batch-packing trick for `cKDTree` in `intensity_solve/fourpi.py:91-100`; double host-RAM copy in `channels/layout.py:92`; triple `regmap.inv` computation in `channels/front.py:63-68`; 16× redundant `calib_psf` builds in `detector/tb.py:118-123`.
    - **Non-unique `.tmp` files & leaked file handles:** Four separate atomic-write implementations (`io/work.py`, `util/checkpoint.py`, `util/config_dict.py`, `dataset.py`) use non-unique `path + '.tmp'` without cleanup on error; dozens of bare `json.load(open(...))`, `json.dump(..., open(...))`, `np.load(...)`, and `open('train.log', 'a')` leak handles (causing `PermissionError` on Windows when moving/replacing files).
    - **Minor numerical/defensive gaps:** `position_solve/widefield.py:172-191, 231-232` (guaranteed singular Hessian + DOF bias on on-through kinetic emitters; `0/0` NaN in `model_average` if all starts are `inf`); `intensity_solve/train_emitter.py:51 vs 156` (`fraction_slope` eval vs. loss filter drift) & `296` vs. `eval_crlb.py:241` (`4.0 px` vs. `8.0 px` isolated-spot radius drift); `detector/candidates.py:30-37` (`grid_from_output` assumes 3D, breaking `enable3D=False`); `pipeline/psf_stage.py:50` (`isnum` rejects negative focus starts like `'f-0.1'`); `pipeline/camera.py:47-66` (reads 2000 dark frames twice, hardcodes DMD offsets `99.3`/`100.0`, unguarded division by `k`); `intensity_solve/train_loop.py:190-285` (`NaN` initial `val_nll` permanently blocks `best_val`; rank 0 writes `last.ckpt` after `dist.barrier()`; TensorBoard mixes raw and EMA under `val/*`); `intensity_solve/emitter_net.py:75-82` & `fourpi_emitter_net.py` (5× copy-pasted `_tril` device cache instead of `register_buffer`).
