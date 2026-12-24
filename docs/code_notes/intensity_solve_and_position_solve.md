# Comment Insights: `intensity_solve/`, `position_solve/`, `experimental/`, `layers/`

Preserved non-trivial insights from **361 `#` comments** across 26 files (`intensity_solve/`: 273, `position_solve/`: 76, `experimental/`: 12, `layers/`: 0). Zero `# noqa`/linter directives and zero URLs exist in `#` comments across these directories.

---

## `simcode/intensity_solve/` — Widefield (TIRF) & Shared Modules

### `emitter_net.py` (18 comments: ~10 substantive, ~8 trivial)
- **Linear-only mode (`linear_only=True`) spatial and scalar layouts (`L61–65`):**
  - Spatial inputs (`T + 5` channels, plus 1 if per-pixel read-noise variance is enabled): per-frame photon-normalized background-subtracted patch `[T]`, normalized subpixel `x` and `y` coordinate grids `[2]`, neighbor splat map and detector probability map `[2]`, peak-normalized own PSF template `[1]`, and optional $\log(1 + \text{read\_noise\_var}) / 3$ `[1]`.
  - Scalar bottleneck inputs (`2T + 3`): photon-normalized border-median background per frame `[T]`, subpixel offset `(dx, dy)` `[2]`, axial position `z` `[1]`, and photon-normalized baseline matched-filter intensity per frame `[T]`.
  - Design constraints in `linear_only=True`: no duplicate mean/linear image channels, no positive weight-modulation head, no learned background correction, no additive intensity offset, and diagonal covariance log-scale clamped to $\ge 0$.
- **Non-linear legacy mode (`linear_only=False`) layouts (`L70–71`):**
  - Spatial inputs (`2T + 7`, plus 1 if read noise is enabled): photon-normalized patch `[T]`, photon-normalized frame-mean patch `[1]`, mean-background-subtracted linear patch divided by 100 `[T]`, its frame mean `[1]`, coordinate grids `[2]`, neighbor maps `[2]`, peak-normalized PSF `[1]`, and optional scaled $\log(1 + \text{read\_noise\_var})$ `[1]`.
  - Scalar inputs (`T + 3`): photon-normalized border-median background `[T]`, subpixel offset `[2]`, and `z` `[1]`.
- **Unit-gain and constant-background-invariance projection (`L137–139, L147, L173`):**
  - Baseline linear filter $w_0$ is an inverse-variance-weighted positive matched filter normalized so $w_0 \cdot g = 1$ (exact unit gain on the PSF template $g$, avoiding negative-ring loss on defocused PSFs).
  - The learned signed residual filter $D_{\perp}$ is projected onto the orthogonal complement of $\mathrm{span}(g, \mathbf{1})$ via:
    $$D_{\perp} = D - (D B_2^T) W_2, \qquad B_2 = [g,\; \mathbf{1}], \qquad W_2 = (B_2 V^{-1} B_2^T)^{-1} B_2 V^{-1}$$
    Because $W_2 B_2^T = I_2$ identically, $D_{\perp} \cdot g = 0$ and $D_{\perp} \cdot \mathbf{1} = 0$, guaranteeing exact unit gain on isolated spots and exact invariance to additive constant background shifts.

### `epoch_pool.py` (4 comments: 2 substantive, 2 trivial)
- **Lazy map allocation (`L107`):** `WindowPool` defers allocating host buffers for frames, read-noise variance, detector background maps, and detector probability maps until the first `add_movies`/`add_windows` call so spatial dimensions `(H, W)` come from the incoming batch.
- **Window-ID ordering (`L255`):** In `movie_window_batches`, window IDs are indexed **start-major**: `fov + window_start_index * n_movies`.

### `eval_crlb.py` (2 comments: 1 substantive, 1 trivial)
- **Meaning of total-brightness-rescaled shape error (`L96`):** Rescaling each emitter's estimated frame-by-frame intensity vector so its window sum matches ground truth removes common-mode scale errors (e.g., from axial `z` or PSF-width mismatch) that cancel out in SIMFLUX lateral modulation/position estimation.

### `irls.py` (16 comments: 6 substantive, 10 trivial)
- **CPU subnormal float32 guard (`L46`):** PSF stamp tails $\le 10^{-12}$ are explicitly zeroed to avoid IEEE float32 denormal numbers, which cause severe slowdowns in CPU LAPACK / matrix solves.
- **Singular Cholesky retry (`L104`):** When a normal matrix remains numerically singular after the initial ridge, extra diagonal jitter ($10^{-3} \times \text{mean}(\text{diag})$) is added only to the failing systems in the batch.
- **Active-set NNLS sign convention (`L130`):** Residual gradient $r - A u$ equals $-\nabla_u L(u)$, so positive entries identify zero-clamped variables whose release lowers the quadratic objective.
- **Final-iteration KKT check (`L142–143`):** Dropping negative variables on the final iteration can already reach optimality (e.g., disjoint PSF stamps); KKT optimality (respecting free-sign background terms and float roundoff tolerance) is checked before issuing a non-convergence warning.
- **Geometry caching (`L186, L229`):** Stamp coordinates and rendered stamps are returned by `JointIntensityFit.fit` so downstream solves at identical positions reuse them without recomputation.

### `refine_real_12f.py` (35 comments: ~10 substantive, ~25 trivial)
- **Differentiable Cholesky covariance (`L56, L81, L90, L99, L140`):** A small diagonal floor keeps $\Sigma = L L^T$ positive definite while preserving gradients through $L$. The Gauss-Newton Jacobian has layout `[n, T, 3]` for `(x, y, total_brightness)`. A weak Gaussian prior toward the frozen detector's `(x0, y0)` prevents $2\pi$ SIM fringe hops; per-step and total displacement clamps stabilize unrolled iterations; marginal 2×2 inverse and log-determinant are written in closed form for autograd stability.
- **Cross-cycle real-data loss (`L146, L151, L154, L169`):** A smooth Huber-like clamp on squared Mahalanobis distance prevents rare blinking or molecule-swap outliers from dominating gradients. Opposite-cycle frozen detector positions serve as independent unbiased anchors; 8-bin SIM-phase mean residual penalizes phase-dependent bias. Single-cycle lateral precision is estimated as $\frac{1}{\sqrt{2}} \mathrm{RMS}(xy_A - xy_B)$.
- **4-cycle interior persistence protocol (`L235, L249, L259, L315`):** Consecutive 24-frame blocks form four $T$-frame cycles `(C0, C1, C2, C3)`. Pairs are matched between `C1` (cycle A) and `C2` (cycle B) and required to be present in `C0` and `C3` so cycles A and B are strictly interior ON cycles free of blinking-edge bias. For residual-WLS models, joint WLS is first run on all high-probability detections in the frame before extracting matched pairs.

### `sparse_gram.py` (15 comments: 1 substantive, 14 trivial)
- **Background polynomial patch layout (`L89`):** Gathered polynomial basis patches are indexed as `[K, n, S, S]` from the full image basis and permuted to `[n, K, S, S]`.

### `templates.py` (7 comments: 2 substantive, 5 trivial)
- **Detected vs. model photon convention (`L15`):** `RENDER = 41` px matches the simulator's PSF render support; `'detected'` photon labels equal model photons multiplied by the PSF energy sum inside this $41 \times 41$ support.
- **Detector head scaling (`L28`):** `DetectorNet.apply_output_scaling(raw)` returns `activations * output_scale`; dividing by `output_scale` recovers unit-scale activated head channels.
- *(Docstring note, `L115–116`):* Explicit forward substitution (`forward_subst`) avoids PyTorch's `torch.linalg.solve_triangular` autograd backward, which invokes a Triton kernel requiring `ptxas` on `PATH`.

### `train_emitter.py` (5 comments: 3 substantive, 2 trivial)
- **Separate `channels_last` detector copy (`L248, L260`):** Epoch-pool preparation uses a separate `channels_last` copy of the frozen detector so the original detector stays untouched and validation / per-step streams stay bit-identical.
- **Neighbor-splat training optimization (`L327`):** `IntensityUNet` evaluates only ground-truth-matched emitters while passing the full candidate set into neighbor splatting.

### `train_loop.py` (2 comments: 2 substantive)
- **CUDA backend policy (`L138`):** TF32 is enabled for Ampere+ speedups while `cudnn.benchmark` stays `False` because the per-step emitter count varies every batch (benchmarking would thrash).
- **Timing synchronization point (`L240`):** `mean_scalar(tr_nlls)` provides the GPU-to-CPU sync that finishes all queued steps right before recording wall-clock `dt` per step.

### `widefield.py` (7 comments: 4 substantive, 3 trivial)
- **Four-stage physics solver (`L158, L165, L175, L209`):** (1) Pass-0 NNLS IRLS with per-frame scalar background offset; (2) frame-symmetric empirical-Bayes excess-variance pixel weights; (3) unconstrained sparse WLS with background anchored to Pass-0's offset; (4) exact sandwich variance $\mathrm{diag}(A^{-1}(H^T W^2 V H) A^{-1})$.

---

## `simcode/intensity_solve/` — 4Pi Modules

### `fourpi.py` (30 comments: ~10 substantive, ~20 trivial)
- **Background & weight assumptions (`L227, L234–236, L431`):** One scalar background offset per `(frame, channel)` (not an affine plane). Pixel weights are frame-shared per channel (`nw = 1`); single and per-angle 4Pi spline LUTs are attached externally after construction.
- **VRAM frame-slicing (`L482`):** In `field_ls`, when unknowns exceed `1500` and `T > 1`, looping over independent time frames cuts peak VRAM 6× with bit-identical results.
- **PyTorch cuBLAS bug workaround (`L533`):** `field_windows` computes an elementwise outer product `(..., r, 1) * (..., 1, Q)` rather than a matrix multiply to avoid a PyTorch cuBLAS bug on dense batches.
- **Guaranteed-PSD sandwich (`L834`):** `_forward_field_cc` forms the per-emitter covariance as $X^T X$ where $X = L_M^T (\text{scale} \cdot D^{-1})$ so floating-point roundoff cannot break positive semi-definiteness.
- **Packed `IndexedSplines` layout (`L952, L981`):** Stacked 4Pi spline bank axes are `('angle', 'phase', 'channel')` (`phase = 0` incoherent, `1:3` coherent cosine/sine), permuted to `[nA, 4, k]`, evaluated with stride-0 broadcast along the angle axis.
- *(Docstring note, `L1038–1039`):* `block_nll` uses explicit forward substitution for the same `ptxas`-free Triton autograd reason as `templates.py`.

### `fourpi_emitter_net.py` (75 comments: ~18 substantive, ~57 trivial)
- **Variance & Cholesky parameterization (`L41, L57`):** `_extract_4pi_features` approximates pixel variance as $\mu_1 + 1.35\;\text{e}^2$. `_apply_chol_refine` left-scales rows of the baseline lower-triangular factor by $\exp(a_{\text{diag}})$ so the factor remains lower-triangular and SPD.
- **Biorthogonal projection invariants (`L188, L391–392, L456, L615, L848`):**
  - `FourPiIntensityUNet` (K=7): $D_{\perp} = D - (D B_t^T) W_t$ satisfies $D_{\perp} B_t^T = 0$ identically because $W_t B_t^T = I_7$, preserving exact unit gain on all 6 PSF basis components plus constant-background invariance.
  - `FourPi24IntensityUNet` (Option A, K=1): projects orthogonal to $\mathrm{span}(\text{inc}, \text{cr}, \text{ci}, \mathbf{1})$ so isolated spots have unbiased incoherent/coherent/background responses.
  - `FourPi3BasisIntensityUNet` (Option B, K=3): $D_{\perp} = D - (D B_{4,t}^T) W_{4,t}$ projects orthogonal to $[\text{inc}, \text{cr}, \text{ci}, \mathbf{1}]$ via $W_{4,t} B_{4,t}^T = I_4$.
- **Input layouts (`L255–259, L264, L352, L357, L493–496`):** Full U-Net spatial input concatenates photon-normalized patch `[T*C]`, photon-normalized frame-mean `[C]`, linear `(patch - b0)/100` `[T*C]`, its frame mean `[C]`, relative subpixel coords `[2]`, 3D neighbor splat `(prob_splat, z_nbr, dz_nbr, p_map)` `[4]`, and peak-normalized own PSF templates `(inc, cr, ci)` `[3*C]`; scalar context is `(norm(b0), subpixel_offset, z, channel_offset, norm(baseline_readout))`.
- **Legacy checkpoint dispatch (`L905`):** Checkpoints with `arch == 'fourpi_intensity_unet'` and no `wls_free` flag belong to the legacy `FourPiIntensityUNet_WLS`, not the WLS-free `FourPiIntensityUNet`.

### `refine_fourpi_real_12f.py` (34 comments: ~8 substantive, ~26 trivial)
- **State layout (`L64`):** 8-parameter state `[x, y, z, F, b0, b1, b2, b3]` (local `x, y` in px, `z` in µm, photon flux `F`, 4 per-channel background offsets).
- **Per-parameter Hessian scaling & IFT detach (`L74, L143, L147`):** Because axial 4Pi curvature $H_{zz} \sim 10^7\;\mu\text{m}^{-2}$ while photon curvature $H_{FF} \sim 10^{-2}$, Hessian damping must be per-parameter relative diagonal jitter (`1e-6 * diag(H)`), never an isotropic average. In the 1-step implicit-function-theorem update, $H_{\text{reg}}$ is detached for `solve(H_reg.detach(), g)` so near-zero residual gradients do not inject noisy $d(H^{-1})\,g$, while keeping $H_{\text{reg}}$ differentiable for `cov_xyz`.
- **Cross-cycle loss & 4-cycle selection (`L192, L207, L211, L319, L332, L342, L391, L748`):** Covariance floor `1e-2 * I` sets a 0.1 nm SD floor; opposite-cycle detector anchor normalizes by `[25 nm, 25 nm, 60 nm]`; 8 bins each for 4Pi axial phase and SIM lateral phase. Pairs are interior non-kinetic molecules present in all 4 cycles `(C0..C3)` with consistent `z` and brightness ratio in `(0.65, 1.55)`, batched per file so the 2D SIM wave-vector pair `k2` is uniform across each batch.

### `train_fourpi_direct.py` (15 comments: 2 substantive) & `train_fourpi_emitter.py` (8 comments: 1 substantive)
- **Zero-sync metric logging (`L122, L150` / `L105`):** Training losses return detached 0-dim GPU tensors so per-step updates do not force CUDA-to-CPU synchronization (read back only at log intervals via `mean_scalar`).

---

## `simcode/position_solve/`

### `brightness_noise.py` (3 comments: 1 substantive)
- **Covariance un-scaling (`L213`):** `estimate_scale` divides `Sn` by `a^2` to undo the scaling applied inside `widefield.solve_inputs` so `fit_ac` operates on the raw network covariance.

### `fourpi.py` (54 comments: ~6 substantive, ~48 shape tags)
- **3D LUT layout (`L117, L153, L155, L163, L289, L305`):** Per-angle LUTs have shape `[4 channels, 7 * 3 * K, nz, ny, nx]` where the 7 derivative channels are `(val, total dX/dY/dZ with co-moving window, PSF-only gx/gy/gz with fixed window)` across the 3 phase components `(inc, cr, ci)`. Legacy `self.tab` flattens all 4 channels into `[1, 84*K, nz, ny, nx]`.
- **Fixed-window first-order expansion (`L421`):** When evaluating a moving emitter through windows held fixed at prior $p_0$:
  $$A_{\text{fixed}}(\theta) \approx A(\theta) + \left(\frac{\partial A}{\partial \theta} - G(\theta)\right) \cdot (p_0 - \theta)$$
  with Jacobian $G(\theta)$ (the PSF-only derivative under a fixed window).
- **Conventions (`L416, L456, L458, L520, L557, L596`):** Readout index `0` is always the photon-normalized readout; per-channel residual background is shared across frames; non-finite LM steps are zeroed via `nan_to_num` so they reject cleanly; multi-start retains both best and runner-up (`second`) solutions.

### `pattern.py` (13 comments: ~10 lines / 3 substantive blocks)
- **2-angle backwards compatibility (`L32`):** `angle_index` checks whether $\le 2$ distinct wave-vector directions exist and retains the legacy $|k_x| < |k_y|$ rule when so.
- **2D P-spline angle-contrast map (`L46–53`):** `relmap` (`kind='bspline_angle_contrast'`) stores spatially varying orientation contrast $h(x, y) = (A_0 - A_1) / \overline{A}$ as a uniform cubic B-spline (fitted coefficients, not interpolated). Per-angle scaling factors are $g_0 = e^{+\delta/2}, g_1 = e^{-\delta/2}$ with $\delta = \log\!\left(\frac{1 + h/2}{1 - h/2}\right)$, preserving $g_0 / g_1 = A_0 / A_1$ and geometric mean $g_0 g_1 = 1$ (keeping window brightness $B$ invariant and global orientation ratio in `rel_s`; 2D TIRF only).
- **3+-orientation fringe lattice (`L131`):** `fringe_shifts` picks the wave-vector pair $(k_0, k_a)$ maximizing $|\det([k_0, k_a])|$ for well-conditioned 2D fringe shifts.

### `widefield.py` (6 comments: 0 substantive — banners/shape only)

---

## `simcode/experimental/` & `simcode/layers/`

### `experimental/resid_wls.py` (12 comments: 4 substantive, 8 trivial)
- **Tensor layouts (`L35, L46, L49`):** Spatial input `[3T + 4]` = `[standardized WLS residual (T), photon-normalized isolated signal (T), photon-normalized neighbor signal (T), peak-normalized PSF (1), log1p(excess_variance_ratio) (1), dx (1), dy (1)]`. Scalar MLP input `[5T + 3]` = `[norm(I_wls) (T), log(sig_wls) (T), norm(bg_t) (T), subpixel_offset (2), z (1), log1p(variance_inflation_factor) (T), overlap_ratio (T)]`.
- **Unit-gain invariant (`L128`):** Projecting the residual pixel filter $D_t$ orthogonal to the PSF template ($D_t \cdot g = 0$) guarantees exact unit intensity gain on isolated emitters.
