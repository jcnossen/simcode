# Comment Insights: `detector/` and `simulate/`

Preserved non-trivial insights from **302 `#` comments** across 24 files (`detector/`: 85, `simulate/`: 217).
- **Linter directives (`# noqa`):** None.
- **URLs in `#` comments (1 non-issue reference):** `simcode/detector/unet.py:54` cites `https://distill.pub/2016/deconv-checkerboard/` (Odena et al., *Distill* 2016) to justify nearest-neighbor upsampling + convolution over transposed convolution.

---

## `simcode/detector/`

### `bn_recal.py` (1 substantive)
- **Disjoint calibration seed (`L33`):** `DEFAULT_SEED = 91170001` was chosen to be disjoint from m1809 training seeds (`2026112x + 1000 * k`), validation seeds (`+7`), and earlier calibration seeds (`777001`, `791113`).

### `candidates.py` (6 substantive)
- **Single batched unfold (`L114`):** Neighborhood geometry `(x, y, z, mean lateral variance, axial variance, candidate mask, candidate probability)` is stacked and unfolded in one `float32` `F.unfold` call `[B, 7, (2R+1)^2 - 1, H, W]`.
- **Deterministic tie-breaking (`L125, L145`):** Higher probability `p` wins; exact ties break by smaller linear pixel index. Row-major neighbor order combined with `torch.max` returning the first maximum guarantees exact tie-breaking without sorting.
- **Parallel greedy seed invariant (`L132, L156`):** A candidate becomes a cluster seed once no unassigned linked neighbor has a higher `(p, -linear_id)` key; seeds claim all linked candidates; any candidates remaining after `iters` become singleton clusters.
- **Float32 index range limit (`L161`):** Per-batch local pixel indices are cast to `float32` for `F.unfold`, which is exact only for $H \cdot W \le 2^{24}$ (`16,777,216`).

### `ddp.py` (2 substantive)
- **Rank seed stride (`L39`):** `RANK_SEED_STRIDE = 1000003` (prime) separates per-rank simulation seeds without colliding with the per-step golden-ratio stride (`0x9e3779b1`).
- **NCCL timeout (`L59`):** 2-hour `init_process_group` timeout prevents non-zero ranks from timing out while waiting at the next collective during rank-0 validation and TensorBoard logging.

### `gmm_loss.py` (~8 substantive, ~19 trivial/commented-out)
- **Provenance & layouts (`L1, L12–14, L52–53, L112–113`):** Ported from `smlmtorch/nn/gmm_loss.py` (diagonal Gaussian mixture loss). Features are `[B, T, 1 + 2*num_gaussians, H, W]`; targets are `[B, T, max_spots, 1 + num_gaussians]` where column 0 is the active-emitter binary mask.
- **Constants & clamps (`L18, L34, L82–86, L122–125`):** The Gaussian mixture log-density omits $-\tfrac{1}{2}\log(2\pi)$ per dimension (whereas the count term includes it). `gmm_components == 0` uses all $H \cdot W$ pixels. Stability clamps: $\sigma \ge 10^{-10}$, $p \ge 10^{-20}$, Poisson-binomial count variance $\sum p(1 - p) \ge \epsilon$ (`1e-8`). Count loss uses a Gaussian approximation $\mathcal{N}(\sum p, \sum p(1-p))$ to the Poisson-binomial distribution.
- **Top-K normalization order (`L95–97`):** Top-K mixture truncation activates only after $\text{mean}(p) < 0.1$ (so random initialization uses the full mixture), and `logprob_norm` is normalized over **all** pixels *before* taking top-K so background pixels still receive downward gradients.

### `model.py` (4 substantive, 2 trivial)
- **Head layout & initialization (`L57–58, L75, L82, L91`):** Output channels `[1 + 2*n_head]` are ordered `[p, mu_x, mu_y, (mu_z), mu_bg, mu_N, sigma_x, sigma_y, (sigma_z), sigma_bg, sigma_N]` (`bg_ix = len(names)`). Conv layers use Kaiming normal weights and zero bias to match legacy `LocalizationModel.weight_init`. `base_modules = ('unet_shared', 'unet_combiner', 'output_heads_layer_main')` defines stage-1 checkpoint names.
- **Sigma floor (`L108`):** Adds `+1e-3` in normalized `[0, 1]` scale before multiplying by `output_scale` (DECODE stability trick).

### `prefetch.py` (5 substantive, 1 trivial)
- **Parent-death termination (`L78, L96`):** Uses Linux `prctl(PR_SET_PDEATHSIG, SIGTERM)` plus an immediate `os.getppid() != ppid` check so workers die if the trainer is killed abruptly.
- **CUDA IPC lifetime constraint (`L116–117, L124`):** Finished workers intentionally stay alive sleeping (with `q.cancel_join_thread()`) until `SIGTERM` from `Stream.close()` or parent death because the consumer may still hold CUDA IPC tensors allocated by the worker. Setting the `stop` event unblocks workers stuck on `q.put` before `SIGTERM`.
- **Spawn thread-limit inheritance (`L155`):** Parent temporarily sets OpenMP/MKL/OpenBLAS/NumExpr thread env vars and ignores `SIGINT` across `Process.start()` so workers inherit thread limits before importing `torch`/`numpy` and leave `Ctrl-C` handling to the trainer.

### `sigma_scale.py` (3 substantive, 1 trivial)
- **Binning & fallback (`L23, L93, L169`):** `FOURPI_EDGES` bins detections by total window photons summed over all 4 channels. Only position uncertainties `(sx, sy, sz)` are calibrated (detection network predicts total window photons only). Photon bins with `< 50` matched emitters interpolate/clamp their scale factor from neighboring populated bins.

### `sim.py` (6 substantive)
- **Window indexing & step seeds (`L38, L112, L124, L126`):** `self.mid = 1` provides one full `T`-frame blinking context window before the first supervised window. Step seed `(seed + 0x517cc1b7 + step * 0x9e3779b1) % (1 << 63)` uses an odd 32-bit golden-ratio stride so both 64-bit CPU seeds and low 32-bit CUDA RNG seeds vary cleanly and reproduce bit-exact training across resume. With `render_slice`, `t0 = mid * T + start` indexes full simulated arrays (`phot`, `onf`) while `r0 = t0 - render_slice.start` indexes sliced rendered arrays (`frames`, `bg`, `psf_sum`).
- **Label fields (`L146, L152`):** `bgi` (`[n, T]`) is per-frame background at each emitter's rounded pixel; `rn2` (`[n]`) is per-pixel read-noise variance in $\text{e}^2$; `psf_sum` (`[n, T]`) is the ratio of photons inside the $R \times R$ render support to model-total photons.

### `sim4pi.py` (6 substantive, 11 trivial)
- **Registration warp & background sum (`L68, L132, L172`):** Optional `psf_angle1` provides the photoselected PSF for SIM angle 1. `register_stack` warps channels `1..C-1` in one batched `F.grid_sample` (`B * (C - 1) * T`), leaving channel 0 unwarped as the reference frame. Background labels are always the registered sum across all channels regardless of `'sum'` vs `'stacked'` network input mode.
- **Photoselected 4Pi PSF pairing (`L296–297, L300–301`):** Photoselected per-angle 4Pi PSF (`NPC_pol_angCt_a0/a1`) must be paired with inter-angle 4Pi phase offset $\delta = 2.846^\circ$ and coherence `1.2209` (older $-13.9^\circ$ absorbed the unmodeled photoselection). Per-channel background log-ratios $\log(\text{angle}_1 / \text{angle}_0)$ pair polarization 0 with channels `(0, 2)` and polarization 1 with channels `(1, 3)`.

### `tb.py` (6 substantive, 1 trivial)
- **CRLB photon basis & head indexing (`L10, L53, L63, L68, L119, L134, L136`):** Widefield CRLB always uses **model-total** photons (`N_model`) because `calib_psf` is normalized to model-total photons even when training on `'detected'` photon labels. Standard deviation for parameter `i` lies at output column `1 + (n_base + n_int) + i`. Unsupported PSF calibrations skip CRLB scalars rather than aborting training.

### `unet.py` (2 substantive)
- **Provenance (`L1, L54`):** Ported verbatim from `smlmtorch/nn/unet.py` for checkpoint compatibility; decoder uses nearest-neighbor upsampling + convolution (per Odena et al., *Distill* 2016) to avoid checkerboard artifacts.

---

## `simcode/simulate/`

### `acquisition.py` (~48 substantive, ~17 trivial)
- **Presets (`L69–74, L79–83`):** `'wide'` draws every setting where `'0.5nM'` and `'2.5nM'` differ independently per FOV (`k` as a convex combination; angle ratios as `(a, 2 - a)`). `GENERIC` defines pass-2 generic illumination-pattern draw ranges (pitch, angles, frame-to-slot permutations, modulation depth, power factors).
- **Height & PSF support conventions (`L127–128, L133, L140–141, L147–148`):** When a calibration provides `emitter_z_quantiles_um`, heights are sampled from its inverse CDF (clipped to `emitter_z_range_um`), the spline render range expands to cover it, and the analytical TIRF brightness decay factor is disabled (`1.0`) to avoid double-counting height-dependent brightness. PSF render ROI is $41 \times 41$ px because ~19% of real PSF energy lies outside $11 \times 11$ and ~8% outside $21 \times 21$. `gt['psf_sum']` records the fraction of model photons landing in the $R \times R$ render support before FOV cropping.
- **Camera maps & PSF jitter bank (`L151, L154–156, L162–163, L172, L709`):** Per-pixel read-noise maps come from the calibration when present, else the preset `.npz`, tiled periodically when `H` or `W` exceeds the measured patch so all original crop origins stay reachable. PSF jitter bank holds the nominal PSF plus `npsf - 1` perturbed copies (defaults: width $\pm 3\%$, focus $\pm 15\;\text{nm}$, Zernike $0.008$ waves), deterministically seeded with `1234 + seed`. Camera error model adds static per-pixel offset error (`0.3` ADU std) and per-FOV gain error (`1%` std).
- **Structures, kinetics & background (`L190–193, L201–202, L219–221, L252, L333, L345, L522–528`):** Filament length density is held constant at `0.22 px / px^2` so structure density is FOV-size invariant. Heavy on-time tail mixtures rescale start rate by $1 / (1 - f + f \cdot m)$ to preserve mean ON density. Close-pair curriculum places half of partners at `1.5–2.5 px`, 30% aligned with a pattern wave vector (`+0.021 rad`). Structured background combines coarse ($\sigma = 8$ px) and PSF-scale fine ($\sigma = 2.5$ px, matched to measured `0.28–0.54` ph std) static fields plus optional illumination-envelope modulation.
- **Deterministic GPU stamp scatter (`L603, L636`):** Overlapping PSF stamps accumulate deterministically on GPU without sorting by scaling by $2^{20}$, rounding to `int64` (associative atomic addition), and dividing back by $2^{20}$. `render_slice` restricts rendering to active window frames and emitters with non-zero on-fraction in those frames.

### `batches.py` (~22 substantive, ~2 trivial)
- **TIRF height range (`L38–41`):** `Z_RANGE_UM = (0.0, 0.3)`: at `0.3 um` with `82 nm` TIRF decay depth and `55 nm` median height, excitation drops to `5%` and collected PSF fraction to `0.58`, leaving $< 40$ window photons (undetectable).
- **Background, bright tail & multi-calib mixing (`L46–47, L90–92, L115–122, L154, L161–164, L178, L210, L229, L241–242`):** Default background range is `1.0–30.0` e⁻/px/frame (log-uniform); `BRIGHT_TAIL` gives 10% of emitters log-uniform `2000–20000` fully-on window photons (times TIRF factor). Multi-calibration training picks one calibration uniformly per batch and shares one `Simulator` + PSF bank across presets using the same calibration. Global `photon_scale` is applied last. In `paper=True`, window photon medians are `450` (`0.5nM`), `800` (`2.5nM`), or log-uniform `[450, 800]` (`wide`); `wide` encodes background mode as `0 = flat (20%)`, `1 = struct (30%)`, `2 = fluct (50%)`.

### `fourpi_patches.py` (6 substantive, 7 trivial)
- **Nominal 4Pi SIM constants & phase leakage (`L24, L32–33, L51, L85–87, L89, L104`):** Nominal frequencies `K_PAT = (3.839, 3.851)` rad/px (MT; NPC is `3.826 / 3.845`); frame angles `(0, 0, 0, 1, 1, 1)`; per-angle phase offsets `(0, -12 deg)`; non-through kinetics split 50/50 start-only vs end-only. Setting `eps_range = pi` is critical so pattern phase at patch center is arbitrary—the legacy `0.3 rad` default leaks a pattern-phase position cue that breaks generalization on real movies. `doff` (`[n, 4, 2]`) holds sub-pixel fractional channel registration offsets with channel 0 pinned to 0.

### `live.py` (6 substantive, 1 trivial)
- **Label rule, grad mode & halo (`L47, L83, L93, L124, L130, L147`):** Label eligibility matches DECODE's `PhotonFilter` (`inside & (onf >= min_on) & (phot >= threshold)`). `packets()` exits `torch.no_grad()` before yielding so the trainer builds autograd graphs. Detector trains with `halo=0` and pass-1 emitter with `halo=16` around a `64x64` supervised crop. `SimLive.bg_range` is per 6-frame window sum (`6 * per_frame_bgr`).

### `multichannel.py` (~15 substantive, ~38 trivial)
- **Packed 4Pi spline evaluation (`L142, L154, L170, L180–183, L364, L410, L434–461`):** Named cells `'MT'`/`'NPC'` load from `fourpi_sf_cells(work)`. All `(n_psf, n_angles, C, 3_phase)` splines are packed into one `IndexedSplines` bank evaluated with stride-0 broadcast; coherent 4Pi image is `inc + cos(Phi + delta_a) * cr - sin(Phi + delta_a) * cim`. Coordinates are generated on CPU to avoid CUDA-CPU syncs.
- **NPC geometry & photoselected background (`L303, L389, L395, L524–545`):** NPCs at `2.3 / um^2`, 16 sites per pore (two 8-fold rings separated by `50 nm` axially, radius `53.7 nm`, twisted `0.12 rad`). Photoselected background scales angle-0 channels by $e^{-0.5 a\,\text{lr}}$ and angle-1 by $e^{+0.5 a\,\text{lr}}$. `ksum` models $K$ summed windows with $K \cdot \text{bg}$, $\sqrt{K} \cdot \text{rn}$, $K \cdot \text{offerr}$.

### `scenes.py` (4 substantive)
- **Contract (`L17–22, L39`):** `target_frame = None` denotes whole-window targets; `z_px(scene, z_um)` converts height in µm to network pixel units relative to focus; every GT row spans all `T` frames.

### `simulator.py` (~20 substantive, ~25 trivial)
- **Event windowing & pattern-error geometry (`L25–37, L79, L122, L134–144, L176`):** Steady-state blinking over `[-4*tau, T]` draws `dens * area * (T - t_lo) / tau` events. Step intensity jitter `±10%` matches measured setup variation. A common per-angle phase error $e_a$ acts as a global pattern translation $D = K^{-1} e$ (since $k_a \cdot D = e_a$), shifting apparent emitter positions in the estimated pattern frame. `patt` / `patt_est` columns are `[kx, ky, phase, depth, relint]`.

### `targets.py` (4 substantive, 2 trivial)
- **Target masks & scaling (`L34, L42, L77, L83`):** `dontcare` excludes dim-carpet emitters from positives and ignores their pixel in negative loss; `detector_targets` converts upsampled grid offsets back to native pixels (`off / up`); `per_fov=True` in `gt_nn` avoids an $O(N^2)$ batch-wide distance matrix. *(Note: `L42`'s float32 tie-break trick is broken — see `slop_audit.md`.)*
