# `simcode/` Code Notes & Sloppy-Decisions Audit

This directory captures two outputs from a full read-only review of all **119 Python files** (24,272 lines, **1,072 `#` comments**) inside `simcode/`. No source code or comments were modified during this audit.

## Contents

- **[`workarounds.md`](workarounds.md)** — Focused checklist of all workarounds, monkeypatches, env-var smuggling, silent fallbacks, band-aid shortcuts, and legacy shims across `simcode/`.
- **[`slop_audit.md`](slop_audit.md)** — Full prioritized catalog of sloppy decisions, bugs, mathematical/physical shortcuts, cross-modality drift, and dead code across `simcode/`, with exact `file:line` references and principled clean alternatives.
- **Preserved comment insights (by subsystem)** — Every non-trivial `#` comment insight extracted so that `#` comments can later be removed without losing coordinate conventions, mathematical derivations, numerical stability reasons, hardware quirks, or format contracts:
  1. [`intensity_solve_and_position_solve.md`](intensity_solve_and_position_solve.md) — `intensity_solve/`, `position_solve/`, `experimental/`, `layers/`
  2. [`detector_and_simulate.md`](detector_and_simulate.md) — `detector/`, `simulate/`
  3. [`processing_channels_and_psf.md`](processing_channels_and_psf.md) — `processing/`, `channels/`, `psf/`
  4. [`pipeline_setups_and_plain.md`](pipeline_setups_and_plain.md) — `pipeline/`, `setups/`, `plain/`
  5. [`core_calib_eval_io_util.md`](core_calib_eval_io_util.md) — root `simcode/*.py`, `calibration/`, `evaluation/`, `io/`, `util/`

## Comment Census (`simcode/`)

| Subpackage | Files | Lines | `#` Comments | URLs in `#` | Linter Directives (`# noqa`) |
|---|---:|---:|---:|---:|---:|
| `_root` (`simcode/*.py`) | 5 | 1,197 | 28 | 0 | 0 |
| `calibration` | 4 | 798 | 53 | 0 | 0 |
| `channels` | 4 | 885 | 41 | 0 | 0 |
| `detector` | 14 | 2,416 | 85 | 1 | 0 |
| `evaluation` | 3 | 431 | 20 | 0 | 1 |
| `experimental` | 2 | 151 | 12 | 0 | 0 |
| `intensity_solve` | 17 | 6,441 | 273 | 0 | 0 |
| `io` | 4 | 397 | 10 | 0 | 0 |
| `layers` | 2 | 45 | 0 | 0 | 0 |
| `pipeline` (incl. `configs/`) | 19 | 2,317 | 112 | 0 | 0 |
| `plain` | 5 | 421 | 8 | 0 | 0 |
| `position_solve` | 5 | 1,547 | 76 | 0 | 0 |
| `processing` | 8 | 2,542 | 45 | 0 | 0 |
| `psf` | 3 | 706 | 47 | 0 | 1 |
| `setups` | 5 | 415 | 12 | 0 | 0 |
| `simulate` | 10 | 2,300 | 217 | 0 | 0 |
| `util` | 9 | 1,263 | 33 | 0 | 1 |
| **Total** | **119** | **24,272** | **1,072** | **1** | **3** |

*(Note: `simcode/pipeline/configs/1809_2.yaml` adds 6 YAML comments noted in `pipeline_setups_and_plain.md`.)*

### Special Comments Found Under the "External Issue URL Only" Policy

When `#` comments are eventually stripped from `simcode/`:

- **External issue-tracker URLs (`0`):** No `#` comment in `simcode/` links to an external bug/issue tracker.
- **Non-issue reference URL (`1`):**
  - `simcode/detector/unet.py:54`: `# https://distill.pub/2016/deconv-checkerboard/ reducing checkerboard artifacts` — a published Distill article explaining why nearest-neighbor upsampling + convolution is used instead of transposed convolution, not an external issue link.
- **Linter directives (`3`):**
  - `simcode/evaluation/metrics.py:13`: `# noqa (the one FRC implementation: simcode/evaluation/frc.py)` — suppresses import-after-constants (entire `metrics.py` module is currently unused).
  - `simcode/psf/__init__.py:459`: `# noqa: E402  registers the 'simcode.fourpi_polarization' extension` — intentional late import at EOF to avoid circular import while registering a `torch_psf` extension.
  - `simcode/util/compile.py:43`: `# noqa: F401  (inductor's CUDA backend)` — intentional `import triton` availability probe.
