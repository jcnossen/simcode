"""Self-contained training example for the unified linear-only SIMCODE IntensityUNet.

All simulation, model, and optimizer parameters are defined directly in Python below so you can
inspect every knob in one place and adapt it to anything from a single 6-8 GB laptop GPU up to a
multi-GPU workstation.

What happens at each training step:
  1. Live GPU simulation generates a batch of modulated SIM (or 4Pi-SIMFLUX) 6-frame windows using
     the calibrated B-spline PSF, blinking emitters, structured background, and sCMOS read noise.
  2. A frozen DetectorNet runs on those windows (under bf16 autocast) to produce candidate detections
     (x, y, z, sigma) and the probability map p_map.
  3. Hungarian matching pairs detections to ground-truth emitters (within 1 px xy / 0.5 um z).
  4. IntensityUNet extracts a P x P patch around each matched emitter, builds the neighbor splat map
     from all other candidates, and predicts:
       - D_orth: a signed per-frame spatial filter projected strictly orthogonal to span(PSF, 1)
                 so the readout  I = <w0 + D_orth, y - b0>  has exact unit gain (1.000) and zero
                 nonlinear brightness shrinkage at every brightness;
       - L:      a lower-triangular Cholesky covariance factor with diag(L) >= sig0 (exact
                 shot+read noise CRLB floor).
  5. Loss = full-covariance Gaussian NLL(I - I*, L) + w_slope * (modulation_slope - 1)^2,
     updated with AdamW + cosine LR schedule + EMA tracking + atomic last.ckpt saving.

Usage (single laptop or desktop GPU):
    python examples/train_intensity_unet.py --mode tirf --out ./runs/tirf_demo
    python examples/train_intensity_unet.py --mode fourpi_3 --out ./runs/fourpi_k3_demo

Usage (multi-GPU DDP, e.g. 3 x RTX 3090):
    torchrun --nproc_per_node=3 examples/train_intensity_unet.py --mode tirf --batch 48 --steps 20000
    torchrun --nproc_per_node=3 examples/train_intensity_unet.py --mode fourpi_3 --batch 16 --steps 30000
"""
import argparse
import json
from pathlib import Path

from simcode.intensity_solve.train_loop import run_intensity_training


# =============================================================================
# 1. HARDWARE & TRAINING SCHEDULE (defaults fit comfortably on a 6-8 GB laptop GPU)
# =============================================================================
MODE = 'tirf'          # 'tirf' | 'fourpi_24' (Option A, 24 scalars) | 'fourpi_3' (Option B, K=3 inc/cr/ci)

# Batch size PER GPU (effective batch = BATCH * world_size):
#   Laptop GPU (6-8 GB):  BATCH = 4..8   (~3-5 GB VRAM)
#   Desktop 24 GB GPU:    BATCH = 16..48 (~12-22 GB VRAM for TIRF; 16-32 for 4Pi)
BATCH = 8
VAL_BATCH = 8
VAL_BATCHES = 8
FOV_SIZE = 64          # simulated FOV width & height in pixels (can lower to 48 on tiny GPUs)

STEPS = 20000          # TIRF: 20_000 (or 2_000 for a quick laptop smoke test); 4Pi: 30_000
LR = 4e-4              # peak learning rate (use 3e-4 for 4Pi)
MIN_LR = 1.5e-5        # cosine decay floor
WARMUP = 400           # linear warmup steps (500 for 4Pi)
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 2.0
EMA_DECAY = 0.995      # exponential moving average weight decay (0 disables EMA)
W_SLOPE = 5.0          # weight on modulation / channel-ratio slope anchor (target = 1.0)
SEED = 20261210

LOG_EVERY = 250        # validation + console/JSON log cadence
CKPT_EVERY = 500       # atomic last.ckpt save cadence (safe to Ctrl-C and resume)
SAVE_EVERY = 2000      # periodic standalone .pt weight export cadence


# =============================================================================
# 2. UNIFIED LINEAR-ONLY INTENSITY U-NET ARCHITECTURE
# =============================================================================
# Identical 2-level residual patch U-Net core for TIRF and 4Pi:
#   - linear_only=True : NO additive dI_add offset, NO redundant wmap/dbg heads,
#                        strict diag(L) >= sig0 CRLB floor during training
#   - simple_in=True   : single normalized patch input norm_photons(pt - b0)
TIRF_MODEL = dict(
    T=6,               # pattern frames per window (2 orientations x 3 phase steps)
    P=21,              # patch size in pixels (21 x 21)
    ch=64,             # base U-Net channels (use 32 for an even lighter ~700k-param laptop model)
    bf16=True,         # bfloat16 autocast for U-Net convs (disable on pre-Ampere GPUs without bf16)
    use_rn=True,       # feed per-pixel sCMOS read-noise variance map rn2 into w0, sig0, and U-Net
    linear_only=True,  # strictly linear orthogonal readout I = <w0 + D_orth, y - b0>, diag(L) >= sig0
)

FOURPI_MODEL = dict(
    T=6,               # pattern frames per window
    C=4,               # 4Pi interferometric channels (s/p x 2 cavities)
    P=15,              # patch size per channel (15 x 15)
    ch=64,             # base U-Net channels (2.85M params at ch=64; ~720k at ch=32)
    bf16=True,
    linear_only=True,  # strictly linear readout, zero dI_add shrinkage, diag(L) >= sig0
    simple_in=True,    # single normalized patch input norm_photons(pt - b0)
)


# =============================================================================
# 3. SIMULATOR & FROZEN DETECTOR PATHS (edit to point to your local model/PSF files, or pass
#    --base / --sigma-scale / --calib / --live; these defaults are not shipped with the repository)
# =============================================================================
# TIRF wide-density preset (0.5 nM - 2.5 nM DNA-PAINT, calibrated B-spline PSF)
TIRF_PATHS = dict(
    base='models/wide36/detector.pt',          # frozen 6-frame DetectorNet weights
    sigma_scale='models/wide36/sigma_scale.json',
    calib='models/calib/calib_z0700.psf.zip',  # calibrated B-spline PSF + sCMOS camera maps
    live='models/wide36/live_wide36.args.json',
    label_min=200.0,                           # minimum detected window photons for matched GT labels
    p_joint=0.5,                               # detection probability threshold
)

# 4Pi-SIMFLUX unified preset (angle-dependent 4Pi B-spline PSFs + frozen 4Pi DetectorNet)
FOURPI_PATHS = dict(
    base='models/fourpi/detector.pt',
    sigma_scale='models/fourpi/sigma_scale.json',
    live='models/fourpi/live_4pi_unified.json',
    label_min=150.0,
    p_nb=0.3,                                  # neighbor splat candidate threshold
    p_joint=0.5,                               # matched target threshold
    coh=1.0,                                   # 4Pi interference coherence scale in simulator
    vread=1.14 ** 2 + 0.2 ** 2,                # default read-noise + offset-error variance (e^2)
)


def build_config(mode, out_dir, batch=None, steps=None, ch=None, size=None, no_bf16=False, resume=True):
    """Assemble the complete config dict consumed by run_intensity_training()."""
    if mode == 'tirf':
        model = dict(TIRF_MODEL)
        if ch is not None:
            model['ch'] = int(ch)
        if no_bf16:
            model['bf16'] = False
        return dict(
            arch='intensity_unet',
            title='int example-tirf-lin',
            out=str(out_dir),
            seed=SEED,
            batch=BATCH if batch is None else int(batch),
            val_batch=VAL_BATCH if batch is None else min(VAL_BATCH, int(batch)),
            val_batches=VAL_BATCHES,
            size=FOV_SIZE if size is None else int(size),
            halo=0,
            photon_label='detected',
            steps=STEPS if steps is None else int(steps),
            lr=LR,
            min_lr=MIN_LR,
            lr_schedule='cosine',
            weight_decay=WEIGHT_DECAY,
            warmup=WARMUP,
            grad_clip=GRAD_CLIP,
            w_slope=W_SLOPE,
            ema_decay=EMA_DECAY,
            log_every=LOG_EVERY,
            ckpt_every=CKPT_EVERY,
            save_every=SAVE_EVERY,
            prefetch_workers=0,
            resume=bool(resume),
            model=model,
            **TIRF_PATHS,
        )

    if mode in ('fourpi_24', 'fourpi_3'):
        arch = 'fourpi_24_unet' if mode == 'fourpi_24' else 'fourpi_3_unet'
        model = dict(FOURPI_MODEL)
        if ch is not None:
            model['ch'] = int(ch)
        if no_bf16:
            model['bf16'] = False
        return dict(
            arch=arch,
            title=f'int example-{mode}-lin',
            out=str(out_dir),
            seed=SEED,
            batch=BATCH if batch is None else int(batch),
            val_batch=VAL_BATCH if batch is None else min(VAL_BATCH, int(batch)),
            val_batches=VAL_BATCHES,
            size=FOV_SIZE if size is None else int(size),
            halo=0,
            photon_label='detected',
            steps=STEPS if steps is None else int(steps),
            lr=3e-4,
            min_lr=MIN_LR,
            lr_schedule='cosine',
            weight_decay=WEIGHT_DECAY,
            warmup=500,
            grad_clip=GRAD_CLIP,
            w_slope=W_SLOPE,
            ema_decay=EMA_DECAY,
            log_every=500,
            ckpt_every=CKPT_EVERY,
            save_every=2500,
            resume=bool(resume),
            model=model,
            **FOURPI_PATHS,
        )

    raise ValueError(f'Unknown mode {mode!r}: expected "tirf", "fourpi_24", or "fourpi_3"')


PATH_ARGS = dict(base='--base', sigma_scale='--sigma-scale', calib='--calib', live='--live')


def check_paths(cfg):
    """Stop with a clear message when a model / calibration file of the config does not exist."""
    from simcode import config
    missing = []
    for key, flag in PATH_ARGS.items():
        path = cfg.get(key)
        if not path:
            continue
        found = config.resolve(path) if key == 'calib' else path      # a calibration may be a name in the models folder
        if not Path(found).exists():
            missing.append(f'  {key}: {path!r} does not exist (set it with {flag})')
    if missing:
        lines = ['train_intensity_unet.py: missing input file(s):', *missing,
                 'The default paths in section 3 of this script are placeholders; point them at your own files.']
        raise SystemExit('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', default=MODE, choices=('tirf', 'fourpi_24', 'fourpi_3'))
    ap.add_argument('--out', default='./runs/intensity_unet_example', help='output directory for weights & logs')
    ap.add_argument('--batch', type=int, default=None, help='override per-GPU batch size (e.g. 4 for laptop, 48 for 3090)')
    ap.add_argument('--steps', type=int, default=None, help='override total training steps')
    ap.add_argument('--ch', type=int, default=None, help='override U-Net base channels (default 64; 32 for tiny GPU)')
    ap.add_argument('--size', type=int, default=None, help='override simulated FOV size in pixels (default 64)')
    ap.add_argument('--no-bf16', action='store_true', help='disable bfloat16 autocast (for pre-Ampere GPUs)')
    ap.add_argument('--no-resume', action='store_true', help='start fresh instead of resuming last.ckpt')
    ap.add_argument('--dump-config', action='store_true', help='print the resolved config dict and exit')
    ap.add_argument('--base', default=None, help='frozen DetectorNet weights (.pt); default: the path in this script')
    ap.add_argument('--sigma-scale', default=None, help='sigma_scale.json of the detector; default: the path in this script')
    ap.add_argument('--calib', default=None, help='PSF calibration (tirf mode); default: the path in this script')
    ap.add_argument('--live', default=None, help='live simulator args json; default: the path in this script')
    a = ap.parse_args()

    cfg = build_config(
        a.mode, a.out, batch=a.batch, steps=a.steps, ch=a.ch, size=a.size,
        no_bf16=a.no_bf16, resume=not a.no_resume,
    )
    for key in PATH_ARGS:
        if getattr(a, key) is not None:
            cfg[key] = getattr(a, key)
    if a.dump_config:
        print(json.dumps(cfg, indent=2))
        return
    check_paths(cfg)

    Path(cfg['out']).mkdir(parents=True, exist_ok=True)
    (Path(cfg['out']) / 'run.json').write_text(json.dumps(cfg, indent=2))

    if a.mode == 'tirf':
        from simcode.intensity_solve.train_emitter import WidefieldIntensityTask
        task = WidefieldIntensityTask()
    else:
        from simcode.intensity_solve.train_fourpi_direct import FourPiIntensityTask
        task = FourPiIntensityTask()

    run_intensity_training(task, cfg)


if __name__ == '__main__':
    main()
