"""Unified single-GPU / multi-GPU DDP training loop for intensity networks (widefield TIRF and 4Pi).

Provides:
  - ``setup_distributed()``: NCCL DDP init (or single-GPU no-op when WORLD_SIZE == 1)
  - ``cosine_lr(step, cfg)``: linear warmup + cosine annealing schedule
  - ``ema_update(ema_net, raw_net, decay, lists=None)``: EMA parameter & buffer update (``ema_lists``: the cached tensor lists)
  - ``make_optimizer`` / ``load_optimizer_state``: AdamW (fused on CUDA) and a resume that works across fused / non-fused checkpoints
  - ``mean_scalar(vals)``: mean of logged step values (floats or 0-dim tensors) with one device read
  - ``ols_slope(est, tgt)``: differentiable OLS slope anchor helper
  - ``run_intensity_training(task, cfg)``: shared training loop with TF32, DDP, EMA,
    atomic checkpointing (last.ckpt), periodic weight export, JSON train.log, and optional TensorBoard.
"""
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from simcode.detector.train import lr_at, run_tag, torch_backend


def setup_distributed():
    """Initialize DDP when launched via torchrun (WORLD_SIZE > 1), else single-GPU/CPU."""
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_ddp = world_size > 1
    if is_ddp and not dist.is_initialized():
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    dev = f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu'
    return dict(world_size=world_size, rank=rank, local_rank=local_rank, is_ddp=is_ddp, is_main=(rank == 0), dev=dev)


def cosine_lr(step, cfg):
    """Linear warmup + cosine decay (falls back to lr_at when cfg['lr_schedule'] == 'legacy')."""
    if cfg.get('lr_schedule') == 'legacy':
        return lr_at(step, cfg)
    steps = int(cfg['steps'])
    warmup = int(cfg.get('warmup', 500))
    lr_max = float(cfg['lr'])
    lr_min = float(cfg.get('min_lr', lr_max * 0.05))
    if warmup > 0 and step < warmup:
        return lr_max * float(step + 1) / float(warmup)
    prog = min(max((step - warmup) / max(steps - warmup, 1), 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def ols_slope(est, tgt):
    """Differentiable OLS slope d(est)/d(tgt)."""
    tc = tgt - tgt.mean()
    ec = est - est.mean()
    return (tc * ec).sum() / tc.square().sum().clamp(min=1e-6)


def ema_lists(ema_net, raw_net):
    """(EMA parameters, raw parameters, EMA buffers, raw buffers) as lists, to be built once and passed to ema_update."""
    return list(ema_net.parameters()), list(raw_net.parameters()), list(ema_net.buffers()), list(raw_net.buffers())


@torch.no_grad()
def ema_update(ema_net, raw_net, decay, lists=None):
    """p_ema <- decay p_ema + (1 - decay) p_raw for every parameter (one multi-tensor call each); buffers are copied."""
    p_e, p_r, b_e, b_r = ema_lists(ema_net, raw_net) if lists is None else lists
    if p_e:
        torch._foreach_mul_(p_e, decay)
        torch._foreach_add_(p_e, p_r, alpha=1.0 - decay)
    for e, r in zip(b_e, b_r):
        e.copy_(r)


def make_optimizer(params, cfg, fused):
    """AdamW of the intensity trainers; fused: the single-kernel update (for parameters on CUDA)."""
    kw = dict(fused=True) if fused else {}
    return torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg.get('weight_decay', 1e-4), **kw)


def load_optimizer_state(opt, state, fused):
    """opt.load_state_dict(state) for a checkpoint written with or without the fused update: the stored param-group flags replace the
    optimizer's on load, and the fused update needs every step counter as float32 on the parameter's device."""
    opt.load_state_dict(state)
    for pg in opt.param_groups:
        pg['fused'] = True if fused else None
        if fused:
            pg['foreach'] = None
    if fused:
        for p, st in opt.state.items():
            if torch.is_tensor(st.get('step')):
                st['step'] = st['step'].to(device=p.device, dtype=torch.float32)


def mean_scalar(vals):
    """Mean of a list of Python floats and / or 0-dim tensors (the per-step values of step_loss's info dict), in float64. The tensors
    are read from their device here, in one transfer, so that the training steps themselves never wait for the GPU."""
    if not len(vals):
        return float('nan')
    ts = [v.detach().double().reshape(()) for v in vals if torch.is_tensor(v)]
    total = float(torch.stack(ts).sum()) if ts else 0.0
    return (total + sum(float(v) for v in vals if not torch.is_tensor(v))) / len(vals)


def run_intensity_training(task, cfg):
    """Shared training loop for both widefield (TIRF) and 4Pi intensity networks.

    ``task`` implements:
      - ``setup(cfg, dist_info)`` -> ``(raw_net, meta)``
      - ``build_val_data(cfg, dist_info)`` -> opaque validation payload (called on rank 0 only)
      - ``train_stream(cfg, dist_info, start_step, steps)`` -> iterable yielding ``(step_idx, batch)``
      - ``step_loss(net, raw_net, batch, cfg)`` -> ``(loss, info_dict)`` (info_dict has key ``'nll'``: a float or, better, a
        detached 0-dim tensor; it is only read at log / TensorBoard time, see ``mean_scalar``)
      - ``evaluate(net, val_data)`` -> dict with key ``'val_nll'``
      - ``save_weights(path, net, meta)`` -> None
      - ``weight_stem`` (str, e.g. ``'emitter_int'`` or ``'fourpi_int'``)
      - ``format_eval(step, dt, lr, tr_nll, ev_best, ev_raw, ev_ema)`` -> str
      - optional ``format_init(ev0)`` -> str, ``use_tensorboard`` (bool, default False)
    """
    di = setup_distributed()
    is_ddp, is_main, dev = di['is_ddp'], di['is_main'], di['dev']
    rank, local_rank, world_size = di['rank'], di['local_rank'], di['world_size']

    out = Path(cfg['out'])
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        from simcode.util.proctitle import set_title
        title = cfg.get('title') or f'int {run_tag(cfg["out"])}'
        role, *rest = title.split(' ', 1)
        tag = rest[0] if rest else ''
        set_title(role, tag)
        os.environ['SIMCODE_PROCTITLE'] = tag

    torch_backend()
    # TF32 accelerates Ampere+ matmuls/convs; keep cudnn.benchmark=False since per-batch emitter count varies every step.
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    use_cl = bool(cfg.get('channels_last', True))
    pad_n_mult = int(cfg.get('pad_n_mult', 0))
    torch.manual_seed(int(cfg['seed']) + rank * 100003)

    raw_net, meta = task.setup(cfg, di)
    if use_cl and torch.cuda.is_available():
        raw_net = raw_net.to(memory_format=torch.channels_last)
    if pad_n_mult > 0 and hasattr(raw_net, 'pad_n_mult'):
        raw_net.pad_n_mult = pad_n_mult
    ema_decay = float(cfg.get('ema_decay', 0.995))
    use_ema_tracking = ema_decay > 0.0
    ema_net = copy.deepcopy(raw_net).eval() if (is_main and use_ema_tracking) else None

    if is_main:
        (out / 'config.resolved.json').write_text(json.dumps(dict(cfg, world_size=world_size), indent=1))
        n_params = sum(p.numel() for p in raw_net.parameters())
        print(f'[{meta.get("arch", raw_net.arch)}] world_size={world_size} params={n_params:,} '
              f'model={cfg["model"]} eff_batch={cfg["batch"] * world_size}', flush=True)

    fused = all(p.is_cuda for p in raw_net.parameters())
    opt = make_optimizer(raw_net.parameters(), cfg, fused)
    start_step = 0
    best_val = float('inf')
    ckpt_path = out / 'last.ckpt'
    if cfg.get('resume', True) and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        raw_net.load_state_dict(ck['model'])
        if is_main and ema_net is not None and 'ema' in ck:
            ema_net.load_state_dict(ck['ema'])
        load_optimizer_state(opt, ck['opt'], fused)
        start_step = int(ck['step'])
        best_val = float(ck.get('best_val', float('inf')))
        if is_main:
            print(f'Resumed from {ckpt_path} at step {start_step} (best_val={best_val:.4f})', flush=True)

    net = DDP(raw_net, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_net

    stem = getattr(task, 'weight_stem', 'emitter_int')
    val_data = None
    log_fp = open(out / 'train.log', 'a') if is_main else None
    tb = None
    if is_main and getattr(task, 'use_tensorboard', False):
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(out / 'tb'), purge_step=start_step if start_step else None)

    if is_main:
        val_data = task.build_val_data(cfg, di)
        if start_step == 0:
            ev0 = task.evaluate(raw_net, val_data)
            best_val = ev0['val_nll']
            task.save_weights(out / f'{stem}_best.pt', raw_net, dict(meta, step=0, val=ev0))
            log_fp.write(json.dumps(dict(step=0, **ev0)) + '\n')
            log_fp.flush()
            fmt0 = getattr(task, 'format_init', None)
            if fmt0 is not None:
                print(fmt0(ev0), flush=True)
            else:
                print(f'step 0 (init): {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in ev0.items()})}', flush=True)
    if is_ddp:
        dist.barrier()

    steps = int(cfg['steps'])
    log_every = int(cfg.get('log_every', 500))
    save_every = int(cfg.get('save_every', 2500))
    ckpt_every = int(cfg.get('ckpt_every', log_every))
    grad_clip = float(cfg.get('grad_clip', 2.0))

    stream = task.train_stream(cfg, di, start_step, steps)
    net.train()
    tr_nlls = []
    ema = ema_lists(ema_net, raw_net) if ema_net is not None else None
    t_log = time.time()

    try:
        for s_idx, batch in stream:
            idx = s_idx + 1
            lr = cosine_lr(s_idx, cfg)
            for pg in opt.param_groups:
                pg['lr'] = lr
            opt.zero_grad(set_to_none=True)
            loss, info = task.step_loss(net, raw_net, batch, cfg)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(raw_net.parameters(), grad_clip)
            opt.step()
            if is_main and ema_net is not None:
                d_eff = min(ema_decay, (1.0 + idx) / (10.0 + idx))
                ema_update(ema_net, raw_net, d_eff, ema)
            if is_main:
                tr_nlls.append(info['nll'])

            if tb is not None and idx % 100 == 0:
                tb.add_scalar('train/nll', mean_scalar(tr_nlls[-100:]), idx)
                tb.add_scalar('train/lr', lr, idx)

            if idx % log_every == 0 or idx == steps:
                if is_main:
                    tr_mean = mean_scalar(tr_nlls)      # reads the step values from the GPU: all queued steps are finished before dt
                    dt = (time.time() - t_log) / max(len(tr_nlls), 1)
                    ev_raw = task.evaluate(raw_net, val_data)
                    if ema_net is not None:
                        ev_ema = task.evaluate(ema_net, val_data)
                        use_ema = ev_ema['val_nll'] <= ev_raw['val_nll']
                        ev_best = ev_ema if use_ema else ev_raw
                    else:
                        ev_ema = ev_raw
                        use_ema = False
                        ev_best = ev_raw
                    rec = dict(step=idx, train_nll=tr_mean, lr=lr, s_per_step=dt,
                               raw_val_nll=ev_raw['val_nll'], ema_val_nll=ev_ema['val_nll'],
                               best_src='ema' if use_ema else 'raw', **ev_best)
                    log_fp.write(json.dumps(rec) + '\n')
                    log_fp.flush()
                    if tb is not None:
                        for k, val in ev_best.items():
                            if isinstance(val, (int, float)) and np.isfinite(val):
                                tb.add_scalar(f'val/{k}', val, idx)
                        tb.flush()
                    print(task.format_eval(idx, dt, lr, tr_mean, ev_best, ev_raw, ev_ema), flush=True)
                    if ev_best['val_nll'] < best_val:
                        best_val = ev_best['val_nll']
                        task.save_weights(
                            out / f'{stem}_best.pt',
                            ema_net if use_ema else raw_net,
                            dict(meta, step=idx, src='ema' if use_ema else 'raw', val=ev_best),
                        )
                    tr_nlls.clear()
                    t_log = time.time()
                if is_ddp:
                    dist.barrier()

            if is_main and (idx % ckpt_every == 0 or idx == steps):
                tmp = out / 'last.ckpt.tmp'
                ck_out = dict(step=idx, model=raw_net.state_dict(), opt=opt.state_dict(), best_val=best_val, cfg=cfg)
                if ema_net is not None:
                    ck_out['ema'] = ema_net.state_dict()
                torch.save(ck_out, tmp)
                os.replace(tmp, ckpt_path)

            if is_main and (idx % save_every == 0 or idx == steps):
                task.save_weights(out / f'{stem}.pt', raw_net, dict(meta, step=idx))
                if ema_net is not None:
                    task.save_weights(out / f'{stem}_ema.pt', ema_net, dict(meta, step=idx, src='ema'))
    finally:
        if hasattr(stream, 'close'):
            stream.close()
        if tb is not None:
            tb.close()
        if log_fp is not None:
            log_fp.close()
        if is_ddp:
            dist.destroy_process_group()
    if is_main:
        print(f'Training done -> {out / f"{stem}_best.pt"} (best_val={best_val:.4f})', flush=True)
