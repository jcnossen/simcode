"""Unified single-GPU / DDP trainer for widefield (TIRF) per-emitter intensity networks on a frozen DetectorNet:
  - arch='resid_wls'      : ResidWLSNet (experimental, simcode.experimental.resid_wls: joint WLS + zero-initialised correction
                            CNN, 139,593 params by default; step 0 = exact 0-param WLS)
  - arch='intensity_unet' : IntensityUNet (multiscale patch U-Net + neighbor map, ~2.8M params)

Usage (single GPU or multi-GPU DDP via torchrun):
  python -m simcode.intensity_solve.train_emitter --config RUN/run.json [--steps N --out DIR]
  torchrun --nproc_per_node=2 -m simcode.intensity_solve.train_emitter --config RUN/run.json

Logs live to train.log and tb/:
  - full-covariance Gaussian NLL, RMSE(N_i), z-score std(N_i)
  - isolated-spot and all-spot RMSE / CRLB per photon bin (NI_BINS) via tb.gt_ni_crlb
  - OLS intensity slope dI_hat / dI_true and modulation fraction_slope
  - atomic last.ckpt every ckpt_every steps + periodic emitter_int.pt / emitter_int_best.pt

Training data (run.json keys, all optional; details and the seed / resume rules in epoch_pool.py):
  movie_frames  42   frames of a simulated movie; every movie is cut into sliding T-frame windows and a rank prepares a pool of them
                     (detector, candidates, match) once per epoch, in big batches, keeps it in CPU memory and trains from it.
                     0 = the earlier stream: one freshly simulated scene (one window) per sample, prepared at every step
  window_step   T // 2 (3)   frames between window starts in a movie (the step of inference; 1 = every start)
  epoch_steps   log_every    training steps per epoch (a pool holds epoch_steps x batch windows per rank)
  pool_passes   1    shuffled passes over a pool before it is regenerated (1: every window is used once)
  sim_movies    32   movies per simulator call;  det_windows  256   windows per frozen-detector call (sized for a 24 GB GPU that
                     also holds the training model)
  prefetch_workers   worker processes of the per-step stream; only used with movie_frames 0
Validation scenes (build_val_data) are one-window scenes in every case.
"""
import argparse
import copy
import functools
import json
from pathlib import Path

import numpy as np
import torch

from simcode.detector.sim import SimWindow
from simcode.detector.tb import NI_BINS, gt_ni_crlb
from simcode.detector.infer import load_base
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector import prefetch
from . import epoch_pool as EP
from . import templates as PI
from . import widefield as WF
from .emitter_net import build_intensity_net, save_intensity_net, NBR_PMIN
from .train_loop import run_intensity_training


def fraction_slope(e, t):
    """OLS slope of estimated per-frame fractions I_t / sum(I) vs true fractions (target = 1.00)."""
    k = (e.sum(1) > 0.1 * t.sum(1)) & (t.sum(1) > 10.0)
    if k.sum() <= 20:
        return float('nan')
    e, t = e[k], t[k]
    fe = e / np.maximum(e.sum(1, keepdims=True), 1e-9)
    ft = t / np.maximum(t.sum(1, keepdims=True), 1e-9)
    return float(np.polyfit(ft.ravel(), fe.ravel(), 1)[0])


def intensity_slope(e, t):
    """OLS slope dI_hat / dI_true (target = 1.00)."""
    e, t = e.ravel(), t.ravel()
    if len(e) <= 20 or np.std(t) < 1e-6:
        return float('nan')
    return float(np.polyfit(t, e, 1)[0])


def isolated_mask(lab, ig, min_dist_px=4.0):
    """Boolean mask over matched indices ig: True when nearest OTHER GT emitter in same FOV is > min_dist_px."""
    gf = lab['fov'].cpu().numpy()
    gx, gy = lab['x'].cpu().numpy(), lab['y'].cpu().numpy()
    iso = np.zeros(len(ig), dtype=bool)
    for k, idx in enumerate(ig):
        f = gf[idx]
        same = np.flatnonzero(gf == f)
        if len(same) <= 1:
            iso[k] = True
            continue
        dx = gx[same] - gx[idx]
        dy = gy[same] - gy[idx]
        d2 = dx * dx + dy * dy
        d2[same == idx] = 1e9
        iso[k] = float(d2.min()) > min_dist_px * min_dist_px
    return iso


def prepare_windows(A, frames, lab, rn2, p_joint, calibration=None, channels_last=False):
    """One batch of windows: frames [B, T, H, W] (photoelectrons), their labels lab (SimWindow.labels, fov = the window's index in the
    batch) and read-noise variance rn2 ([B, H, W] e^2, or a 0-dim 0) -> frozen DetectorNet A (bf16 on CUDA) -> detections det (p >=
    p_joint), candidates cand (p >= 0.2), bgA and p_map [B, H, W], and the Hungarian matches of det to lab: ie (rows of det), ig (rows
    of lab, numpy), Ni [n_match, T] (the matched labels' photons per frame). channels_last: A's weights are in channels_last format."""
    with torch.no_grad():
        x = frames.contiguous(memory_format=torch.channels_last) if channels_last else frames
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=frames.is_cuda):
            out = A(x)
        out = out.float()
        bgA = out[:, 0, 4]
        p_map = out[:, 0, 0]
        if bgA.shape[-2:] != frames.shape[-2:]:
            s = bgA.shape[-1] // frames.shape[-1]
            bgA = torch.nn.functional.avg_pool2d(bgA[:, None], s)[:, 0]
            p_map = torch.nn.functional.max_pool2d(p_map[:, None], s)[:, 0]
        r_all = PI.calibrated_rows(out, A, NBR_PMIN, calibration)
        r = PI.select_rows(r_all, r_all['p'] >= p_joint)
    det = WF.det_dict(r)
    cand = WF.det_dict(r_all)
    ie, ig = PI.match_rows(r, lab)
    dev = frames.device
    return dict(
        frames=frames, bgA=bgA, p_map=p_map, det=det, cand=cand,
        ie=torch.as_tensor(ie, device=dev, dtype=torch.long),
        ig=ig,
        Ni=lab['Ni'][torch.as_tensor(ig, device=dev, dtype=torch.long)].float(),
        lab=lab, rn2=rn2,
        n_det=len(r['p']), n_gt=len(lab['x']),
    )


def scene_rn2(sc):
    """read-noise variance maps of a scene's FOVs [B, H, W] (e^2); a 0-dim 0 for a scene without a read-noise map"""
    return (sc['rn'][:, 0].float() ** 2) if sc.get('rn') is not None else torch.tensor(0.0, device=sc['frames'].device)


def prepare_scene(S, A, sc, p_joint, calibration=None, arch='resid_wls'):
    """Frozen DetectorNet A -> detections, candidates (p >= 0.2), bgA, p_map, and Hungarian GT matches (the input window of a scene)."""
    lab = S.labels(sc)
    return prepare_windows(A, S.window_frames(sc), lab, scene_rn2(sc), p_joint, calibration)


def make_sim(cfg, seed, batch, movie_frames=0):
    return SimWindow(
        cfg['live'], seed, batch,
        size=cfg['size'], halo=cfg['halo'],
        label_min=cfg['label_min'], photon_label=cfg['photon_label'], movie_frames=movie_frames,
    )


def prefetch_source(cfg, seed, batch, steps):
    A, _ = load_base(cfg['base'], 'cuda')
    cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    S = make_sim(cfg, seed, batch)
    for sc in prefetch.step_scenes(S, steps):
        yield prepare_scene(S, A, sc, cfg['p_joint'], cal, cfg['arch'])


def forward_batch(net, arch, v, wls=None, jf=None, tmpl=None):
    """Run IntensityUNet or ResidWLSNet on a prepared batch dict v."""
    if arch == 'resid_wls':
        with torch.no_grad():
            o_wls = wls(v['frames'], v['bgA'], v['det'], jf, v['rn2'], extra=True)
            g, _, _ = WF.JI.stamps(jf.tmpl, v['det']['x'], v['det']['y'], v['det']['z'], None, v['frames'].shape[-2:])
        return net(v['frames'], v['det'], o_wls, g)
    return net(v['frames'], v['det'], v['p_map'], tmpl, cand=v['cand'], rn2=v.get('rn2'))


def fraction_slope_loss(I, Ig, min_good=16):
    """(slope - 1)^2 of the OLS slope of the estimated per-frame fractions I_t / sum(I) against the true ones, over the emitters with
    sum(I) > 0.2 sum(Ig) and sum(Ig) > 50 photons; exactly 0 (value and gradient) unless more than min_good emitters qualify.
    I, Ig [n, T]. Computed for every batch as a weighted OLS over the qualifying emitters, without reading a count from the GPU."""
    sI, sG = I.sum(1, keepdim=True), Ig.sum(1, keepdim=True)
    good = (sI > 0.2 * sG) & (sG > 50.0)                    # [n, 1]
    w = good.to(I.dtype)
    zero = I.new_zeros(())
    fe = torch.where(good, I / sI.clamp(min=1e-6), zero)
    ft = torch.where(good, Ig / sG.clamp(min=1e-6), zero)
    n = w.sum()
    cnt = (n * I.shape[1]).clamp(min=1.0)                   # elements in the fit
    ec = (fe - fe.sum() / cnt) * w
    tc = (ft - ft.sum() / cnt) * w
    sl = (tc * ec).sum() / tc.square().sum().clamp(min=1e-6)
    return (n > min_good).to(I.dtype) * (sl - 1.0).square()


def loss_fn(o, v, w_slope=0.0):
    """Matched-emitter full-covariance Gaussian NLL + optional fraction-slope anchor. -> loss, info (nll, slope_loss: detached 0-dim
    tensors, floats for an empty batch; nothing here waits for the GPU)."""
    ie = v['ie']
    if len(ie) == 0:
        return o['I'].sum() * 0.0, dict(nll=0.0, slope_loss=0.0)
    I, L, Ig = o['I'][ie], o['L'][ie], v['Ni']
    nll, _ = PI.nll_full(Ig, I, L)
    loss_nll = nll.mean()
    loss_sl = fraction_slope_loss(I, Ig) if w_slope > 0.0 else I.new_zeros(())
    return loss_nll + w_slope * loss_sl, dict(nll=loss_nll.detach(), slope_loss=loss_sl.detach())


@torch.no_grad()
def evaluate(net, arch, val_data, val_crlb, val_iso, wls=None, jf=None, tmpl=None):
    was_train = net.training
    net.eval()
    nlls, ests, tgts, sigs, crlbs, isos = [], [], [], [], [], []
    for v, cr, iso in zip(val_data, val_crlb, val_iso):
        o = forward_batch(net, arch, v, wls=wls, jf=jf, tmpl=tmpl)
        ie = v['ie']
        if len(ie) == 0:
            continue
        I, L, Ig = o['I'][ie], o['L'][ie], v['Ni']
        nll, _ = PI.nll_full(Ig, I, L)
        nlls.append(nll.cpu().numpy())
        ests.append(I.cpu().numpy())
        tgts.append(Ig.cpu().numpy())
        sigs.append((L * L).sum(-1).sqrt().cpu().numpy())
        crlbs.append(cr)
        isos.append(iso)
    if was_train:
        net.train()
    if not ests:
        return dict(val_nll=float('nan'))
    e = np.concatenate(ests)
    t = np.concatenate(tgts)
    s = np.concatenate(sigs)
    cr = np.concatenate(crlbs)
    iso = np.concatenate(isos)
    d = e - t
    z = d / np.maximum(s, 1e-6)
    res = dict(
        val_nll=float(np.concatenate(nlls).mean()),
        rmse_all=float(np.sqrt(np.mean(d ** 2))),
        crlb_ratio_all=float(np.sqrt(np.mean(d ** 2) / np.mean(cr ** 2))),
        zscore_std_all=float(np.std(z)),
        frac_slope_all=fraction_slope(e, t),
        int_slope_all=intensity_slope(e, t),
        n_matched=int(len(e)),
        n_isolated=int(iso.sum()),
    )
    if iso.sum() > 20:
        di, zi, cri, ei, ti = d[iso], z[iso], cr[iso], e[iso], t[iso]
        res['crlb_ratio_iso'] = float(np.sqrt(np.mean(di ** 2) / np.mean(cri ** 2)))
        res['zscore_std_iso'] = float(np.std(zi))
        res['frac_slope_iso'] = fraction_slope(ei, ti)
        res['int_slope_iso'] = intensity_slope(ei, ti)
        for lo, hi in NI_BINS:
            sel = (ti >= lo) & (ti < hi)
            if sel.sum() >= 30:
                b = f'Ni{lo:g}-{hi:g}' if hi < 1e8 else f'Ni{lo:g}+'
                res[f'iso_ratio_{b}'] = float(np.sqrt(np.mean(di[sel] ** 2) / np.mean(cri[sel] ** 2)))
    return res


class WidefieldIntensityTask:
    """Task adapter wiring widefield (TIRF) intensity networks into run_intensity_training()."""
    weight_stem = 'emitter_int'
    use_tensorboard = True

    def __init__(self):
        self.arch = None
        self.A = None
        self.A_pool = None          # the detector that prepares the epoch pools (channels_last copy of A on CUDA, else A itself)
        self.cal = None
        self.calib = None
        self.wls = None
        self.jf = None
        self.tmpl = None

    def setup(self, cfg, di):
        dev = di['dev']
        self.arch = cfg['arch']
        self.calib = cfg['calib']
        self.A, _ = load_base(cfg['base'], dev)
        # Pools: channels_last detector weights (a copy; validation and the per-step stream keep A as it is, bit for bit).
        self.A_pool = self.A
        if int(cfg.get('movie_frames', EP.MOVIE_FRAMES)) > 0 and bool(cfg.get('channels_last', True)) and str(dev).startswith('cuda'):
            self.A_pool = copy.deepcopy(self.A).to(memory_format=torch.channels_last)
        self.cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
        raw_net = build_intensity_net(self.arch, **cfg['model']).to(dev)

        if self.arch == 'resid_wls':
            wls_cfg = cfg.get('wls', {})
            self.wls = WF.JointIntensitySolve(
                T=cfg['model'].get('T', 6),
                bg_poly=wls_cfg.get('bg_poly', 1),
                residual_sigma=wls_cfg.get('residual_sigma', 1.5),
                lam_max=wls_cfg.get('lam_max', 20.0),
                huber_tau=wls_cfg.get('huber_tau', 3.5),
            ).to(dev).eval()
            self.jf = self.wls.make_fitter(self.calib, S=self.wls.S, bg_poly=self.wls.K, n_irls0=self.wls.n_irls0, device=dev)
        else:
            self.tmpl = PI.PSFTemplate(self.calib, P=cfg['model'].get('P', 21), device=dev, backend='sep')

        meta = dict(
            arch=self.arch, model=cfg['model'], base=cfg['base'], calib=self.calib,
            p_joint=cfg['p_joint'], wls=cfg.get('wls', {}),
        )
        return raw_net, meta

    def build_val_data(self, cfg, di):
        dev = di['dev']
        vb = int(cfg.get('val_batch', cfg['batch']))
        S_val = make_sim(cfg, cfg['seed'] + 7, vb)
        val_data, val_crlb, val_iso = [], [], []
        for sc in S_val.scenes(cfg.get('val_batches', 8), seed=cfg['seed'] + 7):
            v = prepare_scene(S_val, self.A, sc, cfg['p_joint'], self.cal, self.arch)
            cr = gt_ni_crlb(v['lab'], self.calib, device=dev)[v['ig']]
            iso = isolated_mask(v['lab'], v['ig'], min_dist_px=4.0)
            val_data.append(v)
            val_crlb.append(cr)
            val_iso.append(iso)
        return val_data, val_crlb, val_iso

    def train_stream(self, cfg, di, start_step, steps):
        rank_seed = int(cfg['seed']) + di['rank'] * 100003
        movie_frames = int(cfg.get('movie_frames', EP.MOVIE_FRAMES))
        if movie_frames > 0:
            if di['is_main'] and int(cfg.get('prefetch_workers', 0)) > 0:
                print('prefetch_workers is not used with epoch pools (movie_frames > 0)', flush=True)
            return EP.pool_stream(
                cfg, functools.partial(make_sim, cfg, rank_seed, cfg['batch'], movie_frames), self.A_pool, self.cal,
                start_step, steps, rank=di['rank'], device=di['dev'], log=di['is_main'], channels_last=self.A_pool is not self.A)

        def _local_stream():
            S_tr = make_sim(cfg, rank_seed, cfg['batch'])
            for s_idx, sc in enumerate(S_tr.training_scenes(steps - start_step, start=start_step), start=start_step):
                yield s_idx, prepare_scene(S_tr, self.A, sc, cfg['p_joint'], self.cal, self.arch)

        if di['is_ddp'] or int(cfg.get('prefetch_workers', 0)) <= 0:
            return _local_stream()
        src = functools.partial(prefetch_source, cfg, rank_seed, cfg['batch'])
        return prefetch.Stream(cfg, src, start_step, steps, _local_stream())

    def step_loss(self, net, raw_net, v, cfg):
        ie = v['ie']
        if len(ie) == 0:
            return sum(p.sum() * 0.0 for p in raw_net.parameters()), dict(nll=0.0, slope_loss=0.0)
        if self.arch != 'resid_wls':
            # Evaluate IntensityUNet only on matched emitters while preserving full cand for neighbor splatting
            det_t = {k: (val[ie] if torch.is_tensor(val) else val) for k, val in v['det'].items()}
            v_sub = dict(v, det=det_t, ie=torch.arange(len(ie), device=ie.device, dtype=torch.long))
            o = forward_batch(net, self.arch, v_sub, wls=self.wls, jf=self.jf, tmpl=self.tmpl)
            return loss_fn(o, v_sub, w_slope=float(cfg.get('w_slope', 0.0)))
        o = forward_batch(net, self.arch, v, wls=self.wls, jf=self.jf, tmpl=self.tmpl)
        return loss_fn(o, v, w_slope=float(cfg.get('w_slope', 0.0)))

    def evaluate(self, net, val_payload):
        val_data, val_crlb, val_iso = val_payload
        return evaluate(net, self.arch, val_data, val_crlb, val_iso, wls=self.wls, jf=self.jf, tmpl=self.tmpl)

    def save_weights(self, path, net, meta):
        save_intensity_net(path, net, meta)

    def format_eval(self, step, dt, lr, tr_nll, ev_best, ev_raw, ev_ema):
        return (
            f'step {step:6d} ({dt:.3f}s) lr={lr:.1e} tr_nll={tr_nll:.3f} '
            f'val_nll={ev_best["val_nll"]:.3f} (raw={ev_raw["val_nll"]:.3f} ema={ev_ema["val_nll"]:.3f}) '
            f'iso_crlb={ev_best.get("crlb_ratio_iso", float("nan")):.3f} '
            f'all_crlb={ev_best.get("crlb_ratio_all", float("nan")):.3f} '
            f'fslope={ev_best.get("frac_slope_all", float("nan")):.3f} '
            f'islope={ev_best.get("int_slope_all", float("nan")):.3f} '
            f'zstd={ev_best.get("zscore_std_all", float("nan")):.3f}'
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train widefield (TIRF) intensity network on frozen DetectorNet')
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--batch', type=int)
    ap.add_argument('--out')
    ap.add_argument('--resume', type=int)
    a = ap.parse_args(argv)

    cfg = json.loads(Path(a.config).read_text())
    if a.steps is not None:
        cfg['steps'] = a.steps
    if a.batch is not None:
        cfg['batch'] = a.batch
    if a.out is not None:
        cfg['out'] = a.out
    if a.resume is not None:
        cfg['resume'] = bool(a.resume)
    cfg.setdefault('lr_schedule', 'legacy')
    cfg.setdefault('ema_decay', 0.995)

    run_intensity_training(WidefieldIntensityTask(), cfg)


if __name__ == '__main__':
    main()
