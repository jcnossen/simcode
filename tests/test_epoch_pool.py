"""Epoch pools of the TIRF intensity trainer (simcode.intensity_solve.epoch_pool) and the movie windows of detector.sim.SimWindow.

CPU only. The acquisition simulator needs CUDA, so the scenes here are hand-made dicts with the keys and shapes that
AcquisitionSim.scene returns under render_slice (frames / bg [nb, F, H, W] of the rendered frames, rn [nb, 1, H, W], gt fov / x / y / z,
gt phot / onf [N, all simulated frames], gt psf_sum [N, F]) and the detector is a small arithmetic stand-in with DetectorNet's output
layout. Not exercised here: the simulator itself on scenes of T + movie_frames + T frames, the real DetectorNet, CUDA / pinned memory."""
import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from simcode.detector.sim import SimWindow
from simcode.intensity_solve import epoch_pool as EP
from simcode.intensity_solve.train_emitter import prepare_scene, prepare_windows, scene_rn2

T = 6


def sim(movie_frames=0, mid=1, halo=2, min_phot=100., min_on=1., photon_label='detected'):
    """a SimWindow without a simulator: the attributes that labels / window_frames / window_starts read"""
    S = SimWindow.__new__(SimWindow)
    S.T, S.mid, S.halo, S.min_on, S.min_phot, S.photon_label, S.movie_frames = T, mid, halo, min_on, min_phot, photon_label, movie_frames
    return S


def movies(nm, n_frames, side=24, n_em=30, g=None):
    """nm movie scenes of T + n_frames + T simulated frames, the middle n_frames rendered (g: a torch.Generator, None = the global RNG)"""
    def r(*s): return torch.rand(*s, generator=g)
    N, total = nm * n_em, 2 * T + n_frames
    fov = torch.randint(0, nm, (N,), generator=g)               # not sorted, as the simulator's (pair partners are appended)
    x, y, z = -2 + (side + 4) * r(N), -2 + (side + 4) * r(N), 0.1 + 0.3 * r(N)
    x[:4] = torch.tensor([1.5, 2.5, side - 2.5, side - 3.5])    # rounding at the supervised square's edge (halo 2)
    t0 = -10 + (total + 10) * r(N)
    t1 = t0 + 1 + 30 * r(N)
    fr = torch.arange(total).float()
    onf = (torch.minimum(t1[:, None], fr + 1) - torch.maximum(t0[:, None], fr)).clamp(0, 1)
    phot = (20 + 400 * r(N))[:, None] * onf * (0.5 + r(N, total))
    psf_sum = 0.5 + 0.45 * r(N, n_frames)
    bg = 2 + 3 * r(nm, n_frames, side, side)
    rn = 1 + r(nm, 1, side, side)
    ax = torch.arange(side).float()
    blob = torch.exp(-0.5 * ((ax[None, None, :] - x[:, None, None])**2 + (ax[None, :, None] - y[:, None, None])**2) / 1.3**2) / (2 * math.pi * 1.3**2)
    img = torch.zeros(nm, n_frames, side, side)
    img.index_add_(0, fov, (phot[:, T:T + n_frames] * psf_sum)[:, :, None, None] * blob[:, None])
    frames = img + bg + 0.5 * torch.randn(nm, n_frames, side, side, generator=g)
    return dict(frames=frames, bg=bg, rn=rn, render_slice=slice(T, T + n_frames), nb=nm,
                gt=dict(fov=fov, x=x, y=y, z=z, phot=phot, onf=onf, psf_sum=psf_sum))


def window_scene(sc, windows):
    """the one-window scene (all T frames rendered from frame 0, no context: SimWindow mid = 0) of the given (movie, start) windows,
    one FOV per window, the emitters of each window in the movie's own order"""
    gt, cols = sc['gt'], {k: [] for k in ('fov', 'x', 'y', 'z', 'phot', 'onf', 'psf_sum')}
    for i, (m, s) in enumerate(windows):
        rows = torch.nonzero(gt['fov'] == m)[:, 0]
        cols['fov'].append(torch.full((len(rows),), i))
        for k in 'xyz':
            cols[k].append(gt[k][rows])
        cols['phot'].append(gt['phot'][rows, T + s:2 * T + s])
        cols['onf'].append(gt['onf'][rows, T + s:2 * T + s])
        cols['psf_sum'].append(gt['psf_sum'][rows, s:s + T])
    return dict(frames=torch.stack([sc['frames'][m, s:s + T] for m, s in windows]), bg=torch.stack([sc['bg'][m, s:s + T] for m, s in windows]),
                rn=torch.stack([sc['rn'][m] for m, s in windows]), gt={k: torch.cat(v) for k, v in cols.items()}, nb=len(windows))


def labels_head(S, scene):
    """SimWindow.labels of commit 5cef8bd4 (before the window start and the index_select), verbatim"""
    g, h, mid, T = scene['gt'], S.halo, S.mid, S.T
    sl = slice(mid * T, (mid + 1) * T)
    sliced = scene.get('render_slice') is not None
    frames = scene['frames'] if sliced else scene['frames'][:, sl]
    bg_win = scene['bg'] if sliced else scene['bg'][:, sl]
    side = frames.shape[-1]
    phot = g['phot'][:, sl]
    n_model = phot.sum(1)
    if S.photon_label == 'detected':
        psf_win = g['psf_sum'] if sliced else g['psf_sum'][:, sl]
        phot = phot * psf_win
    n = phot.sum(1)
    onf = g['onf'][:, sl].sum(1)
    xr, yr = g['x'].round(), g['y'].round()
    keep = (xr >= h) & (xr < side - h) & (yr >= h) & (yr < side - h) & (n >= S.min_phot) & (onf >= S.min_on)
    bgmap = bg_win.sum(1)
    fov = g['fov'][keep].long()
    xi, yi = xr[keep].long().clamp(0, side - 1), yr[keep].long().clamp(0, side - 1)
    out = dict(fov=fov, x=g['x'][keep], y=g['y'][keep], z=g['z'][keep], N=n[keep], Ni=phot[keep], onf=onf[keep],
               bg=bgmap[fov, yi, xi], gi=torch.nonzero(keep)[:, 0].float())
    out['bgi'] = bg_win[fov, :, yi, xi]
    if scene.get('rn') is not None:
        out['rn2'] = scene['rn'][fov, 0, yi, xi].float()**2
    if S.photon_label == 'detected':
        out['N_model'] = n_model[keep]
        out['psf_sum'] = psf_win[keep]
    return out


def same(a, b):
    assert list(a) == list(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k


def test_movie_window_labels_follow_the_label_rule():
    """labels(scene, start) of a movie = the labels of 5cef8bd4 of the same window as a one-window scene (three windows simulated, with
    and without render_slice), and = the rule written out per emitter."""
    n_frames = 18
    sc = movies(3, n_frames, g=torch.Generator().manual_seed(1))
    gt = sc['gt']
    counts = []
    for mode in ('detected', 'model'):
        Sm = sim(movie_frames=n_frames, photon_label=mode)
        S1 = sim(photon_label=mode)
        for s in Sm.window_starts(1):
            lab = Sm.labels(sc, s)
            # the same window as the centre window of a 3-window scene; the context frames hold other values
            junk = lambda v: torch.full_like(v[:, :T], 7.5)
            mid = dict(phot=gt['phot'][:, T + s:2 * T + s], onf=gt['onf'][:, T + s:2 * T + s], psf_sum=gt['psf_sum'][:, s:s + T])
            g3 = dict(gt, **{k: torch.cat([junk(v), v, junk(v)], 1) for k, v in mid.items()})
            fr, bg = sc['frames'][:, s:s + T], sc['bg'][:, s:s + T]
            full = dict(frames=torch.cat([junk(fr), fr, junk(fr)], 1), bg=torch.cat([junk(bg), bg, junk(bg)], 1), rn=sc['rn'], gt=g3)
            sliced = dict(frames=fr, bg=bg, rn=sc['rn'], render_slice=slice(T, 2 * T), gt=dict(g3, psf_sum=mid['psf_sum']))
            for one in (full, sliced):
                same(lab, labels_head(S1, one))
                same(lab, S1.labels(one))
            assert torch.equal(Sm.window_frames(sc, s), fr) and torch.equal(S1.window_frames(full), fr) and torch.equal(S1.window_frames(sliced), fr)
            # the rule, per emitter, on this window's own frames
            ph = mid['phot'].double() * (mid['psf_sum'].double() if mode == 'detected' else 1.)
            side, h, kept = fr.shape[-1], Sm.halo, []
            for i in range(len(gt['x'])):
                xr, yr = round(float(gt['x'][i])), round(float(gt['y'][i]))
                if h <= xr < side - h and h <= yr < side - h and float(ph[i].sum()) >= Sm.min_phot and float(mid['onf'][i].sum()) >= Sm.min_on:
                    kept.append(i)
                    k = len(kept) - 1
                    f = int(gt['fov'][i])
                    assert int(lab['fov'][k]) == f and float(lab['x'][k]) == float(gt['x'][i])
                    assert torch.allclose(lab['Ni'][k].double(), ph[i], rtol=1e-6) and abs(float(lab['N'][k]) - float(ph[i].sum())) < 1e-2
                    assert abs(float(lab['bg'][k]) - float(bg[f, :, yr, xr].double().sum())) < 1e-4
                    assert torch.equal(lab['bgi'][k], bg[f, :, yr, xr]) and torch.equal(lab['rn2'][k], sc['rn'][f, 0, yr, xr]**2)
                    if mode == 'detected':
                        assert torch.equal(lab['psf_sum'][k], mid['psf_sum'][i]) and abs(float(lab['N_model'][k]) - float(mid['phot'][i].sum())) < 1e-2
            assert len(kept) == len(lab['x'])
            counts.append(len(kept))
    assert len(set(counts)) > 3 and min(counts) > 0            # the windows of a movie have different label sets
    assert sim(movie_frames=42).window_starts() == list(range(0, 37, 3)) and len(sim(movie_frames=42).window_starts(1)) == 37
    assert sim(movie_frames=6).window_starts() == [0] and sim(movie_frames=44).window_starts()[-1] == 36


class Detector(torch.nn.Module):
    """stand-in for the frozen DetectorNet: output [B, 1, 11, H, W] (p, x, y, z, bg, N, their sigmas) from exactly rounded operations per
    window (sums, comparisons, max-pooling, one division), so a window's output does not depend on the batch it is in"""
    grid_scale = 1

    def forward(self, frames):
        m = frames.float().sum(1)
        B, H, W = m.shape
        peak = m == F.max_pool2d(m[:, None], 3, 1, 1)[:, 0]
        p = torch.where(peak, ((m - 30.) / 60.).clamp(0., 0.95), torch.zeros_like(m))
        left, right = torch.roll(m, 1, 2), torch.roll(m, -1, 2)
        up, down = torch.roll(m, 1, 1), torch.roll(m, -1, 1)
        x = torch.arange(W).float() + 0.3 * (right - left) / (right + left + 1.)
        y = torch.arange(H).float()[:, None] + 0.3 * (down - up) / (down + up + 1.)
        const = lambda v: torch.full_like(m, v)
        return torch.stack([p, x, y, const(0.25), m / 6., m, const(0.2), const(0.2), const(0.1), const(1.), const(10.)], 1)[:, None]


def filled_pool(calls, S, A, det_windows, p_joint=0.5):
    starts = S.window_starts()
    n_movies = sum(sc['frames'].shape[0] for sc in calls)
    pool = EP.WindowPool(n_movies, n_movies * len(starts), T)
    for sc in calls:
        rn2 = scene_rn2(sc)
        m0 = pool.add_movies(sc['frames'], rn2)
        for mv, st, frames, lab in EP.movie_window_batches(S, sc, starts, det_windows):
            assert len(mv) <= det_windows
            pool.add_windows(m0 + mv, st, prepare_windows(A, frames, lab, rn2[mv], p_joint))
    pool.finish()
    return pool


def test_pool_batch_equals_preparing_the_same_windows_directly():
    """prepare all windows of two simulator calls in detector batches of 4, store them, take a shuffled batch from the pool: it equals
    prepare_scene (the one-window path) of those windows as a one-window scene, index for index."""
    g = torch.Generator().manual_seed(3)
    n_frames, A = 18, Detector()
    calls = [movies(3, n_frames, g=g), movies(2, n_frames, g=g)]
    S = sim(movie_frames=n_frames)
    pool = filled_pool(calls, S, A, det_windows=4)
    assert pool.n == 25 and pool.nm == 5 and pool.frames.shape == (5, n_frames, 24, 24) and pool.bgA.shape == (25, 24, 24)
    assert pool.n_match > 40 and pool.val['cand'].shape[1] > pool.val['det'].shape[1] >= pool.n_match
    first = [0, 3]                                              # pool index of each call's first movie
    for seed, nb in ((0, 11), (1, 25), (2, 1)):
        idx = torch.randperm(pool.n, generator=torch.Generator().manual_seed(seed))[:nb]
        v = pool.batch(idx)
        # the same windows as a one-window scene: per call (the reference needs one simulator call per scene), then merged by hand
        wins = [(int(pool.win_movie[i]), int(pool.win_start[i])) for i in idx]
        call = [0 if m < 3 else 1 for m, _ in wins]
        ref_sc = [window_scene(calls[c], [(m - first[c], s)]) for c, (m, s) in zip(call, wins)]
        merged = dict(frames=torch.cat([r['frames'] for r in ref_sc]), bg=torch.cat([r['bg'] for r in ref_sc]),
                      rn=torch.cat([r['rn'] for r in ref_sc]),
                      gt={k: torch.cat([r['gt'][k] + (i if k == 'fov' else 0) for i, r in enumerate(ref_sc)]) for k in ref_sc[0]['gt']})
        ref = prepare_scene(sim(mid=0), A, merged, 0.5)
        for k in ('frames', 'bgA', 'p_map', 'rn2', 'ie', 'Ni'):
            assert v[k].dtype == ref[k].dtype and torch.equal(v[k], ref[k]), k
        for name in ('det', 'cand'):
            same(v[name], ref[name])
        assert np.array_equal(v['ig'], ref['ig'])
        assert (v['n_det'], v['n_gt']) == (ref['n_det'], ref['n_gt']) and 'lab' not in v
        if nb > 1:
            assert len(v['ie']) > 3 and len(v['cand']['b']) > len(v['det']['b'])
            assert torch.equal(v['Ni'], ref['lab']['Ni'][torch.as_tensor(v['ig'])].float())
    # windows per detector call do not change what is stored
    other = filled_pool(calls, S, A, det_windows=7)
    assert torch.equal(other.win_movie, pool.win_movie) and torch.equal(other.win_start, pool.win_start)
    b1, b2 = pool.batch(torch.arange(25)), other.batch(torch.arange(25))
    assert all(torch.equal(b1[k], b2[k]) for k in ('frames', 'bgA', 'p_map', 'ie', 'Ni')) and np.array_equal(b1['ig'], b2['ig'])
    same(b1['det'], b2['det'])


def stream_sim(n_frames):
    """SimWindow whose 'simulator' draws hand-made movies from the global torch RNG (so seeded_scene's seed decides them)"""
    S = sim(movie_frames=n_frames)
    S.live = SimpleNamespace(source=SimpleNamespace(batch=lambda n: movies(n, n_frames, n_em=20)))
    return S


def test_pool_stream_is_seeded_and_resumes():
    cfg = dict(batch=4, seed=5, p_joint=0.5, movie_frames=18, epoch_steps=3, pool_passes=2, sim_movies=2, det_windows=7, log_every=50)
    A = Detector()

    def run(start, stop, rank=0, **over):
        out = []
        for s, v in EP.pool_stream(dict(cfg, **over), lambda: stream_sim(18), A, None, start, stop, rank=rank, device='cpu', log=False):
            out.append((s, v, torch.rand(1)))                   # the consumer's draw belongs to the step
        return out

    before = torch.get_rng_state().clone()
    full = run(0, 14)
    assert torch.equal(torch.get_rng_state(), before)           # the caller's RNG is left alone
    assert [s for s, _, _ in full] == list(range(14))
    torch.rand(7)
    part = run(8, 14)                                            # resume inside the second pass of the second pool
    for (s, v, u), (s2, v2, u2) in zip(full[8:], part):
        assert s == s2 and torch.equal(u, u2)
        assert all(torch.equal(v[k], v2[k]) for k in ('frames', 'bgA', 'p_map', 'rn2', 'ie', 'Ni')) and np.array_equal(v['ig'], v2['ig'])
        same(v['det'], v2['det']); same(v['cand'], v2['cand'])
    assert all(v['frames'].shape == (4, T, 24, 24) for _, v, _ in full)
    key = lambda v: [w.numpy().tobytes() for w in v['frames']]
    passes = [sum((key(v) for _, v, _ in full[a:a + 3]), []) for a in (0, 3, 6, 9)]
    assert all(len(set(p)) == 12 for p in passes)               # a pass uses a window at most once
    assert len(set(passes[0]) & set(passes[1])) >= 9            # the second pass reuses the pool (15 windows, 12 per pass) ...
    assert passes[0] != passes[1]                               # ... in another order
    assert not set(passes[0] + passes[1]) & set(passes[2] + passes[3])      # the next pool holds new movies
    other = run(0, 2, rank=1)
    assert not set(key(other[0][1])) & set(passes[0] + passes[1])           # another rank: other movies
    one = run(0, 6, pool_passes=1)
    assert not set(sum((key(v) for _, v, _ in one[:3]), [])) & set(sum((key(v) for _, v, _ in one[3:]), []))
    assert key(one[0][1]) == key(full[0][1])                    # pool 0 and its first shuffle do not depend on pool_passes
    assert EP.stream_seed(5, 0, 0, 1) != EP.stream_seed(5, 1, 0, 0) != EP.stream_seed(5, 0, 1, 0) and 0 <= EP.stream_seed(-3, 2, 1, 0) < 2**63


def test_pool_config_defaults_and_checks():
    c = EP.pool_config(dict(log_every=250), 6)
    assert c == dict(movie_frames=42, window_step=3, epoch_steps=250, pool_passes=1, sim_movies=32, det_windows=256)
    assert EP.pool_config(dict(epoch_steps=40, window_step=1, movie_frames=12), 6)['epoch_steps'] == 40
    for bad in (dict(movie_frames=5), dict(window_step=0), dict(pool_passes=0), dict(sim_movies=0)):
        try:
            EP.pool_config(bad, 6)
        except ValueError:
            continue
        raise AssertionError(bad)


class GaussTemplate:
    """PSF template stand-in: a normalised Gaussian at the detection's sub-pixel offset [n, P, P]"""
    def __init__(self, P):
        self.P = P

    def __call__(self, off, z, angle=None):
        o = torch.arange(self.P, device=off.device, dtype=torch.float32) - self.P // 2
        g = torch.exp(-0.5 * ((o[None, None, :] - off[:, 0, None, None])**2 + (o[None, :, None] - off[:, 1, None, None])**2) / 1.3**2)
        return g / g.sum((1, 2), keepdim=True)


def test_training_loop_on_pools_resumes_bit_identically(tmp_path, monkeypatch, capsys):
    """run_intensity_training with the real task's train_stream / step_loss / loss on CPU (stand-in simulator, detector and template;
    validation = the NLL only): a run stopped inside an epoch and resumed ends with the weights of the uninterrupted run."""
    import json
    from simcode.intensity_solve import train_emitter as TE
    from simcode.intensity_solve.emitter_net import build_intensity_net
    from simcode.intensity_solve.train_loop import run_intensity_training

    def make_sim(cfg, seed, batch, movie_frames=0):
        S = stream_sim(movie_frames or T)                        # movie_frames 0: T + T + T frames, the middle window rendered
        S.seed, S.batch = seed, batch
        return S

    class Task(TE.WidefieldIntensityTask):
        use_tensorboard = False

        def setup(self, cfg, di):
            self.arch, self.cal = cfg['arch'], None
            self.A = self.A_pool = Detector()
            self.tmpl = GaussTemplate(cfg['model']['P'])
            return build_intensity_net(self.arch, **cfg['model']), dict(arch=self.arch, model=cfg['model'])

        def build_val_data(self, cfg, di):                       # one-window scenes through prepare_scene, as the real task
            S_val = TE.make_sim(cfg, cfg['seed'] + 7, 4)
            return [prepare_scene(S_val, self.A, sc, cfg['p_joint']) for sc in S_val.scenes(2, seed=cfg['seed'] + 7)]

        @torch.no_grad()
        def evaluate(self, net, val):                            # the NLL of TE.evaluate (no CRLB / slope statistics: no PSF file here)
            nll = [TE.loss_fn(TE.forward_batch(net, self.arch, v, tmpl=self.tmpl), v)[1]['nll'] for v in val]
            return dict(val_nll=float(torch.stack(nll).mean()))

    monkeypatch.setattr(TE, 'make_sim', make_sim)
    for k in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK'):
        monkeypatch.delenv(k, raising=False)
    cfg = dict(arch='intensity_unet', model=dict(T=T, P=11, ch=16, bf16=False), seed=3, batch=4, lr=1e-3, lr_schedule='legacy',
               decay_gamma=0.5, decay_every=100, warmup=2, log_every=4, ckpt_every=2, save_every=6, w_slope=5.0, p_joint=0.5,
               movie_frames=18, sim_movies=2, det_windows=7, ema_decay=0.9)

    def run(out, steps):
        run_intensity_training(Task(), dict(cfg, out=str(out), steps=steps))
        return {k: torch.load(out / f'{k}.pt') for k in ('emitter_int', 'emitter_int_ema')}
    whole = run(tmp_path / 'whole' / 'run', 6)
    said = capsys.readouterr().out
    assert 'epoch 0 (step 0): pool 0 of 4 movies, 20 windows' in said and 'epoch 1 (step 4): pool 1 of' in said
    run(tmp_path / 'parts' / 'run', 2)                           # stops inside epoch 0 (epoch_steps = log_every = 4)
    parts = run(tmp_path / 'parts' / 'run', 6)
    assert 'Resumed from' in capsys.readouterr().out
    for name in whole:
        assert list(whole[name]) == list(parts[name]) and all(torch.equal(whole[name][k], parts[name][k]) for k in whole[name]), name
    log = [json.loads(line) for line in (tmp_path / 'whole' / 'run' / 'train.log').read_text().splitlines()]
    assert [r['step'] for r in log] == [0, 4, 6] and all(np.isfinite(r['train_nll']) for r in log[1:])
    init = build_intensity_net('intensity_unet', **cfg['model']).state_dict()
    assert any(not torch.equal(whole['emitter_int'][k], whole['emitter_int_ema'][k]) for k in init)       # the net trained, the EMA lags


def prepare_scene_head(S, A, sc, p_joint, calibration=None):
    """train_emitter.prepare_scene of commit 5cef8bd4, verbatim (with that commit's labels and window_frames)"""
    from simcode.intensity_solve import templates as PI
    from simcode.intensity_solve import widefield as WF
    from simcode.intensity_solve.emitter_net import NBR_PMIN
    lab = labels_head(S, sc)
    frames = sc['frames'].float() if sc.get('render_slice') is not None else sc['frames'][:, S.mid * S.T:(S.mid + 1) * S.T].float()
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=frames.is_cuda):
            out = A(frames)
        out = out.float()
        bgA = out[:, 0, 4]
        p_map = out[:, 0, 0]
        if bgA.shape[-2:] != frames.shape[-2:]:
            s = bgA.shape[-1] // frames.shape[-1]
            bgA = torch.nn.functional.avg_pool2d(bgA[:, None], s)[:, 0]
            p_map = torch.nn.functional.max_pool2d(p_map[:, None], s)[:, 0]
        r_all = PI.calibrated_rows(out, A, NBR_PMIN, calibration)
        keep = r_all['p'] >= p_joint
        r = {k: v[keep] if v is not None else None for k, v in r_all.items()}
    det = WF.det_dict(r)
    cand = WF.det_dict(r_all)
    ie, ig = PI.match_rows(r, lab)
    dev = frames.device
    rn2 = (sc['rn'][:, 0].float() ** 2) if sc.get('rn') is not None else torch.tensor(0.0, device=dev)
    return dict(
        frames=frames, bgA=bgA, p_map=p_map, det=det, cand=cand,
        ie=torch.as_tensor(ie, device=dev, dtype=torch.long),
        ig=ig,
        Ni=lab['Ni'][torch.as_tensor(ig, device=dev, dtype=torch.long)].float(),
        lab=lab, rn2=rn2,
        n_det=len(r['p']), n_gt=len(lab['x']),
    )


def test_prepare_scene_of_a_one_window_scene_is_unchanged():
    """the validation path: prepare_scene of a one-window scene (rendered centre window, as SimWindow sets it up) = commit 5cef8bd4's,
    with and without a sigma_scale calibration"""
    A, S = Detector(), sim()
    cal = dict(bin='N', edges=[0, 200, 400, 1e9], sz=[1.5, 1.2, 1.0], sx=[1.1, 1.0, 1.0])
    for seed in range(3):
        sc = movies(4, T, g=torch.Generator().manual_seed(10 + seed))          # T + T + T frames, the middle T rendered
        for calibration in (None, cal):
            new, old = prepare_scene(S, A, sc, 0.5, calibration), prepare_scene_head(S, A, sc, 0.5, calibration)
            assert list(new) == list(old) and len(new['ie']) > 5
            for k in ('frames', 'bgA', 'p_map', 'ie', 'Ni', 'rn2'):
                assert new[k].dtype == old[k].dtype and torch.equal(new[k], old[k]), k
            for k in ('det', 'cand', 'lab'):
                same(new[k], old[k])
            assert np.array_equal(new['ig'], old['ig']) and (new['n_det'], new['n_gt']) == (old['n_det'], old['n_gt'])
