"""Epoch pools of prepared training windows for the TIRF intensity trainer (train_emitter), made from simulated movies (2026-12-07).

Per epoch a rank
  1. simulates movies: scenes of T + movie_frames + T frames (one window of blinking context on each side) of which the middle
     movie_frames are rendered (detector.sim.SimWindow(movie_frames=...)), sim_movies movies per simulator call;
  2. cuts every movie into T-frame windows starting at 0, window_step, 2 window_step, ... (SimWindow.window_starts; the default step
     T // 2 gives the pattern-step orders of inference, see there) and labels every window with SimWindow.labels' rule on its own T
     frames;
  3. prepares the windows on the GPU, det_windows at a time, with train_emitter.prepare_windows (frozen detector, candidate rows,
     p >= p_joint, Hungarian match): the code that prepares the window of a one-window scene;
  4. keeps the result in CPU memory (WindowPool), shuffles the windows with a seeded permutation and trains epoch_steps steps of
     `batch` windows from it. A batch is assembled on the CPU from its window indices and copied to the GPU (non_blocking).
Training waits while a pool is generated. With pool_passes > 1 that many shuffled passes (of epoch_steps steps each) are made over a
pool before the next one is generated: the scenes are then reused; 1 = every window is used at most once.

Config keys (run.json, all optional):
  movie_frames  42          rendered frames per movie (13 windows at step 3); 0 = no pools: train_emitter's per-step scene stream
  window_step   T // 2      frames between the window starts of a movie
  epoch_steps   log_every   training steps per epoch; a pool holds ceil(epoch_steps x batch / windows per movie) movies per rank
  pool_passes   1           shuffled passes over a pool before it is regenerated
  sim_movies    32          movies per simulator call
  det_windows   256         windows per frozen-detector call (both sized for a 24 GB GPU that also holds the training model)
Every pool is generated whole, also when the run ends inside it (keep epoch_steps <= steps for short runs).
Scene statistics: movie_frames 6 gives the 18-frame scene of the per-step stream (one window per scene, the same distribution). In a
longer scene the simulator's close-pair partners are spread over more frames (acquisition.emitters draws a partner's start uniformly
over the whole scene): with 42 frames a pair is on together in a window 0.53x (tau 15 frames) to 0.80x (tau 80) as often as in the
18-frame scene, and about 1.1x as many partners are on (timing-only Monte Carlo, 2026-12-07). 42 is the default by the owner's choice
(2026-12-08); models trained on pools and on the per-step stream have therefore not seen the same close-pair rate.

Seeds. Every random stream is torch.manual_seed(stream_seed(cfg seed, a, rank, b, stream)) inside torch.random.fork_rng:
  stream 0   the movies of simulator call b of pool a (SimWindow.seeded_scene)
  stream 1   the window permutation of pass b of pool a (a CPU torch.Generator)
  stream 2   the training step a itself (b = 0): set before the batch is handed out, as SimWindow.training_scenes does per step
so a run is repeatable, the ranks of a DDP run get different pools, and the step number alone is enough to resume: at step s the pool
s // (epoch_steps x pool_passes) is generated again, its pass (s // epoch_steps) % pool_passes is shuffled again and the s % epoch_steps
batches already used are skipped. Changing sim_movies changes the scenes (the simulator draws all movies of a call from one stream);
det_windows does not (the detector's outputs may still differ in the last bits with its batch size on a GPU).

Storage (WindowPool; CPU tensors, the preallocated maps in pinned memory when the device is CUDA, reused from epoch to epoch):
  frames        float32 [movies, movie_frames, H, W]  each movie once; a window is gathered by (movie, start). float32 because the
                frames are (ADU - offset) x gain with a per-pixel offset error and a per-FOV gain error: not integers
  rn2           float32 [movies, H, W]    read-noise variance of the movie's camera crop (one map per movie, not per window)
  bgA, p_map    float32 [windows, H, W]   the detector's background and probability maps. They are float32 products of bf16 network
                values and float32 scales (and float32 on the CPU), so no narrower type holds them exactly in general
  det, cand     float32 [K, rows]         the columns of the detection dicts (all but 'b') concatenated over the windows, with a row
                offset per window; 'b' is rebuilt from the offsets
  ie, ig        int32 [matches]           the matched rows, relative to the window's first det row / first label; Ni float32 [matches, T]
  win_movie, win_start, n_gt   int32 [windows]
The row stores are ordinary (pageable) memory: a batch is gathered into fresh pinned tensors before the copy to the GPU.
"""
import math
import time

import numpy as np
import torch

MOVIE_FRAMES = 42
POOL_PASSES = 1
SIM_MOVIES = 32
DET_WINDOWS = 256
_M64 = (1 << 64) - 1


def pool_config(cfg, T):
    """The pool settings of a run config for windows of T frames (module doc) -> dict movie_frames, window_step, epoch_steps,
    pool_passes, sim_movies, det_windows."""
    c = dict(movie_frames=int(cfg.get('movie_frames', MOVIE_FRAMES)),
             window_step=int(cfg['window_step']) if cfg.get('window_step') is not None else max(1, T // 2),
             epoch_steps=int(cfg['epoch_steps']) if cfg.get('epoch_steps') is not None else int(cfg.get('log_every', 500)),
             pool_passes=int(cfg.get('pool_passes', POOL_PASSES)),
             sim_movies=int(cfg.get('sim_movies', SIM_MOVIES)), det_windows=int(cfg.get('det_windows', DET_WINDOWS)))
    if c['movie_frames'] < T:
        raise ValueError(f'movie_frames {c["movie_frames"]}: an epoch pool needs movies of at least one window ({T} frames)')
    for k in ('window_step', 'epoch_steps', 'pool_passes', 'sim_movies', 'det_windows'):
        if c[k] < 1:
            raise ValueError(f'{k} {c[k]}: must be >= 1')
    return c


def _mix(h):
    """splitmix64 finaliser: a bijection of the 64-bit integers that spreads every input bit over the output"""
    h = (h + 0x9e3779b97f4a7c15) & _M64
    h = ((h ^ (h >> 30)) * 0xbf58476d1ce4e5b9) & _M64
    h = ((h ^ (h >> 27)) * 0x94d049bb133111eb) & _M64
    return h ^ (h >> 31)


def stream_seed(seed, a, rank, b, stream=0):
    """torch seed (0 .. 2^63 - 1) of one random stream of the pools (module doc: Seeds): the chained 64-bit mix of
    (run seed, a, rank, b, stream)."""
    h = _mix(int(seed) & _M64)
    for v in (a, rank, b, stream):
        h = _mix(h ^ (int(v) & _M64))
    return h % (1 << 63)


def _increasing(t):
    return len(t) < 2 or bool((t[1:] >= t[:-1]).all())


class WindowPool:
    """Prepared windows of simulated movies in CPU memory (module doc: Storage). Fill: reset(), then per simulator call add_movies and
    add_windows (once per prepared window batch), then finish(). batch(idx) assembles the training batch of the windows idx."""

    def __init__(self, n_movies, n_windows, T, pin=False):
        self.n_movies, self.n_windows, self.T, self.pin = int(n_movies), int(n_windows), int(T), bool(pin)
        self.frames = self.rn2 = self.bgA = self.p_map = None          # allocated at the first add (their shapes come with the data)
        self.win_movie = torch.zeros(self.n_windows, dtype=torch.int32)
        self.win_start = torch.zeros(self.n_windows, dtype=torch.int32)
        self.n_gt = torch.zeros(self.n_windows, dtype=torch.int32)
        self.reset()

    def _new(self, *shape, dtype=torch.float32):
        return torch.empty(*shape, dtype=dtype, pin_memory=self.pin)

    def reset(self):
        """Empty the pool; the preallocated maps are kept."""
        self.nm = self.n = 0
        self.keys = {}
        self._rows = dict(det=[], cand=[], ie=[], ig=[], Ni=[])
        self._cnt = dict(det=[], cand=[], match=[])
        self.val, self.off, self.ie, self.ig, self.Ni = {}, {}, None, None, None

    def add_movies(self, frames, rn2=None):
        """frames [m, movie_frames, H, W] (photoelectrons), rn2 [m, H, W] (e^2; None or a 0-dim tensor: no read-noise map)
        -> the pool index of the first of these movies"""
        m = frames.shape[0]
        if self.nm + m > self.n_movies:
            raise ValueError(f'WindowPool: {self.nm} + {m} movies, room for {self.n_movies}')
        has_rn = rn2 is not None and rn2.dim() == 3
        if self.frames is None:
            self.frames = self._new(self.n_movies, *frames.shape[1:])
            self.rn2 = self._new(self.n_movies, *frames.shape[2:]) if has_rn else None
        if has_rn != (self.rn2 is not None):
            raise ValueError('WindowPool: read-noise maps must come with every movie or with none')
        self.frames[self.nm:self.nm + m].copy_(frames)
        if has_rn:
            self.rn2[self.nm:self.nm + m].copy_(rn2)
        self.nm += m
        return self.nm - m

    def add_windows(self, movie, start, v):
        """One prepared window batch: movie [n] (pool index of each window's movie), start [n] (its first frame within the movie) and
        v = train_emitter.prepare_windows of these n windows, whose labels v['lab'] must be grouped by window (fov increasing)."""
        n, a = len(movie), self.n
        if a + n > self.n_windows:
            raise ValueError(f'WindowPool: {a} + {n} windows, room for {self.n_windows}')
        if self.bgA is None:
            self.bgA = self._new(self.n_windows, *v['bgA'].shape[1:])
            self.p_map = self._new(self.n_windows, *v['p_map'].shape[1:])
        self.bgA[a:a + n].copy_(v['bgA'])
        self.p_map[a:a + n].copy_(v['p_map'])
        self.win_movie[a:a + n] = torch.as_tensor(movie).cpu().int()
        self.win_start[a:a + n] = torch.as_tensor(start).cpu().int()
        fov = v['lab']['fov'].cpu().long()
        if not _increasing(fov):
            raise ValueError('WindowPool.add_windows: the labels must be grouped by window (fov increasing)')
        n_gt = torch.bincount(fov, minlength=n)
        self.n_gt[a:a + n] = n_gt.int()
        first = dict(lab=torch.cumsum(n_gt, 0) - n_gt)
        for name in ('det', 'cand'):
            d = v[name]
            b = d['b'].cpu().long()
            if not _increasing(b):
                raise ValueError(f'WindowPool.add_windows: the {name} rows must be grouped by window (b increasing)')
            keys = [k for k in d if k != 'b']
            if self.keys.setdefault(name, keys) != keys:
                raise ValueError(f'WindowPool.add_windows: {name} columns {keys} differ from the stored {self.keys[name]}')
            cnt = torch.bincount(b, minlength=n)
            self._rows[name].append(torch.stack([d[k].float() for k in keys]).cpu())             # [K, rows]
            self._cnt[name].append(cnt)
            first[name] = torch.cumsum(cnt, 0) - cnt
        ie = v['ie'].cpu().long()
        ig = torch.as_tensor(np.asarray(v['ig'])).long()
        win = v['det']['b'].cpu().long()[ie]                                                     # window of every match
        order = torch.argsort(win, stable=True)
        ie, ig, win = ie[order], ig[order], win[order]
        self._rows['ie'].append((ie - first['det'][win]).int())
        self._rows['ig'].append((ig - first['lab'][win]).int())
        self._rows['Ni'].append(v['Ni'].cpu().float()[order])
        self._cnt['match'].append(torch.bincount(win, minlength=n))
        self.n += n

    def finish(self):
        """Concatenate the row stores of the added windows; the pool can then hand out batches."""
        def offsets(cnt):
            return torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(torch.cat(cnt), 0)])
        for name in ('det', 'cand'):
            self.val[name] = torch.cat(self._rows[name], 1)
            self.off[name] = offsets(self._cnt[name])
        self.ie, self.ig, self.Ni = (torch.cat(self._rows[k]) for k in ('ie', 'ig', 'Ni'))
        self.off['match'] = offsets(self._cnt['match'])
        self._rows = self._cnt = None

    @property
    def n_match(self):
        return 0 if self.ie is None else len(self.ie)

    def nbytes(self):
        """bytes held by the pool (the preallocated maps in full)"""
        ts = [self.frames, self.rn2, self.bgA, self.p_map, self.win_movie, self.win_start, self.n_gt, self.ie, self.ig, self.Ni,
              *self.val.values(), *self.off.values()]
        return sum(t.numel() * t.element_size() for t in ts if t is not None)

    @staticmethod
    def _segments(off, idx):
        """Rows of the windows idx in a row store with window offsets off -> (row indices [n], batch position of every row [n],
        first row of every window within the batch [B])."""
        lo = off[idx]
        cnt = off[idx + 1] - lo
        first = torch.cumsum(cnt, 0) - cnt
        b = torch.repeat_interleave(torch.arange(len(idx)), cnt)
        return torch.arange(int(cnt.sum())) + (lo - first)[b], b, first

    def batch(self, idx, device=None):
        """The windows idx ([B] pool window indices; their order is the batch order) as the batch dict of train_emitter.prepare_windows:
        frames [B, T, H, W], bgA, p_map, rn2 [B, H, W], det, cand (b = position in the batch), ie (rows of det), ig (rows of the batch's
        labels in batch order, numpy), Ni [n_match, T], n_det, n_gt; no 'lab'. Assembled on the CPU, then copied to device (non_blocking)."""
        idx = torch.as_tensor(idx, dtype=torch.long).cpu()
        B, T = len(idx), self.T

        def to(t):
            if device is None:
                return t
            return (t.pin_memory() if self.pin and not t.is_pinned() else t).to(device, non_blocking=True)
        mv, st = self.win_movie[idx].long(), self.win_start[idx].long()
        F, H, W = self.frames.shape[1:]
        rows = ((mv * F + st)[:, None] + torch.arange(T)).reshape(-1)
        out = dict(frames=to(torch.index_select(self.frames.view(-1, H, W), 0, rows, out=self._new(B * T, H, W)).view(B, T, H, W)),
                   bgA=to(torch.index_select(self.bgA, 0, idx, out=self._new(B, *self.bgA.shape[1:]))),
                   p_map=to(torch.index_select(self.p_map, 0, idx, out=self._new(B, *self.p_map.shape[1:]))))
        first = {}
        for name in ('det', 'cand'):
            pos, b, first[name] = self._segments(self.off[name], idx)
            keys = self.keys[name]
            val = to(torch.index_select(self.val[name], 1, pos, out=self._new(len(keys), len(pos))))
            out[name] = dict(b=to(b), **{k: val[j] for j, k in enumerate(keys)})
        pos, bm, _ = self._segments(self.off['match'], idx)
        n_gt = self.n_gt[idx].long()
        out['ie'] = to(self.ie[pos].long() + first['det'][bm])
        out['ig'] = (self.ig[pos].long() + (torch.cumsum(n_gt, 0) - n_gt)[bm]).numpy()
        out['Ni'] = to(torch.index_select(self.Ni, 0, pos, out=self._new(len(pos), T)))
        out['rn2'] = (to(torch.index_select(self.rn2, 0, mv, out=self._new(B, H, W))) if self.rn2 is not None
                      else torch.tensor(0.0, device=device))
        out['n_det'], out['n_gt'] = len(out['det']['b']), int(n_gt.sum())
        return out


def movie_window_batches(S, sc, starts, n_max):
    """The windows of the movie scenes sc (one simulator call of a SimWindow S with movie_frames > 0), starting at the frames `starts`,
    in batches of at most n_max windows: yields (movie [n], start [n], frames [n, T, H, W], lab), lab = the windows' labels (S.labels
    of every start) with fov = the window's index in the batch, grouped by window (within a window in the simulator's emitter order)."""
    nm, dev, T = sc['frames'].shape[0], sc['frames'].device, S.T
    labs = [S.labels(sc, s) for s in starts]
    win = torch.cat([lab['fov'] + w * nm for w, lab in enumerate(labs)])            # window id in the call: start-major
    lab = {k: torch.cat([lab[k] for lab in labs]) for k in labs[0]}
    order = torch.argsort(win, stable=True)
    win, lab = win[order], {k: v[order] for k, v in lab.items()}
    nw = nm * len(starts)
    off = [0] + torch.cumsum(torch.bincount(win, minlength=nw), 0).tolist()
    mv = torch.arange(nm, device=dev).repeat(len(starts))
    st = torch.as_tensor(list(starts), device=dev).repeat_interleave(nm)
    ar = torch.arange(T, device=dev)
    for a in range(0, nw, n_max):
        b = min(a + n_max, nw)
        frames = sc['frames'][mv[a:b, None], st[a:b, None] + ar].float()
        lw = {k: v[off[a]:off[b]] for k, v in lab.items()}
        lw['fov'] = win[off[a]:off[b]] - a
        yield mv[a:b], st[a:b], frames, lw


def fill_pool(pool, S, A, epoch, pc, seed, rank, p_joint, calibration=None, channels_last=False):
    """Generate pool number `epoch` of a rank: simulate pool.n_movies movies (pc['sim_movies'] per call, each call on its own seeded
    stream), prepare their windows with the frozen detector A (pc['det_windows'] per call) and store them."""
    from .train_emitter import prepare_windows, scene_rn2
    starts = S.window_starts(pc['window_step'])
    pool.reset()
    for c, m0 in enumerate(range(0, pool.n_movies, pc['sim_movies'])):
        sc = S.seeded_scene(min(pc['sim_movies'], pool.n_movies - m0), stream_seed(seed, epoch, rank, c))
        rn2 = scene_rn2(sc)
        pool.add_movies(sc['frames'], rn2)
        for mv, st, frames, lab in movie_window_batches(S, sc, starts, pc['det_windows']):
            v = prepare_windows(A, frames, lab, rn2[mv] if rn2.dim() == 3 else rn2, p_joint, calibration, channels_last)
            pool.add_windows(m0 + mv, st, v)
        del sc
    pool.finish()


def pool_stream(cfg, make_sim, A, calibration, start_step, steps, rank=0, device='cuda', log=True, channels_last=False):
    """The training stream of the pool scheme (module doc): yields (step, batch) for the steps start_step .. steps - 1, the batch as
    WindowPool.batch (train_emitter.prepare_windows' dict without 'lab'). make_sim() -> the rank's SimWindow with movie_frames =
    the config's; A: the frozen detector (channels_last: its weights are in that format); log: print one line per generated pool."""
    S = make_sim()
    pc = pool_config(cfg, S.T)
    if S.movie_frames != pc['movie_frames']:
        raise ValueError(f'pool_stream: the simulator renders {S.movie_frames} frames per movie, the config asks for {pc["movie_frames"]}')
    B, E, P, seed = int(cfg['batch']), pc['epoch_steps'], pc['pool_passes'], int(cfg['seed'])
    n_win = len(S.window_starts(pc['window_step']))
    n_movies = math.ceil(E * B / n_win)
    pool = WindowPool(n_movies, n_movies * n_win, S.T, pin=str(device).startswith('cuda'))
    cur, perm = (None, None), None
    with torch.random.fork_rng():
        for s in range(start_step, steps):
            g, q, j = s // (E * P), (s // E) % P, s % E
            if g != cur[0]:
                t0 = time.time()
                fill_pool(pool, S, A, g, pc, seed, rank, cfg['p_joint'], calibration, channels_last)
                if log:
                    print(f'epoch {s // E} (step {s}): pool {g} of {n_movies} movies, {pool.n} windows, {pool.n_match} matched emitters, '
                          f'{pool.nbytes() / 2**30:.2f} GB in CPU memory, generated in {time.time() - t0:.1f} s'
                          + (f' (used for {P} passes)' if P > 1 else ''), flush=True)
            if (g, q) != cur:
                perm = torch.randperm(pool.n, generator=torch.Generator().manual_seed(stream_seed(seed, g, rank, q, 1)))
                cur = (g, q)
            torch.manual_seed(stream_seed(seed, s, rank, 0, 2))
            yield s, pool.batch(perm[j * B:(j + 1) * B], device)
