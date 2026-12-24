# Bug: the w_ve sparsity prior never reaches the widefield joint-solve loss

Status: FIXED in c7054817 on `exp/schemes-ab` ("Fix widefield w_ve sparsity prior forwarding in train_jlearn.py (+ ve logging & test)"); `train_jlearn.py` now forwards `ve_ratio` and `w_ve`, with a test in `tests/test_schemes_ab.py`. Runs trained before the fix still lack the prior. Found 2026-11-29 while reading `master` b9ff6632 (= `exp/schemes-ab`). The qnano1 session simcode2 confirmed it.

## What is wrong
The excess-variance joint intensity solve (the code's "Scheme A", `JointLearnedNet` with var_extra) has a sparsity prior on the excess-variance ratio:

- `simcode/v1net/joint_learned.py:414`: `ve_ratio = 20 * tanh(raw_ve / 20)` (the 20x cap);
- `joint_learned.py:586`: `out['ve_ratio'] = ve_ratio`;
- `joint_learned.py:681-683` (and `_jsolve_loss_global`, `:709-710`): `if w_ve > 0 and 've_ratio' in o: loss += w_ve * mean(log1p(ve_ratio))`.

The widefield trainer never lets that term fire. In `simcode/v1net/train_jlearn.py:215-218`:

```python
oo = dict(I=o['I'][ie], L=o['L'][ie], bgmap=o['bgmap'], I_solve=o['I_solve'][ie], var_solve=o['var_solve'][ie])
loss, parts = JL.jsolve_loss(oo, v['Ni'], v['bg_true'], cfg['w_bg'] if C.learn_bg else 0., cfg['w_frac'], cfg['w_slope'], cfg['slope_bins'],
                             w_solve=cfg['w_solve'], **({'red': red} if red else {}))
```

1. `oo` keeps only I, L, bgmap, I_solve and var_solve. The model's `ve_ratio` is dropped.
2. `w_ve` is not passed, so `jsolve_loss` uses its default `w_ve=0.`.

Both conditions of the `if` fail, so the prior is never added.

## Effect
- Every widefield excess-variance run trained with only the 20x tanh cap on var_extra and **no sparsity prior**, although its config sets `w_ve 0.02`. Affected: m1809 v3 / v4 / v4_slim, m25 v3 / v4.
- Evidence: no `ve` loss part appears in any of those `train.log` files. The 4Pi smoke log does have it.
- The FRC numbers of those runs therefore come from models trained without the intended prior. On real 1809/2 at the Fig. 3 count: v4 17.58 nm, v4_slim 17.84 nm, against jsolve_v4b 17.81 nm.

## Not affected
- `jsolve_v4b`, the paper model (logw mode, from before w_ve).
- The 4Pi trainer: `simcode/v1net/joint_fourpi.py` passes `w_ve` and keeps `ve_ratio` (`joint_fourpi.py:938`, `:964-966`).

## Fix (proposed, not applied)
In `train_jlearn.py`:
- add `ve_ratio` to `oo` when the model returns it (`if 've_ratio' in o: oo['ve_ratio'] = o['ve_ratio']`);
- pass `w_ve=cfg.get('w_ve', 0.)` to `JL.jsolve_loss`.

Check that `ve_ratio` needs no `[ie]` indexing: it is per frame/pixel, not per emitter. Then check that a short run logs a `ve` loss part. Also add a unit test that `jsolve_loss` receives a nonzero `w_ve` from a config with `w_ve > 0`. Retraining the excess-variance runs is the user's decision; the GPUs are reserved.
