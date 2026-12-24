"""Equivalence tests of the training-speed changes of 2026-12-07 (CPU): the TIRF loss without GPU reads, the multi-tensor EMA update, the
optimizer state across fused / non-fused checkpoints, the candidate merge's stop test, the row selection and the logging mean."""
import copy

import numpy as np
import pytest
import torch

from simcode.detector import candidates as C
from simcode.intensity_solve import templates as PI
from simcode.intensity_solve import train_loop as TL
from simcode.intensity_solve.train_emitter import loss_fn


def loss_head(o, v, w_slope=0.0):
    """train_emitter.loss_fn of commit 5cef8bd4 (a branch on good.sum() and float() of both terms), verbatim"""
    ie = v['ie']
    if len(ie) == 0:
        return o['I'].sum() * 0.0, dict(nll=0.0, slope_loss=0.0)
    I, L, Ig = o['I'][ie], o['L'][ie], v['Ni']
    nll, _ = PI.nll_full(Ig, I, L)
    loss_nll = nll.mean()
    loss_sl = I.new_zeros(())
    if w_slope > 0.0:
        good = (I.sum(1) > 0.2 * Ig.sum(1)) & (Ig.sum(1) > 50.0)
        if good.sum() > 16:
            fe = I[good] / I[good].sum(1, keepdim=True).clamp(min=1e-6)
            ft = Ig[good] / Ig[good].sum(1, keepdim=True).clamp(min=1e-6)
            sl = TL.ols_slope(fe.reshape(-1), ft.reshape(-1))
            loss_sl = (sl - 1.0).square()
    return loss_nll + w_slope * loss_sl, dict(nll=float(loss_nll.detach()), slope_loss=float(loss_sl.detach()))


def nll_grad(I0, L0, v):
    """gradient of the NLL term alone with respect to I"""
    I = I0.clone().requires_grad_()
    loss_head(dict(I=I, L=L0), v, w_slope=0.0)[0].backward()
    return I.grad


def loss_case(n_good, n=80, T=6, seed=0, n_det=120):
    """n matched emitters of n_det detections, n_good of them qualifying for the slope term (the others: too few true photons, an
    estimate far below the truth, or a non-positive estimated sum)"""
    g = torch.Generator().manual_seed(seed)
    Ig = 30 + 300 * torch.rand(n, T, generator=g)
    scale = torch.ones(n)
    bad = torch.randperm(n, generator=g)[:n - n_good]
    Ig[bad[0::3]] *= 0.02                                           # sum(Ig) < 50
    # estimates with compressed modulation (fraction slope ~0.7, so the slope term is far from its zero) and noise
    I = Ig.mean(1, keepdim=True) + 0.7 * (Ig - Ig.mean(1, keepdim=True)) * (1 + 0.2 * torch.randn(n, T, generator=g)) + 5 * torch.randn(n, T, generator=g)
    scale[bad[1::3]] = 0.1                                          # sum(I) < 0.2 sum(Ig)
    scale[bad[2::3]] = -1.0                                         # sum(I) < 0
    I = I * scale[:, None]
    ie = torch.randperm(n_det, generator=g)[:n]
    I_all = torch.zeros(n_det, T); I_all[ie] = I
    L_all = torch.tril(0.3 * torch.randn(n_det, T, T, generator=g)) + torch.diag_embed(10 + 20 * torch.rand(n_det, T, generator=g))
    good = (I.sum(1) > 0.2 * Ig.sum(1)) & (Ig.sum(1) > 50.0)
    assert int(good.sum()) == n_good
    return I_all, L_all, dict(ie=ie, Ni=Ig)


@pytest.mark.parametrize('n_good', [80, 40, 17, 16, 5, 0])
@pytest.mark.parametrize('w_slope', [5.0, 0.0])
def test_loss_equals_the_branching_loss(n_good, w_slope):
    for seed in range(3):
        I0, L0, v = loss_case(n_good, seed=seed)
        res = []
        for fn in (loss_head, loss_fn):
            I, L = I0.clone().requires_grad_(), L0.clone().requires_grad_()
            loss, info = fn(dict(I=I, L=L), v, w_slope=w_slope)
            loss.backward()
            res.append((loss.detach(), I.grad, L.grad, info))
        (l0, gI0, gL0, i0), (l1, gI1, gL1, i1) = res
        assert all(torch.isfinite(t).all() for t in (l1, gI1, gL1))
        assert torch.is_tensor(i1['nll']) and i1['nll'].dim() == 0 and not i1['nll'].requires_grad and not i1['slope_loss'].requires_grad
        assert float(i1['nll']) == i0['nll']
        if n_good > 16 and w_slope > 0:
            assert i0['slope_loss'] > 0.01                           # the slope term is active in the reference (slope ~0.7)
            assert torch.allclose(l1, l0, rtol=1e-6) and abs(float(i1['slope_loss']) - i0['slope_loss']) <= 2e-5 * i0['slope_loss']
            assert torch.allclose(gI1, gI0, rtol=1e-4, atol=1e-6 * float(gI0.abs().max()))
            assert (gI0 - nll_grad(I0, L0, v)).abs().max() > 100 * (gI1 - gI0).abs().max()       # ... and it matters in the gradient
            assert torch.equal(gL1, gL0)                             # L only enters the NLL
        else:                                                        # no slope term: exactly the NLL, value and gradients
            assert i0['slope_loss'] == 0.0 and float(i1['slope_loss']) == 0.0
            assert torch.equal(l1, l0) and torch.equal(gI1, gI0) and torch.equal(gL1, gL0)


def test_loss_empty_batch():
    I = torch.zeros(3, 6, requires_grad=True)
    loss, info = loss_fn(dict(I=I, L=torch.zeros(3, 6, 6)), dict(ie=torch.zeros(0, dtype=torch.long), Ni=torch.zeros(0, 6)), w_slope=5.0)
    assert float(loss) == 0.0 and info == dict(nll=0.0, slope_loss=0.0)


def test_mean_scalar_reads_floats_and_tensors():
    vals = [0.25, torch.tensor(1.5), torch.tensor(-2.0, dtype=torch.float64), 3, torch.tensor([0.125]).sum()]
    assert TL.mean_scalar(vals) == float(np.mean([0.25, 1.5, -2.0, 3, 0.125]))
    f32 = [torch.rand(()) for _ in range(100)]
    assert abs(TL.mean_scalar(f32) - float(np.mean([float(t) for t in f32]))) < 1e-12
    assert np.isnan(TL.mean_scalar([])) and TL.mean_scalar([2.0]) == 2.0


def small_net():
    return torch.nn.Sequential(torch.nn.Conv2d(2, 4, 3), torch.nn.BatchNorm2d(4), torch.nn.Flatten(), torch.nn.Linear(4 * 36, 3))


def test_ema_update_is_bit_identical():
    torch.manual_seed(0)
    raw = small_net()
    ema_old, ema_new, ema_plain = (copy.deepcopy(raw).eval() for _ in range(3))
    lists = TL.ema_lists(ema_new, raw)
    for step in range(1, 8):
        with torch.no_grad():
            for p in raw.parameters():
                p.add_(0.1 * torch.randn_like(p))
        raw(torch.randn(5, 2, 8, 8))                                 # moves the BatchNorm buffers
        decay = min(0.995, (1.0 + step) / (10.0 + step))
        with torch.no_grad():                                        # the update of commit 5cef8bd4
            for p_e, p_r in zip(ema_old.parameters(), raw.parameters()):
                p_e.mul_(decay).add_(p_r, alpha=1.0 - decay)
            for b_e, b_r in zip(ema_old.buffers(), raw.buffers()):
                b_e.copy_(b_r)
        TL.ema_update(ema_new, raw, decay, lists)
        TL.ema_update(ema_plain, raw, decay)
        for net in (ema_new, ema_plain):
            assert all(torch.equal(a, b) for a, b in zip(net.parameters(), ema_old.parameters()))
            assert all(torch.equal(a, b) for a, b in zip(net.buffers(), ema_old.buffers()))
    assert not torch.equal(next(ema_new.parameters()), next(raw.parameters()))
    assert int(ema_new[1].num_batches_tracked) == 7


def test_optimizer_state_across_fused_and_plain():
    """a checkpoint of the plain AdamW resumes in a fused one and back (the stored param-group flags and step counters are adapted)"""
    torch.manual_seed(1)
    cfg = dict(lr=1e-3, weight_decay=1e-4)
    x, y = torch.randn(16, 12), torch.randn(16, 3)
    # no BatchNorm here: a bias in front of it has a zero gradient up to rounding, which Adam turns into full-size steps of random sign
    mlp = lambda: torch.nn.Sequential(torch.nn.Linear(12, 20), torch.nn.Tanh(), torch.nn.Linear(20, 3))

    def steps(net, opt, n):
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            (net(x) - y).square().mean().backward()
            opt.step()
    net = mlp()
    opt = TL.make_optimizer(net.parameters(), cfg, fused=False)
    assert opt.param_groups[0].get('fused') in (None, False)
    steps(net, opt, 3)
    plain_net, plain_state = copy.deepcopy(net), copy.deepcopy(opt.state_dict())
    steps(net, opt, 3)                                               # the uninterrupted plain run
    try:
        f_net = copy.deepcopy(plain_net)
        f_opt = TL.make_optimizer(f_net.parameters(), cfg, fused=True)
    except RuntimeError as e:                                        # a torch build without the fused update on the CPU
        pytest.skip(f'no fused AdamW on this device: {e}')
    TL.load_optimizer_state(f_opt, plain_state, fused=True)
    assert all(pg['fused'] is True and pg['foreach'] is None for pg in f_opt.param_groups)
    steps(f_net, f_opt, 3)
    for a, b in zip(f_net.parameters(), net.parameters()):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)                # the resumed fused run follows the uninterrupted plain run
    assert all(float(st['step']) == 6 and st['step'].dtype == torch.float32 for st in f_opt.state.values())
    back_net = copy.deepcopy(f_net)
    back = TL.make_optimizer(back_net.parameters(), cfg, fused=False)
    TL.load_optimizer_state(back, f_opt.state_dict(), fused=False)
    assert all(pg['fused'] is None for pg in back.param_groups)
    steps(back_net, back, 1)
    assert all(float(st['step']) == 7 for st in back.state.values())


def merge_grid(seed, B=3, H=20, W=22, dense=False):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    p = r(B, H, W) ** (1.5 if dense else 6)
    yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing='ij')
    sd = 1.2 if dense else 0.5
    return dict(p=p, x=xx + sd * torch.randn(B, H, W, generator=g), y=yy + sd * torch.randn(B, H, W, generator=g),
                z=0.2 + 0.05 * torch.randn(B, H, W, generator=g), sx=0.1 + 0.6 * r(B, H, W), sy=0.1 + 0.6 * r(B, H, W),
                sz=0.05 + 0.1 * r(B, H, W), N=500 * r(B, H, W), sN=20 * r(B, H, W) + 1, bg=10 * r(B, H, W))


@pytest.mark.parametrize('weight', ['p', 'prec'])
@pytest.mark.parametrize('dense', [False, True])
def test_merge_stop_test_does_not_change_the_rows(weight, dense):
    """testing 'no candidate left' at every iteration (new), at iterations 4 and 8 (5cef8bd4) or never gives the same rows"""
    for seed in range(4):
        G = merge_grid(seed, dense=dense)
        G['p'][0, :6, :6] = torch.linspace(0.3, 0.9, 36).reshape(6, 6)          # a chain of linked candidates: many greedy rounds
        G['x'][0, :6, :6] = torch.arange(6).float() * 0.7; G['y'][0, :6, :6] = torch.arange(6).float()[:, None] * 0.7
        for iters in (12, 3, 1):
            kw = dict(cand_th=0.05, r0=0.6, k=1.0, rz=0.3, R=2, weight=weight, iters=iters, p_min=0.2)
            new, old, never = (C._merge(G, stop_every=e, **kw) for e in (1, 4, 10**9))
            assert len(new['p']) > 10 and list(new) == list(old) == list(never)
            for k in new:
                assert torch.equal(new[k], old[k]) and torch.equal(new[k], never[k]), (k, iters)
        assert torch.equal(C.merge(G, cand_th=0.05, r0=0.6, weight=weight, p_min=0.2)['p'], C._merge(G, 0.05, 0.6, 1.0, 0.3, 2, weight, 12, 0.2, stop_every=4)['p'])


def test_select_rows_equals_mask_indexing():
    g = torch.Generator().manual_seed(0)
    rows = dict(b=torch.randint(0, 4, (50,), generator=g), p=torch.rand(50, generator=g), Ni=torch.rand(50, 6, generator=g), sNi=None)
    keep = rows['p'] >= 0.4
    out = PI.select_rows(rows, keep)
    assert out['sNi'] is None and list(out) == list(rows)
    assert all(torch.equal(out[k], rows[k][keep]) and out[k].dtype == rows[k].dtype for k in ('b', 'p', 'Ni'))
    assert len(PI.select_rows(rows, keep & False)['p']) == 0
