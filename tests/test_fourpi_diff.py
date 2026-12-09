"""CPU finite-difference verification of fourpi_diff.solve_flat_diff (implicit differentiation of FourPiSolve.solve_flat)
wrt Y, Lb (full 24x24 Cholesky), and Cpl (24x3 position coupling) for both mode='on' and mode='kin'."""
import math
import torch

from simcode.position_solve.fourpi import FourPiSolve
from simcode.position_solve.fourpi_diff import solve_flat_diff


class _SmoothFourPiSolve(FourPiSolve):
    """Analytic C^inf 4Pi solver (exact 4-channel axial interference + lateral envelope) for float64 FD checks on CPU."""

    def __init__(self, dev='cpu'):
        self.lut = None
        self.wsd = 1.0
        self.P = 15
        self.dev = dev
        self.delta = (0.0, math.radians(2.85))
        self.k = (3.83, 3.85)
        self.ang = (0, 0, 0, 1, 1, 1)
        self.T = 6
        self.zr = (-0.55, 0.55)
        self.wins = (('flat', 0.0),)
        self.K = 1
        self.tabs_angle = [True]
        self._flat_meta = dict(coh=1.0)

    def build_flat_tables(self):
        pass

    def readout_k(self, x, y, z, Phi, doff):
        # Smooth 4-channel 4Pi model: inc(x,y,z) + cos(Phi + delta_a + ch_phase) * env(z)
        n = len(x)
        dev, dt = x.device, x.dtype
        ctx = getattr(self, '_ctx', None) or {}
        delta_n = ctx.get('delta')
        kz = 2.0 * math.pi / 0.257
        ch_ph = torch.tensor([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], device=dev, dtype=dt)
        ch_w = torch.tensor([0.22, 0.25, 0.24, 0.29], device=dev, dtype=dt)
        out = []
        for a in range(2):
            da = delta_n if (delta_n is not None and a > 0) else self.delta[a]
            ph_a = (Phi + da)[:, None]                                  # [n, 1]
            # Per-channel lateral offset xc = x + doff_x, yc = y + doff_y
            xc = x[:, None] + doff[:, :, 0]                             # [n, 4]
            yc = y[:, None] + doff[:, :, 1]                             # [n, 4]
            lat = torch.exp(-0.04 * (xc ** 2 + yc ** 2))
            dlx = -0.08 * xc * lat
            dly = -0.08 * yc * lat
            env = torch.exp(-1.5 * z[:, None] ** 2)                     # [n, 1]
            denv = -3.0 * z[:, None] * env
            ang_c = ph_a + kz * z[:, None] + ch_ph[None, :]             # [n, 4]
            c_m = 0.55 * torch.cos(ang_c)
            s_m = -0.55 * torch.sin(ang_c)
            base = ch_w[None, :] * (1.0 + env * c_m)
            dbase_dz = ch_w[None, :] * (denv * c_m + env * s_m * kz)
            dbase_dp = ch_w[None, :] * (env * s_m)
            val = lat * base
            dx = dlx * base
            dy = dly * base
            dz = lat * dbase_dz
            dp = lat * dbase_dp
            out.append(torch.stack([val, dx, dy, dz, dp], -1)[:, :, None, :])  # [n, 4, 1, 5]
        return torch.stack(out, 1), None


def _make_case(sv, mode='on', seed=0):
    g = torch.Generator().manual_seed(seed)
    n = 3
    x_t = 0.25 * torch.randn(n, generator=g, dtype=torch.float64)
    y_t = 0.25 * torch.randn(n, generator=g, dtype=torch.float64)
    z_t = 0.15 * torch.randn(n, generator=g, dtype=torch.float64)
    F_t = torch.tensor([600.0, 900.0, 1200.0], dtype=torch.float64)
    Phi0 = 0.5 + 1.0 * torch.rand(n, generator=g, dtype=torch.float64)
    doff = 0.15 * torch.randn(n, 4, 2, generator=g, dtype=torch.float64)
    m = torch.full((n, 6), 0.85, dtype=torch.float64)
    psi = torch.tensor([[0.0, 2.09, 4.19, 0.4, 2.49, 4.59]], dtype=torch.float64).expand(n, 6).clone()
    k2 = torch.tensor([[[3.83, -0.02], [0.01, 3.85]]], dtype=torch.float64).expand(n, 2, 2).clone()
    delta = torch.full((n,), math.radians(2.85), dtype=torch.float64)

    if mode == 'on':
        th_true = torch.stack([x_t, y_t, z_t, F_t], 1)
    else:
        ton = torch.tensor([0.6, 1.3, 0.4], dtype=torch.float64)
        toff = torch.tensor([4.4, 5.2, 4.7], dtype=torch.float64)
        th_true = torch.stack([x_t, y_t, z_t, F_t, ton, toff], 1)
    sv._ctx = dict(k2=k2, delta=delta)
    with torch.no_grad():
        Y_clean, _ = sv.model(th_true, mode, Phi0, doff, m, psi, fit_phi=False)
    # Build well-conditioned full 24x24 lower Cholesky L and 24x3 Cpl
    A = 0.15 * torch.randn(n, 24, 24, generator=g, dtype=torch.float64)
    Lb = torch.tril(A, -1) + torch.diag_embed(12.0 + 4.0 * torch.rand(n, 24, generator=g, dtype=torch.float64))
    Cpl = 2.0 * torch.randn(n, 24, 3, generator=g, dtype=torch.float64)
    Y = Y_clean + 6.0 * torch.randn(Y_clean.shape, generator=g, dtype=torch.float64)
    dxy = torch.stack([x_t, y_t], 1) + 0.04 * torch.randn(n, 2, generator=g, dtype=torch.float64)
    z0 = z_t + 0.012 * torch.randn(n, generator=g, dtype=torch.float64)
    ls = torch.tensor([[math.log(0.12), math.log(0.12), math.log(0.03)]], dtype=torch.float64).expand(n, 3).clone()
    return dict(Y=Y, Lb=Lb, C=Cpl, dxy=dxy, z=z0, ls=ls, k2=k2, delta=delta), Phi0, doff, m, psi


def _solve_scalar(sv, Y, Lb, Cpl, base, Phi0, doff, m, psi, mode, w_loss):
    o = dict(base, Y=Y, Lb=Lb, C=Cpl)
    r = sv.solve_flat(o, Phi0, doff, m, psi, mode=mode, iters=60, zstarts=(0.0,),
                      kin0=None if mode == 'on' else torch.tensor([[600.0, 0.5, 4.5], [900.0, 1.2, 5.1], [1200.0, 0.4, 4.7]], dtype=torch.float64))
    return float((r['th'][:, :3] * w_loss).sum())


def test_fourpi_diff_fd_gradients_on_and_kin():
    sv = _SmoothFourPiSolve('cpu')
    w_loss = torch.tensor([[1.0, -0.7, 3.0], [-0.5, 1.2, -2.5], [0.8, 0.6, 2.0]], dtype=torch.float64)
    for mode in ('on', 'kin'):
        o, Phi0, doff, m, psi = _make_case(sv, mode=mode, seed=1 if mode == 'on' else 2)
        Y = o['Y'].clone().requires_grad_(True)
        Lb = o['Lb'].clone().requires_grad_(True)
        Cpl = o['C'].clone().requires_grad_(True)
        # Solve in float64 directly inside _attach_ift by using float64 solve_flat!
        # Note: solve_flat_diff runs no_grad LM in float32 by default for GPU speed; to test exact float64 IFT
        # we verify _attach_ift against exact float64 solve_flat (iters=60, tol=1e-12).
        from simcode.position_solve.fourpi_diff import _attach_ift
        o64 = dict(o, Y=Y.detach(), Lb=Lb.detach(), C=Cpl.detach())
        kin0 = None if mode == 'on' else torch.tensor([[600.0, 0.5, 4.5], [900.0, 1.2, 5.1], [1200.0, 0.4, 4.7]], dtype=torch.float64)
        with torch.no_grad():
            r64 = sv.solve(o64, Phi0, doff, m, psi, mode=mode, iters=120, zstarts=(0.0,), kin0=kin0,
                           active_set=False)
        mu_p = torch.stack([o['dxy'][:, 0], o['dxy'][:, 1], o['z']], 1)
        sp = torch.exp(o['ls'])
        th_d = _attach_ift(sv, r64['th'], Y, Lb, Cpl, mu_p, sp, Phi0, doff, m, psi, mode, 1.0,
                           k2=o['k2'], delta=o['delta'], exact_hess=True, hess_eps=1e-6)
        loss = (th_d[:, :3] * w_loss).sum()
        gY, gL, gC = torch.autograd.grad(loss, (Y, Lb, Cpl))

        # Central finite differences along random directions for Y, lower-triangular Lb, and Cpl
        gen = torch.Generator().manual_seed(99)
        for name, base_t, g_an, mask_tril, eps in [
            ('Y', Y.detach(), gY, False, 1e-3),
            ('Lb', Lb.detach(), gL, True, 1e-2),
            ('C', Cpl.detach(), gC, False, 1e-2),
        ]:
            d = torch.randn(base_t.shape, generator=gen, dtype=torch.float64)
            if mask_tril:
                d = torch.tril(d)
            d = d / d.norm()
            kw_p = dict(Y=Y.detach(), Lb=Lb.detach(), C=Cpl.detach())
            kw_m = dict(Y=Y.detach(), Lb=Lb.detach(), C=Cpl.detach())
            kw_p[name] = base_t + eps * d
            kw_m[name] = base_t - eps * d
            with torch.no_grad():
                rp = sv.solve(dict(o, **kw_p), Phi0, doff, m, psi, mode=mode, iters=200, init_th=r64['th'],
                              active_set=False)
                rm = sv.solve(dict(o, **kw_m), Phi0, doff, m, psi, mode=mode, iters=200, init_th=r64['th'],
                              active_set=False)
            fd = float(((rp['th'][:, :3] - rm['th'][:, :3]) * w_loss).sum() / (2 * eps))
            an = float((g_an * d).sum())
            rel = abs(an - fd) / max(abs(fd), 1e-9)
            assert rel < 1e-3, f"mode={mode} {name}: an={an:.6e} fd={fd:.6e} rel={rel:.2e}"


def test_solve_flat_diff_auto_and_empty():
    sv = _SmoothFourPiSolve('cpu')
    o, Phi0, doff, m, psi = _make_case(sv, mode='on', seed=3)
    o_f = {k: v.float() for k, v in o.items()}
    o_f['Y'].requires_grad_(True)
    o_f['Lb'].requires_grad_(True)
    o_f['C'].requires_grad_(True)
    res = solve_flat_diff(sv, o_f, Phi0.float(), doff.float(), m.float(), psi.float(), mode='auto', iters=20, zstarts=(0.0,))
    assert res['th'].shape == (3, 3) and res['sig'].shape == (3, 3)
    loss = res['th'].pow(2).sum()
    loss.backward()
    for k in ('Y', 'Lb', 'C'):
        assert o_f[k].grad is not None and torch.isfinite(o_f[k].grad).all() and o_f[k].grad.abs().sum() > 0

    # Empty batch
    o0 = {k: v[:0] for k, v in o_f.items()}
    r0 = solve_flat_diff(sv, o0, Phi0[:0].float(), doff[:0].float(), m[:0].float(), psi[:0].float(), mode='auto')
    assert r0['th'].shape == (0, 3)
