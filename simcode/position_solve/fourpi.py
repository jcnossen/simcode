"""Explicit 4Pi solve on the K read-outs per (frame, channel) of the 4Pi emitter network (no pixel fit): 4Pi-SIMFLUX
(T = 6 frames = 2 angles x 3 steps, the SIM pattern) or plain 4Pi (k = None: no pattern, one angle, delta = (0,), T
frames, e.g. T = 1).

Data per candidate: Y [n,T,4,K] (frame t, channel c, read-out window k; windows of simcode/emitter/fourpi.py) with a
K x K Cholesky factor per (t, c) Lb [n,T,4,K,K]; the network prior (dx, dy, z) +- sigma. Known: the SIM pattern per frame
(k_a, phase psi_t incl. drift and the candidate's absolute position, depth m_t), the 4Pi phase field value Phi0 at the
candidate (+ per-angle offset delta_a; ang[t] = the angle of frame t), the channel sub-pixel offsets doff [n,4,2], the
4Pi PSF spline table (LUT).
Model:
    E[Y_tck] = N_t sum_px w_k(px; theta) g_c(px; (x, y) + doff_c, z, Phi0 + delta_a(t))          (tables over (x, y, z))
Kinetic models:
    'on'   : N_t = F (1 + m_t cos(k_a r - psi_t))   (no pattern: N_t = F)               params x, y, z, F
    'kin'  : N_t = F q_t (1 + ...), q_t = overlap of frame t with [t_on, t_off]           params x, y, z, F, t_on, t_off
    'free' : N_t free per frame (z from the channel profile; x, y from the prior)       params x, y, z, N_1..T
  (T = 1: 'on' = 'free'; 'kin' is not defined)
fit_phi=True appends Phi (the 4Pi phase offset at the candidate) as a free parameter (start Phi0): the phase field is
measured from the population with z held by the prior. LM on the Gaussian NLL (whitened residuals) + the prior as
pseudo-observations, z starts around the prior (spacing Lambda / 2), best objective kept.
Window placement: the network places the windows at its prior p0 = (x, y, z), not at the unknown emitter position.
  * o['W'] [n,4,K,P,P] (the network's actual windows): exact model E[Y] = N sum_px W(px) g(px; theta) from the LUT;
  * o['p0'] [n,3] without W: first order in the displacement d = p0 - theta from the tables,
        E[Y] = N [A(theta) + (dA/dtheta - G(theta)) . d],   G = sum_px w(px; theta) dg/dtheta (PSF moves, window fixed);
  * neither: windows co-moving with theta (tables).
  * o['W'] [n,T,4,K,P,P] (per-frame windows, e.g. the effective windows of the 4Pi joint intensity solve,
    simcode/v1net/joint_fourpi.py) with o['Wsum'] [n,T,4,K]: exact model per frame; K is any number of read-outs.
Background nuisance: with o['Wsum'] [n,4,K] (window sums) and o['sb'] [n,4] (prior sd, e/px) a residual background per
channel b_c, common to the T frames, is fitted: E[Y] += b_c Wsum[c, k], prior b_c ~ N(0, sb^2).
The pattern is a 1D wave per angle (k along x / y) or, with self.k2 = ((kx, ky), (kx, ky)), the full 2D wave vectors.
self.coh_scale scales the interference terms of the PSF model (real data: in-situ contrast).
self.luts_angle (optional, per-frame windows only): one LUT per SIM angle (an excitation-angle dependent PSF); default: self.lut.

  FourPiSolve(lut, wins, wsd, P, k, delta, dev, ang, zr)   .build_table(), .solve(o, Phi0, doff, m, psi, mode, ...)
      plain 4Pi: FourPiSolve(lut, wins, k=None, delta=(0.0,), ang=(0,) * T, zr=...); m, psi are then ignored (None)
  psi_from_eps(eps), kin_start / kin_starts (kinetics starts), best_of (lower objective of two solves)
"""
import math
import torch
from simcode.simulate.fourpi_patches import DELTA_A, K_PAT
from simcode.psf import fourpi_component

WINDOWS_TC = (('mf', 0.003), ('gauss', 1.0))
WINDOWS_K = (('mf', 0.003), ('cr', 0.003), ('ci', 0.003), ('flat', 0.0))
WINDOWS_PLAIN = WINDOWS_K + (('dx', 0.003), ('dy', 0.003), ('dz', 0.003))


def window(kind, par, inc, ex, ey, coh=None, grad=None):
    """Canonical read-out window ('mf', 'inc', 'gauss', 'flat', 'cr', 'ci', 'dx', 'dy', 'dz')."""
    if kind in ('dx', 'dy', 'dz'):
        return grad['xyz'.index(kind[1])] / (inc + par)
    if kind in ('cr', 'ci'):
        return coh[0 if kind == 'cr' else 1] / (inc + par)
    if kind == 'mf':
        u = inc / (inc + par)
        return u / (u * inc).sum((-1, -2), keepdim=True) * inc.sum((-1, -2), keepdim=True)
    if kind == 'inc':
        return inc / (inc * inc).sum((-1, -2), keepdim=True) * inc.sum((-1, -2), keepdim=True)
    if kind == 'flat':
        return torch.ones_like(inc)
    if kind == 'gauss':
        return torch.exp(-(ex ** 2 + ey ** 2) / (2 * par ** 2))
    raise ValueError(kind)


ANG = (0, 0, 0, 1, 1, 1)


def psi_from_eps(eps, pattern_frames=None):
    """Sim convention -> per-frame pattern phases [n, T]: psi_t = 2 pi s / S_a + eps_a."""
    if pattern_frames is None:
        return torch.stack([2 * math.pi * s / 3 + eps[:, a] for a in range(2) for s in range(3)], 1)
    T = sum(len(row) for row in pattern_frames)
    out = [None] * T
    for a, row in enumerate(pattern_frames):
        S_a = len(row)
        for j, frame_idx in enumerate(row):
            out[int(frame_idx)] = 2 * math.pi * j / S_a + eps[:, a]
    return torch.stack(out, 1)


class FourPiSolve:
    def __init__(self, lut, wins=WINDOWS_TC, wsd=1.0, P=15, k=K_PAT, delta=DELTA_A, dev='cuda', ang=ANG, zr=(-0.6, 0.6),
                 coh_scale=1.0, luts_angle=None, k2=None):
        """k: SIM wave numbers per angle (None: no pattern); delta: 4Pi phase offset per angle; ang: angle of every frame
        (T = len(ang)); zr: z range of the solve (um)"""
        self.lut, self.wsd, self.P, self.dev, self.delta = lut, wsd, P, dev, tuple(delta)
        self.k = tuple(k) if k is not None else None
        self.ang, self.T, self.zr = tuple(ang), len(ang), tuple(zr)
        if max(self.ang) >= len(self.delta): raise ValueError('FourPiSolve: an angle index of ang has no delta')
        o = torch.arange(P, device=dev, dtype=torch.float32) - (P - 1) / 2
        self.oy, self.ox = torch.meshgrid(o, o, indexing='ij')
        self.wins = tuple(wins); self.K = len(self.wins)
        self.coh_scale = float(coh_scale)
        self.luts_angle = list(luts_angle) if luts_angle is not None else None
        self.k2 = k2
        self.tab = None
        self.tab_lim = None
        self.tabs_angle = None

    def configure_for_net(self, int_net, use_wcan_lut=False):
        """Configure readout dimensionality and optional 3D LUT tables for a loaded 4Pi intensity network."""
        arch = getattr(int_net, 'arch', '')
        tau = getattr(int_net, 'tau', 0.003)
        ridge = getattr(int_net, 'ridge', 1e-6)
        if arch == 'fourpi_24_unet':
            self.K = 1
            self.wins = (('mf', tau),)
            self.build_mf_tables(tau=tau)
        elif arch == 'fourpi_3_unet':
            self.K = 3
            self.wins = (('inc', 0.0),) * 3
            self.build_k3_tables(tau=tau, ridge=ridge)
        elif arch == 'framewise_int_4pi':
            self.K = 1
            self.wins = (('flat', 0.0),)
            self.build_flat_tables()
        elif getattr(int_net, 'wls_free', False) and use_wcan_lut:
            self.build_wcan_tables(tau=tau, ridge=ridge)

    def build_table(self, xr=3.5, hx=0.1, zr=(-0.6, 0.6), hz=0.005, chunk=8192):
        """Tabulate the read-out sums [c, comp (inc, cr, ci), k] and their derivatives on an (x, y, z) grid"""
        dev = self.dev; K = self.K
        xs = torch.arange(-xr, xr + 1e-6, hx, device=dev); zs = torch.arange(zr[0], zr[1] + 1e-6, hz, device=dev)
        Z, Y, X = torch.meshgrid(zs, xs, xs, indexing='ij')
        pos = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
        vals = []
        for i in range(0, len(pos), chunk):
            p = pos[i:i + chunk]
            ex = self.ox[None] - p[:, 0, None, None]; ey = self.oy[None] - p[:, 1, None, None]
            row = []; grow = [[], [], []]
            for c in range(4):
                ev = [fourpi_component(self.lut, k, c, p, True) for k in range(3)]
                inc = ev[0][0].clamp(min=1e-7)
                ws = [window(k, par, inc, ex, ey, (ev[1][0], ev[2][0]), ev[0][1:]) for k, par in self.wins]
                for v, gx, gy, gz in ev:
                    row += [(w * v).sum((-1, -2)) for w in ws]
                    for j, gg in enumerate((gx, gy, gz)):
                        grow[j] += [(w * gg).sum((-1, -2)) for w in ws]
            vals.append(torch.stack(row + grow[0] + grow[1] + grow[2], 1))
        VG = torch.cat(vals).T.reshape(48 * K, len(zs), len(xs), len(xs))
        V = VG[:12 * K]
        dX = torch.gradient(V, spacing=hx, dim=3)[0]; dY = torch.gradient(V, spacing=hx, dim=2)[0]
        dZ = torch.gradient(V, spacing=hz, dim=1)[0]
        self.tab = torch.cat([V, dX, dY, dZ, VG[12 * K:]])[None].contiguous(); self.tab_lim = (xr, zr)   # [1, 84 K, z, y, x]

    def build_wcan_tables(self, xr=2.5, hx=0.1, zr=None, hz=0.01, tau=0.003, ridge=1e-6, chunk=4096):
        """Tabulate W_can(p) @ [inc, coh*cr, coh*ci] and its PSF gradients per angle LUT for fast 3D LUT search.
        Stores self.tabs_angle: list of [4, 21*K, nz, ny, nx] (one per angle LUT), plus self._wcan_meta."""
        from simcode.intensity_solve.fourpi import canonical_basis_and_W
        dev = self.dev
        K = 7
        self.K = K
        coh = float(getattr(self, 'coh_scale', 1.0))
        la = getattr(self, 'luts_angle', None)
        luts = [self.lut] if la is None else list(la)
        zr = self.zr if zr is None else tuple(zr)
        xs = torch.arange(-xr, xr + 1e-6, hx, device=dev)
        zs = torch.arange(zr[0], zr[1] + 1e-6, hz, device=dev)
        Z, Y, X = torch.meshgrid(zs, xs, xs, indexing='ij')
        pos = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)   # [M, 3]
        nz, ny, nx = len(zs), len(xs), len(xs)
        tabs = []
        with torch.no_grad():
            for lut_ in luts:
                Sp = lut_.spline
                idx = Sp.spline_index.T[None]                                 # [1, 4, 3]
                vals = []
                for i in range(0, len(pos), chunk):
                    p = pos[i:i + chunk]                                      # [m, 3]
                    m_ = len(p)
                    pc = p[:, None, :].expand(m_, 4, 3)                       # [m, 4, 3]
                    _, W_can = canonical_basis_and_W([lut_], pc, coh=1.0, tau=tau, ridge=ridge)
                    Wc = W_can[:, 0]                                          # [m, 4, 7, Q]
                    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                        v, gx, gy, gz = Sp.evaluate_splines(pc[:, :, None, :], idx, True)  # [m, 4, 3, P, P]
                    Q = v.shape[-2] * v.shape[-1]
                    ev = torch.stack([v, gx, gy, gz], 2).reshape(m_, 4, 4, 3, Q)
                    if coh != 1.0:
                        ev = torch.cat([ev[..., :1, :], ev[..., 1:, :] * coh], -2)
                    # Contraction over Q: [m, 4, 7, Q] @ [m, 4, Q, 12] -> [m, 4, 7, 4, 3]
                    Kt = torch.matmul(Wc, ev.reshape(m_, 4, 12, Q).transpose(-1, -2)).reshape(m_, 4, K, 4, 3)
                    # Reorder to [m, 4, 4(val,gx,gy,gz), 3(comp), K]
                    vals.append(Kt.permute(0, 1, 3, 4, 2))
                VG = torch.cat(vals, 0)                                       # [M, 4, 4, 3, K]
                VG = VG.permute(1, 2, 3, 4, 0).reshape(4, 12 * K, nz, ny, nx) # [4, 4*3*K, nz, ny, nx]
                V = VG[:, :3 * K]                                             # [4, 3*K, nz, ny, nx]
                dX = torch.gradient(V, spacing=hx, dim=4)[0]
                dY = torch.gradient(V, spacing=hx, dim=3)[0]
                dZ = torch.gradient(V, spacing=hz, dim=2)[0]
                # [4, 7(val,dX,dY,dZ,gx,gy,gz)*3*K, nz, ny, nx]
                tab_a = torch.cat([V, dX, dY, dZ, VG[:, 3 * K:]], 1).contiguous()
                tabs.append(tab_a)
        self.tabs_angle = tabs
        self.tab_lim = (xr, zr)
        self._wcan_meta = dict(coh=coh, tau=float(tau), ridge=float(ridge))

    def build_mf_tables(self, xr=2.0, hx=0.2, zr=None, hz=0.005, tau=0.003, chunk=4096):
        """Tabulate K=1 matched-filter w0(p) @ [inc, coh*cr, coh*ci] and its PSF gradients per angle LUT.
        Stores self.tabs_angle: list of [4, 21, nz, ny, nx] (one per angle LUT, ~35 MB each, builds in <0.5 s)."""
        dev = self.dev
        self.K = 1
        coh = float(getattr(self, 'coh_scale', 1.0))
        la = getattr(self, 'luts_angle', None)
        luts = [self.lut] if la is None else list(la)
        zr = self.zr if zr is None else tuple(zr)
        xs = torch.arange(-xr, xr + 1e-6, hx, device=dev)
        zs = torch.arange(zr[0], zr[1] + 1e-6, hz, device=dev)
        Z, Y, X = torch.meshgrid(zs, xs, xs, indexing='ij')
        pos = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)   # [M, 3]
        nz, ny, nx = len(zs), len(xs), len(xs)
        tabs = []
        with torch.no_grad():
            for lut_ in luts:
                Sp = lut_.spline
                idx = Sp.spline_index.T[None]                                 # [1, 4, 3]
                vals = []
                for i in range(0, len(pos), chunk):
                    p = pos[i:i + chunk]
                    m_ = len(p)
                    pc = p[:, None, :].expand(m_, 4, 3)                       # [m, 4, 3]
                    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                        v, gx, gy, gz = Sp.evaluate_splines(pc[:, :, None, :], idx, True)  # [m, 4, 3, P, P]
                    Q = v.shape[-2] * v.shape[-1]
                    inc_raw = v[:, :, 0].reshape(m_, 4, Q)
                    inc_pos = inc_raw.clamp(min=0.0)
                    u = inc_pos / (inc_pos + float(tau))
                    w0 = u / (u * inc_raw).sum(-1, keepdim=True).clamp(min=1e-12) * inc_raw.sum(-1, keepdim=True)  # [m, 4, Q]
                    ev = torch.stack([v, gx, gy, gz], 2).reshape(m_, 4, 4, 3, Q)
                    if coh != 1.0:
                        ev = torch.cat([ev[..., :1, :], ev[..., 1:, :] * coh], -2)
                    Kt = (w0[:, :, None, None, :] * ev).sum(-1)[..., None]    # [m, 4, 4(val,gx,gy,gz), 3(comp), 1]
                    vals.append(Kt)
                VG = torch.cat(vals, 0)                                       # [M, 4, 4, 3, 1]
                VG = VG.permute(1, 2, 3, 4, 0).reshape(4, 12, nz, ny, nx)     # [4, 12, nz, ny, nx]
                V = VG[:, :3]                                                 # [4, 3, nz, ny, nx]
                dX = torch.gradient(V, spacing=hx, dim=4)[0]
                dY = torch.gradient(V, spacing=hx, dim=3)[0]
                dZ = torch.gradient(V, spacing=hz, dim=2)[0]
                tab_a = torch.cat([V, dX, dY, dZ, VG[:, 3:]], 1).contiguous() # [4, 21, nz, ny, nx]
                tabs.append(tab_a)
        self.tabs_angle = tabs
        self.tab_lim = (xr, zr)
        self._mf_meta = dict(coh=coh, tau=float(tau))

    def build_flat_tables(self, xr=2.0, hx=0.2, zr=None, hz=0.005, chunk=4096):
        """Tabulate K=1 flat-sum (w = 1 over the spline support) [inc, coh*cr, coh*ci] and PSF gradients per angle LUT
        for FramewiseIntNet4Pi (whose I[t, c] = sum_{px} own[t, c, px] is the total rendered photons per frame & channel)."""
        dev = self.dev
        self.K = 1
        coh = float(getattr(self, 'coh_scale', 1.0))
        la = getattr(self, 'luts_angle', None)
        luts = [self.lut] if la is None else list(la)
        zr = self.zr if zr is None else tuple(zr)
        xs = torch.arange(-xr, xr + 1e-6, hx, device=dev)
        zs = torch.arange(zr[0], zr[1] + 1e-6, hz, device=dev)
        Z, Y, X = torch.meshgrid(zs, xs, xs, indexing='ij')
        pos = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
        nz, ny, nx = len(zs), len(xs), len(xs)
        tabs = []
        with torch.no_grad():
            for lut_ in luts:
                Sp = lut_.spline
                idx = Sp.spline_index.T[None]
                vals = []
                for i in range(0, len(pos), chunk):
                    p = pos[i:i + chunk]
                    m_ = len(p)
                    pc = p[:, None, :].expand(m_, 4, 3)
                    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                        v, gx, gy, gz = Sp.evaluate_splines(pc[:, :, None, :], idx, True)
                    Q = v.shape[-2] * v.shape[-1]
                    ev = torch.stack([v, gx, gy, gz], 2).reshape(m_, 4, 4, 3, Q)
                    if coh != 1.0:
                        ev = torch.cat([ev[..., :1, :], ev[..., 1:, :] * coh], -2)
                    Kt = ev.sum(-1)[..., None]                                # [m, 4, 4(val,gx,gy,gz), 3(comp), 1]
                    vals.append(Kt)
                VG = torch.cat(vals, 0)
                VG = VG.permute(1, 2, 3, 4, 0).reshape(4, 12, nz, ny, nx)
                V = VG[:, :3]
                dX = torch.gradient(V, spacing=hx, dim=4)[0]
                dY = torch.gradient(V, spacing=hx, dim=3)[0]
                dZ = torch.gradient(V, spacing=hz, dim=2)[0]
                tab_a = torch.cat([V, dX, dY, dZ, VG[:, 3:]], 1).contiguous()
                tabs.append(tab_a)
        self.tabs_angle = tabs
        self.tab_lim = (xr, zr)
        self._flat_meta = dict(coh=coh)

    def build_k3_tables(self, xr=2.0, hx=0.2, zr=None, hz=0.005, tau=0.003, ridge=1e-6, chunk=4096):
        """Tabulate K=3 biorthogonal W3(p) @ [inc, coh*cr, coh*ci] and PSF gradients per angle LUT for FourPi3BasisIntensityUNet.
        Stores self.tabs_angle: list of [4, 63, nz, ny, nx] (~107 MB/angle, builds in ~2.5 s)."""
        from simcode.intensity_solve.fourpi_emitter_net import canonical_basis3_and_W3
        dev = self.dev
        K = 3
        self.K = K
        coh = float(getattr(self, 'coh_scale', 1.0))
        la = getattr(self, 'luts_angle', None)
        luts = [self.lut] if la is None else list(la)
        zr = self.zr if zr is None else tuple(zr)
        xs = torch.arange(-xr, xr + 1e-6, hx, device=dev)
        zs = torch.arange(zr[0], zr[1] + 1e-6, hz, device=dev)
        Z, Y, X = torch.meshgrid(zs, xs, xs, indexing='ij')
        pos = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
        nz, ny, nx = len(zs), len(xs), len(xs)
        tabs = []
        with torch.no_grad():
            for lut_ in luts:
                Sp = lut_.spline
                idx = Sp.spline_index.T[None]
                vals = []
                for i in range(0, len(pos), chunk):
                    p = pos[i:i + chunk]
                    m_ = len(p)
                    pc = p[:, None, :].expand(m_, 4, 3)
                    _, W3, _, _ = canonical_basis3_and_W3([lut_], pc, coh=1.0, tau=tau, ridge=ridge)
                    Wc = W3[:, 0]                                             # [m, 4, 3, Q]
                    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                        v, gx, gy, gz = Sp.evaluate_splines(pc[:, :, None, :], idx, True)
                    Q = v.shape[-2] * v.shape[-1]
                    ev = torch.stack([v, gx, gy, gz], 2).reshape(m_, 4, 4, 3, Q)
                    if coh != 1.0:
                        ev = torch.cat([ev[..., :1, :], ev[..., 1:, :] * coh], -2)
                    Kt = torch.matmul(Wc, ev.reshape(m_, 4, 12, Q).transpose(-1, -2)).reshape(m_, 4, K, 4, 3)
                    vals.append(Kt.permute(0, 1, 3, 4, 2))
                VG = torch.cat(vals, 0)
                VG = VG.permute(1, 2, 3, 4, 0).reshape(4, 12 * K, nz, ny, nx)
                V = VG[:, :3 * K]
                dX = torch.gradient(V, spacing=hx, dim=4)[0]
                dY = torch.gradient(V, spacing=hx, dim=3)[0]
                dZ = torch.gradient(V, spacing=hz, dim=2)[0]
                tab_a = torch.cat([V, dX, dY, dZ, VG[:, 3 * K:]], 1).contiguous()
                tabs.append(tab_a)
        self.tabs_angle = tabs
        self.tab_lim = (xr, zr)
        self._k3_meta = dict(coh=coh, tau=float(tau), ridge=float(ridge))

    def readout_k(self, x, y, z, Phi, doff, ctx=None):
        """A [n,A (angle),4,K,5]: value, d/dx, d/dy, d/dz, d/dPhi (window co-moving); G [n,A,4,K,3]: d/d(x, y, z) of the
        PSF under a fixed window"""
        K = self.K; nA = len(self.delta)
        ctx = ctx if ctx is not None else (getattr(self, '_ctx', None) or {})
        W = ctx.get('W')
        if W is not None:
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                if W.dim() == 6 and not ctx.get('W_per_angle', False) and W.shape[1] == self.T:
                    return self._readout_frames(x, y, z, Phi, doff, W)
                return self._readout_angle(x, y, z, Phi, doff, W)
        tabs_bank = getattr(self, 'tabs_bank', None)
        lut_i = ctx.get('lut_i')
        if tabs_bank is not None and lut_i is not None:
            xr, zr = self.tab_lim
            n = len(x)
            delta_n = ctx.get('delta')
            n_psf = int(self._tabs_bank_npsf)
            pc = torch.stack([x[:, None] + doff[:, :, 0], y[:, None] + doff[:, :, 1], z[:, None].expand(n, 4)], -1)  # [n, 4, 3]
            g = torch.stack([pc[..., 0] / xr, pc[..., 1] / xr, (pc[..., 2] - zr[0]) / (zr[1] - zr[0]) * 2 - 1], -1)   # [n, 4, 3]
            grid = g.permute(1, 0, 2)[:, :, None, None, :].to(tabs_bank[0].dtype)                                      # [4, n, 1, 1, 3]
            ar = torch.arange(n, device=x.device)
            out = []
            for a in range(nA):
                tab_a = tabs_bank[0 if len(tabs_bank) == 1 else a]                                                     # [4, n_psf*12*K, nz, ny, nx]
                o = torch.nn.functional.grid_sample(tab_a, grid, mode='bilinear', align_corners=True, padding_mode='border')
                # [4, n_psf, 4, 3, K, n] -> non-adjacent fancy index (lut_i, ar) moves n to dim 0 -> [n, 4, 4, 3, K]
                Kt = o[:, :, :, 0, 0].reshape(4, n_psf, 4, 3, K, n)[:, lut_i, :, :, :, ar].to(x.dtype)
                da = (delta_n if (delta_n is not None and a > 0) else self.delta[a])
                ph = Phi + da
                cP, sP = torch.cos(ph)[:, None, None, None], torch.sin(ph)[:, None, None, None]
                val = Kt[:, :, :, 0] + cP * Kt[:, :, :, 1] - sP * Kt[:, :, :, 2]                                       # [n, 4, 4, K]
                dp = -sP * Kt[:, :, :1, 1] - cP * Kt[:, :, :1, 2]                                                      # [n, 4, 1, K]
                out.append(torch.cat([val, dp], 2).transpose(2, 3))                                                    # [n, 4, K, 5]
            return torch.stack(out, 1), None
        tabs_a = getattr(self, 'tabs_angle', None)
        if tabs_a is not None:
            xr, zr = self.tab_lim
            n = len(x)
            delta_n = ctx.get('delta')
            out = [[] for _ in range(nA)]; outg = [[] for _ in range(nA)]
            for c in range(4):
                pc = torch.stack([x + doff[:, c, 0], y + doff[:, c, 1], z], 1)
                g = torch.stack([pc[:, 0] / xr, pc[:, 1] / xr, (pc[:, 2] - zr[0]) / (zr[1] - zr[0]) * 2 - 1], -1)
                grid = g[None, :, None, None, :]
                for a in range(nA):
                    tab_c = tabs_a[0 if len(tabs_a) == 1 else a][c:c + 1]     # [1, 21*K, nz, ny, nx]
                    o = torch.nn.functional.grid_sample(tab_c, grid, mode='bilinear', align_corners=True, padding_mode='border')
                    Kt = o[0, :, :, 0, 0].T.reshape(n, 7, 3, K)               # [n, (val,dx,dy,dz,gx,gy,gz), comp, K]
                    da = (delta_n if (delta_n is not None and a > 0) else self.delta[a])
                    ph = Phi + da
                    cP, sP = torch.cos(ph)[:, None, None], torch.sin(ph)[:, None, None]
                    val = Kt[:, :, 0] + cP * Kt[:, :, 1] - sP * Kt[:, :, 2]   # [n, 7, K]
                    dp = -sP * Kt[:, :1, 1] - cP * Kt[:, :1, 2]
                    out[a].append(torch.cat([val[:, :4], dp], 1).transpose(1, 2))
                    outg[a].append(val[:, 4:].transpose(1, 2))
            return (torch.stack([torch.stack(out[a], 1) for a in range(nA)], 1),
                    torch.stack([torch.stack(outg[a], 1) for a in range(nA)], 1))
        out = [[] for _ in range(nA)]; outg = [[] for _ in range(nA)]
        xr, zr = self.tab_lim
        for c in range(4):
            pc = torch.stack([x + doff[:, c, 0], y + doff[:, c, 1], z], 1)
            g = torch.stack([pc[:, 0] / xr, pc[:, 1] / xr, (pc[:, 2] - zr[0]) / (zr[1] - zr[0]) * 2 - 1], -1)
            o = torch.nn.functional.grid_sample(self.tab, g[None, :, None, None, :], mode='bilinear', align_corners=True,
                                                padding_mode='border')
            Kt = o[0, :, :, 0, 0].T.reshape(-1, 7, 4, 3, K)[:, :, c]                  # [n, (val, dx, dy, dz, gx, gy, gz), comp, K]
            for a in range(nA):
                ph = Phi + self.delta[a]
                cP, sP = torch.cos(ph)[:, None, None], torch.sin(ph)[:, None, None]
                val = Kt[:, :, 0] + cP * Kt[:, :, 1] - sP * Kt[:, :, 2]              # [n, 7, K]
                dp = -sP * Kt[:, :1, 1] - cP * Kt[:, :1, 2]
                out[a].append(torch.cat([val[:, :4], dp], 1).transpose(1, 2))        # [n, K, 5]
                outg[a].append(val[:, 4:].transpose(1, 2))                           # [n, K, 3]
        return (torch.stack([torch.stack(out[a], 1) for a in range(nA)], 1),
                torch.stack([torch.stack(outg[a], 1) for a in range(nA)], 1))

    def _readout_angle(self, x, y, z, Phi, doff, W):
        """Batched 12-spline + bmm readout for angle-shared W [n, 4, K, P, P] or per-angle W [n, nA, 4, K, P, P] -> (A [n, nA, 4, K, 5], None)."""
        kc = getattr(self, 'coh_scale', 1.0)
        la = getattr(self, 'luts_angle', None)
        n = len(x)
        nA = len(self.delta)
        K = W.shape[-3]
        Q = W.shape[-2] * W.shape[-1]
        pos_c = torch.stack([x[:, None] + doff[:, :, 0], y[:, None] + doff[:, :, 1], z[:, None].expand(n, 4)], -1)
        pos_q = pos_c[:, :, None, :]                                          # [n, 4, 1, 3]
        W_is_ang = (W.dim() == 6)
        luts = [self.lut] if la is None else list(la)
        ev_cache = {}
        A_list = []
        for a in range(nA):
            li = 0 if len(luts) == 1 else a
            if li not in ev_cache:
                Sp = luts[li].spline
                idx = Sp.spline_index.T[None]
                v, gx, gy, gz = Sp.evaluate_splines(pos_q, idx, True)         # [n, 4, 3, P, P]
                ev = torch.stack([v, gx, gy, gz], 2).reshape(n * 4, 12, Q).transpose(1, 2)  # [4n, Q, 12]
                ev_cache[li] = ev
            ev_t = ev_cache[li]
            Wa = (W[:, 0 if W.shape[1] == 1 else a] if W_is_ang else W).reshape(n * 4, K, Q)
            Kt = torch.bmm(Wa, ev_t).reshape(n, 4, K, 4, 3).permute(0, 1, 3, 4, 2)  # [n, 4, 4(val,dx,dy,dz), 3(comp), K]
            if kc != 1.0:
                Kt = torch.cat([Kt[..., :1, :], Kt[..., 1:, :] * kc], -2)
            ph = Phi + self.delta[a]
            cP, sP = torch.cos(ph)[:, None, None, None], torch.sin(ph)[:, None, None, None]
            val = Kt[:, :, :, 0] + cP * Kt[:, :, :, 1] - sP * Kt[:, :, :, 2]  # [n, 4, 4, K]
            dp = -sP * Kt[:, :, :1, 1] - cP * Kt[:, :, :1, 2]                 # [n, 4, 1, K]
            A_list.append(torch.cat([val, dp], 2).transpose(2, 3))            # [n, 4, K, 5]
        return torch.stack(A_list, 1), None

    def _readout_frames(self, x, y, z, Phi, doff, W):
        """Batched 12-spline + angle-filtered bmm readout for per-frame W [n, T, 4, K, P, P] -> (A [n, T, 4, K, 5], 'per_frame')."""
        kc = getattr(self, 'coh_scale', 1.0)
        la = getattr(self, 'luts_angle', None)
        n, T, C, K, P1, P2 = W.shape
        Q = P1 * P2
        pos_c = torch.stack([x[:, None] + doff[:, :, 0], y[:, None] + doff[:, :, 1], z[:, None].expand(n, 4)], -1)
        pos_q = pos_c[:, :, None, :]                                          # [n, 4, 1, 3]
        luts = [self.lut] if la is None else list(la)
        A_out = torch.empty((n, T, C, K, 5), device=x.device, dtype=x.dtype)
        for li, lut_ in enumerate(luts):
            t_idx = list(range(T)) if la is None else [t for t in range(T) if self.ang[t] == li]
            if not t_idx:
                continue
            Sp = lut_.spline
            idx = Sp.spline_index.T[None]
            v, gx, gy, gz = Sp.evaluate_splines(pos_q, idx, True)             # [n, 4, 3, P, P]
            ev_t = torch.stack([v, gx, gy, gz], 2).reshape(n * 4, 12, Q).transpose(1, 2)  # [4n, Q, 12]
            Wt = W[:, t_idx].permute(0, 2, 1, 3, 4, 5).reshape(n * 4, len(t_idx) * K, Q)
            Kt = torch.bmm(Wt, ev_t).reshape(n, 4, len(t_idx), K, 4, 3).permute(0, 2, 1, 4, 5, 3)  # [n, Ta, 4, 4, 3, K]
            if kc != 1.0:
                Kt = torch.cat([Kt[..., :1, :], Kt[..., 1:, :] * kc], -2)
            del_t = torch.tensor([self.delta[self.ang[t]] for t in t_idx], device=x.device, dtype=x.dtype)
            ph = Phi[:, None] + del_t[None, :]                                # [n, Ta]
            cP, sP = torch.cos(ph)[:, :, None, None, None], torch.sin(ph)[:, :, None, None, None]
            val = Kt[..., 0, :] + cP * Kt[..., 1, :] - sP * Kt[..., 2, :]     # [n, Ta, 4, 4, K]
            dp = -sP * Kt[:, :, :, :1, 1, :] - cP * Kt[:, :, :, :1, 2, :]     # [n, Ta, 4, 1, K]
            A_a = torch.cat([val, dp], 3).transpose(3, 4)                     # [n, Ta, 4, K, 5]
            A_out[:, t_idx] = A_a
        return A_out, 'per_frame'

    def pattern(self, x, y, m, psi, k2=None):
        """m [n,T] or [n], psi [n,T] -> factor, d/dx, d/dy [n,T]; 1D wave per angle (self.k) or the full 2D wave vectors
        (k2, per-emitter ctx['k2'] [n, 2, 2], or self.k2): the estimated pattern is rotated by a few mrad, which the 1D form puts into psi at the candidate pixel only.
        No pattern (self.k None and k2 None): factor 1, derivatives 0 (m, psi ignored)."""
        if k2 is None:
            ctx = getattr(self, '_ctx', None) or {}
            k2 = ctx.get('k2') if ctx.get('k2') is not None else getattr(self, 'k2', None)
        if self.k is None and k2 is None:
            one = torch.ones(len(x), self.T, device=x.device, dtype=x.dtype)
            return one, torch.zeros_like(one), torch.zeros_like(one)
        m = m if m.dim() == 2 else m[:, None].expand(-1, self.T)
        k2_batch = torch.is_tensor(k2) and k2.dim() == 3
        P = []; dPx = []; dPy = []
        for t in range(self.T):
            a = self.ang[t]
            if k2 is None:
                r = x if a == 0 else y
                arg = self.k[a] * r - psi[:, t]
                P.append(1 + m[:, t] * torch.cos(arg))
                d = -m[:, t] * self.k[a] * torch.sin(arg)
                dPx.append(d if a == 0 else torch.zeros_like(d)); dPy.append(d if a == 1 else torch.zeros_like(d))
            elif k2_batch:
                kx, ky = k2[:, a, 0], k2[:, a, 1]
                arg = kx * x + ky * y - psi[:, t]
                P.append(1 + m[:, t] * torch.cos(arg))
                d = -m[:, t] * torch.sin(arg)
                dPx.append(d * kx); dPy.append(d * ky)
            else:
                arg = k2[a][0] * x + k2[a][1] * y - psi[:, t]
                P.append(1 + m[:, t] * torch.cos(arg))
                d = -m[:, t] * torch.sin(arg)
                dPx.append(d * k2[a][0]); dPy.append(d * k2[a][1])
        return torch.stack(P, 1), torch.stack(dPx, 1), torch.stack(dPy, 1)

    def model(self, th, mode, Phi0, doff, m, psi, fit_phi=False, ctx=None, k2=None):
        """-> pred [n,T,4,K] and J [n,T,4,K,p]; parameter order: x, y, z, kinetics..., [Phi], [b_0..b_3]"""
        ctx = ctx if ctx is not None else (getattr(self, '_ctx', None) or {})
        p0, Wsum = ctx.get('p0'), ctx.get('Wsum')
        nb = 4 if Wsum is not None else 0
        x, y, z = th[:, 0], th[:, 1], th[:, 2]
        Phi = th[:, th.shape[1] - 1 - nb] if fit_phi else Phi0
        T = self.T
        ang = torch.tensor(self.ang, device=th.device)
        prev_ctx = getattr(self, '_ctx', None)
        self._ctx = ctx
        try:
            if type(self).readout_k is FourPiSolve.readout_k:
                A, G = self.readout_k(x, y, z, Phi, doff, ctx=ctx)
            else:
                A, G = self.readout_k(x, y, z, Phi, doff)
        finally:
            self._ctx = prev_ctx
        if isinstance(G, str):        # per-frame windows: A is already per frame
            G = None
        else:
            A = A[:, ang]                                                           # [n,T,4,K,5]
        if G is not None and p0 is not None:
            G = G[:, ang]                                                           # [n,T,4,K,3]   # windows fixed at p0: first order in the displacement; Jacobian = PSF derivative under a fixed window
            d = (p0 - th[:, :3])[:, None, None, None, :]
            A0 = A[..., 0] + ((A[..., 1:4] - G) * d).sum(-1)
            A = torch.cat([A0[..., None], G, A[..., 4:5]], -1)
        n, p = th.shape
        nk = {'on': 1, 'kin': 3, 'free': T}[mode]
        if mode == 'kin':
            F, ton, toff = th[:, 3], th[:, 4], th[:, 5]
            t = torch.arange(T, device=th.device, dtype=th.dtype)[None]
            a1 = torch.minimum(t + 1, toff[:, None]); a0 = torch.maximum(t, ton[:, None])
            q_raw = a1 - a0; q = q_raw.clamp(0, 1)
            dq_off = ((toff[:, None] < t + 1) & (toff[:, None] > t) & (q_raw > 0)).to(th.dtype)
            dq_on = -((ton[:, None] > t) & (ton[:, None] < t + 1) & (q_raw > 0)).to(th.dtype)
            Pt, dPx, dPy = self.pattern(x, y, m, psi, k2=k2 if k2 is not None else ctx.get('k2'))
            Nt = F[:, None] * q * Pt
            dN = torch.stack([F[:, None] * q * dPx, F[:, None] * q * dPy, torch.zeros_like(Pt), q * Pt,
                              F[:, None] * Pt * dq_on, F[:, None] * Pt * dq_off], -1)
        elif mode == 'on':
            F = th[:, 3]
            Pt, dPx, dPy = self.pattern(x, y, m, psi, k2=k2 if k2 is not None else ctx.get('k2'))
            Nt = F[:, None] * Pt
            dN = torch.stack([F[:, None] * dPx, F[:, None] * dPy, torch.zeros_like(Pt), Pt], -1)
        else:
            Nt = th[:, 3:3 + T]
            dN = torch.cat([torch.zeros(n, T, 3, device=th.device, dtype=th.dtype), torch.eye(T, device=th.device, dtype=th.dtype)[None].expand(n, T, T)], -1)
        npad = (1 if fit_phi else 0) + nb
        if npad:
            dN = torch.cat([dN, torch.zeros(n, T, npad, device=th.device, dtype=th.dtype)], -1)
        pred = Nt[:, :, None, None] * A[..., 0]
        geo = [A[..., 1:4], torch.zeros(*A.shape[:-1], nk, device=th.device, dtype=th.dtype)]
        if fit_phi:
            geo.append(A[..., 4:5])
        if nb:
            geo.append(torch.zeros(*A.shape[:-1], nb, device=th.device, dtype=th.dtype))
        J = Nt[:, :, None, None, None] * torch.cat(geo, -1) + dN[:, :, None, None, :] * A[..., 0:1]
        if nb:   # residual background per channel, common to the frames
            b = th[:, p - 4:]
            if Wsum.dim() == 4:      # per-frame window sums [n,T,4,K]
                pred = pred + b[:, None, :, None] * Wsum
                for c in range(4):
                    J[:, :, c, :, p - 4 + c] = Wsum[:, :, c, :]
            else:
                pred = pred + (b[:, :, None] * Wsum)[:, None]
                for c in range(4):
                    J[:, :, c, :, p - 4 + c] = Wsum[:, None, c, :]
        return pred, J

    def solve(self, o, Phi0, doff, m, psi, mode='on', iters=20, Lam=0.257, zstarts=(-0.5, 0.0, 0.5), prior_w=1.0,
              fit_phi=False, phistarts=None, crel=0.0, kin0=None, active_set=True, tol_xy=1e-4, tol_z=1e-4,
              tol_obj=1e-3, init_th=None, return_top2=False, k2=None):
        """o: Y [n,T,4,K], Lb [n,T,4,K,K] (Cholesky blocks), dxy, z, ls; optional p0 [n,3], W, W_per_angle,
        Wsum [n,4,K] + sb [n,4], z0 / xy0 (start values; the prior stays o['z'] / o['dxy']).
        Returns dict(th, obj, chi2, sig) (plus th2, obj2 if return_top2=True)."""
        dev = o['Y'].device; n = o['Y'].shape[0]; T = self.T; z_lo, z_hi = self.zr
        if mode == 'kin' and T < 2: raise ValueError("FourPiSolve: mode 'kin' needs T >= 2 frames")
        Y = o['Y']; Lb = o['Lb']
        Cpl = o.get('C')
        full_ctx = dict(p0=o.get('p0'), Wsum=o.get('Wsum'), W=o.get('W'), W_per_angle=bool(o.get('W_per_angle', False)),
                        k2=o.get('k2'), delta=o.get('delta'), lut_i=o.get('lut_i'))
        self._ctx = full_ctx
        nb = 4 if o.get('Wsum') is not None else 0
        sb_full = o.get('sb')
        sp = torch.exp(o['ls'])
        mu_p = torch.stack([o['dxy'][:, 0], o['dxy'][:, 1], o['z']], 1)

        def resid(th_s, idx=None):
            if idx is None:
                ctx_s = full_ctx
                Y_s, Lb_s, Phi_s, doff_s = Y, Lb, Phi0, doff
                Cpl_s = Cpl
                m_s, psi_s, mu_s, sp_s, sb_s = m, psi, mu_p, sp, sb_full
                ns = n
            else:
                ctx_s = dict(
                    p0=None if full_ctx['p0'] is None else full_ctx['p0'][idx],
                    Wsum=None if full_ctx['Wsum'] is None else full_ctx['Wsum'][idx],
                    W=None if full_ctx['W'] is None else full_ctx['W'][idx],
                    W_per_angle=full_ctx['W_per_angle'],
                    k2=None if full_ctx['k2'] is None else full_ctx['k2'][idx],
                    delta=None if full_ctx['delta'] is None else full_ctx['delta'][idx],
                    lut_i=None if full_ctx['lut_i'] is None else full_ctx['lut_i'][idx],
                )
                Y_s, Lb_s, Phi_s, doff_s = Y[idx], Lb[idx], Phi0[idx], doff[idx]
                Cpl_s = None if Cpl is None else Cpl[idx]
                m_s = None if m is None else m[idx]
                psi_s = None if psi is None else psi[idx]
                mu_s, sp_s = mu_p[idx], sp[idx]
                sb_s = None if sb_full is None else sb_full[idx]
                ns = len(idx)
            pred, J = self.model(th_s, mode, Phi_s, doff_s, m_s, psi_s, fit_phi, ctx=ctx_s, k2=k2)
            r = Y_s - pred
            if Cpl_s is not None:
                zp_s = (th_s[:, :3] - mu_s) / sp_s
                r = (r.reshape(ns, -1) + (Cpl_s * zp_s[:, None, :]).sum(-1)).reshape_as(r)
                J = J.clone()
                Jf = J.reshape(ns, -1, th_s.shape[1])
                Jf[:, :, :3] = Jf[:, :, :3] - Cpl_s / sp_s[:, None, :]
            if Lb_s.dim() == 3:
                ru = torch.linalg.solve_triangular(Lb_s, r.reshape(ns, -1, 1), upper=False)[..., 0]
                Ju = torch.linalg.solve_triangular(Lb_s, J.reshape(ns, -1, th_s.shape[1]), upper=False)
            else:
                ru = torch.linalg.solve_triangular(Lb_s, r[..., None], upper=False)[..., 0].reshape(ns, -1)
                Ju = torch.linalg.solve_triangular(Lb_s, J, upper=False).reshape(ns, -1, th_s.shape[1])
            rp = (mu_s - th_s[:, :3]) / sp_s * prior_w
            Jp = torch.zeros(ns, 3 + nb, th_s.shape[1], device=dev, dtype=th_s.dtype)
            for i in range(3): Jp[:, i, i] = prior_w / sp_s[:, i]
            if nb:
                pb = th_s.shape[1] - 4
                rp = torch.cat([rp, -th_s[:, pb:] / sb_s], 1)
                for c in range(4): Jp[:, 3 + c, pb + c] = 1.0 / sb_s[:, c]
            return torch.cat([ru, rp], 1), torch.cat([Ju, Jp], 1), (ru ** 2).sum(1)

        Fi = Y[..., 0].clamp(min=0).sum(2)        # read-out 0 is the photon-normalised one
        best = None
        second = None
        if init_th is not None:
            starts = [(0.0, 0.0)]
        else:
            starts = [(js, 0.0) for js in zstarts] if not fit_phi else \
                [(0.0, ph) for ph in (phistarts if phistarts is not None else (0.0, 2.1, 4.2))]
        for js, ph in starts:
            if init_th is not None:
                th = init_th.clone()
            else:
                z0 = (o.get('z0', o['z']) + js * Lam).clamp(z_lo + 0.02, z_hi - 0.02)
                if mode == 'kin':
                    th = torch.cat([o.get('xy0', o['dxy']), z0[:, None], kin0], 1)
                elif mode == 'on':
                    th = torch.stack([o['dxy'][:, 0], o['dxy'][:, 1], z0, (Fi.mean(1) / 0.85).clamp(min=5)], 1)
                else:
                    th = torch.cat([o.get('xy0', o['dxy']), z0[:, None], Fi / 0.85], 1)
                if fit_phi:
                    th = torch.cat([th, (Phi0 + ph)[:, None]], 1)
                if nb:
                    th = torch.cat([th, torch.zeros(n, 4, device=dev)], 1)
            lam = torch.full((n,), 1e-2, device=dev, dtype=th.dtype)
            r_a, J_a, _ = resid(th)
            obj = (r_a ** 2).sum(1)
            obj_a = obj
            act = torch.arange(n, device=dev)
            eye = torch.eye(th.shape[1], device=dev, dtype=th.dtype)
            for it in range(iters):
                if len(act) == 0:
                    break
                g = torch.einsum('nmp,nm->np', J_a, r_a)
                H = torch.einsum('nmp,nmq->npq', J_a, J_a)
                lam_a = lam[act]
                Hd = H + lam_a[:, None, None] * (torch.diagonal(H, dim1=1, dim2=2)[:, :, None] * eye + 1e-6 * eye)
                st = torch.linalg.solve(Hd, g[..., None])[..., 0]
                st = torch.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)     # a non-finite step is a rejected step (identity for finite steps)
                th_a = th[act]
                tn_a = th_a + st
                tn_a[:, 2] = tn_a[:, 2].clamp(z_lo, z_hi); tn_a[:, :2] = tn_a[:, :2].clamp(-3, 3)
                if mode == 'kin':
                    tn_a[:, 3] = tn_a[:, 3].clamp(min=1.0); tn_a[:, 4] = tn_a[:, 4].clamp(-1.0, T - 0.1)
                    tn_a[:, 5] = torch.maximum(tn_a[:, 5].clamp(0.1, T + 1.0), tn_a[:, 4] + 0.1)
                idx_eval = None if len(act) == n else act
                rn_a, Jn_a, _ = resid(tn_a, idx_eval)
                on_a = (rn_a ** 2).sum(1)
                ok = on_a < obj_a
                th[act] = torch.where(ok[:, None], tn_a, th_a)
                r_a = torch.where(ok[:, None], rn_a, r_a)
                J_a = torch.where(ok[:, None, None], Jn_a, J_a)
                obj_new = torch.where(ok, on_a, obj_a)
                dobj = obj_a - obj_new
                obj[act] = obj_new
                obj_a = obj_new
                lam_new = torch.where(ok, lam_a * 0.3, lam_a * 5).clamp(1e-6, 1e6)
                lam[act] = lam_new
                if active_set and (it + 1 < iters):
                    dxy = st[:, :2].abs().amax(1)
                    dz = st[:, 2].abs()
                    conv = (ok & (dxy < tol_xy) & (dz < tol_z) & (dobj < tol_obj)) | (~ok & (lam_new >= 1e5))
                    if fit_phi:
                        conv = conv & ((~ok) | (st[:, th.shape[1] - 1 - nb].abs() < tol_xy))
                    keep = ~conv
                    if not bool(keep.all()):
                        act = act[keep]
                        r_a = r_a[keep]
                        J_a = J_a[keep]
                        obj_a = obj_a[keep]
            if best is None:
                best = [th, obj]
                if return_top2:
                    second = [th.clone(), torch.full_like(obj, float('inf'))]
            else:
                bb = obj < best[1]
                if return_top2:
                    # Old best becomes candidate for second where bb is True; current becomes candidate where ~bb
                    cand_th = torch.where(bb[:, None], best[0], th)
                    cand_obj = torch.where(bb, best[1], obj)
                    b2 = cand_obj < second[1]
                    second = [torch.where(b2[:, None], cand_th, second[0]), torch.where(b2, cand_obj, second[1])]
                best = [torch.where(bb[:, None], th, best[0]), torch.where(bb, obj, best[1])]
        th, obj = best
        _, J, chi2 = resid(th)
        H = torch.einsum('nmp,nmq->npq', J, J)
        cov = torch.linalg.pinv(H)
        res = dict(th=th, obj=obj, chi2=chi2, sig=torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp(min=0)))
        if return_top2 and second is not None:
            res['th2'] = second[0]
            res['obj2'] = second[1]
        return res

    def solve_wcan(self, o, Phi0, doff, m, psi, mode='on', iters=20, polish_iters=5, Lam=0.257,
                   zstarts=(-0.5, 0.0, 0.5), prior_w=1.0, fit_phi=False, phistarts=None, kin0=None,
                   tau=0.003, ridge=1e-6, runnerup_gap=25.0, use_lut=False, k2=None):
        """Solver for WLS-free canonical W_can(p0) readouts (zero stored Wq).
        Default (use_lut=False): computes W_can(p0) on the fly (~1 ms/chunk) and runs exact batched-spline + active-set LM
        (~0.77 ms/spot, 0.00% approximation error, 0.00% LUT-induced fringe hops).
        Optional (use_lut=True): Phase-1 3D LUT global search + Phase-2 exact W_can(p0) polish."""
        from simcode.intensity_solve.fourpi import canonical_basis_and_W
        n = o['Y'].shape[0]
        p0 = o.get('p0')
        if p0 is None:
            p0 = torch.stack([o['dxy'][:, 0], o['dxy'][:, 1], o['z']], 1)
        la = getattr(self, 'luts_angle', None)
        luts = [self.lut] if la is None else list(la)
        pos_c = torch.stack([p0[:, 0:1] + doff[:, :, 0], p0[:, 1:2] + doff[:, :, 1], p0[:, 2:3].expand(n, 4)], -1)
        with torch.no_grad():
            _, W_can = canonical_basis_and_W(luts, pos_c, coh=1.0, tau=tau, ridge=ridge)
        W_ang = W_can.reshape(n, len(luts), 4, 7, self.P, self.P)
        if not use_lut:
            o_ex = dict(o, p0=p0, W=W_ang, W_per_angle=True)
            return self.solve(o_ex, Phi0, doff, m, psi, mode=mode, iters=iters, Lam=Lam, zstarts=zstarts,
                              prior_w=prior_w, fit_phi=fit_phi, phistarts=phistarts, kin0=kin0, k2=k2)
        if getattr(self, 'tabs_angle', None) is None:
            self.build_wcan_tables(tau=tau, ridge=ridge)
        o_lut = {k: v for k, v in o.items() if k != 'W'}
        o_lut['p0'] = p0
        n_starts = len(phistarts if phistarts is not None else (0.0, 2.1, 4.2)) if fit_phi else len(zstarts)
        r1 = self.solve(o_lut, Phi0, doff, m, psi, mode=mode, iters=iters, Lam=Lam, zstarts=zstarts,
                        prior_w=prior_w, fit_phi=fit_phi, phistarts=phistarts, kin0=kin0,
                        return_top2=(n_starts > 1 and runnerup_gap > 0), k2=k2)
        if polish_iters <= 0:
            return {k: v for k, v in r1.items() if k in ('th', 'obj', 'chi2', 'sig')}
        o_ex = dict(o_lut, W=W_ang, W_per_angle=True)
        res = self.solve(o_ex, Phi0, doff, m, psi, mode=mode, iters=polish_iters, prior_w=prior_w,
                         fit_phi=fit_phi, init_th=r1['th'], k2=k2)
        if 'obj2' in r1:
            close = torch.nonzero((r1['obj2'] - r1['obj']) < runnerup_gap)[:, 0]
            if len(close) > 0:
                o_c = {k: (v[close] if torch.is_tensor(v) else v) for k, v in o_ex.items()}
                m_c = None if m is None else m[close]
                psi_c = None if psi is None else psi[close]
                r2 = self.solve(o_c, Phi0[close], doff[close], m_c, psi_c, mode=mode, iters=polish_iters,
                                prior_w=prior_w, fit_phi=fit_phi, init_th=r1['th2'][close], k2=k2)
                better = r2['obj'] < res['obj'][close]
                if bool(better.any()):
                    idx_b = close[better]
                    for k in ('th', 'obj', 'chi2', 'sig'):
                        res[k][idx_b] = r2[k][better]
        return res

    def solve_mf(self, o, Phi0, doff, m, psi, mode='on', iters=20, polish_iters=0, Lam=0.257,
                 zstarts=(-0.5, 0.0, 0.5), prior_w=1.0, fit_phi=False, phistarts=None, kin0=None,
                 tau=0.003, runnerup_gap=25.0, k2=None):
        """Fast K=1 matched-filter LUT solver for FourPi24IntensityUNet (Option A: 24 scalar channel intensities).
        Uses precomputed 3D grid tables (tabs_angle, ~35 MB/angle, F.grid_sample -> ~50-100x faster than K=7
        spline-in-LM), with optional exact fixed-window polish (polish_iters > 0)."""
        n = o['Y'].shape[0]
        p0 = o.get('p0')
        if p0 is None:
            p0 = torch.stack([o['dxy'][:, 0], o['dxy'][:, 1], o['z']], 1)
        if getattr(self, 'tabs_angle', None) is None or getattr(self, 'K', None) != 1:
            self.build_mf_tables(tau=tau)
        o_lut = {k: v for k, v in o.items() if k != 'W'}
        o_lut['p0'] = p0
        n_starts = len(phistarts if phistarts is not None else (0.0, 2.1, 4.2)) if fit_phi else len(zstarts)
        r1 = self.solve(o_lut, Phi0, doff, m, psi, mode=mode, iters=iters, Lam=Lam, zstarts=zstarts,
                        prior_w=prior_w, fit_phi=fit_phi, phistarts=phistarts, kin0=kin0,
                        return_top2=(polish_iters > 0 and n_starts > 1 and runnerup_gap > 0), k2=k2)
        if polish_iters <= 0:
            return {k: v for k, v in r1.items() if k in ('th', 'obj', 'chi2', 'sig')}
        from simcode.intensity_solve.fourpi_emitter_net import _mf_w0_and_orth4
        la = getattr(self, 'luts_angle', None)
        luts = [self.lut] if la is None else list(la)
        pos_c = torch.stack([p0[:, 0:1] + doff[:, :, 0], p0[:, 1:2] + doff[:, :, 1], p0[:, 2:3].expand(n, 4)], -1)
        with torch.no_grad():
            w0_ang, _, _, _, _ = _mf_w0_and_orth4(luts, pos_c, tau=tau)
        W_ang = w0_ang.reshape(n, len(luts), 4, 1, self.P, self.P)
        o_ex = dict(o_lut, W=W_ang, W_per_angle=True)
        res = self.solve(o_ex, Phi0, doff, m, psi, mode=mode, iters=polish_iters, prior_w=prior_w,
                         fit_phi=fit_phi, init_th=r1['th'], k2=k2)
        if 'obj2' in r1:
            close = torch.nonzero((r1['obj2'] - r1['obj']) < runnerup_gap)[:, 0]
            if len(close) > 0:
                o_c = {k: (v[close] if torch.is_tensor(v) else v) for k, v in o_ex.items()}
                m_c = None if m is None else m[close]
                psi_c = None if psi is None else psi[close]
                r2 = self.solve(o_c, Phi0[close], doff[close], m_c, psi_c, mode=mode, iters=polish_iters,
                                prior_w=prior_w, fit_phi=fit_phi, init_th=r1['th2'][close], k2=k2)
                better = r2['obj'] < res['obj'][close]
                if bool(better.any()):
                    idx_b = close[better]
                    for k in ('th', 'obj', 'chi2', 'sig'):
                        res[k][idx_b] = r2[k][better]
        return res

    def solve_k3(self, o, Phi0, doff, m, psi, mode='on', iters=20, polish_iters=0, Lam=0.257,
                 zstarts=(-0.5, 0.0, 0.5), prior_w=1.0, fit_phi=False, phistarts=None, kin0=None,
                 tau=0.003, ridge=1e-6, runnerup_gap=25.0, k2=None):
        """Fast K=3 biorthogonal LUT solver for FourPi3BasisIntensityUNet (Option B: inc/cr/ci, zero derivatives)."""
        n = o['Y'].shape[0]
        p0 = o.get('p0')
        if p0 is None:
            p0 = torch.stack([o['dxy'][:, 0], o['dxy'][:, 1], o['z']], 1)
        if getattr(self, 'tabs_angle', None) is None or getattr(self, 'K', None) != 3:
            self.build_k3_tables(tau=tau, ridge=ridge)
        o_lut = {k: v for k, v in o.items() if k != 'W'}
        o_lut['p0'] = p0
        n_starts = len(phistarts if phistarts is not None else (0.0, 2.1, 4.2)) if fit_phi else len(zstarts)
        r1 = self.solve(o_lut, Phi0, doff, m, psi, mode=mode, iters=iters, Lam=Lam, zstarts=zstarts,
                        prior_w=prior_w, fit_phi=fit_phi, phistarts=phistarts, kin0=kin0,
                        return_top2=(polish_iters > 0 and n_starts > 1 and runnerup_gap > 0), k2=k2)
        if polish_iters <= 0:
            return {k: v for k, v in r1.items() if k in ('th', 'obj', 'chi2', 'sig')}
        from simcode.intensity_solve.fourpi_emitter_net import canonical_basis3_and_W3
        la = getattr(self, 'luts_angle', None)
        luts = [self.lut] if la is None else list(la)
        pos_c = torch.stack([p0[:, 0:1] + doff[:, :, 0], p0[:, 1:2] + doff[:, :, 1], p0[:, 2:3].expand(n, 4)], -1)
        with torch.no_grad():
            _, W3, _, _ = canonical_basis3_and_W3(luts, pos_c, coh=1.0, tau=tau, ridge=ridge)
        W_ang = W3.reshape(n, len(luts), 4, 3, self.P, self.P)
        o_ex = dict(o_lut, W=W_ang, W_per_angle=True)
        res = self.solve(o_ex, Phi0, doff, m, psi, mode=mode, iters=polish_iters, prior_w=prior_w,
                         fit_phi=fit_phi, init_th=r1['th'], k2=k2)
        if 'obj2' in r1:
            close = torch.nonzero((r1['obj2'] - r1['obj']) < runnerup_gap)[:, 0]
            if len(close) > 0:
                o_c = {k: (v[close] if torch.is_tensor(v) else v) for k, v in o_ex.items()}
                m_c = None if m is None else m[close]
                psi_c = None if psi is None else psi[close]
                r2 = self.solve(o_c, Phi0[close], doff[close], m_c, psi_c, mode=mode, iters=polish_iters,
                                prior_w=prior_w, fit_phi=fit_phi, init_th=r1['th2'][close], k2=k2)
                better = r2['obj'] < res['obj'][close]
                if bool(better.any()):
                    idx_b = close[better]
                    for k in ('th', 'obj', 'chi2', 'sig'):
                        res[k][idx_b] = r2[k][better]
        return res

    def solve_flat(self, o, Phi0, doff, m, psi, mode='on', iters=20, Lam=0.257,
                   zstarts=(-0.5, 0.0, 0.5), prior_w=1.0, fit_phi=False, phistarts=None, kin0=None, active_set=True):
        """Fast K=1 flat-sum LUT solver for FramewiseIntNet4Pi (total per-(frame, channel) photons + 24x24 L + 24x3 C)."""
        if getattr(self, 'tabs_angle', None) is None or getattr(self, '_flat_meta', None) is None or getattr(self, 'K', None) != 1:
            self.build_flat_tables()
        o_lut = {k: v for k, v in o.items() if k not in ('W', 'p0')}
        return self.solve(o_lut, Phi0, doff, m, psi, mode=mode, iters=iters, Lam=Lam, zstarts=zstarts,
                          prior_w=prior_w, fit_phi=fit_phi, phistarts=phistarts, kin0=kin0, active_set=active_set)


def kin_start(rf, m, psi, sv, k2=None):
    """t_on / t_off / F starts from a 'free' solve: per-frame photons divided by the pattern factor at the solved
    position; frames above 40 % of the maximum are 'on'."""
    th = rf['th']; x, y = th[:, 0], th[:, 1]; T = sv.T
    Pt, _, _ = sv.pattern(x, y, m, psi, k2=k2)
    q = (th[:, 3:3 + T] / Pt.clamp(min=0.05)).clamp(min=0)
    F = q.max(1).values.clamp(min=1.0)
    on = q > 0.4 * F[:, None]
    t = torch.arange(T, device=th.device, dtype=th.dtype)[None].expand_as(q)
    ton = torch.where(on, t, torch.full_like(t, 9)).min(1).values
    toff = torch.where(on, t + 1, torch.full_like(t, -9)).max(1).values
    ton = torch.where(ton <= 0, torch.full_like(ton, -0.5), ton)
    toff = torch.where(toff >= T, torch.full_like(toff, T + 0.5), toff)
    Fm = (q * on).sum(1) / on.sum(1).clamp(min=1)
    return torch.stack([Fm.clamp(min=1.0), ton, toff], 1)


def kin_starts(rf, m, psi, sv, k2=None):
    """two kinetics starts: the thresholded one (kin_start) and on-through (t_on -0.5, t_off 6.5)"""
    k1 = kin_start(rf, m, psi, sv, k2=k2); T = sv.T
    k2_out = k1.clone(); k2_out[:, 1] = -0.5; k2_out[:, 2] = T + 0.5
    Pt, _, _ = sv.pattern(rf['th'][:, 0], rf['th'][:, 1], m, psi, k2=k2)
    k2_out[:, 0] = (rf['th'][:, 3:3 + T].sum(1) / Pt.sum(1).clamp(min=0.1)).clamp(min=1.0)
    return k1, k2_out


def best_of(r1, r2):
    b = r2['obj'] < r1['obj']
    return {k: torch.where(b.reshape(-1, *([1] * (v.dim() - 1))), r2[k], v) for k, v in r1.items()}
