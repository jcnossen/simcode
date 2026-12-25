"""Unified microscope-independent sample & exponential blinking simulator shared by TIRF and 4Pi simulators.

Purely uniform 2D/3D emitter positions (zero structural priors: no filaments, no NPC rings, no close pairs).

Blinking physics (exact stationary exponential on-times, no separate 'all-on' branch):
  For each FOV b with padded area A = (H + 2*margin)*(W + 2*margin), instantaneous active density rho_b
  (active emitters per pixel^2), window length T frames, and mean on-time tau_b (frames):
    1. Already on at t = 0:      N_pre ~ Poisson(rho_b * A),             t0 ~ -Exp(tau_b), t1 ~ Exp(tau_b)
    2. Turning on in [0, T):     N_new ~ Poisson(rho_b * A * T / tau_b), t0 ~ U(0, T),     t1 = t0 + Exp(tau_b)
  By the memoryless property of Exp(tau_b), E[N_on(t)] = rho_b * A is exact for every t in [0, T),
  every generated emitter is guaranteed active inside [0, T) (zero wasted draws, no -6*tau truncation),
  and per-frame on-fractions are q[i, t] = clip(min(t + 1, t1[i]) - max(t, t0[i]), 0, 1).
"""
import math
import torch

DEFAULT_TAU = (15.0, 80.0)


def frame_on_fractions(t0, t1, T):
    """Continuous event interval [t0, t1] (frames) -> per-frame on-fractions [N, T] in [0, 1]."""
    t = torch.arange(int(T), device=t0.device, dtype=torch.float32)
    return (torch.minimum(t[None] + 1.0, t1[:, None]) - torch.maximum(t[None], t0[:, None])).clamp(0.0, 1.0)


class SampleSim:
    """Microscope-independent uniform 2D/3D sample & stationary exponential blinking simulator."""

    def __init__(self, H, W, T=6, margin=4, px_um=0.10833, dev='cuda', generator=None):
        self.H = int(H)
        self.W = int(W)
        self.T = int(T)
        self.margin = float(margin)
        self.px_um = float(px_um)
        self.dev = dev
        self.g = generator

    # ------------------------------------------------------------------ RNG helpers
    def _rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.g)

    def _randn(self, *shape):
        return torch.randn(*shape, device=self.dev, generator=self.g)

    def _u(self, lo, hi, *shape):
        return float(lo) + (float(hi) - float(lo)) * self._rand(*shape)

    def _lu(self, lo, hi, *shape):
        return torch.exp(math.log(float(lo)) + (math.log(float(hi)) - math.log(float(lo))) * self._rand(*shape))

    def _exp(self, scale):
        return -torch.log(self._rand(scale.shape).clamp(min=1e-9)) * scale

    def _as_fov_tensor(self, val, nb, log_uniform=True):
        if torch.is_tensor(val):
            t = val.to(device=self.dev, dtype=torch.float32)
            return t.expand(nb).clone() if t.dim() == 0 else t
        if isinstance(val, (tuple, list)):
            lo, hi = float(val[0]), float(val[1])
            if lo == hi:
                return torch.full((nb,), lo, device=self.dev, dtype=torch.float32)
            return self._lu(lo, hi, nb) if log_uniform else self._u(lo, hi, nb)
        return torch.full((nb,), float(val), device=self.dev, dtype=torch.float32)

    # ------------------------------------------------------------------ exponential blinking
    def sample_blinking(self, nb, dens, tau=DEFAULT_TAU, T=None, margin=None, dens_unit='px',
                        tau_tf=0.0, tau_tm=1.0, min_per_fov=0):
        """Exact stationary Poisson arrivals with exponentially distributed on-times over [0, T).

        dens: instantaneous active emitter density (per px^2 if dens_unit='px', per um^2 if 'um');
              scalar, (lo, hi) log-uniform range, or [nb] tensor.
        tau:  mean on-time in frames; scalar, (lo, hi) log-uniform range, or [nb] tensor.
        tau_tf / tau_tm: optional heavy-tail mixture (fraction tau_tf with mean on-time tau * tau_tm).
        min_per_fov: if > 0, guarantee at least this many active emitters per FOV.
        Returns dict(fov [N], t0 [N], t1 [N], onf [N, T], dens_px [nb], tau [nb]).
        """
        T_ = int(self.T if T is None else T)
        m_ = float(self.margin if margin is None else margin)
        area_px = (self.H + 2.0 * m_) * (self.W + 2.0 * m_)
        d_raw = self._as_fov_tensor(dens, nb, log_uniform=True)
        d_px = d_raw * (self.px_um ** 2) if dens_unit == 'um' else d_raw
        tau_fov = self._as_fov_tensor(tau, nb, log_uniform=True).clamp(min=1e-3)

        tf, tm = float(tau_tf), float(tau_tm)
        mix = tf > 0.0 and tm != 1.0
        mean_mult = (1.0 - tf + tf * tm) if mix else 1.0
        p_pre_tail = (tf * tm / mean_mult) if mix else 0.0

        lam_pre = (d_px * area_px).clamp(min=0.0)
        lam_new = (d_px * area_px * float(T_) / (tau_fov * mean_mult)).clamp(min=0.0)
        n_pre = torch.poisson(lam_pre, generator=self.g).long()
        n_new = torch.poisson(lam_new, generator=self.g).long()
        if min_per_fov > 0:
            short = (int(min_per_fov) - (n_pre + n_new)).clamp(min=0)
            n_pre = n_pre + short

        ar = torch.arange(nb, device=self.dev, dtype=torch.long)
        fov_pre = torch.repeat_interleave(ar, n_pre)
        fov_new = torch.repeat_interleave(ar, n_new)

        tau_pre = tau_fov[fov_pre]
        if mix and len(fov_pre):
            tau_pre = torch.where(self._rand(len(fov_pre)) < p_pre_tail, tau_pre * tm, tau_pre)
        t0_pre = -self._exp(tau_pre)
        t1_pre = self._exp(tau_pre)

        tau_new = tau_fov[fov_new]
        if mix and len(fov_new):
            tau_new = torch.where(self._rand(len(fov_new)) < tf, tau_new * tm, tau_new)
        t0_new = self._rand(len(fov_new)) * float(T_)
        t1_new = t0_new + self._exp(tau_new)

        fov = torch.cat([fov_pre, fov_new])
        t0 = torch.cat([t0_pre, t0_new])
        t1 = torch.cat([t1_pre, t1_new])
        if len(fov):
            order = torch.argsort(fov, stable=True)
            fov, t0, t1 = fov[order], t0[order], t1[order]
        onf = frame_on_fractions(t0, t1, T_)
        return dict(fov=fov, t0=t0, t1=t1, onf=onf, dens_px=d_px, tau=tau_fov)

    def sample_blinking_fixed_n(self, n, tau=DEFAULT_TAU, T=None):
        """Draw n active emitters in [0, T) from the exact stationary exponential-on-time distribution.

        An active emitter touching [0, T) was already on at t=0 with probability 1 / (1 + T / tau),
        otherwise it turned on uniformly in [0, T); both have Exp(tau) remaining / total lifetimes.
        Returns (t0 [n], t1 [n], onf [n, T]).
        """
        T_ = int(self.T if T is None else T)
        n = int(n)
        if n == 0:
            z = torch.zeros(0, device=self.dev, dtype=torch.float32)
            return z, z, torch.zeros(0, T_, device=self.dev, dtype=torch.float32)
        tau_i = self._as_fov_tensor(tau, n, log_uniform=True).clamp(min=1e-3)
        p_pre = 1.0 / (1.0 + float(T_) / tau_i)
        is_pre = self._rand(n) < p_pre
        t0_pre = -self._exp(tau_i)
        t1_pre = self._exp(tau_i)
        t0_new = self._rand(n) * float(T_)
        t1_new = t0_new + self._exp(tau_i)
        t0 = torch.where(is_pre, t0_pre, t0_new)
        t1 = torch.where(is_pre, t1_pre, t1_new)
        return t0, t1, frame_on_fractions(t0, t1, T_)

    # ------------------------------------------------------------------ uniform 2D & 3D positions
    def sample_positions_2d(self, n, margin=None):
        """Uniform random 2D emitter positions (x, y) in [-margin, W + margin) x [-margin, H + margin) px."""
        m_ = float(self.margin if margin is None else margin)
        n = int(n)
        x = -m_ + (self.W + 2.0 * m_) * self._rand(n)
        y = -m_ + (self.H + 2.0 * m_) * self._rand(n)
        return x, y

    def sample_positions_3d(self, n, zr, margin=None):
        """Uniform random 3D emitter positions (x, y, z) in [-margin, W + margin) x [-margin, H + margin) px x [zr0, zr1) um."""
        x, y = self.sample_positions_2d(n, margin=margin)
        zr0, zr1 = float(zr[0]), float(zr[1])
        z = zr0 + (zr1 - zr0) * self._rand(int(n))
        return x, y, z

    # ------------------------------------------------------------------ brightness
    def sample_brightness(self, fov, F_med, F_sd, F_rng=None):
        """Log-normal per-emitter full-on photon rate per frame."""
        N = len(fov)
        Bm = torch.as_tensor(F_med, device=self.dev, dtype=torch.float32)
        Bm = Bm[fov] if Bm.dim() == 1 else Bm
        br = Bm * torch.exp(float(F_sd) * self._randn(N))
        if F_rng is not None:
            br = br.clamp(float(F_rng[0]), float(F_rng[1]))
        return br
