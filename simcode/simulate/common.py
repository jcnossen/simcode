"""Shared simulation utilities used across widefield, plain-SMLM, and 4Pi simulators."""
import math
import torch
import torch.nn.functional as F


def lu(lo, hi, *shape, device=None, generator=None):
    """Log-uniform draw on [lo, hi] with the given shape."""
    return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(*shape, device=device, generator=generator))


def smooth_field(n, H, W, sig, device=None):
    """Zero-mean, unit-std 2D Gaussian-smoothed random fields [n, H, W]."""
    k = int(3 * sig)
    o = torch.arange(-k, k + 1, device=device, dtype=torch.float32)
    g = torch.exp(-0.5 * (o / sig) ** 2)
    g = g / g.sum()
    x = torch.randn(n, 1, H + 2 * k, W + 2 * k, device=device)
    x = F.conv2d(F.conv2d(x, g.view(1, 1, 1, -1)), g.view(1, 1, -1, 1))[:, 0]
    return (x - x.mean((1, 2), keepdim=True)) / x.std((1, 2), keepdim=True).clamp(min=1e-6)


def sample_kinetics(n, T, p_through, device, generator=None):
    """Per-frame on-fractions q [n, T]: on-through with probability p_through, else a start or end inside the window."""
    t = torch.arange(T, device=device, dtype=torch.float32)
    u = lambda lo=0.0, hi=1.0: lo + (hi - lo) * torch.rand(n, device=device, generator=generator)
    lo_sent = -float(T) - 2.0
    hi_sent = float(T) + 2.0
    mode = u()
    ton = torch.where(mode < p_through, torch.full((n,), lo_sent, device=device), u(-1.0, float(T)))
    toff = torch.where(mode < p_through, torch.full((n,), hi_sent, device=device), u(0.0, float(T + 1)))
    half = (mode >= p_through) & (mode < p_through + (1.0 - p_through) / 2.0)
    toff = torch.where(half, torch.full((n,), hi_sent, device=device), toff)
    ton = torch.where(mode >= p_through + (1.0 - p_through) / 2.0, torch.full((n,), lo_sent, device=device), ton)
    return (torch.minimum(t[None] + 1.0, toff[:, None]) - torch.maximum(t[None], ton[:, None])).clamp(0.0, 1.0)
