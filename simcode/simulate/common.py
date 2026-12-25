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
