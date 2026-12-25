"""Value-only spline evaluation helper for the training simulators.

Delegates directly to torch_psf's SplinePSF.evaluate_splines (which natively uses the strided
knot-window gather for non-differentiable knot banks, with no private-attribute coupling).
"""
import torch


def supported(spl):
    return getattr(spl, 'backend', None) == 'sep' and hasattr(spl, 'evaluate_splines')


@torch.no_grad()
def evaluate_values(spl, pos, indices, knots=None):
    """= spl.evaluate_splines(pos, indices, False, knots): pos [..., 3], indices broadcastable -> [..., roisize, roisize]."""
    return spl.evaluate_splines(pos, indices, False, knots)
