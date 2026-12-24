"""Batched Poisson MLE (Levenberg-Marquardt) on CPU/GPU via torch_psf, plus CRLB.

Thin compatibility layer delegating elliptical Gaussian model/init/clamp, Poisson log-likelihood, and
Levenberg-Marquardt fitting to torch_psf (simcode.psf):
  GaussAstig: theta = (x, y, N, bg, sx, sy) backed by torch_psf.gaussian.elliptical_gaussian_model.
  PSFModel(psf): theta = (x, y, z, N, bg) delegating to torch_psf.fit.model_and_jacobian for torch_psf PSFs.
  loglik / lm_fit: delegating to torch_psf.fit.poisson_nll and torch_psf.fit.lm_poisson.
ROI convention: pixel j of a P-px ROI has its centre at j - (P - 1) / 2.
"""
import torch
from simcode.psf import elliptical_gaussian_model, poisson_nll, lm_poisson, model_and_jacobian


class GaussAstig:
    npar = 6
    names = ('x', 'y', 'N', 'bg', 'sx', 'sy')

    def __init__(self, P, smin=0.6, smax=4.5):
        self.P = int(P)
        self.smin, self.smax = smin, smax
        self._model, self._clamp, self._init = elliptical_gaussian_model(self.P, smin=smin, smax=smax)

    def __call__(self, th):
        return self._model(th)

    def clamp(self, th):
        return self._clamp(th)

    def init(self, roi, bg0=None):
        return self._init(roi, bg0=bg0)


class PSFModel:
    """theta = (x, y, z, N, bg); accepts a torch_psf PSF (.render) or legacy object with .eval3(x, y, z, P)."""
    npar = 5
    names = ('x', 'y', 'z', 'N', 'bg')

    def __init__(self, psf, P, zlim):
        self.psf, self.P, self.zlim = psf, int(P), zlim
        xy_lim = getattr(psf, 'xy_limit', None)
        if xy_lim is None and hasattr(psf, 'L') and self.P in psf.L:
            xy_lim = getattr(psf.L[self.P], 'xy_limit', None)
        self.xy_lim = min(self.P / 2 - 1.5, float(xy_lim)) if xy_lim is not None else (self.P / 2 - 1.5)

    def __call__(self, th):
        if hasattr(self.psf, 'render'):
            return model_and_jacobian(self.psf, th)
        x, y, z, N, bg = th.unbind(1)
        g, gx, gy, gz = self.psf.eval3(x, y, z, self.P)
        mu = N[:, None, None] * g + bg[:, None, None]
        J = torch.stack([N[:, None, None] * gx, N[:, None, None] * gy, N[:, None, None] * gz, g, torch.ones_like(g)], 1)
        return mu, J

    def clamp(self, th):
        th[:, 0:2] = th[:, 0:2].clamp(-self.xy_lim, self.xy_lim)
        th[:, 2] = th[:, 2].clamp(*self.zlim)
        th[:, 3] = th[:, 3].clamp(min=1.0)
        th[:, 4] = th[:, 4].clamp(min=1e-3)
        return th


def loglik(d, mu, v):
    ll = -poisson_nll(d, mu, var=v, mu_min=1e-6)
    dd = (d + v).clamp(min=1e-6)
    ll_sat = (dd * torch.log(dd) - dd).flatten(1).sum(1)
    return ll, ll_sat


def lm_fit(model, d, th0, v, iters=40, lam0=1e-2, tol=None):
    """d [B,P,P] (e), th0 [B,np], v scalar or [B,1,1] read-noise variance.
    Delegates to torch_psf.fit.lm_poisson (`tol` kept for call-site compatibility; fixed `iters` used).
    Returns (th, ll, crlb, chi2, dev, mu)."""
    if v is not None and (torch.is_tensor(v) or hasattr(v, '__array__')):
        v = torch.as_tensor(v, dtype=d.dtype, device=d.device)
    th, _ = lm_poisson(model, d, th0, var=v, clamp=model.clamp, iters=iters, lam0=lam0, mu_min=1e-6)
    mu, J = model(th)
    w = 1.0 / (mu.clamp(min=1e-6) + (0.0 if v is None else v))
    Jf = J.flatten(2)
    Fi = torch.bmm(Jf * w.flatten(1)[:, None], Jf.transpose(1, 2))
    eye = torch.eye(th.shape[1], dtype=d.dtype, device=d.device)
    try:
        cov = torch.linalg.inv(Fi + 1e-9 * eye)
        crlb = torch.diagonal(cov, dim1=1, dim2=2).clamp(min=0).sqrt()
    except RuntimeError:
        crlb = torch.full_like(th, float('nan'))
    ll, llsat = loglik(d, mu, 0.0 if v is None else v)
    chi2 = (((d - mu) ** 2) / (mu.clamp(min=1e-6) + (0.0 if v is None else v))).flatten(1).sum(1)
    return th, ll, crlb, chi2, ll - llsat, mu
