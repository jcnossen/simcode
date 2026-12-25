"""Helpers of the joint intensity solve on the frozen detection network (network A, the 6-frame V1Net base): A's maps (a_maps), its
detection rows (a_rows, calibrated_rows: the pipeline's rule and sigma calibration), the Hungarian match to the labels (match_rows),
patch centres, the per-frame background shares (frame_fractions), the PSF templates (PSFTemplate) and the full-covariance intensity
NLL (nll_full).

PSF template (PSFTemplate, 'mean' | 'per_angle' = one template per frame, the PSF of its pattern angle): the calibration spline
(simcode.psf.calib_psf, the training scenes' PSF, mean over the pattern angles) on the simulator's 41 x 41 render support at A's
sub-pixel offset and height (z clamped to the render range), divided by its sum on that support (= the 'detected' photon labels of
sim6: N_i = model photons x psf_sum), cropped to the patch.
The patch intensity network of this module (PatchIntNet) was removed (docs/DESIGN_HISTORY.md).
"""
import torch

PP = 21          # patch size (px)
RENDER = 41      # the simulator's PSF render support ('detected' labels: psf_sum on 41 x 41)


# ------------------------------------------------------------------------------------------------ A's maps
@torch.no_grad()
def a_maps(A, frames, rn2=None):
    """frozen DetectorNet A on frames [B, T, H, W] -> (out [B, 1, 11, H, W] = A(frames) exactly, head [B, 11, H, W] (activated, unit scale),
    feat [B, F, H, W] (combiner output = the input of A's head)). A must be in eval mode."""
    b, f, h, w = frames.shape
    x = A.prepare_input(frames, rn2).reshape(b*f, getattr(A, 'in_ch', 1), h, w)
    shf = A.unet_shared(x)
    feat = A.unet_combiner(shf.reshape(b, -1, h, w))
    raw = A.head(feat)
    act = A.apply_output_scaling(raw)                       # activations x output_scale
    out = A.to_global_coords(act)
    nh = 1 + 2*A.gmm_params
    head = (act[:, :, :nh]/A.output_scale[None, None, :nh, None, None])[:, 0]
    return out, head, feat


def a_rows(out, p_min=0.3, rule=None, model=None):
    """A's detections (simcode.detector.infer.window_rows) -> dict b, x, y, z, bg (window sum), N, p, sx, sy, sz."""
    from simcode.detector.infer import window_rows
    return window_rows(out.detach().float(), p_min=p_min, rule=rule, model=model)


def calibrated_rows(out, model, p_min, calibration):
    if calibration is None:
        return a_rows(out, p_min, model=model)
    from simcode.processing.front import DET_CAND_PMIN
    from simcode.detector.sigma_scale import apply
    rows = apply(calibration, a_rows(out, min(p_min, DET_CAND_PMIN), model=model))
    return select_rows(rows, rows['p'] >= p_min)


def select_rows(rows, keep):
    """the rows of a detection dict where keep [n] (bool) holds: one nonzero, then index_select per column (None columns stay None)."""
    ki = torch.nonzero(keep)[:, 0]
    return {k: v.index_select(0, ki) if v is not None else None for k, v in rows.items()}


def match_rows(r, lab, dxy=1., dz=0.5):
    """Hungarian match of detection rows r (a_rows) to labels per scene, sqrt((d_xy / 1 px)^2 + (d_z / 0.5 um)^2) <= 1,
    -> (ie, ig) index arrays (numpy) into the rows / labels."""
    from simcode.detector.tb import match_positions
    xyz = torch.stack([r[k] for k in 'xyz'], 1).detach().float().cpu().numpy()
    return match_positions(xyz, r['b'].cpu().numpy(), lab, dxy, dz)


def patch_centres(x, y, H, W):
    """patch centre pixel (round of A's position, clamped into the image) and the offset of A's position from it."""
    cx = torch.round(x).long().clamp(0, W - 1); cy = torch.round(y).long().clamp(0, H - 1)
    return cx, cy, torch.stack([x - cx.float(), y - cy.float()], 1)


# ------------------------------------------------------------------------------------------------ per-frame background start
def frame_fractions(frames):
    """per-frame share of the window background f [B, T] (sums to 1 over the T frames): the median of each raw frame (photons) over the
    whole FOV / tile, / its sum over the window's frames. The median (not a low percentile: at ~1 photon / px the quantiles of the
    discrete Poisson + read-noise distribution are not proportional to the level) follows the true per-frame share with slope 1.0 on
    the training scenes. Non-positive levels -> the uniform 1 / T."""
    lv = frames.float().flatten(2).median(2).values.clamp(min=1e-3)
    return lv/lv.sum(1, keepdim=True)


class PSFTemplate:
    """PSF templates in detected-photon units (module doc): calib_psf(calib, 41) at (offset, z), / its 41 x 41 sum, central P x P crop.
    mode 'mean' (default): the mean over the pattern angles, one template per detection -> [n, P, P] (broadcast over the frames by the
    network). mode 'per_angle': one template per frame, the PSF of the frame's pattern angle (angle [n, T] = pattern step // 3, as the
    simulator's per-angle PSFs) -> [n, T, P, P]; a calibration without per-angle terms gives identical per-frame templates."""
    def __init__(self, calib, P=PP, R=RENDER, z_range=(0., 0.7), device='cuda', mode='mean', backend=None):
        from simcode import psf as spsf
        if mode not in ('mean', 'per_angle'):
            raise ValueError(f"psf_template {mode!r}: 'mean' or 'per_angle'")
        self.mode, self.P, self.R, self.zr = mode, P, R, z_range
        self.psf = spsf.calib_psf(calib, R, device=device, z_range=z_range, backend=backend)
        self.psf_angle = ([spsf.calib_psf(calib, R, angle=a, device=device, z_range=z_range, backend=backend) for a in (0, 1)] if mode == 'per_angle' else None)

    def render(self, psf, pos, chunk=4096):
        g = torch.cat([psf.render(pos[i:i + chunk]).float() for i in range(0, len(pos), chunk)])
        g = g/g.sum((1, 2), keepdim=True).clamp(min=1e-12)
        c, h = self.R//2, self.P//2
        return g[:, c - h:c + h + 1, c - h:c + h + 1].contiguous()

    @torch.no_grad()
    def __call__(self, off, z, angle=None):
        pos = torch.cat([off.float(), z.float().clamp(*self.zr)[:, None]], 1)
        if self.mode == 'mean':
            if len(pos) == 0:
                return torch.zeros(0, self.P, self.P, device=pos.device)
            return self.render(self.psf, pos)
        if angle is None:
            raise ValueError("psf_template 'per_angle' needs the pattern angle of every frame (angle [n, T])")
        if len(pos) == 0:
            return torch.zeros(0, angle.shape[1], self.P, self.P, device=pos.device)
        ga = torch.stack([self.render(p, pos) for p in self.psf_angle], 1)            # [n, 2, P, P]
        return ga[torch.arange(len(pos), device=pos.device)[:, None], angle.long().clamp(0, 1)]        # [n, T, P, P]


def forward_subst(L, e):
    """z = L^-1 e for lower-triangular L [n, T, T], e [n, T] (explicit forward substitution; = torch.linalg.solve_triangular, whose
    backward uses a triton kernel that needs ptxas on PATH)."""
    z = []
    for t in range(L.shape[1]):
        s = e[:, t]
        if t:
            s = s - (L[:, t, :t]*torch.stack(z, 1)).sum(1)
        z.append(s/L[:, t, t])
    return torch.stack(z, 1)


def nll_full(Ig, I, L):
    """full-covariance Gaussian NLL of the per-frame intensities (constant term -T log sqrt(sum(Ig+) / T + 30))."""
    T = Ig.shape[1]
    z = forward_subst(L, Ig - I)
    nll = (0.5*(z**2).sum(1) + torch.log(L.diagonal(dim1=1, dim2=2).abs().clamp(min=1e-6)).sum(1)
           - torch.log((Ig.clamp(min=0).sum(1)/T + 30).sqrt())*T)
    return nll, z
