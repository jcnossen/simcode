"""DetectorNet / DetectorLoss: shared per-frame U-Net -> window combiner U-Net -> grouped 1x1 output heads."""
import numpy as np
import torch
import torch.nn as nn

from .gmm_loss import GMMLoss
from .unet import UNet, Conv


def build_targets(active, xyz, bg, photons):
    """GMM targets [batch, 1, max_spots, 1 + 5]: columns [active, x, y, z, bg, N] (the order of DetectorNet.param_names).
    active [B, S] (0/1), xyz [B, S, 3] (x, y: pixels, pixel centre = integer; z: um), bg [B, S], photons [B, S]."""
    return torch.cat([active[..., None], xyz, bg[..., None], photons[..., None]], dim=-1)[:, None]


class DetectorLoss(nn.Module):
    """Gaussian mixture model loss (+ count loss) on the window detection output."""
    def __init__(self, param_names, **gmm_kwargs):
        super().__init__()
        self.param_names = param_names
        self.gmm_loss = GMMLoss(len(param_names), **gmm_kwargs)
        self.last = {}

    def forward(self, model_output, targets):
        return self.gmm_loss(model_output, targets).mean()


class DetectorNet(nn.Module):
    """Shared per-frame U-Net -> combiner U-Net over the window -> main output head (grouped 1x1 convs, one group per output).
    Input [batch, window, H, W]; output [batch, 1, 1 + 2 * n_params, H, W] = p, mu(x, y[, z], bg, N), sigma(...), global pixel
    coordinates (x column index, y row index, pixel centre = integer), parameters scaled to physical units.

    cov: legacy kwarg (only None is accepted).
    bg_frames / bg_init: legacy kwargs (only bg_frames == 1 is accepted).
    """
    def __init__(self, window=3, max_intensity=20000., max_bg=100., xyz_scale=(1., 1., 1.), enable3D=True,
                 unet_shared_features=(48, 96), unet_combiner_features=(48, 96, 192), unet_combiner_output_features=256,
                 output_head_features=32, unet_batch_norm=True, input_scale=0.01, input_offset=3., unet_act=None, bg_frames=1, bg_init=2.,
                 cov=None, grid_scale=1, use_rn=False):
        super().__init__()
        if cov is not None:
            raise ValueError(f"DetectorNet cov {cov!r}: only None is supported")
        if int(bg_frames) != 1:
            raise ValueError(f'DetectorNet bg_frames {bg_frames}: only bg_frames=1 is supported')
        grid_scale = int(grid_scale)
        if grid_scale < 1:
            raise ValueError(f'DetectorNet grid_scale {grid_scale}: must be >= 1')
        self.grid_scale = grid_scale
        xyz_scale = list(xyz_scale)[:3 if enable3D else 2]
        names = ['x', 'y', 'z'][:len(xyz_scale)]
        self.param_names = [*names, 'bg', 'N']
        param_scale = [*xyz_scale, max_bg, max_intensity]
        self.gmm_params = n = len(param_scale)
        self.window, self.enable3D = window, enable3D
        self.input_scale, self.input_offset = input_scale, input_offset
        self.xy_param_ix = [0, 1]
        self.bg_ix = len(names)                     # index of 'bg' in param_names
        self.n_head = n                             # parameters of the main head layout (x, y[, z], bg, N)
        self.register_buffer('output_scale', torch.tensor([1, *param_scale, *param_scale], dtype=torch.float32), persistent=False)
        self.eps_features = 1 + n + np.arange(n)
        self.sigmoid_features = [0, *(1 + n + np.arange(n))]
        self.tanh_features = np.arange(1, n + 1)
        self.use_rn = bool(use_rn)
        self.in_ch = 2 if self.use_rn else 1
        act = unet_act if unet_act is not None else nn.ELU()
        unet_shared_features, unet_combiner_features = list(unet_shared_features), list(unet_combiner_features)
        self.unet_shared = UNet(self.in_ch, unet_shared_features, unet_shared_features[0], act, batch_norm=unet_batch_norm)
        self.unet_combiner = UNet(unet_shared_features[0]*window, unet_combiner_features, unet_combiner_output_features, act,
                                  batch_norm=unet_batch_norm)
        self.upsample = (
            nn.Sequential(
                nn.Upsample(scale_factor=grid_scale, mode='bilinear', align_corners=False),
                Conv(unet_combiner_output_features, unet_combiner_output_features, activation=act, batch_norm=unet_batch_norm),
                Conv(unet_combiner_output_features, unet_combiner_output_features, activation=act, batch_norm=unet_batch_norm),
            ) if grid_scale > 1 else None
        )
        main = 1 + 2*n                                   # p, mu, sigma
        self.output_heads_layer_main = nn.Sequential(
            Conv(unet_combiner_output_features, output_head_features*main, activation=nn.ELU(), batch_norm=False),
            nn.Conv2d(output_head_features*main, main, kernel_size=1, stride=1, groups=main))
        self.apply(self.weight_init)

    @staticmethod
    def weight_init(m):                                  # kaiming normal, zero bias (as LocalizationModel.weight_init)
        if type(m) == nn.Conv2d:
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def prepare_input(self, images, rn2=None):
        x = ((images.float() - self.input_offset)*self.input_scale)[:, :, None]
        if not self.use_rn:
            return x
        if rn2 is None:
            raise ValueError('DetectorNet(use_rn=True) requires per-pixel read-noise variance map rn2')
        B, T, H, W = images.shape
        r = rn2.to(device=images.device, dtype=torch.float32)
        if r.ndim == 2:
            r = r[None, None].expand(B, T, H, W)
        elif r.ndim == 3:
            r = r[:, None].expand(B, T, H, W)
        elif r.ndim == 4:
            if r.shape[1] == 1 and T > 1:
                r = r.expand(B, T, H, W)
            elif r.shape[1] != T:
                raise ValueError(f'DetectorNet rn2 shape {tuple(rn2.shape)} incompatible with images {tuple(images.shape)}')
        else:
            raise ValueError(f'DetectorNet rn2 must be 2D/3D/4D, got shape {tuple(rn2.shape)}')
        r = (torch.log1p(r.clamp(min=0.0)) * (1.0 / 3.0))[:, :, None].to(x.dtype)
        return torch.cat([x, r], dim=2)

    base_modules = ('unet_shared', 'unet_combiner', 'output_heads_layer_main')      # the base (stage-1) modules of every V1Net

    def present_base_modules(self):
        return list(self.base_modules) + (['upsample'] if self.upsample is not None else [])

    def head(self, feat):
        """combiner output [B, F, H, W] -> raw head output [B, 1, C, s*H, s*W] in the output layout (before output scaling)."""
        if self.upsample is not None:
            feat = self.upsample(feat)
        return self.output_heads_layer_main(feat)[:, None]

    def apply_output_scaling(self, x):
        return self._scale_diagonal(x)

    def _scale_diagonal(self, x):
        x[:, :, self.tanh_features] = x[:, :, self.tanh_features].tanh()
        x[:, :, self.sigmoid_features] = x[:, :, self.sigmoid_features].sigmoid()
        x[:, :, self.eps_features] = torch.clip(x[:, :, self.eps_features], min=0) + 1e-3     # DECODE trick: no near-zero sigmas
        return x*self.output_scale[None, None, :, None, None]

    def to_global_coords(self, output):
        _, _, _, height, width = output.shape
        output = output.clone()
        s = self.grid_scale
        if s == 1:
            output[:, :, 1 + self.xy_param_ix[1]] += torch.arange(height, dtype=torch.float32, device=output.device)[None, None, :, None]
            output[:, :, 1 + self.xy_param_ix[0]] += torch.arange(width, dtype=torch.float32, device=output.device)[None, None, None, :]
        else:
            cy = (torch.arange(height, dtype=torch.float32, device=output.device) + 0.5) / s - 0.5
            cx = (torch.arange(width, dtype=torch.float32, device=output.device) + 0.5) / s - 0.5
            output[:, :, 1 + self.xy_param_ix[1]] = output[:, :, 1 + self.xy_param_ix[1]] / s + cy[None, None, :, None]
            output[:, :, 1 + self.xy_param_ix[0]] = output[:, :, 1 + self.xy_param_ix[0]] / s + cx[None, None, None, :]
        return output

    def trunk(self, images, rn2=None):
        """Shared per-frame features -> combiner -> main head (before output scaling). images [B, window, H, W]."""
        b, frames, h, w = images.shape
        assert frames == self.window
        x = self.prepare_input(images, rn2).reshape(b*frames, self.in_ch, h, w)
        x = self.unet_shared(x).reshape(b, -1, h, w)
        return self.head(self.unet_combiner(x))

    def forward_with_features(self, images, rn2=None):
        """Single pass returning (output [B, 1, C, s*H, s*W], shared per-frame features [B, window, C_s, H, W])."""
        b, frames, h, w = images.shape
        assert frames == self.window
        x = self.prepare_input(images, rn2).reshape(b*frames, self.in_ch, h, w)
        sf = self.unet_shared(x)
        out = self.to_global_coords(self.apply_output_scaling(self.head(self.unet_combiner(sf.reshape(b, -1, h, w)))))
        return out, sf.reshape(b, frames, -1, h, w)

    def forward(self, images, rn2=None):
        return self.to_global_coords(self.apply_output_scaling(self.trunk(images, rn2)))

    def create_loss(self, **gmm_kwargs):
        return DetectorLoss(self.param_names, **gmm_kwargs)
