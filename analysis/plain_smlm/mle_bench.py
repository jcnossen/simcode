"""Classical per-frame MLE baseline ("SMLM") on the simulated benchmark movies (bench.py make) or a movie, with a given PSF
(the PSF that rendered the simulation: the ideal case for the baseline): difference-of-Gaussians detection (sigma 1.5 / 5
px), 7 x 7 local maxima above thr x the robust noise of the DoG image, 17 x 17 px patches (frame edge: reflect),
Poisson maximum likelihood of x, y, z, photons, bg (torch_psf.fit.localize, Levenberg-Marquardt, 5 z starts) on
Poisson-equivalent photons (EMCCD: photoelectrons / 2; photons and bg reported back in photoelectrons), CRLB of the same
model (x / y / z sd scaled by sqrt 2: the EMCCD excess noise), rows with x / y at the offset limit or z at a bound
dropped (as the earlier flags == 0 selection). Table: Dataset hdf5 (frame, x, y, z px of pixel_nm, sx, sy, sz, photons, bg, p = 1).
usage: python analysis/plain_smlm/mle_bench.py --movie <bench.npz> --psf <psf.zip> --out <dir> [--pixel_nm 117.6] [--zr -0.75,0.6]"""
import argparse, json, os, time
import numpy as np, torch
import torch.nn.functional as F
from simcode import psf as spsf

dev = 'cuda'


@torch.no_grad()
def detect(fr, thr):
    """fr [n, H, W] photoelectrons -> (f, iy, ix) of the DoG maxima"""
    d = spsf.blur(fr, 1.5, padding='reflect', radius=int(3 * 1.5) + 1) - spsf.blur(fr, 5.0, padding='reflect', radius=int(3 * 5.0) + 1)
    noise = 1.4826 * (d - d.median()).abs().median()
    mx = F.max_pool2d(d[:, None], 7, 1, 3)[:, 0]
    pk = (d == mx) & (d > thr * noise)
    return pk.nonzero(as_tuple=True)


def main():
    from torch_psf.fit import localize, crlb, at_limit
    ap = argparse.ArgumentParser()
    ap.add_argument('--movie', required=True); ap.add_argument('--psf', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--pixel_nm', type=float, default=117.6); ap.add_argument('--pixel_nm_y', type=float, default=None)
    ap.add_argument('--zr', default='-0.75,0.6')
    ap.add_argument('--thr', type=float, default=6.0); ap.add_argument('--R', type=int, default=17)
    ap.add_argument('--excess', type=float, default=2.0)
    a = ap.parse_args()
    from simcode.util.proctitle import set_title; set_title('plain-mle')
    zr = tuple(float(v) for v in a.zr.split(','))
    psf = spsf.calib_psf(a.psf, a.R, device=dev, z_range=zr)
    M = np.load(a.movie)['frames']
    R = a.R; h = R // 2; t0 = time.time(); C = {}
    for s in range(0, len(M), 100):
        fr = torch.tensor(M[s:s + 100], device=dev, dtype=torch.float32)
        f, iy, ix = detect(fr, a.thr)
        if len(f) == 0: continue
        fp = F.pad(fr[:, None], (h, h, h, h), mode='reflect')[:, 0]
        o = torch.arange(R, device=dev)
        rois = fp[f[:, None, None], iy[:, None, None] + o[None, :, None], ix[:, None, None] + o[None, None, :]] / a.excess
        th, nll = localize(psf, rois.clamp(min=0), zstarts=5, z_limits=zr)
        cr = crlb(psf, th) * np.sqrt(a.excess)
        ok = ~at_limit(th, psf) & (th[:, 2] > zr[0] + 0.01) & (th[:, 2] < zr[1] - 0.01) & (th[:, 3] > 0) & torch.isfinite(cr).all(1)
        cols = dict(frame=(f + s)[ok], x=(ix.float() + th[:, 0])[ok], y=(iy.float() + th[:, 1])[ok], z=(th[:, 2] * 1000 / a.pixel_nm)[ok],
                    sx=cr[ok, 0], sy=cr[ok, 1], sz=(cr[ok, 2] * 1000 / a.pixel_nm), photons=(th[:, 3] * a.excess)[ok], bg=(th[:, 4] * a.excess)[ok])
        for k, v in cols.items(): C.setdefault(k, []).append(v.cpu().numpy())
    C = {k: np.concatenate(v) for k, v in C.items()}
    C['p'] = np.ones(len(C['x']), np.float32); C['cov_xz'] = np.zeros(len(C['x']), np.float32); C['cov_yz'] = np.zeros(len(C['x']), np.float32)
    from simcode.dataset import Dataset
    os.makedirs(a.out, exist_ok=True)
    Dataset.from_columns(C, dict(px_nm=a.pixel_nm, **({'pixel_nm_y': a.pixel_nm_y} if a.pixel_nm_y else {}), tag='mle', psf=a.psf), window=1).save(a.out + '/locs_plain.hdf5')
    print('written', a.out, len(C['x']), 'rows', f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
