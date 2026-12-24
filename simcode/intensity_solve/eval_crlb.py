"""Standalone CRLB & intensity/modulation-slope diagnostic for per-frame intensity estimators.

Evaluates one or more intensity models ('physics', 'intensity_unet:<weights.pt>', 'resid_wls:<weights.pt>')
on the exact same held-out simulated scenes from a frozen DetectorNet, separating:
  - Isolated spots (nearest other GT emitter > --iso_px, default 4.0 px)
  - All / crowded spots

Reports and plots:
  1. Isolated-spot RMSE / CRLB vs per-frame photon count N_i (target = 1.0)
  2. All-spot (crowded) RMSE / CRLB vs N_i
  3. Per-bin intensity slope dI_hat/dI_true & modulation fraction slope (target = 1.0; flags regression to mean)
  4. Calibration z-score std (I_hat - I_true) / sigma_i vs N_i (target = 1.0)

Example:
  python -m simcode.intensity_solve.eval_crlb \\
    --base /path/to/detector.pt --live /path/to/live_v3.args.json --calib /path/to/calib.psf.zip \\
    --models "0-param WLS=physics" "IntensityUNet=intensity_unet:/path/iu.pt" "ResidWLS=resid_wls:/path/rw.pt" \\
    --out /path/to/crlb_diag
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from simcode.detector.infer import load_base
from simcode.detector.sim import SimWindow
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector.tb import gt_ni_crlb
from . import templates as PI
from . import widefield as WF
from .emitter_net import load_intensity_net
from .train_emitter import prepare_scene, isolated_mask, fraction_slope, intensity_slope


PLOT_BINS = [
    (0, 30), (30, 60), (60, 100), (100, 150), (150, 210),
    (210, 280), (280, 370), (370, 480), (480, 620), (620, 800), (800, 1000),
]


def _bin_label(lo, hi):
    return f'{lo:g}-{hi:g}' if hi < 1e8 else f'{lo:g}+'


@torch.no_grad()
def eval_one(spec, scenes, crlbs, isos, calib, dev='cuda'):
    """spec: 'physics' | 'intensity_unet:/path/to/weights.pt' | 'resid_wls:/path/to/weights.pt'."""
    if spec == 'physics':
        mode, wpath = 'physics', None
    else:
        mode, wpath = spec.split(':', 1)
    if mode not in ('physics', 'intensity_unet', 'resid_wls'):
        raise ValueError(f"model spec {spec!r}: expected 'physics', 'intensity_unet:<weights.pt>' or 'resid_wls:<weights.pt>'")

    wls = jf = net = tmpl = None
    if mode in ('physics', 'resid_wls'):
        wls = WF.JointIntensitySolve(T=6).to(dev).eval()
        jf = wls.make_fitter(calib, S=wls.S, bg_poly=wls.K, n_irls0=wls.n_irls0, device=dev)
    if mode in ('resid_wls', 'intensity_unet'):
        net, _ = load_intensity_net(wpath, dev=dev)
        if mode == 'intensity_unet':
            tmpl = PI.PSFTemplate(calib, P=net.P, device=dev)

    ests, tgts, sigs, crs, iss = [], [], [], [], []
    for v, cr, iso in zip(scenes, crlbs, isos):
        ie = v['ie']
        if len(ie) == 0:
            continue
        if mode == 'physics':
            o = wls(v['frames'], v['bgA'], v['det'], jf, v['rn2'], extra=False)
        elif mode == 'resid_wls':
            o0 = wls(v['frames'], v['bgA'], v['det'], jf, v['rn2'], extra=True)
            g, _, _ = WF.JI.stamps(jf.tmpl, v['det']['x'], v['det']['y'], v['det']['z'], None, v['frames'].shape[-2:])
            o = net(v['frames'], v['det'], o0, g)
        else:
            o = net(v['frames'], v['det'], v['p_map'], tmpl, cand=v['cand'], rn2=v.get('rn2'))
        I, L, Ig = o['I'][ie], o['L'][ie], v['Ni']
        ests.append(I.cpu().numpy())
        tgts.append(Ig.cpu().numpy())
        sigs.append((L * L).sum(-1).sqrt().cpu().numpy())
        crs.append(cr)
        iss.append(iso)

    e = np.concatenate(ests)
    t = np.concatenate(tgts)
    s = np.concatenate(sigs)
    cr = np.concatenate(crs)
    iso = np.concatenate(iss)

    def summarize(mask):
        em, tm, sm, crm = e[mask], t[mask], s[mask], cr[mask]
        dm = em - tm
        zm = dm / np.maximum(sm, 1e-6)
        # B-scaled (SIM-relevant) shape error: absorbs the per-window common-mode scale (z / PSF-width error)
        ok_w = (em.sum(1) > 50.0) & (tm.sum(1) > 50.0)
        e_ok, t_ok, cr_ok = em[ok_w], tm[ok_w], crm[ok_w]
        scale = t_ok.sum(1, keepdims=True) / np.maximum(e_ok.sum(1, keepdims=True), 1e-6)
        d_shp = e_ok * scale - t_ok
        cr_shp = cr_ok * np.sqrt((em.shape[1] - 1.0) / em.shape[1])
        bins = []
        for lo, hi in PLOT_BINS:
            sel = (tm >= lo) & (tm < hi)
            n = int(sel.sum())
            sel_s = (t_ok >= lo) & (t_ok < hi)
            if n < 30:
                bins.append(dict(label=_bin_label(lo, hi), lo=lo, hi=hi, n=n, mean_t=None,
                                 ratio=None, rmse=None, crlb=None, bias_crlb=None, zstd=None, slope=None,
                                 shape_rmse=None, shape_crlb=None, shape_ratio=None))
                continue
            rm = float(np.sqrt(np.mean(dm[sel] ** 2)))
            cm = float(np.sqrt(np.mean(crm[sel] ** 2)))
            sl = intensity_slope(em[sel], tm[sel])
            s_rm = float(np.sqrt(np.mean(d_shp[sel_s] ** 2))) if sel_s.sum() >= 30 else None
            s_cm = float(np.sqrt(np.mean(cr_shp[sel_s] ** 2))) if sel_s.sum() >= 30 else None
            bins.append(dict(
                label=_bin_label(lo, hi), lo=lo, hi=hi, n=n,
                mean_t=float(np.mean(tm[sel])),
                ratio=rm / cm, rmse=rm, crlb=cm,
                bias_crlb=float(np.mean(dm[sel]) / cm),
                zstd=float(np.std(zm[sel])),
                slope=sl,
                shape_rmse=s_rm,
                shape_crlb=s_cm,
                shape_ratio=(s_rm / s_cm) if (s_rm is not None and s_cm is not None) else None,
            ))
        return dict(
            n_emitters=int(len(em)),
            ratio_all=float(np.sqrt(np.mean(dm ** 2) / np.mean(crm ** 2))),
            rmse_all=float(np.sqrt(np.mean(dm ** 2))),
            crlb_all=float(np.sqrt(np.mean(crm ** 2))),
            shape_ratio_all=float(np.sqrt(np.mean(d_shp ** 2) / np.mean(cr_shp ** 2))) if len(e_ok) else float('nan'),
            zstd_all=float(np.std(zm)),
            frac_slope=fraction_slope(em, tm),
            int_slope=intensity_slope(em, tm),
            bins=bins,
        )

    return dict(
        spec=spec,
        isolated=summarize(iso),
        all=summarize(np.ones(len(iso), dtype=bool)),
        crowded=summarize(~iso),
    )


def make_plot(results, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), dpi=160)
    colors = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e']

    # Determine x positions (actual mean true N_i per populated bin, clamped to <= 1000)
    first = next(iter(results.values()))
    def _xy(bins, key):
        xs, ys = [], []
        for b in bins:
            if b['mean_t'] is not None and b[key] is not None:
                xs.append(b['mean_t'])
                ys.append(b[key])
        return np.asarray(xs, float), np.asarray(ys, float)

    x_sc, y_sc = _xy(first['isolated']['bins'], 'shape_crlb')
    x_rc, y_rc = _xy(first['isolated']['bins'], 'crlb')
    axes[0, 0].plot(x_sc, y_sc, 'k--', lw=2.0, label='CRLB (5/6-dof shape bound)')
    axes[0, 1].plot(x_rc, y_rc, 'k--', lw=2.0, label='CRLB (fixed-xyz raw N_i bound)')

    max_x = 100.0
    for idx, (name, res) in enumerate(results.items()):
        col = colors[idx % len(colors)]
        xs, y_shp = _xy(res['isolated']['bins'], 'shape_rmse')
        if len(xs):
            max_x = max(max_x, float(xs.max()))
            axes[0, 0].plot(xs, y_shp, '-o', color=col, lw=2, ms=5,
                            label=f"{name} ({res['isolated']['shape_ratio_all']:.2f}× CRLB)")
        xi, yi = _xy(res['isolated']['bins'], 'rmse')
        xa, ya = _xy(res['all']['bins'], 'rmse')
        if len(xa):
            max_x = max(max_x, float(xa.max()))
        if len(xi):
            axes[0, 1].plot(xi, yi, '-o', color=col, lw=2, ms=5,
                            label=f"{name} iso ({res['isolated']['ratio_all']:.2f}×)")
        if len(xa):
            axes[0, 1].plot(xa, ya, ':s', color=col, lw=1.4, ms=4, alpha=0.8,
                            label=f"{name} all ({res['all']['ratio_all']:.2f}×)")
        xsl, ysl = _xy(res['all']['bins'], 'slope')
        if len(xsl):
            axes[1, 0].plot(xsl, ysl, '-^', color=col, lw=2, ms=5,
                            label=f"{name} (frac_sl={res['all']['frac_slope']:.3f}, int_sl={res['all']['int_slope']:.3f})")
        xzi, yzi = _xy(res['isolated']['bins'], 'zstd')
        xza, yza = _xy(res['all']['bins'], 'zstd')
        if len(xzi):
            axes[1, 1].plot(xzi, yzi, '-o', color=col, lw=2, ms=5,
                            label=f"{name} iso ({res['isolated']['zstd_all']:.2f})")
        if len(xza):
            axes[1, 1].plot(xza, yza, '--x', color=col, lw=1.4, ms=4, alpha=0.75,
                            label=f"{name} all ({res['all']['zstd_all']:.2f})")

    axes[0, 0].set_yscale('log')
    axes[0, 1].set_yscale('log')
    axes[0, 0].set_title('Isolated spots: SIM-relevant shape RMSE vs CRLB (log)', fontsize=10.5)
    axes[0, 1].set_title('Raw per-frame N_i RMSE vs fixed-xyz CRLB (log)', fontsize=10.5)
    axes[1, 0].set_title('Intensity slope dÎ / dI_true per bin (target = 1.0)', fontsize=10.5)
    axes[1, 1].set_title('Uncertainty calibration: z-score std (target = 1.0)', fontsize=10.5)
    ylabels = ['RMSE / CRLB (photons)', 'RMSE / CRLB (photons)', 'OLS Slope', 'std((Î - I) / σ)']
    x_hi = min(1000.0, max(100.0, np.ceil(max_x / 50.0) * 50.0 + 25.0))
    for i, (ax, yl) in enumerate(zip(axes.ravel(), ylabels)):
        if i >= 2:
            ax.axhline(1.0, color='k', ls=':', lw=1.2)
        ax.set_xlim(0.0, x_hi)
        ax.set_xlabel('True per-frame photons N_i')
        ax.set_ylabel(yl)
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(fontsize=8)
    axes[1, 0].set_ylim(0.5, 1.3)
    axes[1, 1].set_ylim(0.4, 2.2)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description='CRLB and intensity/modulation slope evaluation')
    ap.add_argument('--base', required=True, help='Frozen DetectorNet weights (.pt)')
    ap.add_argument('--sigma_scale', default='', help='Optional DetectorNet sigma_scale.json')
    ap.add_argument('--live', required=True, help='Simulator live args.json')
    ap.add_argument('--calib', required=True, help='PSF calibration (.psf.zip)')
    ap.add_argument('--models', nargs='+', required=True, help='List of "Label=spec" items')
    ap.add_argument('--out', required=True, help='Output prefix (writes <out>.json and <out>.png)')
    ap.add_argument('--nb', type=int, default=24, help='Number of held-out batches')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--halo', type=int, default=0)
    ap.add_argument('--seed', type=int, default=99001)
    ap.add_argument('--p_joint', type=float, default=0.5)
    ap.add_argument('--label_min', type=float, default=300.0)
    ap.add_argument('--photon_label', default='detected')
    ap.add_argument('--iso_px', type=float, default=8.0)
    a = ap.parse_args(argv)

    dev = 'cuda'
    A, _ = load_base(a.base, dev)
    cal = load_scale(a.sigma_scale) if a.sigma_scale else None
    S = SimWindow(a.live, a.seed, a.batch, size=a.size, halo=a.halo,
                  label_min=a.label_min, photon_label=a.photon_label)
    scenes, crlbs, isos = [], [], []
    for sc in S.scenes(a.nb, seed=a.seed):
        v = prepare_scene(S, A, sc, a.p_joint, cal)
        cr = gt_ni_crlb(v['lab'], a.calib, device=dev)[v['ig']]
        iso = isolated_mask(v['lab'], v['ig'], min_dist_px=a.iso_px)
        scenes.append(v)
        crlbs.append(cr)
        isos.append(iso)

    results = {}
    for item in a.models:
        name, spec = item.split('=', 1)
        res = eval_one(spec, scenes, crlbs, isos, a.calib, dev=dev)
        results[name] = res
        print(
            f'{name:18s} | iso RMSE/CRLB={res["isolated"]["ratio_all"]:.3f} (zstd={res["isolated"]["zstd_all"]:.2f}, '
            f'fslope={res["isolated"]["frac_slope"]:.3f}) | '
            f'all RMSE/CRLB={res["all"]["ratio_all"]:.3f} (crwd={res["crowded"]["ratio_all"]:.3f}, '
            f'fslope={res["all"]["frac_slope"]:.3f}, islope={res["all"]["int_slope"]:.3f})',
            flush=True,
        )

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.with_suffix('.json').write_text(json.dumps(results, indent=1))
    make_plot(results, out_p.with_suffix('.png'))
    print(f'Saved -> {out_p.with_suffix(".png")}', flush=True)


if __name__ == '__main__':
    main()
