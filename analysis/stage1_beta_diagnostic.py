"""Plan 1 diagnostic: why does the learned beta decay over the sliding windows?

Three offline checks on a finished Boussinesq run (no training):

  A. Ground truth: per-window beta from the GT vorticity residual, fitted by least squares (L2)
     and by least absolute deviation (L1, the loss training actually uses). Same residual and
     units as analysis/stage1_gt_fit.py (train grid, optional blur).
  B. Learned velocity: rebuild the training residual exactly as velocity_training/train.py does,
         r = w_t - [adv(w_{t-1}, v_{t-1}, dt) + dt * stretch],   b = dt * grad(rho_{t-1}) x e_up
     from the saved per-frame velocity models, and fit beta per frame pair (L2 and L1), with
     rho from (i) GT density and (ii) the run's own splatted density (frames with a saved state).
  C. Density scale: splatted density * rho_scale against GT density per frame.

For a scalar beta, the L1 optimum of sum_i |r_i - beta * b_i| is the weighted median of r_i / b_i
with weights |b_i|; the L2 optimum is (b . r) / (b . b).

Run from the repo root (needs the GPU: the velocity models are Taichi kernels):
    uv run --no-sync python -m analysis.stage1_beta_diagnostic --run log/stage1/<mode>_lam<l>/seed<k>_<time>
Writes ref/results/stage1_beta_diagnostic.json and .png.
"""

from utils.security import harden_runtime
harden_runtime()

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analysis.stage1_gt_fit import (downsample, frame_terms, gaussian_blur, load_gt, resolve_velocity_layout,
                                    staggered_to_centered)
from utils.splat_grid import gaussian_blur3d, gaussian_mass, splat_density
import utils.grid_utils as utils_grid


def l2_beta(r, b):
    r, b = r.reshape(-1).double(), b.reshape(-1).double()
    return float((b @ r) / (b @ b))


def l1_beta(r, b):
    """argmin_beta sum |r - beta b|: weighted median of r/b with weights |b|."""
    r, b = r.reshape(-1).double(), b.reshape(-1).double()
    keep = b.abs() > 1e-12 * b.abs().max()
    ratio, w = r[keep] / b[keep], b[keep].abs()
    order = torch.argsort(ratio)
    cw = torch.cumsum(w[order], 0)
    i = int(torch.searchsorted(cw, 0.5 * cw[-1]))
    return float(ratio[order][i])


def l1_loss_curve(r, b, betas):
    return [float((r - be * b).abs().mean()) for be in betas]


def coord_transform(datadir, scene_scale, device):
    from analysis.calibrate_rho_scale import coord_transform as ct
    return ct(datadir, scene_scale, device)


def gt_density_train_grid(gt_dir, frame, grid, s, blur, device):
    nx, ny, nz = grid
    gt = np.load(Path(gt_dir) / f'density_{frame:04d}.npz')['arr_0'][:nz, :ny, :nx, 0].transpose(2, 1, 0)
    gt = torch.from_numpy(np.ascontiguousarray(gt)).to(device).float()
    return gaussian_blur3d(F.avg_pool3d(gt[None, None], s)[0, 0], blur)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--gt_dir', default='gt/scalarsyn')
    p.add_argument('--window', type=int, default=10)
    p.add_argument('--gt_blur', type=float, nargs='+', default=[0.0, 1.0], help='blur(s) for check A')
    p.add_argument('--out', default='ref/results/stage1_beta_diagnostic.json')
    args = p.parse_args()
    device = 'cuda'
    run = Path(args.run)
    cfg = json.loads((run / 'args.json').read_text())
    grid = [int(cfg['Nx']), int(cfg['Ny']), int(cfg['Nz'])]
    s = int(float(cfg['scale']))
    dt = float(cfg['sim_steps']) / s
    blur = float(cfg.get('density_blur', 1.0))
    rho_scale = float(cfg.get('rho_scale', 1.0))
    n_frames = 30
    W = args.window
    windows = [(st, st + W) for st in range(0, n_frames - W + 1)]
    result = {'run': str(run), 'grid': grid, 'scale': s, 'dt': dt, 'density_blur': blur, 'rho_scale': rho_scale}

    # ---------------- A. Ground truth, L2 vs L1 per window ----------------
    rho, vel_raw = load_gt(Path(args.gt_dir), n_frames, grid)
    order, layout, _ = resolve_velocity_layout(vel_raw, device)
    vel = vel_raw if order == 'xyz' else vel_raw.flip(-1)
    if layout == 'staggered':
        vel = torch.stack([staggered_to_centered(v) for v in vel])
    rho_tr = torch.stack([downsample(r, s) for r in rho])
    vel_tr = torch.stack([downsample(v, s) for v in vel])
    del rho, vel, vel_raw
    gt_res = {}
    for gb in args.gt_blur:
        pairs = []
        for t in range(n_frames - 1):
            r0, r1, v0, v1 = (x.to(device) for x in (rho_tr[t], rho_tr[t + 1], vel_tr[t], vel_tr[t + 1]))
            if gb > 0:
                r0, r1, v0, v1 = (gaussian_blur(x, gb) for x in (r0, r1, v0, v1))
            ft = frame_terms(r0, v0, r1, v1, float(cfg['sim_steps']), float(s), 1.0, 0.01, 0.15, 2)
            pairs.append((ft['R_fixed'], ft['B']))
        per_window = []
        for a, b in windows:
            R = torch.cat([pairs[t][0] for t in range(a, b - 1)])
            B = torch.cat([pairs[t][1] for t in range(a, b - 1)])
            per_window.append({'window': [a, b], 'beta_l2': l2_beta(R, B), 'beta_l1': l1_beta(R, B)})
        gt_res[f'blur{gb:g}'] = per_window
        print(f'A. GT blur {gb:g}: beta_l2 first/last window {per_window[0]["beta_l2"]:.4f} / '
              f'{per_window[-1]["beta_l2"]:.4f}; beta_l1 {per_window[0]["beta_l1"]:.4f} / {per_window[-1]["beta_l1"]:.4f}')
    result['A_gt_per_window'] = gt_res
    del rho_tr, vel_tr
    torch.cuda.empty_cache()

    # ---------------- B. Learned velocity, exact training residual ----------------
    from velocity_common.dfrbf import TiDFRBF
    from velocity_training.momentum import (advect_vorticity_field_torch, buoyancy_source_torch,
                                            compute_velocity_gradient_torch)
    nx, ny, nz = (g // s for g in grid)
    lengths = torch.tensor(grid, dtype=torch.float32, device=device)
    gp = torch.from_numpy(utils_grid.generate_gridpoints((nx, ny, nz), np.zeros(3), np.array(grid))).float().to(device)
    ct = coord_transform(cfg['datadir'], float(cfg.get('scene_scale', 1.0)), device)

    def velocity(frame):
        m = TiDFRBF.load(str(run / 'frame_velocities' / f'frame_{frame:03d}_velocity.pth'), device=device)
        with torch.no_grad():
            return m(gp).view(nx, ny, nz, 3), m.vorticity(gp).view(nx, ny, nz, 3)

    def splat(frame):
        path = run / 'frame_gaussians' / f'frame_{frame:03d}_gaussian.pth'
        if not path.exists():
            return None, 0
        state, _ = torch.load(path, map_location=device, weights_only=True)
        xyz = ct.world2smoke(state[1].detach().float()) * lengths
        mass = gaussian_mass(torch.sigmoid(state[8].detach().float()), torch.exp(state[6].detach().float()))
        return splat_density(xyz, mass, (nx, ny, nz), lengths, blur_sigma=blur) * rho_scale, int(xyz.shape[0])

    vel_files = sorted(int(f.name[6:9]) for f in (run / 'frame_velocities').glob('frame_*_velocity.pth'))
    learned, density = [], []
    v_prev, w_prev = velocity(vel_files[0])
    for t in vel_files[1:]:
        v_t, w_t = velocity(t)
        with torch.no_grad():
            w_adv = advect_vorticity_field_torch(w_prev, v_prev, dt, inflow_height_ratio=0.0)
            stretch = torch.einsum('...j,...ij->...i', w_adv, compute_velocity_gradient_torch(v_prev))
            r = w_t - (w_adv + dt * stretch)
            rho_gt = gt_density_train_grid(args.gt_dir, t - 1, grid, s, blur, device)
            b_gt = dt * buoyancy_source_torch(rho_gt)
            rho_sp, n_g = splat(t - 1)
            entry = {'pair': [t - 1, t], 'beta_l2_gt_rho': l2_beta(r, b_gt), 'beta_l1_gt_rho': l1_beta(r, b_gt),
                     'r_mean_abs': float(r.abs().mean()), 'b_gt_mean_abs': float(b_gt.abs().mean())}
            if rho_sp is not None:
                b_sp = dt * buoyancy_source_torch(rho_sp)
                entry.update({'beta_l2_splat_rho': l2_beta(r, b_sp), 'beta_l1_splat_rho': l1_beta(r, b_sp),
                              'b_splat_mean_abs': float(b_sp.abs().mean())})
                a, g = rho_sp.reshape(-1).double(), rho_gt.reshape(-1).double()
                ga = torch.stack(torch.gradient(rho_sp.double()), -1).reshape(-1)
                gg = torch.stack(torch.gradient(rho_gt.double()), -1).reshape(-1)
                density.append({'frame': t - 1, 'gaussians': n_g,
                                'splat_over_gt_scale': float((a @ g) / (g @ g)),
                                'corr': float(torch.corrcoef(torch.stack([a, g]))[0, 1]),
                                'grad_corr': float(torch.corrcoef(torch.stack([ga, gg]))[0, 1]),
                                'mass_splat': float(a.sum()), 'mass_gt': float(g.sum())})
        learned.append(entry)
        v_prev, w_prev = v_t, w_t
        print(f'B. pair {t-1}->{t}: beta L2/L1 with GT rho {entry["beta_l2_gt_rho"]:+.4f}/{entry["beta_l1_gt_rho"]:+.4f}'
              + (f', with splat rho {entry["beta_l2_splat_rho"]:+.4f}/{entry["beta_l1_splat_rho"]:+.4f}'
                 if 'beta_l2_splat_rho' in entry else ''))
    result['B_learned_per_pair'] = learned
    result['C_density_per_frame'] = density
    prior_path = run / 'momentum_prior.json'
    if prior_path.exists():
        result['beta_learned_per_window'] = [w['beta'] for w in json.loads(prior_path.read_text())]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    plot(result, out.with_suffix('.png'))
    print(f'Wrote {out} and {out.with_suffix(".png")}')


def plot(res, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(13, 4), layout='constrained')
    FigureCanvasAgg(fig)
    ax1, ax2, ax3 = fig.subplots(1, 3)
    for key, rows in res['A_gt_per_window'].items():
        x = [r['window'][0] for r in rows]
        ax1.plot(x, [r['beta_l2'] for r in rows], label=f'GT {key} L2')
        ax1.plot(x, [r['beta_l1'] for r in rows], '--', label=f'GT {key} L1')
    if 'beta_learned_per_window' in res:
        ax1.plot(range(len(res['beta_learned_per_window'])), res['beta_learned_per_window'], 'k', lw=2,
                 label='learned (run)')
    ax1.set(xlabel='window start frame', ylabel='beta', title='A. beta per window')
    ax1.legend(fontsize=7)
    B = res['B_learned_per_pair']
    x = [r['pair'][0] for r in B]
    for key, style in [('beta_l2_gt_rho', '-'), ('beta_l1_gt_rho', '--')]:
        ax2.plot(x, [r[key] for r in B], style, label=key)
    xs = [r['pair'][0] for r in B if 'beta_l2_splat_rho' in r]
    for key, style in [('beta_l2_splat_rho', '-'), ('beta_l1_splat_rho', '--')]:
        ax2.plot(xs, [r[key] for r in B if key in r], style, label=key)
    ax2.axhline(0, color='#999', lw=0.8)
    ax2.set(xlabel='frame t-1', ylabel='beta', title='B. best beta on learned velocity')
    ax2.legend(fontsize=7)
    C = res['C_density_per_frame']
    ax3.plot([c['frame'] for c in C], [c['splat_over_gt_scale'] for c in C], label='splat / GT scale')
    ax3.plot([c['frame'] for c in C], [c['grad_corr'] for c in C], label='grad rho corr')
    ax3.axhline(1, color='#999', lw=0.8)
    ax3.set(xlabel='frame', title='C. splatted density vs GT')
    ax3.legend(fontsize=7)
    fig.savefig(path, dpi=130)


if __name__ == '__main__':
    main()
