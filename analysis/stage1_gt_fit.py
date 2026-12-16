"""Plan 1, step 1.2: go/no-go fit of a Boussinesq vorticity prior on ScalarSyn ground truth.

Reads only the GT volumes. For every pair of consecutive frames it forms the residual of
the vorticity-transport loss LagrangianSplats trains with,

    R = w_{t+1} - [ adv(w_t) + k * stretch(adv(w_t), grad v_t) ]          (semi-Lagrangian)

and asks how much of it the two missing terms explain:

    R  ~=  k * ( beta * B + nu * V ),   B = curl(rho_t * y_up) = grad(rho_t) x y_up,
                                        V = laplacian(adv(w_t))

y_up is the direction the plume rises, so beta > 0 means buoyancy pushes smoke up.
As a cross-check, the same fit is repeated on the midpoint Eulerian form used in
ref/buoyancy_residual_toy.py, which involves no interpolation.

Units: lengths in full-resolution GT cells, time in solver steps; one frame is k steps.
Training uses k = sim_steps (2) implicitly; the script also fits k from the data. In
these units beta needs no conversion for the training loss, and nu_train = nu / scale
(see conversions in the output).

Run from the repo root:
    uv run --no-sync python -m analysis.stage1_gt_fit
Writes results/stage1_gt_fit.json and results/stage1_gt_fit.png.
"""

from utils.security import harden_runtime
harden_runtime()

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DTYPE = torch.float64


# ----------------------------------------------------------------------------
# Loading and axis conventions
# ----------------------------------------------------------------------------

GT_VELOCITY_NAMES = ('velocity_', 'velocityGrid_')   # ScalarSyn; Biplume, Sphere, Suzanne


def gt_velocity_path(gt_dir: Path, frame: int) -> Path:
    """The GT velocity file of one frame. Scenes name it velocity_NNNN or velocityGrid_NNNN; a
    directory holding both (or neither) is refused rather than guessed."""
    gt_dir = Path(gt_dir)
    found = [gt_dir / f'{name}{frame:04d}.npz' for name in GT_VELOCITY_NAMES]
    found = [path for path in found if path.is_file()]
    if len(found) != 1:
        names = ' or '.join(f'{name}{frame:04d}.npz' for name in GT_VELOCITY_NAMES)
        raise FileNotFoundError(f'{gt_dir}: expected exactly one of {names}, found {len(found)}')
    return found[0]


def load_gt_velocity(gt_dir: Path, frame: int, crop_xyz) -> torch.Tensor:
    """Read one raw velocity frame as [X,Y,Z,3], with stored component order."""
    nx, ny, nz = crop_xyz
    path = gt_velocity_path(gt_dir, frame)
    with np.load(path) as data:
        velocity = data['arr_0'][:nz, :ny, :nx, :]
        if velocity.shape != (nz, ny, nx, 3):
            raise ValueError(f'Expected velocity shape {(nz, ny, nx, 3)} in {path}, got {velocity.shape}')
        return torch.from_numpy(np.ascontiguousarray(velocity.transpose(2, 1, 0, 3)))


def load_gt(gt_dir: Path, n_frames: int, crop_xyz):
    """Return rho [T,X,Y,Z] and raw velocity [T,X,Y,Z,3] (components as stored), CPU float64.

    GT arrays are stored (z, y, x, c); evaluation crops them with [:Nz, :Ny, :Nx].
    """
    nx, ny, nz = crop_xyz
    rhos, vels = [], []
    for t in range(n_frames):
        r = np.load(gt_dir / f'density_{t:04d}.npz')['arr_0'][:nz, :ny, :nx, 0]
        rhos.append(torch.from_numpy(np.ascontiguousarray(r.transpose(2, 1, 0))))
        vels.append(load_gt_velocity(gt_dir, t, crop_xyz))
    return torch.stack(rhos).to(DTYPE), torch.stack(vels).to(DTYPE)


def d(f, axis, h):
    """Central difference along a spatial axis of [..., X, Y, Z] data (one-sided at edges)."""
    return torch.gradient(f, spacing=h, dim=axis)[0]


def grad_v(v, h):
    """[X,Y,Z,3] -> [X,Y,Z,3,3] with g[..., i, j] = d_j v_i (same layout as train.py)."""
    return torch.stack([torch.stack([d(v[..., i], j, h) for j in range(3)], -1) for i in range(3)], -2)


def curl_from_grad(g):
    return torch.stack([g[..., 2, 1] - g[..., 1, 2],
                        g[..., 0, 2] - g[..., 2, 0],
                        g[..., 1, 0] - g[..., 0, 1]], -1)


def divergence(v, h):
    return d(v[..., 0], 0, h) + d(v[..., 1], 1, h) + d(v[..., 2], 2, h)


def laplacian(f, h):
    """7-point Laplacian of [X,Y,Z,C]; zero on the outermost layer (always masked out)."""
    out = torch.zeros_like(f)
    c = f[1:-1, 1:-1, 1:-1]
    out[1:-1, 1:-1, 1:-1] = (f[2:, 1:-1, 1:-1] + f[:-2, 1:-1, 1:-1] + f[1:-1, 2:, 1:-1]
                             + f[1:-1, :-2, 1:-1] + f[1:-1, 1:-1, 2:] + f[1:-1, 1:-1, :-2] - 6 * c) / h**2
    return out


def advect(f, v, k, h):
    """Semi-Lagrangian backward trace, trilinear, like train.py's advect_vorticity_field_torch.

    f: [X,Y,Z,C], v: [X,Y,Z,3] in cells/step. Points whose trace leaves the domain keep
    their own value (train.py behaviour).
    """
    X, Y, Z, _ = f.shape
    idx = torch.stack(torch.meshgrid(*[torch.arange(n, device=f.device, dtype=f.dtype) for n in (X, Y, Z)],
                                     indexing='ij'), -1)
    src = idx - v * (k / h)
    size = torch.tensor([X - 1, Y - 1, Z - 1], device=f.device, dtype=f.dtype)
    inside = ((src >= 0) & (src <= size)).all(-1, keepdim=True)
    norm = 2 * src / size - 1                        # [X,Y,Z,3] as (x, y, z)
    # grid_sample on [N,C,D,H,W] = [1,C,X,Y,Z] takes grid coordinates ordered (W,H,D) = (z,y,x)
    grid = norm.flip(-1).unsqueeze(0)
    out = F.grid_sample(f.permute(3, 0, 1, 2).unsqueeze(0), grid, mode='bilinear',
                        padding_mode='border', align_corners=True)[0].permute(1, 2, 3, 0)
    return torch.where(inside, out, f)


def gaussian_blur(f, sigma):
    """Separable Gaussian blur over the three spatial axes of [X,Y,Z] or [X,Y,Z,C]."""
    if sigma <= 0:
        return f
    squeeze = f.dim() == 3
    x = f.unsqueeze(-1) if squeeze else f
    r = int(math.ceil(3 * sigma))
    kern = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=f.device, dtype=f.dtype) / sigma) ** 2)
    kern = kern / kern.sum()
    x = x.permute(3, 0, 1, 2).unsqueeze(1)           # [C,1,X,Y,Z]
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = -1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode='replicate'), kern.view(shape))
    x = x[:, 0].permute(1, 2, 3, 0)
    return x[..., 0] if squeeze else x


def downsample(f, s):
    """Average-pool [X,Y,Z] or [X,Y,Z,C] by an integer factor (training grid = GT / scale)."""
    squeeze = f.dim() == 3
    x = (f.unsqueeze(-1) if squeeze else f).permute(3, 0, 1, 2).unsqueeze(0)
    x = F.avg_pool3d(x, s)[0].permute(1, 2, 3, 0)
    return x[..., 0] if squeeze else x


# ----------------------------------------------------------------------------
# Residuals and fits
# ----------------------------------------------------------------------------

STRETCH = {'orig': '...i,...ij->...j',    # train.py as written: (grad v)^T w
           'fixed': '...j,...ij->...i'}   # (w . grad) v


def frame_terms(rho0, v0, rho1, v1, k, h, y_up, mask_rel, inflow_y_frac, border, y_keep=None):
    """Residuals and regressors for one frame pair, restricted to the analysis mask.

    y_keep = (lo, hi) keeps only cells with lo <= y < hi (grid cells), e.g. one plume of a
    two-source scene, or the flow between a bottom and a top source."""
    g0 = grad_v(v0, h)
    w0 = curl_from_grad(g0)
    w1 = curl_from_grad(grad_v(v1, h))
    w_adv = advect(w0, v0, k, h)
    up = torch.zeros(3, device=rho0.device, dtype=rho0.dtype)
    up[1] = y_up
    grad_rho0 = torch.stack([d(rho0, j, h) for j in range(3)], -1)
    B = torch.linalg.cross(grad_rho0, up.expand_as(grad_rho0))
    V = laplacian(w_adv, h)

    X, Y, Z = rho0.shape
    mask = rho0 > mask_rel * rho0.max()
    mask[:border] = mask[-border:] = False
    mask[:, :border] = mask[:, -border:] = False
    mask[:, :, :border] = mask[:, :, -border:] = False
    mask[:, :int(math.ceil(inflow_y_frac * Y)) + border] = False   # inflow source region
    if y_keep is not None:
        lo, hi = y_keep
        mask[:, :max(0, int(lo))] = False
        mask[:, int(hi):] = False

    out = {'mask_n': int(mask.sum())}
    transport = w1 - w_adv
    for form, eq in STRETCH.items():
        S = torch.einsum(eq, w_adv, g0)
        out[f'R_{form}'] = (transport - k * S)[mask]                 # [N,3]
        out[f'S_{form}'] = S[mask]
    out['transport'] = transport[mask]
    out['B'] = (k * B)[mask]
    out['V'] = (k * V)[mask]

    # Midpoint Eulerian form (ref/buoyancy_residual_toy.py): no interpolation involved.
    vm, rm = (v0 + v1) / 2, (rho0 + rho1) / 2
    gm = grad_v(vm, h)
    wm = (w0 + w1) / 2
    gw = grad_v(wm, h)                                                # d_j w_i
    DwDt = (w1 - w0) / k + torch.einsum('...ij,...j->...i', gw, vm)
    out['R_euler'] = (DwDt - torch.einsum('...j,...ij->...i', wm, gm))[mask]
    grad_rm = torch.stack([d(rm, j, h) for j in range(3)], -1)
    out['B_euler'] = torch.linalg.cross(grad_rm, up.expand_as(grad_rm))[mask]
    out['V_euler'] = laplacian(wm, h)[mask]
    return out


def lstsq_fit(y, cols):
    """Fit y ~ sum_c coef_c * col_c (vector rows flattened). Returns coefs and explained fraction."""
    # Normal equations: at most two unknowns, float64, and a QR of the tall matrix
    # would need several GB of GPU memory.
    A = torch.stack([c.reshape(-1) for c in cols], 1)
    yy = y.reshape(-1)
    ata = A.T @ A
    coef = torch.linalg.solve(ata, A.T @ yy)
    resid = yy - A @ coef
    explained = 1 - (resid @ resid) / (yy @ yy)
    ata_inv = torch.linalg.inv(ata)
    sd = torch.sqrt(torch.diag(ata_inv))
    corr = (ata_inv / torch.outer(sd, sd)).tolist()
    return coef.tolist(), float(explained), corr


def fit_suite(terms, r_key, b_key, v_key):
    """Global and per-frame fits for one residual definition."""
    cat = lambda key: torch.cat([t[key] for t in terms])
    R, B, V = cat(r_key), cat(b_key), cat(v_key)
    both, ex_both, corr = lstsq_fit(R, [B, V])
    beta_only, ex_beta, _ = lstsq_fit(R, [B])
    nu_only, ex_nu, _ = lstsq_fit(R, [V])
    per_frame = [lstsq_fit(t[r_key], [t[b_key], t[v_key]]) for t in terms if t['mask_n'] > 50]
    pf_beta = np.array([p[0][0] for p in per_frame])
    pf_nu = np.array([p[0][1] for p in per_frame])
    n = len(per_frame)
    return {
        'beta': both[0], 'nu': both[1],
        'beta_se_frames': float(pf_beta.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
        'nu_se_frames': float(pf_nu.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
        'corr_beta_nu': corr[0][1],
        'explained_both': ex_both, 'explained_beta_only': ex_beta, 'explained_nu_only': ex_nu,
        'beta_only': beta_only[0], 'nu_only': nu_only[0],
        'per_frame_beta': pf_beta.tolist(), 'per_frame_nu': pf_nu.tolist(),
        'per_frame_explained': [p[1] for p in per_frame],
        'per_frame_beta_cv': float(pf_beta.std(ddof=1) / abs(pf_beta.mean())) if n > 1 else None,
        'n_frames': n, 'n_voxels': int(sum(t['mask_n'] for t in terms)),
    }


def run_config(name, rho, vel, *, k, h, y_up, args, device, rho_noise=0.0, blur=0.0, seed=0):
    torch.manual_seed(seed)
    noise_scale = None
    if rho_noise > 0:
        ref = rho[rho > args.mask_rel * rho.max()]
        noise_scale = rho_noise * float(ref.std())
    terms = []
    for t in range(rho.shape[0] - 1):
        r0, r1 = rho[t].to(device), rho[t + 1].to(device)
        v0, v1 = vel[t].to(device), vel[t + 1].to(device)
        if blur > 0:
            r0, r1, v0, v1 = (gaussian_blur(x, blur) for x in (r0, r1, v0, v1))
        if noise_scale is not None:
            def noisy(r):
                n = gaussian_blur(torch.randn_like(r), 1.0)
                return r + noise_scale * n / n.std()
            r0, r1 = noisy(r0), noisy(r1)
        terms.append(frame_terms(r0, v0, r1, v1, k, h, y_up, args.mask_rel, args.inflow_y_frac, args.border))

    cat = lambda key: torch.cat([t[key] for t in terms])
    so, sf = cat('S_orig'), cat('S_fixed')
    tr = cat('transport')
    result = {
        'config': name, 'k_steps_per_frame': k, 'cell_size': h, 'rho_noise': rho_noise, 'blur_cells': blur,
        'grid': list(rho.shape[1:]),
        'stretch_orig_vs_fixed_rel_diff': float((so - sf).norm() / sf.norm()),
        'stretch_share_of_transport_mismatch': float((k * sf).norm() / tr.norm()),
        'fit_semi_lagrangian_fixed': fit_suite(terms, 'R_fixed', 'B', 'V'),
        'fit_semi_lagrangian_orig': fit_suite(terms, 'R_orig', 'B', 'V'),
        'fit_midpoint_euler': fit_suite(terms, 'R_euler', 'B_euler', 'V_euler'),
    }
    f = result['fit_semi_lagrangian_fixed']
    print(f"  {name:34s} beta={f['beta']:+.4f} nu={f['nu']:+.4f}  explained: both={f['explained_both']:.1%} "
          f"beta-only={f['explained_beta_only']:.1%}  per-frame beta CV={f['per_frame_beta_cv']:.2f}")
    return result


# ----------------------------------------------------------------------------
# Convention checks (fail loudly instead of silently fitting the wrong thing)
# ----------------------------------------------------------------------------

def mac_divergence(v):
    """Divergence of a staggered (MAC) field: component i sits on the faces before each cell."""
    return (v[1:, :-1, :-1, 0] - v[:-1, :-1, :-1, 0]
            + v[:-1, 1:, :-1, 1] - v[:-1, :-1, :-1, 1]
            + v[:-1, :-1, 1:, 2] - v[:-1, :-1, :-1, 2])


def resolve_velocity_layout(vel_raw, device):
    """Find the component order and grid layout under which the GT is divergence-free.

    ScalarSyn comes from a staggered-grid solver: it is divergence-free to ~1e-3 of its
    gradient scale with forward (face-to-face) differences, and only ~0.4 with central
    differences. Returns the component order and per-layout rms divergence.
    """
    v = vel_raw[len(vel_raw) // 2].to(device)
    inner = (slice(2, -3),) * 3
    scale = float(grad_v(v, 1.0).pow(2).sum((-1, -2)).mean().sqrt())
    rms = {}
    for order, cand in (('xyz', v), ('zyx', v.flip(-1))):
        rms[f'{order}_staggered'] = float(mac_divergence(cand)[inner].pow(2).mean().sqrt()) / scale
        rms[f'{order}_collocated'] = float(divergence(cand, 1.0)[inner].pow(2).mean().sqrt()) / scale
    best = min(rms, key=rms.get)
    runner_up = sorted(rms.values())[1]
    if runner_up < 20 * rms[best]:
        raise SystemExit(f'cannot identify the GT velocity layout unambiguously: {rms}')
    order, layout = best.split('_')
    return order, layout, rms


def staggered_to_centered(v):
    """Average each component over its two faces: [X,Y,Z,3] face values -> cell centres."""
    out = v.clone()
    for i in range(3):
        nxt = torch.cat([v[..., i].narrow(i, 1, v.shape[i] - 1),
                         v[..., i].narrow(i, v.shape[i] - 1, 1)], dim=i)   # last face repeated
        out[..., i] = 0.5 * (v[..., i] + nxt)
    return out


def fit_time_step(rho, vel, device, h=1.0):
    """Steps per frame k minimizing the density advection mismatch rho_{t+1} vs adv(rho_t, v_t, k)."""
    ks = np.round(np.arange(0.5, 4.01, 0.1), 2)
    err = np.zeros_like(ks)
    frames = range(0, rho.shape[0] - 1, 3)
    for t in frames:
        r0, r1, v0 = rho[t].to(device), rho[t + 1].to(device), vel[t].to(device)
        for i, k in enumerate(ks):
            pred = advect(r0.unsqueeze(-1), v0, float(k), h)[..., 0]
            err[i] += float((pred - r1)[2:-2, 2:-2, 2:-2].pow(2).sum())
    best = int(err.argmin())
    return float(ks[best]), {str(k): float(e / err[best]) for k, e in zip(ks, err)}


def check_advect(device):
    """Integer shift sanity check for the advection helper."""
    f = torch.zeros(10, 12, 8, 1, device=device, dtype=DTYPE)
    f[3, 4, 2] = 1.0
    v = torch.zeros(10, 12, 8, 3, device=device, dtype=DTYPE)
    v[..., 0], v[..., 1], v[..., 2] = 1.0, 2.0, 0.0
    out = advect(f, v, 1.0, 1.0)
    assert float(out[4, 6, 2, 0]) == 1.0 and float(out.sum()) == 1.0, 'advect helper is wrong'


# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gt_dir', default='gt/scalarsyn')
    p.add_argument('--frames', type=int, default=30)
    p.add_argument('--grid', type=int, nargs=3, default=[100, 150, 100], help='config Nx Ny Nz (GT is cropped to it)')
    p.add_argument('--scale', type=int, default=2, help='training grid = GT grid / scale')
    p.add_argument('--sim_steps', type=float, default=2.0, help='solver steps per frame used by training')
    p.add_argument('--mask_rel', type=float, default=0.01, help='analysis mask: rho > mask_rel * max(rho)')
    p.add_argument('--inflow_y_frac', type=float, default=0.15, help='exclude y below this fraction (source)')
    p.add_argument('--border', type=int, default=2)
    p.add_argument('--out', default='results/stage1_gt_fit.json')
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    check_advect(device)

    rho, vel_raw = load_gt(Path(args.gt_dir), args.frames, args.grid)
    order, layout, div = resolve_velocity_layout(vel_raw, device)
    vel = vel_raw if order == 'xyz' else vel_raw.flip(-1)
    if layout == 'staggered':
        vel = torch.stack([staggered_to_centered(v) for v in vel])
    print(f'GT grid (x,y,z) = {tuple(rho.shape[1:])}, {rho.shape[0]} frames; velocity components {order}, '
          f'{layout} layout (rms divergence / gradient scale: '
          + ', '.join(f'{k}={v:.1e}' for k, v in div.items()) + ')')

    smoke = rho > args.mask_rel * rho.max()
    mean_vy = float(vel[..., 1][smoke].mean())
    y_up = 1.0 if mean_vy > 0 else -1.0
    print(f'mean v_y inside smoke = {mean_vy:+.3f} -> buoyant direction is {"+" if y_up > 0 else "-"}y')

    k_fit, k_curve = fit_time_step(rho, vel, device)
    print(f'steps per frame from density advection: k = {k_fit} (training assumes {args.sim_steps})')

    s = args.scale
    rho_tr = torch.stack([downsample(r, s) for r in rho])
    vel_tr = torch.stack([downsample(v, s) for v in vel])

    k = args.sim_steps
    print('\nFits (semi-Lagrangian residual, correct stretching):')
    configs = [
        run_config('full_res', rho, vel, k=k, h=1.0, y_up=y_up, args=args, device=device),
        run_config('train_grid', rho_tr, vel_tr, k=k, h=float(s), y_up=y_up, args=args, device=device),
        run_config('train_grid_blur1', rho_tr, vel_tr, k=k, h=float(s), y_up=y_up, args=args, device=device, blur=1.0),
        run_config('train_grid_rho_noise10', rho_tr, vel_tr, k=k, h=float(s), y_up=y_up, args=args, device=device, rho_noise=0.1),
        run_config('train_grid_rho_noise30', rho_tr, vel_tr, k=k, h=float(s), y_up=y_up, args=args, device=device, rho_noise=0.3),
    ]
    if abs(k_fit - k) > 0.15:
        configs.append(run_config(f'train_grid_k{k_fit}', rho_tr, vel_tr, k=k_fit, h=float(s), y_up=y_up,
                                  args=args, device=device))

    # Decision rule from plan 1 section 1.3, evaluated on the training grid.
    main_fit = configs[1]['fit_semi_lagrangian_fixed']
    nu_ok = main_fit['nu'] >= 0 or (main_fit['nu_se_frames'] is not None
                                    and abs(main_fit['nu']) <= 2 * main_fit['nu_se_frames'])
    checks = {
        'explained_both >= 0.30': main_fit['explained_both'] >= 0.30,
        'beta > 0': main_fit['beta'] > 0,
        'per-frame beta CV < 0.5': main_fit['per_frame_beta_cv'] is not None and main_fit['per_frame_beta_cv'] < 0.5,
        'nu >= 0 (or within 2 SE of 0)': nu_ok,
    }
    decision = 'GO' if all(checks.values()) else 'NO-GO'

    result = {
        'decision': decision, 'decision_checks': checks, 'decision_config': 'train_grid',
        'conventions': {
            'gt_axes': '(z,y,x) on disk, transposed to (x,y,z)', 'velocity_components': order,
            'velocity_layout': layout + (' (re-centred to cell centres)' if layout == 'staggered' else ''),
            'divergence_rms_over_gradient_scale': div, 'buoyant_direction_y': y_up, 'cropped_grid_xyz': args.grid,
            'units': 'lengths in full-res GT cells, time in solver steps; one frame = k steps',
            'k_assumed_by_training': k, 'k_fit_from_density_advection': k_fit,
            'k_fit_relative_error_curve': k_curve,
            'mask': f'rho > {args.mask_rel} * max(rho), {args.border}-cell border and y < '
                    f'{args.inflow_y_frac} * Ny (inflow) excluded',
            'conversion_to_training_loss': 'beta_train = beta; nu_train = nu / scale '
                                           '(train.py uses unit grid spacing and dt = sim_steps / scale)',
        },
        'configs': configs,
        'runtime_s': round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    plot(result, out.with_suffix('.png'))
    print(f'\nDecision: {decision}  {checks}')
    print(f'Wrote {out} and {out.with_suffix(".png")} ({result["runtime_s"]} s)')


def plot(result, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    for cfg in result['configs']:
        f = cfg['fit_semi_lagrangian_fixed']
        axes[0].plot(f['per_frame_beta'], label=cfg['config'])
        axes[1].plot(f['per_frame_explained'], label=cfg['config'])
    axes[0].set(title='Per-frame beta (joint fit)', xlabel='frame pair', ylabel='beta')
    axes[1].set(title='Per-frame explained fraction', xlabel='frame pair', ylabel='1 - |R - fit|^2 / |R|^2')
    names = [c['config'] for c in result['configs']]
    x = np.arange(len(names))
    for i, (key, label) in enumerate([('explained_beta_only', 'beta only'), ('explained_nu_only', 'nu only'),
                                       ('explained_both', 'beta + nu')]):
        axes[2].bar(x + (i - 1) * 0.27, [c['fit_semi_lagrangian_fixed'][key] for c in result['configs']],
                    0.27, label=label)
    axes[2].axhline(0.30, color='k', lw=0.8, ls='--')
    axes[2].set_xticks(x, names, rotation=30, ha='right', fontsize=8)
    axes[2].set(title=f'Explained fraction (decision: {result["decision"]})')
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=7)
    fig.savefig(path, dpi=120)


if __name__ == '__main__':
    main()
