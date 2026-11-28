"""Fit buoyancy for one ScalarSyn transition using one observed camera image."""
from utils.security import harden_runtime

harden_runtime()

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from analysis.compare_camera_frames import load_rgb, pixel_metrics, save_comparison
from vortex_gaussians import BOUNDARIES, Grid, VortexFlow
from vortex_gaussians.video import (
    backward_camera_step,
    render_camera_positions,
    state_from_gaussians,
)


ANCHOR_FIELDS = {
    '_xyz': 1, '_features_dc': 4, '_features_rest': 5,
    '_scaling': 6, '_rotation': 7, '_opacity': 8,
}


def read_anchor(path):
    capture, *_ = torch.load(path, map_location='cpu', weights_only=True)
    tensors = {name: capture[index].detach().float().contiguous()
               for name, index in ANCHOR_FIELDS.items()}
    positions = tensors['_xyz']
    count = len(positions)
    shapes = {'_xyz': (count, 3), '_features_dc': (count, 1, 3),
              '_scaling': (count, 3), '_rotation': (count, 4), '_opacity': (count, 1)}
    if (not count or any(tensors[name].shape != shape for name, shape in shapes.items())
            or tensors['_features_rest'].ndim != 3
            or tensors['_features_rest'].shape[::2] != (count, 3)
            or not all(torch.isfinite(t).all() for t in tensors.values())):
        raise ValueError('Anchor Gaussian positions and appearance must be finite and have matching shapes')
    return int(capture[0]), tensors


def load_anchor(anchor, settings, device):
    from arguments import ModelHiddenParams
    from scene.gaussian_model import GaussianModel

    defaults = argparse.ArgumentParser()
    params = ModelHiddenParams(defaults)
    hyper = params.extract(argparse.Namespace(**(vars(defaults.parse_args([])) | settings)))
    model = GaussianModel(settings.get('sh_degree', 3), hyper)
    model.active_sh_degree, tensors = anchor
    for name, tensor in tensors.items():
        setattr(model, name, tensor.to(device))
    return model


def select_camera(data_dir, settings, scene_metadata, frame, camera_index, split):
    """Read metadata only. Share camera selection between preflight and the CUDA trainer."""
    documents = {key: json.loads((data_dir / f'transforms_{key}.json').read_text())
                 for key in ('train', 'test')}
    times = {entry['time'] for doc in documents.values() for entry in doc['frames']}
    if not times or not all(map(math.isfinite, times)) or max(times) <= 0:
        raise ValueError('Camera metadata needs a finite, nonempty timeline with positive duration')
    timeline = {time: time / max(times) for time in times}
    videos = scene_metadata.get('train_videos') or [{}]
    frame_count = videos[0].get('frame_num') or settings.get('frame_num') or len(times)
    if frame >= frame_count:
        raise ValueError(f'Target frame {frame} is outside the timeline of {frame_count} frames')
    metadata = documents[split]
    indexed = list(enumerate(metadata['frames']))

    def at_frame(entry, t):
        return round(timeline[entry['time']] * (frame_count - 1)) == t

    candidates = [(i, entry) for i, entry in indexed if at_frame(entry, frame)]
    if camera_index >= len(candidates):
        raise ValueError(f'Frame {frame} has {len(candidates)} matching {split} cameras '
                         f'and camera index {camera_index} was requested')
    index, target = candidates[camera_index]
    pose = np.asarray(target['transform_matrix'], dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('Target camera transform must be a finite 4×4 matrix')
    projection = ('camera_angle_x', 'fl_x', 'fl_y', 'cx', 'cy', 'w', 'h')
    earlier = [entry for _, entry in indexed if at_frame(entry, frame - 1)
               and np.shape(entry['transform_matrix']) == pose.shape
               and np.allclose(entry['transform_matrix'], pose, rtol=0, atol=1e-6)
               and all(entry.get(key, metadata.get(key)) == target.get(key, metadata.get(key))
                       for key in projection)]
    return metadata, timeline, index, target, earlier[0] if len(earlier) == 1 else None


def load_camera(data_dir, settings, selection):
    from scene.dataset import FourDGSdataset
    from scene.dataset_readers import _process_single_frame
    from utils.graphics_utils import focal2fov

    metadata, timeline, index, entry, _ = selection
    fov_x = metadata.get('camera_angle_x')
    if fov_x is None and 'fl_x' in metadata and 'w' in metadata:
        fov_x = focal2fov(metadata['fl_x'], metadata['w'])
    _, info = _process_single_frame((
        index, entry, str(data_dir.resolve()), settings.get('extension', '.png'),
        timeline, settings.get('white_background', False),
        metadata.get('coordinate_system', 'blender').lower(), fov_x,
        settings.get('half_res', False),
    ))
    return FourDGSdataset([info], None, 'Blender')[0], entry['file_path']


def transform_parameters(metadata, settings):
    scale = settings.get('scene_scale', 1.0)
    matrix = np.asarray(metadata['voxel_matrix'], dtype=np.float32)[:, [2, 1, 0, 3]].copy()
    matrix[:3, 3] *= scale
    voxel_scale = np.broadcast_to(metadata['voxel_scale'], (3,)) * scale
    if (not np.isfinite(matrix).all() or not np.isfinite(voxel_scale).all()
            or np.any(voxel_scale <= 0) or np.linalg.matrix_rank(matrix[:3, :3]) != 3):
        raise ValueError('Scene voxel transform must be finite and invertible with positive voxel scales')
    return matrix, voxel_scale


def save_rgb(image, path):
    rgb = image.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(rgb).save(path)


def fit_camera(flow, initial, dt, gaussians, camera, pipe, background, transform, lengths,
               origin, iterations, lr):
    optimizer = torch.optim.Adam([flow.raw_beta], lr=lr)
    history = []
    status = 'completed'
    for step in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = backward_camera_step(
            flow, initial, dt, gaussians, camera, pipe, background, transform, lengths,
            grid_origin=origin,
        )
        loss_value = float(loss)
        grad = flow.raw_beta.grad
        if not math.isfinite(loss_value) or grad is None or not torch.isfinite(grad).all():
            raise RuntimeError(f'Non-finite loss or missing/non-finite buoyancy gradient at step {step}')
        history.append({'step': step, 'beta': flow.beta.item(), 'image_l1': loss_value,
                        'raw_beta_gradient': grad.item(), 'cfl': diagnostics['cfl_velocity']})
        if grad.item() == 0:
            status = 'zero_gradient'
            break
        optimizer.step()
    with torch.no_grad():
        updated, _ = flow.step(initial, dt)
        predicted = render_camera_positions(updated.x, gaussians, camera, pipe, background,
                                            transform, lengths, origin)
        loss = F.l1_loss(predicted, camera.original_image[:3].to(predicted)).item()
    if not math.isfinite(loss):
        raise RuntimeError('Non-finite final image loss')
    return history, status, predicted, loss


def preflight(args, settings, data_dir, selection, checkpoint, anchor, grid, lengths, transform_params):
    _, _, _, target, earlier = selection
    extension = settings.get('extension', '.png')
    background = float(bool(settings.get('white_background', False)))

    def image_path(entry):
        return data_dir / (entry['file_path'] + extension)

    observed_path = image_path(target)
    observed = load_rgb(observed_path, background)
    resize = settings.get('half_res', False)
    factor = 2 if resize is True else {'half': 2, 'quarter': 4}.get(str(resize).lower(), 1)

    def resize_frame(image):
        if factor == 1:
            return image
        import cv2

        height, width = image.shape[:2]
        return cv2.resize(image, (width // factor, height // factor), interpolation=cv2.INTER_LINEAR)

    observed = resize_frame(observed)
    report = {
        'anchor_frame': args.frame, 'target_frame': args.frame + 1,
        'split': args.split, 'camera_index': args.camera_index, 'observed_path': str(observed_path),
        'width': observed.shape[1], 'height': observed.shape[0], 'grid': grid.shape,
        'checkpoint': str(checkpoint) if checkpoint else None,
        'checkpoint_status': 'missing' if anchor is None else 'checked',
    }
    if anchor is not None:
        _, tensors = anchor
        matrix, scale = transform_params
        rotation = torch.from_numpy(matrix[:3, :3])
        translation = torch.from_numpy(matrix[:3, 3])
        x = tensors['_xyz']
        smoke = torch.linalg.solve(rotation, (x - translation).T).T / x.new_tensor(scale)
        centers = smoke * x.new_tensor(lengths) - grid.h / 2
        inside = int(grid.inside(centers).sum())
        report.update(particles=len(x), in_domain_particles=inside)
        if not inside:
            raise ValueError('No checkpoint Gaussians fall inside the solver grid')
    args.out.mkdir(parents=True, exist_ok=True)
    save_rgb(torch.from_numpy(observed).permute(2, 0, 1), args.out / 'observed.png')
    if earlier is None:
        report['persistence'] = {'status': 'no unique earlier frame with matching camera pose and intrinsics'}
    else:
        earlier_path = image_path(earlier)
        prediction = resize_frame(load_rgb(earlier_path, background))
        error, metrics = pixel_metrics(observed, prediction)
        save_rgb(torch.from_numpy(prediction).permute(2, 0, 1), args.out / 'persistence.png')
        save_comparison(observed, prediction, error, args.out / 'persistence_comparison.png',
                        prediction_label='Previous camera frame')
        report['persistence'] = {'status': 'scored', 'image_path': str(earlier_path), **metrics}
    (args.out / 'preflight.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true', help='Check camera and optional checkpoint on CPU')
    parser.add_argument('--baseline', type=Path,
                        help='Run directory containing args.json and frame_gaussians/')
    parser.add_argument('--data-dir', type=Path, help='Override the run’s datadir')
    parser.add_argument('--frame', type=int, default=0, help='Saved anchor frame')
    parser.add_argument('--checkpoint', type=Path, help='Override the saved anchor checkpoint')
    parser.add_argument('--split', choices=('train', 'test'), default='train')
    parser.add_argument('--camera-index', type=int, default=0, help='Camera index within target frame t+1')
    parser.add_argument('--iters', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--beta', type=float, default=0.009)
    parser.add_argument('--rho-scale', type=float, default=1.3e7)
    parser.add_argument('--grid-scale', type=int, default=2, help='Solver cell size in full GT cells')
    parser.add_argument('--boundary', choices=BOUNDARIES, default='free')
    parser.add_argument('--circulation', type=Path,
                        help='Optional NumPy [N,3] initial circulation in anchor Gaussian order')
    parser.add_argument('--out', type=Path, default=Path('ref/results/stage2_camera_fit'))
    args = parser.parse_args()
    if min(args.frame, args.camera_index) < 0 or min(args.iters, args.grid_scale) < 1:
        parser.error('Frame and camera index must be nonnegative and iterations and grid scale positive')
    if not all(map(math.isfinite, (args.lr, args.beta, args.rho_scale))) or min(args.lr, args.rho_scale) <= 0:
        parser.error('Use finite coefficients with positive learning rate and density scale')
    if not args.baseline and not (args.preflight and args.data_dir):
        parser.error('Provide --baseline, or --preflight with --data-dir')
    if not args.preflight and not torch.cuda.is_available():
        parser.error('The camera renderer requires CUDA. Use --preflight for input checks on CPU.')
    settings = json.loads((args.baseline / 'args.json').read_text()) if args.baseline else {}
    data_dir = args.data_dir or Path(settings['datadir'])
    checkpoint = args.checkpoint
    if checkpoint is None and args.baseline:
        checkpoint = args.baseline / 'frame_gaussians' / f'frame_{args.frame:03d}_gaussian.pth'
    if (args.checkpoint or not args.preflight) and not checkpoint.is_file():
        parser.error(f'No Gaussian checkpoint at {checkpoint}')
    lengths = tuple(settings.get(key, size) for key, size in zip(('Nx', 'Ny', 'Nz'), (100, 150, 100)))
    shape = tuple(int(n) // args.grid_scale for n in lengths)
    if min(shape) < 3 or any(n % args.grid_scale for n in lengths):
        parser.error('Scene dimensions must be divisible by grid scale and leave at least three cells per axis')
    grid = Grid(shape, h=float(args.grid_scale))
    origin = grid.h / 2
    dt = float(settings.get('sim_steps', 2))
    if not math.isfinite(dt) or dt <= 0:
        parser.error('Saved sim_steps must be finite and positive')

    try:
        scene_metadata = json.loads((data_dir / 'info.json').read_text())
        selection = select_camera(data_dir, settings, scene_metadata, args.frame + 1,
                                  args.camera_index, args.split)
        transform_params = transform_parameters(scene_metadata, settings)
        anchor = read_anchor(checkpoint) if checkpoint and checkpoint.is_file() else None
        if args.preflight:
            preflight(args, settings, data_dir, selection, checkpoint, anchor, grid, lengths,
                      transform_params)
            return
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    from gaussian_renderer.training import get_background_color
    from velocity_common.coordinate_transform import CoordinateTransform

    device = torch.device('cuda')
    gaussians = load_anchor(anchor, settings, device)
    camera, image_path = load_camera(data_dir, settings, selection)
    transform = CoordinateTransform(*transform_params, device)
    background = get_background_color(SimpleNamespace(**({'white_background': False} | settings)),
                                      device)
    pipe = SimpleNamespace(debug=False, convert_SHs_python=False, compute_cov3D_python=False)
    circulation = None
    if args.circulation is not None:
        circulation = torch.from_numpy(np.load(args.circulation, allow_pickle=False))
    initial = state_from_gaussians(gaussians, transform, lengths, vortex_sigma=grid.h,
                                   density_sigma=grid.h, rho_scale=args.rho_scale,
                                   circulation=circulation, grid_origin=origin)
    in_domain = int(grid.inside(initial.x).sum())
    if not in_domain or not all(torch.isfinite(value).all()
                                for value in (initial.x, initial.gamma, initial.mass)):
        parser.error('The anchor needs in-domain Gaussians and finite positions, circulation, and mass')

    flow = VortexFlow(grid, args.boundary, beta_init=args.beta, device=device)
    history, status, predicted, final_loss = fit_camera(
        flow, initial, dt, gaussians, camera, pipe, background, transform, lengths,
        origin, args.iters, args.lr,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save_rgb(predicted, args.out / 'rendered.png')
    save_rgb(camera.original_image[:3], args.out / 'observed.png')
    report = {
        'status': status, 'checkpoint': str(checkpoint), 'anchor_frame': args.frame,
        'target_frame': args.frame + 1, 'target_camera_path': image_path,
        'split': args.split, 'camera_index': args.camera_index,
        'grid': shape, 'boundary': args.boundary, 'dt': dt, 'rho_scale': args.rho_scale,
        'initial_circulation': str(args.circulation) if args.circulation else 'zero',
        'particles': initial.n, 'in_domain_particles': in_domain,
        'history': history, 'final_beta': flow.beta.item(), 'final_image_l1': final_loss,
    }
    (args.out / 'fit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'{status}: image L1 {history[0]["image_l1"]:.6g} → {final_loss:.6g}, beta={flow.beta.item():.6g}')
    print(f'Wrote fit.json, rendered.png, and observed.png to {args.out}')


if __name__ == '__main__':
    main()
