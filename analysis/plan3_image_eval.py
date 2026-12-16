"""Plan 3 image evaluation: score Stage 2 whole-sequence fits with evaluate.py's image metrics.

velocity_evaluation/evaluate.py (evaluate_full_reconstruction) advects Stage 1's frame-0
Gaussians through every frame with its learned velocities, renders each camera and scores it with
utils.image_utils.psnr, utils.loss_utils.ssim and LPIPS (VGG and Alex, v0.1) on the raw render
against cam.original_image; the per-camera scores are in full_reconstruction_evaluation/metrics.txt.

This script does the same for a Stage 2 --chain fit:
  1. replays the fitted rollout (vortex_gaussians.chain.replay_chain) from what the fit saved:
     initial_flow.pt, correction_XXX.pt, velocity_correction_XXX.pt, each window's beta and
     (with an inflow source) jet strength in fit.json, and (with a time-varying appearance)
     appearance_drift.pt, and checks the
     replayed velocity against the saved velocity_grids.pt;
  2. renders every train and test camera of each frame with Stage 2's particles (and appearance) and scores it with
     the same metric calls as evaluate.py (no clamping, same LPIPS models);
  3. matches each camera to the one Stage 1 scored by comparing the target image with Stage 1's
     saved images/<split>/cam_XXX_frame_YYY_gt.png, and pairs the scores.

Caveat: the ScalarSyn scene config sets use_test_in_training=True, and the first Stage 1 baselines
were trained that way, so Stage 1 fitted its test view too. Stage 2 fits only the train split, but
starts from Stage 1's Gaussians and appearance. Each baseline's setting is read from its args.json
(stage1_saw_test_view) and reported per fit: only with a baseline trained with
use_test_in_training=False is the test view held out for both stages.

    uv run --no-sync python -m analysis.plan3_image_eval results/stage2_chain_s0 ... \
        [--out results/plan3_image_eval.json]
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

METRICS = ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex')
_CAMERA = re.compile(r'Camera (\d+): Frame (\d+), PSNR=([-0-9.eE+naif]+) dB, SSIM=([-0-9.eE+naif]+), '
                     r'LPIPS-VGG=([-0-9.eE+naif]+), LPIPS-Alex=([-0-9.eE+naif]+)')


def parse_full_reconstruction(path):
    """Per-camera scores of evaluate_full_reconstruction's metrics.txt:
    {'train': {(camera, frame): {...}}, 'test': {...}}."""
    out, split = {'train': {}, 'test': {}}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith('Train View Metrics'):
            split = 'train'
        elif line.startswith('Test View Metrics'):
            split = 'test'
        m = _CAMERA.search(line)
        if m and split:
            cam, frame = int(m.group(1)), int(m.group(2))
            out[split][(cam, frame)] = dict(zip(METRICS, map(float, m.groups()[2:])))
    return out


def image_metrics(render, gt, lpips_vgg, lpips_alex):
    """evaluate.py's per-camera metrics: render [3, H, W] (raw) against gt [3, H, W]."""
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    r, g = render.unsqueeze(0), gt.unsqueeze(0)
    s = ssim(r, g)
    return {'psnr': psnr(r, g).item(), 'ssim': s.item() if isinstance(s, torch.Tensor) else float(s),
            'lpips_vgg': lpips_vgg(r, g).squeeze().item(), 'lpips_alex': lpips_alex(r, g).squeeze().item()}


def match_camera(gt, candidates, tol=1.0 / 255 + 1e-6):
    """The Stage 1 camera whose saved 8-bit target equals gt [3, H, W] in [0, 1].

    candidates: {camera: uint8 array [H, W, >=3]}. evaluate.py saves (clamp(gt) * 255) cast to
    uint8, so the same image differs by less than 1/255. Returns the camera or None."""
    target = gt.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    hits = [cam for cam, png in candidates.items()
            if png.shape[:2] == target.shape[:2] and np.abs(png[..., :3] / 255.0 - target).max() <= tol]
    return hits[0] if len(hits) == 1 else None


def stage1_targets(run, split, frame):
    """{camera: uint8 target image} that Stage 1's evaluation saved for `frame`."""
    import imageio.v2 as imageio
    folder = Path(run) / 'full_reconstruction_evaluation' / 'images' / split
    out = {}
    for p in sorted(folder.glob(f'cam_*_frame_{frame:03d}_gt.png')):
        out[int(p.name.split('_')[1])] = imageio.imread(p)
    return out


def stage1_saw_test_view(run) -> bool:
    """Whether a Stage 1 run trained on its test cameras (use_test_in_training in args.json;
    absent means the base config's default, False)."""
    path = Path(run) / 'args.json'
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found: cannot tell whether Stage 1 saw its test view')
    value = json.loads(path.read_text()).get('use_test_in_training', False)
    if not isinstance(value, bool):
        raise ValueError(f'{path}: use_test_in_training is {value!r}, expected true or false')
    return value


def held_out_note(saw: list[bool]) -> str:
    """How to read the test-view rows, given whether each fit's Stage 1 baseline saw its test view."""
    if saw and all(saw):
        return ('Test view: held out for Stage 2 only (its Stage 1 baseline was trained with '
                'use_test_in_training=True, and Stage 2 starts from that baseline).')
    if saw and not any(saw):
        return ('Test view: held out for both stages (every Stage 1 baseline was trained with '
                'use_test_in_training=False).')
    return ('Test view: see the "S1 saw test" column; it is held out for both stages only where that '
            'column reads no.')


def summarise(rows):
    out = {}
    for k in METRICS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
    out['cameras'] = len(rows)
    return out


def load_flow(path, grid, device):
    """An InitialFlow holding a saved {'u', 'factor'} (as run_chain_outputs writes it)."""
    from vortex_gaussians.initial_flow import InitialFlow
    saved = torch.load(path, map_location=device, weights_only=True)
    flow = InitialFlow(grid, int(saved['factor']), device=device, trainable=False)
    with torch.no_grad():
        flow.u.copy_(saved['u'].to(flow.u))
    return flow


def replay_fit(fit, device):
    """Rebuild a --chain fit's rollout. Returns (setup, full, replay, check, appearance), where
    appearance is what the fit rendered with: full.appearance, or the saved AppearanceDrift."""
    from vortex_gaussians.chain import replay_chain, use_correction
    from vortex_gaussians.correction import LatticeDFRBF
    from vortex_gaussians.model import VortexFlow
    from vortex_gaussians.train_vortex import image_observer, load_scalarsyn

    info = json.loads((fit / 'fit.json').read_text())
    if not info.get('chain'):
        raise SystemExit(f'{fit} is not a --chain fit')
    if info.get('forcing', 'splat') != 'splat':
        raise SystemExit(f'{fit}: only splat forcing can be replayed')
    if info.get('nu_init') or info.get('fit_nu'):
        raise SystemExit(f'{fit}: fits with viscosity cannot be replayed yet')
    if info.get('chain_error'):
        raise SystemExit(f'{fit}: the chain stopped early ({info["chain_error"]})')
    baseline = Path(info['baseline'])
    cfg = json.loads((baseline / 'args.json').read_text())
    grid_scale = round(int(cfg['Nx']) / int(info['grid'][0]))
    setup = load_scalarsyn(baseline, info.get('data_dir'), int(info['start']), int(info['frames']), grid_scale=grid_scale,
                           rho_scale=info['rho_scale'], split=info.get('split', 'train'),
                           inflow=bool(info.get('inflow_births')), fill_inflow=bool(info.get('filled_inflow_births')))
    if list(setup.grid.shape) != list(info['grid']):
        raise SystemExit(f'{fit}: grid {setup.grid.shape} does not match the fit ({info["grid"]})')
    full = setup.window
    flow = VortexFlow(setup.grid, info['boundary'], beta_init=0.0, device=setup.device,
                      volume_max=info.get('volume_max'), torque_inside_only=info.get('torque_inside_only', False),
                      stretch_rate_max=info.get('stretch_rate_max'), gamma_clip=info.get('gamma_clip'))
    if info.get('inflow_jet'):                  # strength is set per window by replay_chain
        from vortex_gaussians.inflow_source import InflowJet
        flow.inflow_source = InflowJet.from_config(info['inflow_jet'], setup.grid, device=setup.device)
    first = load_flow(fit / 'initial_flow.pt', setup.grid, setup.device) if (fit / 'initial_flow.pt').exists() else None
    corrections = {int(p.stem.split('_')[1]): load_flow(p, setup.grid, setup.device)
                   for p in sorted(fit.glob('correction_*.pt'))}
    if info.get('band'):                        # invisible vortex particles (vortex_gaussians/band.py)
        from vortex_gaussians.band import BandCirculation, add_band
        band = torch.load(fit / 'band.pt', map_location='cpu', weights_only=True)
        full, span = add_band(full, band['positions'].to(setup.device), float(band['s2']))
        if list(span) != [int(i) for i in band['span']]:
            raise SystemExit(f'{fit}: band indices {span} do not match the fit ({band["span"]})')
        volume = band['volume'].to(setup.device)
        if first is None:
            raise SystemExit(f'{fit}: a band fit needs its initial_flow.pt')
        first = BandCirculation(first, span, volume)
        corrections = {t: BandCirculation(c, span, volume) for t, c in corrections.items()}
    vcorr_paths = sorted(fit.glob('velocity_correction_*.pt'))
    vcorr = {int(p.stem.rsplit('_', 1)[1]): LatticeDFRBF.from_state(
        torch.load(p, map_location='cpu', weights_only=True), setup.grid, device=setup.device)
        for p in vcorr_paths} if vcorr_paths else None
    if info.get('velocity_correction') and not vcorr:
        raise SystemExit(f'{fit}: fitted with a correction field but no velocity_correction_*.pt saved')
    appearance = full.appearance
    if info.get('appearance_drift'):
        from vortex_gaussians.appearance_drift import AppearanceDrift
        path = fit / 'appearance_drift.pt'
        if not path.exists():
            raise SystemExit(f'{fit}: fitted with an appearance drift but no appearance_drift.pt saved')
        appearance = AppearanceDrift.from_state(torch.load(path, map_location='cpu', weights_only=True),
                                                full.appearance)
        if [tuple(sg) for sg in appearance.segments] != [(int(w['start']), int(w['start']) + int(w['frames']))
                                                         for w in info['windows']]:
            raise SystemExit(f'{fit}: the saved drift segments do not match the windows')
    observe = image_observer(setup.cameras, appearance, setup.render, setup.to_world)
    replay = replay_chain(flow, full, setup.dt, observe, info['windows'], first_initial=first,
                          corrections=corrections, velocity_corrections=vcorr,
                          substeps=info['substeps'], max_cfl=info.get('max_cfl'),
                          max_substeps=info.get('max_substeps', 64), integrator=info.get('integrator', 'midpoint'))
    saved = torch.load(fit / 'velocity_grids.pt', map_location='cpu', weights_only=True)
    with torch.no_grad():
        per_frame = {}
        for t, v in sorted(saved['velocity'].items()):
            with use_correction(flow, replay['velocity_corrections'].get(int(t), flow.correction)):
                v2 = flow.fields(replay['states'][int(t)])['v'].cpu()     # beta does not enter the solve
            per_frame[int(t)] = float((v2 - v).abs().max() / v.abs().max().clamp_min(1e-12))
    return setup, full, replay, {'max_relative_velocity_difference': max(per_frame.values()),
                                 'per_frame': per_frame, 'frames': len(per_frame)}, appearance


def main():
    import argparse

    from utils.security import harden_runtime
    harden_runtime()

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('fits', type=Path, nargs='+', help='Stage 2 --chain output dirs')
    p.add_argument('--tolerance', type=float, default=0.05,
                   help='largest relative difference allowed between replayed and saved velocity '
                        '(GPU noise grows to ~1e-3 over 28 frames; a wrong flow or beta is far larger)')
    p.add_argument('--out', type=Path, default=Path('results/plan3_image_eval.json'))
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error('The camera renderer requires CUDA')

    from lpipsPyTorch.modules.lpips import LPIPS
    from vortex_gaussians.train_vortex import appearance_at
    lpips_vgg = LPIPS(net_type='vgg', version='0.1').cuda().eval()
    lpips_alex = LPIPS(net_type='alex', version='0.1').cuda().eval()

    results = []
    for fit in args.fits:
        info = json.loads((fit / 'fit.json').read_text())
        baseline = Path(info['baseline'])
        setup, full, replay, check, appearance = replay_fit(fit, 'cuda')
        print(f"{fit.name}: replay vs saved velocity, max relative difference {check['max_relative_velocity_difference']:.2e}")
        print('  per frame: ' + ' '.join(f"{t}:{d:.1e}" for t, d in check['per_frame'].items()))
        if not check['max_relative_velocity_difference'] <= args.tolerance:
            raise SystemExit(f'{fit}: the replay does not reproduce the saved rollout')
        stage1 = parse_full_reconstruction(baseline / 'full_reconstruction_evaluation' / 'metrics.txt')
        saw_test = stage1_saw_test_view(baseline)
        frames = sorted(replay['states'])
        rows = {'train': [], 'test': []}
        unmatched = {'train': 0, 'test': 0}
        for split in ('train', 'test'):
            cams = setup.cameras if split == info.get('split', 'train') else setup.load_cameras(frames, split)
            for t in frames:
                targets = stage1_targets(baseline, split, t)
                x = replay['states'][t].x
                for cam in cams.get(t) or []:
                    gt = cam.original_image[:3].cuda()
                    with torch.no_grad():
                        image = setup.render(cam, appearance_at(appearance, t).view(setup.to_world(x)))
                        s2 = image_metrics(image, gt, lpips_vgg, lpips_alex)
                    match = match_camera(gt, targets)
                    s1 = stage1[split].get((match, t)) if match is not None else None
                    if s1 is None:
                        unmatched[split] += 1
                    rows[split].append({'frame': t, 'stage1_camera': match, 'stage2': s2, 'stage1': s1})
                print(f"{fit.name} {split} frame {t}: PSNR " + ', '.join(
                    f"{r['stage2']['psnr']:.2f}" + (f" (S1 {r['stage1']['psnr']:.2f})" if r['stage1'] else '')
                    for r in rows[split] if r['frame'] == t))
        windows = [(int(w['start']), int(w['frames'])) for w in info['windows']]

        def means(split, lo=None, hi=None):
            sel = [r for r in rows[split] if r['stage1'] and (lo is None or lo <= r['frame'] <= hi)]
            return {'stage2': summarise([r['stage2'] for r in sel]), 'stage1': summarise([r['stage1'] for r in sel])}

        results.append({
            'fit': str(fit), 'baseline': str(baseline), 'stage1_saw_test_view': saw_test,
            'replay': check, 'unmatched': unmatched,
            'frames': [frames[0], frames[-1]],
            'mean': {s: means(s) for s in rows},
            'windows': {s: [{'frames': [a + 1, a + n], **means(s, a + 1, a + n)} for a, n in windows] for s in rows},
            'per_camera': rows,
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'fits': results}, indent=2) + '\n')

    fmt = lambda v, d=2: '–' if v is None else f'{v:.{d}f}'
    quad = lambda m: f"{fmt(m['psnr'])} / {fmt(m['ssim'], 4)} / {fmt(m['lpips_vgg'], 4)} / {fmt(m['lpips_alex'], 4)}"
    lines = ['# Plan 3 image evaluation', '',
             'evaluate.py metrics (PSNR / SSIM / LPIPS-VGG / LPIPS-Alex) on the cameras both methods were '
             'scored on, matched by target image. Train views: fitted by both. '
             + held_out_note([e['stage1_saw_test_view'] for e in results]), '',
             '| fit | split | cameras | Stage 2 | Stage 1 | S1 saw test | replay max rel. diff | unmatched |',
             '|' + '---|' * 8]
    for e in results:
        for s in ('train', 'test'):
            m = e['mean'][s]
            lines.append(f"| {Path(e['fit']).name} | {s} | {m['stage2']['cameras']} | {quad(m['stage2'])} | "
                         f"{quad(m['stage1'])} | {'yes' if e['stage1_saw_test_view'] else 'no'} | "
                         f"{e['replay']['max_relative_velocity_difference']:.1e} | {e['unmatched'][s]} |")
    lines += ['', '## Per window (PSNR / SSIM / LPIPS-VGG / LPIPS-Alex)', '',
              '| fit | split | frames | Stage 2 | Stage 1 |', '|---|---|---|---|---|']
    for e in results:
        for s in ('train', 'test'):
            for w in e['windows'][s]:
                lines.append(f"| {Path(e['fit']).name} | {s} | {w['frames'][0]}–{w['frames'][1]} | "
                             f"{quad(w['stage2'])} | {quad(w['stage1'])} |")
    md = args.out.with_suffix('.md')
    md.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Wrote {args.out} and {md}')


if __name__ == '__main__':
    main()
