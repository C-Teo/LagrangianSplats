"""Delete intermediate training snapshots from a finished run to save disk space.

A full ScalarSyn run writes ~12 GB, mostly Gaussian snapshots saved every 100 epochs in
each sliding window. After training, visualization and evaluation (main.py) only read:

  frame_gaussians/frame_XXX_gaussian.pth             final Gaussians per frame   (kept)
  frame_velocities/frame_XXX_velocity.pth            final velocity per frame    (kept)
  window_*/ckpt/velrbf_frame_XXX_ckpt_N.pth          fallback velocity           (newest N kept)
  window_*/inflow_gaussians_epoch_N.pth              inflow Gaussians            (newest N kept)

Deleted:
  window_*/chkpnt_coarse_N.pth and window_*/point_cloud/   per-window Gaussian snapshots;
      the final Gaussians of every frame are already in frame_gaussians/
  older window_*/inflow_gaussians_epoch_N.pth and window_*/ckpt/velrbf_..._N.pth

Kept as well: window_0_*/gaussian_frame0/ (the frame-0 fit, reusable as a warm start),
metrics, args.json, momentum_prior.json, images, videos, TensorBoard logs.

Usage (dry run by default):
    .venv/bin/python -I scripts/prune_run.py log/stage1/<mode>_lam<l>/seed<k>_<time>
    .venv/bin/python -I scripts/prune_run.py <run dir> --apply

Refuses runs outside log/, runs without args.json, and runs whose full evaluation
(full_reconstruction_evaluation/metrics.txt) is missing, unless --allow-incomplete.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG_ROOT = (REPO / 'log').resolve()

CHKPNT = re.compile(r'chkpnt_coarse_(\d+)\.pth')
INFLOW = re.compile(r'inflow_gaussians_epoch_(\d+)\.pth')
VELRBF = re.compile(r'velrbf_frame_(\d+)_ckpt_(\d+)\.pth')


def size(path: Path) -> int:
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink())


def keep_newest(files, key):
    """Return all but the newest file in each group (group, number) = key(match)."""
    groups = {}
    for f, m in files:
        g, n = key(m)
        groups.setdefault(g, []).append((n, f))
    doomed = []
    for items in groups.values():
        items.sort()
        doomed += [f for _, f in items[:-1]]
    return doomed


def plan(run: Path):
    doomed = []
    for window in sorted(run.glob('window_*_*')):
        if not window.is_dir() or window.is_symlink():
            continue
        # per-window Gaussian snapshots (not gaussian_frame0/, which is kept)
        doomed += [p for p in window.iterdir() if p.is_file() and CHKPNT.fullmatch(p.name)]
        pc = window / 'point_cloud'
        if pc.is_dir() and not pc.is_symlink():
            doomed.append(pc)
        inflow = [(p, INFLOW.fullmatch(p.name)) for p in window.iterdir() if p.is_file()]
        doomed += keep_newest([(p, m) for p, m in inflow if m], lambda m: (None, int(m.group(1))))
        ckpt = window / 'ckpt'
        if ckpt.is_dir():
            vel = [(p, VELRBF.fullmatch(p.name)) for p in ckpt.iterdir() if p.is_file()]
            doomed += keep_newest([(p, m) for p, m in vel if m], lambda m: (m.group(1), int(m.group(2))))
    return doomed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--apply', action='store_true', help='actually delete (default: dry run)')
    ap.add_argument('--allow-incomplete', action='store_true', help='prune even without full evaluation metrics')
    a = ap.parse_args()

    run = a.run.resolve()
    if not run.is_dir() or run.is_symlink():
        sys.exit(f'not a directory: {a.run}')
    if LOG_ROOT not in run.parents:
        sys.exit(f'refusing to prune outside {LOG_ROOT}: {run}')
    if not (run / 'args.json').is_file():
        sys.exit(f'refusing: {run} has no args.json, so it does not look like a training run')
    if not (run / 'full_reconstruction_evaluation' / 'metrics.txt').is_file() and not a.allow_incomplete:
        sys.exit(f'refusing: {run} has no full evaluation metrics (unfinished or failed run); '
                 'pass --allow-incomplete to prune anyway')

    doomed = plan(run)
    before = size(run)
    freed = sum(size(p) for p in doomed)
    verb = 'Deleting' if a.apply else 'Would delete'
    print(f'{verb} {len(doomed)} items, {freed / 2**30:.2f} GiB of {before / 2**30:.2f} GiB in {run}')
    for p in doomed:
        if not a.apply:
            continue
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
    if a.apply:
        print(f'Run now uses {size(run) / 2**30:.2f} GiB')


if __name__ == '__main__':
    main()
