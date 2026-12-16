"""Build a sparse-view copy of a scene: the same data with fewer training cameras.

The copy links to the source images rather than copying them. It holds:
  transforms_train.json   the source file with only the kept cameras' frames (other keys unchanged)
  train/<camera>          links to the source's training camera folders, kept cameras only
  transforms_test.json, test, info.json   links to the source's (the held-out camera is unchanged)
  sparse_views.json       source, kept cameras and the camera extents (below)

Stage 1 scales its position learning rate and its densify/prune thresholds by the training cameras'
extent (scene/dataset_readers.py getNerfppNorm: 1.1 x the largest distance of a camera centre from
their mean). Fewer cameras shrink it (ScalarReal: 1.37 with 4 views, 0.68 for cam_00 + cam_02,
0.29 for cam_03 + cam_04), so a sparse-view run would also change Stage 1's optimisation. The
configs pin it to the full set's value through ModelParams' cameras_extent; this script reports
both values.

    uv run --no-sync python -m analysis.sparse_views data/smoke/scalarreal data/smoke/scalarreal_2v_c00c02 \
        --cameras cam_00 cam_02
"""
import json
import os
import re
from pathlib import Path

import numpy as np

CAMERA = re.compile(r'^cam_\d+$')


def frame_camera(frame: dict) -> str:
    """Camera folder of a transforms frame ('./train/cam_00/frame_0000' -> 'cam_00')."""
    parts = Path(frame['file_path']).parts
    if len(parts) < 2 or not CAMERA.match(parts[-2]):
        raise ValueError(f"cannot read a camera name from {frame['file_path']!r}")
    return parts[-2]


def camera_centres(transforms: dict) -> dict:
    """Centre of each camera. Both conventions the reader accepts store camera-to-world matrices
    (the colmap branch only flips rotation columns), so the centre is the translation column."""
    centres = {}
    for frame in transforms['frames']:
        centre = np.asarray(frame['transform_matrix'], dtype=float)[:3, 3]
        name = frame_camera(frame)
        if name in centres and not np.allclose(centres[name], centre, atol=1e-6):
            raise ValueError(f'{name} moves between frames; a fixed extent does not apply')
        centres.setdefault(name, centre)
    return centres


def cameras_extent(centres) -> float:
    """getNerfppNorm's radius: 1.1 x the largest distance from the mean camera centre."""
    points = np.stack(list(centres))
    return float(1.1 * np.linalg.norm(points - points.mean(0), axis=1).max())


def link(target: Path, at: Path) -> None:
    at.symlink_to(os.path.relpath(target, at.parent))


def make_sparse_scene(source: Path, dest: Path, cameras) -> dict:
    """Write the sparse copy of `source` at `dest` (which must not exist). Returns the record
    written to dest/sparse_views.json."""
    source, dest = Path(source), Path(dest)
    cameras = list(cameras)
    if len(set(cameras)) != len(cameras) or not cameras:
        raise ValueError(f'need distinct cameras, got {cameras}')
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f'{dest} already exists')
    if dest.resolve() == source.resolve():
        raise ValueError('destination is the source')
    transforms = json.loads((source / 'transforms_train.json').read_text())
    centres = camera_centres(transforms)
    unknown = [c for c in cameras if c not in centres]
    if unknown:
        raise ValueError(f'not training cameras of {source}: {unknown} (have {sorted(centres)})')
    for name in ('transforms_test.json', 'info.json', 'test'):
        if not (source / name).exists():
            raise FileNotFoundError(source / name)
    if (source / 'fused.ply').exists():
        raise ValueError(f'{source} has a fused.ply built from all cameras; not handled')

    kept = dict(transforms, frames=[f for f in transforms['frames'] if frame_camera(f) in cameras])
    record = {'source': str(source), 'cameras': cameras,
              'dropped': sorted(c for c in centres if c not in cameras),
              'frames_per_camera': len(kept['frames']) // len(cameras),
              'cameras_extent_full': cameras_extent(centres.values()),
              'cameras_extent_sparse': cameras_extent([centres[c] for c in cameras])}
    dest.mkdir(parents=True)
    (dest / 'transforms_train.json').write_text(json.dumps(kept, indent=4) + '\n')
    (dest / 'train').mkdir()
    for camera in cameras:
        link(source / 'train' / camera, dest / 'train' / camera)
    for name in ('transforms_test.json', 'info.json', 'test'):
        link(source / name, dest / name)
    (dest / 'sparse_views.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('source', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--cameras', nargs='+', required=True, help='training cameras to keep, e.g. cam_00 cam_02')
    args = p.parse_args()
    record = make_sparse_scene(args.source, args.dest, args.cameras)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
