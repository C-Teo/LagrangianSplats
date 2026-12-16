"""Sparse-view scenes (analysis/sparse_views.py), the 2-view ScalarReal configs, the camera extent
override and the Stage 2 run script's data-folder checks."""
import json
import runpy
import subprocess
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.sparse_views import camera_centres, cameras_extent, make_sparse_scene

ROOT = Path(__file__).resolve().parents[1]
CENTRES = {'cam_00': [-0.77, 0.01, 0.32], 'cam_02': [0.28, 0.01, 0.99],
           'cam_03': [0.9, 0.03, 0.83], 'cam_04': [1.3, 0.02, 0.5]}


def pose(centre, angle):
    c, s = np.cos(angle), np.sin(angle)
    m = np.eye(4)
    m[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    m[:3, 3] = centre
    return m.tolist()


def scene(root: Path, frames=3) -> Path:
    src = root / 'src'
    entries = []
    for i, (cam, centre) in enumerate(CENTRES.items()):
        (src / 'train' / cam).mkdir(parents=True)
        for t in range(frames):
            (src / 'train' / cam / f'frame_{t:04d}.png').write_bytes(b'png')
            entries.append({'file_path': f'./train/{cam}/frame_{t:04d}', 'time': t,
                            'transform_matrix': pose(centre, 0.3 * i)})
    (src / 'test' / 'cam_01').mkdir(parents=True)
    (src / 'transforms_train.json').write_text(json.dumps(
        {'camera_angle_x': 0.4, 'coordinate_system': 'colmap', 'voxel_scale': [1, 1, 1],
         'voxel_matrix': np.eye(4).tolist(), 'frames': entries}))
    (src / 'transforms_test.json').write_text(json.dumps({'frames': []}))
    (src / 'info.json').write_text(json.dumps({'train_videos': [{'frame_num': frames}]}))
    return src


def test_sparse_scene_keeps_only_the_chosen_cameras(tmp_path):
    src = scene(tmp_path)
    dest = tmp_path / 'data' / 'sparse'
    record = make_sparse_scene(src, dest, ['cam_00', 'cam_02'])
    kept = json.loads((dest / 'transforms_train.json').read_text())
    full = json.loads((src / 'transforms_train.json').read_text())
    assert {k: v for k, v in kept.items() if k != 'frames'} == {k: v for k, v in full.items() if k != 'frames'}
    assert [f['file_path'].split('/')[2] for f in kept['frames']] == ['cam_00'] * 3 + ['cam_02'] * 3
    assert sorted(p.name for p in (dest / 'train').iterdir()) == ['cam_00', 'cam_02']
    for name in ('train/cam_00', 'train/cam_02', 'test', 'info.json', 'transforms_test.json'):
        assert (dest / name).is_symlink() and not Path((dest / name).readlink()).is_absolute()
    assert (dest / 'train' / 'cam_02' / 'frame_0001.png').read_bytes() == b'png'
    assert record['dropped'] == ['cam_03', 'cam_04'] and record['frames_per_camera'] == 3
    assert json.loads((dest / 'sparse_views.json').read_text()) == record
    assert record['cameras_extent_sparse'] < record['cameras_extent_full']


def test_sparse_scene_refuses_bad_requests(tmp_path):
    src = scene(tmp_path)
    with pytest.raises(ValueError, match='not training cameras'):
        make_sparse_scene(src, tmp_path / 'a', ['cam_00', 'cam_01'])     # cam_01 is the test camera
    with pytest.raises(ValueError, match='distinct'):
        make_sparse_scene(src, tmp_path / 'b', ['cam_00', 'cam_00'])
    (tmp_path / 'c').mkdir()
    with pytest.raises(FileExistsError):
        make_sparse_scene(src, tmp_path / 'c', ['cam_00', 'cam_02'])
    assert not (tmp_path / 'a').exists() and not (tmp_path / 'b').exists()


def test_extent_matches_the_stage1_reader():
    """The reader's colmap branch (scene/dataset_readers.py) builds R, T, and getNerfppNorm takes
    the radius from them; ours must give the same number from the matrices alone."""
    from scene.dataset_readers import getNerfppNorm
    frames = [{'file_path': f'./train/{cam}/frame_0000', 'transform_matrix': pose(c, 0.4 * i)}
              for i, (cam, c) in enumerate(CENTRES.items())]
    infos = []
    for f in frames:
        c2w = np.array(f['transform_matrix'])
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        infos.append(SimpleNamespace(R=w2c[:3, :3].T, T=w2c[:3, 3]))
    ours = cameras_extent(camera_centres({'frames': frames}).values())
    assert ours == pytest.approx(getNerfppNorm(infos)['radius'], rel=1e-6)    # the reader works in float32


@pytest.mark.parametrize('pair', ['c00c02', 'c03c04'])
def test_two_view_configs(pair):
    base = runpy.run_path(str(ROOT / 'configs/scenes/scalarreal_stage1.py'))
    cfg = runpy.run_path(str(ROOT / f'configs/scenes/scalarreal_2v_{pair}_stage1.py'))
    assert cfg['datadir'] == f'data/smoke/scalarreal_2v_{pair}'
    assert cfg['ModelParams']['source_path'] == cfg['datadir']
    assert cfg['OptimizationParams']['use_test_in_training'] is False
    # Everything else as the 4-view Stage 1 config.
    for key in set(base) - {'datadir', 'expname', 'ModelParams', 'OptimizationParams'}:
        if not key.startswith('__') and not callable(base[key]) and not hasattr(base[key], '__file__'):
            assert cfg[key] == base[key], key
    assert {k: v for k, v in cfg['ModelParams'].items() if k not in ('source_path', 'cameras_extent')} == \
        {k: v for k, v in base['ModelParams'].items() if k != 'source_path'}
    full = ROOT / 'data/smoke/scalarreal/transforms_train.json'
    if not full.exists():
        pytest.skip('ScalarReal data not downloaded')
    centres = camera_centres(json.loads(full.read_text()))
    assert sorted(centres) == ['cam_00', 'cam_02', 'cam_03', 'cam_04']
    assert cfg['ModelParams']['cameras_extent'] == pytest.approx(cameras_extent(centres.values()), rel=1e-12)


def test_extent_override_reaches_the_dataset_params():
    from arguments import ModelParams
    lp = ModelParams(ArgumentParser())
    assert lp.cameras_extent == 0.0                       # default: keep the cameras' own extent
    args = Namespace(**{k.lstrip('_'): v for k, v in vars(lp).items()})
    args.cameras_extent = 1.37
    assert lp.extract(args).cameras_extent == 1.37


@pytest.mark.skipif(not (ROOT / '.venv').exists(), reason='needs the project environment')
def test_run_script_data_folder_checks(tmp_path):
    import shutil
    if shutil.which('uv', path='/usr/bin:/bin') is None and not (Path.home() / '.local/bin/uv').exists():
        pytest.skip('uv not found')
    env_path = f"{Path.home() / '.local/bin'}:/usr/bin:/bin"

    def go(datadir, data_dir_env=None):
        run = tmp_path / 'run'
        run.mkdir(exist_ok=True)
        (run / 'args.json').write_text(json.dumps({'datadir': datadir, 'use_test_in_training': False}))
        env = {'PATH': env_path, 'HOME': str(Path.home()), 'ARMS': 'none'}
        if data_dir_env is not None:
            env['DATA_DIR'] = data_dir_env
        return subprocess.run(['bash', 'scripts/run_scalarreal_stage2.sh', str(run), 't', '0.005', '0.045'],
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)

    # ARMS=none: every check passes, then the unknown arm stops it before any training.
    for ok in ('data/smoke/scalarreal', 'data/smoke/scalarreal_2v_c00c02'):
        r = go(ok)
        assert r.returncode == 2 and 'unknown arm: none' in r.stderr, r.stderr
    r = go('data/smoke/scalarsyn')
    assert r.returncode == 2 and 'is not a ScalarReal run' in r.stderr
    r = go('data/smoke/scalarreal', data_dir_env='data/smoke/scalarsyn')
    assert r.returncode == 2 and 'DATA_DIR must be' in r.stderr
    r = go('data/smoke/scalarreal', data_dir_env='data/smoke/scalarreal_2v_c99c98')     # not built
    assert r.returncode == 2 and 'DATA_DIR must be' in r.stderr
