import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')
from PIL import Image  # noqa: E402

from analysis.heldout_view_figure import heldout_figure, stage1_render, to_8bit  # noqa: E402


def write_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8)).save(path)


def test_stage1_render_reads_the_matching_file(tmp_path):
    folder = tmp_path / 'full_reconstruction_evaluation' / 'images' / 'test'
    a = np.zeros((4, 3, 3)); a[0, 0] = 1.0
    b = np.full((4, 3, 3), 0.5)
    write_png(folder / 'cam_007_frame_010_render.png', a)
    write_png(folder / 'cam_008_frame_010_render.png', b)
    out = stage1_render(tmp_path, 'test', 10, 7)
    assert out.shape == (4, 3, 3)
    np.testing.assert_allclose(out, a)
    with pytest.raises(FileNotFoundError):
        stage1_render(tmp_path, 'test', 11, 7)


def test_to_8bit_matches_a_saved_png(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.2, 1.2, (5, 6, 3))
    write_png(tmp_path / 'x.png', x)
    saved = np.asarray(Image.open(tmp_path / 'x.png'), dtype=np.float64) / 255.0
    np.testing.assert_allclose(to_8bit(x), saved, atol=1e-12)


def test_heldout_figure_writes_a_png(tmp_path):
    rng = np.random.default_rng(1)
    obs = rng.uniform(0, 1, (8, 5, 3))
    rows = [(t, obs, np.clip(obs + 0.05, 0, 1), np.clip(obs - 0.1, 0, 1)) for t in (1, 10)]
    out = tmp_path / 'figs' / 'f.png'
    heldout_figure(rows, out, 'test')
    assert out.is_file() and out.stat().st_size > 0


def test_heldout_figure_without_title(tmp_path):
    import matplotlib.image as mpimg
    obs = np.random.default_rng(2).uniform(0, 1, (8, 5, 3))
    rows = [(t, obs, np.clip(obs + 0.05, 0, 1), np.clip(obs - 0.1, 0, 1)) for t in (1, 10)]
    heldout_figure(rows, tmp_path / 't.png', 'line one\nline two')
    heldout_figure(rows, tmp_path / 'n.png', None)
    assert mpimg.imread(tmp_path / 'n.png').shape[0] < mpimg.imread(tmp_path / 't.png').shape[0]
