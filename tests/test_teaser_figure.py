import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')

from analysis.teaser_figure import crop, crop_box, teaser_figure  # noqa: E402


def plume(h=40, w=24, top=10, bottom=30, left=8, right=16, value=0.6):
    img = np.zeros((h, w, 3))
    img[top:bottom, left:right] = value
    return img


def test_crop_box_bounds_every_image_with_margin():
    a, b = plume(top=10, bottom=20), plume(top=15, bottom=30, left=4, right=10)
    assert crop_box([a, b], margin=2) == (8, 32, 2, 18)
    assert crop(a, crop_box([a, b], margin=2)).shape == (24, 16, 3)


def test_crop_box_of_a_dark_image_is_the_whole_image():
    assert crop_box([np.zeros((5, 7, 3))]) == (0, 5, 0, 7)


def test_crop_box_clips_at_the_border():
    assert crop_box([plume(top=0, bottom=40, left=0, right=24)], margin=6) == (0, 40, 0, 24)


def test_teaser_figure_writes_pdf_and_png(tmp_path):
    rng = np.random.default_rng(0)
    inputs = [plume(value=v) for v in (0.3, 0.5, 0.7, 0.9)]
    columns = [(t, plume(), np.clip(plume() + rng.normal(0, 0.05, plume().shape), 0, 1),
                np.clip(plume() + rng.normal(0, 0.02, plume().shape), 0, 1)) for t in (16, 22, 28)]
    out = tmp_path / 'figs' / 'teaser.pdf'
    teaser_figure(inputs, columns, out, fit_end=10)
    assert out.stat().st_size > 0 and out.with_suffix('.png').stat().st_size > 0


def test_teaser_scores_full_images_before_cropping(tmp_path):
    obs = plume()
    worse = obs.copy(); worse[0, 0] = 1.0           # error outside the smoke, cropped away
    from analysis.visual_compare import psnr
    scores = teaser_figure([obs] * 4, [(16, obs, worse, worse)], tmp_path / 't.png', fit_end=10)
    assert scores[0][0] == pytest.approx(psnr(worse, obs))
