import numpy as np

from analysis.per_window_figure import per_window_figure, window_values

FRAMES = [[0, 10], [11, 20], [21, 28]]


def fake_velocity(fits=2):
    def win(m):
        return [{'frames': f, 'mse': m + i, 'cosine': 0.5 + 0.01 * i} for i, f in enumerate(FRAMES)]
    return {'fits': [{'windows': {'stage1': win(10 * k + 1), 'stage2': win(10 * k)}}
                     for k in range(fits)]}


def fake_image(fits=2):
    def win(base):
        return [{'frames': [max(f[0], 1), f[1]], 'stage1': {'psnr': base + i},
                 'stage2': {'psnr': base + i + 0.5}} for i, f in enumerate(FRAMES)]
    return {'fits': [{'windows': {'test': win(27 + k), 'train': win(40 + k)}} for k in range(fits)]}


def test_window_values_shapes_and_order():
    values, labels = window_values(fake_velocity(), fake_image())
    assert labels[('psnr', 'test')] == ['1–10', '11–20', '21–28']
    assert labels[('mse', None)] == ['0–10', '11–20', '21–28']
    mse = values[('mse', None)]
    assert mse['stage2'].shape == (2, 3)
    np.testing.assert_allclose(mse['stage2'], [[0, 1, 2], [10, 11, 12]])
    np.testing.assert_allclose(mse['stage1'], [[1, 2, 3], [11, 12, 13]])
    np.testing.assert_allclose(values[('psnr', 'test')]['stage2'][1], [28.5, 29.5, 30.5])


def test_velocity_only_uses_velocity_labels():
    values, labels = window_values(fake_velocity(), None)
    assert labels[('cosine', None)] == ['0–10', '11–20', '21–28']
    assert ('psnr', 'test') not in values


def test_figure_writes_png(tmp_path):
    values, labels = window_values(fake_velocity(), fake_image())
    out = tmp_path / 'f.png'
    per_window_figure(values, labels, out, 'title')
    assert out.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'


def test_no_title_leaves_less_space_above(tmp_path):
    import matplotlib.image as mpimg
    values, labels = window_values(fake_velocity(), fake_image())
    per_window_figure(values, labels, tmp_path / 't.png', 'a title')
    per_window_figure(values, labels, tmp_path / 'n.png', None)
    assert mpimg.imread(tmp_path / 'n.png').shape[0] < mpimg.imread(tmp_path / 't.png').shape[0]
