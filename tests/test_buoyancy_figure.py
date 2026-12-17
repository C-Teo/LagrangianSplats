import json

import numpy as np
import pytest

from analysis.buoyancy_figure import buoyancy_figure, collect, fit_values


def make_fit(tmp_path, name, mse_w, hold, fitted, forecast, frames=2):
    d = tmp_path / name
    d.mkdir()
    test = {str(t): {'psnr': fitted} for t in range(1, frames + 1)}
    test.update({str(t): {'psnr': forecast} for t in range(frames + 1, frames + 4)})
    (d / 'fit.json').write_text(json.dumps({'start': 0, 'frames': frames, 'final': {'beta': 0.008},
                                            'prediction': {'test': {'rollout': test}}}))
    entry = {'fit': str(d), 'mean_predicted': {'stage2': {'mse_w': mse_w}, 'stage1_hold': {'mse_w': hold}}}
    return d, entry


def test_fit_values_split_fitted_and_forecast(tmp_path):
    d, e = make_fit(tmp_path, 'a', 0.3, 0.45, 27.0, 24.0)
    v = fit_values({'fits': [e]}, d)
    assert v['mse_w'] == 0.3 and v['hold_mse_w'] == 0.45
    assert v['psnr_fitted'] == 27.0 and v['psnr_forecast'] == 24.0


def test_collect_means_per_setting(tmp_path):
    a, ea = make_fit(tmp_path, 'a', 0.4, 0.45, 27.0, 22.0)
    b, eb = make_fit(tmp_path, 'b', 0.3, 0.45, 27.0, 24.0)
    data = collect({'fits': [ea, eb]}, [('β = 0', [a]), ('β learned', [b])])
    assert [d[0] for d in data] == ['β = 0', 'β learned']
    np.testing.assert_allclose(data[1][1]['psnr_forecast'], [24.0])


def test_missing_fit_is_an_error(tmp_path):
    a, _ = make_fit(tmp_path, 'a', 0.4, 0.45, 27.0, 22.0)
    with pytest.raises(SystemExit):
        fit_values({'fits': []}, a)


def test_figure_writes_png(tmp_path):
    a, ea = make_fit(tmp_path, 'a', 0.4, 0.45, 27.0, 22.0)
    b, eb = make_fit(tmp_path, 'b', 0.3, 0.45, 27.1, 24.0)
    data = collect({'fits': [ea, eb]}, [('β = 0', [a]), ('β learned', [b])])
    out = tmp_path / 'f.png'
    buoyancy_figure(data, out, 'title')
    assert out.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'


def test_no_title_leaves_less_space_above(tmp_path):
    import matplotlib.image as mpimg
    a, ea = make_fit(tmp_path, 'a', 0.4, 0.45, 27.0, 22.0)
    data = collect({'fits': [ea]}, [('β = 0', [a])])
    buoyancy_figure(data, tmp_path / 't.png', 'a title')
    buoyancy_figure(data, tmp_path / 'n.png', None)
    assert mpimg.imread(tmp_path / 'n.png').shape[0] < mpimg.imread(tmp_path / 't.png').shape[0]
