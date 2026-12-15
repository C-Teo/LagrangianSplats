import pytest

from analysis.forecast_image_summary import summarise_fit


def fake_fit():
    """start 0, 2 fitted frames (1-2), 2 predicted (3-4); PSNR = 10 * frame on rollout, 5 on frozen."""
    scores = lambda f: {str(t): {'psnr': f(t), 'l1': 0.1 * t, 'cameras': 1} for t in range(1, 5)}
    return {'baseline': 'log/x', 'start': 0, 'frames': 2, 'predict': 2, 'final': {'beta': 0.01},
            'beta_range': [0.005, 0.045], 'fix_beta': False,
            'prediction': {'test': {'rollout': scores(lambda t: 10.0 * t), 'frozen': scores(lambda t: 5.0)}}}


def test_fitted_and_predicted_means_are_separate():
    s = summarise_fit(fake_fit())
    test = s['splits']['test']
    assert test['rollout']['fitted_psnr'] == pytest.approx(15.0)       # frames 1, 2
    assert test['rollout']['predicted_psnr'] == pytest.approx(35.0)    # frames 3, 4
    assert test['frozen']['predicted_psnr'] == pytest.approx(5.0)
    assert test['rollout']['predicted_l1'] == pytest.approx(0.35)
    assert s['beta'] == 0.01 and s['predicted_frames'] == 2


def test_missing_frames_are_skipped():
    info = fake_fit()
    del info['prediction']['test']['rollout']['4']                     # e.g. a failed rollout
    assert summarise_fit(info)['splits']['test']['rollout']['predicted_psnr'] == pytest.approx(30.0)


def test_rejects_fits_without_prediction():
    info = fake_fit()
    del info['prediction']
    with pytest.raises(ValueError, match='not a forecast fit'):
        summarise_fit(info)
