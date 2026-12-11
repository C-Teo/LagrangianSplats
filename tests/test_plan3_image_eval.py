"""Plan 3 image evaluation helpers (the CUDA replay itself is covered by tests/test_chain.py::ReplayChain)."""

import json

import numpy as np
import pytest
import torch

from analysis.plan3_image_eval import (image_metrics, load_flow, match_camera, parse_full_reconstruction,
                                     stage1_saw_test_view, summarise, held_out_note)

METRICS_TXT = """================================================================================
Full Reconstruction Evaluation Results
================================================================================

Train View Metrics:
--------------------------------------------------------------------------------
Mean PSNR: 46.8660 dB
Total cameras: 150

Per-camera train metrics:
  Camera 0: Frame 0, PSNR=45.8812 dB, SSIM=0.9945, LPIPS-VGG=0.0098, LPIPS-Alex=0.0045
  Camera 125: Frame 5, PSNR=47.4956 dB, SSIM=0.9950, LPIPS-VGG=0.0139, LPIPS-Alex=0.0067

Test View Metrics:
--------------------------------------------------------------------------------
Mean PSNR: 46.8202 dB
  Camera 5: Frame 5, PSNR=47.4956 dB, SSIM=0.9950, LPIPS-VGG=0.0139, LPIPS-Alex=0.0067
"""


def test_parse_full_reconstruction(tmp_path):
    p = tmp_path / 'metrics.txt'
    p.write_text(METRICS_TXT)
    out = parse_full_reconstruction(p)
    assert sorted(out['train']) == [(0, 0), (125, 5)]
    assert list(out['test']) == [(5, 5)]
    assert out['train'][(0, 0)] == {'psnr': 45.8812, 'ssim': 0.9945, 'lpips_vgg': 0.0098, 'lpips_alex': 0.0045}


def test_match_camera_by_saved_target():
    rng = np.random.default_rng(0)
    gt = torch.from_numpy(rng.uniform(0, 1, size=(3, 8, 9))).float()
    saved = (gt.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)       # as evaluate.py writes it
    other = (rng.uniform(0, 1, size=(8, 9, 3)) * 255).astype(np.uint8)
    assert match_camera(gt, {3: other, 7: saved}) == 7
    assert match_camera(gt, {3: other}) is None
    assert match_camera(gt, {3: saved, 4: saved.copy()}) is None                       # ambiguous
    assert match_camera(gt, {3: saved[:4]}) is None                                     # wrong size
    rgba = np.concatenate([saved, np.full((8, 9, 1), 255, np.uint8)], -1)
    assert match_camera(gt, {1: rgba}) == 1


def test_image_metrics_uses_evaluate_calls():
    from utils.image_utils import psnr
    rng = np.random.default_rng(1)
    gt = torch.from_numpy(rng.uniform(0, 1, size=(3, 16, 16))).float()
    noisy = gt + 0.05 * torch.from_numpy(rng.normal(size=(3, 16, 16))).float()
    calls = []
    fake_lpips = lambda name: (lambda a, b: calls.append(name) or torch.tensor([[[[0.25]]]]))
    m = image_metrics(noisy, gt, fake_lpips('vgg'), fake_lpips('alex'))
    assert m['psnr'] == pytest.approx(psnr(noisy[None], gt[None]).item())
    assert m['psnr'] == pytest.approx(-10 * np.log10(float(((noisy - gt) ** 2).mean())), rel=1e-5)
    assert 0 < m['ssim'] < 1 and m['lpips_vgg'] == 0.25 and calls == ['vgg', 'alex']
    same = image_metrics(gt, gt, fake_lpips('vgg'), fake_lpips('alex'))
    assert same['ssim'] == pytest.approx(1.0, abs=1e-5)


def test_summarise():
    rows = [{'psnr': 30.0, 'ssim': 0.9, 'lpips_vgg': 0.1, 'lpips_alex': 0.05},
            {'psnr': 40.0, 'ssim': 1.0, 'lpips_vgg': 0.3, 'lpips_alex': 0.15}]
    assert summarise(rows) == pytest.approx({'psnr': 35.0, 'ssim': 0.95, 'lpips_vgg': 0.2, 'lpips_alex': 0.1,
                                             'cameras': 2})
    assert summarise([])['psnr'] is None


def test_load_flow_round_trip(tmp_path):
    from vortex_gaussians.initial_flow import InitialFlow
    from vortex_gaussians.splat import Grid
    grid = Grid((8, 10, 8), 2.0)
    flow = InitialFlow(grid, 2)
    with torch.no_grad():
        flow.u.normal_(0, 0.3, generator=torch.Generator().manual_seed(0))
    torch.save({'u': flow.u.detach().cpu(), 'factor': flow.factor}, tmp_path / 'initial_flow.pt')
    loaded = load_flow(tmp_path / 'initial_flow.pt', grid, 'cpu')
    x = torch.rand(20, 3) * 14
    assert torch.equal(loaded(x), flow(x).detach()) and not loaded.u.requires_grad


def test_stage1_saw_test_view_reads_args_json(tmp_path):
    for value, expected in ((True, True), (False, False)):
        (tmp_path / 'args.json').write_text(json.dumps({'use_test_in_training': value}))
        assert stage1_saw_test_view(tmp_path) is expected
    (tmp_path / 'args.json').write_text(json.dumps({'fix_seed': 0}))
    assert stage1_saw_test_view(tmp_path) is False                      # base config default
    (tmp_path / 'args.json').write_text(json.dumps({'use_test_in_training': 'True'}))
    with pytest.raises(ValueError):
        stage1_saw_test_view(tmp_path)
    with pytest.raises(FileNotFoundError):
        stage1_saw_test_view(tmp_path / 'missing')


def test_test_view_note():
    assert 'Stage 2 only' in held_out_note([True, True])
    assert 'held out for both' in held_out_note([False, False])
    assert 'S1 saw test' in held_out_note([True, False])
