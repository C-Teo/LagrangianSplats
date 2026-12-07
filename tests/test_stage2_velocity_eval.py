import torch

from analysis.stage2_velocity_eval import masked_metrics, node_points, summarise


def test_masked_metrics_matches_visualize_definitions():
    g = torch.Generator().manual_seed(0)
    truth = torch.randn(4, 5, 6, 3, generator=g)
    est = truth + 0.1 * torch.randn(4, 5, 6, 3, generator=g)
    mask = torch.zeros(4, 5, 6, dtype=torch.bool)
    mask[1:3, 2:4] = True
    m = masked_metrics(est, truth, mask)
    a, b = est[mask].double(), truth[mask].double()
    assert abs(m['mse'] - float((a - b).square().mean())) < 1e-12
    cos = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
    assert abs(m['cosine'] - float(cos.mean())) < 1e-12
    assert m['cells'] == int(mask.sum())
    assert masked_metrics(truth, truth, mask)['relative_l2'] == 0.0


def test_zero_estimate_has_no_cosine_and_unit_relative_error():
    truth = torch.ones(2, 2, 2, 3)
    m = masked_metrics(torch.zeros_like(truth), truth, torch.ones(2, 2, 2, dtype=torch.bool))
    assert m['cosine'] is None and abs(m['relative_l2'] - 1.0) < 1e-12
    assert summarise([m, m])['cosine'] is None


def test_node_points_are_pooled_cell_centres():
    pts = node_points((2, 3, 1), 2.0).view(2, 3, 1, 3)
    assert pts[0, 0, 0].tolist() == [1.0, 1.0, 1.0]
    assert pts[1, 2, 0].tolist() == [3.0, 5.0, 1.0]


def test_density_weighted_metrics():
    truth = torch.zeros(2, 1, 1, 3)
    truth[..., 0] = 1.0
    est = truth.clone()
    est[1, 0, 0] = torch.tensor([0.0, 1.0, 0.0])        # wrong direction in cell 1 only
    mask = torch.ones(2, 1, 1, dtype=torch.bool)
    w = torch.tensor([3.0, 1.0]).view(2, 1, 1)
    m = masked_metrics(est, truth, mask, weight=w)
    assert abs(m['cosine'] - 0.5) < 1e-12                # unweighted: (1 + 0) / 2
    assert abs(m['cosine_w'] - 0.75) < 1e-12             # weighted: (3 * 1 + 1 * 0) / 4
    assert abs(m['mse_w'] - (1 * (2 / 3)) / 4) < 1e-12   # cell 1 error |(-1, 1, 0)|^2 / 3 per component
    assert 'mse_w' not in masked_metrics(est, truth, mask)
