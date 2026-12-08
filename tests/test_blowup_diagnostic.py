"""Tests for the circulation-clip count in analysis/stage2_blowup_diagnostic.py.

Run: uv run --no-sync python -m pytest tests/test_blowup_diagnostic.py
"""

import unittest

import torch

from analysis.stage2_blowup_diagnostic import at_clip
from vortex_gaussians.dynamics import clip_norm


class AtClip(unittest.TestCase):
    def test_counts_exactly_the_clipped_particles(self):
        gamma = torch.tensor([[100.0, 0, 0], [0, 50.0, 0], [0, 0, 84.9], [60.0, 60.0, 0]], dtype=torch.float64)
        clipped = clip_norm(gamma, 85.0)
        mask = at_clip(clipped.norm(dim=-1), 85.0)
        self.assertEqual(mask.tolist(), [True, False, False, False])   # 84.9 and 84.85 stay below

    def test_float32_clip_still_counts(self):
        gamma = clip_norm(torch.tensor([[1e4, 2e4, 3e4]]), 85.0)        # float32 rounding at the clip
        self.assertTrue(at_clip(gamma.norm(dim=-1), 85.0).all())

    def test_no_clip(self):
        self.assertFalse(at_clip(torch.tensor([1e9]), None).any())


if __name__ == '__main__':
    unittest.main()
