"""Code-path checks for analysis/synth_plume.py on a tiny grid (not the validation itself).

Run: uv run --no-sync python -m unittest tests.test_synth_plume -v
"""

import tempfile
import unittest
from pathlib import Path

import torch

from analysis.synth_plume import Plume3D, main


class TinyPlume(unittest.TestCase):
    def test_gt_is_solenoidal_and_rises(self):
        plume = Plume3D((12, 16, 12), beta=0.05, source_center=(5.5, 3.0, 5.5), source_radii=(2.5, 1.5, 2.5),
                        dtype=torch.float64)
        gt = plume.run(6)
        v = gt['v'][-1]
        vh = torch.fft.fftn(v, dim=(0, 1, 2))
        div = torch.fft.ifftn((1j * plume.K * vh).sum(-1), dim=(0, 1, 2)).real
        self.assertLess(float(div.abs().max() / v.abs().max()), 1e-10)
        self.assertGreater(float(v[5, 3, 5, 1]), 0)
        self.assertAlmostEqual(float(v.mean(dim=(0, 1, 2)).abs().max()), 0.0, places=12)

    def test_script_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            for extra in ([], ['--checkpoint']):
                out = Path(d) / 'r.json'
                res = main(['--shape', '12', '16', '12', '--steps', '4', '--iters', '1', '--scan', '1.0',
                            '--skip', '1', '--emit', '50', '--device', 'cpu', '--float64',
                            '--boundaries', 'periodic', '--modes', 'lattice', 'smoke', 'seeded',
                            '--out', str(out)] + extra)
                self.assertTrue(out.exists())
                self.assertEqual(len(res['runs']), 3)
                for r in res['runs']:
                    self.assertTrue(all(map(lambda f: f == f, [r['fit']['beta'], r['true_coeffs']['mean_cosine']])))


if __name__ == '__main__':
    unittest.main()
