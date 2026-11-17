"""Plan 1, step 0: which contraction does the vortex-stretching term in train.py use?

Run: uv run --no-sync python -m unittest tests.test_stretching -v

Background. The vorticity equation's stretching term is
    ((omega . grad) v)_i = sum_j omega_j d_j v_i
compute_velocity_gradient_torch returns grad_v[..., i, j] = d_j v_i, so the correct
contraction is einsum('...j,...ij->...i'). train.py uses einsum('...i,...ij->...j'),
which is the transpose: sum_i omega_i d_j v_i.

The two differ by (A - A^T) omega, and the antisymmetric part of grad v applied to omega
is (1/2) omega x omega = 0 whenever omega is exactly curl v at the same point. So in the
continuum the two forms agree. In train.py they can differ only because omega is the
*advected* vorticity (taken from upstream points) and the model's analytic curl, while
grad v is a finite difference at the arrival point. The tests pin down all three facts.
"""

import unittest

import torch

from velocity_training.train import compute_velocity_gradient_torch

CODE_FORM = '...i,...ij->...j'      # as written in train.py
CORRECT_FORM = '...j,...ij->...i'   # (omega . grad) v


def quadratic_field(n=12, seed=0):
    """v_i(x) = A_ij x_j + B_ijk x_j x_k on a unit-spaced grid.

    Central differences are exact for quadratics, so interior finite-difference
    gradients can be compared with the analytic gradient to machine precision.
    """
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(3, 3, generator=g, dtype=torch.float64)
    B = torch.randn(3, 3, 3, generator=g, dtype=torch.float64)
    r = torch.arange(n, dtype=torch.float64)
    x = torch.stack(torch.meshgrid(r, r, r, indexing='ij'), dim=-1)  # [n,n,n,3]
    v = torch.einsum('ij,...j->...i', A, x) + torch.einsum('ijk,...j,...k->...i', B, x, x)
    grad = A + torch.einsum('ijk,...k->...ij', B + B.transpose(1, 2), x)  # d_j v_i
    return v, grad


def curl_from_grad(grad):
    return torch.stack([
        grad[..., 2, 1] - grad[..., 1, 2],
        grad[..., 0, 2] - grad[..., 2, 0],
        grad[..., 1, 0] - grad[..., 0, 1],
    ], dim=-1)


INTERIOR = (slice(1, -1),) * 3


class StretchingConvention(unittest.TestCase):
    def setUp(self):
        self.v, self.grad_exact = quadratic_field()
        self.grad_fd = compute_velocity_gradient_torch(self.v)

    def test_gradient_layout_is_component_then_direction(self):
        # grad_v[..., i, j] == d_j v_i (component i, derivative direction j)
        torch.testing.assert_close(self.grad_fd[INTERIOR], self.grad_exact[INTERIOR],
                                   rtol=0, atol=1e-9)

    def test_code_form_is_transposed_for_a_general_vector(self):
        g = torch.Generator().manual_seed(1)
        omega = torch.randn(self.v.shape, generator=g, dtype=torch.float64)
        expected = torch.einsum('...j,...ij->...i', omega, self.grad_exact)  # sum_j w_j d_j v_i
        correct = torch.einsum(CORRECT_FORM, omega, self.grad_fd)
        code = torch.einsum(CODE_FORM, omega, self.grad_fd)
        torch.testing.assert_close(correct[INTERIOR], expected[INTERIOR], rtol=0, atol=1e-8)
        torch.testing.assert_close(
            code[INTERIOR],
            torch.einsum('...i,...ij->...j', omega, self.grad_exact)[INTERIOR],  # (grad v)^T w
            rtol=0, atol=1e-8)
        rel_gap = (code - correct)[INTERIOR].norm() / correct[INTERIOR].norm()
        self.assertGreater(rel_gap.item(), 0.1, 'forms should differ for a vector that is not curl v')

    def test_forms_agree_when_omega_is_curl_v_at_the_same_point(self):
        omega = curl_from_grad(self.grad_fd)
        correct = torch.einsum(CORRECT_FORM, omega, self.grad_fd)
        code = torch.einsum(CODE_FORM, omega, self.grad_fd)
        scale = correct[INTERIOR].abs().max()
        torch.testing.assert_close(code[INTERIOR] / scale, correct[INTERIOR] / scale,
                                   rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
