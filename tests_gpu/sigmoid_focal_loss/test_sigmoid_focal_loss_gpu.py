# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""GPU regression tests for SAM3 Triton sigmoid focal loss."""

import unittest

import torch
import torch.nn.functional as F
from sam3.train.loss.sigmoid_focal_loss import (  # @manual=//deeplearning/projects/sam3_release:sam3
    triton_sigmoid_focal_loss,
    triton_sigmoid_focal_loss_reduce,
)


def _reference_sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float,
    gamma: float,
) -> torch.Tensor:
    inputs_f64 = inputs.double()
    targets_f64 = targets.double()
    prob = torch.sigmoid(inputs_f64)
    ce_loss = F.binary_cross_entropy_with_logits(
        inputs_f64, targets_f64, reduction="none"
    )
    p_t = prob * targets_f64 + (1.0 - prob) * (1.0 - targets_f64)
    mod_factor = (1.0 - p_t) ** gamma if gamma != 0.0 else torch.ones_like(p_t)
    alpha_t = alpha * targets_f64 + (1.0 - alpha) * (1.0 - targets_f64)
    return (alpha_t * ce_loss * mod_factor).float()


class SigmoidFocalLossGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required")
        self.device = torch.device("cuda")

    def test_backward_confident_logits_with_gamma_lt_1_finite(self) -> None:
        """gamma < 1 (incl. gamma=0) must not emit NaN when sigmoid saturates to 1 (1 - p_t == 0)."""
        for gamma in (0.0, 0.5):
            inputs = torch.tensor(
                [25.0, -25.0, 0.5, -1.2],
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )
            targets = torch.tensor(
                [1.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=self.device
            )

            loss = triton_sigmoid_focal_loss(inputs, targets, 0.25, gamma)
            loss.sum().backward()
            grad_tri = inputs.grad
            self.assertIsNotNone(grad_tri)
            assert grad_tri is not None
            self.assertTrue(
                torch.isfinite(grad_tri).all().item(),
                f"Non-finite gradient for gamma={gamma}: {grad_tri}",
            )

            inputs_ref = inputs.detach().clone().requires_grad_(True)
            loss_ref = _reference_sigmoid_focal_loss(inputs_ref, targets, 0.25, gamma)
            loss_ref.sum().backward()
            torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(grad_tri, inputs_ref.grad, atol=1e-5, rtol=1e-5)

            # Reduced variant must also produce finite matching gradients.
            inputs_red = inputs.detach().clone().requires_grad_(True)
            loss_red = triton_sigmoid_focal_loss_reduce(
                inputs_red, targets, 0.25, gamma
            )
            loss_red.backward()
            self.assertIsNotNone(inputs_red.grad)
            assert inputs_red.grad is not None
            self.assertTrue(torch.isfinite(inputs_red.grad).all().item())
            torch.testing.assert_close(
                inputs_red.grad, inputs_ref.grad, atol=1e-5, rtol=1e-5
            )

    def test_non_contiguous_inputs_targets_and_grad_output(self) -> None:
        """Transposed/strided inputs, targets, and grad_output must not crash on .view(-1)."""
        base_in = torch.randn((4, 8), dtype=torch.float32, device=self.device)
        base_tgt = torch.randint(0, 2, (4, 8), dtype=torch.float32, device=self.device)
        inputs = base_in.t().detach().requires_grad_(True)
        targets = base_tgt.t()
        self.assertFalse(inputs.is_contiguous())
        self.assertFalse(targets.is_contiguous())

        loss = triton_sigmoid_focal_loss(inputs, targets, 0.25, 2.0)
        grad_out = torch.randn((4, 8), dtype=torch.float32, device=self.device).t()
        self.assertFalse(grad_out.is_contiguous())
        loss.backward(grad_out)

        inputs_ref = base_in.t().detach().clone().requires_grad_(True)
        loss_ref = _reference_sigmoid_focal_loss(inputs_ref, targets, 0.25, 2.0)
        loss_ref.backward(grad_out)
        torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(inputs.grad, inputs_ref.grad, atol=1e-5, rtol=1e-5)

        # Reduced variant with non-contiguous inputs/targets.
        inputs_red = base_in.t().detach().requires_grad_(True)
        loss_red = triton_sigmoid_focal_loss_reduce(inputs_red, targets, 0.25, 2.0)
        loss_red.backward()
        inputs_ref2 = base_in.t().detach().clone().requires_grad_(True)
        _reference_sigmoid_focal_loss(inputs_ref2, targets, 0.25, 2.0).sum().backward()
        torch.testing.assert_close(loss_red, loss_ref.sum(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            inputs_red.grad, inputs_ref2.grad, atol=1e-5, rtol=1e-5
        )

    def test_empty_tensor_and_standard_gamma2_parity(self) -> None:
        """Empty tensors return empty/zero cleanly; standard gamma=2 matches reference."""
        empty_in = torch.empty(
            (0, 4), dtype=torch.float32, device=self.device, requires_grad=True
        )
        empty_tgt = torch.empty((0, 4), dtype=torch.float32, device=self.device)
        out_empty = triton_sigmoid_focal_loss(empty_in, empty_tgt, 0.25, 2.0)
        self.assertEqual(tuple(out_empty.shape), (0, 4))
        out_empty.sum().backward()
        self.assertIsNotNone(empty_in.grad)
        assert empty_in.grad is not None
        self.assertEqual(tuple(empty_in.grad.shape), (0, 4))

        empty_red_in = torch.empty(
            (0, 4), dtype=torch.float32, device=self.device, requires_grad=True
        )
        out_red_empty = triton_sigmoid_focal_loss_reduce(
            empty_red_in, empty_tgt, 0.25, 2.0
        )
        self.assertEqual(out_red_empty.item(), 0.0)
        out_red_empty.backward()
        self.assertIsNotNone(empty_red_in.grad)
        assert empty_red_in.grad is not None
        self.assertEqual(tuple(empty_red_in.grad.shape), (0, 4))

        # Standard gamma=2 parity on non-power-of-two size (tests masked tail lanes).
        x = torch.randn(
            (17, 19), dtype=torch.float32, device=self.device, requires_grad=True
        )
        y = torch.randint(0, 2, (17, 19), dtype=torch.float32, device=self.device)
        loss = triton_sigmoid_focal_loss(x, y, 0.25, 2.0)
        loss.sum().backward()
        x_ref = x.detach().clone().requires_grad_(True)
        loss_ref = _reference_sigmoid_focal_loss(x_ref, y, 0.25, 2.0)
        loss_ref.sum().backward()
        torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
