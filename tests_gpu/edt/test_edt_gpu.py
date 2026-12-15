# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""GPU regression tests for SAM3 Triton Euclidean Distance Transform (EDT)."""

import unittest

import torch
from sam3.model.edt import (  # @manual=//deeplearning/projects/sam3_release:sam3
    edt_triton,
)


def _reference_edt(mask_bool: torch.Tensor) -> torch.Tensor:
    """Exact O((HW)^2) 2D Euclidean distance transform reference for small masks."""
    B, H, W = mask_bool.shape
    out = torch.empty((B, H, W), dtype=torch.float32, device=mask_bool.device)
    ys = torch.arange(H, dtype=torch.float32, device=mask_bool.device)
    xs = torch.arange(W, dtype=torch.float32, device=mask_bool.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    for b in range(B):
        zeros = torch.nonzero(~mask_bool[b], as_tuple=False).float()
        if zeros.numel() == 0:
            out[b].fill_(1e9)
            continue
        dy = gy.unsqueeze(-1) - zeros[:, 0].view(1, 1, -1)
        dx = gx.unsqueeze(-1) - zeros[:, 1].view(1, 1, -1)
        out[b] = torch.sqrt((dy * dy + dx * dx).min(dim=-1).values)
    return out


class EdtTritonGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required")
        self.device = torch.device("cuda")

    def test_single_column_and_single_row_images(self) -> None:
        """W=1 and H=1 images must not raise IndexError on parabola_inter[:, :, 1]."""
        col_mask = torch.tensor(
            [[[True], [True], [False], [True], [True]]],
            dtype=torch.bool,
            device=self.device,
        )
        got_col = edt_triton(col_mask)
        ref_col = _reference_edt(col_mask)
        torch.testing.assert_close(got_col, ref_col, atol=1e-5, rtol=1e-5)

        row_mask = torch.tensor(
            [[[True, False, True, True, True]]],
            dtype=torch.bool,
            device=self.device,
        )
        got_row = edt_triton(row_mask)
        ref_row = _reference_edt(row_mask)
        torch.testing.assert_close(got_row, ref_row, atol=1e-5, rtol=1e-5)

        one_by_one = torch.tensor([[[False]]], dtype=torch.bool, device=self.device)
        torch.testing.assert_close(
            edt_triton(one_by_one),
            torch.zeros((1, 1, 1), dtype=torch.float32, device=self.device),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_uint8_binary_mask_and_empty_batch(self) -> None:
        """uint8/int32 binary masks and empty batches must work cleanly."""
        mask_u8 = torch.tensor(
            [[[1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 0, 1]]],
            dtype=torch.uint8,
            device=self.device,
        )
        got = edt_triton(mask_u8)
        ref = _reference_edt(mask_u8 != 0)
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)

        mask_i32 = mask_u8.to(torch.int32)
        torch.testing.assert_close(edt_triton(mask_i32), ref, atol=1e-5, rtol=1e-5)

        empty_b = torch.empty((0, 4, 4), dtype=torch.bool, device=self.device)
        out_empty = edt_triton(empty_b)
        self.assertEqual(tuple(out_empty.shape), (0, 4, 4))

    def test_multi_batch_2d_edt_matches_exact_reference(self) -> None:
        """Batched 2D binary masks with zeros across columns >= 2 match exact L2 EDT."""
        g = torch.Generator(device=self.device)
        g.manual_seed(42)
        mask = torch.rand((3, 11, 13), generator=g, device=self.device) > 0.15
        # Ensure columns >= 2 have zeros below row 0 to exercise vertical pass reset.
        mask[:, 0, 2:] = True
        mask[0, 7, 9] = False
        mask[1, 5, 3] = False
        mask[2, 10, 12] = False
        got = edt_triton(mask)
        ref = _reference_edt(mask)
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
