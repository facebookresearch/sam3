# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import unittest

import torch  # @manual=fbsource//third-party/pypi/torch:torch
from sam3.perflib.nms import (  # @manual=//deeplearning/projects/sam3_release:sam3
    generic_nms_cpu,
)
from sam3.perflib.triton.nms import (  # @manual=//deeplearning/projects/sam3_release:sam3
    _nms_suppression_kernel,
    nms_triton,
)


class NmsTritonGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

    def test_large_num_boxes_no_int32_stride_overflow(self) -> None:
        # N = 46342 makes row 46340 offset = 46340 * 46342 = 2,147,488,280 > INT32_MAX.
        # Box 0 suppresses boxes 1..46339; box 46340 suppresses box 46341.
        # Only 2 outer iterations execute the inner suppression loop.
        device = torch.device("cuda")
        n = 46342
        ious = torch.zeros((n, n), dtype=torch.bool, device=device)
        ious[0, 1:46340] = True
        ious[46340, 46341] = True
        scores = torch.arange(n, 0, -1, dtype=torch.float32, device=device)

        kept = nms_triton(ious, scores, iou_threshold=0.5)
        torch.cuda.synchronize()
        self.assertEqual(kept.cpu().tolist(), [0, 46340])

    def test_autotune_declares_restore_value_for_keep_mask(self) -> None:
        restore_value = getattr(_nms_suppression_kernel, "restore_value", None)
        self.assertIsNotNone(restore_value)
        self.assertIn("keep_mask_ptr", restore_value)

    def test_empty_and_single_box_inputs(self) -> None:
        device = torch.device("cuda")
        ious0 = torch.empty((0, 0), dtype=torch.float32, device=device)
        scores0 = torch.empty((0,), dtype=torch.float32, device=device)
        kept0 = nms_triton(ious0, scores0, iou_threshold=0.5)
        self.assertEqual(kept0.shape, (0,))
        self.assertEqual(kept0.dtype, torch.int64)

        ious1 = torch.ones((1, 1), dtype=torch.float32, device=device)
        scores1 = torch.tensor([0.9], dtype=torch.float32, device=device)
        kept1 = nms_triton(ious1, scores1, iou_threshold=0.5)
        self.assertEqual(kept1.cpu().tolist(), [0])

    def test_random_nms_matches_cpu_reference(self) -> None:
        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(42)
        for n in (5, 64, 257, 1025):
            raw = torch.rand((n, n), generator=gen, device=device, dtype=torch.float32)
            ious = 0.5 * (raw + raw.T)
            ious.fill_diagonal_(1.0)
            scores = torch.rand((n,), generator=gen, device=device, dtype=torch.float32)

            actual = nms_triton(ious, scores, iou_threshold=0.5)
            expected = generic_nms_cpu(ious, scores, iou_threshold=0.5)
            torch.testing.assert_close(actual, expected)
