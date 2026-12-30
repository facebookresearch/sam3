# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import unittest

import torch
from sam3.model.box_ops import masks_to_boxes


class TestMasksToBoxes(unittest.TestCase):
    def test_two_nonempty_masks(self):
        masks = torch.zeros(2, 5, 7, dtype=torch.bool)
        masks[0, 1:4, 2:6] = True
        masks[1, 2, 3] = True
        expected = torch.tensor([[2, 1, 6, 4], [3, 2, 4, 3]], dtype=torch.float32)
        torch.testing.assert_close(masks_to_boxes(masks), expected)

    def test_four_masks_with_empty_rows(self):
        masks = torch.zeros(4, 5, 7, dtype=torch.uint8)
        masks[0, 1:4, 2:6] = 1
        masks[2, 2, 3] = 1
        expected = torch.tensor(
            [[2, 1, 6, 4], [0, 0, 0, 0], [3, 2, 4, 3], [0, 0, 0, 0]],
            dtype=torch.float32,
        )
        torch.testing.assert_close(masks_to_boxes(masks), expected)

    def test_masks_with_channel_dim(self):
        # Sam3Processor returns masks as [N, 1, H, W].
        masks = torch.zeros(3, 1, 5, 7, dtype=torch.bool)
        masks[0, 0, 1:4, 2:6] = True
        masks[2, 0, 2, 3] = True
        expected = torch.tensor(
            [[2, 1, 6, 4], [0, 0, 0, 0], [3, 2, 4, 3]], dtype=torch.float32
        )
        torch.testing.assert_close(masks_to_boxes(masks), expected)
