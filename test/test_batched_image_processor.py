# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import unittest

import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor


class FixedGroundingModel:
    inst_interactive_predictor = None

    def __init__(self):
        self.backbone = self

    def forward_image(self, images):
        return {"image_count": images.shape[0]}

    def forward_text(self, prompts, device):
        assert len(prompts) == 1
        return {}

    def _get_dummy_prompt(self, num_prompts=1):
        return num_prompts

    def forward_grounding(
        self, backbone_out, find_input, geometric_prompt, find_target
    ):
        image_ids = find_input.img_ids
        assert geometric_prompt == len(image_ids)
        assert find_input.text_ids.tolist() == [0] * len(image_ids)
        assert max(image_ids.tolist()) < backbone_out["image_count"]
        return {
            "pred_boxes": torch.tensor(
                [[[0.25, 0.5, 0.5, 1.0]], [[0.75, 0.5, 0.5, 1.0]]]
            )[image_ids],
            "pred_masks": torch.tensor(
                [[[[8.0, -8.0], [8.0, -8.0]]], [[[-8.0, 8.0], [-8.0, 8.0]]]]
            )[image_ids],
            "pred_logits": torch.tensor([[[8.0]], [[2.0]]])[image_ids],
            "presence_logit_dec": torch.full((len(image_ids), 1), 8.0),
        }


class TestBatchedImageProcessor(unittest.TestCase):
    def setUp(self):
        self.processor = Sam3Processor(
            FixedGroundingModel(), resolution=16, device="cpu"
        )

    def assert_distinct_predictions(self, sizes):
        images = [Image.new("RGB", size) for size in sizes]
        state = self.processor.set_image_batch(images)
        result = self.processor.set_text_prompt("object", state)

        for key in ("boxes", "masks", "masks_logits", "scores"):
            self.assertEqual(len(result[key]), 2)

        for index, (width, height) in enumerate(sizes):
            left = index == 0
            self.assertEqual(tuple(result["masks"][index].shape), (1, 1, height, width))
            mask = torch.zeros((1, 1, height, width), dtype=torch.bool)
            mask[..., : width // 2] = left
            mask[..., width // 2 :] = not left
            torch.testing.assert_close(result["masks"][index], mask)
            torch.testing.assert_close(
                result["masks"][index], result["masks_logits"][index] > 0.5
            )
            x0, x1 = (0, width / 2) if left else (width / 2, width)
            torch.testing.assert_close(
                result["boxes"][index], torch.tensor([[x0, 0, x1, height]])
            )
        self.assertGreater(result["scores"][0].item(), result["scores"][1].item())
        return state

    def test_same_size_batch(self):
        self.assert_distinct_predictions([(12, 8), (12, 8)])

    def test_mixed_size_batch(self):
        self.assert_distinct_predictions([(12, 8), (8, 10)])

    def test_filter_keeps_empty_image_slot_and_preserves_single_image_api(self):
        state = self.assert_distinct_predictions([(12, 8), (8, 10)])
        result = self.processor.set_confidence_threshold(0.95, state)
        self.assertEqual(tuple(result["masks"][0].shape), (1, 1, 8, 12))
        self.assertEqual(tuple(result["masks"][1].shape), (0, 1, 10, 8))
        self.assertEqual(tuple(result["boxes"][1].shape), (0, 4))
        self.assertEqual(tuple(result["scores"][1].shape), (0,))

        self.processor.reset_all_prompts(state)
        self.assertNotIn("masks", state)
        self.assertEqual(
            len(self.processor.set_text_prompt("object", state)["masks"]), 2
        )

        self.processor.set_image(Image.new("RGB", (6, 4)), state)
        single = self.processor.set_text_prompt("object", state)
        self.assertEqual(tuple(single["masks"].shape), (1, 1, 4, 6))
        torch.testing.assert_close(
            single["boxes"], torch.tensor([[0.0, 0.0, 3.0, 4.0]])
        )


if __name__ == "__main__":
    unittest.main()
