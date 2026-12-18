# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import unittest

from sam3.eval.hota_eval_toolkit.trackeval.datasets import YouTubeVIS


class TestYouTubeVIS(unittest.TestCase):
    def test_tracker_areas(self):
        for iou_type, detections in (
            ("bbox", {"bboxes": [[0, 0, 3, 2], None]}),
            ("segm", {"segmentations": [{"size": [2, 3], "counts": "06"}, None]}),
        ):
            with self.subTest(iou_type=iou_type):
                # Both tracks cover six pixels, but the second supplies its own areas.
                tracks = [
                    {"video_id": 1, **detections},
                    {"video_id": 1, **detections, "areas": [4, None]},
                ]
                dataset = YouTubeVIS(
                    {
                        "IOU_TYPE": iou_type,
                        "GT_JSON_OBJECT": {
                            "videos": [{"id": 1, "file_names": ["a/0", "a/1"]}],
                            "categories": [],
                            "annotations": [],
                        },
                        "TRACKER_JSON_OBJECT": tracks,
                        "PRINT_CONFIG": False,
                    }
                )
                inferred, supplied = dataset._get_tracker_seq_tracks("tracker", 1)
                self.assertEqual(inferred["areas"], [6, None])
                self.assertEqual(inferred["area"], 6)
                self.assertEqual(supplied["areas"], [4, None])
                self.assertEqual(supplied["area"], 4)
