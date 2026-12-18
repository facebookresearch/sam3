import unittest
from review import collect, review


class Predictor:
    def __init__(self):
        self.requests = []

    def handle_request(self, request):
        self.requests.append(request["type"])
        return {"session_id": "synthetic"}

    def handle_stream_request(self, request):
        yield {"frame_index": 0, "outputs": {"out_obj_ids": [1]}}
        yield {"frame_index": 1, "outputs": {"out_obj_ids": []}}


class ReviewTests(unittest.TestCase):
    def test_missing_vs_unknown(self):
        report = review([{"shot_id": "a", "expected_objects": ["prop", "coat", "bag"],
                          "observations": {"prop": [{"frame_index": 0, "object_ids": [1]}],
                                           "coat": [{"frame_index": 0, "object_ids": []}]}}])
        self.assertEqual([r["status"] for r in report["shots"][0]["objects"]],
                         ["detected", "not_detected", "not_evaluated"])

    def test_sessions(self):
        p = Predictor()
        self.assertEqual(len(collect(p, "synthetic", ["prop"])["prop"]), 2)
        self.assertEqual(p.requests, ["start_session", "add_prompt", "close_session"])

    def test_frame_budget_cleanup(self):
        p = Predictor()
        with self.assertRaises(ValueError):
            collect(p, "synthetic", ["prop"], max_frames=1)
        self.assertEqual(p.requests[-1], "close_session")


if __name__ == "__main__":
    unittest.main()
