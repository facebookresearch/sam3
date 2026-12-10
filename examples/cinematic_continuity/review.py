"""Shot-level expected-object review using SAM 3 video outputs.

Each shot is a separate predictor session; IDs never imply cross-shot identity.
Non-detection is not proof of absence. Use licensed or synthetic media.
"""
import argparse
import json
import math
from pathlib import Path


def review(shots):
    reports, seen = [], set()
    for shot in shots:
        sid = shot["shot_id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("unique shot IDs required")
        seen.add(sid)
        expected = shot["expected_objects"]
        if not isinstance(expected, list) or len(set(expected)) != len(expected):
            raise ValueError("unique expected concepts required")
        reports_for_shot = []
        for concept in expected:
            frames = shot["observations"].get(concept, [])
            previous = -1
            detected = []
            for frame in frames:
                idx = frame["frame_index"]
                ids = frame["object_ids"]
                if type(idx) is not int or idx <= previous or any(type(i) is not int for i in ids):
                    raise ValueError("invalid frame observation")
                previous = idx
                if ids:
                    detected.append({"frame_index": idx, "object_ids": sorted(set(ids))})
            status = "not_evaluated" if not frames else ("detected" if detected else "not_detected")
            reports_for_shot.append({"concept": concept, "status": status,
                                     "observed_frames": len(frames), "detections": detected,
                                     "review_required": status != "detected"})
        reports.append({"shot_id": sid, "objects": reports_for_shot})
    return {"schema_version": 1, "shots": reports,
            "limitations": "Within-shot tracking only; no cross-shot identity or proof of absence."}


def collect(predictor, resource_path, concepts, *, max_frames=256):
    """Use the documented SAM 3 predictor request protocol."""
    if type(max_frames) is not int or not 1 <= max_frames <= 4096:
        raise ValueError("invalid frame limit")
    results = {}
    for concept in concepts:
        sid = predictor.handle_request({"type": "start_session",
                                        "resource_path": str(resource_path)})["session_id"]
        try:
            predictor.handle_request({"type": "add_prompt", "session_id": sid,
                                      "frame_index": 0, "text": concept})
            frames = []
            for item in predictor.handle_stream_request({"type": "propagate_in_video",
                                                          "session_id": sid,
                                                          "propagation_direction": "forward"}):
                if len(frames) >= max_frames:
                    raise ValueError("frame budget exceeded; split the shot")
                ids = item["outputs"]["out_obj_ids"]
                frames.append({"frame_index": int(item["frame_index"]),
                               "object_ids": [int(i) for i in ids]})
            results[concept] = sorted(frames, key=lambda x: x["frame_index"])
        finally:
            predictor.handle_request({"type": "close_session", "session_id": sid})
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--infer", action="store_true", help="run SAM 3 with local model credentials")
    args = p.parse_args()
    shots = json.loads(args.manifest.read_text())
    if args.infer:
        from sam3.model_builder import build_sam3_video_predictor
        predictor = build_sam3_video_predictor()
        for shot in shots:
            shot["observations"] = collect(predictor, shot["resource_path"], shot["expected_objects"])
    print(json.dumps(review(shots), indent=2))
