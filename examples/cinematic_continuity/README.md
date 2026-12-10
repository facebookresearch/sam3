# Shot-level cinematic object review

A small, optional SAM 3 example for reviewing expected objects. It uses a
separate video predictor session for each shot and concept. Output object IDs
are local to that session. It does not perform identity verification,
cross-shot matching, costume classification beyond prompted concepts,
mask export or a complete continuity audit.

Offline manifest (synthetic):

```json
[{"shot_id":"shot-a","expected_objects":["suitcase","jacket"],"observations":{"suitcase":[{"frame_index":0,"object_ids":[1]}],"jacket":[{"frame_index":0,"object_ids":[]}]}}]
```

Save as shots.json. From this directory:

    python review.py shots.json
    python -m unittest test_review

For live inference, install SAM 3 and obtain access to its checkpoints as
documented in the repository README. Use a local shot manifest with resource_path
pointing to a licensed video or frame folder; remove observations if desired:

    python review.py shots.json --infer

The example uses the SAM 3 video predictor's request/stream protocol. Split
long clips before inference (default maximum 256 output frames per concept).
Non-detection is not proof of absence; unobserved concepts are marked separately.
No mask or user video is persisted by this example. Check model/media licensing.

An independently maintained creative workflow such as
[CineVerse OS](https://github.com/suhasagg/CineVerse-Agentic-Entertainment-OS)
could consume the JSON report through a future importer, which is not included.

AI-assisted implementation. Scripted predictor tests and actual GPU inference
remain unexecuted; SAM 3.1 compatibility and tracking metrics are unverified.
