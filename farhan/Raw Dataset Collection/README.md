# Raw Dataset Collection

External datasets collected for reference. Check the competition rules before using any of them for training,
and record the decision here. Contents are gitignored; only this README is shared.

| Dataset | Source | Allowed for training? | Notes |
|---|---|---|---|

## V0/base — ISU-Challenge base dataset (competition data)

HF `ISU-Test/isu-challenge-dataset`, branch `main`, MIT license. Downloaded 2026-10-12 with `hf download` (depth EXR skipped). 1,060 scenes: `images/` (960x540 renders), `real/` (60 photos, scenes 00000-00059), `labels/`, `instance_seg/`, `canny/`, `depth/png/`, `scene_manifest.json`. Re-fetch: `python Scripts/download_data.py --which base`. Extended branch (5,000 scenes) not downloaded.
