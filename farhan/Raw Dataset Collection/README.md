# Raw Dataset Collection

External datasets collected for reference. Check the competition rules before using any of them for training,
and record the decision here. Contents are gitignored; only this README is shared.

| Dataset | Source | Allowed for training? | Notes |
|---|---|---|---|

## V0/base — ISU-Challenge base dataset (competition data)

HF `ISU-Test/isu-challenge-dataset`, branch `main`, MIT license. Downloaded 2026-10-12 with `hf download` (depth EXR skipped). 1,060 scenes: `images/` (960x540 renders), `real/` (60 photos, scenes 00000-00059), `labels/`, `instance_seg/`, `canny/`, `depth/png/`, `scene_manifest.json`. Re-fetch: `python Scripts/download_data.py --which base`. Extended branch (5,000 scenes) not downloaded.

**2026-10-24: withheld scenes moved out.** Organiser rule of 2026-10-22 (starter-kit PR 9): scenes 00030-00059 are the
withheld evaluation set and may not be used in any way. All their files (render, real photo, label, instance_seg,
canny, depth png; 30 x 6 = 180 files) were moved from `V0/base/` to `V0/withheld_30-59/base/`, and their masks_v2 PNGs
(30) from `Processed Dataset/masks_v2/` to `V0/withheld_30-59/masks_v2/`. Nothing was deleted. `V0/base/` now holds
1,030 scenes and 30 real photos (00000-00029). A stray macOS `.DS_Store` in `V0/base/` was moved out (it broke the
Kaggle upload). Kaggle mirrors updated the same day: `farhantahsinkhan/isu-challenge-base-v0` (public) and
`farhantahsinkhan/isu-masks-v2` (private), new versions without these scenes; their **older versions still contain
them**, so pin kernels to the latest version. The question prompt built from the 1,030 labels is identical to the one
from all 1,060 (same vocabulary; checked 2026-10-24).
