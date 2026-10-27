# validity_v3: mask-check thresholds for the scene_v4 renders + masks_v3 (2026-10-27)

Produced by `ISU_VC_DATA="Raw Dataset Collection/V1_newseg" ISU_VC_MASKS="Processed Dataset/masks_v3"
ISU_VC_OUT="Processed Dataset/validity_v3" python Scripts/validity_check.py calibrate` (log: `calibration.log`).
Ladder: the 30 re-rendered scored scenes 00000-00029 (dataset commit e9a8eb3c) + 49 of synth50 (01034 left out: the
dataset renamed 01030-01059 back to the withheld 00030-00059).

| | edge | contrast | invalid caught | valid flagged | AUC |
|---|---|---|---|---|---|
| **validity_v3 (new renders, masks_v3)** | **0.50** | **0.60** | **93.5%** | 1.9% | 0.986 |
| validity_v1 (old renders, masks_v2, E1.11) | 0.62 | 0.18 | 87.6% | 1.9% | 0.985 |

Use these thresholds with masks_v3 for anything built from the new renders; validity_v1 stays with masks_v2 for images
built from the old renders (everything up to E1.13). The contrast threshold rises because masks_v3 labels small objects
tightly (baby, belts, phone in hand), so a fading object loses more of its contrast inside its own mask.
