# Shared outputs

## `v3c_seed0_60/`: Pipeline 2 student v3c, seed 0, the 60 paired scenes

- `sample_XXXXX.png`: 960×540 RGB, one per paired scene 00000–00059. Use them as `generated/` next to the official `simulated/`, `reference/` and **all 1,060** `labels/`.
- Built 2026-10-13 by `pipeline2_protected(student_v3c, stem, seed=0)` (see `track_a/sim2real/README.md`, "Current main candidate").
- Official evaluator, Qwen2.5-VL-3B, kit default dtype, all 1,060 labels in the submission folder:

  | | Failure | KID ↓ | FID ↓ | SAM IoU | SAM boundary F1 | CLIP diversity |
  |---|---|---|---|---|---|---|
  | **v3c (these images)** | **0.933 (56/60)** | **0.116** | **120.0** | 0.613 | 0.754 | 0.093 |
  | untouched renders | 0.867 (52/60) | 0.137 | 133.2 | 1.000 | 1.000 | 0.080 |

- Red-blob check (`red_blob_pixels`): 0/60 scenes.
- These are a **rebuild**. The model was retrained from scratch, so they're not pixel-identical to the earlier set that scored 0.917. Use these.
- The camera model is still fitted on all 60 real photos, not half A, so realism on the 60 is partly in-sample.
- All 1,060 generated images (347 MB) are too big for git; ask Ishmam if you need them.
