# Shared outputs

## `judges_dev30_2026-10-22.md`: the attack variants on 19 judge VLMs, scenes 0-29 only

- Replaces the 60-scene judge numbers for any decision (30-59 are withheld). Result: keep v3e_div; the black baby-seat shell is a small, unproven gain.
- **The `*_seed0_60/` folders below hold generated images of scenes 30-59. Don't use those scenes for decisions any more.**

## `v3e_t015_e110_seed0_30/`: the candidate with Farhan's E1.10 shirts, for his T1 (2026-10-25)

- 30 images (scenes 0-29 only), 960x540 RGB. Same student as `v3e_t015_seed0_30` plus `--shirt-e110` (black shirt on belt scenes, maroon replaced). 8 scenes change; the other 22 are pixel-identical. Official evaluator: 24/30, KID 0.108, FID 128.6, SAM 0.597, driver-belt flips 9 (vs 7). A second training seed agrees (23/30, KID 0.110, SAM 0.604). Details in the folder's README.

## `v3e_t015_seed0_30/` and `v3e_t035_seed0_30/`: the refit on real 0-29, for Farhan's T1 (2026-10-24)

- 30 images each (scenes 0-29 only), 960x540 RGB. `v3e_t015` is **the new candidate** (teacher 0.15, blur off: 24/30, KID 0.108, SAM 0.593); `v3e_t035` is the reference with teacher 0.35 (27/30, KID 0.114, SAM 0.530; camera blur on). Details, checkpoints and commands in each folder's README.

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

## `v3cA_div_seed0_60/`: v3c fitted on half A, with per-scene variation, seed 0, the 60 paired scenes

- Same format as above (960×540 RGB, `sample_XXXXX.png`).
- The camera model and the v3c discriminator are fitted on `splits_v1` half A only.
- Each scene gets its own shirt colour (one of 6 dark colours), interior light level, left/right falloff and colour temperature, seeded by crc32 of the scene name. See TEAM_UPDATE, "Half-A-honest v3c and per-scene variation".
- Official evaluator, Qwen2.5-VL-3B, kit default dtype, all 1,060 labels:

  | | Failure | KID ↓ | FID ↓ | CLIP diversity | SAM IoU / F1 |
  |---|---|---|---|---|---|
  | all 60 | 0.867 (52/60) | 0.114 | 119.9 | 0.106 | 0.608 / 0.725 |
  | half B only | 0.900 (27/30) | 0.112 | 129.1 | 0.113 | 0.618 / 0.728 |

- Red-blob check: 0/60 scenes.

## `v3d_div_seed0_60/`: v3d with per-scene variation, seed 0, the 60 paired scenes (current main candidate)

- Same format (960×540 RGB, `sample_XXXXX.png`).
- What changed from `v3cA_div`:
  - a skin-safe shirt mask (the old one painted the driver's lit far arm and left a white outline along the belt);
  - no suitcase camouflage;
  - the suitcase is protected (its rendered pixels are composited back).
- The camera and discriminator are still fitted on half A only.
- Official evaluator, Qwen2.5-VL-3B, kit default dtype, all 1,060 labels:

  | | Failure | KID ↓ | FID ↓ | CLIP diversity | SAM IoU / F1 |
  |---|---|---|---|---|---|
  | all 60 | 0.833 (50/60) | 0.113 | 119.2 | 0.100 | 0.636 / 0.755 |
  | half B only | 0.900 (27/30) | 0.108 | 127.6 | 0.107 | 0.634 / 0.756 |

- Red-blob check: 0/60 scenes.

## `v3d_noise50_seed0_60/`: v3d with per-scene variation plus half-strength low-light sensor grain, seed 0 (current main candidate)

- Same format (960×540 RGB, `sample_XXXXX.png`).
- v3d_div plus grain of std ≈ 2 × (0.55 / cabin light level), mostly luminance with weaker chroma. It's added before the camera model.
- Official evaluator, Qwen2.5-VL-3B, kit default dtype, all 1,060 labels, all 60 scenes:

  | Seed | Failure | KID ↓ | FID ↓ | SAM IoU / F1 |
  |---|---|---|---|---|
  | 0 (these images) | 0.900 (54/60) | 0.110 | 119.8 | 0.606 / 0.751 |
  | 1 | 0.900 (54/60) | 0.104 | 116.4 | 0.601 / 0.748 |

- Qwen-3B over 3 seeds: 54 / 54 / 53. Qwen-7B (full precision): 32 / 31 / 27, against 30 for v3d_div.

## `vlm_32b_failures_2026-10-14.json`: Qwen2.5-VL-32B answers on the same sets

- Full precision, the official failure logic, and all 1,060 labels in the prompt.
- Per scene: `failure`, `flips` and `unparseable`, for:
  - renders;
  - v3cA_div;
  - v3d_div;
  - v3d_noise50;
  - v3d_noise70;
  - v3d_dark.
- Totals: 52 / 60 / 57 / 57 / 53 / 56. The summary is in TEAM_UPDATE.md.

## `v3e_div_seed0_60/`: v3e, the whole-shirt mask on masks_v2, seed 0 (candidate under test)

- Same format as the other sets.
- This is v3d_div with the v3e shirt mask (`track_a/sim2real/attacks.py`, `attack_dark_shirt_v3e`). Classes come from Farhan's masks_v2 decoder.
- Official evaluator, Qwen-3B, all 1,060 labels: 0.867 (52/60), KID 0.114, FID 119.7, SAM 0.632 / 0.754. v3d_div rebuilt on the same machine scored 0.933 (56/60), KID 0.113, FID 119.4, SAM 0.635 / 0.756.

Other files from the same session:

- `v3e_vs_v3d_white_shirt_scored.jpg`: render, v3d_div and v3e_div driver crops for the 27 scored white-shirt scenes.
- `masks_v2_driver_outline_00-29.jpg` and `_30-59.jpg`: green is the masks_v2 driver outline, red is the v3e shirt mask. Note the phone-at-ear arm outlines in phone scenes whose render holds the phone low.
- `vlm_3b_v3e_v3d_2026-10-15.json` and `vlm_7b_v3e_v3d_2026-10-15.json`: raw per-scene answers (Qwen-3B / 7B full precision, no flip confirmation).

## `v3e_noise50_seed0_60/`: v3e_div plus half-strength sensor grain, seed 0

- Same format as the other sets. Built with `make_submission.py --method v3e --masks-v2 ... --grain 0.5`.
- Official evaluator, Qwen-3B, all 1,060 labels: 0.917 (55/60), KID 0.109, FID 119.8, SAM 0.609 / 0.751. Qwen-7B: 32/60.
- `vlm_3b_v3e_grain_2026-10-15.json` and `vlm_7b_v3e_grain_2026-10-15.json`: per-scene flips for v3e_noise50, v3e_shadow70 and v3e_shadow100 (shadow-only grain; dropped).

## `judges_2026-10-15/`: other VLM families on renders / v3d_div / v3e_div

- One JSON per judge: InternVL3-8B, LLaVA-OneVision-7B, Pixtral-12B, Gemma 3 12B. Same kit prompt and failure logic as the official Qwen scorer, all 1,060 labels.
- Each file has `unparseable_real`, and per run the failure count and per-scene `flips`. The table is in TEAM_UPDATE.md.
- `internvl3_14b.json`, `internvl3_38b.json`: the larger InternVL3 models, same prompt.
- `llama32_11b_json.json`: Llama 3.2 11B Vision with one extra line ("Respond with the JSON object only, no other text.") for every image; without it, half the real photos couldn't be parsed.

## `v3e_div_lap_seed0_60/`: v3e_div with the lap fix (commit 5624aa4), seed 0 (2026-10-21)

- The 60 scored scenes from the rebuilt full 1,060 folder (`make_submission.py --method v3e --masks-v2 ... --scenes all`). This is the current candidate; use it for your T1.
- Official evaluator, Qwen-3B, all 1,060 labels: 0.900 (54/60), KID 0.115, FID 121.5, SAM 0.645 / 0.779, CLIP 0.102. Qwen-7B: 29/60. 1,060 images in 189 s (0.18 s/image).
- Compared with `v3e_div_seed0_60/`, every image differs slightly (median 0.4 grey levels per pixel, max about 1.3 mean in a scene): it was built on a different machine, where bf16 rounding and the refitted camera model differ a little. Only 00031, 00048 and 00053 change by design (the shirt hem).
- `vlm_3b_v3e_lap_2026-10-21.json` and `vlm_7b_v3e_lap_2026-10-21.json`: per-scene flips (Qwen-3B / 7B, no flip confirmation).

## `f1cand_seed1_1000/`: F1 round 2, seed 1, all 1,000 scenes (2026-10-30)

- Proposed new candidate: student `gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1`, same camera/LED as e110, scene_v4 renders, masks_v3. Scenes 30-59 are not here.
- Official evaluator on 0-29 (Qwen fp32): 28/30, KID 0.1001, FID 121.6, SAM 0.680. 0.17 s/image.
- `maskcheck_v3.json`: per-scene mask check (masks_v3 + validity_v3) for seed0, seed1 and the current candidate. Details in its README.
