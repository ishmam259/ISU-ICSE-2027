# V1.10_shirt-colour-belt (E1.10, fifth task list task 1)

Question (Ishmam, TEAM_UPDATE 2026-10-18): does one shirt colour give clearly more *genuine* belt flips than v3e's
per-scene random pick? Attack only (`attack_dark_shirt_v3e`, lap-fix commit 5624aa4, masks_v2), no generator.

**Scope changed from the task:** after the 2026-10-22 rule only real photos 00000-00029 may be used. Of their 10 belt
scenes only 4 have a white shirt (00000, 00003, 00025, 00027); the other 6 are already black and are not painted. Four
scenes cannot separate colours, so (Farhan, 2026-10-22) 40 synthetic white-shirt belt scenes (fixed sample, seed
20261022, from 231 that the attack paints) are added and scored against the **label**, as the final failure rate is.

Variants: render, pick, c0_charcoal (28,28,32), c1_navy (25,30,55), c2_grey (55,55,58), c3_maroon (60,22,26),
c4_olive (48,52,30), c5_green (22,44,32), black (10,10,12). Belt flip = belt answer differs from the reference (real-photo
answer for scored scenes, label for synthetic) in >= 2 of 3 copies (image + 2 jitters, +-1 LSB).

Build: `python Kernels/V1.10_shirt-colour-belt/build.py` → `push/`. Smoke: `ISU_SMOKE=1` (paint + sheets, no VLM),
local, 44/44 scenes painted. Local smoke sheets: `smoke/` (not in git).

By eye on the smoke torso sheet (scored 4): painting clean, belt in place; **maroon reads clearly red** on 00000 and
00027 (supports the red-patch suspicion); black hides the belt most; a thin light rim stays along the belt edge in 00000
for every colour.

## Results (2026-10-24, kernel v1 COMPLETE, 16,495 s wall)

`summary.json`, `results.json` in this folder; images and sheets in `output/` (gitignored).

| Variant | Synthetic belt flips (of 40, vs label) | New vs render | vs v3e pick (+ / -) | Scored (of 4, vs real photo) | Belt votes (all 44 x 3) |
|---|---|---|---|---|---|
| render | 5 | – | – | 0 | 15 |
| v3e pick | 8 | 3 | – | 0 | 23 |
| c0 charcoal | 11 | 7 | +4 / -1 | 0 | 32 |
| c1 navy | 7 | 3 | +1 / -2 | 1 | 20 |
| c2 grey | 10 | 6 | +3 / -1 | 1 | 34 |
| c3 maroon | 8 | 3 | +1 / -1 | 0 | 23 |
| c4 olive | 9 | 6 | +3 / -2 | 0 | 27 |
| **c5 green** | **12** | **9** | +6 / -2 | 1 | 34 |
| **black (10,10,12)** | **12** | 7 | **+4 / -0** | 1 | **36** |

Reading:
- Every dark colour beats the untouched render on the belt (5 → 7-12 of 40). The colour matters less than painting at all.
- **Black is the safest pick:** joint-most flips, never loses a scene to the v3e pick, most belt votes. Green ties it on
  flips but loses 2 scenes to the pick. A 4-scene gap on 40 scenes is not significant (McNemar p ≈ 0.13): direction only.
- **Maroon is no better than the pick** and reads red by eye: drop it from SHIRT_COLOURS.
- On the 4 scored scenes only 00000 flips (navy, grey, green, black); 00003, 00025, 00027 never flip with any colour.
- On synthetic scenes every image, even the render, fails against the label on some feature (40/40), so a label-based
  failure rate is saturated; the colour only changes the belt feature.
- All synthetic flips are "genuine" by construction (the reference is the label).

Recommendation to Ishmam: use black (10, 10, 12) on belt scenes and drop maroon; keep the random colours elsewhere for
diversity. The real test is the belt flip rate of the full generator (student + camera), which this run does not cover.
