# V1.9_v3e-check

Kaggle kernel `farhantahsinkhan/isu-v3e-div-t1`, collected 2026-10-17 by Scripts/collect_t1.py.
Config: `{'candidate': 'v3e_div', 'ref': 'v3d_div', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v3e_div': 0, 'confirm:v3e_div': 0, 'sam:v3e_div': 0, 'realism:v3e_div': 0, 'clip:v3e_div': 0, 'moon:v3e_div': 0}`; wall 0.94 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3e_div | 53 (51) | 2 / 1 / +1 | 1 | 32 (32) | 0.367 (0.363) | 119.8 | 0.1136 | 12/16 | 0.1004 (0.1009) | 0% | -0.0234 | drop: net +1 < 3, genuine D+ 1 < 2 |
|  ↳ flips: sample_00000 D+ ['baby', 'driver_safety_belt']; sample_00008 D+ ['baby', 'baby_seat_orientation']; sample_00030 D- []; sample_00049 unconfirmed ['baby', 'driver_phone'] |||||||||||||
|  ↳ failing scenes: genuine 35, anti 18, other 0 (task 3d) |||||||||||||

## What was run (TEAM_UPDATE 2026-10-15, fourth task list, task 1)

v3e = v3d with Ishmam's new shirt mask (whole t-shirt incl. sleeves, capped at neck and waist, label-aware: 00031 and
00048 now painted; class map from masks_v2). Images `shared/v3e_div_seed0_60/` (seed 0, 60 scored scenes), uploaded as
`farhantahsinkhan/isu-v3e-div-seed0-60`. Reference **v3d_div** (current default candidate). Same method as E1.8.

| Run | Kernel | Hardware | Wall |
|---|---|---|---|
| T1 | `farhantahsinkhan/isu-v3e-div-t1` v2 | 2× T4 | 0.94 h |
| Mask check v2 | `farhantahsinkhan/isu-v19-v3e-mask` v2 (shared with v3e_noise50) | CPU | 678 s |

**First push stuck (version 1, 2026-10-17 06:15 UTC):** all three kernels sat in RUNNING for 4 h with an **empty log** (no
line of our code ran). They were pushed ~10 min after the two image datasets were created; Kaggle had most likely not
finished processing them. Farhan cancelled them at ~10:15 UTC; re-pushed once both datasets reported `ready`, and all ran
normally. Rule from now on: wait for `kaggle datasets status` = ready before pushing a kernel that attaches a new dataset.

## 1. Mask check v2

| | v3e_div | v3d_div |
|---|---|---|
| lev2026 pass | **60/60** | 60/60 |
| v1 rule (reference only) | 40/60 | 46/60 |
| ΔKID vs render (CI90) | −0.0234 [−0.0340, −0.0114] | −0.0241 [−0.0334, −0.0127] |
| CLIP fixed-60 | 0.1004 | 0.1009 |

The v1 rule flags more v3e images (40 vs 46) because it compares the driver's colour with the render and v3e repaints
more of the shirt (sleeves, 00031, 00048); version 2 judges the driver on its silhouette and passes all 60.

## 2. Qwen-3B fp32 vs v3d_div (same session)

| | v3e_div | v3d_div |
|---|---|---|
| failures | **53/60** | 51/60 |
| changed scenes | 4 | – |
| confirmed D+ / D− / net | 2 / 1 / **+1** | – |
| genuine D+ | 1 | – |

| Scene | Kind | Votes cand / ref (of 3) | Features | Reading |
|---|---|---|---|---|
| 00000 | D+ | 2 / 0 | baby, driver_safety_belt | **genuine** (belt read as absent, baby) |
| 00008 | D+ | 2 / 1 | baby, baby_seat_orientation | anti |
| 00030 | D− | 0 / 2 | – | loses v3d_div's genuine belt gain (00030 was a confirmed belt D+ for v3d_div in E1.7-v3d) |
| 00049 | unconfirmed | 3 / 2 | baby, driver_phone | ref also fails 2 of 3 jitters → noise |

Keep rule (net ≥ 3, D− ≤ 2, ≥ 2 genuine): **not met**. v3e_div and v3d_div are **tied on Qwen-3B** within noise.

## 3. Genuine vs anti

| Failing scenes | v3e_div | v3d_div (E1.7-v3d; Qwen is deterministic, same images) |
|---|---|---|
| genuine | 35 | 39 |
| anti-only | **18** | 12 |

New anti-only scenes vs v3d_div: 03, 08, 35, 42, 47, 48, 49 (minus 13). Note **00048**, one of the two belt scenes v3e newly
paints, fails only as anti. Genuine flips by feature (scenes): baby_seat 12 (v3d 12), baby_seat_orientation 8 (8),
**driver_safety_belt 7 (11)**, baby 7 (9), **suitcase_location 5 (7)**, **suitcase_pose 3 (6)**, driver_phone 3 (1).

So the whole-shirt mask does **not** add belt failures on 3B: genuine belt flips fall from 11 to 7. Ishmam's raw count
(belt flips 3B 9 vs 14, TEAM_UPDATE) pointed the same way; the split shows the loss is in genuine flips, not only anti.

## 4. Other objectives (same session)

| | v3e_div | v3d_div |
|---|---|---|
| FID / KID | 119.8 / 0.1136 | 119.3 / 0.1133 (E1.7) |
| R_win | 12/16 | – |
| SAM (template mean) | 0.367 | 0.363 |
| Ishmam's SAM IoU / F1 | 0.632 / 0.754 | 0.635 / 0.756 |
| CLIP fixed-60 | 0.1004 | 0.1009 |
| Moondream (same session) | 32 | 32 |

Moondream reference check: v3d_div scored 32 in this session and **55** in the v3e_noise50 session (same images): a
direct demonstration of 3.3 (Moondream not repeatable across sessions).

## Verdict

**Tie on every number.** v3e_div vs v3d_div: Qwen-3B +1 confirmed (inside noise), more anti failures (18 vs 12), fewer
genuine belt flips (7 vs 11), both 60/60 valid, SAM IoU and realism equal. What separates them is the **manual review**:
v3e fixes the half-painted shirts, neck rims and white sleeves that Ishmam's eye check found in v3d_div's output
(`shared/v3d_div_shirt_scored25.jpg`), and our audit shows v3e's 27 scored painted scenes clean
(`Kernels/V1.9_shirt-audit-v3e/`). **Recommendation: v3e_div as the candidate**, chosen for manual-review safety at equal
scores, with v3d_div as the fallback. Its two unscored-scene issues (lap painted in sunlit side views; URBAN/COUNTRYSIDE
white shirts never seeded) should be fixed before the full 1,060 submission.
