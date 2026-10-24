# RESULTS

## In flight

<!-- each person edits only their own line -->
- E1.12 (Farhan, pushed 2026-10-24): T1 of Ishmam's 0-29 candidate v3e_t015 vs v3e_t035 on real photos 00000-00029, kernels `farhantahsinkhan/isu-v3e-t015-t1` (2x T4) and `isu-v112-t015-mask` (CPU mask check v2 + CLIP); images uploaded as private datasets `isu-v3e-t015-seed0-30`, `isu-v3e-t035-seed0-30`
- **Shared default changed 2026-10-22 (organiser rule, starter-kit PR 9):** every script now uses only the real photos `sample_00000`-`00029` (`Scripts/allowed_scenes.py`); 00030-00059 are withheld and never read or scored. Changed: eval template (`stems()` scored set = 30, reference folder), `camera_model.py fit` (default: the 30, was half A), `tier0_realism.py`, `tier0_v1.py`, `validity_check.calibrate`, `make_submission.py`, `shirt_audit.py`. **Re-baselined 2026-10-24 (E1.11):** camera_v2 refit on the 30 (`camera_v1/params.json`; old half-A fit kept as `params_halfA_2026-10-12.json` = translator `camera_v2_halfA`), mask-check thresholds recalibrated on 30 paired + 50 synthetic (edge 0.59 → 0.62, contrast 0.18; old files kept with suffix `_60_2026-10-13`), regression expectations = E0.2d / E0.4 flags on 00000-00029 (identity 26/30, camera_v2_halfA 26/30, SAM 0.2490). Withheld files moved out locally and from both Kaggle datasets (new versions). All earlier numbers are on the 60
- **Shared default changed 2026-10-14:** `Scripts/validity_check.py` now defaults to `ruling="lev2026"` (driver: silhouette only; belt: absolute visibility vs its new surroundings; phone skipped because the organisers' phone mask is a fixed ear blob). This also changes the guards in `targeted.py` (V1.0/V1.1 edits) for future runs. `ruling="v1"` reproduces all earlier results

## Best scores (Track A objectives)

All on the 60 scored scenes, our eval template (Qwen2.5-VL-3B **fp32**, all 1,060 labels, flip confirmation). Updated
2026-10-14. "Clean" = passes our mask check (`validity_check.py`, masks_v2) on every scene or falls back.

| Objective | Kernel / experiment | Value | Notes |
|---|---|---|---|
| Failure rate (qwen), any | v3c (Ishmam) / E-v3c-3b | **54/60 = 0.900** | Ishmam's fp16 run: 56/60. **6 of its 8 confirmed gains over camera_v2 sit on objects our mask check flags** (suitcase, phone, belt): validity question open |
| Failure rate (qwen), clean | **v3e_div (Ishmam) / E1.9-v3e** | **53/60 = 0.883** | Tied with v3d_div (51/60 same session; confirmed net +1, genuine/anti 35/18 vs 39/12), both 60/60 mask check v2; v3e_div preferred for the manual review (no half-painted shirts, E1.9-shirt); v3e_noise50 51/60 net −1, grain out (E1.9-v3e-noise50). Earlier: v3d_div / E1.7-v3d 51/60 | 60/60 pass mask check v2; v3d_noise50 53/60 (E1.8-noise50) but only net +1 confirmed, gain is anti failures (37 genuine / 16 anti vs 39 / 12), Moondream 9 vs 16, mask 59/60 -> not counted as better; vs camera_v2 50/60: D+ 8 (all on clean scenes) / D- 5 / net +3, fails the D- <= 2 rule. v3cA_div also 51/60 but 3 gains on flagged scenes |
| Failure rate (Qwen-7B proxy) | camera_v2 / E1.6 | 36/60 | relight 0.35 36/60 (net 0), fabric 0.4 30/60 (E1.7-7b); v3c only 27/60 (E-v3c-3c): v3c's failures do not transfer to the stronger VLM |
| Failure rate (moondream) | – | – | Not repeatable across sessions (E0.4); only compared within one run, never ranked |
| Realism (FID) | v11_right_cool_0.35 / E1.1 | **116.9** | KID 0.107. v3c 120.0, camera_v2 124.2, renders 133.2 |
| Realism (KID) | v10_shade_0.4 / E1.0 | **0.105** | v3d_noise50 0.110 vs v3d_div 0.113 (E1.8-noise50). FID 118.4, R_win 15/16. Costs Qwen failures (net −3) |
| Diversity (CLIP, fixed 60) | v11_right_cool / E1.1 | 0.110 | v3cA_div 0.106, camera_v2 0.102, v3d_div 0.101, v3c 0.094. Hamming fixed at 0.2806 if all 60 fail (V0.1) |
| Efficiency (s/image) | v3c (Ishmam) | 0.15 | camera_v2 0.37, V1.0/V1.1 edits 1.3–1.8 (CPU, incl. guards). The evaluator divides by 60: ×17.7 |

## Submission log

| # | Date (UTC) | Kernel | What was submitted | Valid % | Fail rate | Realism | Diversity | s/scene |
|---|---|---|---|---|---|---|---|---|
