# V1.9_v3e-noise50-check

Kaggle kernel `farhantahsinkhan/isu-v3e-noise50-t1`, collected 2026-10-17 by Scripts/collect_t1.py.
Config: `{'candidate': 'v3e_noise50', 'ref': 'v3d_div', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v3e_noise50': 0, 'confirm:v3e_noise50': 0, 'sam:v3e_noise50': 0, 'realism:v3e_noise50': 0, 'clip:v3e_noise50': 0, 'moon:v3e_noise50': 0}`; wall 1.00 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3e_noise50 | 51 (51) | 2 / 3 / -1 | 1 | 56 (55) | 0.389 (0.363) | 119.8 | 0.1090 | 13/16 | 0.1006 (0.1009) | 0% | -0.0280 | drop: net -1 < 3, D- 3 > 2, genuine D+ 1 < 2 |
|  ↳ flips: sample_00008 D+ ['baby']; sample_00027 D- []; sample_00030 D- []; sample_00047 D- []; sample_00049 unconfirmed ['baby']; sample_00058 D+ ['driver_phone'] |||||||||||||
|  ↳ failing scenes: genuine 34, anti 17, other 0 (task 3d) |||||||||||||

## What was run (fourth task list, task 1, third set)

v3e_noise50 = v3e_div + half-strength low-light sensor grain (Ishmam, `attacks.sensor_grain`, strength 0.5). Images
`shared/v3e_noise50_seed0_60/` → `farhantahsinkhan/isu-v3e-noise50-seed0-60`. Ref **v3d_div**, same method as E1.8 /
E1.9-v3e. T1 `farhantahsinkhan/isu-v3e-noise50-t1` v2 (2× T4, 1.00 h); mask check in `isu-v19-v3e-mask` (shared). Version 1
stuck in setup for 4 h, same cause as E1.9-v3e (see that NOTES).

## Results

| | v3e_noise50 | v3e_div (other session) | v3d_div (ref, same session) |
|---|---|---|---|
| mask check v2 | **59/60** (00020 belt, belt_vis 0.40 < 0.50, edge 0.93) | 60/60 | 60/60 |
| ΔKID vs render | **−0.0280** | −0.0234 | −0.0241 |
| Qwen-3B fp32 | **51/60** | 53/60 | 51/60 |
| confirmed D+ / D− / net vs v3d_div | 2 / 3 / **−1** | 2 / 1 / +1 | – |
| genuine / anti-only | 34 / 17 | 35 / 18 | 39 / 12 |
| genuine belt flips | **4** | 7 | 11 |
| FID / KID | 119.8 / **0.1090** | 119.8 / 0.1136 | 119.3 / 0.1133 |
| CLIP fixed-60 | 0.1006 | 0.1004 | 0.1009 |
| Moondream (same session) | 56 | – | 55 |

Changed scenes: **00058** D+ phone (genuine, the same gain as v3d_noise50 in E1.8); 00008 D+ baby (anti); **00027, 00030, 00047
D−** (all three are among v3d_div's four confirmed genuine belt gains: 27, 30, 35, 47 in E1.7-v3d); 00049 unconfirmed.

The 00020 belt flag is the same one as v3d_noise50 (E1.8-mask): the grain lowers a black belt's contrast on a black shirt
below the visibility threshold; still traceable by eye.

## Verdict

**Drop. The grain is out**, as Ishmam proposed ("if noise50's extra failures are mostly anti flips, as they were on v3d,
the grain stays out"). On v3e it is worse than on v3d: raw 3B gain 0 (51 vs 51; Ishmam's run +3), confirmed net −1, it
loses 3 failures, all of them v3d_div's genuine belt gains, genuine belt flips 11 → 4, and it costs one mask-check pass. Its only
gain is realism (KID 0.109, the best of the three) and it lowers SAM IoU (Ishmam: 0.609 vs 0.632).
