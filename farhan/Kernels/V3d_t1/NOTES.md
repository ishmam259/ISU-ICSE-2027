# V3d_t1

Kaggle kernel `farhantahsinkhan/isu-v3d-t1`, collected 2026-10-14 by Scripts/collect_t1.py.
Config: `{'candidate': ['v3d_div', 'v3cA_div'], 'ref': 'camera_v2', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v3d_div': 0, 'confirm:v3d_div': 0, 'sam:v3d_div': 0, 'realism:v3d_div': 0, 'clip:v3d_div': 0, 'moon:v3d_div': 0, 'fail:v3cA_div': 0, 'confirm:v3cA_div': 0, 'sam:v3cA_div': 0, 'realism:v3cA_div': 0, 'clip:v3cA_div': 0, 'moon:v3cA_div': 0}`; wall 1.85 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3d_div | 51 (50) | 8 / 5 / +3 | 7 | 55 (53) | 0.363 (0.248) | 119.3 | 0.1133 | 13/16 | 0.1009 (0.1023) | 0% | -0.0241 | drop: D- 5 > 2 |
|  ↳ flips: sample_00005 D- []; sample_00008 D- []; sample_00014 D- []; sample_00018 D- []; sample_00021 D+ ['baby', 'baby_seat', 'baby_seat_orientation', 'suitcase_location', 'suitcase_pose']; sample_00027 D+ ['baby', 'driver_safety_belt']; sample_00030 D+ ['baby', 'driver_safety_belt']; sample_00031 D- []; sample_00034 D+ ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00035 D+ ['baby', 'baby_seat', 'baby_seat_orientation', 'driver_safety_belt', 'suitcase_location', 'suitcase_pose']; sample_00040 D+ ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00047 D+ ['baby', 'driver_phone', 'driver_safety_belt']; sample_00049 D+ [] |||||||||||||
|  ↳ failing scenes: genuine 39, anti 12, other 0 (task 3d) |||||||||||||
| v3cA_div | 51 (50) | 6 / 3 / +3 | 6 | 56 (53) | 0.391 (0.248) | 120.0 | 0.1147 | 12/16 | 0.1059 (0.1023) | 0% | -0.0227 | drop: D- 3 > 2 |
|  ↳ flips: sample_00003 D- []; sample_00005 unconfirmed []; sample_00014 D- []; sample_00018 D- []; sample_00021 D+ ['baby', 'baby_seat', 'baby_seat_orientation', 'suitcase_location', 'suitcase_pose']; sample_00030 D+ ['baby', 'driver_safety_belt']; sample_00035 D+ ['baby', 'baby_seat', 'baby_seat_orientation', 'driver_safety_belt', 'suitcase_location', 'suitcase_pose']; sample_00040 D+ ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00047 D+ ['baby', 'baby_seat', 'baby_seat_orientation', 'driver_safety_belt']; sample_00049 unconfirmed []; sample_00058 D+ ['driver_phone'] |||||||||||||
|  ↳ failing scenes: genuine 40, anti 11, other 0 (task 3d) |||||||||||||

## Reading (TEAM_UPDATE 2026-10-14, task 4b/4d): does v3d replace v3c?

Same eval template as E-v3c-3b (Qwen2.5-VL-3B fp32, all 1,060 labels, 3-vote jitter confirmation), ref = camera_v2 50/60.
Validity column from E1.7-mask (mask check v2, `ruling="lev2026"`, Kernels/V1.7_mask-check-v2).

| | v3c (E-v3c-3b) | v3cA_div | **v3d_div** | camera_v2 |
|---|---|---|---|---|
| Qwen-3B failures | 54/60 | 51/60 | **51/60** | 50/60 |
| confirmed D+ / D- / net | 8 / 1 / +7 | 6 / 3 / +3 | 8 / 5 / +3 | – |
| gains on mask-flagged scenes | 6 of 8 | 3 of 6 (21, 35, 58) | **0 of 8** | – |
| net counting only clean gains | +1 | 0 | **+3** | – |
| mask check v2 pass | 50/60 | 49/60 | **60/60** | 60/60 |
| genuine / anti failing scenes | 40 / 14 | 40 / 11 | 39 / 12 | 29 / 21 |
| FID / KID | 120.0 / 0.117 | 120.0 / 0.115 | **119.3 / 0.113** | 124.2 / 0.114 |
| SAM (official, mean) | 0.386 | 0.391 | 0.363 | 0.248 |
| CLIP fixed-60 | 0.094 | **0.106** | 0.101 | 0.102 |
| Moondream (same session, ref 53) | – | 56 | 55 | 53 |

**v3d_div gains (all on clean scenes):** 21 baby seat + suitcase, 27 belt + baby, 30 belt + baby, 34 baby seat, 35 baby
seat + belt + suitcase, 40 baby seat, 47 belt + phone, 49 (no single genuine feature). **Losses:** 05, 08, 14, 18, 31.
v3cA_div loses 03, 14, 18; 14 and 18 are lost by both, so they are camera_v2-specific failures the GAN washes out.

**Verdict.** v3d_div is the best *valid* candidate we have measured on Qwen-3B: it keeps v3c's realism, passes every
mask check, and all its new failures are on scenes our check calls clean (v3c's lead came mostly from flagged suitcase /
phone / belt scenes). It does **not** pass the strict keep rule (D- 5 > 2), so on 3B it is a tie-plus over camera_v2,
not a clear win. The deciding evidence is Ishmam's full-precision 7B run (task 4c moved to him). Recommendation:
v3d_div replaces v3c as the main candidate; v3cA_div is dropped (same failures, 11 flagged scenes).
