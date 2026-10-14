# V1.0_targeted

Kaggle kernel `farhantahsinkhan/isu-v1-0-targeted`, collected 2026-10-13 by Scripts/collect_t1.py.
Config: `{'candidate': ['v10_shade_0.2', 'v10_shade_0.4', 'v10_glare_0.2', 'v10_fabric_0.2', 'v10_fabric_0.4'], 'ref': 'camera_v2', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v10_shade_0.2': 0, 'confirm:v10_shade_0.2': 0, 'sam:v10_shade_0.2': 0, 'realism:v10_shade_0.2': 0, 'clip:v10_shade_0.2': 0, 'moon:v10_shade_0.2': 0, 'fail:v10_shade_0.4': 0, 'confirm:v10_shade_0.4': 0, 'sam:v10_shade_0.4': 0, 'realism:v10_shade_0.4': 0, 'clip:v10_shade_0.4': 0, 'moon:v10_shade_0.4': 0, 'fail:v10_glare_0.2': 0, 'confirm:v10_glare_0.2': 0, 'sam:v10_glare_0.2': 0, 'realism:v10_glare_0.2': 0, 'clip:v10_glare_0.2': 0, 'moon:v10_glare_0.2': 0, 'fail:v10_fabric_0.2': 0, 'confirm:v10_fabric_0.2': 0, 'sam:v10_fabric_0.2': 0, 'realism:v10_fabric_0.2': 0, 'clip:v10_fabric_0.2': 0, 'moon:v10_fabric_0.2': 0, 'fail:v10_fabric_0.4': 0, 'confirm:v10_fabric_0.4': 0, 'sam:v10_fabric_0.4': 0, 'realism:v10_fabric_0.4': 0, 'clip:v10_fabric_0.4': 0, 'moon:v10_fabric_0.4': 0}`; wall 3.66 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v10_shade_0.2 | 49 (50) | 1 / 2 / -1 | 0 | 21 (23) | 0.253 (0.248) | 119.9 | 0.1082 | 14/16 | 0.0990 (0.1023) | 2% | -0.0059 | drop: net -1 < 3, genuine D+ 0 < 2 |
|  ↳ flips: sample_00031 D- []; sample_00035 unconfirmed ['driver_phone']; sample_00047 unconfirmed ['driver_phone']; sample_00049 D+ []; sample_00054 D- [] |||||||||||||
|  ↳ failing scenes: genuine 26, anti 23, other 0 (task 3d) |||||||||||||
| v10_shade_0.4 | 47 (50) | 1 / 4 / -3 | 1 | 59 (23) | 0.268 (0.248) | 118.4 | 0.1052 | 15/16 | 0.1006 (0.1023) | 3% | -0.0079 | drop: net -3 < 3, D- 4 > 2, genuine D+ 1 < 2 |
|  ↳ flips: sample_00015 D- []; sample_00022 D- []; sample_00032 D- []; sample_00035 D+ ['driver_phone']; sample_00054 D- [] |||||||||||||
|  ↳ failing scenes: genuine 30, anti 17, other 0 (task 3d) |||||||||||||
| v10_glare_0.2 | 47 (50) | 0 / 0 / +0 | 0 | 53 (23) | 0.252 (0.248) | 123.8 | 0.1129 | 13/16 | 0.1037 (0.1023) | 2% | -0.0007 | drop: net +0 < 3, genuine D+ 0 < 2 |
|  ↳ flips: sample_00020 unconfirmed []; sample_00032 unconfirmed []; sample_00054 unconfirmed [] |||||||||||||
|  ↳ failing scenes: genuine 27, anti 20, other 0 (task 3d) |||||||||||||
| v10_fabric_0.2 | 48 (50) | 0 / 1 / -1 | 0 | 55 (23) | 0.253 (0.248) | 123.6 | 0.1132 | 13/16 | 0.1024 (0.1023) | 0% | -0.0009 | drop: net -1 < 3, genuine D+ 0 < 2 |
|  ↳ flips: sample_00008 unconfirmed []; sample_00054 D- [] |||||||||||||
|  ↳ failing scenes: genuine 30, anti 18, other 0 (task 3d) |||||||||||||
| v10_fabric_0.4 | 52 (50) | 3 / 1 / +2 | 3 | 40 (23) | 0.265 (0.248) | 124.1 | 0.1129 | 14/16 | 0.1041 (0.1023) | 0% | -0.0014 | drop: net +2 < 3 |
|  ↳ flips: sample_00008 unconfirmed []; sample_00021 D+ ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00034 D+ ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00040 D+ ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00047 unconfirmed ['baby_seat']; sample_00054 D- [] |||||||||||||
|  ↳ failing scenes: genuine 34, anti 18, other 0 (task 3d) |||||||||||||

## Interpretation (2026-10-14)

- All five settings drop by PLAN V1 §4.3. **fabric 0.4** is the closest: net +2 (bar 3), all three confirmed gains are
  genuine and sit on the object the edit changes (baby / baby_seat / baby_seat_orientation in 00021, 00034, 00040), at
  no realism cost and 0% fallback.
- **shade 0.4** has the best KID of V1 (0.105, FID 118.4, R_win 15/16) but loses failures (D− 4): realistic shading
  makes Qwen answer more like it does on the real photo.
- glare 0.2 changes nothing confirmed; fabric 0.2 is too weak.
- Moondream varies 21–59 across candidates within this one run (ref 23): not usable as evidence (E0.4).
- Follow-ups: fabric 0.4 was carried to task 4 (stacked on v3c); see E-v3c-4.
