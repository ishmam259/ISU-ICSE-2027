# V3c_t1

Kaggle kernel `nasreenakhter229/isu-v3c-t1-n`, collected 2026-10-14 by Scripts/collect_t1.py.
Config: `{'candidate': 'v3c', 'ref': 'camera_v2', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v3c': 0, 'confirm:v3c': 0, 'sam:v3c': 0, 'realism:v3c': 0, 'clip:v3c': 0, 'moon:v3c': 0}`; wall 1.10 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3c | 54 (50) | 8 / 1 / +7 | 7 | 23 (21) | 0.386 (0.248) | 120.0 | 0.1168 | 11/16 | 0.0940 (0.1023) | 0% | -0.0201 | **keep** |
|  ↳ flips: sample_00000 D+ ['baby', 'driver_safety_belt']; sample_00003 D- []; sample_00021 D+ ['baby', 'baby_seat', 'baby_seat_orientation', 'suitcase_location', 'suitcase_pose']; sample_00027 D+ ['driver_safety_belt']; sample_00030 D+ ['baby', 'driver_safety_belt']; sample_00032 unconfirmed []; sample_00034 D+ ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00035 D+ ['baby', 'baby_seat', 'baby_seat_orientation', 'driver_safety_belt', 'suitcase_location', 'suitcase_pose']; sample_00047 D+ ['baby', 'driver_phone', 'driver_safety_belt']; sample_00049 D+ [] |||||||||||||
|  ↳ failing scenes: genuine 40, anti 14, other 0 (task 3d) |||||||||||||

## Cross-check with our mask check (E-v3c-3a)

6 of the 8 confirmed D+ scenes are scenes where `validity_check.py` already flagged the object whose feature flipped:

| Scene | Flipped feature | Mask check (task 3a) |
|---|---|---|
| 00021 | suitcase_location/pose, baby_seat | suitcase contrast_keep 0.03 |
| 00035 | suitcase_location/pose, belt, baby_seat | suitcase contrast_keep 0.03 |
| 00049 | (any-feature) | suitcase contrast_keep 0.16 |
| 00047 | driver_phone, belt, baby | driver_phone edge_corr 0.37 |
| 00030 | driver_safety_belt, baby | belt contrast_keep 0.24 (shirt painted black) |
| 00027 | driver_safety_belt | driver contrast_keep 0.06 (shirt painted black) |
| 00000, 00034 | baby, baby_seat, belt | pass |

Reading: most of v3c's extra Qwen-3B failures over camera_v2 coincide with suitcases fading into the seat, a smeared phone,
or a belt on a newly black shirt. These touch Lev's fixed features (suitcase, driver_phone, driver_safety_belt); whether
they count as valid is Ishmam's call. With E-v3c-3c (Qwen-7B: v3c 27/60 vs camera_v2 36/60), the evidence is that
v3c's high 3B failure rate does not come from realism-robust VLM errors.
