# V3c_stack-t1

Kaggle kernel `farhantahsinkhan/isu-v3c-stack-t1`, collected 2026-10-14 by Scripts/collect_t1.py.
Config: `{'candidate': ['v3c_fabric_0.2', 'v3c_fabric_0.4'], 'ref': 'v3c', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v3c_fabric_0.2': 0, 'confirm:v3c_fabric_0.2': 0, 'sam:v3c_fabric_0.2': 0, 'realism:v3c_fabric_0.2': 0, 'clip:v3c_fabric_0.2': 0, 'moon:v3c_fabric_0.2': 0, 'fail:v3c_fabric_0.4': 0, 'confirm:v3c_fabric_0.4': 0, 'sam:v3c_fabric_0.4': 0, 'realism:v3c_fabric_0.4': 0, 'clip:v3c_fabric_0.4': 0, 'moon:v3c_fabric_0.4': 0}`; wall 1.81 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3c_fabric_0.2 | 52 (54) | 0 / 3 / -3 | 0 | 40 (42) | 0.390 (0.386) | 120.5 | 0.1162 | 11/16 | 0.0947 (0.0940) | 0% | -0.0004 | drop: net -3 < 3, D- 3 > 2, genuine D+ 0 < 2 |
|  ↳ flips: sample_00005 D- []; sample_00008 D- []; sample_00015 D- []; sample_00040 unconfirmed ['baby', 'baby_seat', 'baby_seat_orientation'] |||||||||||||
|  ↳ failing scenes: genuine 41, anti 11, other 0 (task 3d) |||||||||||||
| v3c_fabric_0.4 | 53 (54) | 1 / 2 / -1 | 0 | 38 (42) | 0.400 (0.386) | 122.7 | 0.1172 | 11/16 | 0.0980 (0.0940) | 0% | +0.0001 | drop: net -1 < 3, genuine D+ 0 < 2 |
|  ↳ flips: sample_00003 D+ ['baby']; sample_00005 D- []; sample_00014 D- []; sample_00040 unconfirmed ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00043 unconfirmed [] |||||||||||||
|  ↳ failing scenes: genuine 39, anti 14, other 0 (task 3d) |||||||||||||

## Interpretation (2026-10-14)

Task 4 closed with a negative result: neither fabric strength adds confirmed failures on top of v3c (0.2 net −3,
0.4 net −1, no genuine gains), at unchanged realism and SAM. Together with the Tier-0 (E-v3c-4-T0: shade hurts realism
on v3c, glare / fabric 0.6 / relight break our mask check), none of our V1.0/V1.1 edits is worth stacking on v3c.
