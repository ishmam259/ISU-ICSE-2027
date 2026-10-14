# V1.0_ref-camera-v2

Kaggle kernel `farhantahsinkhan/isu-v1-ref-camera-v2`, collected 2026-10-13 by Scripts/collect_t1.py.
Config: `{'candidate': 'camera_v2', 'ref': 'camera_safe', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail': 0, 'confirm': 0, 'sam': 0, 'realism': 0, 'clip': 0, 'moon': 0}`; wall 1.06 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| camera_v2 | 50 (47) | 3 / 0 / +3 | 2 | 19 (17) | 0.248 (0.201) | 124.2 | 0.1131 | 14/16 | 0.1023 (0.1002) | – | – | **keep** |
|  ↳ flips: sample_00006 D+ ['suitcase_location', 'suitcase_pose']; sample_00014 D+ ['baby', 'driver_phone']; sample_00031 D+ ['driver_safety_belt'] |||||||||||||
|  ↳ failing scenes: genuine 29, anti 21, other 0 (task 3d) |||||||||||||
