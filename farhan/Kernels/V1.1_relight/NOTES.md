# V1.1_relight

Kaggle kernel `nasreenakhter229/isu-v1-1-relight`, collected 2026-10-14 by Scripts/collect_t1.py.
Config: `{'candidate': ['v11_right_cool', 'v11_right_cool_0.35'], 'ref': 'camera_v2', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v11_right_cool': 0, 'confirm:v11_right_cool': 0, 'sam:v11_right_cool': 0, 'realism:v11_right_cool': 0, 'clip:v11_right_cool': 0, 'moon:v11_right_cool': 0, 'fail:v11_right_cool_0.35': 0, 'confirm:v11_right_cool_0.35': 0, 'sam:v11_right_cool_0.35': 0, 'realism:v11_right_cool_0.35': 0, 'clip:v11_right_cool_0.35': 0, 'moon:v11_right_cool_0.35': 0}`; wall 1.98 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v11_right_cool | 43 (50) | 2 / 5 / -3 | 0 | 51 (53) | 0.308 (0.248) | 119.0 | 0.1116 | 10/16 | 0.1096 (0.1023) | 3% | -0.0032 | drop: net -3 < 3, D- 5 > 2, genuine D+ 0 < 2 |
|  ↳ flips: sample_00006 unconfirmed []; sample_00008 unconfirmed []; sample_00014 D- []; sample_00015 D- []; sample_00019 D+ []; sample_00020 D- []; sample_00039 D- []; sample_00047 D+ ['driver_phone']; sample_00055 D- [] |||||||||||||
|  ↳ failing scenes: genuine 28, anti 15, other 0 (task 3d) |||||||||||||
| v11_right_cool_0.35 | 48 (50) | 1 / 3 / -2 | 0 | 53 (53) | 0.302 (0.248) | 116.9 | 0.1066 | 11/16 | 0.1084 (0.1023) | 2% | -0.0073 | drop: net -2 < 3, D- 3 > 2, genuine D+ 0 < 2 |
|  ↳ flips: sample_00006 D- []; sample_00014 D- []; sample_00031 D- []; sample_00047 D+ ['driver_phone'] |||||||||||||
|  ↳ failing scenes: genuine 28, anti 20, other 0 (task 3d) |||||||||||||

## Interpretation (2026-10-14)

- Both relight settings drop: Qwen 43 and 48 vs camera_v2 50, confirmed D− 5 and 3, no genuine gains.
- right_cool 0.35 has **the best FID we have** (116.9, KID 0.107), right_cool 0.5 the best CLIP diversity on the fixed
  60 (0.110). Relighting is a realism/diversity layer, not an attack (same pattern as shade in E1.0).
- Tier-0 history: round 1 failed on the belt guard (all fallbacks); a uniform relight factor in a band around the belt
  fixed it (E1.1-T0). Left-window light and low light cost realism and were dropped.
- The first push errored before running (empty log): Kaggle's 2-GPU-sessions-per-account limit (V1.6 was running).
