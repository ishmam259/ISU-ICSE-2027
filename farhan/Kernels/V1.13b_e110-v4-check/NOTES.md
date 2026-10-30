# V1.13b_e110-v4-check

Kaggle kernel `farhantahsinkhan/isu-e113-v4-t1`, collected 2026-10-30 by Scripts/collect_t1.py.
Config: `{'candidate': ['v3e_t015_e110_v4', 'f1cand_seed1'], 'ref': 'v3e_t015_e110', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v3e_t015_e110_v4': 0, 'confirm:v3e_t015_e110_v4': 0, 'sam:v3e_t015_e110_v4': 0, 'realism:v3e_t015_e110_v4': 0, 'clip:v3e_t015_e110_v4': 0, 'moon:v3e_t015_e110_v4': 0, 'fail:f1cand_seed1': 0, 'confirm:f1cand_seed1': 0, 'sam:f1cand_seed1': 0, 'realism:f1cand_seed1': 0, 'clip:f1cand_seed1': 0, 'moon:f1cand_seed1': 0}`; wall 1.15 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3e_t015_e110_v4 | 26 (25) | 1 / 2 / -1 | 1 | 27 (24) | 0.528 (0.400) | 123.5 | 0.1011 | 11/16 | 0.0893 (0.0986) | – | – | drop: net -1 < 3, genuine D+ 1 < 2 |
|  ↳ flips: sample_00006 D- []; sample_00018 D+ ['driver_phone']; sample_00021 unconfirmed ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00022 unconfirmed ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00027 D- [] |||||||||||||
|  ↳ failing scenes: genuine 19, anti 7, other 0 (task 3d) |||||||||||||
| f1cand_seed1 | 25 (25) | 2 / 1 / +1 | 1 | 30 (24) | 0.521 (0.400) | 121.6 | 0.1001 | 11/16 | 0.0906 (0.0986) | – | – | drop: net +1 < 3, genuine D+ 1 < 2 |
|  ↳ flips: sample_00006 D- []; sample_00015 unconfirmed []; sample_00017 D+ []; sample_00018 D+ ['driver_phone']; sample_00021 unconfirmed ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00022 unconfirmed ['baby', 'baby_seat', 'baby_seat_orientation', 'driver_safety_belt'] |||||||||||||
|  ↳ failing scenes: genuine 22, anti 3, other 0 (task 3d) |||||||||||||

## Finding

- v4 rebuild ties (26 vs 25) but net -1, 19 genuine / 7 anti; E1.13's 00027 belt gain lost (render changed). Mask check masks_v3 26/30 (all flags false by eye), copy SSIM max 0.438, belt gate 1/10 fail (00026). SAM vs old renders, not comparable.
- seed1: **recommended candidate**: 25/30 net +1, 22 genuine / 3 anti, best KID 0.1001 / FID 121.6. Mask check 27/30 (false flags), copy SSIM max 0.441, belt gate 3/458 belt scenes (0/10 on 0-29). Ishmam's session had 28/30: within Qwen noise.
- Local checks: `maskcheck_copycheck.json`, `flagged_sheet.jpg`; belt gate `Processed Dataset/belt_vis_v1/score_*.json`.
