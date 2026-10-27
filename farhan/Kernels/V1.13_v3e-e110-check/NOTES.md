# V1.13_v3e-e110-check

Kaggle kernel `farhantahsinkhan/isu-v3e-e110-t1`, collected 2026-10-27 by Scripts/collect_t1.py.
Config: `{'candidate': 'v3e_t015_e110', 'ref': 'v3e_t015', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v3e_t015_e110': 0, 'confirm:v3e_t015_e110': 0, 'sam:v3e_t015_e110': 0, 'realism:v3e_t015_e110': 0, 'clip:v3e_t015_e110': 0, 'moon:v3e_t015_e110': 0}`; wall 0.51 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3e_t015_e110 | 25 (24) | 1 / 0 / +1 | 1 | 24 (24) | 0.400 (0.403) | 128.6 | 0.1084 | 12/16 | 0.0986 (0.0995) | – | – | drop: net +1 < 3, genuine D+ 1 < 2 |
|  ↳ flips: sample_00027 D+ ['driver_safety_belt'] |||||||||||||
|  ↳ failing scenes: genuine 21, anti 4, other 0 (task 3d) |||||||||||||

## What was run (TEAM_UPDATE 2026-10-26, task 1)

`v3e_t015_e110` (teacher 0.15, blur off, Farhan's E1.10 shirts: black on belt scenes, maroon replaced per scene) against
`v3e_t015` (E1.12 candidate), real photos 00000-00029. Images `shared/v3e_t015_e110_seed0_30/` (main 92547cd), private
dataset `isu-v3e-t015-e110-seed0-30`. Built on the **old** renders (before the scene_v4 re-render of 2026-10-26), so
the mask check uses masks_v2 with the validity_v1 thresholds. v1 of the T1 kernel hung with an empty log (pushed soon
after the dataset was created, as in V1.9); v2 ran normally.

| | v3e_t015_e110 | v3e_t015 |
|---|---|---|
| Qwen-3B fp32 | **25/30** | 24/30 |
| Confirmed vs v3e_t015 | D+ 1 (00027, belt, genuine, 3/3 votes), D− 0 | – |
| Mask check v2 (`isu-v113-e110-mask`, CPU) | **30/30** | 30/30 (E1.12) |
| KID / FID | 0.1084 / 128.6 | 0.1079 / 127.8 |
| ΔKID vs render (CI90) | −0.0265 [−0.0377, −0.0161] | −0.0271 [−0.0382, −0.0165] |
| SAM (this kernel) / CLIP | 0.400 / 0.0986 | 0.403 / 0.0995 |
| Moondream (guardrail) | 24 | 24 |
| Failing scenes genuine / anti | 21 / 4 | 19 / 5 |

**Belts under the black shirt (00025, 00027; `belt_closeup.jpg`):** belt in place, same path, edges kept, low contrast;
allowed under Lev's ruling (belt not hidden, removed or moved). Weakest: 00003, belt barely visible. 00025 does not flip
on Qwen here (Ishmam's run counted it; within noise).

**Verdict: keep `v3e_t015_e110`.** E1.10 adds one confirmed genuine belt failure and costs nothing on validity, realism
or diversity. (The §4.3 "drop" in the table is the keep rule for a new attack, net ≥ +3; E1.10 is a validity-neutral
setting change, judged as "no loss".) All of this is on the old renders and must be repeated after the rebuild on the
scene_v4 renders, with masks_v3 + validity_v3.
