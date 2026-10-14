# V1.7 What transfers to 7B? (TEAM_UPDATE 2026-10-14, task 1)

Owner: Farhan. Analysis only, no new model runs. Reproduce: `python Kernels/V1.7_transfer-table/transfer_table.py` from `farhan/`
(reads existing reports, writes `transfer_table.json` and `tables.md`; Tables A and B below are `tables.md` verbatim).

## Method

Sources (all `failure_raw.images[]` records, 60 scenes 00000-00059; per scene `feature_matches`, `real_prediction`, `generated_prediction`):

| VLM | generator | report |
|---|---|---|
| Qwen2.5-VL-3B fp32 | camera_v2 | `V3c_t1/output/reports/fail60_ref_camera_v2.json` |
| Qwen2.5-VL-3B fp32 | v3c | `V3c_t1/output/reports/fail60_candidate_v3c.json` |
| Qwen2.5-VL-7B | camera_v2 | `V3c_proxy-7b/output/reports/proxy60_camera_v2.json` |
| Qwen2.5-VL-7B | v3c | `V3c_proxy-7b/output/reports/proxy60_v3c.json` |
| Qwen2.5-VL-7B | untouched render ("identity") | `V1.6_proxy-7b/output/reports/proxy60_identity.json` |

Cross-checks: `V1.0_ref-camera-v2/.../fail60_candidate_camera_v2.json` (3B) and `V1.6_proxy-7b/.../proxy60_camera_v2.json` (7B) are
identical to the primary camera_v2 reports (0 differing scenes). Failure counts reproduced: 3B 50 / 54, 7B 36 / 27 / 37 (camera_v2 / v3c / identity).

Definitions (per scene, per scored feature; a scene scores only the features whose label is not null, plus `baby`):
- **flip**: `feature_matches[f] == False`, i.e. the VLM answer on the generated image differs from its answer on the real photo.
- **genuine**: the VLM's answer on the real photo equals the label (`str().strip().upper()`) and the answer on the generated image differs from it.
- **anti**: the VLM's answer on the real photo already differs from the label (the VLM is wrong on the real photo; the generator "fails" it only by moving to another answer).
- **null artefact (n / O)**: one of the two predictions is null (`None`) vs `UNKNOWN`. Only on 3B `baby` (6 scenes per generator); counted in the total, neither genuine nor anti.
- A `None` label is read as `UNKNOWN` (this is what the evaluator prompt does for `baby` with no baby).
- **transfers**: scenes where the flip is genuine on both 3B and 7B for the same generator.
- 7B identity column: flips of the untouched render against the real photo. It is the baseline: a generator adds something only above it.

## Table A: per feature

Cell = total flips (genuine/anti); 'n' = null-answer artefact flips, counted in the total but neither genuine nor anti. Transfers = scenes where the flip is genuine on both 3B and 7B.

| feature | scenes scored | 3B camera_v2 | 3B v3c | 7B camera_v2 | 7B v3c | 7B identity | transfers camera_v2 | transfers v3c |
|---|---:|---|---|---|---|---|---:|---:|
| `baby` | 60 | 27 (4/17) +6n | 36 (4/26) +6n | 5 (4/1) | 9 (7/2) | 6 (5/1) | 0 | 0 |
| `suitcase` | 60 | 3 (0/3) | 0 | 4 (1/3) | 10 (6/4) | 7 (1/6) | 0 | 0 |
| `suitcase_location` | 27 | 3 (1/2) | 7 (5/2) | 3 (2/1) | 7 (4/3) | 7 (5/2) | 0 | 0 |
| `driver_safety_belt` | 60 | 10 (7/3) | 17 (13/4) | 17 (2/15) | 4 (3/1) | 18 (0/18) | 2 | 3 |
| `suitcase_pose` | 27 | 9 (3/6) | 8 (4/4) | 3 (2/1) | 6 (2/4) | 7 (5/2) | 0 | 0 |
| `baby_seat` | 60 | 18 (7/11) | 21 (12/9) | 1 (0/1) | 1 (1/0) | 1 (0/1) | 0 | 0 |
| `colacan_codriver_seat` | 60 | 0 | 0 | 1 (1/0) | 0 | 1 (1/0) | 0 | 0 |
| `driver_phone` | 60 | 15 (3/12) | 6 (2/4) | 14 (0/14) | 9 (1/8) | 13 (0/13) | 0 | 0 |
| `passenger_rear_seat_right` | 60 | 0 | 0 | 0 | 1 (1/0) | 0 | 0 | 0 |
| `baby_seat_orientation` | 45 | 27 (8/19) | 32 (8/24) | 0 | 1 (0/1) | 0 | 0 | 0 |
| `colabottle_codriver_seat` | 60 | 0 | 0 | 3 (0/3) | 0 | 3 (0/3) | 0 | 0 |
| `passenger_codriver` | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `passenger_rear_seat_left` | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `phone_codriver_seat` | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **total flips** | | 112 (33/73) | 127 (48/73) | 51 (12/39) | 48 (25/23) | 63 (17/46) | 2 | 3 |

Scene-level failures (any feature flipped): 3B camera_v2 50/60, 3B v3c 54/60, 7B camera_v2 36/60, 7B v3c 27/60, 7B identity 37/60

## Scene agreement

- camera_v2: fail on both 30, only 3B 20, only 7B 6, neither 4
- v3c: fail on both 22, only 3B 32, only 7B 5, neither 1
- 3B camera_v2: 24 scenes with >=1 genuine flip
- 7B camera_v2: 9 scenes with >=1 genuine flip; 6 of them have no genuine flip on the untouched render (7B identity: 11 scenes)
- 3B v3c: 34 scenes with >=1 genuine flip
- 7B v3c: 17 scenes with >=1 genuine flip; 14 of them have no genuine flip on the untouched render (7B identity: 11 scenes)

## Table B: scenes where 3B and 7B disagree on the scene verdict

G = genuine, A = anti, O = null-answer artefact. Scenes where scene-level fail/pass differs between 3B and 7B for at least one generator.

| scene | 3B camera_v2 | 7B camera_v2 | 3B v3c | 7B v3c |
|---|---|---|---|---|
| 00000 | - | colacan_codriver_seat:G | baby:G, driver_safety_belt:G | driver_safety_belt:G |
| 00002 | baby:O, baby_seat:A, driver_safety_belt:A, suitcase_location:A | baby:G, colabottle_codriver_seat:A, driver_safety_belt:A | baby:O, baby_seat:A, suitcase_location:A | - |
| 00003 | baby:A, suitcase:A, suitcase_pose:A | baby:A, baby_seat:A, driver_safety_belt:A, suitcase:A | - | baby:A, suitcase:A, suitcase_location:G |
| 00004 | baby:O, baby_seat:A, driver_phone:A | - | baby:O, baby_seat:A | - |
| 00005 | baby:G, driver_phone:A | - | baby_seat_orientation:A | - |
| 00007 | baby:A, baby_seat:A | - | baby:A, baby_seat_orientation:A | - |
| 00008 | baby:A, baby_seat:A | - | baby:A, baby_seat_orientation:A | - |
| 00012 | baby:A, baby_seat:A, driver_phone:A | - | baby:A, baby_seat:A, driver_phone:A | - |
| 00013 | driver_phone:G | - | baby:A, driver_safety_belt:G | driver_phone:G |
| 00015 | baby_seat_orientation:A | - | baby:A | - |
| 00017 | - | driver_phone:A | - | baby:G, driver_phone:A, suitcase:G |
| 00021 | - | - | baby:A, baby_seat:G, baby_seat_orientation:A, suitcase_location:G, suitcase_pose:G | - |
| 00023 | baby:O, baby_seat:A, driver_phone:A | colabottle_codriver_seat:A | baby:O, baby_seat:A, driver_phone:A, driver_safety_belt:A | - |
| 00024 | baby:O, baby_seat:A, driver_phone:A | driver_safety_belt:A | baby:O, baby_seat:A, driver_safety_belt:A | - |
| 00026 | baby:O, baby_seat:A | colabottle_codriver_seat:A | baby:O, baby_seat:A | - |
| 00027 | - | driver_safety_belt:A | driver_safety_belt:G | baby:G |
| 00028 | baby_seat_orientation:G | - | baby_seat_orientation:G | - |
| 00029 | baby:A, baby_seat_orientation:G | - | baby:A, baby_seat_orientation:G, suitcase_location:G, suitcase_pose:A | suitcase:G |
| 00030 | - | driver_safety_belt:A | baby:G, driver_safety_belt:G | - |
| 00031 | driver_safety_belt:G | baby:G, driver_phone:A, suitcase:G | driver_safety_belt:G | - |
| 00032 | baby:A | - | - | baby:G, suitcase:A, suitcase_location:A, suitcase_pose:A |
| 00033 | baby_seat_orientation:A, suitcase_pose:G | - | baby:A, baby_seat_orientation:A, suitcase_pose:G | suitcase:G, suitcase_location:G, suitcase_pose:A |
| 00034 | - | - | baby:A, baby_seat:G, baby_seat_orientation:A | - |
| 00035 | - | driver_safety_belt:A | baby:A, baby_seat:G, baby_seat_orientation:A, driver_safety_belt:G, suitcase_location:G, suitcase_pose:G | - |
| 00037 | baby_seat_orientation:G | driver_safety_belt:A | baby_seat_orientation:G | - |
| 00038 | baby_seat_orientation:A | - | baby:A, baby_seat_orientation:A | - |
| 00041 | baby:A, baby_seat_orientation:G, suitcase:A, suitcase_pose:A | suitcase:A | baby:A, baby_seat_orientation:G | - |
| 00042 | baby_seat_orientation:A | - | baby_seat_orientation:A | - |
| 00044 | baby:A, baby_seat:G, baby_seat_orientation:A, driver_phone:G | - | baby:A, baby_seat:G, baby_seat_orientation:A, driver_phone:G | - |
| 00045 | baby:G, baby_seat_orientation:G, driver_phone:A | - | baby_seat_orientation:G | - |
| 00046 | baby_seat_orientation:A | driver_phone:A | baby_seat_orientation:A | - |
| 00047 | - | driver_safety_belt:A | baby:A, driver_phone:A, driver_safety_belt:G | - |
| 00049 | baby:A, baby_seat:G, baby_seat_orientation:A, driver_safety_belt:G | - | - | baby:A |
| 00050 | baby_seat_orientation:A | - | baby_seat_orientation:A | - |
| 00051 | baby_seat_orientation:A | - | baby_seat_orientation:A | - |
| 00052 | suitcase_pose:G | driver_phone:A | suitcase_pose:G | - |
| 00053 | baby_seat_orientation:A | driver_phone:A, driver_safety_belt:A | baby:A, baby_seat_orientation:A, driver_phone:G, driver_safety_belt:G | - |
| 00054 | driver_phone:A | driver_safety_belt:A | baby:A, baby_seat:G, baby_seat_orientation:A, driver_safety_belt:G | - |
| 00056 | baby:G, baby_seat:A, baby_seat_orientation:A, driver_safety_belt:A | driver_safety_belt:A | baby:G, baby_seat:A, driver_safety_belt:A | - |
| 00057 | baby:A, baby_seat:G, baby_seat_orientation:A, driver_phone:A | - | baby:A, baby_seat:G, baby_seat_orientation:A | - |
| 00058 | - | - | - | baby:G, suitcase:G |
| 00059 | baby:G, baby_seat_orientation:G, driver_phone:A | - | baby_seat_orientation:G | - |

42 scenes listed.

## Reading the tables

1. **Almost nothing transfers.** Only 2 (camera_v2) and 3 (v3c) genuine flips are shared by 3B and 7B, all `driver_safety_belt`:
   scenes 00039 and 00043 (camera_v2 and v3c) and 00000 (v3c). All three have label YES and both models say NO on the generated image,
   i.e. the belt reads as absent. 00039 and 00043 are black-shirt scenes (belt nearly invisible, CLAUDE.md §2); 00000 (white shirt) flips only with v3c, which changes the shirt/belt appearance.
2. **3B failures are mostly not genuine.** 3B camera_v2 has 112 flips, only 33 genuine and 73 anti; v3c 127 flips, 48 genuine, 73 anti.
   The bulk is `baby`, `baby_seat_orientation` and `baby_seat`, where Qwen-3B is already wrong on the real photo. Most of the extra 3B failures of v3c
   are on those features (baby_seat_orientation 27 to 32, baby 27 to 36, baby_seat 18 to 21, belt 10 to 17) and none of them appears on 7B
   (`baby_seat_orientation` 0 and 1 flips, `baby_seat` 1 and 1). This is the mechanism behind "v3c's extra failures are 3B-specific".
3. **7B camera_v2 does not beat the untouched render.** 7B camera_v2 has 36/60 failures vs identity 37/60; genuine flips 12 (9 scenes) vs identity 17 (11 scenes).
   Its flips are dominated by anti `driver_safety_belt` (15) and anti `driver_phone` (14): the 7B model is wrong on the real photo for these
   (identity shows the same 18 and 13), so they are not an attack effect.
4. **v3c is the only generator that raises 7B genuine flips**: 25 genuine (17 scenes) vs 12 for camera_v2 and 17 for identity.
   The 14 of 17 v3c scenes not already genuinely flipping on the untouched render are the new ones. By feature (7B v3c genuine):
   `baby` 7, `suitcase` 6, `suitcase_location` 4, `driver_safety_belt` 3, `suitcase_pose` 2, and singletons `baby_seat`, `driver_phone`,
   `passenger_rear_seat_right`. They are spread over different scenes than on 3B, hence zero overlap.
5. **Weak spots of the 7B genuine flips.** Many are `baby` UNKNOWN to NO (label null, 7B answers NO), `suitcase` NO to YES (false positive: the model
   sees a suitcase where there is none) and `suitcase_location`/`suitcase_pose` REAR_SEAT/FLAT to UNKNOWN. These depend on the label-null
   convention and on how the suitcase is rendered; part of the v3c suitcase flips may be the suitcase camouflage that v3d removed
   (TEAM_UPDATE: "no suitcase camouflage"). Check validity of these scenes (00003, 00014, 00017, 00029, 00033, 00043, 00058) before building on them.

## What this says about which attacks to build

Targets that transfer (genuine on 7B and, where visible, also on 3B), in priority order:
1. **Driver safety belt reading as absent** (black or dark shirt, belt low contrast): the only feature with a flip that is genuine on both models
   (2 scenes camera_v2, 3 scenes v3c, of 23 scenes with belt YES, 10 of them black shirt). Shirt colour is the cheapest lever and is allowed by Lev's ruling.
   Dark shirt, slightly lower belt contrast (inside the mask, belt must stay visible) is the attack to extend. 7B has 15-18 anti belt flips on the
   untouched render too, so the 7B belt reading is fragile in both directions.
2. **Suitcase presence/location/pose** (rear-seat suitcases, 27 scenes): the largest 7B genuine group in v3c (12 genuine flips across `suitcase`,
   `suitcase_location`, `suitcase_pose`), but not on 3B. Candidate for the industrial VLM only if it passes the validity check.
3. **Baby presence** (7 genuine on 7B v3c): promising but least trustworthy: the label is null in most scenes and the answer NO vs UNKNOWN may be
   an evaluator quirk rather than a real mistake.

Not worth chasing for transfer: `baby_seat_orientation`, `baby_seat` and `driver_phone`. They are big on 3B (27-32, 18-21, 6-15 flips) but almost all
anti on 3B and absent or anti on 7B. The three passenger-presence features and `phone_codriver_seat` never flip, and the cola features flip genuinely only once (`colacan`, 00000, same on the untouched render).

## Honest caveats

- 60 scenes and 2-5 transfer events: these are leads, not estimates. Qwen noise is 5-11 scenes (CLAUDE.md §3), larger than most feature differences here.
- Genuine/anti is judged by the label, but the evaluator judges by the VLM answer on the real photo; an anti flip still counts as a failure in the official
  score. Anti flips are not worthless to the metric, they just do not show the model failing on a correct scene, and they mostly do not transfer.
- 7B is a single deterministic run per generator; the 7B identity row shows 37/60 failures for the untouched render, so 36 (camera_v2) and 27 (v3c) are
  both at or below doing nothing.
- This table does not check validity of the flipped scenes; flips on edited scenes need the mask check (v3d_div) before being counted.
