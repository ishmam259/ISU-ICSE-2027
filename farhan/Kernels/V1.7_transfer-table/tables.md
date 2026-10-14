## Table A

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

## Table B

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
