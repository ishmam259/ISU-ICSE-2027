# V1.7_proxy-edits

Kaggle kernel `nasreenakhter229/isu-v17-proxy-edits`, collected 2026-10-14 by Scripts/collect_t1.py.
Config: `{'candidate': ['v10_fabric_0.4', 'v11_right_cool_0.35'], 'ref': 'camera_v2', 'tier': 't1', 'regression': False, 'proxy': True}`; exit codes `{'gen': 0, 'proxy': 0}`; wall 0.87 h.

## V1.6 proxy: Qwen/Qwen2.5-VL-7B-Instruct@cc594898 (4-bit)

Pilot gate (unparseable real-photo answers <= 2): **PASS**

| Run | Failures | Unparseable real | Unparseable gen | New answers | s/answer |
|---|---|---|---|---|---|
| v10_fabric_0.4 | 30/60 | 0 | 0 | 45 | 28.2 |
| v11_right_cool_0.35 | 36/60 | 0 | 0 | 59 | 25.4 |
| camera_v2 | 36/60 | 0 | 0 | 0 | 5.7 |

Cost: 26.6 s/answer -> 120 answers = 1.77 GPU-h on 2x T4 (stop condition: > 1 GPU-h -> drop)

## Per-scene vs camera_v2 (7B, single pass, no jitter confirmation)

| Run | Failures | D+ | D- | Gains (flipped features) |
|---|---|---|---|---|
| v10_fabric_0.4 | 30/60 | 0 | 6 (01, 14, 16, 22, 47, 53) | – |
| v11_right_cool_0.35 | 36/60 | 4 | 4 (01, 11, 16, 26) | 04 phone, 13 phone, 29 baby/baby seat, 33 suitcase |

**Verdict (TEAM_UPDATE 2026-10-14 task 3): neither edit beats camera_v2 on 7B.** Fabric loses 6 failures; relight is net 0
(its 4 gains are within 7B single-pass noise). Same pattern as on Qwen-3B (E1.0, E1.1): our realism edits are not attacks.
