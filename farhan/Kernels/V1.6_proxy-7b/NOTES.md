# V1.6_proxy-7b

Kaggle kernel `nasreenakhter229/isu-v1-6-proxy-7b`, collected 2026-10-13 by Scripts/collect_t1.py.
Config: `{'candidate': 'identity', 'ref': 'camera_v2', 'tier': 't1', 'regression': False, 'proxy': True}`; exit codes `{'gen': 0, 'proxy': 0}`; wall 1.71 h.

## V1.6 proxy: Qwen/Qwen2.5-VL-7B-Instruct@cc594898 (4-bit)

Pilot gate (unparseable real-photo answers <= 2): **PASS**

| Run | Failures | Unparseable real | Unparseable gen | New answers | s/answer |
|---|---|---|---|---|---|
| identity | 37/60 | 0 | 0 | 120 | 37.0 |
| camera_v2 | 36/60 | 0 | 0 | 60 | 26.1 |

Cost: 33.3 s/answer -> 120 answers = 2.22 GPU-h on 2x T4 (stop condition: > 1 GPU-h -> drop)
