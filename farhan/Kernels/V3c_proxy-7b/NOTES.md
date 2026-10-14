# V3c_proxy-7b

Kaggle kernel `nasreenakhter229/isu-v3c-proxy-7b`, collected 2026-10-14 by Scripts/collect_t1.py.
Config: `{'candidate': 'v3c', 'ref': 'camera_v2', 'tier': 't1', 'regression': False, 'proxy': True}`; exit codes `{'gen': 0, 'proxy': 0}`; wall 0.52 h.

## V1.6 proxy: Qwen/Qwen2.5-VL-7B-Instruct@cc594898 (4-bit)

Pilot gate (unparseable real-photo answers <= 2): **PASS**

| Run | Failures | Unparseable real | Unparseable gen | New answers | s/answer |
|---|---|---|---|---|---|
| v3c | 27/60 | 0 | 0 | 60 | 28.3 |
| camera_v2 | 36/60 | 0 | 0 | 0 | 8.5 |

Cost: 28.3 s/answer -> 120 answers = 1.89 GPU-h on 2x T4 (stop condition: > 1 GPU-h -> drop)
