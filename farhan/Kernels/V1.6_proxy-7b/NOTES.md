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

## Interpretation (2026-10-14)

- Pilot gate passes: 0/60 unparseable real-photo answers with fp32 compute on 4-bit weights.
- The 7B model is far from saturated (36–37/60 vs Qwen-3B 50/60), so it can show transfer of new failures.
- Cost 2.2 GPU-h per 120 answers (stop condition > 1 GPU-h) → not a routine check; used once for v3c (E-v3c-3c),
  where it reversed the ranking (v3c 27 vs camera_v2 36). Its cache (`reports/qwen7b4_cache.json`) holds the real-photo
  and camera_v2 answers, so a new candidate costs only 60 answers (~30 min).
