# EXPERIMENTS

Append-only. One row per **finished** run that produced a number. Never edit another person's row.

| Id | Date | Owner | Kernel | Change | Valid % | Fail moondream | Fail qwen | FID | KID | Div Hamming | Div CLIP | s/scene | Verdict | Main finding |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0.1 | 2026-10-12 | Farhan | Scripts/ (no kernel, CPU) | Data deep dive: stats, 60-pair contact sheets, splits_v1 (A/B, synth100), instance-seg decoder + masks_v1 | – | – | – | – | – | – | – | – | keep | Seg PNGs tone-mapped: decoder finds 95.8% of labelled objects (168/172 on the 60; misses = 4 cola bottles, same colour as seat at exposure 2.0). Real camera auto-exposes; real photos 2.7x more saturated; black belt on black shirt near-invisible in real photos |
| E0.2 | 2026-10-12 | Farhan | V0.2b_eval-harness-live | Official evaluator on Kaggle 2xT4, pinned models, live logs; smoke on 5 untouched renders | – | 0.60 (3/5) | 1.00 (5/5) | – | – | – | – | – | keep | Harness works; Qwen fp16 OK on T4. Qwen right on renders, wrong on real photos: failures come from the real side; 1 parse error = auto-failure. ~33 s/scene Qwen, 7 s/scene SAM |
