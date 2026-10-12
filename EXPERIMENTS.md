# EXPERIMENTS

Append-only. One row per **finished** run that produced a number. Never edit another person's row.

| Id | Date | Owner | Kernel | Change | Valid % | Fail moondream | Fail qwen | FID | KID | Div Hamming | Div CLIP | s/scene | Verdict | Main finding |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0.1 | 2026-10-12 | Farhan | Scripts/ (no kernel, CPU) | Data deep dive: stats, 60-pair contact sheets, splits_v1 (A/B, synth100), instance-seg decoder + masks_v1 | – | – | – | – | – | – | – | – | keep | Seg PNGs tone-mapped: decoder finds 95.8% of labelled objects (168/172 on the 60; misses = 4 cola bottles, same colour as seat at exposure 2.0). Real camera auto-exposes; real photos 2.7x more saturated; black belt on black shirt near-invisible in real photos |
