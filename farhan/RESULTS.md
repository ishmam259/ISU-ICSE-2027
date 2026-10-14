# RESULTS

## In flight

<!-- each person edits only their own line -->
- Farhan: TEAM_UPDATE task 4 T1, fabric 0.2 / 0.4 stacked on v3c vs v3c (`farhantahsinkhan/isu-v3c-stack-t1`, main, 2x T4), pushed 2026-10-14

## Best scores (Track A objectives)

All on the 60 scored scenes, our eval template (Qwen2.5-VL-3B **fp32**, all 1,060 labels, flip confirmation). Updated
2026-10-14. "Clean" = passes our mask check (`validity_check.py`, masks_v2) on every scene or falls back.

| Objective | Kernel / experiment | Value | Notes |
|---|---|---|---|
| Failure rate (qwen), any | v3c (Ishmam) / E-v3c-3b | **54/60 = 0.900** | Ishmam's fp16 run: 56/60. **6 of its 8 confirmed gains over camera_v2 sit on objects our mask check flags** (suitcase, phone, belt): validity question open |
| Failure rate (qwen), clean | camera_v2 / E1.0-ref | 50/60 = 0.833 | 60/60 pass our mask check; no V1 edit beat it by the §4.3 rule (E1.0, E1.1) |
| Failure rate (Qwen-7B proxy) | camera_v2 / E1.6 | 36/60 | v3c only 27/60 (E-v3c-3c): v3c's failures do not transfer to the stronger VLM |
| Failure rate (moondream) | – | – | Not repeatable across sessions (E0.4); only compared within one run, never ranked |
| Realism (FID) | v11_right_cool_0.35 / E1.1 | **116.9** | KID 0.107. v3c 120.0, camera_v2 124.2, renders 133.2 |
| Realism (KID) | v10_shade_0.4 / E1.0 | **0.105** | FID 118.4, R_win 15/16. Costs Qwen failures (net −3) |
| Diversity (CLIP, fixed 60) | v11_right_cool / E1.1 | 0.110 | camera_v2 0.102, v3c 0.094. Hamming fixed at 0.2806 if all 60 fail (V0.1) |
| Efficiency (s/image) | v3c (Ishmam) | 0.15 | camera_v2 0.37, V1.0/V1.1 edits 1.3–1.8 (CPU, incl. guards). The evaluator divides by 60: ×17.7 |

## Submission log

| # | Date (UTC) | Kernel | What was submitted | Valid % | Fail rate | Realism | Diversity | s/scene |
|---|---|---|---|---|---|---|---|---|
