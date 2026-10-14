# Report to Ishmam: second task list (TEAM_UPDATE "Farhan: your v3c checks, my verdicts, and v3d", 2026-10-14)

Branch `farhan/migration`. Every run has a row in [`EXPERIMENTS.md`](EXPERIMENTS.md) and a `NOTES.md` in its kernel
folder. Method as in the first report ([`TASKS_REPORT_2026-10-14.md`](TASKS_REPORT_2026-10-14.md)): Qwen2.5-VL-3B fp32,
all 1,060 labels, 3-vote jitter confirmation, keep rule net ≥ 3, D− ≤ 2, ≥ 2 genuine.

## Headline

**v3d_div is the best valid candidate on Qwen-3B, and the first one with no flagged gains.** 51/60 vs camera_v2 50/60,
passes our mask check on 60/60, and all 8 of its confirmed new failures are on clean scenes. It does not pass the strict
keep rule (5 lost failures), so on 3B it is a modest gain, not a clear win. Your full-precision 7B run decides.
Recommendation: v3d_div replaces v3c; drop v3cA_div.

## Task by task

| # | Task | Run | Result |
|---|---|---|---|
| 1 | What transfers to 7B | E1.7-transfer, `Kernels/V1.7_transfer-table/` | Only **driver_safety_belt YES→NO** transfers genuinely from 3B to 7B (00039, 00043; + 00000 for v3c). 7B genuine flips on v3c: baby 7, suitcase 6, suitcase_location 4, belt 3. Attack priority: belt via dark shirt > suitcase > baby. To redo with your full-precision 7B |
| 2 | Mask check fitted to Lev's ruling | E1.7-mask, `Kernels/V1.7_mask-check-v2/` | `validity_check.py` default is now `ruling="lev2026"` (driver: silhouette only; belt: visibility in its new surroundings; phone skipped). **Shared default changed; `ruling="v1"` reproduces old results.** Finding: the organisers' phone mask is a fixed ear blob in 34/39 phone scenes, so all our earlier phone flags were artefacts |
| 3 | 7B on our best clean edits | E1.7-7b, `Kernels/V1.7_proxy-edits/` | camera_v2 36/60; fabric 0.4 **30/60** (D+ 0, D− 6); relight 0.35 36/60 (D+ 4, D− 4). **Neither transfers; closed, negative.** Nothing to stack on v3d |
| 4a | Mask check on v3d_div | E1.7-mask | **v3d_div 60/60**, camera_v2 60/60, v3c 50/60, v3cA_div 49/60 (all remaining fails: suitcase; driver 05/58 to check by eye) |
| 4b/4d | fp32 T1 + genuine/anti on v3d_div (and v3cA_div) | E1.7-v3d, `Kernels/V3d_t1/` | table below |
| 4c | 7B on v3d_div | cancelled | you run it in full precision |
| 6 | Paper skeleton + evaluation protocol | `Report/README.md`, `Report/evaluation_protocol.md` | draft, open TODOs marked inside |

## Task 4: v3d vs v3c vs v3cA_div (ref = camera_v2)

| | v3c | v3cA_div | **v3d_div** | camera_v2 |
|---|---|---|---|---|
| Qwen-3B failures | 54/60 | 51/60 | **51/60** | 50/60 |
| confirmed D+ / D− / net | 8 / 1 / +7 | 6 / 3 / +3 | 8 / 5 / +3 | – |
| gains on mask-flagged scenes | 6 of 8 | 3 of 6 | **0 of 8** | – |
| mask check v2 pass | 50/60 | 49/60 | **60/60** | 60/60 |
| genuine / anti failing | 40 / 14 | 40 / 11 | 39 / 12 | 29 / 21 |
| FID / KID | 120.0 / 0.117 | 120.0 / 0.115 | **119.3 / 0.113** | 124.2 / 0.114 |
| CLIP fixed-60 | 0.094 | **0.106** | 0.101 | 0.102 |
| SAM (official mean) | 0.386 | 0.391 | 0.363 | 0.248 |

v3d_div gains: baby seat / baby (21, 34, 35, 40), belt (27, 30, 35, 47), suitcase (21, 35). Losses: 05, 08, 14, 18, 31.

## Open for your next plan

1. Your full-precision 7B on v3d_div vs camera_v2: does v3d keep its gains there (only the belt transferred so far)?
2. The 5 losses on v3d_div (05, 08, 14, 18, 31) are camera_v2 failures the GAN removes; a per-scene fallback to
   camera_v2 there would need a rule that does not use Qwen answers on the 60, or it is overfitting.
3. Belt via dark shirt is the one attack that transfers to 7B; it needs a real clothing mask (our colour-guess mask failed, E1.0-shirt-T0).
4. Looser belt/phone rule in the mask check: decision pending (see `Kernels/V1.7_mask-check-v2/NOTES.md`).
