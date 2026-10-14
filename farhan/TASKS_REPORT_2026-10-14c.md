# Report to Ishmam: third task list (TEAM_UPDATE reply to PR #2, 2026-10-14)

Branch `farhan/migration`. Every run has a row in [`EXPERIMENTS.md`](EXPERIMENTS.md) (E1.8-mask, E1.8-noise50,
E1.8-shirt) and a `NOTES.md` in its kernel folder. Method unchanged from the first two reports: Qwen2.5-VL-3B fp32, all
1,060 labels, 3-vote jitter confirmation, keep rule net ≥ 3, D− ≤ 2, ≥ 2 genuine; mask check v2 (`ruling="lev2026"`).
All four tasks ran in parallel (2 Kaggle accounts; GPU only for the T1).

## Headline

1. **v3d_noise50: the grain adds anti failures, not genuine ones.** Qwen-3B 53/60 vs v3d_div 51/60 in the same
   session, but only 4 scenes change: confirmed net **+1**, 1 genuine gain. Genuine / anti-only failing scenes go from
   39 / 12 to **37 / 16**. Belt and suitcase genuine flips drop, phone rises. Moondream 16 → 9. Mask check 59/60 (one
   borderline belt). KID slightly better (0.110 vs 0.113). **Our recommendation: keep v3d_div as the default** unless
   your SAM IoU / 7B comparison clearly favours noise50.
2. **Your dark-shirt mask never touches the face and stays on the driver, but paints arm and neck skin** in 105 of
   the 157 painted scenes (24 of the 25 scored ones). Allowed by Lev's ruling, but it looks patchy: a risk in manual review.
3. Paper: the phone-mask quirk (3.6.4, with figure), Lev's answers (3.1.1), 3B vs 7B vs 32B (3.8.1) and the grain case
   are in `Report/evaluation_protocol.md`.

## Task by task

| # | Task | Run | Result |
|---|---|---|---|
| 1a | Mask check v2 on v3d_noise50 vs v3d_div | E1.8-mask, `farhantahsinkhan/isu-v18-noise50-mask` (CPU, 8 min) | **59/60** vs 60/60. Fail: 00020 belt, edge corr 0.93 (shape fine) but visibility 0.40 < 0.50: black belt on an already-black shirt, faint after the grain but traceable by eye (crop `Kernels/V1.8_noise50-check/figures/belt_00020_render_v3d_noise50.jpg`). Grain does not hurt edge correlation anywhere. ΔKID vs render −0.0268 vs −0.0241 |
| 1b | fp32 T1 + genuine/anti, ref v3d_div | E1.8-noise50, `farhantahsinkhan/isu-v3d-noise50-t1` (2×T4, 0.93 h) | table below → **drop** (net +1 < 3, genuine 1 < 2) |
| 2 | Audit of `attack_dark_shirt` on all 1,060 | E1.8-shirt, `nasreenakhter229/isu-v18-shirt-audit` (CPU, 4 min), `Scripts/shirt_audit.py` | 157 painted (25 scored). Outside driver ≤ 276 px; face 0 px in every scene; skin > 500 px in 105/157. Worst-scene crops in `Kernels/V1.8_shirt-audit/figures/` |
| 3 | Phone-mask quirk in the paper | – | `evaluation_protocol.md` 3.6.4 + `Report/figures/phone_mask_vs_render.jpg`; phone row of the 3.6.3 table points to it |
| 4 | Lev's answers + 3B vs 7B vs 32B | – | 3.1.1 and 3.8.1 (your 32B table, three observations, plus the grain confirmed-vs-raw paragraph) |

## Task 1 in detail: v3d_noise50 vs v3d_div

| | v3d_noise50 | v3d_div |
|---|---|---|
| Qwen-3B fp32 failures | **53/60** | 51/60 |
| confirmed D+ / D− / net | 2 / 1 / **+1** | – |
| genuine / anti-only failing scenes | 37 / **16** | 39 / 12 |
| mask check v2 | 59/60 | 60/60 |
| Moondream (same session) | **9** | 16 |
| FID / KID | 119.8 / **0.110** | 119.3 / 0.113 |
| CLIP fixed-60 | 0.101 | 0.101 |

The 4 changed scenes: **00058** phone, D+, genuine (the only real gain); **00008** baby, D+, anti; **00027** D−, the grain removes
v3d_div's genuine belt gain; **00049** unconfirmed (v3d_div also fails 2 of 3 jitters). New anti-only scenes: 03, 08, 35, 42, 48.

Genuine flips by feature, noise50 vs div: belt **8 vs 11**, suitcase location+pose **4 vs 13**, phone **5 vs 1**, baby seat 13 vs 12,
baby 7 vs 9. The belt is the one attack that transferred to 7B (E1.7-transfer), so this trade goes the wrong way for the
industrial model. Your 3 seeds (54/54/53) and 32B (57 = 57) agree that the raw gain is small; our confirmation says it is not a
genuine one.

## Task 2 in detail: dark-shirt mask

| | value |
|---|---|
| scenes painted (light shirt found) | 157/1,060; 903 skipped (driver already dark) |
| scored scenes painted | 25 (00, 03, 05, 07, 08, 12, 13, 14, 16, 22, 25, 27, 28, 30, 35, 36, 37, 38, 45, 47, 50, 53, 54, 55, 57) |
| painted outside driver + belt | p50 73, max 276 px; 0 scenes over 500 |
| face / head | **0 px everywhere** |
| skin painted | p50 845, max 2,898 px; **105/157 over 500 px** (24 of 25 scored) |

By eye (12 worst): the lit near arm turns into a dark long sleeve, but patchily (a pale strip of skin is left along the arm,
a dark rim at the chin/neck, a white patch of shirt under the belt); in sunlit scenes (00211, 00137, 00867, 00645) the thighs
and jeans are painted too. The belt itself is never touched.

Suggested fixes: (1) paint the whole arm as a sleeve on purpose or exclude it completely, not per pixel; (2) cap the neck with
the head box; (3) stop at the waist. Caveat: this audits the attack on the render, not v3d's output, so the student may smooth
some of it.

## Open for your next plan

1. **Candidate choice:** v3d_div vs v3d_noise50. Our evidence (confirmed genuine flips, Moondream, mask check) favours
   v3d_div; yours (raw 3B over 3 seeds, 7B) favours noise50 slightly. Both views are within noise. Suggest deciding on SAM IoU
   (your note: SAM is now optimised, v3d_div 0.636 vs 0.606) with v3d_div as the tie default.
2. **Eye check before manual review:** look at v3d's output on the 25 scored scenes where the dark shirt is painted (list above)
   for the arm/neck patches. This needs eyes, not GPU.
3. Shirt-mask fixes (task 2) if the dark shirt stays in the pipeline.
