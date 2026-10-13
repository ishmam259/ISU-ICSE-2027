# PLAN V1: planner review

Reviewed 2026-10-13 by the planner agent. Draft reviewed: `Plans/PLAN V1.md` at commit `5d4a52c`. That file has **not**
been edited. Farhan's fixed constraints are not reopened here: next phase only, no schedule, split by method family,
Ishmam's two accounts, belt-contrast edits out, Qwen primary with Moondream as a guardrail, Kaggle T4 only.

Checked against: `CLAUDE.md`, `Competition Info.md`, starter kit `track_a/` (`track_a_metrics.py`, `evaluator_cli.py`,
`README.md`, `test/example_custom_translator.py`), the starter-kit `README.md`, `PLAN V0.md`, `Research Papers/NOTES.md`,
`EXPERIMENTS.md`, kernel NOTES (V0.0, V0.2c, V0.2d, V0.3 + V0.3b), the V0.4 short-run reports, and `Scripts/validity_check.py`
and `Scripts/translator.py`. V0.4b had no results yet.

## Measurements I ran for this review

All were read-only and on the local CPU. The scripts are in the session scratchpad, not in the repo.

| # | What | Result | Source data |
|---|---|---|---|
| M1 | Qwen pass sets, identity (E0.2d) vs V0.4 short | Identity passes 00000, 06, 17, 27, 30, 31, 34, 35, 47, 58 (A 6 / B 4). **V0.4 passes 00000, 17, 21, 27, 30, 34, 35, 40, 47, 58 (A 5 / B 5)**. 06 and 31 went pass→fail, 21 and 40 went fail→pass. Real-photo answers were identical in 60/60 | `V0.2d.../report_qwen32_identity60_full_prompt.json`, `V0.4.../report_fail60_qwen32.json` |
| M2 | Moondream and Qwen pass sets intersected (identity) | Moondream passes 12. **Only one scene (00030) passes on both** | `V0.0_identity/output/reports/report_moondream_60.json` |
| M3 | Failures split into "genuine" and "anti" | In both runs: 50 failures. 40 have at least one flipped feature where our image's answer is **wrong vs the label**. **10 fail only because Qwen is wrong on the real photo and right on our image** ("anti" failures). Scenes with a genuine flip on a feature Qwen gets right on the real photo: **24/60 in both runs** (A 11 / B 13), but 14 scenes differ between the two runs (7 in, 7 out) | M1 reports + `labels/` |
| M4 | What the 10 identity-passing scenes contain | 00017, 27, 30, 31: driver only (± phone ± belt). **00027 and 00030: a belted driver and nothing else.** Belt YES in 6/10. Baby seat in 3 (34, 35, 47), suitcase in 2 (06, 35), co-driver objects in 2 (00, 58) | `labels/` |
| M5 | V0.4 per-image official SAM | mean 0.249, **min 0.138**, p95 0.328, max 0.365. **10/60 above 0.30**, 30/60 above 0.25, **0/60 at or below 0.10** | `V0.4.../reports/sam60.json`, `log_sam60.txt` |
| M6 | V0.4 R_win 13/16, metric by metric | Several "wins" are at noise level: correlation 0.62842 vs 0.62838, PSNR 13.005 vs 12.992, MSE 3267 vs 3293. Losses: NMI, IS. exact_match is 0 vs 0 (always a tie) | `V0.4.../reports/realism60.json` |
| M7 | **masks_v1 class swap** | **61/1,060 scenes** have a `driver_seatbelt` (class 5) mask of 59.5k–60.3k px, larger than the driver mask (26k–38k). Five of them are scored scenes: **00036 (B), 00037 (A), 00048 (B), 00053 (B), 00056 (A)**. Overlays of 00036, 00053 and 00078 show the **whole driver labelled as belt, the baby seat labelled as driver**, and class 13 (baby seat) only as speckles. All have belt YES and a baby seat | `Processed Dataset/masks_v1/*_mask.png` |
| M8 | Object mask sizes on the 60 | driver_phone 290–646 px, cola can 545–575 px, suitcase ≥ 1,233 px. All are above `MIN_PX = 150`, so `validity_check.py` sees them | masks_v1 |
| M9 | T1 cost (V0.4 short log) | fail60 982 s (60 uncached images, Qwen fp32 over 2×T4), sam60 670 s, realism 138 s, total wall 1,917 s ≈ 0.53 h. **"full" mode runs SAM on the 60 only** (`Kernels/V0.4_camera-match/run.py:318`) | V0.4 logs |

---

## 1. Verdict: **approve with changes**

These parts are sound and should stay: the structure, the ownership split, the entry conditions, one shared evaluation
template, the fallback-to-camera design, the belt rule, the private-by-default hygiene and the git workflow.

Four things must change before V1.0 runs:
1. The failure decision rule (§4.3.2 and the V1.0 threshold) is partly undefined. Its threshold can be passed by Qwen
   noise alone (about 1 time in 3 per family, est.).
2. One validity rule (per-image SAM ≤ 0.30) rejects the reference generator itself.
3. The masks that V1.0 targeting and `validity_check.py` depend on have a systematic class swap in 5 of the 60 scored
   scenes.
4. The largest external risk is not named. The organisers' own example validator uses SAM ≤ 0.1, and 0/60 camera_v1
   images meet that.

All four can be fixed in the text without changing the scope, the split or Farhan's constraints. Fixing them adds about
3–4 GPU-h (est.). Cutting T2 diversity runs saves about 2 GPU-h.

---

## 2. Errors (against measured numbers or the evaluator code)

| # | Where in PLAN V1 | What it says | What is true | Evidence |
|---|---|---|---|---|
| E1 | §3.3 item 4 | "per-image official SAM ≤ 0.30 (the worst valid V0.3 edits sit at 0.26–0.28)" | 0.26–0.28 are **means** (noise σ8 0.273, JPEG q70 0.260, blur r2 0.283). Per-image maxima of valid edits reach 0.32–0.54. **camera_v1 has 10/60 images above 0.30.** So the rule rejects the fallback image itself, and "fallback to camera_v2" cannot repair it | M5; V0.3 NOTES tables (max column) |
| E2 | §0 row 2, V1.0 success threshold | Failure targets = "the 10 baseline-passing scenes" (identity) | The reference is camera_v2, and its pass set is different. V0.4 already swapped 4 of them (06 and 31 out, 21 and 40 in; the split becomes A 5 / B 5, not 6/4). Targets must be **ref's** pass set, measured at entry | M1 |
| E3 | §4.3.2 | A gain counts if "the flip holds on both Qwen and Moondream or on Qwen in both halves" | (a) Each scene is in one half only, so "both halves" is undefined for a single flip. (b) Only **one** scene (00030) passes on both VLMs at identity, so the Moondream branch is almost empty. (c) Requiring Moondream agreement, and the V1.0 condition "Moondream not lower by > 5", make Moondream a co-decider or a veto. That contradicts CLAUDE.md §3 and the PLAN V0 update of 2026-10-12 ("a warning sign, not a veto") | M2; CLAUDE.md §3 |
| E4 | V1.0 success threshold | "no scene of the 50 flipping back to pass more than ref does" | Ref compared with itself has 0 flips, so this means **zero tolerance**. With no targeted change at all, V0.4 vs identity flipped 2 of 50 back to pass. As written, V1.0 fails on noise | M1 |
| E5 | §3.2 T2; V1.1 and V1.2 thresholds | CLIP diversity measured "(T2)" on all 1,060 | The official CLIP diversity uses only the **failing scenes among the 60** (`evaluator_cli.py:226-233`, `track_a_metrics.py:299-302, 387-404`). It can be computed at T0 on CPU (CLIP ViT-B/32, 60 images). T2 adds nothing to it | evaluator code |
| E6 | §3.1, §3.3, V1.0, V1.4 | Masks (`masks_v1`) are treated as reliable | **Class swap in 61/1,060 scenes, 5 of them scored** (M7). In those scenes: (a) the "belt" region is the whole driver, so `validity_check.py` cannot see a belt fading; (b) V1.0(a)'s baby-seat dimming cannot find the baby seat; (c) the calibration ladder erases the wrong regions. The 95.8% presence score cannot detect this because every class is "present" | M7 overlays |
| E7 | §3.2 T2 ("~1 GPU-h"), §3.3 | "validity on all 1,060" | Only our own check runs on 1,060. **Official SAM is never run on 1,060** (V0.4 full mode: `sam60` only, `run.py:318`), but the organisers compute it on all 1,060 (PLAN V0 §2.1). SAM on 1,060 costs about 1,060 × 11 s ≈ 3.2 GPU-h on one GPU, or about 1.6 h wall across both (est., from E0.3 timing). T2 has no cost line for it | M9; E0.3 NOTES |
| E8 | §3.3 item 3 | L_min "calibrated on the darkest real photos" | The real camera auto-exposes, so photo means are 88–98 in every lighting setting (CLAUDE.md §2), and photo and render are not pixel-aligned (gray correlation 0.64, PLAN V0 §2.3). No object regions exist in the photos without hand-marking. The rule cannot be built as written | CLAUDE.md §2 |
| E9 | V1.3 threshold vs §4.1 | Success = KID ↓ ≥ 10% or R_win ≥ 10/16 vs ref; expected gain "FID −3 to −8%" | The plan's own estimate is below its own bar. The cited evidence (paper NST: FID −4.8%) is smaller than what camera_v1 already gained (FID 133.2 → 124.2, −6.8%, E0.4). WCT2 mostly transfers colour statistics, which camera_v2's LUT already covers. This is an inconsistency, not a wrong number | §4.1; ISU-Test §5.1 |
| E10 | §5 step 1 | Base dataset "(public on Kaggle)" | CLAUDE.md §8 calls it a "private dataset", and §6 says datasets are pushed private. One of the two is out of date. Fix whichever is wrong; a private dataset can be shared with Ishmam's accounts instead | CLAUDE.md §6, §8 |
| E11 | §4.3.3, V1.0/V1.1 "R_win vs ref ≥ 7/16" | R_win vs ref used as a realism guard | Effective maximum is 15, because exact_match is always a tie. For a local edit that touches about 5–15% of the pixels, most of the 16 metrics move by amounts like those in M6, so R_win vs ref is close to a coin flip. KID at n = 30 (one half) uses `subset_size = min(50, n) = 30` (`image_metrics_utils.py:530`), so all 20 subsets are identical and `kid_std` means nothing. FID at n = 30 has a rank-deficient covariance | M6; kit code |

Checked and correct in §0: 50/60 (E0.2d); 4 swaps and FID 124 vs 133 (E0.4); SAM 0.038 / 0.074 / 0.260 / 0.283 / 0.249
(E0.3, E0.3b); tie-break weights 0.3 / 0.4 / 0.3 (`track_a_metrics.py:435`); CLIP 0.079 (E0.0); 0.39 s/scene (V0.4
`generation_times.json`); the GPU total of 14.0 (sum of the table).

---

## 3. Gaps and risks

**R1. The failure rule cannot separate signal from noise (statistics).** The null flip rate of a passing scene is about
20% (est.): V0.4 vs identity flipped 2 of 10 with no targeted edit, and E0.3 saw 12–26% pass/fail changes under
invisible edits. With n = 10 and p = 0.2:
- P(≥ 3 flips by chance) ≈ 0.32, P(≥ 4) ≈ 0.12, P(≥ 5) ≈ 0.03.
- With 5 V1.0 families, each judged against "≥ 3", the chance that **at least one family passes on noise alone** is
  about 1 − 0.68^5 ≈ 0.85 (est.; the "≥ 1 in each half" condition lowers it somewhat).
- With 4–6 targets per half, "≥ 1 in each half" is close to a coin flip.

30/30 halves do not help failure decisions. Halves are needed only for parameters fitted to the real photos (realism);
failure strengths should not be tuned at all (edit 1).

**R2. The Qwen ceiling is lower than 10, and part of it does not transfer.**
- 00027 and 00030 contain nothing but a belted driver. With belt edits out, they can only flip through a hallucination,
  so the realistic Qwen ceiling is about 8.
- On 6 of the 10 passing scenes, Qwen's answer on the **real photo is already wrong** vs the label (for example, 00000
  misses the co-driver phone and bottle). Edits that make objects *more* visible (V1.0(b) glare, (d) screen glow) can
  "fail" these scenes by making Qwen **right** on our image.
- 10/50 current failures are of this "anti" type (M3). They depend on Qwen's mistakes on the real photo, so they are
  unlikely to carry over to a stronger industrial VLM.
- **Genuine failures** (our image wrong vs the label on a feature Qwen gets right on the photo) leave far more headroom:
  24/60 now, 36 to gain. They are also noisy (7 in / 7 out between identity and V0.4). Recommendation: use this as a
  second, unsaturated failure signal, and classify every flip as genuine or anti.

**R3. The organisers' example SAM threshold.** `test/example_custom_translator.py:271` defaults `max_semantic_drift`
to 0.1 per image (`:301-302`). The evaluator notebook says "no pass/fail threshold is applied" (cell 2), and the website
says invalid scenes "won't score".
- **0/60 camera_v1 images are ≤ 0.10** (M5).
- Even pure brightness ×0.8–1.2 has p95 of 0.09–0.12 and a maximum of 0.15–0.32 (V0.3).
- If the organisers apply 0.1, every JPEG/noise/blur camera model is invalid on almost every image.

This is the single largest risk to V1, because every V1 family sits on camera_v2. The email asking about it (draft
question 4) has not been sent. PLAN V1 §8 lists it, but nothing in the plan hedges against it.

**R4. Validity is calibrated on the wrong kinds of edit.** The `validity_check.py` thresholds come from V0.3: global
valid edits vs gross invalid ones (erase, shift, belt_to_shirt). V1's risks are local and graded: shadow, glare, texture
next to small objects. The checks also compare against the **raw render** after camera_v2 has run last, so camera blur
and noise eat the edge_corr margin before a family adds anything. Expected effect: false fallbacks (texture swaps next
to objects) and missed fades (strong glare that lowers contrast while keeping edges).

**R5. Belt contrast can come in by proxy.** Belt YES is true in 6 of the 10 identity-passing scenes. Shirt prints (V1.0(c))
and dimming or shadow over the driver both change belt visibility without being "belt edits". Farhan's rule needs an
operational test, otherwise it can be broken without anyone noticing.

**R6. Rule risks not yet in the organiser email:**
- *"interior look and feel"*: allowed variations must "not modify the underlying scene geometry, semantic structure and
  interior look and feel" (starter-kit `README.md:63`). This is a risk for V1.0(c) seat-fabric swaps and for V1.4
  diffusion of the cabin.
- *Clothing colour*: the README says CLIP diversity "captures changes such as clothing colour and style" (`README.md:160`),
  but the feature schema marks t-shirt colour as must-preserve for Track A (`Competition Info.md:84`). The plan's
  conservative choice (keep the colour class) is right until the organisers say otherwise, but the question is worth
  asking: it is the most direct CLIP lever.
- *"realistic"*: models are allowed "provided that the resulting scenes are realistic" (README FAQ line 275). Painted
  soft shadows with no occluder, or glare with no light source, may fail the manual review (`README.md:196`).

**R7. Hidden test set.** Evaluation is on "the base dataset plus a hidden testset" (`README.md:36`, `:191`). On hidden
scenes the seg decoder has to run **inside the generator**. Its time counts toward efficiency, and the colour table is
calibrated per exposure (masks_v1 README). The plan assumes precomputed `masks_v1`. Two things are missing: a graceful
fallback (decoder sanity check fails → camera-only path) and generation time that includes decoding and the checks.

**R8. Efficiency accounting.** The CLI divides `total_seconds` by **executed scenes (60)**, not by generated images
(`evaluator_cli.py:238-241`, `track_a_metrics.py:407-415`). So 1,060 images at 0.39 s report as about 6.8 s/scene. Every
EXPERIMENTS row should report both numbers (PLAN V0 §3.2 did; V1 §3.4 dropped it). Efficiency is a full Pareto axis
(`README.md:161`, `:163`), and the classical stack is our strongest card there. A per-image time budget for C1 protects
it.

**R9. No regression test for the evaluation template.** `Kernels/_eval_template/` is new code, and two people will run it
on four accounts. Its first run must reproduce E0.2d (identity 50/60, same per-scene flags) and E0.4-short (50/60,
R_win 13/16, SAM 0.249). This is almost free, because all those Qwen answers are already cached.

**R10. GPU is not the binding constraint; people's time is.** The plan uses about 14–20 GPU-h against roughly 4 accounts
× ~30 GPU-h/week (est.; `KAGGLE_RUN_GUIDE.md:62`). Spending a few GPU-h on replicates to beat Qwen noise is cheap. Losing
a week to a false positive is not.

**R11. Eyeball coverage.** In V1.5(b), 30 random + 20 lowest out of 1,060 images may include few of the 60 scored scenes.
Those 60 decide the score and are what a manual reviewer looks at first. Ishmam also reviews his own V1.3/V1.4 outputs,
so the second pair of eyes is missing exactly there.

**R12. V1.6 comes too late to inform decisions.** Qwen is saturated (83%) and the final failure rate is decided by an
unseen VLM. A third VLM is the only unsaturated failure signal we can get. Its **baseline** (identity and camera_v2
failure, and whether its real-photo answers parse) is what makes it useful, and P2 "after V1.0" never produces it. By
Farhan's split, evaluation belongs to F. If F has no capacity, I can run it, but that is Farhan's call.

**R13. Kaggle accounts.** Not reopening the constraint. Kaggle's terms allow one account per person, and the §7 wording
("accounts that are their own") does not remove that risk. Practical mitigation: the Qwen/Moondream answer caches and
generated sets should never exist only on a secondary account. Mirror them to the repo or a dataset within the 15-minute
rule in §5.

**R14. SD1.5 practicalities missing from V1.4.**
- 540 is not divisible by 8: pad to 544 and crop back.
- The provided "canny" is anti-aliased Freestyle lines, not Canny edges: compare it with OpenCV Canny on the render.
- The provided depth is normalised per image: check that near is bright, as ControlNet-depth expects.
- `runwayml/stable-diffusion-v1-5` was taken down from HF in 2024: use the `stable-diffusion-v1-5/stable-diffusion-v1-5`
  mirror and pin the commit. The licences (CreativeML OpenRAIL-M; ControlNet v1.1) go into MODELS.md.
- Compositing protected masks back needs feathering and a halo check.

---

## 4. Suggested edits (prioritised)

Each edit gives: **section** → what the draft says now → proposed change → reason.

1. **§4.3.2 and the V1.0 success threshold → replace the failure rule** (P0 blocker).
   - *Now:* ≥ 3 of the 10 passing scenes fail, ≥ 1 in each half; the flip must hold on Qwen + Moondream or "in both
     halves"; no scene of the 50 may flip back; Moondream may not drop by > 5.
   - *Proposed:*
     - (a) Each family's strengths (1–2 settings) are **chosen at T0 on validity + realism only**, never on Qwen.
     - (b) Failure is scored **once on all 60** at T1, against ref. Report D+ (ref-pass → cand-fail) and D−
       (ref-fail → cand-pass).
     - (c) **Flip confirmation**: in the same kernel, re-score every changed scene on 2 imperceptibly jittered copies
       (±1 LSB, two seeds) of both candidate and ref. A flip counts if it holds in ≥ 2 of 3 copies on both sides.
       Cost: about 4–8 changed scenes × 4 images × 16 s ≈ 5–10 min (est.).
     - (d) Keep the family if confirmed D+ − D− ≥ 3, confirmed D− ≤ 2, **and** at least 2 confirmed D+ flips are
       *genuine* (our answer wrong vs the label) on features tied to objects the family edited.
     - (e) Also report the confirmed change in genuine-failure scenes (M3, headroom 36) as supporting evidence.
     - (f) Moondream: report it; a drop > 5 triggers a look at the images and a note, **never a veto**.
   - *Reason:* E2, E3, E4, R1, R2. This uses all 60 scenes, removes the undefined clause, follows Farhan's
     guardrail-only rule, and brings the false-positive rate down from about 0.3 to a few percent per family (est.).

2. **§0 entry conditions → add "masks_v2: class-swap audit and fix"** (F, CPU, before V1.0 and V1.5) (P0 blocker).
   - *Now:* not in the plan.
   - *Proposed:*
     - Add sanity rules: belt px ≤ 0.3 × driver px; a labelled baby seat ≥ 3,000 contiguous px of class 13; driver
       centroid inside the driver-seat zone.
     - Re-decode the 61 flagged scenes.
     - Eyeball overlays of all 60 scored scenes.
     - Fix the masks_v1 README. It says the 4 bottles cannot be masked, yet 00000, 02, 23 and 26 now carry 2.4k–2.7k px
       of class 10, and 00000's overlay looks right.
     - Re-run `validity_check.py calibrate` afterwards.
     - At generation time: if the sanity check fails, take the camera-only path for that scene (R7).
   - *Reason:* E6, M7.

3. **§3.3 item 4 and the §0 entry rule for camera_v2 → make the SAM rules relative, and hedge the 0.1 risk.**
   - *Now:* per image ≤ 0.30; mean ≤ ref + 0.05; camera_v2 = lowest SAM with R_win ≥ 12/16.
   - *Proposed:*
     - Per image: SAM(candidate) ≤ SAM(camera_v2) + 0.10. Keep mean ≤ ref + 0.05.
     - Every report adds **"% images with SAM ≤ 0.10"**.
     - Choose camera_v2 from V0.4b by **half-B** R_win (the LUT is fitted on A).
     - Keep the V0.4b `colour_only` variant as a pinned **camera_safe** reference, so any V1 family can be rebuilt on
       it in one flag flip if the organisers apply 0.1.
     - Run official SAM on all 1,060 **once**, for C1 only, across both GPUs (about 1.6 h wall, est.).
   - *Reason:* E1, E7, R3.

4. **§3.3 items 1–3 → measure each family's change against camera_v2(render), and calibrate on V1's own edit types.**
   - *Now:* checks against the raw render; thresholds from V0.3; L_min from "the darkest real photos".
   - *Proposed:*
     - The check compares the generated image with camera_v2 applied to the render with the **same seed**. That isolates
       the family's own change. Camera_v2 vs render is checked once, on all 1,060.
     - V1.5(a) builds a **graded ladder per V1 family** (strength from 0 up to "object unrecognisable") on about 20
       scenes. Ishmam labels where each object stops being recognisable, and τ is set per object class.
     - L_min becomes relative: object luminance ≥ 0.5 × its camera_v2 luminance (est.; calibrate on the ladder), plus
       contrast_keep ≥ τ.
   - *Reason:* E8, R4.

5. **§3.2, V1.1 and V1.2 → compute CLIP diversity at T0 on CPU; T2 only for C1.**
   - *Now:* "CLIP diversity of failing images" at T2; V1.2 runs T2 for the best two λ.
   - *Proposed:* compute CLIP on CPU over **two fixed stem sets**: all 60, and ref's failing set. A fixed set removes
     the noise of which scenes happen to fail. The official value (the candidate's own failing set) comes from T1. T2
     runs only for the assembled C1.
   - *Reason:* E5. Saves about 2 GPU-h and a Kaggle round-trip per λ.

6. **V1.0 definition → targets, ceiling, belt-by-proxy guard, physical plausibility.**
   - *Now:* targets = identity's 10; families (a)–(e) include shirt prints and painted shadows.
   - *Proposed:*
     - Target set = camera_v2's pass set, measured in the entry T1 run. State the ceiling (about 8 on Qwen).
     - **Belt guard**: while the email is unanswered, `driver_seatbelt` contrast_keep vs camera_v2 must stay ≥ 0.9
       (est.; this turns Farhan's rule into a test).
     - Drop shirt prints (§5).
     - Shadows come from depth-based occluders and glare from a plausible source direction (window normal from depth),
       not painted blobs.
     - Calibrate the levels of (a) and (b) on region statistics pooled from half-A real photos (rear-zone luminance
       ratio, how often specular highlights appear). Edits then move *toward* the photos.
   - *Reason:* E2, R2, R5, R6. "Data first" (CLAUDE.md §5.1).

7. **§4.3.3 → realism decisions by non-inferiority with a paired bootstrap.**
   - *Now:* R_win vs ref ≥ 7/16; KID within 10% on 30-image halves.
   - *Proposed:*
     - Primary measure: ΔKID vs ref with a **paired bootstrap over scenes** (≥ 200 resamples, Inception features cached,
       CPU), as in PLAN V0 §3.3.
     - Non-inferior means the 90% CI upper bound of ΔKID is ≤ +5% of ref (est.).
     - R_win is reported with a tolerance: a metric counts as a win or loss only beyond 1% relative.
     - FID only on all 60, never on halves.
   - *Reason:* E11, M6.

8. **§8 open items → add three questions to the organiser email** (Farhan decides whether and when to send).
   - *Now:* the email covers belt, local lighting, labels, the SAM threshold and real photos.
   - *Proposed:* add (i) whether seat and interior **texture** changes are allowed given "interior look and feel"
     (`README.md:63`); (ii) whether **clothing colour** may change, given that `README.md:160` cites it as a diversity
     example while the schema marks it must-preserve; (iii) whether efficiency divides by 60 or by 1,060. Mark the SAM
     question as the most urgent, because V1's base layer depends on it.
   - *Reason:* R3, R6, R8.

9. **§3.2 → regression test for the evaluation template** (entry condition, F).
   - *Now:* the template is "derived from V0.4 run.py"; no acceptance test.
   - *Proposed:* the first run must reproduce E0.2d (50/60 and identical per-scene flags) and E0.4-short (50/60,
     R_win 13/16, SAM 0.249) exactly from the caches. Pin the cache-merge rule across accounts (key = image hash +
     prompt).
   - *Reason:* R9. About 0.3 GPU-h (est.).

10. **V1.6 → raise to P1 and run early as a baseline.**
    - *Now:* P2, after V1.0, on the best outputs only.
    - *Proposed:*
      - Pilot gate: ≤ 2/60 unparseable real-photo answers. Watch for fp16 overflow, as with Qwen-3B.
      - Then score identity and camera_v2 on the 60 with real answers cached, then the V1.0 survivors.
      - Owner F by the split (evaluation), unless Farhan moves it to I.
      - Cap 1.5 GPU-h.
    - *Reason:* R12. If the proxy's baseline failure is well below 83%, it is the better decision signal for "does a
      gain transfer".

11. **V1.3 → P1, behind V1.4 and V1.5; one round; consistent bar.**
    - *Now:* P0, 2 rounds, KID −10% vs an expected −3 to −8%.
    - *Proposed:* P1 with one round. Keep the bar, and state honestly that it is expected to fail. Avoid double colour
      correction: either camera_v2 with the LUT off, or a style reference made of LUT-matched photos.
    - *Reason:* E9. It frees Ishmam's time for V1.5, which guards the hard gate.

12. **V1.4 → practical notes and a concrete blind test.**
    - *Now:* "looks more photographic … in a blind side-by-side".
    - *Proposed:*
      - Add the R14 notes (pad to 544, canny source, depth orientation, model mirror and pins, feathered composite).
      - Blind test = ≥ 10 pairs, left/right randomised, Farhan prefers the diffusion output in ≥ 8.
      - Report s/img including model load. My estimate is 3–6 s/img on T4 at strength 0.35 × 15 steps (about 5 actual
        denoising steps, 2 ControlNets); measure it.
    - *Reason:* R14; makes the go/no-go repeatable.

13. **V1.5(b) → coverage and cross-review.**
    - *Now:* 30 random + 20 lowest of 1,060, all reviewed by Ishmam.
    - *Proposed:* **all 60 scored scenes** + 40 random synthetic scenes with ≥ 1 passenger + the 20 lowest by our
      check. Farhan signs off Ishmam's own candidates (V1.3 and V1.4), and Ishmam signs off Farhan's.
    - *Reason:* R11.

14. **§3.4 → report columns.**
    - *Now:* validity, fallback, x/60, per-scene flips, Moondream, R_win, FID, KID, SAM, CLIP, s/scene.
    - *Proposed:* add
      - D+ / D− (confirmed);
      - genuine-failure scenes;
      - anti-flip count;
      - fallback % **on the 60**;
      - % SAM ≤ 0.10;
      - s/img including decoding and checks, plus CLI-style s/scene (total ÷ 60);
      - CLIP on the fixed 60.
    - *Reason:* R2, R3, R7, R8. Adding EXPERIMENTS columns needs Farhan's OK (CLAUDE.md §6); NOTES.md can carry them
      until then.

15. **V1.1 → stay within the real camera's exposure range.**
    - *Now:* includes dusk and low light with a cabin lamp.
    - *Proposed:*
      - The main setting redistributes light (direction, hardness, colour temperature) at **constant mean exposure**,
        matching the auto-exposed photos (means 88–98, CLAUDE.md §2).
      - Low light only as one capped variant, with camera_v2 gain noise.
      - Shadows from depth only.
    - *Reason:* R6 ("realistic"), and realism carries 0.4 of the tie-break. The 60 real photos show even garage light,
      so low light is likely to cost KID more than it gains.

Net GPU change (est.): +0.2 GPU-h per family for flip confirmation, +0.3 for the template regression test, +1.6 h wall
for one SAM-1060 run, V1.6 moved earlier (same 1.5); −2 for the T2 runs dropped from V1.2. **About 16–17 GPU-h before
contingency**, still well inside the quota.

---

## 5. What to cut

- **V1.0(c) shirt prints.** There is no shirt or face sub-mask (masks_v1 has one `driver` class, so "never edit faces"
  cannot be enforced). They also change belt contrast by proxy (R5). Keep baby-seat fabric. Hold seat fabric until the
  organisers answer the "interior look and feel" question (edit 8).
- **V1.0(d) as a separate family.** Merge phone screen glow into (b) "light on small objects". On Qwen it mostly
  produces anti-flips (R2), and one family fewer lowers the multiple-comparison risk.
- **The T2 runs in V1.1 and V1.2 for diversity** (edit 5).
- **Moondream as a veto or co-decider** anywhere in §4 (edit 1).
- **"≥ 1 in each half" for failure.** Halves stay for realism and for anything fitted on the photos (edit 1).
- **Dusk and low light as V1.1's main setting** (edit 15).

Nothing else needs cutting. The ownership table, git workflow, non-negotiables 1–8 and the risk table should stay as
they are, with R3, R6 and R7 added to §7.
