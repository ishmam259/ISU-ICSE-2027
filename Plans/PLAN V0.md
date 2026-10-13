# PLAN V0: ISU-Challenge Track A (data phase, baseline, and the road to 27 Nov)

Date: 2026-10-12 (Mon). Written by the planner agent for **Farhan Tahsin Khan** (solo, approves and runs everything).
Status: **draft, waiting for Farhan's approval.** No experiment starts before he approves it (CLAUDE.md §5.2).

Scope: **Track A only** (test generation). This plan covers the whole road to the deadline: V0 (data phase and
baseline) in full detail, then V1 to V4 as provisional experiments with decision gates. A **re-plan checkpoint (PLAN V1)
comes when V0 closes (target Mon 19 Oct)**, because four V0 measurements decide what the later phases are worth:
baseline failure rate, VLM noise, the SAM validity noise floor, and realism of the camera model.

Sources are cited as `file` Lx–y. "Planner measurement" means a read-only check I ran on 2026-10-12 with
`.venv/Scripts/python.exe -I` on `Raw Dataset Collection/V0/base/` (CPU only; the scripts were temporary and V0.1
rebuilds them in `Scripts/`). **Estimates are marked "est."**

---

## TL;DR (ten lines)

1. Only **60 of the 1,060 images** count for failure, realism and diversity: scenes `sample_00000`–`00059`, the ones with a real photo. All 1,060 count for validity (SAM).
2. Those 60 scenes are **unlike the other 1,000**: all GARAGE, **driver only** (no co-driver or rear passengers), 3 real drivers, 4 fixed lighting settings, 11–14 scored features each (planner measurement).
3. "Failure" means the VLM answers differently on our image than on the **real photo**. The render and the photo already differ, so the do-nothing baseline may be high. V0.0 measures it before anything is optimised.
4. Validity comes first. Each image is checked against a SAM threshold **calibrated in V0.3** (the organisers' own example uses 0.1) plus our protected-region checks (people, belts, objects, colour classes). A generator falls back to a safe output for any image that fails.
5. The first real generator is a **camera and colour model** (V0.4, CPU, about 0.05 s/img est.). A CPU probe already shows colour matching plus a slight blur beats the raw render on 10 of 11 paired realism metrics.
6. Then: **cheap targeted transforms** (V1: belt/shirt contrast, rear-cabin light, relighting, seeded diversity), **learned translation** (V2: photoreal style transfer, CUT), **structure-guided diffusion** (V3: SD1.5 + ControlNet, masked, low strength, optional LoRA). A 2 GPU-h diffusion pilot runs early in week 2 to settle whether the diffusion phase is worth doing.
7. Validation: halves A/B of the 60 (stratified, pinned), tune on A and confirm on B. McNemar tests on per-scene failure flags, paired bootstrap on realism, **both Qwen2.5-VL-3B and Moondream2** standing in for the unseen industrial VLM, and repeats to measure VLM noise.
8. Budget: about **95 GPU-h planned (incl. 40% contingency) out of about 195 available** (one account × 6.6 weeks × about 30 h, est.).
9. Final system: one generator, picked by a written rule (§6.2). Internal freeze **24 Nov**, submit **25 Nov** with Farhan's go-ahead, paper **3 Dec** (due 4 Dec).
10. Biggest risks: the validity threshold and the scalar aggregation are undefined, failure may be saturated or noisy, and a hidden test set plus an industrial VLM come at the end (so: no tuning to individual scenes).

---

## 0. Where we are

- **First plan.** No earlier `Plans/PLAN V*.md`, so there is no Conclusion to carry over. `EXPERIMENTS.md` and `RESULTS.md`
  are empty templates; there is nothing in flight.
- Workspace set up (git `cf58409`, `b7cf9eb`): `.venv` (Python 3.12, torch 2.6 cu124, transformers 4.57.6,
  diffusers 0.39, torchmetrics 1.9, torch-fidelity 0.4; `requirements-track-a.lock.txt`), base data in
  `Raw Dataset Collection/V0/base/` (depth EXR skipped), private Kaggle mirror `farhantahsinkhan/isu-challenge-base-v0`,
  starter kit pinned at `2ea8759`, ISU-Test at `30cb66c` (`Competition Info & Starter Files/README.md`).
- Not done yet: **registration** (email to lev.sorokin@tum.de, CLAUDE.md §1), team name, any evaluator run.
- Planner measurements made today are listed in §2.3 and are the starting point of the V0.1 deep dive.

## 1. Goal and clock

**Goal:** submit one Track A generator that every image passes validity on, and that sits on the first Pareto front
of failure rate ↑, realism ↑, diversity ↑ and generation time ↓. It must hold up on the hidden test set and the unseen
industrial VLM. Then write a solution paper that reviewers rate high on soundness and replicability
(the starter-kit README says novel approaches outside the top 3 can still be invited, `Starterkit-ICSE-2027/README.md` L187, L212).

| Item | Value | Source |
|---|---|---|
| Submission deadline | **27 Nov 2026**, hour and timezone **not stated**. Plan uses the earliest plausible reading, **26 Nov 23:00 UTC** (= 27 Nov 00:00 CET, the organisers are at TUM). That is **27 Nov 05:00 Asia/Dhaka** (Farhan's timezone assumed, Q-F11) | `Competition Info.md` L39, L47–48 |
| Time left | ≈ 45.7 days ≈ 1,097 h from 12 Oct 06:00 UTC to 26 Nov 23:00 UTC | computed |
| Internal freeze | **24 Nov 23:59 UTC** (code + images final); submit **25 Nov** with Farhan's go-ahead; 26 Nov is buffer | this plan |
| Solution paper | **4 Dec 2026** (time unknown → target 3 Dec) | `Competition Info.md` L40 |
| Submissions | a single final submission through a platform "announced later"; automated integrity and reproducibility checks plus manual review | `Starterkit README` L191–196 |
| Compute | Kaggle 2× T4 (16 GB each, fp16, **no bf16**), ≈ 30 GPU-h/week, 12 h sessions, **one account** (`farhantahsinkhan`) → ≈ 6.6 weeks × 30 ≈ **195 GPU-h** (est.). Local: CPU for development and CPU metrics; RTX 3050 4 GB for smoke tests only | CLAUDE.md §1, §5.6 |
| Final efficiency | re-measured on AWS `g6e.2xlarge` (1× L40S 48 GB, 8 vCPU) | CLAUDE.md §1 |
| Money | none planned; no paid APIs or GPU rental without Farhan's go-ahead | CLAUDE.md §6 |

Assumption to verify on the first Kaggle run: quota is charged per session-hour regardless of whether one or both T4s
are busy. If so, running two processes (one per GPU) halves the quota cost of every evaluation.

## 2. Competition facts that shape the plan

### 2.1 What the released evaluator actually computes

Source of truth: `Starterkit-ICSE-2027/track_a/` at `2ea8759`.

| Objective | Computation | Images used | Where |
|---|---|---|---|
| Validity | SAM (`facebook/sam-vit-base`, transformers mask-generation pipeline) partitions of simulated vs generated; per image `semantic_segmentation_score = 1 − matched_iou` (lower is better), plus boundary F1, ARI, NMI and region covering; the summary is the mean. **No threshold in the code** ("continuous diagnostic; no pass/fail threshold is applied", evaluator notebook cell 2). The organisers' example validator uses `max_semantic_drift = 0.1` | **all 1,060** | `image_metrics_utils.py` L557–633 (score L615–617); `track_a_evaluator.ipynb` cell 2; `test/example_custom_translator.py` L266–302 (L271) |
| Failure rate | For each scene, the VLM answers on the **real photo** and on the **generated** image; the scene fails if **any** compared feature differs. Compared keys = the scene's non-null labels, keeping only str/bool values and dropping names containing `color/colour/emotion/gender/env/light`; `baby=null` → `UNKNOWN` | **60** (stems = labels ∩ generated ∩ reference) | `track_a_metrics.py` L46–52, L251–261, L292–353 |
| – Moondream2 | revision `2025-06-21`, seed 0, **one greedy prompt per feature over all 17 vocabulary keys**; an answer outside the allowed values → `UNKNOWN` | | `evaluator_cli.py` L110; `image_metrics_utils.py` L123–146 |
| – Qwen2.5-VL-3B | one JSON prompt for all 17 keys, greedy, `torch_dtype="auto"` (bf16, which a T4 lacks), **revision `main` (unpinned)**; a JSON parse error → `{}` → every key mismatches → the scene "fails" | | `image_metrics_utils.py` L160–229 |
| Realism | 13 paired metrics (generated vs real; the real photo is **bilinear-resized to 960×540**, `L94`) plus FID, KID (subset 50 × 20) and IS on 60 vs 60 at 299×299; the same set is computed for simulated vs real as the reference | **60** | `track_a_metrics.py` L27–44, L93–133, L194–226; `image_metrics_utils.py` L507–554 |
| Feature diversity | mean pairwise Hamming distance between the label vectors of **failing** scenes (depends only on *which* of the 60 fail) | failing ⊂ 60 | `track_a_metrics.py` L356–367 |
| Visual diversity | mean pairwise CLIP ViT-B/32 cosine distance between **generated** images of failing scenes | failing ⊂ 60 | `track_a_metrics.py` L387–404 |
| Efficiency | `generation_times.json` `total_seconds` ÷ **executed (60)** in the CLI, but ÷ **number of generated images (1,060)** in the notebook (they disagree) | | `track_a_metrics.py` L407–415; `evaluator_cli.py` L238–241; notebook cell 11 |
| Ranking | `pareto_front()` and `tie_break_scores()` (min–max normalised, weights failure 0.3 / realism 0.4 / diversity 0.3; **efficiency is not in the tie-break**) are defined but **never called**. How realism and diversity become scalars is undefined. The CLI `summary.json` reports **SSIM** for realism and **Hamming** for diversity | | `track_a_metrics.py` L418–447; `evaluator_cli.py` L150–169 |
| Dev reference VLM | notebook: "FOR RANKING PLS USE QWEN25"; website: Qwen; CLI default: Moondream; final: an unseen **industrial system** | | notebook cell 7; `Starterkit README` L158, L177 |

Other code facts that matter for running it:
- SAM writes per image and per side `segments.png`, `overlay.png`, `labels.npy` (int64, 4.1 MB) and `cache.json`
  (`image_metrics_utils.py` L365–376). For 1,060 pairs that is **≈ 10 GB (est.)**, half of Kaggle's 20 GB
  `/kaggle/working`. → Write evaluator output to `/tmp` and keep only the JSON.
- The simulated-side partitions are **cached by image fingerprint** (L378–397, L570–575). A cache of `segments.png` +
  `cache.json` (≈ 50–100 MB est.) attached as a Kaggle dataset lets every later run skip half the SAM work.
- If generated and simulated pixels are identical, the second SAM and VLM calls are skipped (L576–594;
  `track_a_metrics.py` L318–326), so **V0.0 validity is perfect by construction**.
- `files_by_stem` raises on duplicate stems (L301–313): exactly one file per stem in `generated/`.

### 2.2 Rules (quoted)

- "transformations must not add, remove, move, or reshape semantically annotated objects or people, or change their spatial relationships … a participant may change a person's clothing or appearance, but may not change the person's location, body geometry, or the presence of safety-critical objects such as seat belts." (`Starterkit README` L65)
- "Keep the original width, height, framing, and camera viewpoint." / "Do not crop, rotate, mirror, add, remove, or move scene objects." / "Preserve predefined features" / "Do not include semantic masks, model files, or unrelated metadata in the submission folder." (`track_a/README.md` L9–14)
- "Do not rename or omit the provided simulated scenes, and do not modify the simulated or real folders." (`track_a/README.md` L51–53)
- "If a transformation changes the semantic or geometric structure … the generated scene does not satisfy the Track A validity requirements." (`Starterkit README` FAQ L251–255)
- Allowed changes: "textures and materials; illumination and environmental conditions; passenger appearance and clothing; other appearance-level variations that do not modify the underlying scene geometry, semantic structure and interior look and feel" (`Starterkit README` L58–63).
- LLMs, VLMs and diffusion are allowed "provided that the resulting scenes are realistic, reproducible, and semantically valid. Any required model or API dependencies must be declared" (FAQ L273–277). External data and models are allowed if documented and licence-compliant (FAQ L338–340).
- "only the base dataset plus a hidden testset will be used for evaluation" (`Starterkit README` L36). Deliverables: "Generated image archive and reproducible generation code" (L193), "automated integrity and reproducibility checks … manually reviewed" (L196).
- The feature schema marks t-shirt colour, gender, emotion, phone colour and suitcase colour as **must preserve** for Track A, even though the failure check ignores them (`Competition Info.md` L78–116). → Clothing *texture* may change; the clothing *colour class* may not.

### 2.3 Data facts (planner measurements, 2026-10-12; V0.1 confirms and writes them into CLAUDE.md §2)

**Files.** 1,060 renders 960×540 RGB; 60 real photos `sample_00000_real.jpg`–`00059` at 1920×1080 JPEG with **no
EXIF**; labels named `sample_XXXXX.json` (`load_labels` accepts this); `instance_seg/instance_seg_class_map.json` (19
classes: background, driver, 3 passengers, 4 seat belts, phone_codriver, cola_bottle, cola_can, suitcase, baby_seat,
baby, driver_phone, seat, car_interior, exterior); depth PNG 16-bit **normalised per image** (0–65535, relative only);
canny = anti-aliased Blender Freestyle lines. No degenerate renders (none with mean < 20 or > 235). According to the
dataset README, the paired scenes were re-rendered from the real-photo labels and the original synthetic records 0–59
moved to 1000–1059. Their labels differ (0/60 identical).

**The 60 scored scenes vs the other 1,000** (labels):

| Feature | 60 paired | 1,000 synthetic |
|---|---|---|
| env | GARAGE 60/60 | URBAN/HIGHWAY/NATURE/COUNTRYSIDE ≈ 25% each, no GARAGE |
| co-driver / rear-left / rear-right present | **0 / 0 / 0** | 25.6% / 50.7% / 50.8% |
| driver identity (gender, height, weight) | F 1.67 m 52 kg ×33; M 1.94 m 86 kg ×20; M 1.78 m 100 kg ×7 | continuous |
| driver_phone YES | 39 (65%) | 49.5% |
| driver_safety_belt YES | 23 (38%), of which **10 with a BLACK shirt** | 46.7% |
| suitcase YES | 27 (45%), **all REAR_SEAT**; pose FLAT 13 / UPWARDS 14; ANTRACITE 18 / YELLOW 9 | 50.6% (6 on co-driver seat) |
| baby_seat YES | 45 (75%); FRONT_FACING 33 / REAR_FACING 12; baby YES 23 / NO 22 / null→UNKNOWN 15 | 48.4% |
| phone on co-driver seat / cola bottle / cola can | 6 / 4 / 5 | 15.0% / 12.9% / 11.4% |
| lighting (light_*, env_strength, exposure) | 4 discrete settings: (0, 0.5, 2.0) ×22, (0.5, 0.5, 2.0) ×16, (0.5, 1.0, 0.0) ×10, (0, 1.0, 0.0) ×12 | continuous (light_front 0.3–0.5, env 0.9–1.0, exposure 1.1–2.0) |

- **Scored features per paired scene: 11–14 (mean 12.65).** Always scored: driver_phone, driver_safety_belt,
  passenger_codriver, passenger_rear_seat_left, passenger_rear_seat_right, phone_codriver_seat, colabottle, colacan,
  suitcase, baby_seat, baby. Also suitcase_location and suitcase_pose (27 scenes) and baby_seat_orientation (45). The
  three passenger-presence keys are always **NO**: a VLM that reads the baby seat or suitcase as a person flips them.
- Vocabulary in the prompt: 17 keys (the union over all 1,060 labels, including co-driver and rear belts), so Moondream
  answers 17 questions per image.
- **If all 60 scenes fail, feature diversity is fixed at 0.2806** (mean pairwise Hamming over the 60 label vectors).
  The 60 contain only 40 distinct scored-feature vectors.
- `sample_00023` and `sample_00026` have **identical labels** (renders differ by a mean absolute pixel difference of
  3.7). That is a free repeatability probe; keep them in the same half.

**Photometrics** (480×270, mean over images):

| | mean | R/G/B | saturation | mean abs gradient | p1 / p99 |
|---|---|---|---|---|---|
| sim, 60 paired | 79.3 | 81.7 / 78.5 / 77.8 | 9.6 | 9.3 | 5.4 / 183 |
| real, 60 | 92.3 | 97.1 / 94.8 / 85.1 | **25.4** | **7.9** | 13.5 / **244** |
| sim, synthetic (100) | 61.0 | 60.6 / 60.3 / 62.2 | 15.1 | 7.2 | 1.2 / 184 |

- The real photos are warmer, 2.6× more saturated, smoother, with lifted blacks and blown-out windows. Sims of the
  (env 1.0, exposure 0.0) settings are **much darker than their photos** (mean 63–64 vs 88–91); the (0.5, 2.0) settings
  are close (87–91 vs 91–98).
- Looking at `00001` and `00023`: real = fisheye cabin camera with **stronger barrel distortion and different framing**,
  red point artefacts (hot pixels or LED glints), purple tint at the top edge, JPEG softness. The sims show
  denoiser/upscaler "painterly" textures. A black belt on a black shirt is nearly invisible in the real photos and
  clearly visible in the sim. Grey-scale correlation sim vs real at 240×135 is 0.64 (SSIM 0.30), so there is **no pixel
  alignment**, and geometry may not be changed to create it.
- **Instance-seg PNGs are tone-mapped and anti-aliased.** They have 962–4,729 distinct colours per image, the legend
  colours never appear verbatim, and the mapping differs between paired and synthetic renders (dominant interior colour
  (165,165,230) in `00001` vs (134,135,214) in `00500`). Hue is roughly kept, but driver_seatbelt (220,100,0) and
  cola_bottle (200,100,0) are almost identical. **A calibrated decoder is needed before any mask can be used** (V0.1).

**CPU realism probe.** The evaluator's own `original_work_metrics` (`track_a_metrics.py` L93–133) on the 60 pairs, with
VGG skipped; FID, KID and IS not computed. "LOO" = per-channel histogram match to the pooled real photos *excluding*
the scene's own photo:

| Variant | hist∩ ↑ | KL ↓ | Wass ↓ | SSIM ↑ | PSNR ↑ | corr ↑ | GLCM ↓ | fractal ↑ | LBP ↑ | NMI ↑ | MSE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| identity (sim) | 0.743 | 0.530 | 15.35 | 0.457 | 12.99 | 0.628 | 21.08 | 0.9903 | 0.843 | 0.110 | 3293 |
| LOO hist match | 0.814 | 0.177 | 6.13 | 0.458 | 12.81 | 0.633 | 38.54 | 0.9932 | 0.836 | 0.116 | – |
| LOO + noise σ4 | 0.897 | 0.074 | 6.16 | 0.386 | 12.80 | 0.632 | 41.55 | 0.9911 | 0.629 | 0.097 | – |
| blur r=1 | 0.746 | 0.501 | 15.46 | 0.476 | 13.10 | 0.636 | 4.66 | 0.9880 | 0.853 | 0.111 | 3218 |
| downscale ×2 + up | 0.749 | 0.464 | 15.25 | 0.485 | 13.15 | 0.639 | 3.87 | 0.9864 | 0.848 | 0.113 | 3176 |
| **LOO + blur r=2** | 0.817 | 0.170 | 6.13 | **0.498** | 13.05 | 0.652 | **4.24** | 0.9938 | 0.834 | 0.121 | 3229 |
| per-scene match (uses its own photo; **leak**, upper bound only) | 0.852 | 0.111 | 0.37 | 0.464 | 12.93 | 0.634 | 37.98 | 0.9959 | 0.844 | 0.116 | – |

→ The metrics pull against each other. Histogram matching alone wins 4 metrics and loses GLCM badly; noise wins the
histogram metrics and loses SSIM and LBP. **Matching plus mild blur wins 10 of 11.** Realism must be tuned against the
whole metric vector, not one number.

### 2.4 Consequences for strategy

1. **Optimise for the 60 without tuning to individual scenes.** Every parameter must be global or conditioned on
   inputs the hidden test set will also have (image, labels, auxiliary channels). No per-stem settings, and no use of
   a scene's own real photo at generation time (asked as Q-O8).
2. **Failure has limited and uncertain headroom.** It is measured against the VLM's answer on the real photo, at higher
   resolution (1920×1080 vs 960×540), from a different lens. Only scenes that *pass* at baseline can be turned into
   failures, and more realism tends to *reduce* failure. V0.0 measures the headroom per VLM (gate G1).
3. **Diversity:** Hamming is determined by which scenes fail (0.2806 if all fail). CLIP diversity is the lever we
   control: seeded per-scene appearance variation, bounded by realism.
4. **Efficiency is a Pareto axis but not in the tie-break.** A fast classical generator is hard to dominate. A slow
   diffusion generator must win clearly on realism to be worth the time (§6.2).
5. **Validity is undefined but decisive.** We calibrate our own per-image threshold (V0.3) and design generators that
   fall back to a safe output.
6. **The industrial VLM's known weak spots** fall right on the 60-scene features: baby-seat orientation (up to 45%
   misclassified), suitcase (23.5%), belted driver in a black shirt, rear luggage occluded
   (`Sorokin2026_ISU-Test` pp. 8–9; `Research Papers/NOTES.md`).

## 3. Validation (replaces folds and OOF)

### 3.1 Scored set and pinned halves

- `Processed Dataset/splits_v1/paired_halves.json`: the 60 paired scenes in **halves A and B (30/30)**, stratified by
  driver identity (3) × lighting setting (4), then alternated after sorting by (belt, suitcase, baby_seat, driver_phone,
  stem). `00023` and `00026` go to the same half. Record the md5 in the README; **never change it silently**.
- Every parameter fitted to real photos (colour LUT, noise model, CUT, LoRA) is **fitted on A's photos and scored on B**
  for the decision. The final model may then be refitted on all 60 (declared in the paper).
- Tuning decisions are taken on A, confirmed on B, and reported on all 60. At the end (V4.0) the halves are swapped once
  for the finalists.
- **Generality probe** (not official, approximates the hidden test set): a fixed stratified set of **100 synthetic-core
  scenes** (`splits_v1/synth100.json`, by env × occupancy). On these we check validity and VLM(generated) vs VLM(sim)
  answer flips, which measures how much a transform changes VLM behaviour on scenes with passengers and outdoor
  environments.

### 3.2 What every run reports (internal scalars)

| Symbol | Definition | Notes |
|---|---|---|
| F_q, F_m | official failure rate, Qwen2.5-VL-3B / Moondream2, on the 60 (and per half) | Qwen is primary (the notebook says rank with Qwen); both must agree in direction |
| Flip table | per scene and feature: label, VLM(real), VLM(gen), VLM(sim) | separate counts of failures caused by JSON parse errors or `UNKNOWN` |
| R_win | how many of the 16 realism metrics (13 paired + FID, KID, IS; not exact_match) beat simulated-vs-real, using `METRIC_DIRECTIONS` | the evaluator's own framing "generated vs real compared with simulated vs real" |
| SSIM, KID, FID | headline realism numbers; SSIM because `summary.json` uses it; KID because it is unbiased at n=60 | FID at n=60 is biased → only paired differences with bootstrap CI |
| D_clip, D_ham | official diversity values | |
| Valid % | share of 1,060 images that pass **our** policy (§3.4); plus mean and max of the official SAM score | |
| s/img | wall-clock generation time over 1,060 images **including model load**, on T4 (and CPU for classical) | report the CLI number (÷60) too, and an L40S estimate |

Proposal: add `SSIM` and `R_win` columns to `EXPERIMENTS.md` (Farhan approves; CLAUDE.md §6 says no silent format
changes).

### 3.3 Noise and evidence rules

- **Failure:** compare a candidate with its reference on the *same* scenes using **McNemar's exact test on per-scene
  failure flags**. Evidence = same direction on both halves **and** pooled one-sided p < 0.10 (lenient because n = 60;
  stated honestly in the paper) **and** a change larger than the noise floor δ (below) **and** no drop on the other VLM.
- **Noise floor δ** = max(run-to-run scene-flag disagreement from the V0.0 repeats, flip rate under imperceptible
  perturbations from V0.3). Smaller differences are not evidence.
- **Realism:** paired bootstrap over scenes (≥ 200 resamples, same indices for both systems) for every paired metric
  and for ΔKID/ΔFID (Inception features cached, computed on CPU). A metric "wins" only if its 90% CI excludes 0.
- **Repeats:** a finalist gets ≥ 2 official runs per VLM. If V0.0 shows VLM(real) answers are bit-identical across runs,
  Tier-1 runs may reuse cached real-photo answers (see 3.6).
- **Two VLMs stand in for the industrial one.** A failure gain counts only if it shows on Qwen *and* is not reversed on
  Moondream. The flip table must show it on plausible features (belt, suitcase, baby seat), not only parse errors.

### 3.4 Validity-first policy (our per-image check; designed in V0.1, calibrated in V0.3)

An image is **valid** only if **all** of these hold:
1. **SAM agreement:** official per-image `semantic_segmentation_score ≤ τ_SAM`, with τ_SAM calibrated in V0.3. Default
   until then: **0.10**, the organisers' example value (`example_custom_translator.py` L271).
2. **Instance overlap (class-aware):** for each protected instance R from the decoded `instance_seg` (driver,
   passengers, the 4 belts, both phones, bottle, can, suitcase, baby seat, baby), the IoU of the best-matching SAM mask
   with R on the generated image is at most ε_IoU below the same IoU on the sim.
3. **Edge preservation:** inside dilated protected masks, the boundary F1 (2 px tolerance) of the generated image's
   edges against the provided `canny` and `instance_seg` boundaries is at most ε_edge below the sim's own F1.
4. **Colour class kept:** t-shirt mask stays BLACK-like or WHITE-like (L* limits calibrated on the real photos); the
   suitcase keeps its hue class (yellow vs anthracite); the phone keeps black vs white; the face region is not
   restyled.
5. **Visibility floor for safety-critical items:** belt-to-surround contrast is at least c_min (calibrated on hand-marked
   belts in about 10 real photos with black shirts), and the mean luminance of each protected object region is at least
   L_min. *Appearance changes may make a belt or object harder to see, never invisible* (CLAUDE.md §0.8).
6. **Eyeball:** a contact sheet of 30 random images plus the 20 worst by checks 1–3, read by Farhan for every candidate.

A **candidate is valid only if 100% of its 1,060 images pass checks 1–5**. Generators run the cheap checks (2–5, no SAM)
inside `translate()` and **fall back to the camera-model output (V0.4)** for any image that fails. Fallbacks are counted
and reported. A failure counts for us only on a valid image.

### 3.5 Evaluation tiers (to save quota)

| Tier | Where | What | Cost (est.) | Use |
|---|---|---|---|---|
| 0 | local CPU | all 16 realism metrics (VGG16 and Inception on CPU, 120 images), checks 2–5, SAM on ≤ 20 images, contact sheets | free, ≈ 5–20 min | screen every setting before it touches Kaggle |
| 1 | Kaggle | **official evaluator code on a 60-scene sub-submission** (gives the same failure, realism and diversity numbers as the full run; validity on 60 only). Moondream on GPU0, Qwen on GPU1 | ≈ 0.3–0.5 GPU-h | tuning rounds |
| 2 | Kaggle | official evaluator on all 1,060 + our validity on all + synth100 probe | ≈ 1.5–2.5 GPU-h | milestones and candidates only |

V0.2 measures the real per-stage times. PLAN V1 rescales the budget if they are more than 1.5× off.

### 3.6 Run contract (every kernel `Kernels/V<x.y>_<slug>/`)

`config.json` (model ids **with HF commit hashes**, seeds, all parameters), generator code implementing the starter-kit
`Translator`, `generation_times.json`, `report_qwen.json`, `report_moondream.json`, `validity_ours.csv` (per image: SAM
score, checks 2–5, fallback flag), `per_scene.csv` (failure flags per VLM, flipped features, parse errors),
`realism_ci.json`, `contact_sheet.png`, `NOTES.md` (Debugging section per CLAUDE.md §5.4). Generated image sets live in
Kaggle outputs or datasets (kernels chained with `kernel_sources`), never in git. Seeds per image =
hash(stem) ⊕ global seed.

## 3a. Data phase (V0.x)

**Deep dive (V0.1, CPU).** Rebuild today's measurements as `Scripts/track_a_deep_dive.py` and write them into CLAUDE.md
§2. Still to do:
- read all 60 sim/real pairs by eye (contact sheet) and note per scene what differs (lighting, belt visibility, rear
  occlusion, blanket over the baby, which objects the real photo shows that the label does not);
- confirm every paired label against its photo (the two checked today, `00001` and `00023`, match; gender, belt and
  objects are consistent);
- mask areas per class (people, belts, phones, cola, suitcase, baby seat) for the 60 vs synthetic, i.e. what must never
  change and how small it is;
- belt contrast on black vs white shirts in sim and (hand-marked) real photos → calibrate c_min;
- per-lighting-setting colour and tone statistics → is one global LUT enough, or should it be conditioned on the label
  lighting parameters?

**"Cleaning" here means consistency, not relabelling** (we do not train on labels):
- **seg decoder** (`Scripts/seg_decode.py`): per image, cluster colours to remove anti-aliasing, fit a monotone colour
  mapping on the always-present classes (background, seat, car_interior, exterior, driver), assign the rest by nearest
  mapped legend colour, using label presence as a constraint and location priors to tell belt from bottle. **Test:**
  object presence agrees with the labels for ≥ 99% of (scene, object) pairs over all 1,060, and overlays look right on
  20 scenes. **Stop:** < 95% after one working day → fall back to class-agnostic regions (SAM on the sim + colour
  clusters) and ask the organisers for raw instance-ID maps (Q-O14);
- `Processed Dataset/masks_v1/`: protected masks (people, faces, belts, objects, windows/exterior) per stem plus a README;
- flag anything odd (the duplicate label pair, mismatched paired labels) in CLAUDE.md §2; nothing is deleted.

**Augmentation allowed by the rules** (external data and models allowed if documented and licensed, FAQ L338–340), in
order of value per cost:
1. **Real-photo statistics** from the 60 (colour LUT, tone curve, noise and blur, lens shading, hot-pixel density),
   fitted on half A for decisions. Free. *Used from V0.4.*
2. **Texture bank** for materials and clothing prints that keep the colour class (e.g. CC0 fabric and leather textures,
   such as ambientCG; licence recorded in `Raw Dataset Collection/README.md`). Used in V1.0.
3. **Synthetic-core renders** (1,000) as the source domain for learned translators (V2.1); the **extended set** (5,000,
   ≈ 6.5 GB without EXR, est.) only if V2.1 is data-starved (Q-F8).
4. **Pretrained models** (SD1.5, ControlNet canny/depth, optional SDXL, VGG for photoreal style transfer, CUT code),
   each with licence and revision pinned.
5. Public real in-cabin datasets as extra style targets: **low priority**. They come from different cameras and the
   realism metrics compare against *this* camera; licences are often non-commercial.
6. Collecting our own real photos (ISU-Test invites it) is not feasible (no car or rig). Paid image-edit APIs: parked
   (§4.4).

**Datasets to build:** `splits_v1/` (halves + synth100), `masks_v1/`, `sam_sim_cache_v1/` (segments.png + cache.json of
the 1,060 sims), `camera_model_v1/` (LUTs and noise parameters fitted on A and on all 60), `texture_bank_v1/`, and one
`gen_<slug>_v<N>/` per candidate. Each has a README saying what produced it.

**Decision gates at the end of V0 (feed PLAN V1):**

| Gate | Measurement | Rule |
|---|---|---|
| G1 failure headroom | F_q and F_m of V0.0 | If both ≥ 0.90: failure is saturated → V1 keeps only transforms that also help realism or diversity, and failure becomes a constraint ("do not drop"). If F_q ≤ 0.80: V1.0 targeted failure work at full priority |
| G2 VLM noise | scene-flag disagreement r across V0.0 repeats | r ≥ 10% (≥ 6 scenes) → ≥ 3 runs per candidate; r ≥ 20% → re-plan (failure not optimisable directly) |
| G3 fragility | flip rate under imperceptible perturbations | if high, report it; prefer *realistic* sensor noise as a lever, never adversarial noise |
| G4 SAM usable | separation (AUC) of the valid-edit ladder vs the synthetic-invalid edits | AUC ≥ 0.95 → adopt τ_SAM. Otherwise τ_SAM = 95th percentile of the valid ladder, and checks 2–5 carry the gate |
| G5 camera model | V0.4 R_win, KID, validity | R_win ≥ 10/16 on both halves with KID not worse → V0.4 is the base layer of every later generator |

## 4. Experiments

All owned by **Farhan**. GPU-h = Kaggle session hours (est.). Ordered by when they run. The main phases follow cheap
transforms → learned translation → diffusion; **V3.0 (a 2 GPU-h pilot) runs in week 2 only to settle whether diffusion
is worth its budget.**

### 4.1 Experiment table

| Version | Wk | Idea | Hypothesis | GPU-h | Success threshold | Stop condition | Depends on |
|---|---|---|---|---|---|---|---|
| V0.1_data-deep-dive | 1 | Deep dive, seg decoder, masks, halves, contact sheets (CPU) | Masks and calibration data make every later check possible | 0 | CLAUDE.md §2 filled; decoder presence agreement ≥ 99%; split pinned (md5) | decoder < 95% after 1 day → class-agnostic fallback + Q-O14 | – |
| V0.2_eval-harness | 1 | Kaggle kernel running the official evaluator at `2ea8759` with pinned model hashes; stage timer; `/tmp` output; 2-GPU split; real-answer cache wrapper; summary script `Scripts/track_a_summary.py` | Without a fast, faithful harness every later number is slow or wrong | 1.0 | Tier-1 run on 5 scenes with both VLMs; seconds per image per stage recorded; Qwen dtype resolved | Qwen fails in bf16 → fp16 → fp32 (fits 16 GB, est.); still failing after 2 h → Moondream-only for Tier 1, Qwen on Tier 2 only, and flag it | – |
| **V0.0_identity** | 1 | Untouched renders: full official eval (Moondream **and** Qwen) on 1,060; builds `sam_sim_cache_v1`; VLM repeats on the 60 (2× same session, 1× new session); synth100 VLM-vs-label probe; flip table | Gives the reference value of every objective and the noise floor | 4.0 | Complete reports for both VLMs; r (G2) and per-feature table measured | Measurement only. If r > 20% → re-plan before V0.4 | V0.2 |
| V0.3_noise-floors | 1 | (a) VLM flips under JPEG q95, ±1 LSB noise, 0.5 px blur; (b) SAM ladder on 60 + synth100: valid edits (brightness ±10/20%, gamma, LUT, blur r1/r2, noise σ2/4/8, JPEG q70) vs synthetic-invalid edits (erase phone or can by in-painting with seat texture, recolour belt to seat colour, shift the driver mask by 8 px, remove the suitcase) | A threshold that separates valid from invalid edits exists, and failure has a measurable noise floor | 3.0 | τ_SAM with ≥ 95% invalid detected and ≤ 5% valid flagged; δ measured | AUC < 0.8 → SAM is not a reliable gate (G4 fallback) | V0.0, V0.1 |
| **V0.4_camera-match** | 1 | Classical camera model, CPU: colour/tone LUT matched to pooled real photos (fit on A), lens-shading and colour-gain map, resolution loss and blur, sensor noise, vignetting, JPEG round-trip, sparse red hot pixels, window bloom (exterior mask). Tuned on Tier 0 for A, then Tier 1, then a Tier 2 full run. **First real end-to-end submission folder** | Sim-to-real is mostly a camera gap; matching it raises realism cheaply and keeps structure | 3.0 | R_win ≥ 10/16 vs V0.0 on both halves; KID not worse (CI); Valid 100%; neither F_q nor F_m below V0.0 by > δ; ≤ 0.2 s/img CPU | R_win < 8/16 on B after 2 rounds → keep the colour-only LUT (still a valid folder) and move on | V0.1–V0.3 |
| V1.0_targeted-appearance | 2 | Mask-based, label-aware, bounded: (i) belt/shirt contrast matched to the real-camera look (bounded by c_min); (ii) rear-cabin dimming and shadow on suitcase and baby seat (bounded by L_min); (iii) specular glare on phone, cola, suitcase; (iv) colour-class-preserving material and texture swaps (seats, baby-seat fabric, t-shirt prints); (v) phone screen on/off glow. Ablate each family on A | The industrial weak spots (belt, rear luggage, baby seat, small objects) flip VLM answers on scenes that pass at baseline | 5.0 | F_q ↑ ≥ max(δ, 3 scenes) on both halves (McNemar p < 0.10 pooled), F_m not ↓, Valid 100%, R_win vs V0.4 ≥ 7/16 | A family with no net gain after 2 rounds on A, or > 2% check failures after 1 fix → drop it. If G1 says saturated → only families that also raise R or D survive | V0.4, G1 |
| V1.1_relight-depth | 2 | Depth-based relighting: window light direction, colour temperature and hardness; approximate shadows; dusk and low-light with cabin lamp plus matching camera gain noise; luminance floors in protected masks | Low light and hard shadows are known VLM weak spots and add visual diversity | 3.0 | D_clip ↑ ≥ 0.02 **or** F_q ↑ > δ, with R_win vs V0.4 ≥ 7/16 and KID not worse (CI) | Every setting that moves F or D costs realism (R_win < 6/16) → drop | V0.4 |
| V1.2_diversity-sweep | 2 | Seeded per-scene variation strength λ ∈ {0, 0.25, 0.5, 1} over the V0.4 + V1.0 + V1.1 parameters; trace the realism–diversity curve | Variation within the real photos' own spread raises CLIP diversity at little realism cost | 3.0 | some λ with D_clip ↑ ≥ 0.03 and KID within CI of λ=0 | no such λ → λ = 0 | V1.0, V1.1 |
| V3.0_sd15-pilot | 2 | **Early de-risking probe:** SD1.5 + ControlNet (provided canny + depth) img2img, strength {0.2, 0.35}, 15 steps, fp16, protected masks composited from V0.4, on 10 scenes (5 paired, 5 synthetic) × 4 configs | Strong structure conditioning, low strength and masks keep geometry (unlike the editors in the ISU-Test paper) | 2.0 | ≥ 1 config passes checks 1–5 on 10/10 scenes **and** looks more photographic than V0.4 to Farhan, judged blind side by side | none passes → drop V3.1–V3.4, move ≈ 15 GPU-h to V1/V2 | V0.3, V0.4 |
| V2.0_photoreal-st | 3 | Photorealistic style transfer (WCT2 or AdaIN-type, structure-preserving; NST as in the paper as a fallback) with style references chosen from half-A real photos by global statistics (**never the scene's own photo**), applied outside protected masks or at low weight inside | A learned texture and colour transfer adds realism the LUT cannot (paper NST: FID 159.5 → 151.9) | 3.5 | vs best-so-far: KID ↓ (CI excludes 0) or R_win ≥ 9/16; Valid 100%; ≤ 0.5 s/img | otherwise drop | V1.2 |
| V2.1_cut-unpaired | 3 | CUT (contrastive unpaired translation): synthetic-core sims → real photos of half A (crops, heavy augmentation, identity/NCE losses, mask-consistency loss); 2 configs in parallel on the 2 GPUs; fast feed-forward inference | A learned sim→real mapping gives much larger realism gains at ≈ 0.05–0.1 s/img | 8.0 | KID ↓ ≥ 20% relative vs best-so-far (CI) on half B; Valid 100% with ≤ 5% fallback; synth100 valid | no convergence within 6 GPU-h of training, or > 10% fallback → drop | V1.2, V0.1 |
| V3.1_sd15-cnet-60 | 4 | Best 2 pilot configs on all 60: masked low-strength img2img with ControlNet canny + depth; prompts per lighting setting (no scene identity); optional V1.0 targeted edits on top | Diffusion gives the biggest realism gain if validity holds | 3.0 | KID ↓ ≥ 20% relative vs best non-diffusion (CI); R_win ≥ 9/16; Valid 100% with ≤ 5% fallback | no config reaches validity with ≤ 10% fallback → drop diffusion | V3.0 |
| V3.2_lora-real | 4 | SD1.5 LoRA trained on half-A real photos (final: all 60), used with V3.1 | Captures this camera's look better than prompts | 4.0 | KID ↓ ≥ 10% vs V3.1 on half B; Valid unchanged | no gain or a validity drop → drop LoRA | V3.1 |
| V3.4_sdxl (optional) | 4 | SDXL + ControlNet at the best V3.1 settings | Better base model, more realism | 6.0 | KID ↓ ≥ 10% vs V3.1 at ≤ 3× time | otherwise drop; skip if the week-4 quota is short | V3.1 |
| V3.3_diffusion-full | 5 | Best diffusion config on all 1,060 + Tier 2 + timing | Confirms validity on passengers and outdoor scenes and gives the efficiency cost | 3.5 | Valid 100% (fallback ≤ 5%); synth100 behaviour reported; s/img measured | > 5% fallback on the synthetic core → diffusion is not a finalist | V3.1/V3.2 |
| V4.0_candidates | 5–6 | Assemble ≤ 3 finalists (C1 classical best of V1.x; C2 learned best of V2.x + V1; C3 diffusion best of V3.x + V1); Tier 2 × 2 repeats per VLM; swap halves; synth100 | Gives the inputs to the selection rule | 9.0 | ≥ 2 gated finalists with full reports | – | V1–V3 |
| V4.2_paper-ablations | 6 | Remove one component at a time from the chosen system (Tier 1 + one Tier 2) | The paper needs each component's contribution with CIs | 3.5 | Ablation table complete | – | V4.0 |
| V4.1_repro-package | 7 | Clean clone → regenerate the 1,060 in a fresh Kaggle session → compare with the frozen set → final Tier 2 → `verify_submission.py` | Reproducibility is scored and manually reviewed | 3.5 | classical: bitwise identical; diffusion: per-image SSIM ≥ 0.99 vs frozen; reports reproduce within δ | mismatch not fixed by 25 Nov → submit the classical finalist (bitwise reproducible) | V4.0 |

**Total ≈ 68 GPU-h (≈ 62 without the optional V3.4), ≈ 95 with a 40% contingency, out of ≈ 195 available (est.).**

### 4.2 Expected effect on each objective (est. unless marked measured)

| Version | Validity | Failure (Q / M) | Realism | Diversity | Efficiency |
|---|---|---|---|---|---|
| V0.0 | perfect by construction (identical-input shortcut) | **baseline F0** (to measure; Moondream was ~100% vs labels in the paper) | baseline | baseline (0.2806 Hamming if all fail, measured) | ≈ 0 s |
| V0.3 | calibrates τ_SAM | calibrates δ | – | – | – |
| V0.4 camera | high; blur and noise may move SAM (measured in V0.3) | ± ≤ 5 pts; may *drop* if answers move toward the real-photo answers | ↑ 10/11 CPU paired metrics (**measured**, probe §2.3); KID/FID ↓ expected | ≈ | ≈ 0.02–0.1 s/img CPU |
| V1.0 targeted | medium risk (belt contrast, darkening) → bounded by checks 4–5 | ↑ +3–10 pts on Q, concentrated on belt, suitcase and baby-seat features | ≈ / slight ↑ (belt look closer to real) | D_clip ↑ small (≈ +0.01) | + 0.01–0.05 s |
| V1.1 relight | medium (dark scenes shift SAM partitions) | ↑ 0–10 pts (low light is a weak spot) | ± (real garage light is fairly even; strong relight may cost KID) | D_clip ↑ ≈ +0.02–0.05 | + 0.05–0.2 s CPU |
| V1.2 λ sweep | low | ± | ↓ at large λ | ↑, increasing with λ | ≈ |
| V3.0 pilot | **high risk** (paper: editors broke geometry), measured | – | qualitative | – | ≈ 6–10 s/img T4 |
| V2.0 photoreal ST | low–medium | ± | FID −3 to −8% (paper NST −4.8%) | ≈ | 0.2–0.5 s GPU |
| V2.1 CUT | medium–high (GAN hallucination of belts and objects) | ± (could ↑ via texture) | FID −10 to −25% (very uncertain) | ≈ / ↑ | 0.05–0.1 s GPU |
| V3.1 SD1.5 + CN | medium after masks and fallback | ± | FID −10 to −30% | ↑ (prompt variation) | 6–10 s/img T4, ≈ 1–2 s L40S |
| V3.2 LoRA | medium | ± | a further −5 to −10% vs V3.1 | ≈ | ≈ V3.1 |
| V3.4 SDXL | medium | ± | maybe a further ↓ | ≈ | 20–30 s/img T4 |
| V4.x | gate | best of | best of | best of | per finalist |

### 4.3 Design notes that apply to every generator

- One Python package (`isu_gen/`) with composable stages: `camera` → `targeted` → `relight` → `learned` or
  `diffusion` → `self_check` (+ fallback). Each stage is deterministic given (stem seed, config).
- Inputs allowed at generation: the sim image, labels, `instance_seg`, `canny`, `depth`, and global assets fitted
  offline (LUTs, LoRA, CUT weights, texture bank). **Not allowed by default: the scene's own real photo** (Q-O8).
- Never: warp geometry (fisheye matching is tempting but breaks the framing rule), crop or resize content, upscale,
  add objects (a blanket, a canopy over the baby seat), erase or fully hide a belt or object, change a colour class,
  edit faces.

### 4.4 Ideas considered and parked

| Idea | Why parked |
|---|---|
| NanoBanana / GPT-Image-1 / other paid image editors | Paid (needs go-ahead), not reproducible, slow, and the ISU-Test paper found they broke geometry (pp. 8–9) |
| FLUX.1 Kontext, Qwen-Image-Edit | 12–20B; on T4 only quantised or offloaded, slow and unstable in fp16 (CLAUDE.md §5.6); geometry risk |
| Adversarial perturbations against Moondream/Qwen | Would not transfer to the industrial VLM, not a "realistic" test, and the manual review would flag it |
| Colour transfer from the scene's own real photo | Big paired-metric gain (Wasserstein 15.35 → 0.37, measured) but uses the evaluation target at generation time; unavailable on hidden scenes. Only if organisers explicitly allow it (Q-O8) |
| Choosing which scenes to break by label rarity (to raise Hamming) | Gaming one metric; does not generalise |
| Lens-distortion warp to match the fisheye | Violates "keep framing and viewpoint" |

## 5. Timeline

**Backwards from the deadline:** paper submitted 3 Dec ← paper writing 27 Nov–3 Dec (results, figures, threats) ←
submitted 25 Nov (Farhan's go-ahead) ← freeze 24 Nov ← reproducibility run 23–24 Nov ← selection 20 Nov ← finalists
evaluated 9–20 Nov ← diffusion 2–15 Nov ← learned translation 26 Oct–1 Nov ← targeted transforms 19–25 Oct ← **V0 and
first submission folder 12–18 Oct**.

### Week 1 (12–18 Oct): V0, day by day

| Day | Farhan, local CPU | Kaggle 2× T4 (GPU-h est.) | Output / gate |
|---|---|---|---|
| Mon 12 | review and approve this plan; send registration + organiser questions (§8b) **with his go-ahead**; start V0.1 (decoder) | – | plan approved |
| Tue 13 | V0.1: decoder test, masks_v1, splits_v1, contact sheets | V0.2 harness, smoke on 5 scenes, stage timings, Qwen dtype (1.0) | harness works |
| Wed 14 | V0.1 deep-dive write-up; build the summary/McNemar/bootstrap script | **V0.0** full run + `sam_sim_cache_v1` + repeats + synth100 (4.0) | G1, G2 |
| Thu 15 | V0.4 camera model on Tier 0 (half A, CPU) | V0.3 SAM ladder + VLM perturbations (3.0) | G3, G4, τ_SAM |
| Fri 16 | V0.4 tuning round 2 (Tier 0) | V0.4 Tier 1 × 2–3 settings (1.0) | choose on A, confirm on B |
| Sat 17 | `generate.py`, `verify_submission.py`, folder writer | V0.4 Tier 2 full (2.0) | **first real submission folder** |
| Sun 18 | EXPERIMENTS rows, NOTES, CLAUDE.md §2, gate summary | – (buffer) | V0 closed → planner writes **PLAN V1** (Mon 19) |

Week 1 total ≈ 11 GPU-h.

### Weeks 2–7

| Week | Experiments | GPU-h (est.) | Milestone |
|---|---|---|---|
| W2 19–25 Oct | PLAN V1 approval (Mon); V1.0 (Mon–Wed), V1.1 (Wed–Thu), V1.2 (Fri–Sat), V3.0 pilot (Sat–Sun) | 13 | best classical generator; diffusion go/no-go |
| W3 26 Oct–1 Nov | V2.0 (Mon–Tue), V2.1 CUT (Wed–Sat, training in ≤ 12 h sessions, 2 configs in parallel) | 11.5 | learned go/no-go; re-plan checkpoint on Sun 1 Nov if V3.0 or V2 changed priorities |
| W4 2–8 Nov | V3.1 (Mon–Tue), V3.2 LoRA (Wed–Fri), V3.4 SDXL optional (Sat–Sun) | 7 (+6) | best diffusion config |
| W5 9–15 Nov | V3.3 full (Mon–Tue); V4.0 assemble C1–C3, first full reports (Wed–Sun); paper outline + method section from NOTES | 8 | finalists exist |
| W6 16–22 Nov | V4.0 repeats + half swap (Mon–Wed); V4.2 ablations (Wed–Thu); **selection Fri 20 Nov** (rule §6.2, Farhan decides); paper experimental-setup section | 8 | final system chosen |
| W7 23–27 Nov | **V4.1** reproducibility (Mon 23), **freeze Tue 24**, **submit Wed 25** with go-ahead; Thu 26 = buffer for platform problems | 3.5 | submitted |
| 27 Nov–3 Dec | Paper: results, ablations, threats, replication package; self-review Wed 2 Dec; submit Thu 3 Dec | 0 | paper submitted |

Every week leaves ≥ 15 GPU-h unspent for repeats, failed sessions and re-runs; it is not spent on ideas outside the
plan. Paper notes are written continuously: every finished run's NOTES.md has a "for the paper" paragraph.

## 6. Final system, selection, submission and paper

### 6.1 Final system

One generator: `camera` (always) + the kept V1 stages + at most one of {`learned`, `diffusion`} + `self_check` with a
fallback to `camera`. The CLI is `python generate.py --data-dir <base> --out submissions/<team>` and writes the folder and
`generation_times.json`. It is deterministic per stem.

### 6.2 Choosing the final submission (there is only one)

1. **Gate:** every image passes the policy in §3.4 (fallbacks allowed and reported); V4.1 reproducibility passes; Farhan
   has looked at the contact sheet.
2. **Remove dominated finalists**: drop any finalist that another one of ours beats or matches on all of (mean of F_q
   and F_m, R_win with KID, D_clip, s/img).
3. If more than one remains, **score each with the official tie-break weights** (0.3 failure / 0.4 realism / 0.3
   diversity, `track_a_metrics.py` L435), each objective normalised from V0.0 (= 0) to the best finalist (= 1). Realism
   = R_win/16 averaged with normalised KID; diversity = D_clip.
4. **Efficiency rule:** a finalist ≥ 10× slower than another must beat it on that score by ≥ 0.10 *and* win realism
   with a CI excluding 0. Otherwise the faster one is chosen.
5. Ties and judgement calls: **Farhan decides** (Q-F5 asks his risk appetite in advance). The industrial VLM argument
   breaks remaining ties: prefer the finalist whose failure gain holds on *both* VLMs and on the industrial weak-spot
   features.

### 6.3 Submission folder and code package

```text
submissions/<team>/                      # the image archive (structure from track_a/README.md L30–63)
  simulated/  sample_XXXXX_sim.png  ×1,060   (copied byte-for-byte)
  generated/  sample_XXXXX.png      ×1,060   (960×540 RGB PNG, one per stem)
  reference/  sample_XXXXX_real.jpg ×60      (copied byte-for-byte)
  labels/     sample_XXXXX.json     ×1,060   (copied byte-for-byte)
  generation_times.json   {"total_seconds": …, "scenes": 1060, "hardware": "…"}
code/                                    # reproducible generation code, outside the image folder
  README.md (one command to reproduce, hardware, expected time), LICENSE, requirements.lock,
  generate.py, isu_gen/, configs/final.json, assets/ (LUTs, texture bank + licences, LoRA/CUT weights if used),
  MODELS.md (every model: HF id, commit hash, licence), verify_submission.py, run_eval.sh, MANIFEST.sha256
```

`verify_submission.py` checks: 1,060 generated images, unique stems, sizes 960×540, RGB, byte-identical copies of
simulated/reference/labels, timing file present, no masks or extra files. Archive format, size limits, and whether
weights may ship in `code/` are questions for the organisers (Q-O1, Q-O13).

### 6.4 Paper (due 4 Dec, target 3 Dec)

Reviewed on soundness, writing quality and replicability (`Starterkit README` L212). Planned content:
1. what the evaluator rewards (§2.1 analysis: the 60-scene dependence, failure measured against the real-photo answer,
   the metric tensions in §2.3);
2. method: camera model, bounded targeted appearance, relighting, the learned or diffusion stage, self-check and
   fallback;
3. the calibrated validity policy (V0.3);
4. results on all objectives with both VLMs, McNemar and bootstrap CIs, halves A/B;
5. ablations (V4.2);
6. threats to validity (n = 60, proxy VLMs, T4 vs L40S numerics, unknown aggregation);
7. replication package.

Figures come from the logged runs only. Real photos appear in figures only if Farhan and the organisers agree (the
dataset card raises privacy, Q-F10). Page limit and template: Q-O12.

## 7. Risks and fallbacks

| Risk | Likelihood | Impact | Mitigation / fallback |
|---|---|---|---|
| Failure already saturated at baseline (identity ≈ 100%) | medium–high (Moondream ~100% in the paper) | failure stops discriminating | G1: treat failure as a constraint; compete on realism, D_clip and efficiency |
| VLM non-determinism, or T4 numerics (fp16/fp32) ≠ organisers' bf16 on L40S | medium | small differences are noise | repeats, δ, McNemar; report as a proxy; compare on identical hardware only |
| Qwen bf16 fails or crawls on T4 | medium | no primary VLM | fp16 → fp32 fallback (V0.2); Moondream-only Tier 1 if needed |
| Validity threshold and handling unknown | high | could zero out our score | calibrated τ_SAM ≤ 0.10 default, checks 2–5, fallback, Q-O2 |
| Overfitting to the 60 / hidden test set differs | high | final score drops | global parameters only, halves, synth100 probe, no use of the scene's own photo |
| Industrial VLM behaves unlike Qwen/Moondream | high | failure gain disappears | require agreement on both VLMs; target the paper's industrial weak spots |
| Diffusion breaks geometry | high (paper) | invalid images | pilot first (V3.0), masks, ControlNet, low strength, fallback; drop if > 10% fallback |
| Efficiency penalty of diffusion | certain if used | Pareto loss | efficiency rule §6.2; the classical finalist is always kept |
| Kaggle quota or session limits; single account | medium | delays | ≥ 50% slack, Tier 0 on CPU, SAM cache, two GPUs per session; optional second account (Q-F7) |
| `/kaggle/working` filled by SAM visuals (≈ 10 GB est.) | high if ignored | crashed runs | write evaluator output to `/tmp`; keep JSON only |
| Organisers update the starter kit or metrics | medium | numbers shift | pin `2ea8759`; check the repo weekly (read-only fetch); re-run V0.0 if the metrics change |
| Belt-contrast edits judged as "hiding" a belt | medium | invalid in manual review | visibility floor c_min calibrated on real photos; ask Q-O10; drop the family if the answer is no |
| Deadline hour unknown | medium | missed submission | freeze 24 Nov, submit 25 Nov, earliest reading assumed |
| Licences of models or textures | low–medium | disqualification | MODELS.md + `Raw Dataset Collection/README.md` before use; CC0 textures only |
| Unpinned evaluator models (Qwen `main`, SAM, CLIP) change upstream | low | irreproducible numbers | record commit hashes in every report; pin them in our harness |
| Solo bandwidth (one person runs, debugs and writes) | high | items slip | the order of §4 is the priority order; V2.1 and V3.4 are the first to cut |

## 8. Open questions

### 8a. For Farhan

1. **Approve** this plan, the V0 scope (≈ 11 GPU-h in week 1) and the overall budget (≈ 95 of ≈ 195 GPU-h est.)?
2. **Registration and organiser email:** go-ahead to send them, and the **team name** (also the submission folder name)?
3. Real photos: OK to use the 60 photos as *domain-level* data (LUT, noise model, CUT and LoRA training), declared in the paper? (Default yes, evaluated with A/B.) Using a scene's *own* photo at generation time? (Default **no**.)
4. OK to run CPU-side evaluation locally (realism with VGG/Inception on CPU, SAM on ≤ 20 images) to save quota? (CLAUDE.md limits only the local *GPU* to smoke tests. Default yes.)
5. **Risk appetite for the final system:** prefer the fast classical generator unless diffusion wins clearly (the default rule in §6.2), or prioritise realism even if it is 10–100× slower?
6. Belt/shirt contrast edits within a realism-calibrated visibility floor: pursue now, or wait for the organisers' answer (Q-O10)?
7. Use the second Kaggle account (`teammate.env` exists) to double the quota? (Default no; solo.)
8. Download the extended dataset (≈ 6.5 GB without EXR, est.) only if V2.1 needs it? (Default: not needed.)
9. Paid APIs or GPU rental: confirm none. (Default none.)
10. Paper: author list and affiliation; may real photos appear in figures?
11. Confirm your local timezone (assumed Asia/Dhaka, UTC+6) for the schedule.
12. Approve adding `SSIM` and `R_win` columns to `EXPERIMENTS.md`?

### 8b. For the organisers (Farhan sends; one email)

1. Exact **deadline time and timezone**; the submission **platform**; archive format and size limit; should `simulated/`, `reference/` and `labels/` be in the archive?
2. **Validity:** is there a per-image threshold on `semantic_segmentation_score` (the example uses 0.1) or on the mean? What happens to invalid images (excluded from failure, penalised, or does the whole submission fail)? What does the manual review check?
3. **Realism scalar:** how are the 16 metrics combined for the Pareto ranking (SSIM, as in `summary.json`)?
4. **Diversity scalar:** Hamming, CLIP, or both, and how combined?
5. **Efficiency:** the CLI divides by executed scenes (60) and the notebook by generated images (1,060); which one counts? Does the timing include model loading and downloads? Will our code be re-run on `g6e.2xlarge`, and on which scenes?
6. **Hidden test set:** what does it contain (real photos? GARAGE only? passengers?), and will you run our generator on it, or will we receive the scenes?
7. Which **failure model** ranks during development (notebook: Qwen; CLI default: Moondream)? Qwen in bf16? What input resolution does the industrial system use?
8. May a generator use the **real photo of the same scene** at generation time? May the 60 real photos be used as training/statistics data?
9. May the generator use the **labels** to target edits (e.g. where the belt is)? The README lists labels as Track A inputs.
10. Is lowering a belt's **contrast or visibility** (geometry unchanged, still present) allowed, and is there a limit?
11. 50 or 60 real images (the README says both)?
12. Solution paper: template and page limit?
13. May model weights (LoRA, CUT) ship in the code package, outside the image folder?
14. Could you share raw (non-tone-mapped) instance-ID maps? The PNG colours do not match the legend exactly.

## 9. Conclusion

Closed 2026-10-13. Every experiment has a row in `EXPERIMENTS.md` and a `NOTES.md` in its kernel folder.

### Results

| Exp | What | Validity | Failure Qwen (official) | Failure Moondream | Realism (FID / KID / R_win) | Diversity CLIP | Speed | Verdict |
|---|---|---|---|---|---|---|---|---|
| E0.1 | Data deep dive, seg decoder, halves | – | – | – | – | – | – | done; decoder later found to confuse driver/baby seat (fixed in masks_v2, 450 scenes) |
| E0.2–E0.2d | Evaluation harness → fp32 Qwen, all 1,060 labels, answer cache | – | identity **50/60** | – | – | – | Qwen ≈ 46 s/scene uncached, ≈ 15 s cached real side | done; official baseline F0 = 50/60 |
| E0.0 | Untouched renders, full eval | identical | 52/60 fp16 (17 fake "!!!!" failures) | 48/60 (60-label prompt) | 133.2 / 0.137 / – | 0.079 | – | baseline |
| E0.3, E0.3b | Noise floors: SAM ladder (18 edits), Qwen on invisible edits | – | invisible edits flip 5–11 of 43 scenes | – | – | – | – | SAM AUC 0.63 → not a gate |
| E0.4 | Camera-match model | 100% (no geometry change), verify 1060/1060 | **50/60** (confirmed D+ 2, D− 1) | 24 vs 25 (same run) | **124.2 / 0.114 / 13–14 of 16** | **0.100** | 0.384 s/img | **keep**: base layer, first submission folder |
| E0.4b | 5 camera variants on SAM | – | – | – | 124.2–130.5 | – | – | camera_v2 = full, camera_safe pinned |
| E0.5 | Eval template + regression test, masks_v2, validity check | our check AUC **0.986** | reproduces E0.2d/E0.4 exactly | – | – | – | – | **pass** |

### Gates

| Gate | Result |
|---|---|
| G1 failure headroom | Qwen 0.83 (< 0.90), but only 10 scenes pass and ≈ 8 are reachable without belt edits → failure is close to saturated; compete on realism and diversity, judge failure per scene (PLAN V1) |
| G2 VLM noise | Qwen is deterministic for the same image + prompt; the V0.0 repeat differences came from the prompt (labels in the folder), not randomness. Moondream is **not** repeatable across sessions (21/60 equal real answers) |
| G3 fragility | High: invisible edits change Qwen pass/fail in 5–11 of 43 scenes → flip confirmation on jittered copies (PLAN V1 §4.3) |
| G4 SAM usable | **No** (AUC 0.63; erased phone 0.038 < JPEG q70 0.260). Our mask check (masks_v2) reaches AUC 0.986 and replaces it |
| G5 camera model | **Pass**: R_win 12/16 (A), 13/16 (B), KID better, validity by construction → base layer of every V1 generator |

### Observations

1. **Failure is near its ceiling on Qwen at baseline** (50/60, E0.2d) and the camera model does not change it (E0.4).
   Of the 50 failures, 10 exist only because Qwen is wrong on the real photo; "genuine" failures (24/60) are the
   unsaturated signal. → V1 competes on realism (0.4 weight) and diversity (0.3) and counts only confirmed, genuine flips.
2. **The evaluator has three traps we now handle**: fp16 Qwen overflows on 17 real photos (E0.0 → fp32, E0.2c); the
   failure prompt is built from every label in the folder (E0.3 → always all 1,060); Moondream answers change between
   sessions (E0.4).
3. **SAM measures texture, not structure** (E0.3/E0.3b), and even colour-only matching scores 0.20 (E0.4b). Nothing we
   tried meets the organisers' example threshold of 0.1 per image. This is the largest open risk; the question goes to
   the organisers.
4. **A cheap classical camera model wins realism** (FID −6.8%, KID −16%, R_win 13/16) at 0.38 s/image, with validity by
   construction. Everything in V1 builds on it.
5. **Our own validity check works once the masks are right**: masks_v2 fixed a driver/baby-seat confusion in 450 scenes
   (the planner review's belt rule had found 61), and the mask-based check separates valid from invalid edits with AUC
   0.986 (85.8% caught at 2% false alarms; weakest on belt-to-shirt, 53%).
6. **Process lessons**: a 5-hour silent kernel (V0.0 v1) led to the standing rule of startup lines, heartbeats and
   time limits; first pushes on a new account sometimes fail at start-up and need one re-push.

## Farhan's answers to the open questions (2026-10-12)

| Question | Decision |
|---|---|
| Plan approval | Pending |
| Team name, registration and organiser emails | Later, not now |
| Compute | Kaggle GPUs only. No GPU rental, no paid APIs |
| Timezone | Asia/Dhaka (UTC+6) for all deadline planning |
| Belt-contrast edits | Ask the organisers first: draft in `Competition Info & Starter Files/Organiser email draft - allowed transforms.md`. Until answered, belt edits stay out of any submission candidate (V1.0 may still measure them for research) |
| Fast classical vs slow diffusion | Decide from measured metrics: compare camera-match (V0.4) against the diffusion pilot (V3.0/V3.1) on validity, realism, failure, diversity and s/scene, at the V1 re-plan and the V3 go/no-go gate |
| Use of the 60 real photos | Checked against the rules (see below). Domain-level use: yes. A scene's own photo as generator input: no |

Evidence for the real-photo decision:
- `track_a/README.md:50-51`: "Real images are a target distribution and do not need one-to-one filename pairing."
  The starter notebook copies them into `reference/` "as a separate reference distribution" (participant_starter.ipynb,
  cell 12). Using them as the target domain (colour statistics, style transfer, fine-tuning) is what they are for.
- README FAQ (Track B, line 291): the real images are "provided for training and validation and are released under
  the MIT license". Website: "Provided data are released under the MIT License."
- The organisers' own paper (ISU-Test §5.1) fine-tuned style transfer on simulated images plus one real scene.
- Against own-photo input: final evaluation uses "a withheld extended dataset" (README) and generation time is
  re-measured on g6e.2xlarge, so the generator must work on scenes that have no real photo. The 1,000 scenes
  00060–01059 have none either. Pasting the scene's own photo also makes the VLM answer the same on both images, so it
  lowers our failure rate (the evaluator's `identical_inputs` branch, track_a_metrics.py:318). It is pointless and
  looks like leakage.
- Still to confirm with the organisers (question 5 in the email draft).
- Labels: `translate(simulated_image, stem, label, **kwargs)` (participant_starter.ipynb, cell 10) passes the label to
  the generator, so label-aware edits look intended (question 3 in the email draft).

### Update 2026-10-12: primary VLM

Farhan spoke with the organisers: the focus is on **Qwen2.5-VL-3B**. F_q is the failure number that decides every
experiment and the final selection. Moondream2 (F_m) is still reported and used as a secondary guardrail, but the
§3.3 rule "no drop on the other VLM" becomes a warning to investigate, not a condition for evidence.
