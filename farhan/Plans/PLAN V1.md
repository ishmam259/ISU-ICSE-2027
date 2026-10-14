# PLAN V1: targeted appearance edits + go/no-go pilots for learned and diffusion generators

**Approved by Farhan 2026-10-13** (git: both on `main` with file ownership, §5). Written 2026-10-13; **revised the same day after the planner review** (`Plans/PLAN V1 - planner review.md`: verdict
"approve with changes", all 15 edits and the cuts applied, see §9). **Supersedes the week-2 part of `PLAN V0.md`.** Scope
is **the next phase only**: no day-by-day schedule, no weeks 3–7. PLAN V2 is written from this plan's Conclusion.

**Executors:** **Farhan Tahsin Khan (F)**, Kaggle `farhantahsinkhan`. **Ishmam Tahmid (I)**, two Kaggle accounts of his
own (each 2× T4). Each person should be able to work from this file + `CLAUDE.md` without asking the other.

---

## 0. What V0 taught us (the facts this plan is built on)

| Fact | Number | Source | Consequence for V1 |
|---|---|---|---|
| Official Qwen baseline (untouched renders, fp32, official 967-char prompt) | **50/60 fail (83%)** | E0.2d | Failure is near its ceiling |
| Pass sets move with the generator | identity passes 00000, 06, 17, 27, 30, 31, 34, 35, 47, 58; **camera_v1 passes 00000, 17, 21, 27, 30, 34, 35, 40, 47, 58** (06, 31 out; 21, 40 in), real-photo answers identical 60/60 | E0.2d, E0.4 | Targets are the **reference generator's** pass set, measured at entry. 00027 and 00030 are a belted driver and nothing else → with belt edits out, the realistic Qwen ceiling is ≈ +8 |
| Qwen is deterministic per image + prompt, but brittle | invisible edits change pass/fail in 5–11 of 43 scenes; no-edit noise flips ≈ 20% of passing scenes (2/10 identity → camera_v1) | E0.3, E0.4 | "≥ 3 of 10 flip" happens by chance ≈ 32% of the time → flips must be **confirmed** (§4.3) |
| 10 of the 50 failures are "anti" failures | Qwen is wrong on the real photo and right on our image | review M3 | They will not transfer to a stronger industrial VLM. **Genuine failures** (our image wrong vs the label on a feature Qwen gets right on the photo): 24/60 → **36 scenes of headroom**, a second, unsaturated signal |
| Moondream and Qwen disagree on what passes | only 00030 passes on both | E0.0, E0.2d | Moondream is a guardrail (report it, never a veto) |
| camera_v1 (V0.4) | Qwen 50/60, realism R_win 13/16, FID 124.2 vs 133.2, KID 0.114 vs 0.138, 0.39 s/image | E0.4 short | Realism lever works, cheap, costs no failures |
| SAM vs camera variants | full 0.249 · no blur 0.255 · no blur/noise 0.253 · no blur/noise/JPEG/hot pixels **0.201** · colour-only **0.201** (R_win 13 / 9 / 9 / 11 / 10) | V0.4b | **Colour/exposure matching itself drives SAM (≈ 0.20)**; JPEG + noise add ≈ 0.05. No camera variant comes near 0.10 |
| Organisers' example validator | `max_semantic_drift = 0.1` per image (`test/example_custom_translator.py:271`); camera_v1: **0/60 images ≤ 0.10** (min 0.138); brightness ×0.8–1.2 already has p95 0.09–0.12 | review R3, E0.3 | **Largest external risk.** If they apply 0.1, every photometric camera model fails. The SAM question goes to the organisers first (§8) |
| masks_v1 class swap | 61/1,060 scenes (5 scored: 00036, 37, 48, 53, 56) had the driver labelled as belt and the baby seat as driver | review M7, fixed in masks_v2 | Validity checks and object targeting use **masks_v2** |
| Tie-break weights | realism 0.4, failure 0.3, diversity 0.3 | `track_a_metrics.py:435` | With failure saturated, **realism and diversity are where V1 can win** |
| Official CLIP diversity | over the **failing scenes among the 60** (`evaluator_cli.py:226-233`), baseline 0.079 | E0.0 | Computable on CPU at T0; no 1,060 run needed |
| Efficiency | CLI divides `total_seconds` by the **executed scenes (60)**, not the images (`evaluator_cli.py:238-241`) | review R8 | Report both s/image and CLI s/scene; a per-image time budget protects our strongest objective |

**Entry conditions for V1** (F owns these; finish V0 first):
1. **masks_v2**: the decoder fix (driver ranked by right-half pixels; left-centred "driver" plateaus become the baby seat
   when the label has one) re-decoded on all 1,060; sanity rules pass (belt px ≤ 0.3 × driver px; a labelled baby seat
   has ≥ 3,000 px of class 13); overlays of all 60 scored scenes eyeballed; README corrected (the bottle claim);
   `validity_check.py` recalibrated on masks_v2. At generation time, a scene whose decode fails the sanity rules takes
   the **camera-only path** (hidden test set, review R7).
2. **camera_v2 chosen** from V0.4b by half-B realism (the LUT is fitted on half A): default = **full** (best realism; its
   SAM is only 0.05 above the lowest variant). The **no-blur/noise/JPEG/hot-pixel variant is pinned as `camera_safe`**,
   so every V1 family can be rebuilt on it with one flag if the organisers enforce a low SAM threshold.
3. **Evaluation template regression test** (§3.2): its first run reproduces E0.2d (50/60, identical per-scene flags) and
   E0.4-short (50/60, R_win 13/16, SAM 0.249) exactly, from the caches.
4. **Reference T1 run for camera_v2** on the 60: its pass set = the V1 failure targets.
5. V0.4 full run (1,060 images, first complete submission folder, not submitted) and PLAN V0 `## Conclusion`. **Done.**
6. **Pinned generator environment** (reproducibility, E0.4 finding: local vs Kaggle images differ by ≤ 11 grey levels in
   351/580): `requirements-generator.txt` pins Pillow, numpy, opencv; the eval template installs exactly these before
   `gen` and logs the versions; a 20-scene hash test (`Scripts/repro_check.py`) must give identical files on Kaggle and
   locally. Every generator family adds its scenes to this test.

---

## 1. Non-negotiables (both people, every run)

1. **Validity is a hard gate** (CLAUDE.md §0.8). Never add, remove, move or reshape a person or object; never make a belt,
   phone, bottle, can, suitcase, baby seat or baby invisible. **Updated 2026-10-13 (Lev's ruling of 2026-10-03, via
   Ishmam's TEAM_UPDATE):** these 20 features must keep their ground-truth value: `driver_phone`, `driver_safety_belt`,
   `codriver_safety_belt`, `passenger_codriver`, `passenger_codriver_head_angle`, `passenger_rear_seat_left/right`,
   `passenger_rear_left/right_head_angle`, `passenger_rear_left/right_safety_belt`,
   `phone/colabottle/colacan_codriver_seat`, `suitcase`, `suitcase_location`, `suitcase_pose`, `baby_seat`,
   `baby_seat_orientation`, `baby` (= the kit's `public_features()`). **Everything else may change, including clothing
   type and t-shirt colour**, emotion, gender, environment and lighting. Clothing-colour edits are therefore allowed
   (the old "never change a colour class / never edit clothing" rule is withdrawn); the belt must keep its place and
   shape and stay visible.
2. **Never use a scene's own real photo at generation time.** Real photos may be used only pooled and fitted on half A.
3. **Belt guard stays** (belt presence is fixed by Lev's ruling; its look is not covered yet, question in the combined
   email). The `driver_seatbelt` contrast_keep vs the reference must stay ≥ 0.9 (§3.3). A darker shirt *under* the
   belt is a clothing edit, not a belt edit, and is allowed as long as the guard holds.
4. **Same measurement for everyone**: the shared evaluation template (§3.2). No one-off scoring scripts.
5. **Halves for anything fitted to the real photos**: fit on half A, decide on half B
   (`Processed Dataset/splits_v1/paired_halves.json`). Failure is decided on all 60 with flip confirmation (§4.3), not
   by halves.
6. **Every Kaggle run shows live progress**: STARTUP lines within seconds, a 60 s heartbeat, a time limit per stage.
   No log after 5 minutes = cancel and re-push.
7. **Nothing is submitted, registered or emailed** without Farhan's explicit go-ahead. Kernels private; repo private;
   tokens only in gitignored `*.env`.
8. **Pin everything**: model revisions (HF commit hashes), seeds (per stem), package versions, in each kernel's NOTES.md.
9. **Physically plausible edits only**: shadows come from occluders in the depth map, glare from a plausible light
   direction (window normal from depth). No painted blobs (the manual review looks for "realistic", README FAQ).

---

## 2. Who owns what

| | **Farhan (F)** | **Ishmam (I)** |
|---|---|---|
| Kaggle | `farhantahsinkhan` | his two accounts (2× T4 each) |
| Generators | **Classical stack**: camera_v2 + camera_safe (entry), V1.0 targeted appearance, V1.1 relighting, V1.2 diversity | **AI generators, pilots only**: V1.4 SD1.5 + ControlNet diffusion, V1.3 photoreal style transfer |
| Evaluation | Shared code (`Scripts/`, `isu_gen/`), evaluation template + regression test, masks_v2, **V1.6 third-VLM proxy**, `CLAUDE.md`, `Plans/`, `RESULTS.md`, submission folders | **V1.5 validity review**: per-family graded ladders, threshold labels, eyeball review of Farhan's candidates |
| Cross-review | signs off Ishmam's V1.3/V1.4 contact sheets | signs off Farhan's V1.0–V1.2 contact sheets |
| Est. GPU | ≈ 9 GPU-h | ≈ 7 GPU-h |

Each person owns whole generator families end to end and only appends to shared logs. All scoring goes through one
template, so numbers are comparable. Each person's candidates are signed off by the other.

---

## 3. Shared contracts (F builds once, before V1.0 starts)

### 3.1 Generator interface
Every generator is a `Translator` subclass in `Scripts/translator.py` (or `isu_gen/<family>.py` imported there):
`translate(image, auxiliary_data) -> image`, `auxiliary_data = {"stem", "label", "mask", "depth", "canny"}` (mask =
masks_v2; on hidden scenes the decoder runs inside the generator and its time counts). Deterministic per stem (seed =
scene number). `camera_v2` (or `camera_safe`) runs last in every classical chain. The submission folder is written only
by `Scripts/make_submission.py` and checked by its `--verify-only`.

### 3.2 Evaluation tiers (one template, `Kernels/_eval_template/`, derived from `V0.4_camera-match/run.py`)

| Tier | Where | Scenes | What it measures | Cost |
|---|---|---|---|---|
| **T0** | local CPU | half A (fit) / half B (decide), 30 each; CLIP on fixed stem sets | validity checks, realism (paired-bootstrap ΔKID, R_win with 1% tolerance), **CLIP diversity on two fixed stem sets** (all 60, and ref's failing set), s/image | 0 GPU-h |
| **T1** | Kaggle | the 60 | Qwen fp32 failure (cached answers) **+ flip confirmation** (§4.3), Moondream (report), official SAM incl. "% images ≤ 0.10", official realism, official CLIP | ≈ 0.6 GPU-h |
| **T2** | Kaggle | all 1,060 | folder + `verify` + our validity on 1,060 + **official SAM on all 1,060** (both GPUs, ≈ 1.6 h wall, est.) | ≈ 2 GPU-h; **only for the assembled classical candidate C1** |

The template returns `reports/{fail60_qwen32, flips_confirmed, moon60, sam60, realism60, clip60, validity, summary}.json`
with the same keys for everyone. Answer caches (key = image hash + prompt hash) are shared Kaggle outputs, seeded from
`isu-v0-2d-failure-cache`, and **mirrored to the repo within 15 minutes of a run** (never only on one account).
**Regression test** (entry condition 3): reproduce E0.2d and E0.4-short exactly from the caches (≈ 0.3 GPU-h, est.).

### 3.3 Validity policy for V1 (replaces V0 §3.4; SAM is reported, not a gate)
Each family's change is measured **against camera_v2 applied to the same render with the same seed**, which isolates what
the family itself did (camera_v2 vs the render is checked once, on all 1,060). An image is valid only if:
1. **Mask check** (`Scripts/validity_check.py` on masks_v2): every protected object keeps its edges
   (edge_corr ≥ τ_edge[class]) and stays distinguishable from its surroundings (contrast_keep ≥ τ_contrast[class]).
   Thresholds per object class come from V1.5(a)'s graded ladders of **V1's own edit types**, not only V0.3's gross edits.
2. **Colour class kept** (shirt, suitcase, phone), from mask-region L*/hue vs camera_v2.
3. **Visibility floor, relative**: each protected object's mean luminance ≥ 0.5 × its camera_v2 luminance (est.; set on
   the V1.5 ladder).
4. **Belt guard**: `driver_seatbelt` contrast_keep vs camera_v2 ≥ 0.9 (while the email is unanswered).
5. **SAM, relative**: per-image SAM ≤ SAM(camera_v2, same image) + 0.10; candidate mean ≤ ref mean + 0.05. Every report
   adds "% images with SAM ≤ 0.10".
6. **Eyeball** (V1.5(b)): the other person signs off the contact sheet.

Generators run checks 1–4 inside `translate()` and **fall back to camera_v2** for any image that fails. Fallbacks are
counted, on the 60 and on the 1,060. **A candidate needs 100% valid images (after fallback) and ≤ 5% fallbacks.**

### 3.4 What every run reports
EXPERIMENTS.md row as today; the extra columns below go in the kernel's NOTES.md until Farhan approves new columns
(CLAUDE.md §6): confirmed D+ / D− (§4.3), genuine-failure scenes and their change, anti-flip count, fallback % on the 60
and on the 1,060, % SAM ≤ 0.10, s/image including decoding and checks, CLI s/scene (total ÷ 60), CLIP on the fixed 60,
ΔKID with its bootstrap CI, the per-feature flip table and the contact-sheet link.

---

## 4. Experiment registry (pre-assigned IDs; add a row before running anything new)

Reference generator for every comparison: **camera_v2** ("ref"). P0 must run, P1 should run, P2 only if time allows.

| ID | Owner | Idea | Hypothesis | GPU-h | Success threshold (vs ref) | Stop condition | Depends | Pri |
|---|---|---|---|---|---|---|---|---|
| **V1.0_targeted-appearance** | F | Mask-based, label-aware edits, each family scored separately: **(a)** rear-cabin and baby-seat zone shading from depth-based occluders (bounded by §3.3.3); **(b)** light on small objects: specular glare/reflection on phone, can/bottle and suitcase from a plausible light direction, incl. phone screen on/off glow; **(c)** baby-seat fabric shading/texture (colour class kept). Levels of (a) and (b) calibrated on region statistics pooled from half-A photos (rear-zone luminance ratio, frequency of highlights), so edits move *toward* the photos. Strengths (1–2 per family) chosen at T0 on validity + realism only, **never on Qwen**. Belt contrast only behind `--belt` (off); seat-fabric swaps wait for the organisers ("interior look and feel", README:63) | Occlusion-like shading and glare break the industrial VLM's weak spots (rear luggage, baby seat, small objects) | 3.0 | **Confirmed D+ − D− ≥ 3, D− ≤ 2, and ≥ 2 confirmed D+ are genuine** on features of objects the family edited (§4.3); validity 100% with ≤ 5% fallback; realism non-inferior (§4.3.3) | A family with no confirmed net gain after one T1 round (2 strengths), or > 2% check failures after one fix → drop it | entry conditions | **P0** |
| **V1.1_relight-depth** | F | Depth-based relighting at **constant mean exposure** (the real camera auto-exposes to 88–98): window light direction, hardness, colour temperature; cast shadows from depth only. One capped low-light variant with camera_v2 gain noise | Light redistribution adds visual diversity and some VLM difficulty without costing realism | 2.0 | CLIP (fixed 60) ↑ ≥ 0.02 **or** confirmed net failure gain ≥ 3 (§4.3); realism non-inferior; validity 100% | Every setting that moves failure or diversity fails non-inferiority → keep only a mild variation for V1.2 | entry conditions | P1 |
| ~~**V1.2_diversity-sweep**~~ **CLOSED 2026-10-13 (Farhan): superseded by TEAM_UPDATE task 4 (edits stacked on v3c); code kept (`DiversityTranslator`, Tier-0 `--clip`), smoke-tested only, no result counted** | F | Seeded per-scene variation strength λ ∈ {0, 0.25, 0.5, 1} over the kept V1.0 + V1.1 parameters, sampled within the spread of the half-A photos; all at T0 (CPU), then one T1 for the chosen λ; the assembled **C1** then gets T2 | Variation within the real photos' own spread raises CLIP diversity at little realism cost | 1.0 (+ 2 for C1's T2) | Some λ with CLIP (fixed 60) ↑ ≥ 0.03 and realism non-inferior | No such λ → λ = 0 | V1.0, V1.1 | P1 |
| **V1.3_photoreal-st-pilot** | I | Structure-preserving photoreal style transfer (WCT2 first; AdaIN-type fallback), style references from **half-A** photos by global statistics (never the scene's own photo), outside protected masks or at low weight inside. Avoid double colour correction: run with camera_v2's LUT off, or use LUT-matched references. **One round**, T0 then T1 | A learned texture transfer adds realism the LUT cannot. Honest note: the paper's NST gain (FID −4.8%) is smaller than camera_v1's own (−6.8%), so this bar is expected to fail | 2.0 | ΔKID vs ref ≤ −10% (bootstrap CI excludes 0) on half B **or** R_win ≥ 10/16 vs ref; validity 100% with ≤ 5% fallback; ≤ 1 s/image T4; SAM rule §3.3.5 | Not met after one round → drop; go/no-go into PLAN V2 | entry conditions | P1 |
| **V1.4_sd15-controlnet-pilot** | I | SD1.5 + ControlNet (canny + depth) img2img, strength {0.2, 0.35}, 15 steps, fp16, prompts per lighting setting (no scene identity), protected masks composited back from camera_v2 with feathering and a halo check; **10 scenes** (5 paired from half A, 5 synthetic with passengers) × 4 configs, then the best 2 configs at T1. Practical notes: pad 540 → 544 and crop back; the provided "canny" is anti-aliased Freestyle lines, so compare with OpenCV Canny on the render; check depth orientation (near = bright for ControlNet-depth); use the `stable-diffusion-v1-5/stable-diffusion-v1-5` mirror (the runwayml repo was taken down), pin commits, record licences (CreativeML OpenRAIL-M, ControlNet v1.1) | Strong structure conditioning, low strength and masks keep geometry (unlike the editors in the ISU-Test paper) and give the biggest realism gain | 3.0 | ≥ 1 config passes §3.3 on 10/10 scenes **and** wins a **blind test**: ≥ 10 pairs vs camera_v2, left/right randomised, Farhan prefers diffusion in ≥ 8. Then at T1: ΔKID ≤ −20% vs ref (CI excludes 0), validity 100% with ≤ 5% fallback; s/image incl. model load reported (est. 3–6 s on T4) | No config passes on the 10 → drop diffusion; budget moves in PLAN V2 | entry conditions | **P0** |
| **V1.5_validity-review** | I | **(a)** For each V1 family, a graded ladder (strength 0 → "object unrecognisable") on ≈ 20 scenes; Ishmam marks where each object stops being recognisable → per-class τ and the relative luminance floor. **(b)** For every candidate: contact sheet of **all 60 scored scenes** + 40 random synthetic scenes with ≥ 1 passenger + the 20 lowest by our check, judged valid/invalid with reasons; Farhan reviews Ishmam's candidates and Ishmam reviews Farhan's. **(c)** Per changed scene: is the flip genuine or anti, and on which object | Automated checks miss what a person sees; cross-review catches each person's blind spots | 0 (CPU) | Every candidate has a signed-off review in its NOTES.md; any invalid image found by eye → a new automated check or a fix before the candidate counts | – | masks_v2, every candidate | **P0** |
| **V1.6_third-vlm-proxy** | F | A larger open VLM as an "industrial" proxy (Qwen2.5-VL-7B in 4-bit or InternVL2-8B on T4; pinned). Pilot gate: ≤ 2/60 unparseable real-photo answers (watch for fp16 overflow as with Qwen-3B). Then **baseline first**: identity and camera_v2 on the 60 (real answers cached), then the V1.0 survivors | An unsaturated third VLM is the only failure signal not already near its ceiling; edits that break 3 VLMs are more likely to transfer | 1.5 | Pilot passes and both baselines measured before V1.0 decisions are final | Does not fit, > 2 unparseable, or > 1 GPU-h for 120 answers → drop | entry conditions | P1 |

**Total ≈ 16.5 GPU-h** (est.; F ≈ 9.5 incl. regression test, C1 T2 and SAM-1060; I ≈ 7 incl. T1 runs). With 40%
contingency ≈ 23 GPU-h, well inside the weekly quotas. People's time, not GPU, is the binding constraint.

### 4.1 Expected effect on each objective (est.)

| ID | Validity risk | Failure (Qwen: official / genuine) | Realism | Diversity | Efficiency |
|---|---|---|---|---|---|
| V1.0 targeted | medium (shading, glare near small objects) → fallback | official 0 to +4 of ≈ 8 reachable; genuine ↑ 0 to +8 | ≈ (calibrated toward photos) | CLIP ↑ small | + 0.05–0.2 s CPU |
| V1.1 relight | low–medium (constant exposure) | ± | ± | CLIP ↑ 0.02–0.05 | + 0.1–0.3 s CPU |
| V1.2 λ sweep | low | ± | ↓ at large λ | ↑ with λ | ≈ |
| V1.3 style transfer | low–medium | ± | ΔKID −3 to −8% (likely below the bar) | ≈ | 0.2–1 s GPU |
| V1.4 diffusion | **high**, measured on 10 scenes first | ± | ΔKID −10 to −30% if valid | ↑ (prompts) | 3–6 s/img T4 (≈ 1–2 s on the final L40S) |
| V1.6 proxy | – | measures transfer | – | – | – |

### 4.2 Design rules for every generator
- Allowed inputs: the render, its label, masks_v2, depth, canny, and global assets fitted on half A. Not allowed: the
  scene's own real photo, the other half's photos (in V1), any test-time query to a VLM.
- Never: warp geometry (no fisheye matching), crop/resize content, add objects (blankets, canopies), erase or fully
  hide an object, change a colour class, edit faces or clothing, use adversarial noise aimed at a specific VLM.
- Keep JPEG, blur and noise at camera_v2 levels; add none of your own (V0.3b, V0.4b: they raise SAM).

### 4.3 Decision rules (how a result becomes "keep" or "drop")
1. **Validity first**: a run that fails §3.3 is not scored, whatever its failures.
2. **Failure, per scene, with confirmation** (replaces the draft rule):
   - (a) Strengths are chosen at T0 on validity + realism only, never on Qwen.
   - (b) Score failure **once on all 60** at T1 against ref; list D+ (ref passes → candidate fails) and D−
     (ref fails → candidate passes).
   - (c) **Confirm each changed scene**: in the same kernel, re-score it on 2 imperceptibly jittered copies (±1 LSB, two
     seeds) of both the candidate and ref; a flip counts if it holds in ≥ 2 of 3 copies on both sides (≈ 5–10 min, est.).
   - (d) **Keep** a family if confirmed D+ − D− ≥ 3, confirmed D− ≤ 2, **and** ≥ 2 confirmed D+ are **genuine** (our
     answer wrong vs the label) on features of objects the family edited.
   - (e) Report the change in genuine-failure scenes (headroom 36) and the V1.6 proxy as supporting evidence.
   - (f) **Moondream**: reported; a drop > 5 scenes triggers a look at the images and a note, never a veto.
   - (g) The official total failure number is reported but never decides alone.
3. **Realism, non-inferiority with a paired bootstrap**: ΔKID vs ref over scenes, ≥ 200 resamples, Inception features
   cached, CPU. Non-inferior = the 90% CI upper bound of ΔKID ≤ +5% of ref (est.). "Better" = the CI excludes 0 below.
   R_win is reported with a 1% relative tolerance (a metric within 1% is a tie; exact_match is always a tie, so the
   maximum is 15). FID only on all 60, never on 30-image halves (rank-deficient covariance there; KID subsets are all
   identical at n = 30).
4. **Diversity**: CLIP mean cosine distance on the two fixed stem sets (T0); the official value (candidate's own failing
   set) is reported from T1.
5. **Combining**: kept V1.0 families + kept V1.1 settings + the V1.2 λ → **classical candidate C1** (T2, incl. SAM on
   1,060). A kept V1.3 or V1.4 becomes candidate **C2** (learned) or **C3** (diffusion) for PLAN V2's selection.
6. **Tie-breaking between two settings of one family**: the official weights (realism 0.4, failure 0.3, diversity 0.3),
   each objective normalised from ref (0) to the best setting (1). Faster wins if within 0.05.

---

## 5. Git workflow and file ownership (private GitHub repo, both on `main`)

1. F adds I as a collaborator on `github.com/ishmam259/ISU-ICSE-2027` (folder `farhan/`; migrated 2026-10-13). I clones it, creates his own
   gitignored `kaggle.env` and `HF.env`, downloads the data (`python Scripts/download_data.py`), and attaches the base
   Kaggle dataset `farhantahsinkhan/isu-challenge-base-v0` to his kernels (currently **public**; if Farhan makes it
   private again, he shares it with Ishmam's accounts — open item §8).
2. Loop for both: `git pull --rebase` → work → commit → `git pull --rebase` → `git push`. Push a run's reports and any
   new answer-cache entries within 15 minutes of it finishing and tell the other person.
3. Ownership (edit only your own):

| File / folder | Who edits |
|---|---|
| `Kernels/V1.0*`, `V1.1*`, `V1.2*`, `V1.6*`, `Kernels/_eval_template/`, `Scripts/` (shared code), `Processed Dataset/masks_v2/`, `isu_gen/camera*`, `isu_gen/targeted*`, `isu_gen/relight*` | F |
| `Kernels/V1.3*`, `V1.4*`, `V1.5*`, `isu_gen/style*`, `isu_gen/diffusion*`, `Processed Dataset/validity_v1/review/`, `Processed Dataset/validity_v1/ladders/` | I |
| `CLAUDE.md`, `Plans/`, `RESULTS.md` (best scores), `submissions/` | F. If I finds a bug in shared code, he commits a minimal fix prefixed `FIX Scripts:` and tells F. **Never change the eval template, halves, masks or validity thresholds silently** |
| `EXPERIMENTS.md` | both, **append-only**, one row per finished run (`.gitattributes` `merge=union`) |
| `RESULTS.md` "In flight" | each person edits only their own line |

---

## 6. Order of work (dependencies, not dates)

1. **F (entry)**: masks_v2 → camera_v2/camera_safe → evaluation template + regression test → ref T1 run (targets) →
   V0.4 full run → V0 Conclusion → tell I. Then V1.6 pilot + baselines early (it informs V1.0 decisions).
2. **I (setup, in parallel)**: repo, data, a throwaway GPU "hello" kernel on each of his accounts (prints GPUs, lists
   `/kaggle/input`, downloads the pinned SD1.5 + ControlNet weights) to catch verification or internet problems early.
   V1.4 local prototypes and the V1.5(a) ladders can start before the template is ready.
3. **In parallel**: F runs V1.0 (P0), then V1.1; I runs V1.4 pilot (P0) and V1.5 (P0), then V1.3 (P1).
4. ~~F: V1.2 once V1.0/V1.1 are decided → classical candidate C1 at T2.~~ Closed 2026-10-13: the kept V1.0/V1.1 edits are stacked on v3c instead (TEAM_UPDATE task 4).
5. Close V1: `## Conclusion` (every experiment, every objective, verdict) → PLAN V2 (learned translation and full
   diffusion only if their pilots passed; finalist selection).

---

## 7. Risks and fallbacks

| Risk | Likelihood | Effect | Mitigation |
|---|---|---|---|
| **Organisers apply SAM ≤ 0.1 per image** | unknown | every photometric camera model is invalid on almost every image (camera_v1 0/60, camera_safe ≈ 0/60) | ask first in the email; `camera_safe` pinned; report "% SAM ≤ 0.10" everywhere; if confirmed → re-plan the base layer (milder colour matching) before anything else |
| Realism edits move answers *toward* the real photo → fewer failures | medium | official failure drops | confirmed D−/D+ rule (§4.3.2); keep only families that do not lose scenes |
| Qwen noise mistaken for gains | high | wrong keeps | flip confirmation on jittered copies; ≥ 2 genuine flips on edited objects |
| Anti failures inflate gains | medium | gains that do not transfer | genuine/anti split in every report; V1.6 proxy |
| Diffusion breaks geometry (ISU-Test paper) | high | V1.4 fails | masks composited from camera_v2, low strength, 10-scene pilot, blind test |
| Our validity check passes something a person would call invalid | medium | invalid submission | per-family ladders, cross-review on all 60 scored scenes, fallback to camera_v2 |
| Mask decoder fails on hidden scenes | medium | wrong protection regions | sanity rules at generation time → camera-only path for that scene |
| Belt contrast changed by proxy (shading over the driver) | medium | breaks Farhan's rule | belt guard ≥ 0.9 vs camera_v2 in §3.3.4 |
| "Interior look and feel" / "realistic" rules (README:63, FAQ) | low–medium | a family judged invalid at manual review | seat-fabric swaps held until the organisers answer; physically plausible edits only (§1.9) |
| Kaggle start-up hangs (seen 3× on new accounts) | medium | lost time | 5-minute rule, re-push |
| Kaggle's one-account-per-person rule | – | account suspension | each person uses only their own accounts; caches mirrored to the repo |
| Organisers rule against an edit type | low–medium | a family becomes unusable | every family is a separate flag; candidates can drop one without rebuilding |

---

## 8. Open items (Farhan decides)

- **Organiser email** (updated 2026-10-13): one combined email with Ishmam's, drafted in
  `Competition Info & Starter Files/Organiser email draft - allowed transforms.md`; **Ishmam reviews it before it goes
  out**. Clothing colour is answered (allowed, Lev 2026-10-03) and dropped. Kept: SAM threshold and how validity is
  used (most urgent), belt appearance, interior textures, efficiency ÷60 vs ÷1,060, use of the 60 real photos, labels
  as generator input.
- **Registration**: done. Team **IUT_event_horizon** (Farhan + Ishmam), Track A (Lev's welcome email).
- **Base Kaggle dataset**: now public (CLAUDE.md §8 still says private). Keep public, or make it private and share it
  with Ishmam's accounts.
- **Ishmam's Kaggle usernames**: add to CLAUDE.md §8 when known.
- **V1.6 owner**: Farhan by the split (evaluation); Farhan may move it to Ishmam.
- **EXPERIMENTS.md columns**: approve the extra columns of §3.4, or keep them in NOTES.md.

---

## 9. Changes from the first draft (planner review applied)

| Review item | Change made |
|---|---|
| E1/edit 3 | Per-image SAM ≤ 0.30 → relative rule (≤ camera_v2 + 0.10); "% ≤ 0.10" reported; camera_safe pinned; SAM on 1,060 for C1 |
| E2/edit 6 | Failure targets = ref's pass set from the entry T1 run; ceiling ≈ +8 stated |
| E3, E4, R1/edit 1 | New failure rule: T0 strength choice without Qwen; all 60 once; jitter confirmation; D+ − D− ≥ 3, D− ≤ 2, ≥ 2 genuine; Moondream never a veto |
| E5/edit 5 | CLIP diversity at T0 on fixed stem sets; T2 only for C1 |
| E6, M7/edit 2 | masks_v2 entry condition (done: decoder fix + re-decode, see `Processed Dataset/masks_v2/README.md`) |
| E7 | Official SAM on all 1,060 for C1 (cost line added) |
| E8, R4/edit 4 | Checks vs camera_v2 output with the same seed; per-family ladders; relative luminance floor |
| E9/edit 11 | V1.3 → P1, one round, honest note, no double colour correction |
| E10 | Dataset public/private made an open item |
| E11/edit 7 | Paired-bootstrap ΔKID non-inferiority; R_win with 1% tolerance; FID only on 60 |
| R5/edit 6 | Belt guard ≥ 0.9 as a test |
| R6/edit 8 | Three new email questions; SAM question marked most urgent |
| R7 | Decoder sanity check → camera-only path on hidden scenes; decode time counts |
| R8/edit 14 | s/image and CLI s/scene both reported |
| R9/edit 9 | Template regression test as an entry condition |
| R11/edit 13 | Eyeball all 60 scored + 40 synthetic-with-passengers + 20 lowest; cross-review |
| R12/edit 10 | V1.6 → P1, owner F, baseline first |
| R14/edit 12 | SD1.5 practical notes; defined blind test |
| edit 15 | V1.1 at constant mean exposure; low light one capped variant |
| §5 cuts | Shirt prints dropped; phone glow merged into (b); T2 diversity runs dropped; dusk not the main V1.1 setting |

---

## Conclusion (written 2026-10-14 by Farhan's line; Ishmam writes the next plan)

V1 ran from 2026-10-13 to 2026-10-14. Mid-plan two things changed its course: Lev's ruling (2026-10-03, learned
2026-10-13: 20 fixed features, clothing colour allowed) and Ishmam taking over planning with TEAM_UPDATE tasks 1-5
(v3c cross-checks and stacking our edits on v3c). Every number below is on the 60 scored scenes with our eval template
(Qwen2.5-VL-3B **fp32**, all 1,060 labels, flip confirmation by 2 jittered copies, §4.3), unless marked otherwise.
Row ids refer to `EXPERIMENTS.md`; details and per-scene flips are in each kernel's `NOTES.md`.

### Results

**Reference and entry runs**

| Id | Run | Qwen | Confirmed vs ref (D+ / D− / net, genuine) | FID / KID | Other | Verdict |
|---|---|---|---|---|---|---|
| E1.0-ref | camera_v2 vs camera_safe | 50 vs 47 | 3 / 0 / +3, 2 | 124.2 / 0.113 | SAM 0.248; mask check 60/60 | camera_v2 = V1 reference |

**Our edit families on camera_v2 (ref = camera_v2, 50/60)**

| Id | Setting | Qwen | D+ / D− / net, genuine | FID / KID | Tier-0 fallback | Verdict |
|---|---|---|---|---|---|---|
| E1.0 | shade 0.2 | 49 | 1 / 2 / −1, 0 | 119.9 / 0.108 | 2% | drop |
| E1.0 | shade 0.4 | 47 | 1 / 4 / −3, 1 | **118.4 / 0.105** | 3% | drop (best KID) |
| E1.0 | glare 0.2 | 47 | 0 / 0 / 0, 0 | 123.8 / 0.113 | 2% | drop |
| E1.0 | fabric 0.2 | 48 | 0 / 1 / −1, 0 | 123.6 / 0.113 | 0% | drop |
| E1.0 | **fabric 0.4** | **52** | **3 / 1 / +2, 3** | 124.1 / 0.113 | 0% | drop (closest: all 3 gains genuine, on the baby seat it edits) |
| E1.0-T0 | glare 0.4 | – | – | – | 30% | dropped at Tier-0 |
| E1.0-shirt-T0 | dark shirt 0.5/0.8 × belt floor 0.9/0.6 | – | – | (meaningless) | 8–17% | **invalid**: colour-guessed shirt mask darkened skin/face; parked |
| E1.1 | relight right_cool 0.5 | 43 | 2 / 5 / −3, 0 | 119.0 / 0.112 | 3% | drop |
| E1.1 | relight right_cool 0.35 | 48 | 1 / 3 / −2, 0 | **116.9** / 0.107 | 2% | drop (best FID) |
| E1.1-T0 | left_soft, left_hard, lowlight, right_soft | – | – | ΔKID +0.003 to +0.021 | 2–10% | dropped at Tier-0 |
| E1.2 | diversity sweep λ | – | – | – | – | closed, superseded by task 4 (smoke only) |
| E1.6 | Qwen-7B 4-bit proxy | identity 37, camera_v2 36 (7B) | – | – | 0/60 unparseable | pilot passes, **cost 2.2 GPU-h / 120 answers > 1** → not routine |

**Ishmam's v3c (seed 0, rebuild, 60 images in `shared/v3c_seed0_60/`) — TEAM_UPDATE tasks 3-4**

| Id | Check | Result |
|---|---|---|
| E-v3c-3a | Our mask check vs the render | **34/60 pass** (camera_v2 60/60). Fails: driver_phone 11 (edges smeared), suitcase 7 (contrast 3–49%), belt 3 + driver 4 (white shirts painted black), can 1 |
| E-v3c-3b | fp32 Qwen-3B, all 1,060 labels | **54/60** (Ishmam fp16: 56/60). vs camera_v2: D+ 8 / D− 1 / net +7, 7 genuine → passes §4.3. FID 120.0, KID 0.117, SAM 0.386, CLIP fixed-60 0.094 |
| E-v3c-3b × 3a | Where v3c's gains come from | **6 of 8 confirmed D+ sit on an object our mask check flagged** (suitcase 21, 35, 49; phone 47; belt on blackened shirt 27, 30). Clean gains: 00000, 00034 |
| E-v3c-3c | Qwen-7B proxy | **v3c 27/60 vs camera_v2 36/60**: v3c's failures do not transfer to the stronger VLM |
| E-v3c-3d | Genuine/anti split of v3c's 54 failures | 40 genuine, 14 anti (camera_v2: 29 / 21 of 50) |
| E-v3c-4-T0 | Our edits stacked on v3c (ref v3c), Tier-0 | pass: fabric 0.2, 0.4 (0 fallbacks). drop: shade 0.4 (ΔKID +0.006), glare 0.2 (25% fallback), fabric 0.6 (27%), relight 0.35 (15%) |
| E-v3c-4 | Stacked T1 vs v3c (54/60) | fabric 0.2: **52/60, D+ 0 / D− 3, net −3** → drop. fabric 0.4: **53/60, D+ 1 / D− 2, net −1, 0 genuine** → drop. Realism unchanged (FID 120.5 / 122.7). **No V1 edit adds failures on top of v3c: task 4 closed** |

### Observations

1. **Realism and Qwen-3B failure pull in opposite directions for every appearance edit we made.** Shading (E1.0),
   relighting (E1.1) and fabric on v3c (E-v3c-4) all raised realism or left it equal and **lost** confirmed failures
   (D− 3–5). The more photo-like the image, the more Qwen answers correctly, because the failure "truth" is Qwen's
   answer on the real photo. Our realism layers are therefore realism wins, not attacks.
2. **The only clean attack we found is object-specific texture**: fabric 0.4 on camera_v2 gained 3 confirmed genuine
   flips, all on the baby seat it edits (baby / baby_seat / orientation, scenes 21, 34, 40), at no realism cost — but
   net +2, one short of the bar, and it did not carry over onto v3c (0.2: net −3, 0.4: net −1, E-v3c-4).
3. **v3c's lead on Qwen-3B is largely validity-sensitive.** Most of its extra confirmed failures coincide with a fixed-
   feature object becoming hard to see (suitcase blending into the seat, smeared phone) or a belt on a newly black
   shirt. On Qwen-7B it fails *less* than camera_v2 (27 vs 36). Whether those images are valid under Lev's ruling is
   the key open question for the next plan; our mask check (AUC 0.986 on V0.3's ladder) flags them, SAM does not.
4. **Shirt colour is allowed but needs a real clothing mask.** A colour guess near the belt hits skin and face
   (E1.0-shirt-T0). v3c already recolours shirts (white → black) as a side effect.
5. **Evaluation facts confirmed in V1:** fp32 vs fp16 Qwen differs by ~2 scenes on v3c (54 vs 56) and on identity
   (50 vs 52, Ishmam); Moondream is not repeatable even within a run across candidates (23 → 59, E1.0), never rank on
   it; the 7B proxy costs ~28–37 s/answer on 2× T4.
6. **Process:** Tier-0 on Kaggle CPU (no quota) caught every unusable setting before GPU time; Kaggle allows at most
   **2 GPU batch sessions per account** (a third push errors with no log); always lint (pyflakes) before a push.

### Open questions for the next plan (Ishmam decides)

- Is v3c valid where our mask check fails (suitcase/phone/belt)? If not, fix v3c (protect suitcase/phone like the
  belt) and re-run E-v3c-3a/3b with the same kernels (one run).
- Is Qwen-7B (or a larger VLM) a better proxy for the unseen industrial VLM than Qwen-3B? It reverses the v3c ranking.
- Email sent by Ishmam 2026-10-14; Lev's answers on SAM validity, efficiency and auxiliary inputs gate the submission.
- Fabric 0.4: worth one more strength/object variant (e.g. suitcase texture) on the final generator, or stop?
