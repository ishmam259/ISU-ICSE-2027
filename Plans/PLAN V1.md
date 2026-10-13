# PLAN V1: targeted appearance edits + go/no-go pilots for learned and diffusion generators

Written 2026-10-13. **Supersedes the week-2 part of `PLAN V0.md`** (its V1.x/V3.0 rows are redesigned here with what V0
measured). Scope is **the next phase only**: no day-by-day schedule, no weeks 3–7. PLAN V2 is written from this plan's
Conclusion.

**Executors:** **Farhan Tahsin Khan (F)**, Kaggle `farhantahsinkhan` + his other accounts. **Ishmam Tahmid (I)**, two
Kaggle accounts of his own (each 2× T4). Each person should be able to work from this file + `CLAUDE.md` without asking
the other.

---

## 0. What V0 taught us (the facts this plan is built on)

| Fact | Number | Source | Consequence for V1 |
|---|---|---|---|
| Official Qwen baseline (untouched renders, fp32, official 967-char prompt) | **50/60 fail (83%)** | E0.2d | Failure is near its ceiling: only **10 scenes** pass. Failure can rise by at most +10 |
| The 10 passing scenes | 00000, 06, 17, 27, 30, 31, 34, 35, 47, 58 (6 in half A, 4 in B) | E0.2d | These are the only failure targets. Mostly simple scenes: driver ± belt ± phone, few objects |
| Qwen is deterministic per image + prompt, but brittle | invisible edits change pass/fail in 5–11 of 43 scenes | E0.3 | A single 60-scene failure number moves ±5–10 by chance. **Judge failure per scene, not by the total** (§4.3) |
| V0.4 camera model | Qwen 50/60 (4 scenes swapped status), realism **13/16**, FID 124 vs 133, 0.39 s/scene | E0.4 short | Realism lever works and is cheap; it does not cost failures |
| Official SAM score | does not separate edits: erase_phone 0.038, erase_suitcase 0.074 vs JPEG q70 0.260, blur r2 0.283, V0.4 **0.249** | E0.3, E0.3b | SAM cannot be our validity gate, but a high SAM score may look bad to the organisers → keep SAM low |
| Tie-break weights | realism 0.4, failure 0.3, diversity 0.3 | track_a_metrics.py | With failure saturated, **realism and diversity are where V1 can win** |
| Feature (Hamming) diversity | fixed ≈ 0.28 when most scenes fail | V0.1 | Visual diversity (CLIP, baseline 0.079) is the diversity lever |
| Unseen industrial VLM decides the final failure rate | – | rules | Prefer edits that break *real* weak spots (occlusion, glare, low light, small objects) over Qwen quirks |

**Entry conditions for V1** (finish V0 first; F owns these):
- V0.4b result in: pick the camera variant with the lowest SAM score that keeps R_win ≥ 12/16 → **camera_v2**.
- V0.4 full run with camera_v2 on all 1,060 → our **first complete submission folder** (`submissions/` locally, not submitted).
- `Scripts/validity_check.py` calibrated on the V0.3 ladder (AUC and thresholds in `Processed Dataset/validity_v1/`).
- PLAN V0 `## Conclusion` written.

---

## 1. Non-negotiables (both people, every run)

1. **Validity is a hard gate** (CLAUDE.md §0.8). Never add, remove, move or reshape a person or object; never make a belt,
   phone, bottle, can, suitcase, baby seat or baby invisible; never change a colour class (black/white shirt, yellow/grey
   suitcase, black/white phone); never edit faces.
2. **Never use a scene's own real photo at generation time.** Real photos may be used only pooled, fitted on half A
   (LUTs, style references, LoRA/CUT training on half A only in V1).
3. **Belt-contrast edits stay out** until the organisers answer the email (Farhan's decision, 2026-10-13). They may be
   built behind a flag, never scored in a candidate.
4. **Same measurement for everyone**: the shared evaluation kernel (§3.2) with Qwen fp32, all 1,060 labels, the answer
   cache, official SAM + realism, Moondream guardrail, and our validity check. No one-off scoring scripts.
5. **Tune on half A, confirm on half B** (`Processed Dataset/splits_v1/paired_halves.json`). A setting chosen on B is
   not evidence.
6. **Every Kaggle run shows live progress**: STARTUP lines within seconds, a 60 s heartbeat, a time limit per stage.
   No log after 5 minutes = cancel and re-push.
7. **Nothing is submitted, registered or emailed** without Farhan's explicit go-ahead. Kernels and datasets private;
   repo private; tokens only in gitignored `*.env`.
8. **Pin everything**: model revisions (HF commit hashes), seeds (per stem), package versions in each kernel's NOTES.md.

---

## 2. Who owns what

| | **Farhan (F)** | **Ishmam (I)** |
|---|---|---|
| Kaggle | `farhantahsinkhan` + his other accounts | his two accounts (2× T4 each) |
| Generators | **Classical stack**: camera_v2 (entry), V1.0 targeted appearance, V1.1 relighting, V1.2 diversity sweep | **AI generators, pilots only**: V1.3 photoreal style transfer, V1.4 SD1.5 + ControlNet diffusion |
| Also owns | Shared code (`Scripts/`, `isu_gen/`, the evaluation kernel template), `CLAUDE.md`, `Plans/`, `RESULTS.md`, submission folders | **V1.5 validity review** (eyeball protocol + contact sheets for every candidate, both people's), the threshold review of `validity_check.py`, Moondream cross-checks, failure-analysis notes per feature |
| Est. GPU | ~8 GPU-h | ~10 GPU-h |

Why this split: each person owns whole generator families end to end and only appends to shared logs. All evaluation
goes through one kernel template, so numbers are comparable. Ishmam reviewing validity of *all* outputs (including
Farhan's) gives a second pair of eyes on the hard gate.

---

## 3. Shared contracts (F builds once, before V1.0 starts; everyone uses them)

### 3.1 Generator interface
Every generator is a `Translator` subclass in `Scripts/translator.py` (or `isu_gen/<family>.py` imported there):
`translate(image, auxiliary_data) -> image`, where `auxiliary_data = {"stem", "label", "mask", "depth", "canny"}`
(mask = decoded `masks_v1`, depth/canny = provided channels). Deterministic per stem (seed = scene number). Generators
compose: `camera_v2` runs last in every chain (it is the sensor), unless a family replaces it (V1.3/V1.4 decide this in
their pilots). The submission folder is written only by `Scripts/make_submission.py` and checked by its `--verify-only`.

### 3.2 Evaluation tiers (one kernel template, `Kernels/_eval_template/`, derived from `V0.4_camera-match/run.py`)

| Tier | Where | Scenes | What it measures | Cost |
|---|---|---|---|---|
| **T0** | local CPU | half A (tune) / half B (confirm), 30 each | official realism (R_win, FID, KID), our validity check, speed | 0 GPU-h, ~8 min per half |
| **T1** | Kaggle | the 60 | Qwen fp32 failure (cached real answers), official SAM, official realism, our validity check, Moondream guardrail | ~0.6 GPU-h |
| **T2** | Kaggle | all 1,060 | T1 + full folder + `verify` + validity on all 1,060 + CLIP diversity of failing images | ~1 GPU-h (classical) |

A kernel takes a generator name + config and returns `reports/{fail60_qwen32, moon60, sam60, realism60, validity,
summary}.json` with the same keys for everyone. The Qwen and Moondream answer caches are shared Kaggle outputs
(seeded from `isu-v0-2d-failure-cache`); each run adds its new answers.

### 3.3 Validity policy for V1 (replaces V0 §3.4; SAM is not a gate)
An image is valid only if:
1. **Our mask check passes** (`Scripts/validity_check.py`): every protected object keeps its edges (edge_corr ≥ τ_edge)
   and stays distinguishable from its surroundings (contrast_keep ≥ τ_contrast), thresholds from the V0.3 calibration.
2. **Colour class kept** (shirt, suitcase, phone), checked from mask-region L*/hue against the render.
3. **Visibility floor**: mean luminance of each protected object ≥ L_min, calibrated on the darkest real photos.
4. **SAM sanity, not a gate**: per-image official SAM ≤ 0.30 (the worst valid V0.3 edits sit at 0.26–0.28). A candidate's
   mean SAM must not exceed camera_v2's by more than 0.05.
5. **Eyeball** (V1.5): Ishmam reviews every candidate's contact sheet before it counts.

Every generator runs checks 1–3 inside `translate()` and **falls back to camera_v2** for any image that fails. Fallbacks
are counted and reported. **A candidate needs 100% valid images (after fallback) and ≤ 5% fallbacks.**

### 3.4 What every run reports (EXPERIMENTS.md row)
Validity % and fallback %, Qwen failures (x/60) with **per-scene flips vs the reference generator**, Moondream failures
(x/60), R_win/16, FID, KID, mean SAM, CLIP diversity (T2), s/scene, verdict, main finding. NOTES.md in the kernel folder
holds the per-feature flip table and the contact-sheet link.

---

## 4. Experiment registry (pre-assigned IDs; add a row here before running anything new)

Reference generator for every comparison: **camera_v2** ("ref"). Priorities: P0 must run, P1 should run, P2 only if
time and GPU allow.

| ID | Owner | Idea | Hypothesis | GPU-h | Success threshold (vs ref) | Stop condition | Depends | Pri |
|---|---|---|---|---|---|---|---|---|
| **V1.0_targeted-appearance** | F | Mask-based, label-aware edits on protected objects, each a separate family ablated on half A: **(a)** rear-cabin dimming + soft shadow over suitcase and baby seat (bounded by L_min); **(b)** specular glare / reflection on phone, cola can/bottle, suitcase; **(c)** colour-class-preserving material and texture swaps (seat fabric, baby-seat fabric, shirt prints that keep black/white); **(d)** phone screen on/off glow; **(e)** blanket/baby-seat fabric shading (no geometry). Belt contrast exists only behind `--belt` (off) | Occlusion-like darkening, glare and texture changes break the industrial VLM's known weak spots (rear luggage, baby seat, small objects) on scenes that pass at baseline | 3.0 | On the 10 baseline-passing scenes: **≥ 3 more fail on both halves combined** (≥ 1 in each half), with **no scene of the 50 flipping back to pass more than ref does**; Moondream not lower by > 5; validity 100% with ≤ 5% fallback; R_win vs ref ≥ 7/16 | A family that adds no failing scene after 2 tuning rounds on A, or breaks validity on > 2% after one fix → drop that family | camera_v2, validity_v1 | **P0** |
| **V1.1_relight-depth** | F | Depth-based relighting: window light direction, colour temperature and hardness; approximate cast shadows from depth; dusk / low-light with a cabin lamp and matching sensor gain noise; luminance floors inside protected masks | Low light and hard shadows are known VLM weak spots and add visual diversity without touching geometry | 2.0 | CLIP diversity ↑ ≥ 0.02 (T2) **or** ≥ 2 more of the 10 passing scenes fail; R_win vs ref ≥ 7/16; KID not worse than ref by > 10%; validity 100% | Every setting that moves failure or diversity drops R_win below 6/16 → keep only a mild "light variation" setting for V1.2 | camera_v2 | P1 |
| **V1.2_diversity-sweep** | F | Seeded per-scene variation strength λ ∈ {0, 0.25, 0.5, 1} over the kept V1.0 + V1.1 parameters (light, glare, textures), sampled within the spread of the half-A real photos; T2 for the best two λ | Variation within the real photos' own spread raises CLIP diversity at little realism cost | 2.0 | Some λ with CLIP diversity ↑ ≥ 0.03 and KID within 10% of λ = 0 | No such λ → λ = 0 | V1.0, V1.1 | P1 |
| **V1.3_photoreal-st-pilot** | I | Structure-preserving photorealistic style transfer (WCT2 first; AdaIN-type as a fallback) with style references chosen from **half-A** real photos by global statistics (never the scene's own photo); applied outside protected masks or at low weight inside; camera_v2 after it. Pilot on half A (T0) then T1 | A learned colour/texture transfer adds realism a LUT cannot (ISU-Test paper NST: FID 159.5 → 151.9) | 2.5 | vs ref on half B: KID ↓ ≥ 10% **or** R_win ≥ 10/16 vs ref; validity 100% with ≤ 5% fallback; ≤ 1 s/img T4; mean SAM ≤ ref + 0.05 | No setting meets it after 2 rounds → drop; the go/no-go goes into PLAN V2 | camera_v2, eval template | **P0** |
| **V1.4_sd15-controlnet-pilot** | I | SD1.5 + ControlNet (provided canny + depth) img2img, strength {0.2, 0.35}, 15 steps, fp16, prompts per lighting setting (no scene identity), protected masks composited back from camera_v2; **10 scenes** (5 paired from half A, 5 synthetic with passengers) × 4 configs, then the best 2 configs at T1 | Strong structure conditioning, low strength and masks keep geometry (unlike the editors in the ISU-Test paper) and give the biggest realism gain | 3.0 | ≥ 1 config passes §3.3 on 10/10 scenes **and** looks more photographic than camera_v2 to Farhan in a blind side-by-side; then at T1: KID ↓ ≥ 20% vs ref, validity 100% with ≤ 5% fallback | No config passes on the 10 → drop diffusion; its GPU budget moves to V1.3/V1.0 in PLAN V2 | camera_v2, eval template | **P0** |
| **V1.5_validity-review** | I | (a) Review `validity_check.py` thresholds against hand-labelled cases: 20 valid V0.3 edits that it flags + 20 invalid ones it misses → adjust or add a check; (b) for **every** candidate (V1.0–V1.4): a contact sheet of 30 random + the 20 lowest-scoring images, judged valid/invalid with reasons; (c) for the 10 baseline-passing scenes, a per-feature note of what Qwen sees differently after each family | Automated checks miss things a person sees; a second reviewer catches the first person's blind spots | 0 (CPU) | Every candidate has a signed-off review in its NOTES.md; any invalid image found by eye → a new automated check or a fix before the candidate counts | – | V0.3, every candidate | **P0** |
| V1.6_failure-transfer | I | Re-score the best V1.0 and V1.4/V1.3 outputs on the 60 with a third, larger open VLM as an "industrial" proxy (e.g. Qwen2.5-VL-7B in 4-bit or InternVL2-8B on T4; pinned), real-photo answers cached | Edits that break 3 VLMs are more likely to break the unseen industrial one than Qwen-specific flips | 1.5 | A proxy number is available for the selection rule in PLAN V2 | Model does not fit / takes > 1 GPU-h for 120 answers → drop | V1.0 | P2 |

**Total ≈ 14 GPU-h** (F ≈ 7 + T2 runs ≈ 1–2; I ≈ 7 + T1 runs ≈ 1–2). With 40% contingency ≈ 20 GPU-h, well inside the
two people's weekly quotas.

### 4.1 Expected effect on each objective (est.)

| ID | Validity risk | Failure (Q / M) | Realism | Diversity | Efficiency |
|---|---|---|---|---|---|
| V1.0 targeted | medium (darkening, glare near small objects) → fallback | ↑ 0 to +5 of the 10 passing scenes | ≈ | CLIP ↑ small | + 0.05–0.2 s CPU |
| V1.1 relight | medium (dark scenes) | ± | ± (garage light is even in the real photos) | CLIP ↑ 0.02–0.05 | + 0.1–0.3 s CPU |
| V1.2 λ sweep | low | ± | ↓ at large λ | ↑ with λ | ≈ |
| V1.3 style transfer | low–medium | ± | FID −3 to −8% | ≈ | 0.2–1 s GPU |
| V1.4 diffusion | **high**, measured on 10 scenes first | ± | FID −10 to −30% if valid | ↑ (prompts) | 6–10 s/img T4 (≈ 1–2 s on the final L40S) |

### 4.2 Design rules for every generator
- Allowed inputs: the render, its label, decoded mask, depth, canny, and global assets fitted on half A. Not allowed:
  the scene's own real photo, the other half's photos (in V1), any test-time look at the VLM.
- Never: warp geometry (no fisheye matching), crop/resize content, add objects (blankets, canopies), erase or fully
  hide an object, change a colour class, edit faces, use adversarial noise aimed at a specific VLM (does not transfer to
  the industrial VLM, and the manual review would flag it).
- Keep JPEG, blur and noise mild (V0.3b: they push SAM up for no realism gain).

### 4.3 Decision rules (how a result becomes "keep" or "drop")
1. **Validity first**: a run that fails §3.3 is not scored, whatever its failures.
2. **Failure is judged per scene, not by the total.** Compare each scene's pass/fail with the reference generator.
   A gain counts only on scenes that **pass with ref and fail with the candidate**, and only if that flip holds on
   **both Qwen and Moondream** or on Qwen in both halves. A drop counts the other way. The total failure number is
   reported but never decides alone (noise 5–11 scenes, E0.3).
3. **Realism** is decided by R_win/16 against ref plus KID (relative change); FID is reported. Halves: tune on A, the
   decision uses B.
4. **Diversity** is decided by CLIP mean cosine distance of failing images at T2.
5. **Combining**: kept V1.0 families + kept V1.1 settings + the λ from V1.2 form the **classical candidate C1** (T2).
   A kept V1.3 or V1.4 becomes candidate **C2** (learned) or **C3** (diffusion) for PLAN V2's selection.
6. **Tie-breaking between two settings of one family**: the official weights (realism 0.4, failure 0.3, diversity 0.3),
   each objective normalised from ref (0) to the best setting (1). Faster wins if within 0.05.

---

## 5. Git workflow and file ownership (private GitHub repo, both on `main`)

1. F adds I as a collaborator on `github.com/Farhan41229/isu-challenge` (private). I clones it, creates his own
   gitignored `kaggle.env` (his token never enters the repo), downloads the base dataset with
   `python Scripts/download_data.py` (needs his own `HF.env`), and attaches `farhantahsinkhan/isu-challenge-base-v0`
   (public on Kaggle) to his kernels.
2. Loop for both: `git pull --rebase` → work → commit → `git pull --rebase` → `git push`. Push a run's reports within
   15 minutes of it finishing and tell the other person.
3. Ownership (edit only your own; this keeps merges conflict-free):

| File / folder | Who edits |
|---|---|
| `Kernels/V1.0*`, `V1.1*`, `V1.2*`, `Kernels/_eval_template/`, `Scripts/` (shared code), `isu_gen/camera*`, `isu_gen/targeted*`, `isu_gen/relight*` | F |
| `Kernels/V1.3*`, `V1.4*`, `V1.5*`, `V1.6*`, `isu_gen/style*`, `isu_gen/diffusion*`, `Processed Dataset/validity_v1/review/` | I |
| `CLAUDE.md`, `Plans/`, `RESULTS.md` (best scores), `submissions/` | F. If I finds a bug in shared code, he commits a minimal fix prefixed `FIX Scripts:` and tells F. **Never change the eval template, halves or validity thresholds silently** |
| `EXPERIMENTS.md` | both, **append-only**, one row per finished run (`.gitattributes` `merge=union`) |
| `RESULTS.md` "In flight" | each person edits only their own line |

---

## 6. Order of work (dependencies, not dates)

1. **F (entry)**: finish V0 (§0 entry conditions) → build `Kernels/_eval_template/` and the generator interface (§3.1)
   → tell I. *I can start V1.3/V1.4 local prototypes before this; Kaggle scoring waits for the template.*
2. **I (setup)**: repo, data, a throwaway GPU "hello" kernel on each of his accounts (prints GPUs, lists
   `/kaggle/input`, downloads the SD1.5/ControlNet weights) to catch phone-verification or internet problems early.
3. **In parallel**: F runs V1.0 (P0) then V1.1; I runs V1.4 pilot (P0, 10 scenes) and V1.3 pilot (P0), and V1.5 reviews
   as candidates appear.
4. F: V1.2 once V1.0/V1.1 are decided → classical candidate C1 at T2.
5. I: V1.6 only if P0/P1 are done.
6. Close V1: `## Conclusion` (every experiment, every objective, verdict) → planner writes PLAN V2 (learned translation
   (CUT) and full diffusion only if their pilots passed; finalist selection).

---

## 7. Risks and fallbacks

| Risk | Likelihood | Effect | Mitigation |
|---|---|---|---|
| Realism edits move answers *toward* the real photo → fewer failures | medium | failure drops below F0 | per-scene rule (§4.3); keep only families that do not lose scenes |
| Diffusion breaks geometry (as in the ISU-Test paper) | high | V1.4 fails | masks composited from camera_v2, low strength, 10-scene pilot before any spend |
| Our validity check passes something a person would call invalid | medium | invalid submission | V1.5 eyeball review is mandatory; fallback to camera_v2 |
| Kaggle start-up hangs (seen 3× on new accounts) | medium | lost time | 5-minute rule, re-push |
| Qwen noise mistaken for gains | high | wrong decisions | per-scene, two-model, two-half rule |
| Kaggle's one-account-per-person rule | – | account suspension | each person uses only accounts that are their own (Farhan to confirm) |
| Organisers rule against an edit type (glare, darkening, texture) | low–medium | a family becomes unusable | every family is a separate flag; candidates can drop one without rebuilding |

---

## 8. Open items

- **Organiser email** (allowed transforms, belt contrast, local lighting, own-photo use, SAM threshold): drafted, not
  sent. Farhan decides. Several V1 families (glare, darkening) are close to the line; an answer would de-risk them.
- **Registration** (team name: Farhan + Ishmam, Track A): not done. Farhan decides.
- **Ishmam's Kaggle usernames**: add to CLAUDE.md §8 when known.
- **V0.4b outcome** decides camera_v2 (§0 entry). If no variant keeps SAM low *and* R_win ≥ 12/16, camera_v2 = the
  variant with the best tie-break score, and V1.0 keeps the SAM-sanity rule (§3.3.4).
