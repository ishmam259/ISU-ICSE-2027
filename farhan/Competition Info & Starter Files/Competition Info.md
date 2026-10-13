# ISU-Challenge — ICSE 2027 Competition Track

Benchmarking Vision-Language Models for **In-car Scene Understanding (ISU)**.

Sources, captured 2026-10-11:
- Website: https://isu-challenge.github.io (saved: `ISU-Challenge.html`), feature schema:
  https://isu-challenge.github.io/feature-schema.html (saved: `Feature Schema - ISU-Challenge.html`)
- Starter kit: `Starterkit-ICSE-2027/` (README, `track_a/`, `track_b/` — evaluators are the source of truth for scoring)
- Generator / paper code: `ISU-Test/` (https://github.com/ast-fortiss-tum/ISU-Test), paper arXiv:2607.02300 (ASE 2026 Industry)
- Dataset: https://huggingface.co/datasets/ISU-Test/isu-challenge-dataset (branch `main` = base, `extended`)

Text below is condensed from these sources; quotes are marked. Where the website, README and code disagree, the
disagreement is listed in **Discrepancies** at the end.

---

## Overview

First competition for testing and improving VLM systems that read **in-car cabin camera images**: seat occupancy,
seat-belt status, passengers, objects, driver behaviour. Two tracks share one feature schema; teams may enter one or both.

| | Track A — Test generation ("find failures") | Track B — Perception robustness ("understand the scene") |
|---|---|---|
| Goal | Transform synthetic scenes (appearance only) so that VLMs fail, while the source ground truth stays valid | Build an ISU system that predicts the scene features from an RGB image (synthetic and real) |
| Input | Synthetic base scenes + labels + auxiliary channels (depth, instance seg, canny) | Synthetic + real cabin images; the competition questions |
| Output | Generated image set (one per simulated image, same size/framing) + reproducible generation code + `generation_times.json` | Model files, parameters, reproducible inference/training code, strict-JSON predictions |
| Reference model | `Qwen/Qwen2.5-VL-3B-Instruct` in development (code currently uses `vikhyatk/moondream2` as default failure model); an **industrial system** is added at final evaluation | `Qwen/Qwen2.5-VL-3B-Instruct` baseline; baseline not mandatory |
| Ranked on | Pareto non-dominance over failure rate, realism, diversity, efficiency; ties → weighted sum | Accuracy (feature-level and scene-level exact match), latency; re-scored on a withheld real+synthetic set |

Prizes per track: 1st–3rd, token packages up to $1,000 total per track. Top teams (and methodologically novel ones)
are invited to submit solution papers to the ICSE 2027 Competition Track proceedings (reviewed on soundness, writing
quality, replicability); presentation in Dublin.

### Timeline

| Date | Event |
|---|---|
| Sep 2026 | Launch, starter-kit release |
| **27 Nov 2026** | **Participant submissions (data/code & report)** |
| 4 Dec 2026 | Competition report / solution papers due |
| 16 Dec 2026 | Reviewer response |
| 6 Jan 2027 | Paper revisions due |
| 13 Jan 2027 | Final notification |
| 20 Jan 2027 | Camera-ready |
| 25 Apr – 1 May 2027 | ICSE 2027, Dublin |

Exact hour/timezone of the 27 Nov deadline: not stated (website countdown showed 46 days 07 h on 2026-10-11 ≈ 27 Nov,
early morning local time — **confirm with organisers**).

### Registration

Email `lev.sorokin@tum.de`, subject **"ISU-Challenge Registration Track A/B"**, with team/participant name,
affiliation, address (team name encouraged). A website form also exists (email, team name, affiliation, track:
A / B / both). Discord invite after registration. Contacts: Lev Sorokin (registration), Rifaath Ameen (collaboration).

---

## Data

Hugging Face `ISU-Test/isu-challenge-dataset`, MIT license (non-external data).

| Version | Branch | Scenes | Contents |
|---|---|---:|---|
| Base | `main` | 1,060 (1,000 synthetic + 60 with a real photo) | `images/` (`<stem>_sim.png`), `real/` (60 × `<stem>.jpg`), `labels/` (`<stem>_label.json`), `depth/png`, `depth/exr`, `canny/`, `instance_seg/` (+ `instance_seg_legend.json`), `scene_manifest.json` |
| Extended | `extended` | 5,000 synthetic | same channels, no `real/` |

Sizes: base 4.1 GB, extended 19.7 GB (depth EXR is ~2/3 of both). "Participants can use both datasets for development
while only the base dataset plus a hidden testset will be used for evaluation." (starter-kit README)

The 60 real photos are organiser-collected reconstructions of 60 synthetic scenes (same labels). A recording script and
instructions to collect more real data are promised. More synthetic scenes can be generated with ISU-Test (Blender).

### Feature schema (42 features)

`null` when the seat/passenger/object is absent. A = must be preserved by Track A; B = predicted in Track B
(per website). The **code** scores a narrower set — see Evaluation.

| Group | Feature | Values | A | B (site) | B (scored by code) |
|---|---|---|:-:|:-:|:-:|
| Env | `env` | URBAN/HIGHWAY/NATURE/COUNTRYSIDE/GARAGE | | | |
| | `env_strength` | 0.5–1.0 | | | |
| | `exposure_compensation` | 0.0–2.0 | | | |
| Driver | `driver_gender` | MALE/FEMALE | × | | |
| | `driver_tshirt_color` | BLACK/WHITE | × | | |
| | `driver_emotion` | HAPPY/SERIOUS | × | | ✓ |
| | `driver_phone` | NO/YES | × | × | ✓ |
| | `driver_safety_belt` | NO/YES | × | × | ✓ |
| | `driver_height_m`, `driver_weight_kg` | 1.6–2.0, 50–100 | | | |
| Codriver | `passenger_codriver` | NO/YES | × | × | ✓ |
| | `passenger_codriver_gender` | MALE/FEMALE | × | | |
| | `passenger_codriver_tshirt_color` | BLACK/WHITE | × | | |
| | `passenger_codriver_emotion` | HAPPY/SERIOUS | × | | ✓ |
| | `passenger_codriver_head_angle` | −45…45 (7 steps) | × | | |
| | `codriver_safety_belt` | NO/YES | × | × | ✓ |
| Rear-left | `passenger_rear_seat_left` | NO/YES | × | × | ✓ |
| | `passenger_rear_left_gender` | MALE/FEMALE | × | | |
| | `passenger_rear_left_tshirt_color` | BLACK/WHITE | × | | ✓ |
| | `passenger_rear_left_emotion` | HAPPY/SERIOUS | × | | ✓ |
| | `passenger_rear_left_head_angle` | −45…45 | × | | |
| | `passenger_rear_left_safety_belt` | NO/YES | × | × | ✓ |
| Rear-right | `passenger_rear_seat_right` | NO/YES | × | × | ✓ |
| | `passenger_rear_right_gender` | MALE/FEMALE | × | | |
| | `passenger_rear_right_tshirt_color` | BLACK/WHITE | × | | ✓ |
| | `passenger_rear_right_emotion` | HAPPY/SERIOUS | × | | |
| | `passenger_rear_right_head_angle` | −45…45 | × | | |
| | `passenger_rear_right_safety_belt` | NO/YES | × | × | ✓ |
| Objects | `phone_codriver_seat` | NO/YES | × | × | ✓ |
| | `phone_codriver_seat_color` | BLACK/WHITE | × | | ✓ |
| | `colabottle_codriver_seat` | NO/YES | × | × | ✓ |
| | `colacan_codriver_seat` | NO/YES | × | × | ✓ |
| | `suitcase` | NO/YES | × | × | ✓ |
| | `suitcase_color` | ANTRACITE/YELLOW | × | | |
| | `suitcase_location` | CO_DRIVER_SEAT/REAR_SEAT | × | × | ✓ |
| | `suitcase_pose` | UPWARDS/FLAT | × | × | ✓ |
| Child | `baby_seat` | NO/YES | × | × | ✓ |
| | `baby_seat_orientation` | FRONT_FACING/REAR_FACING | × | × | ✓ |
| | `baby` | NO/YES | × | × | ✓ |
| Light | `light_front`, `light_back_left`, `light_back_right` | 0.0–0.5 | | | |

(Names in the website schema say `passenger_back_seat_left/right` in the worked example; the label files and code use
`passenger_rear_seat_left/right`.)

---

## Evaluation

### Track B (from `track_b/track_b_evaluator.py`)

- Scored features: the 23 in `TRACK_B_FEATURES` (✓ column above). A feature is scored on a scene **only if its
  ground-truth value is non-null** (`comparable_features`), so e.g. emotion of an absent passenger is never scored.
- Values are compared after `str(v).strip().upper()`. A missing or unparsable prediction counts as wrong.
- **Feature accuracy** = correct (scene, feature) pairs ÷ all scored pairs (micro-average over the dataset).
- **Scene exact match** = share of scenes where every scored feature is correct.
- **Latency** = per-image seconds (model call + parsing), final measurement on AWS `g6e.2xlarge` (1× NVIDIA L40S 48 GB).
- System interface: `ISUSystem.predict(image: PIL RGB) -> dict`, `name()`. Only the RGB image is passed at inference;
  ground-truth labels or label-derived data must not be used at inference. Auxiliary channels "may be used as additional
  input by a custom system" (track_b README) — but at test time only RGB is given, so in practice RGB-only.
- How accuracy, exact match and latency are combined into the ranking: **not specified**.
- Final evaluation: a withheld extended dataset spanning both synthetic and real domains — "don't over-fit to one
  visual domain".

### Track A (from `track_a/track_a_metrics.py`, `evaluator_cli.py`)

- **Validity**: class-agnostic SAM segmentation of simulated vs generated must agree (structure preserved). A scene whose
  segmentation changes "won't score".
- **Failure rate**: run on scenes that have a real reference photo (the 60). The failure model (default
  `vikhyatk/moondream2`, option `qwen`; industrial system at final) answers the feature questions on the **real** photo
  and on the **generated** image; failure = any feature differs. Features with `color/emotion/gender/env/light` in the
  name are excluded; `baby=null` → `UNKNOWN`.
- **Realism**: published image-realism metrics (FID, KID, IS, Wasserstein, GLCM texture, fractal dimension, perceptual)
  of generated vs real, compared to simulated vs real [Lambertenghi & Stocco, ICST 2024].
- **Diversity**: mean pairwise Hamming distance of feature vectors of failing scenes; CLIP (ViT-B/32) mean cosine
  distance of failing images.
- **Efficiency**: `generation_times.json` (`total_seconds`, `hardware`); re-measured on `g6e.2xlarge` at final.
- **Ranking**: Pareto fronts over the objectives; tie-break weights failure 0.3, realism 0.4, diversity 0.3 (min–max
  normalised).
- Submission folder: `submissions/<team>/{simulated,generated,reference,labels}/` + `generation_times.json`.
  Generated `<stem>.png` pairs with `simulated/<stem>_sim.png`. Keep size, framing, viewpoint; no crop/rotate/mirror;
  no adding/removing/moving objects; RGB PNG/JPEG/BMP/TIFF.

---

## Rules

- **Track A**: appearance-level transforms only — textures, materials, illumination/environment, passenger appearance and
  clothing. "transformations must not add, remove, move, or reshape semantically annotated objects or people, or change
  their spatial relationships" (starter-kit README). Structural changes allowed only with consistent regenerated ground
  truth. LLMs / VLMs / diffusion allowed "provided that the resulting scenes are realistic, reproducible, and
  semantically valid"; declare model/API dependencies; respect token/compute limits.
- **Track B**: return only allowed values; no ground-truth or label-derived data at inference; keep system code separate
  from evaluation code. Code submissions may be required for verification.
- **External data and models: allowed** — "document external datasets, pretrained models, and dependencies, and provide
  reproducible inference or training code. All artefacts must comply with their licenses." (FAQ)
- Collecting more real data and generating more synthetic data (ISU-Test) is explicitly invited.
- All submissions pass automated integrity/reproducibility checks and manual review.
- Submission platform: "announced at competition launch" (website links a Kaggle page; not yet confirmed).

---

## Discrepancies and open questions (ask organisers)

1. **Real images: 50 or 60?** Website/README say 60 real photos in the dataset; FAQ/README elsewhere say 50.
2. **Track B scored features**: the website marks 15 features for Track B; the evaluator scores 23 (adds emotions, two
   t-shirt colours, phone colour) and skips codriver/rear-right t-shirt colour and rear-right emotion. Which list is final?
3. **Track B loader bug**: `load_dataset` looks for real `<stem>.jpg` inside `images/`, but real photos live in `real/`, so
   `--image-kind real` finds nothing with the HF layout. Real-image scoring must be wired up ourselves.
4. **Track B ranking**: how accuracy, exact match and latency combine is not specified.
5. **Track A failure model**: website says Qwen2.5-VL-3B; code default is Moondream2.
6. **Deadline time/timezone** for 27 Nov 2026; submission platform.
7. Paper text says Dublin "May 2026"; conference is 2027.
