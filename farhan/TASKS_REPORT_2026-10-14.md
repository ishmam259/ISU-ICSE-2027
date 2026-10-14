# Report to Ishmam: TEAM_UPDATE "Tasks for Farhan" 1–5 (done 2026-10-14)

Branch `farhan/migration`, PR https://github.com/ishmam259/ISU-ICSE-2027/pull/1. Every run has a row in
[`EXPERIMENTS.md`](EXPERIMENTS.md) and a `NOTES.md` in its kernel folder; the full V1 summary is the `## Conclusion` of
[`Plans/PLAN V1.md`](<Plans/PLAN V1.md>).

## How everything was measured

- **Eval template** (`Kernels/_eval_template/`, one build script, pushed to Kaggle 2× T4): official Track A evaluator,
  Qwen2.5-VL-3B in **fp32** split over both GPUs, prompt built from **all 1,060 labels**, cached real-photo answers.
- **Flip confirmation** (PLAN V1 §4.3): every scene whose pass/fail differs from the reference is re-scored on two ±1-LSB
  jittered copies of both images; a flip counts only if it holds in ≥ 2 of 3. Reported as D+ (new failures), D− (lost),
  net, and **genuine** (our answer wrong vs the label on a feature Qwen gets right on the real photo).
- **Keep rule:** net ≥ 3, D− ≤ 2, ≥ 2 genuine, realism non-inferior, ≤ 5% fallbacks.
- **Our validity check** (`Scripts/validity_check.py` on masks_v2; AUC 0.986 vs SAM 0.63 on the V0.3 edit ladder): per
  protected object, edges kept and contrast kept vs a reference image.
- **Tier-0** (Kaggle CPU): fallback rate + paired-bootstrap ΔKID before any GPU run.
- **Qwen-7B proxy** (Qwen2.5-VL-7B 4-bit, pinned `cc594898`): a stronger VLM as a stand-in for the unseen industrial one.

## Task 1 — Lev's ruling into the docs + clothing-colour edits

- **Done:** PLAN V1 §1 (20 fixed features, clothing colour allowed, belt guard kept), §8, `farhan/CLAUDE.md` (team
  IUT_event_horizon, registered, you write the plans, v3c numbers).
- **Clothing-colour edit tried (E1.0-shirt-T0): invalid, parked.** There is no shirt mask; a colour guess near the belt
  darkened skin and faces and left blotches on white shirts (images in `Kernels/V1.0_shirt-T0/NOTES.md`). Needs a real
  clothing-segmentation mask before it can be retried.

## Task 2 — combined email

Merged into `Competition Info & Starter Files/Organiser email draft - allowed transforms.md` (6 questions + your Q7).
You approved and sent it 2026-10-14.

## Task 3 — cross-check v3c with our tools (your 60 seed-0 images, `shared/v3c_seed0_60/`)

| Sub-task | Run | Result |
|---|---|---|
| (a) our mask check vs the render | E-v3c-3a, `Kernels/V3c_check-tier0/` | **34/60 pass** (camera_v2: 60/60). Fails: driver_phone 11 (edges smeared), suitcase 7 (contrast 3–49%, blends into the seat), belt 3 + driver 4 (white shirts painted black), cola can 1. Crops in the NOTES |
| (b) fp32 + all 1,060 labels | E-v3c-3b, `Kernels/V3c_t1/` | **54/60** (your fp16: 56/60). vs camera_v2 (50/60): D+ 8 / D− 1 / net +7, 7 genuine → passes our keep rule. FID 120.0, KID 0.117, SAM 0.386, CLIP fixed-60 0.094 |
| (c) Qwen-7B proxy | E-v3c-3c, `Kernels/V3c_proxy-7b/` | **v3c 27/60 vs camera_v2 36/60**: v3c's failures do not transfer to the stronger VLM |
| (d) genuine vs anti | in E-v3c-3b | 40 genuine, 14 anti of 54 (camera_v2: 29 / 21 of 50) |

**Key finding:** 6 of v3c's 8 confirmed new failures sit on an object our mask check flags in that scene: suitcase
location/pose in 21, 35, 49; driver_phone in 47; belt on a newly black shirt in 27, 30. Only 00000 and 00034 are
clean. So most of v3c's lead over camera_v2 on Qwen-3B comes from fixed-feature objects becoming hard to see, and on
Qwen-7B v3c fails *less* than camera_v2. Whether those images are valid is your call.

## Task 4 — stack our edits on v3c

| Stage | Run | Result |
|---|---|---|
| Tier-0 (CPU, ref = v3c) | E-v3c-4-T0 | pass: fabric 0.2, 0.4 (0 fallbacks). drop: shade 0.4 (realism worse, v3c already darkens the cabin), glare 0.2 (25% fallback), fabric 0.6 (27%), relight 0.35 (15%) |
| T1 (GPU, ref = v3c 54/60) | E-v3c-4, `Kernels/V3c_stack-t1/` | fabric 0.2: 52/60, net −3; fabric 0.4: 53/60, net −1; no genuine gains, realism unchanged |

**Closed, negative:** none of our edits adds failures on top of v3c.

## Task 5 — logging

Rows E-v3c-3a, -3b, -3c, -4-T0, -4 in `EXPERIMENTS.md`; RESULTS.md best scores; PLAN V1 Conclusion.

## Our own V1 experiments (on camera_v2), for context

| Id | Result |
|---|---|
| E1.0 targeted edits | all 5 drop; fabric 0.4 closest (net +2, 3 genuine baby-seat flips); shade 0.4 best KID 0.105 but D− 4 |
| E1.1 relighting | both drop (net −3 / −2); right_cool 0.35 best FID of anything (116.9) |
| E1.6 Qwen-7B proxy pilot | 0/60 unparseable; 2.2 GPU-h per 120 answers → not routine |
| E1.2 diversity sweep | closed, superseded by task 4 |

**Pattern across everything:** every appearance edit that makes images more photo-like makes Qwen-3B answer more like
it does on the real photo, so it **loses** failures. Our edits are realism layers, not attacks.

## Open questions for your next plan

1. Are v3c's flagged scenes (suitcase / phone / belt) valid under Lev's ruling? If not: protect suitcase and phone in
   Pipeline 2 like the belt, then re-check with the same kernels (one run each for 3a and 3b).
2. Which VLM should decide: Qwen-3B (v3c best) or Qwen-7B (v3c worst)? The unseen industrial VLM is likely stronger.
3. Shirt colour: worth building a clothing mask, given v3c already recolours shirts?

## Practical notes

- v3c images are on Kaggle as private datasets `farhantahsinkhan/isu-v3c-seed0-60` and `nasreenakhter229/isu-v3c-seed0-60`.
- `farhantahsinkhan/isu-answer-cache` and `isu-masks-v2` are public, so any account can reuse the Qwen answers and masks.
- Kaggle allows at most **2 GPU batch sessions per account**; a third push fails with an empty log.
- `Scripts/collect_t1.py` turns a finished run into the verdict table, NOTES and EXPERIMENTS rows.
