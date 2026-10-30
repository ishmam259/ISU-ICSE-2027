# 3 Evaluation protocol

*Draft 1, 2026-10-14; withheld-scene rule added 2026-10-24. Owner: Farhan Tahsin Khan. Every number carries its experiment id (`farhan/EXPERIMENTS.md`); details
and per-scene tables are in the kernel `NOTES.md` named there. `TODO` marks anything unverified or still running.*

Track A has no public leaderboard. A generator is judged by the organisers' evaluator, which we run ourselves on the 60
scenes that have a real photograph, and by a final run on an unseen industrial vision-language model (VLM). This section
describes how we measured our generators, which properties of the official evaluator we had to discover before its
numbers could be trusted, and which extra checks we added. Three findings shape everything that follows: the failure
score is noisy and partly produced by the evaluator's own numerical faults (3.2 to 3.4), the official structure check
cannot tell a valid edit from an invalid one (3.6), and a result on the evaluator's small VLM need not transfer to a
stronger one (3.8).

> **Scenes 30-59 withheld (organiser rule, 2026-10-22; starter-kit PR 9).** After most of this section was measured,
> the organisers made scenes `sample_00030`-`00059` the withheld evaluation set: Track A is now scored on them (plus a
> hidden set), and they may not be used for fitting, tuning, validation or scoring. Only the real photographs
> `sample_00000`-`00029` remain usable. **Numbers in this section that say "of 60" or "the 60 scenes" were measured
> before the rule** and are kept as the historical record of how the protocol was built; they are not a claim about the
> withheld scenes. From 2026-10-22 every script reads only scenes 0-29 (`Scripts/allowed_scenes.py`), the withheld files
> are moved out of our data and Kaggle mirrors, and the tools were re-baselined on the 30 (E1.11): the camera model
> (3.7), the mask-check thresholds (3.6.2) and the regression test (3.5.1, 3.9). The prompt built from the remaining
> 1,030 label files is identical to the one from all 1,060 (same vocabulary), so the prompt facts of 3.4 still hold.

## 3.0 The protocol in force (scenes 0-29)

*Draft, 2026-10-27. This is the protocol every candidate is judged by from 2026-10-22; the rest of the section explains
how each rule was found.*

1. **Evaluator.** The starter kit's `release-fixes` branch (PR 9), run unchanged. Failure rate compares the VLM's answers
   on the real photograph with its answers on our generated image, as the kit does for scenes with a real photo; the
   final evaluation does the same on the withheld scenes and adds a comparison with the labels on a hidden set.
2. **Judge.** Qwen2.5-VL-3B in **fp32**, split over two T4 GPUs (fp16 invents failures, 3.2). The prompt is built from all
   published label files (3.4). Its answers on the 30 real photos are cached, since the model is deterministic for a
   fixed image and prompt (3.5).
3. **Scenes.** Only `sample_00000`-`00029`, the 30 real photos we may use, for fitting, tuning and scoring.
4. **Noise.** On 30 scenes a difference of one or two failures is noise: the two training seeds of the current
   generator differ by one (24 against 23 of 30, TEAM_UPDATE 2026-10-25), and the three scenes on which the two teacher
   strengths differed in E1.12 all failed the jitter re-check. A failure counts as a gain only if it survives the
   three-copy jitter vote (3.5.1), and each one is labelled genuine (the real-photo answer is correct) or anti.
5. **Validity.** Our mask check (3.6, version 2, lev2026 ruling) must pass on 30 of 30, and the official SAM IoU must stay
   at or above 0.59. SAM alone is never taken as proof of validity (3.6). Belts under a dark shirt are checked by eye.
6. **Realism and diversity.** KID and FID against the 30 real photos, with a paired bootstrap against the untouched
   render (3.7); CLIP diversity on the failing images.
7. **Seeds.** A result is accepted only if a second training seed agrees within the noise of point 4. Teacher 0.15 met
   this on 2026-10-25 (failure 24 against 23, KID 0.108 against 0.109, SAM 0.593 against 0.603).
8. **Held-out fitting.** Anything fitted on the real photos (camera, LED, the student's GAN fine-tune) is first compared
   with 2-fold cross-validation on 0-29 (fit on 15, score on the other 15), then refitted on all 30 and scored again.
   A gain must survive both. F1, Ishmam Tahmid's realism fine-tune of the student, is the example that motivated the
   second step: one setting improved held-out KID from 0.115 to 0.106, but trained on all 30 photos it scored 0.112 and
   0.116 (two seeds) against 0.107 for the student it was meant to replace, so it was dropped (TEAM_UPDATE 2026-10-28).
   A refit of the camera and LED models on the re-rendered scenes was also worse (KID 0.107 against 0.101) and dropped.
9. **Belt visibility gate** (3.6.6). A belt may sit under a dark shirt but must stay visible. A setting may not leave
   more belts below the gate than the current candidate.

**Re-rendered scenes (2026-10-26/27).** The organisers re-rendered scenes 0-29 with a new scene version (dataset commits
`6be3ace8`, `e9a8eb3c`: "re-render paired scenes 0-29 with scene_v4", "phone pose as in the real photo"). Labels and real
photographs are unchanged, but the renders, canny, depth and segmentation of those 30 scenes are new (mean pixel
change 12-24 of 255), and every segmentation PNG now carries exact legend colours. Our masks_v3 decodes them by exact
colour match (all pixels of all 1,030 scenes match a legend colour) and agrees with our eye where masks_v2 was wrong:
the baby is the visible baby, not the blanket; co-driver and rear belts are labelled; the phone is in the hand, not a
fixed blob at the ear. Results up to E1.13 were built on the old renders and are checked against masks_v2, which fits
those renders; candidates built from the new renders are checked against masks_v3 (thresholds recalibrated, 3.6.2).

## 3.1 The official metrics and what drives them

The evaluator (starter kit commit `2ea8759e`, `track_a_metrics.py`) scores a submission on four objectives. We
summarise the parts that matter for our design.

**Failure rate.** For each scene that has a label, a generated image and a real photograph (the 60 scenes
`sample_00000` to `sample_00059`; no other scene is executed), a VLM is asked for every scored feature of the scene on the
real photograph and on the generated image. The prompt is a single JSON-schema question whose allowed values are the
union of the values seen in all label files of the submission (3.4). A scene is a **failure** if the VLM's answer on the
generated image differs from its answer on the real photograph for at least one scored feature. Three consequences
follow.

1. Only 60 of the 1,060 images influence the failure rate. The 1,000 synthetic scenes (outdoor environments, passengers)
   contribute only through the validity check and the generation time.
2. The "truth" is the VLM's answer on the real photograph, not the label. A scene whose real-photo answer is already
   wrong counts as a failure for any generated image that is read correctly (we call these *anti* failures, 3.5).
3. The set of scored features is fixed by the label: every key except the ignored ones (`participant_driver`, `car`,
   `height_m`, `weight_kg`, the light and exposure parameters) and every key whose name contains `color`, `colour`,
   `emotion`, `gender`, `env` or `light`; null values are dropped, except `baby`, which becomes `UNKNOWN`. This leaves 11
   to 14 scored features per paired scene (V0.1 deep dive). The organisers' ruling of 2026-10-03 (via email, relayed by
   Ishmam Tahmid) lists the 20 features that must keep their value (phone, seat belts, passenger presence and head
   angle, bottle, can, suitcase and its location and pose, baby seat and its orientation, baby); everything else, including
   clothing type and shirt colour, may change. An unparseable answer yields an empty prediction, so every feature
   mismatches and the scene counts as a failure.

**Realism.** On the 60 paired scenes the evaluator computes sixteen metrics of the generated image against its real
photograph (thirteen paired image metrics plus FID, KID and Inception Score on the distribution) and the same metrics for
the untouched render against the real photograph; the comparison is "generated versus real" relative to "simulated versus
real". We report FID and KID directly, and the count **R_win** of metrics on which the generated set beats the render set
(a metric within 1% counts as a tie; `exact_match` is always a tie, so the maximum is 15 of 16).

**Diversity.** Two values over the failing scenes only: the mean pairwise Hamming distance of their scored-feature
vectors, and the mean pairwise cosine distance of CLIP ViT-B/32 image embeddings. Because the failing set differs between
generators, the official CLIP value is not comparable across candidates; we therefore also report the CLIP distance over
the fixed set of all 60 generated images ("fixed60"). The Hamming value is a property of the labels, not of the image: if
all 60 scenes fail it equals 0.2806 whatever the generator does (V0.1), so our diversity lever is visual.

**Efficiency.** `generation_times.json` holds the total generation time; the evaluator divides it by the number of
*executed* scenes (60), not by the number of generated images (1,060). A generator that needs 0.384 s per image (E0.4)
therefore reports 6.8 s per scene, a factor of 17.7. We report both numbers. The final time is re-measured by the
organisers on an AWS `g6e.2xlarge` (one L40S); `TODO` confirm in the organiser reply how total time is defined.

**Ranking.** Contestants are ranked by Pareto non-dominance over the four objectives; the kit's tie-break score uses
min-max normalised values with weights 0.3 (failure), 0.4 (realism) and 0.3 (diversity). The final failure evaluation
adds an unseen industrial VLM. Our models of the evaluator are therefore proxies, and we treat a gain that exists only on
the evaluator's own VLM with suspicion (3.8).

**Structure validity.** A class-agnostic SAM check (`facebook/sam-vit-base`) segments the render and the generated image and
reports `semantic_segmentation_score = 1 - matched IoU` (lower means more similar) together with boundary F1, ARI, NMI and
region covering. The code applies no threshold; the organisers' example validator uses `max_semantic_drift = 0.1` per
image. The rules additionally state that a transformation that changes the semantic or geometric structure makes the scene
invalid. We return to the adequacy of the SAM check in 3.6.

**3.1.1 Organiser clarifications (Lev Sorokin, email of 2026-10-14).** (i) SAM structural validity is one of the
optimisation objectives, with no pass/fail threshold, and the generated images are also reviewed manually. In practice
SAM is a fifth objective next to failure, realism, diversity and efficiency, and a structurally wrong image can still be
removed by eye. (ii) The final failure evaluation uses Qwen and an industrial VLM from BMW that is not shared with
participants; the organisers recommend benchmarking against stronger models, which is why we report Qwen2.5-VL at 3B, 7B
and 32B (3.8.1). (iii) `generation_times.json` goes where the evaluator code expects it (the submission root). (iv)
Earlier (2026-10-03) the organisers fixed which 20 features must keep their value (`public_features()`); everything else,
including clothing type and colour, may change. The validity check of 3.6 follows that ruling from version 2 on.

## 3.2 Numerical precision of the VLM: fp16 produces fake failures

The evaluator's default failure VLM is Moondream2; the organisers advised Qwen2.5-VL-3B-Instruct (discussion with the
organisers, 2026-10-12), which is the model we optimise and report. We run it through the kit's `Qwen25VLAnalyzer`.

On the untouched renders (the "do nothing" generator) the first full run in fp16 reported 52 of 60 scenes failing
(E0.0). Inspection showed that on **17 of the 60 real photographs fp16 Qwen returns the string "!!!!"** instead of JSON
(the same 17 photographs in two independent runs), which the evaluator treats as an empty prediction and hence a failure.
The fault is consistent with an fp16 overflow; we did not isolate the layer. Running the model in **fp32, split over the two
T4 GPUs** (`device_map="auto"`, 13 GiB per GPU) gives 0 unparseable answers in 60 (E0.2c). On the 43 scenes that fp16
handled, fp32 changes the real-photo answers in at most 2 scenes and the pass/fail flag in 1 (E0.2c, E0.2d), so the only
substantive change is the repair of the 17.

The fault matters beyond the baseline number. Seventeen scenes are failures *by construction* in fp16, so no generator can
change their outcome, and a candidate's measured improvement is confined to the other 43. With the repaired harness the
official-style Qwen baseline for untouched renders is **50 of 60 (0.833)** (E0.2d; 35 of 43 = 81% on the unaffected scenes
in the fp16 run, E0.0).

| Run (untouched renders) | Precision | Prompt | Failure | Unparseable | Id |
|---|---|---|---|---|---|
| Full run | fp16 | 1,060 labels | 52/60 (0.87) | 17 | E0.0 |
| Failure-only repeat | fp16 | 60 labels | 50/60 (0.83) | 17 | E0.0 |
| Failure stage | fp32 | 60 labels | 46/60 (0.77) | 0 | E0.2c |
| **Failure stage (official-style)** | **fp32** | **1,060 labels** | **50/60 (0.83)** | **0** | **E0.2d** |

fp32 costs about 15 s per image on two T4 GPUs (36 min for 60 scenes, E0.2c) and about 46 s per scene when nothing is
cached (E0.2d); this is why we cache answers (3.9). A smaller point we noticed in passing: the kit's report field
`failure_raw.inference.model` always names Moondream2, even when Qwen was run; the evaluation log shows the model that was
actually loaded.

## 3.3 Moondream is not repeatable and is never ranked

Moondream2 is the kit's default and is reported as a guardrail only. Its real-photo answers were equal in only 21 of 60
scenes between two Kaggle sessions (E0.4), and the same two image sets (`camera_v1` and the untouched renders) scored 24
and 25 failures in one session (E0.4) but 40 and 42 in another (E0.5). Within a single run the gap between a candidate
and its reference can also be implausibly large: the mild shading edit "shade 0.4" scored 59 against its reference's 23
(E1.0). We therefore compare Moondream numbers only between a candidate and its reference **inside one run**, never
across runs, and never optimise for them. A drop of more than five scenes triggers a look at the images, not a veto
(PLAN V1 §4.3). For the same reason we do not use it as a second decision signal.

## 3.4 The prompt depends on every label in the submission

The allowed-value list in the failure prompt is the union over *all* files in `labels/`. A submission that carries the 60
labels of the scored scenes produces a 788-character prompt; the full 1,060 labels add the belt questions for co-driver and
rear passengers and the co-driver-seat suitcase location, giving the official **967-character prompt** (E0.3). The first
V0.0 repeat asked a different question than the full run, which, rather than randomness, explains most of the
disagreement we first saw between them. Fixing the prompt also changes the measured baseline: 46/60 with the 60-label prompt
against 50/60 with the 1,060-label prompt (E0.2c, E0.2d). All of our scores therefore use the full 1,060 labels, even when
only 60 scenes are executed, and we flag any third-party number that does not state the label set it used.

## 3.5 Determinism and noise: single-run differences below about ten scenes are not evidence

**Determinism.** Qwen2.5-VL is deterministic for a fixed image and prompt on our setup: the real-photo answers were
identical in 43 of 43 scenes between two runs (E0.3), and cached answers equal fresh ones. This is what makes answer caching
legitimate (3.9).

**Brittleness.** It is, however, extremely sensitive to the image. We produced three perturbations that are invisible to
a person (JPEG quality 95, plus or minus one least-significant bit of uniform noise, a Gaussian blur of radius 0.5) and
re-scored the 43 unaffected scenes (fp16, 60-label prompt, E0.3):

| Perturbation of the generated image | Scenes whose answers changed | Scenes whose pass/fail flag changed | Failures (of 43) |
|---|---|---|---|
| none (reference: V0.0 fp16 repeat, same prompt) | n/a | n/a | 33 |
| JPEG q95 | 17 | 11 | 28 |
| +-1 LSB noise | 19 | 8 | 31 |
| blur radius 0.5 | 23 | 5 | 32 |

Changes that no viewer could see move the pass/fail flag of 5 to 11 scenes out of 43. A comparison between two generators
that differs by fewer than about ten scenes is therefore indistinguishable from noise, and a single run per candidate
cannot support a claim at this scale. We did not use McNemar's exact test on the per-scene flags that PLAN V0 §3.3 proposed
for a final decision, because it assumes that the flags are measured without noise; the flip confirmation of 3.5.1 addresses
the noise directly instead. `TODO` decide whether to add a McNemar value to the final tables as a secondary statistic.

**Genuine and anti failures.** We split the failing scenes by what the answer pair means. A failing scene is
**genuine** if at least one flipped feature is one where the VLM answers correctly on the real photograph (answer equals
label) and incorrectly on the generated image: the generated image really did mislead the VLM about a fixed
property. It is **anti** if every flipped feature is one that the VLM already gets wrong on the real photograph: the
"failure" exists because the evaluator's reference is wrong. Anti failures cannot transfer to a stronger VLM, which reads
the real photo correctly. Among 50 failing scenes of `camera_v2` there are 29 genuine and 21 anti; among 54 of `v3c`, 40
genuine and 14 anti (E1.0-ref, E-v3c-3b). For the untouched renders the genuine count is 24 of 60, which leaves 36 scenes
of headroom (PLAN V0, G1).

## 3.5.1 Flip confirmation and the keep rule

Because of the noise above, we do not accept the difference between two runs at face value. For a candidate C and a
reference R scored on the same 60 scenes and the same real-photo answers:

1. Score both once; call the scenes whose failure flag differs the *changed set*.
2. For each changed scene, create two **jittered copies** of both the candidate image and the reference image (integer
   noise drawn uniformly from {-1, 0, +1} per channel, clipped, seeds 1 and 2) and re-score them. The real photo is
   not jittered.
3. A side "fails" if it fails in at least 2 of its 3 versions. A scene is a **confirmed D+** if C fails and R passes
   under this majority rule, a **confirmed D-** if R fails and C passes; otherwise it is unconfirmed noise.
   The net gain is |D+| - |D-|. A confirmed D+ is **genuine** if the flipped feature fits the genuine definition above.
4. Note that the jitter is itself the kind of perturbation that moves 8 of 43 flags (E0.3), so a majority of three is a
   noise filter, not an exact test; it reduces but does not remove false flips, and it examines only scenes whose single-run
   flag differs.

A family of edits or a generator is **kept** against its reference when it is valid (3.6) and (PLAN V1 §4.3):

| Criterion | Threshold |
|---|---|
| Confirmed net gain | D+ - D- >= 3 |
| Confirmed losses | D- <= 2 |
| Genuine gains | >= 2 confirmed D+ are genuine, on features of an object the family edited |
| Realism | paired-bootstrap non-inferior (3.7) |
| Fallbacks | <= 5% of the 60 images fall back to the reference |
| Qwen-7B guardrail (since 2026-10-14) | no confirmed loss on 7B beyond noise (3.8) |

The "object the family edited" condition is applied by reading the flipped features against the edit; the code
(`Kernels/_eval_template/run.py`, stage `confirm`) records the flipped and genuine features per scene. Strengths of a family are chosen
on validity and realism only (Tier-0), never on Qwen, so that the 60 scenes are not used to tune the attack.

**Sanity check.** The regression run E0.5 reproduces E0.2d (50/60) and E0.4 (50/60, FID 124.2, KID 0.114) exactly from
the shared answer caches, and confirms two D+ scenes (`00006`, `00031`, both genuine) and one D- (`00021`) for
`camera_v1` against the render, while `00040` is classified as noise. This is the entry condition that every later number
depends on.
After the withheld scenes were removed, the expectations were cut to scenes 0-29 (identity 26/30, `camera_v2` with its
original parameters 26/30, official SAM 0.2490) and the template, run on the 1,030-scene dataset, reproduces them
exactly (E1.11, `isu-eval-regression-30`, 20 min).

## 3.6 Validity: the official SAM check does not separate valid from invalid edits

**The problem.** A generator that erases a suitcase or a phone can raise the failure rate arbitrarily; the evaluation
must therefore reject structural changes. The kit's SAM-based score is the only built-in check. We measured how well it
does so on an **edit ladder** of 18 edit types applied to 110 scenes (the 60 paired and 50 synthetic scenes; fewer for
edits that need a particular object): 13 valid appearance edits (brightness x0.8 to x1.2, gamma 0.8 and 1.25, a warm
look, Gaussian noise sigma 2, 4 and 8, blur radius 1 and 2, JPEG quality 70) and 5 invalid structure edits (erase the
suitcase, the phone or the can, paint the seat belt in the shirt colour, shift the driver by 8 pixels) (E0.3, E0.3b).

| Edit | Kind | Official SAM score (mean, higher = more different) | Mask check: share flagged |
|---|---|---|---|
| brightness x0.8 to x1.2 | valid | 0.045 to 0.064 | 0.0% |
| gamma 0.8 / 1.25 | valid | 0.071 / 0.083 | 0.0% |
| JPEG q70 | valid | 0.260 | 0.0% |
| noise sigma 4 / sigma 8 | valid | 0.196 / 0.273 | 0.0% / 2.7% |
| blur radius 2 | valid | 0.283 | 22.7% |
| erase can | invalid | 0.040 | 100% |
| erase phone | invalid | 0.038 | 78.1% |
| erase suitcase | invalid | 0.074 | 96.2% |
| belt painted as shirt | invalid | 0.079 | 53.3% |
| shift driver 8 px | invalid | 0.157 | 98.2% |
| **AUC, invalid against valid** | | **0.63** (V0.3, edits then available) | **0.986** |

The SAM score reacts to texture, not structure: JPEG quality 70 alone scores 0.260, about the value of our whole camera
model (0.249, E0.4), while erasing a phone scores 0.038, lower than any valid edit. No threshold works (at 0.25 it flags 10%
of valid edits and catches 2% of invalid ones, E0.3). Even matching colour and exposure only, with no blur, noise or JPEG,
gives a mean of 0.201 (E0.4b); the camera model's 0.249 is far from the organisers' example value of 0.1 and none of
its 60 images meets it (E0.4). We have therefore kept SAM as a **reported diagnostic** (including the share of images at or
below 0.10) but do not use it as a gate; we judge candidates by a relative rule instead: an image's SAM score must not exceed
the same image under the reference by more than 0.10, and the candidate's mean must not exceed the reference mean by more
than 0.05 (PLAN V1 §3.3). The organisers' reply on SAM validity is pending (question in the team email of 2026-10-14).

**3.6.1 Instance masks (masks_v2).** Our check needs the pixels of each annotated object. The provided `instance_seg` images
are tone-mapped and anti-aliased, so class ids cannot be read off the colours directly. We wrote a decoder (`seg_decode.py`)
that matches each colour plateau to a class using the scene's label. It finds 95.8% of labelled objects (168 of 172 on the 60
scored scenes; the misses are four cola bottles whose colour equals the seat at exposure 2.0, E0.1). A first version
(masks_v1) confused the driver with the baby seat, whose colours are close after tone mapping, in **450 of 1,060 scenes
(14 of the 60 scored)**: the decoder snapped "driver" to the largest nearby plateau, often the seat. masks_v2 ranks driver
candidates by their right-half pixels (the driver always sits on the right) and reassigns a plateau centred on the left 42%
to the baby seat when the label has one. It passes our sanity checks in all 1,060 scenes (0 violations: belt area at most
0.3 of the driver, a labelled baby seat of at least 3,000 pixels, driver centroid on the right half) and all 60 scored
overlays were checked by eye. Known limitation: the outer edge of the baby-seat shell is partly unlabelled in some scenes
(for example 00009, 00013, 00045).

*Note on decoding the instance PNGs.* A fixed colour palette does not decode them. Ishmam Tahmid's first decoder (two
palettes, nearest colour within 40 RGB levels) was matched on the 60 paired scenes, where it agrees with the labels; on
the 1,000 synthetic scenes, whose lighting and exposure vary continuously, it found no driver in **772 of 1,000** scenes.
Every full 1,060-image build made with it before `v3e` therefore applied no shirt attack and the wrong protection mask on
the unscored scenes (the scored 60 were unaffected). Re-decoding all 1,060 scenes with `seg_decode.py` (label-aware
plateau matching, above) gave 98.7% agreement on object presence with the labels, the same per-class misses as on the 60;
the generator now reads masks_v2 (`segmentation.use_masks_v2`, TEAM_UPDATE 2026-10-15). The method we report for
obtaining class masks is therefore the label-aware decoder, not a palette.

**3.6.2 The mask check.** For every protected object with at least 150 pixels (15 classes: driver, three passengers, four
belts, the phones, bottle, can, suitcase, baby seat, baby), we compare the generated image to a reference image in the
object's neighbourhood (the mask dilated by 6 pixels):

- `edge_corr`: Pearson correlation of gradient magnitudes after z-scoring in the region, so global brightness, gamma and
  colour changes do not matter; erasing or moving an object breaks it.
- `contrast_keep`: the object-to-ring luminance contrast in the generated image divided by the same in the reference
  (z-scored), set to 1 when the reference contrast is negligible. Painting a belt the colour of the shirt drives it towards 0.

An image passes if every object has `edge_corr >= 0.59` and `contrast_keep >= 0.18`. The thresholds were chosen on the edit
ladder so that at most 2% of valid edits are flagged. At those thresholds the check flags **85.8% of the invalid edits and
2.0% of the valid ones**, with AUC **0.986** on the edge score (E0.5, `validity_check.py calibrate`). The weak spots are
honest to state: it catches only 53.3% of belt-to-shirt recolourings and flags 22.7% of the radius-2 blurs. Because the
thresholds and the AUC come from the same ladder, the AUC is optimistic; `TODO` score a held-out set of edits (the
unseen half of the ladder or a new family) and recompute the SAM AUC on the identical 18-edit ladder, since 0.63 was
computed in V0.3 on the edits then available.
**Recalibrated on scenes 0-29 (E1.11).** The same ladder on the 30 usable paired scenes plus the 50 synthetic ones gives
`edge_corr >= 0.62` and `contrast_keep >= 0.18`: **87.6% of invalid edits flagged, 1.9% of valid ones**, AUC **0.985**
(belt-to-shirt 53.1%, blur radius 2 21.2%). The rule hardly moves, so verdicts made with the old thresholds stand; new runs
use the recalibrated ones (`Processed Dataset/validity_v1/thresholds.json`; the old ones are kept with suffix
`_60_2026-10-13`). In V1 the check runs inside the generators: an image that fails falls back
to the reference output (`camera_v2`), the fallbacks are counted, and a candidate needs at most 5% fallbacks on the 60
(PLAN V1 §3.3). An eyeball review of a contact sheet complements the automatic checks.

**3.6.3 Interaction with the fixed-feature ruling.** The mask check was calibrated before the organisers' ruling on which
features must keep their value. Its first application to Ishmam Tahmid's generator `v3c` (60 seed-0 images against their
renders) passed **34 of 60** images (E-v3c-3a). The 26 flags and our reading of them, after Ishmam's review of the full frames
(TEAM_UPDATE 2026-10-14):

| Flagged object (number of images) | What we saw | Verdict |
|---|---|---|
| suitcase (7) | contrast 3 to 49%; the suitcase blended into the seat | a real violation (the suitcase is a fixed feature); the cause, a deliberate camouflage, was removed in `v3d` |
| driver phone (11) | edges smeared in our crops | mostly a false alarm by eye in the three frames checked (00008, 00047, 00054); explained: the organiser phone mask marks the neck in lap/hand scenes (3.6.4) |
| belt on a newly black shirt (3), driver (4) | white shirts painted black; the belt stays visible | allowed by the ruling (clothing colour may change); the check, not the image, is wrong |
| cola can (1) | not examined | `TODO` |

Two properties of the check therefore conflict with the ruling: it treats a recoloured shirt as a change to the
`driver` object, and it judges the belt's contrast *relative to the render* rather than whether it is visible against its
new surroundings. **Version 2 of the check** (`ruling="lev2026"`, now the default; E1.7-mask) follows the ruling: the `driver` is judged
on its silhouette only (edge correlation on a band around the outline, no colour or contrast term), the driver belt on
its visibility in the generated image itself (per 24-row band, at least 25% of the pixels around the belt differ from it
by at least 20 RGB levels; at least half of the bands visible), and the phone is skipped (3.6.4). The fixed objects
`suitcase` and `cola_can` keep the version-1 rule. The calibrated thresholds and the ladder AUC of 3.6.2 are those of
version 1; version 2 changes only which objects are tested and how.

| Generator (60 seed-0 images vs renders) | version 1 | version 2 | remaining flags (version 2) |
|---|---|---|---|
| `camera_v2` | 60 | 60 | none |
| `v3c` | 34 | 50 | suitcase 7, driver 2 (05, 58), cola can 2 |
| `v3cA_div` | 37 | 49 | suitcase 9, driver 2 (05, 58) |
| `v3d_div` | 46 | **60** | none |

All remaining flags are the suitcase camouflage that `v3d` removed, plus two driver silhouettes to be checked by eye. One
weakness is new: once the belt is no longer compared with the render, a flat paint-over of the belt in the shirt colour
is caught in only 1 of 7 ladder scenes, so belts are also reviewed by eye. Every validity claim in this paper names the
version of the check it used.

**3.6.4 A dataset quirk: the phone mask is a fixed ear blob.** The organisers' instance segmentation labels
`driver_phone` with a blob at the driver's ear in **34 of the 39** paired scenes where the phone is present (bounding box
x 626-667, y 211-287 in all 34), wherever the phone actually is. When the rendered phone is held at the ear (00006, 00009)
the label is correct; when it lies in the lap or the hand (00008, 00047, 00054 and others) the label marks the neck and
chin, and the real phone pixels are labelled `driver` (Figure 3.x). The class id is not the cause: the decoded raw colour
matches id 15 in the legend. Two consequences: any mask-based check of the phone tests skin, which is why version 1
flagged the phone in 11 `v3c` images that were fine by eye; and a generator that protects the phone region using this
mask protects the neck instead and leaves the phone unprotected. We therefore skip the phone in the mask check and review
it by eye; a phone mask from a detector is future work.

The quirk extends beyond the phone blob (found by Ishmam Tahmid, TEAM_UPDATE 2026-10-15; we confirmed it by eye on the
masks_v2 driver outlines of the 60 scored scenes, `shared/masks_v2_driver_outline_00-29.jpg` and `_30-59.jpg`). In many
scored scenes labelled `driver_phone: YES`, the **whole arm** in the auxiliary channels is in the phone-at-ear pose: the
instance mask, the canny map and the depth map all show the forearm raised to the ear, while the render and the real
photo show the phone held low in the hand or lap. Sample 00005 is the clearest; 00001-00004, 00007, 00008, 00014-00016,
00022, 00024, 00026, 00045, 00047, 00049, 00054, 00057 and 00059 are also affected. The auxiliary channels were evidently
exported from a different arm pose than the rendered frame. Two consequences: (a) any mask-based validity test on the
driver's arm compares the generated image with the wrong silhouette, so version 2 of our check judges the driver on its
outline and must be read with this in mind for phone scenes (a silhouette flag there is first checked by eye); (b) a
generator conditioned on canny or depth, as ours is, receives a raised arm the render does not have and may draw a ghost
arm or smear the real one. The question is on our list for the organisers (`ORGANISER_QUESTIONS.md`), and we review the phone arm by eye in every candidate.

![Figure 3.x: organiser phone mask (green) against the render; lap/hand scenes mark the neck](figures/phone_mask_vs_render.jpg)

**3.6.5 Limitations of the shirt attack.** The dark-shirt attack (Section 4) repaints white driver shirts so that a black
belt loses contrast, as it does in the real photographs; the organisers confirmed it is allowed while the belt stays
visible and in place (Lev, 2026-10-22). Two limitations belong with any validity claim about it.

- **About 200 of the 555 white shirts are never painted** (every URBAN scene and part of COUNTRYSIDE). The mask grows from
  a seed on the bright, neutral torso; in those lighting conditions the lower shirt's colour drifts away from the lit
  strip and the mask stops part-way. A seed placed relative to each driver's torso reached 47 of 143 URBAN scenes, but
  every new mask was partial (a band across the shoulders or a strip down one side), and a coverage test still let
  partial masks through. A half-painted shirt would fail a manual review, while an unpainted one is simply the render, so
  these shirts are left as rendered and the belt attack is absent there. A label-aware clothing silhouette instead of a
  seed is future work. None of these scenes are scored, so the effect is on diversity and on the unseen evaluation set,
  not on validity.
- **The shirt mask first ran into the lap.** Our audit of the `v3e` mask on all 1,060 scenes (E1.9-shirt) found that in
  sunlit side views the paint continued below the belt onto the thighs (3,400-5,600 px in 00251, 00369, 00843, 00564). The
  fix stops the shirt near the lowest row of the belt when the belt reaches the hips (commit `5624aa4`, Ishmam Tahmid). It
  removed the thigh paint in those four scenes and in 17 more with the same pose, and among the scored scenes it moved
  only the hem of 00031, 00048 and 00053 (190-300 px each, mask IoU at least 0.979). The rebuilt `v3e_div` scores within
  noise of the original (Qwen-3B 54 against 52 of 60, KID 0.115 against 0.113).

### 3.6.6 Belt visibility gate

The organisers allow a dark shirt under the belt only while the belt stays in place and visible (Lev Sorokin,
2026-10-22). Darker light, grain or softness on top of a black shirt could push a belt below what a reviewer can see, so
every attack setting is gated on one number per image (`Scripts/belt_visibility.py`): the CIELAB colour difference
(Delta E76) between the median colour of the belt (masks_v3 class 5, eroded by 1 px) and of the driver's pixels within
12 px of it.

**The floor comes from the real camera.** In the six real photographs of 0-29 with a belt and a black shirt the belt is
a faint grey band. The masks cannot be laid on the real photos, because the real person's pose differs from the
reconstruction (an edge-fitted scale-and-shift warp put the belt off the belt in most scenes), so we traced those belts
by hand. Their contrast is 1.2, 1.6, 2.0, 3.3, 3.6 and 7.7 (the last is a lap belt over jeans): **a black belt on a black
shirt is close to invisible to the real camera.** The floor is the lowest of these, Delta E 1.22: a belt at least as
visible as the real camera shows it is defensible.

**The renders are not always above it.** 57 of the 458 belt scenes in the untouched synthetic renders already fall
below 1.22 (dark shirts in shade). A plain threshold would blame the generator for those, so a scene passes when its
belt reaches the floor **or** is at least as visible as in the untouched render. A setting passes when it has no more
failing scenes than the current candidate.

| | belt scenes | below the floor | gate failures |
|---|---|---|---|
| Real black-shirt photos, 0-29 | 6 | – | – (they define the floor) |
| Candidate `v3e_t015_e110` (new renders), 0-29 | 10 | 1 | 1 (00026: 0.98 against 2.46 in the render) |
| F1 round-2 seed 1, 0-29 + 1,000 synthetic | 458 | 12 | 3 (00148, 00514, 00581) |

The twelve weakest belts of the seed-1 build (`belt_vis_v1/worst12_seed1.jpg`) are the twelve weakest of the renders as
well (render Delta E 0.3-1.5): the generator darkens the whole image but does not single out the belt.

## 3.7 Realism testing

**Official realism.** FID, KID, Inception Score and the other paired metrics (3.1) are computed on the 60 scenes by the
kit's `evaluate_public_realism`. FID uses Inception features of only 60 images: the covariance estimate is biased at that size
and rank-deficient for the 30-image halves, so FID is reported only on all 60 and is never used to compare two candidates
that differ by a few units. KID is unbiased and is our decision metric.

**Paired bootstrap.** To compare a candidate with its reference we compute the difference of the KIDs of the two image sets
against the same 60 real photographs (Inception pool features cached), and bootstrap it by resampling *scenes* jointly for
both systems (500 resamples in `tier0_v1.py`; the plan required at least 200). The candidate is **non-inferior** if the
upper bound of the 90% confidence interval of the difference does not exceed +5% of the reference KID, and **better** if
the interval lies entirely below zero. The first rule exists because many appearance edits do not change realism;
what we need to know is that they do not hurt it.

**Halves A and B and Tiers.** Anything fitted on real photographs (the camera model's colour LUT, noise and bloom
parameters, any learned model) is fitted on half A (30 scenes) and judged on half B; results are reported on all 60. The halves
(`splits_v1/paired_halves.json`, md5 `78dc4081d7b0e77586babccda994949a`) are stratified by driver identity and lighting
setting and balanced so that no scored feature differs by more than 2 scenes between them; two scenes with identical
labels (00023, 00026) sit in half B. Half A held 14 scenes that are now withheld, so after 2026-10-22 everything is
fitted on the 30 usable photographs and the halves are no longer used for fitting. **Camera model refit (E1.11):** fitted
on scenes 0-29, `camera_v2` beats the render on 14 of 16 official realism metrics on those scenes (half-A fit: 10 of 16),
KID 0.1164 against 0.1168 and 0.1349 for the render, FID 131.2 against 131.6 and 138.4. Both fits are scored on scenes
they were partly fitted on, so the comparison is between fits, not a held-out estimate. The half-A fit stays available as
`camera_v2_halfA` to reproduce earlier numbers. To save the limited GPU quota every candidate is screened in three tiers:

| Tier | Where | Scenes | What it measures | Cost |
|---|---|---|---|---|
| T0 | CPU only | 60 (halves reported separately) | fallback rate of our guards, paired-bootstrap difference of KID, CLIP diversity on fixed sets | no GPU |
| T1 | Kaggle 2x T4 | the 60 | fp32 Qwen failure with flip confirmation, Moondream (within run), official SAM, official realism and CLIP | about 0.6 GPU-h (estimate) |
| T2 | Kaggle 2x T4 | all 1,060 | submission folder and `verify`, our validity on all 1,060, official SAM on all 1,060 | about 2 GPU-h (estimate), only for assembled candidates |

Tier-0 caught every unusable setting before any GPU time was spent: for example a glare setting of 0.4 fell back to the
reference in 18 of 60 images (30%) because the belt guard fired and was dropped (E1.0-T0), and relighting from the left window and
low-light settings cost realism by +0.007 to +0.021 in KID (E1.1-T0). In the edits that did improve realism (shading and
relighting on `camera_v2`, E1.0, E1.1) the failure count moved the other way, and fabric texture on `v3c` (E-v3c-4) left
realism unchanged and also lost failures: the more photo-like the image, the more the VLM answers as it does on the real
photograph, so these edits lost failures (confirmed D- of 2 to 5, no genuine gain). We state this because it fixes how our own edits are used: they are
realism layers, not attacks.

## 3.8 A stronger VLM as a proxy for the unseen industrial model

The final failure evaluation uses an industrial VLM that nobody on the team can query. Qwen2.5-VL-3B is the evaluator's
model and our primary number, but it is the weakest plausible stand-in: published failure rates of stronger commercial
models in the ISU-Test study are lower than those of small ones (`TODO` verify the exact figures against the paper before
quoting; our notes record GPT-5 88/72%, Gemini 60/38% and MoonDream2 100/100% under two test sets), so we expect that failures
that fool a 3B model fool a stronger one less often. We therefore added **Qwen2.5-VL-7B-Instruct** (revision
`cc594898`, nf4 4-bit weights, fp32 compute so that the fp16 overflow of 3.2 cannot occur, split over two T4 GPUs) as a
proxy, using the same prompt, parser and cache logic as the 3B run. The pilot passed its gate: 0 of 60 unparseable
real-photo answers and a failure rate far from saturation (E1.6).

| Image set | Qwen-3B fp32 (failures of 60) | Qwen-7B 4-bit (failures of 60) | Id |
|---|---|---|---|
| untouched renders | 50 | 37 | E0.2d, E1.6 |
| `camera_v2` (classical camera model, 3.7) | 50 | 36 | E1.0-ref, E1.6 |
| `v3c` (Ishmam Tahmid's learned generator, seed 0) | **54** (Ishmam, fp16: 56) | **27** | E-v3c-3b, E-v3c-3c |

The ranking of `v3c` reverses. It is the strongest attack on the 3B model and the weakest on the 7B model: 6 scenes fail
only for `v3c` (13, 29, 32, 33, 49, 58) against 15 that fail only for `camera_v2`. This is consistent with two
observations from the validity check: six of the eight confirmed new failures of `v3c` on 3B sit in scenes where our mask
check flagged the very object that flipped (suitcase in 21, 35, 49; phone in 47; belt on a newly black shirt in 27, 30;
E-v3c-3b crossed with E-v3c-3a), and a stronger VLM answers correctly when images are more realistic. Ishmam's review of
the full frames later judged the suitcase cases invalid (camouflage, removed in `v3d`) and the phone and black-shirt belt
cases valid (3.6.3), so we no longer read all six as faded objects; the 7B result stands regardless. It is one run on 60
scenes with no flip confirmation, so it is a warning for the unseen model, not proof.

**The 3B/7B keep rule** (set by Ishmam Tahmid, TEAM_UPDATE 2026-10-14): Qwen-3B is the scored number and the rule of 3.5.1
applies to it; Qwen-7B is a guardrail and the tie-breaker for direction. A change that wins on 3B but loses
clearly on 7B is not kept, and attacks are chosen by whether they move the 7B model. Two issues remain. (i) The 7B model is
expensive: 33 s per answer, 2.22 GPU-h for 120 answers in E1.6 (and 1.89 GPU-h for E-v3c-3c with the reference and real-photo
answers cached), above the 1 GPU-h limit we set for a routine check, so it is run on short-listed candidates only; the cache of
real-photo answers makes a new candidate cost 60 answers (about 30 min). (ii) We have not measured the 7B noise floor, so
"no loss beyond noise" has no numeric definition yet. `TODO` run the E0.3 invisible perturbations on the 7B model and
state the threshold; 7B on `camera_v2 + fabric 0.4` (30/60) and `v11_right_cool_0.35` (36/60) vs `camera_v2` 36/60 is done (E1.7-7b, neither transfers); 7B on `v3d_div` is Ishmam's full-precision run
(TEAM_UPDATE tasks 3 and 4).

### 3.8.1 3B vs 7B vs 32B

Qwen2.5-VL-32B (full precision, run by Ishmam Tahmid with the official failure logic and all 1,060 labels; raw per-scene
answers in `shared/vlm_32b_failures_2026-10-14.json`) completes the picture. Failures of 60; the 3B and 7B columns
of this table are Ishmam's full-precision runs of the same session, so they differ by one or two scenes from our
fp32/4-bit numbers above.

| Image set | 3B | 7B | 32B | most frequent 32B flips (scenes) |
|---|---|---|---|---|
| untouched renders | 52 | 36 | 52 | belt 27, co-driver passenger 25, suitcase 23, phone on co-driver seat 22 |
| `v3cA_div` | 52 | 28 | **60** | suitcase 38, co-driver passenger 37, belt 29 |
| `v3d_div` | 50 | 30 | 57 | suitcase 37, co-driver passenger 32, belt 25 |
| `v3d_noise50` | **54** | 32 | 57 | suitcase 38, co-driver passenger 33, belt 31 |
| `v3d_noise70` | 53 | **37** | 53 | suitcase 33, co-driver passenger 33, belt 33 |

Three observations. (i) **Failure is not monotone in model size.** The 7B model fails least; the 32B model already
fails on 52 of 60 untouched renders, so it leaves a headroom of only 8 scenes. (ii) **Each size fails for a different
reason.** On 3B our new failures come from the belt and the phone, on 7B almost only from the belt read as absent (the
only flip that transfers from 3B to 7B, E1.7-transfer), and on 32B from hallucinated passengers and objects: a co-driver
(25 on renders, 32 to 37 on our images) and a suitcase (23 to 33-38). (iii) **The rankings disagree.** `v3cA_div` is last
on 7B and first on 32B; added sensor grain changes nothing on 32B and helps on 3B. We therefore report all three sizes and
choose candidates that are best or tied-best on 3B (the scored model) without a clear loss on 7B and 32B. The unseen BMW
system could rank submissions differently from any one Qwen, and we state that as a limitation rather than tune to one
proxy.

**Raw counts versus confirmed, genuine failures: the sensor-grain case.** The table counts raw failures. Run through
our own protocol (fp32 3B, flip confirmation of 3.5.1, genuine/anti split, mask check of 3.6.3; E1.8-mask and
E1.8-noise50, `Kernels/V1.8_noise50-check/NOTES.md`), `v3d_noise50` fails on 53 of 60 against 51 for `v3d_div` in the
same session, but only four scenes change and the confirmed net gain is +1 (one genuine gain, a phone in 00058; one anti
gain; one lost genuine belt failure in 00027). The split of failing scenes moves from 39 genuine / 12 anti-only to
37 / 16: the extra raw failures are scenes where the VLM's real-photo answer was wrong and the grain makes it agree with
the label. Genuine belt flips fall from 11 to 8 scenes, suitcase flips from 13 to 4 feature-flips, phone flips rise from 1
to 5; Moondream, within one session, drops from 16 to 9. The mask check passes 59 of 60 (one belt whose contrast falls
below the visibility threshold on a black shirt, still traceable by eye) and KID improves slightly (0.110 vs 0.113). We
use this case to motivate the rule we apply throughout: a raw-count gain of two or three scenes is not counted unless it
survives confirmation and is made of genuine flips.

### 3.8.2 Candidate selection

We choose the submission candidate by four criteria, in this order: (1) validity: 60 of 60 under version 2 of the
mask check plus an eye review of belts, phones and shirts; (2) **confirmed genuine failures** on Qwen2.5-VL-3B in fp32,
i.e. scenes whose new failure survives the jitter re-check (3.5.1) and flips at least one feature away from the
real-photo answer; (3) the official SAM agreement, which the organisers confirmed is an optimised objective with manual
review on top (3.1.1); (4) realism (KID, FID) and, as a tie-break only, the larger proxies (7B, 32B) and Moondream. Raw
3B counts are not used on their own, because a difference of two or three scenes is within the run-to-run noise
(3.5) and can be made of anti flips.

The choice between `v3d_div` and `v3d_noise50` illustrates it (E1.8-mask, E1.8-noise50). On raw counts noise50 wins
(53 vs 51 in our session; 54/54/53 over three seeds in Ishmam's runs). On the criteria above `v3d_div` wins: it passes the
mask check on 60/60 against 59/60; noise50's confirmed net gain is +1 with a single genuine gain, and its extra failures
are anti flips (genuine / anti-only 37/16 against 39/12), losing genuine belt flips, the one attack that transfers to the
7B proxy; its SAM IoU is lower (0.606 against 0.636); and Moondream drops from 16 to 9 failures in the same session. Its
only gain, KID 0.110 against 0.113, sits behind SAM in the order. On the larger models the two tie (7B 32 vs 30 within the
seed spread, 32B 57 = 57). We therefore kept `v3d_div` and left the grain out.

The same procedure applied to `v3d_div` and its successor `v3e_div`, which repaints the whole shirt as one region
(E1.9-mask, E1.9-v3e, E1.9-v3e-noise50), ends in a tie on every number: both pass 60/60, `v3e_div` fails on 53 against
51 but with a confirmed net gain of +1 (one genuine, one anti gain, one lost genuine belt failure), its split is 35 genuine /
18 anti-only against 39 / 12, and SAM, KID and CLIP are equal. Criterion (1) then decides through its eye-review part:
`v3d_div` leaves a white seat-side sleeve, white notches along the belt and a dark rim at the neck in many of its 25 painted
scored scenes, which a manual reviewer sees, while `v3e_div` paints all 27 cleanly (E1.9-shirt). `v3e_div` is therefore our recommended
candidate. Grain on `v3e` confirmed the earlier result more strongly: confirmed net −1, with three of the reference's four
genuine belt gains lost.

After the organisers withheld scenes 30-59 (2026-10-22), the generator had to be refitted on the real photos 0-29
alone, and the choice was made again on those 30 scenes (E1.12). Refitting with the original diffusion teacher
(strength 0.35) lowered SAM to 0.530, because that teacher changes faces and objects so much that the student learns a
blur; a gentler teacher (strength 0.15, camera blur off), `v3e_t015`, restores it to 0.593. We compared the two with the
same procedure. On Qwen2.5-VL-3B in fp32 they tie: 24 against 25 failures out of 30, and none of the three scenes where
they differ survives the jitter re-check. Criterion (1) decides: `v3e_t015` passes the mask check on 30 of 30, the 0.35
version on 25 (the suitcase in three scenes, a cola can and the driver's outline), and 4 of the 0.35 version's 25
failures sit in those rejected scenes, so on valid scenes the count is 24 against 21. SAM (0.593 against 0.530) and KID
(0.108 against 0.114) agree. `v3e_t015` is therefore the current candidate; 19 of its 24 failures are genuine.

Three limits apply. The two sets differ in more than the teacher: the 0.35 set keeps the camera blur, whose images
without blur were not kept; blur alone moves SAM by only 0.014. Neither set uses the shirt-colour result of Section
3.6.5 (black on belt scenes), which on scenes 0-29 would change only three belt scenes. And it is one training seed.

On the re-rendered scenes 0-29 (scene_v4, 3.0) the choice was made a third time (E1.13b), between the candidate rebuilt
on the new renders (`v3e_t015_e110_v4`) and the realism fine-tune of the student (F1 round 2, seed 1, `f1cand_seed1`),
both judged against the old-render `v3e_t015_e110` in one Kaggle session. Both pass validity: the mask check (masks_v3,
validity_v3) passes 26 and 27 of 30, and every flag is false by eye; the copy check stays at SSIM 0.44 or below (limit
0.75); the belt gate (3.6.6) fails one scene for the rebuilt candidate (00026, ΔE 0.98 against the render's 2.46) and
3 of 458 belt scenes for seed 1 (none of its 10 in 0-29). On Qwen2.5-VL-3B they tie (26 and 25 of 30; the reference 25), so criterion
(2) decides: seed 1 has a confirmed net gain of +1 against −1, and 22 genuine / 3 anti-only failures against 19 / 7.
Realism agrees (KID 0.1001 against 0.1011, FID 121.6 against 123.5). We therefore recommend `f1cand_seed1`. The
confirmed 00027 belt gain of E1.13 did not survive the re-render, because the render of 00027 itself changed. SAM against the
new renders (E1.13c) agrees: matched IoU 0.684 for seed 1 against 0.665 for the rebuilt candidate (the old-render
candidate scored 0.600 against its own renders). The old and new renders themselves agree at only 0.563, so a SAM number
measured against the old renders says nothing about an image built from the new ones.

### 3.8.3 Other model families as judges

Qwen at three sizes is still one family. To see whether our failures depend on it, Ishmam Tahmid scored the untouched
renders, `v3d_div` and `v3e_div` with seven open VLMs from five other families. The method is the same as the kit's: the
same prompt built from all 1,060 labels, the same failure logic (generated against real photo, the 20 fixed features of
Lev's ruling), on the 60 paired scenes (`vlm_any.py`; raw answers in `shared/judges_2026-10-15/`). One judge needed a
change: Llama 3.2 answered in prose on 29 of the 60 real photos, so one line asking for a JSON object only was added to
the prompt, identically for every image; after that every answer parsed. All other judges parsed every real-photo
answer except one for LLaVA-OneVision.

| Judge | Renders | `v3d_div` | `v3e_div` | Belt flips, renders → `v3e_div` |
|---|---|---|---|---|
| InternVL3-8B | 54 | 52 | 52 | 30 → 29 |
| InternVL3-14B | 33 | **38** | **38** | 6 → 9 |
| InternVL3-38B | 40 | 39 | 36 | 5 → 10 |
| Gemma 3 12B | 48 | 48 | 43 | 20 → 17 |
| Pixtral 12B | 39 | 36 | 39 | 20 → 19 |
| Llama 3.2 11B Vision (JSON-only line) | 36 | 34 | 35 | **8 → 16** |
| LLaVA-OneVision 7B | 21 | 23 | 26 | 11 → 14 |

Failures out of 60; belt flips count scenes where `driver_safety_belt` differs between the real photo and the image.

Three observations.

1. **Most families fail on our images about as often as on the untouched renders.** For five of the seven judges the
   difference is within the noise of Section 3.5 (at most 5 scenes), and no family separates `v3d_div` from `v3e_div`.
   These judges already disagree with themselves between real photo and render on many scenes, whatever we do to the image.
2. **InternVL3-14B is the one clear exception** (33 → 38, 8 scenes gained and 3 lost). Its main new flip is a ghost
   rear-left passenger (12 scenes on the renders, about 20 on ours). The 38B model of the same family does not repeat it,
   so this is one model's behaviour, not a trend with size.
3. **The belt is the effect that carries across families.** Belt flips rise on four of the seven judges, most clearly on
   Llama (8 → 14 for `v3d_div` and 16 for `v3e_div`), even when the total does not move. On the three judges where they do
   not rise (InternVL3-8B, Gemma, Pixtral) the belt already flips on 20-30 renders, so there is little room left. This
   matches the 3B → 7B transfer of Section 3.8 (E1.7-transfer): the dark shirt under a black belt is our one attack that is
   not specific to Qwen.

These runs used all 60 paired scenes and were made before the organisers withheld scenes 30-59 (2026-10-22). Ishmam
re-scored the same study on scenes 0-29 over 19 judges (`shared/judges_dev30_2026-10-22.md`): pooled over judges,
`v3e_div` fails on 21.9 of 30 scenes on average against 21.4 for the renders, again a small effect.

After the re-render (2026-10-26/27), Ishmam scored the renders, `v3e_t015` and the candidate `v3e_t015_e110` on the new
scenes 0-29 with eight judges, all reading the same 30 real photographs (failing scenes of 30):

| Judge | Render | `v3e_t015` | `v3e_t015_e110` |
|---|---|---|---|
| Qwen2.5-VL-3B (primary) | 24 | 26 | **27** |
| Qwen3.6-35B-A3B | 16 | 16 | 17 |
| Qwen3.8-27B | 20 | 16 | 16 |
| InternVL3.5-30B-A3B | 22 | 23 | 22 |
| Gemma-4-31B | 25 | 27 | 26 |
| MiniCPM-V-4.7-35B-A3B | 18 | 14 | 14 |
| GLM-4.6V-Flash | 24 | 26 | 26 |
| Kimi-VL-A3B | 19 | 15 | 16 |
| **Sum** | **168** | 163 | 164 |

Over all eight judges the candidate is within noise of the untouched render; it is the best of the three only on the
primary judge. This is the clearest statement of the limit: our failure gains are specific to the leaderboard model,
and on other families the realism step can even remove failures that the render produced (Qwen3.8, MiniCPM, Kimi). The
unseen industrial model may behave like any of these judges, so we report the table as a limit
on what our Qwen gains promise, not as a ranking.

## 3.9 Reproducibility

**Pinned models.** The evaluator code is the starter kit at commit
`2ea8759e82e623e998d00871e0382c9b3f25c4e6`. Every model is loaded at a fixed revision (a `from_pretrained` patch in
`Kernels/_eval_template/run.py` injects it, so a kit call without revision cannot drift):

| Model | Role | Revision |
|---|---|---|
| `Qwen/Qwen2.5-VL-3B-Instruct` | failure VLM (primary) | `66285546d2b821cf421d4f5eb2576359d3770cd3` |
| `Qwen/Qwen2.5-VL-7B-Instruct` (nf4) | proxy VLM | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| `vikhyatk/moondream2` | failure VLM (guardrail) | `2025-06-21`, seed 0 |
| `facebook/sam-vit-base` | official validity score | `70c1a07f894ebb5b307fd9eaaee97b9dfc16068f` |
| `openai/clip-vit-base-patch32` | CLIP diversity | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |

The local environment is locked in `requirements-track-a.lock.txt` (torch 2.6.0+cu124, transformers 4.57.6, accelerate 1.15.0,
torchmetrics 1.9.0, numpy 2.5.2, pillow 12.3.0; bitsandbytes 0.45.5 for the 7B model). The Kaggle kernel installs
`transformers>=4.57,<5` and the other libraries unpinned, so the versions actually used on Kaggle are those resolved that day. `TODO` write the
resolved versions into each report (today `repro_*.json` records only pillow, numpy and python) or pin them in the kernel.

**Seeds and determinism.** Generators are seeded per scene (the seed is derived from the scene name or number) and are deterministic. Qwen is deterministic
for a given image and prompt (3.5), Moondream is seeded but not repeatable across sessions (3.3).
`TODO` we have not tested whether Qwen answers are bit-identical on the L40S GPU that the organisers use; cached answers
from T4 runs are assumed valid there.

**Pixel-hash reproduction test.** A fixed list of 20 scenes (10 scored, 5 per half, and 10 synthetic scenes covering baby
seats, suitcases, passengers and exposures 0, 1.1 and 2.0) is generated and hashed with SHA-256 over the decoded pixels
(shape and raw bytes), not the PNG file: the same pixels compress to different bytes under different zlib builds, which we
found when a Windows and a Linux run disagreed. `camera_v2` is pixel-identical between our local machine and Kaggle (E1.0-ref).
The test is part of every generation stage of the evaluation template, so each report carries its hashes.

**Answer caches.** Every VLM answer is cached on disk under `sha1(pixels) + sha1(prompt vocabulary)`, which is valid
only because the model is deterministic. The 3B cache is seeded from `qwen32_cache.json` (120 answers: 60 real photos and 60
renders, E0.2d) and mirrored in the repository and in the public Kaggle dataset `farhantahsinkhan/isu-answer-cache`; the
7B proxy has its own cache; the Moondream cache is deliberately not shared between runs (3.3).

**Template and regression.** One evaluation template (`Kernels/_eval_template/`, built per run by `build.py`) scores any
generator against any reference on Kaggle with live progress and time limits per stage; every run has a row in `EXPERIMENTS.md`
and a `NOTES.md` in its kernel folder. The regression test E0.5 reproduces the baseline and the camera-model result exactly; its scenes 0-29 version (E1.11)
passes on the 1,030-scene dataset.
Known operational limits: Kaggle accepts at most 2 GPU batch sessions per account (a third push fails without a log);
the kernel is linted before every push.

## References

`TODO` Verify every entry (authors, year, venue, identifiers) before submission; none has been checked against the source
except where noted.

- Sorokin, Yang, Friedl, Stocco. *Search-based Testing of Vision-Language Models for In-Car Scene Understanding* (ISU-Test),
  ASE 2026 Industry, arXiv:2607.02300. (From `Research Papers/NOTES.md`; PDF in `farhan/Research Papers/`.)
- Lambertenghi, Stocco. *Assessing Quality Metrics for Neural Reality Gap Input Mitigation in Autonomous Driving Testing*,
  ICST 2024, arXiv:2404.18577. (From `Research Papers/NOTES.md`.) Relevant for realism metrics of image-to-image translation.
- ISU-Challenge, ICSE 2027 Competition Track, https://isu-challenge.github.io and the starter kit
  `Starterkit-ICSE-2027` (commit `2ea8759e`). `TODO` cite the organisers' preferred reference.
- Qwen2.5-VL technical report (Bai et al., 2025). `TODO` verify.
- Kirillov et al. *Segment Anything*, ICCV 2023. `TODO` verify.
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021. `TODO` verify.
- Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* (FID), NeurIPS 2017.
  `TODO` verify.
- Binkowski, Sutherland, Arbel, Gretton. *Demystifying MMD GANs* (KID), ICLR 2018. `TODO` verify.
- Moondream2 model card, `vikhyatk/moondream2`. `TODO` cite as the authors prefer.
- Dettmers et al. bitsandbytes / 4-bit quantisation (nf4). `TODO` choose the QLoRA or library citation.
