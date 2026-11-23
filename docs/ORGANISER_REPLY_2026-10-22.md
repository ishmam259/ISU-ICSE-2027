# Lev's reply to our 2026-10-21 email (received 2026-10-22)

Questions: `ORGANISER_EMAIL_2026-10-21.md`. **From now on, organiser contact goes through Discord, not email.**
Below: his answers in short, then what each means for us. His wording is kept where it matters.

## Answers

| # | Question | Answer |
|---|---|---|
| 1 | Dark shirt over the belt | **Allowed.** Clothing colour isn't scored and the belt stays in place. Hiding, removing or moving the belt is not allowed. |
| 2 | Labels and masks as input | **Allowed**, as long as no label is changed. `translate()` is called for every scene with `auxiliary_data` = stem, label, canny, instance segmentation, depth, also for the withheld scenes. |
| 3 | Fitting on the real photos | **Only on the first 30 of the 60 real photos** (`sample_00000`–`00029`). The other 30 plus a hidden dataset are the final evaluation. At inference the real photo is not available and must not be used. |
| 4 | Efficiency | The division by 60 was a bug, fixed in the current starter kit (divides by all generated images). Final: wall time of the whole run on the withheld scenes, **including model loading**, divided by the number of scenes. |
| 5 | Reproducibility | Bit-identical outputs not required; they score the images from their own run. Small numeric differences (GPU, half precision) are fine if the content is the same. **Fix all seeds.** |
| 6 | Aux channels in phone scenes | Confirmed. Masks are not used for scoring: SAM compares the generated image with the RGB render, and the manual review also uses the RGB render. |
| 7 | Track B scored features | **The 23 in `TRACK_B_FEATURES`** (`track_b/track_b_evaluator.py`, latest starter kit). Height, weight, head angles, lighting and environment are not scored. The website will be corrected. |
| 8 | Track B ranking and latency | Leaderboard ranks by **feature-level accuracy**; scene exact match and latency are reported alongside. Latency = mean `predict()` time per image after loading. Total time including loading must stay **under 2 hours**. |
| 9 | Track B training data | Fine-tuning on all images available to us is allowed. The final evaluation uses a different dataset of similar images. |
| 10 | What we submit | Code (`system.py`, Track A: `translator.py`) + a `Dockerfile` `FROM isu-challenge-base`. Weights in the submission (up to 2 GB) or downloaded during the build (internet during build only). Image at most 40 GB. Evaluation runs **offline on a 24 GB GPU**. Details: "Official Submission" in the track READMEs. |
| 11 | Submission | **Encrypted pull request** to the starter-kit repo ("Submitting via pull request" in the README). Every PR is evaluated automatically; the result appears as a PR comment and on https://isu-challenge.github.io/#leaderboard. Deadline **27 November 2026 AoE**. Paper on 4 December, format and page limit as in the ICSE 2027 competition track call. |

## What changes for us

**Track A**

- **Our fits must move to `sample_00000`–`00029` (answer 3). This is the urgent one.** `data.HALF_A` (our balanced half) holds 14 scenes from 30–59. These are real photos the organisers now hold back for the final evaluation. The v3d student's GAN fine-tune, `camera_model_halfA.npz` and the LED model are all fitted on HALF_A. They must all be refitted on the first 30, and v3e_div rebuilt and re-scored. `train_student.py --fit-on first30` exists, but it still fits the camera model on all 60, so that option needs changing too.
- **No real photos at inference (answer 3).** `make_submission.py` fits the LED model from `real/` at run time. The LED parameters must be fitted once and shipped as a file, like the camera model.
- **Failure on the final set is measured against the labels (latest starter kit, Track A README "Official Submission").** On synthetic scenes without a real photo, the ISU system's answer on our image is compared with the scene label. Realism uses the scenes that do have a real photo. Our 60-scene "real photo vs generated" numbers are still a useful proxy. The final metric, though, rewards making the VLM disagree with the label on synthetic scenes. We should add a "failure vs label" score on synthetic scenes to our checks.
- **Code submission (answers 10 and 11).** `translator.py` with `create_translator(device)` + a Dockerfile `FROM isu-challenge-base`, offline, 24 GB GPU. Generation time includes model loading, so a small student network is a plus.
- Answers 1, 2, 5 and 6 confirm what we do: the dark shirt, using labels and masks as input, fixed seeds and pixel-level tolerance.

**Track B**

- **Scored features are now 23 (answer 7).** Rear passengers' t-shirt colours, phone colour and three emotions are in. Driver gender, height, weight and head angles are out. `run_iut.py` and the README numbers must be re-scored on these 23. InternVL's gender answer no longer counts. The emotion answers matter more.
- **Ranking is by feature accuracy (answer 8)**, so per-feature accuracy is what we optimise, not exact match. Latency is reported, not ranked (for now).
- **Docker, offline, 24 GB, at most 2 GB of weights in the submission (answer 10).** InternVL3-2B (~4.5 GB) has to be downloaded at build time, not shipped.
- Fine-tuning on all 60 real photos is fine (answer 9), so `trackb_b13_ft60` is allowed.

## Same-day update: starter-kit PR 9 "Evaluation release" (2026-10-22, open, not merged yet)

Branch `release-fixes` of github.com/isu-challenge/Starterkit-ICSE-2027 adds `EVALUATION_GUIDE.md` and changes the
READMEs and `track_a_metrics.py`. The website already has the new leaderboard (empty for launch). Where it differs from
Lev's email, **the PR is the newer word**:

| | Before (Lev's email, commit 8252da4) | Now (PR 9) |
|---|---|---|
| Track A evaluation scenes | references 30-59 for realism, synthetic scenes for failure | **only the 30 withheld paired scenes 30-59**, for every metric |
| Track A failure | generated vs label, synthetic scenes | **generated vs real photo** (as in October), per scene; per-feature rate reported only |
| Scenes 30-59 | not for fitting | **not to be used in any way: training, validation, tuning, lookup.** Checked in the manual review |
| Realism ranking | mean relative improvement over the render | **every realism metric (SSIM, PSNR, VGG, FID, KID, IS ...) min-max normalised across teams**, then averaged |
| Generation time | whole run incl. model loading / scenes | whole generate step incl. **container start** and model loading / 30 scenes |
| Copy check | - | a generated image with SSIM >= 0.75 (grey, 240x135) against any real photo rejects the submission |
| Track B evaluation | withheld real + synthetic | 30 withheld real photos (30-59) + 500 withheld synthetic `eval_XXXXX`; only real 0-29 may be used |
| Limits | 24 GB GPU, 2 h | 3 evaluations per team and track per 24 h; leaderboard on an L4 24 GB; 14 GB RAM, 4 cores; read-only FS except /tmp (4 GB); 30-min build; 2,000 MB / 20,000 files; preflight on `sample_00000` |
| Final | - | same withheld data, industrial SUT, time on g6e.2xlarge; organisers say before the deadline which submission counts |

What it means for us:

- **Every number we have on scenes 30-59 must stop being used for decisions.** That includes the variant choice from
  the 16-judge study (all on the 60). It is re-derived from the per-scene results on 0-29 only. Our local copies of
  `real/sample_00030`-`00059` should be kept out of every script.
- **Our local check is now the organisers' own: translate scenes 0-29, score with `evaluator_cli.py --failure-model
  qwen`** (guide section 7). These are also our fit set, so they compare builds; they are not a held-out estimate.
- **Model loading is divided by only 30 scenes.** A 30 s load costs 1 s/scene, so the small student network matters
  even more, and any diffusion add-on has to pay for its load time.
- **Track B:** the fine-tune on all 60 real photos (`trackb_b13_ft60`) is not allowed any more; refit on 0-29.
