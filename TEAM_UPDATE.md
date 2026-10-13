# Team update: Ishmam (2026-10-13)

## Heads-up for Farhan

Everything new since the starter kit, in one place:

1. **Track B evaluator fix** (`ede25eb`). The real images on HF are named `real/sample_XXXXX_real.jpg`, but both Track B loaders looked for `sample_XXXXX.jpg` and found **no real images**. `track_b/evaluator_cli.py` and `track_b/track_b_evaluator.py` (which the notebooks use) now accept the `_real` suffix and look in `data/real/`.
2. **Track B baseline Kaggle kernel** (`kernels/track_b_baseline/`, `9a9d1fd`). It runs the stock Qwen2.5-VL-3B evaluator on the 60 paired scenes, real and synthetic. It was pushed from Sakib's Kaggle account (mine was out of GPU quota). **The results haven't been checked yet.**
3. **Track A translator: new package `track_a/sim2real/`.** Read `track_a/sim2real/README.md` first. It covers Stage 0 (a camera model fitted on the 60 pairs), Pipeline 1 (ControlNet img2img locked to the dataset's canny and depth maps), failure-inducing attacks, and a submission builder.
4. **Track A local results**, from the official evaluator on the 60 paired scenes with Qwen as the failure model:

   | Method | Failure | KID ↓ | FID ↓ | SAM IoU |
   |---|---|---|---|---|
   | raw synthetic | 0.817 | 0.136 | 133.2 | 1.00 |
   | Stage 0 | 0.733 | 0.130 | 131.9 | 0.71 |
   | Pipeline 1 | 0.700 | 0.098 | 117.4 | 0.56 |
   | **Pipeline 1 + v1 attacks** | **0.817** | **0.093** | **113.8** | 0.53 |

   For reference, the organizers' own style-transfer baseline in the ISU-Test paper improved FID by 7.6. Ours improves it by 19.4.

## Rules and facts from the organizers (Lev)

- **Submission** is by email for now. Kaggle submission and a live leaderboard are coming: https://www.kaggle.com/competitions/isu-challenge. **Deadline: 27 Nov 2026.**
- **Real images:** only `sample_00000`–`00059` have real counterparts. That means **the Track A failure rate is computed on those 60 scenes only**.
- **Track A, the 20 fixed features** (Lev's email to Abdullah): driver_phone, driver/codriver/rear safety belts, occupancy of every seat, head angles, phone/bottle/can on the codriver seat, suitcase and its location/pose, baby_seat and its orientation, baby. **Everything else may change**: clothing type and colour, emotion, gender, lighting, environment. This matches `public_features()` in `track_a/track_a_metrics.py`.
- **How Track A failures are scored:** Qwen's answers on the **generated** image are compared with its answers on the **real** image, not with the labels. So the more realistic the translation, the lower the failure rate. The attacks are there to push it back up.

## Things worth knowing

- **Segmentation palettes.** `instance_seg` PNGs use **two different palettes**, and neither matches `instance_seg_legend.json`. The correct colours are in `sim2real/segmentation.py`.
- **Timing file location.** The evaluator reads `generation_times.json` from the submission **root**, not from `generated/` as the README says.
- **Evaluator environment.** The evaluator needs `transformers<5` and `huggingface_hub<1.0`. Newer `diffusers` needs a newer hub, so keep two environments.
- **Noise.** Single-seed failure-rate differences under about 0.08 are noise. Multi-seed runs of the best attack sets (v1 vs v3) are in progress.
- **SAM validity.** Even colour-only changes drop SAM IoU to about 0.7, and the evaluator has no threshold. I've drafted a question to Lev asking how validity is used in the final ranking.

## Next

1. Finish the multi-seed comparison: v1 vs v3 (v3 = low light + dark shirt + baby-seat camouflage), strength 0.35 vs 0.25.
2. Pipeline 2: distil Pipeline 1 into a fast one-step student (pix2pix-turbo / CycleGAN-turbo style) to win on efficiency.
3. Generate all ~1,060 scenes for the actual submission.
