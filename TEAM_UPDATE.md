# Team update: Ishmam (updated 2026-10-13)

## Heads-up for Farhan

Everything new since the starter kit, in one place:

1. **Track B evaluator fix** (`ede25eb`). The real images on HF are named `real/sample_XXXXX_real.jpg`, but both Track B loaders looked for `sample_XXXXX.jpg` and found **no real images**. `track_b/evaluator_cli.py` and `track_b/track_b_evaluator.py` (which the notebooks use) now accept the `_real` suffix and look in `data/real/`.
2. **Track B baseline Kaggle kernel** (`kernels/track_b_baseline/`, `9a9d1fd`). It runs the stock Qwen2.5-VL-3B evaluator on the 60 paired scenes, real and synthetic. It was pushed from Sakib's Kaggle account (mine was out of GPU quota). **The results haven't been checked yet.**
3. **Track A translator: new package `track_a/sim2real/`.** Read `track_a/sim2real/README.md` first. It covers Stage 0 (a camera model fitted on the 60 pairs), Pipeline 1 (ControlNet img2img locked to the dataset's canny and depth maps), failure-inducing attacks, and a submission builder.
4. **Track A local results**, from the official evaluator on the 60 paired scenes with Qwen as the failure model:

   | Method | Seeds | Failure | KID ↓ | FID ↓ | SAM IoU |
   |---|---|---|---|---|---|
   | raw synthetic | – | 0.817 | 0.136 | 133.2 | 1.00 |
   | Stage 0 | 1 | 0.733 | 0.130 | 131.9 | 0.71 |
   | Pipeline 1, no attacks | 1 | 0.700 | 0.098 | 117.4 | 0.56 |
   | **Pipeline 1 + v1 attacks** | 3 | **0.794 ± 0.025** | **0.102 ± 0.010** | **120.0 ± 5.6** | 0.52 ± 0.02 |
   | Pipeline 1 + v3 attacks | 3 | 0.778 ± 0.010 | 0.112 ± 0.009 | 123.4 ± 7.8 | 0.49 ± 0.02 |
   | Pipeline 1 + v3, strength 0.25 | 3 | 0.761 ± 0.051 | 0.122 ± 0.007 | 123.5 ± 5.1 | 0.56 ± 0.01 |

   | **Pipeline 2 student v1** | det. | 0.800 | 0.123 | 125.8 | **0.61** |

   v1 = dark shirt + suitcase camo + low light; v3 = low light + dark shirt + baby-seat camo. "det." means deterministic (all seeds identical). Pipeline 1 + v1 at strength 0.35 improves FID over raw synthetic by about 13 on average; the ISU-Test paper's style-transfer baseline managed 7.6. An earlier version of this file gave a single lucky seed (FID 113.8, KID 0.093); the 3-seed means above replace it.

5. **NEW: Pipeline 2, a distilled one-step student** (`track_a/sim2real/pipeline2.py`, `train_student.py`). It's a U-Net with an ImageNet ResNet-34 encoder (RGB + canny + depth in), trained with L1 + VGG losses to copy Pipeline 1's outputs. It trains on the ~1,000 unpaired scenes only; the 60 paired scenes stay held out.
   - **About 10× faster than Pipeline 1, and deterministic.** The network itself is a few milliseconds; the rest is pre- and post-processing.
   - **On scenes 30–59** (unseen by every model), it matches Pipeline 1's realism within seed noise (KID 0.137 vs 0.130 ± 0.019) and is **better on SAM validity (0.64 vs 0.53) and failure rate (0.77 vs 0.71)**. (Superseded by v3c, see point 9.)
   - A GAN fine-tune against real photos (student v2) made realism *worse*. It's kept in the code for reproducibility but not used.
   - The trained checkpoint (about 100 MB) isn't in git; ask me for it.
6. **NEW: image-editing models tested and rejected.** Qwen-Image-Edit-2509 gave the most realistic images and faces, but it **moves geometry** (SAM boundary F1 0.28–0.34 vs 0.59) and **sometimes invents people** (2 of 40 edits added a passenger or cloned the driver). That's the same problem the ISU-Test paper reported for NanoBanana and GPT-Image. Details are in the sim2real README.
8. **NEW: student v3/v3b (EPE-style GAN), `train_student_v3` in `pipeline2.py`.** v2's plain GAN failed because its discriminator compared the student output *before* the camera model with real photos. v3 adds a **differentiable camera model**, a **VGG-feature discriminator** and **content-matched patches** (after Richter et al., *Enhancing Photorealism Enhancement*).
   - On held-out scenes 30–59, v3b has the **best FID of any method** (135.5; Pipeline 1 averages 138 ± 8), **failure rate 0.83** (the highest) and validity as good as student v1 (SAM 0.63).
   - v3 learned to paint the real camera's red LED specks as big blobs. v3b removes them from the real photos and paints realistic specks in the camera model instead (`camera_model.add_led_dots`).
   - v3b still painted red blobs, in 44/60 scenes by our counter (`camera_model.red_blob_pixels`), once over the phone.
9. **NEW: student v3c is now the MAIN CANDIDATE.** It's v3b plus a **no-new-red penalty** in training, and **protected-region compositing** in Pipeline 2 (phone, belt and small objects copied back from the input, as Pipeline 1 does).
   - **Red blobs: 0/60** (v3b had 44/60). v3/v3b's higher failure rates were partly caused by their own blobs.
   - **Scenes 30–59 (unseen):** failure 0.77, KID 0.130, **FID 135.1**, **SAM 0.65 / boundary F1 0.73**. That's the best validity of any method, and realism at or above Pipeline 1's (KID 0.130 ± 0.019, FID 138 ± 8).
   - **All 60 scenes:** FID 118.0 vs Pipeline 1's 120.0.
   - About 0.2 s/scene end to end, and deterministic.
   - **How to build it:** see "Current main candidate" in `track_a/sim2real/README.md`. Use `train_student --v3c-from student_v1.pt`, then `make_submission --method pipeline2 --v3c`. The checkpoint isn't in git; ask me for it.
7. **Faster class masks.** `segmentation.class_map` now classifies each unique colour once and caches the result. That's about 8× faster with identical output.

## Rules and facts from the organizers (Lev)

- **Submission** is by email for now. Kaggle submission and a live leaderboard are coming: https://www.kaggle.com/competitions/isu-challenge. **Deadline: 27 Nov 2026.**
- **Real images:** only `sample_00000`–`00059` have real counterparts. That means **the Track A failure rate is computed on those 60 scenes only**.
- **Track A, the 20 fixed features** (Lev's email to Abdullah): driver_phone, driver/codriver/rear safety belts, occupancy of every seat, head angles, phone/bottle/can on the codriver seat, suitcase and its location/pose, baby_seat and its orientation, baby. **Everything else may change**: clothing type and colour, emotion, gender, lighting, environment. This matches `public_features()` in `track_a/track_a_metrics.py`.
- **How Track A failures are scored:** Qwen's answers on the **generated** image are compared with its answers on the **real** image, not with the labels. So the more realistic the translation, the lower the failure rate. The attacks are there to push it back up.

## Things worth knowing

- **Segmentation palettes.** `instance_seg` PNGs use **two different palettes**, and neither matches `instance_seg_legend.json`. The correct colours are in `sim2real/segmentation.py`.
- **Timing file location.** The evaluator reads `generation_times.json` from the submission **root**, not from `generated/` as the README says.
- **Evaluator environment.** The evaluator needs `transformers<5` and `huggingface_hub<1.0`. Newer `diffusers` needs a newer hub, so keep two environments.
- **Noise.** With only 60 real images, results swing a lot between diffusion seeds: FID by 5–8 points, KID by about 0.01, failure rate by up to 0.05. Compare methods on 3 or more seeds, and trust KID, VGG distance and SAM IoU more than a single FID number. VGG distance is the most stable metric (spread about 0.01).
- **SAM validity.** Even colour-only changes drop SAM IoU to about 0.7, and the evaluator has no threshold. I've drafted a question to Lev asking how validity is used in the final ranking.

## Next

1. Confirm v3c with 3 seeds of the camera noise/LED painting, and get Lev's answer on how SAM validity is used.
2. Generate all ~1,060 scenes for the actual submission.
3. Optional: Pipeline 1 on a stronger base model (Qwen-Image + structure ControlNet) for more realism without geometry drift.
