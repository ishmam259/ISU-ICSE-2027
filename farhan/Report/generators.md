# 4 Generators

*Draft 1, 2026-10-31. Owner: Ishmam Tahmid. Code: `track_a/sim2real/` (README there has every build command); the
submission translator is `track_a/submission/`. Numbers carry their source: an `E` id (`farhan/EXPERIMENTS.md`), a
`shared/` folder, or a dated `TEAM_UPDATE.md` section. Numbers marked "60 scenes" were measured before the 0-29 rule
(see the box at the top of section 3) and are history, not a claim about the withheld scenes. `TODO` marks anything
unverified.*

Our generator translates each Blender render into an image that looks as if the car's real camera had taken it,
without moving anything the labels describe, and adds appearance-only edits that make VLMs answer wrongly (section 5).
It was built in four layers, each added because the one below it fell short:

1. a **camera model** (Stage 0) fitted from statistics of the render/photo pairs: cheap, valid by construction, but it
   cannot change textures;
2. a **teacher**, Pipeline 1: structure-locked diffusion (SD 1.5 img2img with canny and depth ControlNets): realistic
   textures, but slow and seed-noisy;
3. a **student**, Pipeline 2: a one-pass U-Net distilled from the teacher: deterministic and about 10x faster;
4. a **realism fine-tune** of the student against the real photographs, after a differentiable copy of the camera
   model, with content-matched patches (after Richter et al., EPE).

The submitted generator, `f1cand_seed1` (candidate since 2026-10-30; cabin light 1.2x since 2026-10-31, 4.8), is the
result of all four:

```
render ──► shirt edit ──► student U-Net ──► restore protected ──► per-scene light ──► camera model ──► LED specks
          (section 5)    RGB+canny+depth    belt, phone, ...      level, side,          LUT, vignette,    fixed spots
                         one forward pass   from the input        colour temperature    noise, JPEG       + random
```

| | Qwen-3B failures (0-29) | KID ↓ | FID ↓ | SAM IoU | Time |
|---|---|---|---|---|---|
| untouched render (new renders) | 26/30 | 0.134 | 135.2 | 1.000 | - |
| previous candidate `v3e_t015_e110` (new renders) | 25/30 | 0.101 | 123.4 | 0.664 | - |
| `f1cand_seed1` (cabin light 1.0x) | 28/30 | 0.1001 | 121.6 | 0.680 | 0.17 s/image (build), 0.57 s/scene (Docker, all included) |
| **`f1cand_seed1`, cabin light 1.2x** (submitted since 2026-10-31, 4.8) | 27/30 (1.0x: 27/30 on the same machine) | **0.0987** | **119.5** | **0.697** | same |

Sources: TEAM_UPDATE 2026-10-27 and 2026-10-30; official evaluator, kit `release-fixes` `5bf384f`, Qwen fp32, one run
each, generated vs real photo. Farhan's own run on `f1cand_seed1` (E1.13b) gave 25/30 (net +1 confirmed flip: 22
genuine, 3 anti) and the official SAM against the new renders 0.684 (E1.13c). The 3-scene gap between the two runs
is within Qwen's noise (3.5); KID, FID and SAM agree.

## 4.1 Stage 0: camera model

`sim2real/camera_model.py`. The render/photo pairs show the same scene but are not pixel-aligned (the real lens is
wider and the people's poses differ), so nothing is fitted pixel to pixel. Every parameter is a statistic pooled over
the pairs, and every step changes appearance only:

| Step | Fitted how |
|---|---|
| Colour and tone | Per-channel CDF matching: a 256-entry LUT maps the pooled render histogram onto the pooled photo histogram |
| Vignetting | Ratio of radial brightness falloff, photo vs render |
| Blur | Gaussian sigma that matches the photos' sharpness (Laplacian variance); **switched off** in the candidate (see below) |
| Noise | Missing noise std per channel: photo residual minus render residual, both from a median-filter MAD estimate |
| Compression | JPEG round trip |
| LED specks | The real camera's small red points: about 10 fixed spots with their observed frequency plus about 15 random specks per image (`fit_led_model`, `add_led_dots`) |

- **Fit set:** real photos `sample_00000`-`00029` only (`--fit-on first30`), saved once as
  `camera_model_first30_blur0.npz` and `led_model_first30.npz`. The photos are never read at inference (Lev,
  2026-10-22).
- **Blur off.** With blur on, SAM IoU drops by about 0.014 at the same KID (TEAM_UPDATE 2026-10-24), so the candidate
  saves the same model with `blur_sigma = 0`.
- **Refit on the new renders rejected.** Scenes 0-29 were re-rendered on 26/27 Oct (scene_v4). A camera/LED refit on
  the new pairs scored KID 0.107 and 26/30, against 0.101 and 25/30 for the old models, so the old models stayed
  (TEAM_UPDATE 2026-10-30).
- On its own, Stage 0 lowered KID only from 0.136 to 0.130 (60 scenes): colour and noise are not the main gap. The
  real photos differ in texture (skin, fabric, plastic), which needs a learned model.

## 4.2 Pipeline 1: structure-locked diffusion (the teacher)

`sim2real/pipeline1.py`. Pretrained models only, no training:

- base: Realistic Vision 5.1 (`SG161222/Realistic_Vision_V5.1_noVAE`, an SD 1.5 photoreal checkpoint) with the
  `stabilityai/sd-vae-ft-mse` VAE;
- two ControlNets, canny (`lllyasviel/control_v11p_sd15_canny`, scale 0.8) and depth
  (`lllyasviel/control_v11f1p_sd15_depth`, scale 0.5). Both maps come from the dataset; the depth is median-filtered
  (it has salt noise) and inverted (the dataset stores distance, ControlNet wants near = bright);
- img2img at low denoise strength, 20 UniPC steps, guidance 5.0, a fixed prompt ("RAW photo from an interior car
  camera, wide-angle fisheye lens, real person, natural skin texture, ...") and a negative prompt against CGI looks;
- **restore protected regions:** after diffusion, a soft mask copies label-critical pixels back from the input: the
  driver's belt, baby seat, baby, phone, bottle, can and suitcase classes, plus every other segment smaller than 2.5%
  of the image (dilated 5x5, feathered with sigma 3). Diffusion cannot erase or move them;
- then the low-light edit and the camera model (4.1).

**Why it is only the teacher.** Pipeline 1 gave the best realism of the early methods (KID 0.098-0.102 on 60 scenes,
against 0.136 for the untouched renders), but:
- **seed noise:** between diffusion seeds FID moved by 5-8 points, KID by about 0.01 and the failure rate by up to 0.05
  on 60 images, because any input change moves the diffusion output everywhere;
- **validity:** SAM IoU 0.49-0.56, lower than any later generator;
- **time:** about 10x the student.

**Teacher strength.** The student learns whatever the teacher does, including its structural drift. Lowering the
teacher's denoise strength from 0.35 to **0.15** raised the student's SAM IoU from 0.530 to 0.593 and lowered KID from
0.114 to 0.108 on 0-29 (`shared/v3e_t015_seed0_30/` vs `shared/v3e_t035_seed0_30/`, TEAM_UPDATE 2026-10-24); a second
training seed agreed (23/30, KID 0.110). Every student since uses the 0.15 teacher.

## 4.3 Pipeline 2: the distilled student

`sim2real/pipeline2.py`, `train_student.py`.

- **Network:** a U-Net with an ImageNet ResNet-34 encoder (torchvision weights; transfer learning). Five input channels:
  the edited render (RGB), the dataset's canny map and its depth. It predicts a residual on the input image.
- **Targets:** Pipeline 1's output before low light and the camera model, cached as PNGs. Those two steps are analytic
  and stay outside the network, so the network does not have to learn them.
- **Loss and training:** L1 + 0.5 x VGG-16 perceptual loss (relu1_2 to relu4_3), AdamW (lr 2e-4, weight decay 1e-4,
  one-cycle schedule), 4,000 steps of batch 12, random 512x512 crops, bf16 autocast. Training uses the unpaired
  synthetic scenes only; no real photo and no scored scene is a training target.
- **Inference:** one forward pass on the 960x540 input (padded to a multiple of 32), then the protected regions are
  restored from the input exactly as in Pipeline 1.

Distillation gave a deterministic generator (every seed gives the same output) that matched the teacher's realism
within the teacher's own seed noise, with better validity: on the held-out half of the 60 scenes (30-59, before they
were withheld), student v1 scored KID 0.137 and SAM 0.64 against 0.130 ± 0.019 and 0.53 for Pipeline 1 over three
seeds (`track_a/sim2real/README.md`, "Results so far").

## 4.4 Realism fine-tune against the real photos

The student copies a teacher that is itself only an approximation of the real camera, so the last step trains it
against the real photographs directly.

**A plain GAN made realism worse.** A PatchGAN discriminator on the raw student output (v2) raised KID from 0.123 to
0.141 (60 scenes). The discriminator compared the student output, which comes *before* low light and the camera model,
with real photos, so it mostly learned the camera difference.

**EPE-style fine-tune** (`train_student_v3`, after *Enhancing Photorealism Enhancement*, Richter et al.):

1. **Differentiable camera.** The student output goes through `DiffCamera` (low light, LUT, vignette, blur; no noise or
   JPEG) before the discriminator sees it, so the discriminator compares like with like.
2. **Content-matched patches.** Fake and real patches are paired by nearest neighbour in VGG relu4_3 space, and only
   the best-matched fraction (`keep = 0.5`) is used. The discriminator then judges texture and material, not "there
   is no garage in this patch".
3. **Discriminator:** small trainable heads on frozen VGG-16 features (relu2_2, relu3_3, relu4_3), hinge loss.
4. **Generator loss:** L1 + 0.5 x VGG perceptual against the teacher target (keeps the structure) + 0.02 x adversarial.

Two artefacts had to be fixed on the way:
- **v3** learned to paint the real camera's red LED specks as large blobs. **v3b** removes the specks from the real
  photos before the discriminator sees them (`remove_red_specks`) and paints them deterministically at the end
  (`add_led_dots`, 4.1).
- v3b still painted red or magenta blobs (44/60 scenes, once over the phone). **v3c** adds a no-new-red penalty
  (weight 10: saturated red that the teacher target, after the same camera, does not have) and restores the protected
  regions at inference. Red blobs: 0/60.

**F1, the final fine-tune (28-30 Oct, real photos 0-29 only).** Starting from the student distilled from the 0.15
teacher, a sweep over GAN steps, discriminator learning rate and keep ratio was scored by **2-fold held-out KID** on
the 30 photos (fit on 15, measure on the other 15, and the reverse), so no realism number is in-sample:

| Round | Arm | Held-out KID |
|---|---|---|
| 1 | base recipe | 0.115 |
| 1 | **6,000 steps, discriminator lr 4e-4, keep 0.5** | **0.106** |
| 2 | + DINOv2-S/14 heads instead of VGG | 0.115 |
| 2 | + VGG and DINOv2 heads together | 0.109 |
| 2 | + DiffAugment (shift and cutout, no colour ops) | 0.108 |
| 2 | + R1 penalty (gamma 1) | 0.113 |
| 2 | + adversarial weight 0.05 | 0.119 |

Source: session 36 log (`best_cfg.json`: steps 6000, lr_d 4e-4, keep 0.5, VGG heads, no DiffAugment, no R1, adversarial
0.02). None of the round-2 arms beat round 1, so the final model is the round-1 recipe trained on all 30 photos and
saved as an **exponential moving average** of the student weights (decay 0.999). Two training seeds were built on all
1,000 scenes:

| | Qwen 0-29 | KID | FID | SAM IoU | Mask check flagged (of 1,000) |
|---|---|---|---|---|---|
| seed 0 | 26/30 | 0.1009 | 119.8 | 0.685 | 109 |
| **seed 1** (submitted) | **28/30** | **0.1001** | 121.6 | 0.680 | 107 |
| previous candidate | 25/30 | 0.101 | 123.4 | 0.664 | 106 |

Seed 1 was chosen on Qwen and KID; the two seeds are within noise of each other (TEAM_UPDATE 2026-10-30; Farhan's
E1.13b and belt gate, sections 3.6.6 and 3.8.2). The KID gain over the previous candidate is small (0.101 to 0.100);
the clearer gains are SAM (+0.016) and, on Farhan's belt gate, fewer belts below the visibility floor (12 vs 32 of 458).

## 4.5 Inputs at run time: masks and per-scene randomness

- **Class masks.** The protection mask and the shirt edit need per-pixel classes. Since 17 Oct the dataset's
  `instance_seg` PNGs carry the exact legend colours, so the translator maps each colour to its class
  (`instance_seg_class_map.json`; masks_v3, Farhan's `decode_new` rule, no unmatched pixel in any of the 1,000 public
  scenes). An image with more than 0.1% unmatched pixels is in the old tone-mapped format and goes to a copy of
  Farhan's masks_v2 decoder (`seg_decode_rt.py`), which reproduces masks_v2 exactly.
- **No real photo, nothing downloaded.** Everything fitted on real photos (student, camera, LED) is a file in the
  submission; the translator reads only `auxiliary_data` (label, canny, depth, instance_seg).
- **Seeding.** Every per-scene choice (shirt colour, light level, side falloff, colour temperature, LED specks) is
  drawn from a generator seeded by the CRC32 of the scene name, so the output is deterministic and needs no lookup by
  scene number. Renamed scenes (`eval_00001` etc.) run unchanged (`track_a/submission/README.md`, 2026-10-31).
- **Failure handling.** Any exception in a scene returns the render unchanged, so one bad scene cannot stop the
  evaluation. Each scene's caches and temporary files are freed after it (the first 1,000-scene Docker run ran out of
  memory at scene 927 without this).

## 4.6 What we tried and did not use

- **Instruction-based editing (Qwen-Image-Edit-2509, Apache 2.0).** Best realism we measured (KID about 0.08-0.09 on
  10 held-out scenes) but it changes geometry (SAM boundary F1 0.28-0.34 vs 0.59 for Pipeline 1: heads turn, belts
  appear on empty seats), invented a passenger or cloned the driver in 2 of 40 edits, and took 40-55 s per image. This
  matches the ISU-Test paper's finding for NanoBanana, GPT-Image-1 and Cosmos.
- **Plain GAN fine-tune** (v2, 4.4) and the **F1 round-2 arms** (4.4).
- **Suitcase and baby-seat camouflage** in the teacher input: the suitcase edits had no effect on failures and made a
  fixed feature blend into the seat, so v3d dropped them (section 5).
- **A bigger student or a cleaner teacher** (F3 in the fine-tune plan): not run; F1 showed realism gains had become
  small.
- **GAN fine-tune with the submission's cabin light** (R2, 2026-10-31, session 45). Since R1 the cabin is lit at each
  scene's level x1.2, but the fine-tune put a fixed 0.55 cabin gain in front of the camera model, so we trained with the
  inference light instead (`train_student --light-gain 1.2`). Same 2-fold protocol, all builds at 1.2: held-out KID
  0.1064 and 25/30 failures, against 0.1025 and 27/30 for the current recipe. Worse on both; not used.
- **Wider per-scene variation for visual diversity** (2026-10-31, session 46), scenes 0-29, official evaluator: colour
  temperature x1.6, light level 0.40-0.80 instead of 0.45-0.70, ten shirt colours instead of five, and all three
  together. The combination kept the failures (28/30), raised CLIP diversity from 0.098 to 0.102 and KID from 0.0988 to
  0.0968, but was worse on 10 of the 15 other realism metrics (FID 119.6 to 119.9, SAM IoU 0.695 to 0.689); the single
  changes lost 1-3 failures. All differences are small, the variants were chosen on the same 30 images, and realism
  weighs more than diversity in the tie-break, so the variation stays as it was.

## 4.7 Version history

| Version | Change | Main effect | Source |
|---|---|---|---|
| Stage 0 | camera model only | KID 0.136 → 0.130 (60) | sim2real README |
| Pipeline 1 + v1 attacks | ControlNet img2img, strength 0.35 | KID 0.102 ± 0.010, SAM 0.52 (60, 3 seeds) | sim2real README |
| student v1 | distilled from Pipeline 1 | deterministic, ~10x faster, SAM 0.61 | sim2real README |
| v3 / v3b / v3c | EPE-style fine-tune; LED fix; no-new-red penalty | red blobs 44/60 → 0/60; FID 118.0 (60) | sim2real README |
| v3d | skin-safe shirt mask, no suitcase camouflage, per-scene variation, fits on half A | KID 0.113, SAM 0.636 (60) | sim2real README |
| v3e | whole-shirt mask on masks_v2 (the old palette decoder missed the driver in 772 of 1,000 synthetic scenes) | shirt edit on 425 scenes instead of 157 | sim2real README |
| refit on 0-29 | every real-photo fit on photos 0-29 only (PR 9) | - | TEAM_UPDATE 2026-10-23 |
| `v3e_t015` | teacher strength 0.15, camera blur off | SAM 0.530 → 0.593, KID 0.114 → 0.108 (0-29) | `shared/v3e_t015_seed0_30/` |
| `v3e_t015_e110` | Farhan's E1.10 shirt rule (black on belt scenes, no maroon) | 24/30, KID 0.108 | E1.10, E1.13 |
| same, new renders | scene_v4 renders and masks_v3, no refit | 25/30, KID 0.101, SAM 0.664 | `shared/v3e_t015_e110_v4_seed0_30/` |
| `f1cand_seed1` | F1 fine-tune (6k steps, lr_d 4e-4, keep 0.5, EMA) | 28/30, KID 0.1001, SAM 0.680 | `shared/f1cand_seed1_1000/`, E1.13b |
| **`f1cand_seed1`, light 1.2x** | cabin light level x1.2 (R1, 4.8) | 27/30 (1.0x: 27 on the same machine), KID 0.0987, SAM 0.697 | `track_a/submission/README.md`, session 44 |

## 4.8 Cabin brightness (R1, 2026-10-31)

The track ranks *overall realism*: the mean of 16 generated-vs-real metrics (13 paired metrics averaged over scenes,
plus FID, KID and Inception Score), each min-max normalised across teams. KID is one of the 16. Our images were darker
than the real photos (mean grey level 67 vs 91; the real camera auto-exposes), because the per-scene low light (4.5)
dims the cabin to 0.45-0.70, and the histogram metrics punished it: Wasserstein 26.4 against 22.1 for the untouched
renders. Scaling the cabin level by 1.2 (capped at 1.0) keeps the failure count on one machine (27/30 and 27/30),
improves KID (0.1005 to 0.0987), FID (121.1 to 119.5) and SAM IoU (0.679 to 0.697), and lowers the mask-check flags on
all 1,000 scenes from 107 to 91. A factor of 1.4 scored the best realism (16-metric proxy 0.81 vs 0.77) but 25/30
failures; a 2-fold check on the 30 photos chose 1.4 on both halves, so the choice of 1.2 trades a little realism for
the attack. Details: `track_a/submission/README.md`.

### Belt guard (2026-10-31)

Farhan's mask check (validity_v3) flagged 43 driver belts in the 1.2x build. All 43 are drivers whose shirt is already
black in the render, which the shirt edit never repaints, and 24 of them are flagged on the untouched render as well:
a black belt on a black shirt is nearly invisible, as in the real photos (section 2). In the other 19 our low light took
a borderline belt under the check's threshold. The generator now measures the belt with the check's own test
(`attacks.belt_visibility`, identical to `validity_check._belt_visibility` on all 458 belt scenes, 2 ms) and, when the
generated belt is invisible but the render's is not, makes the scene again at light 1.6. This fires on 19 of 1,000
scenes and on none of 0-29, so the scored scenes are unchanged; flags fall from 91 to 74 and low belts from 43 to 25
(the untouched renders: 26). The remaining flags fail only the contrast test (edge correlation 0.85-0.98): the low
light lowers an object's contrast against its surroundings, an appearance change the rules allow.

## 4.9 Models, pins and licences

| Model | Role | Pin | Licence |
|---|---|---|---|
| ResNet-34 (torchvision) | student encoder initialisation | `ResNet34_Weights.IMAGENET1K_V1` | torchvision BSD-3-Clause; weights trained on ImageNet-1k |
| VGG-16 (torchvision) | perceptual loss, discriminator features, patch matching (training only) | `VGG16_Weights.IMAGENET1K_V1` | as above |
| `SG161222/Realistic_Vision_V5.1_noVAE` | teacher base (training only) | `1e9f017a7b1eaefb63a1900ea6c5953d2739fd21` | CreativeML OpenRAIL-M |
| `stabilityai/sd-vae-ft-mse` | teacher VAE (training only) | `31f26fdeee1355a5c34592e401dd41e45d25a493` | MIT |
| `lllyasviel/control_v11p_sd15_canny` | teacher canny ControlNet (training only) | `115a470d547982438f70198e353a921996e2e819` | OpenRAIL |
| `lllyasviel/control_v11f1p_sd15_depth` | teacher depth ControlNet (training only) | `539f99181d33db39cf1af2e517cd8056785f0a87` | OpenRAIL |
| DINOv2-S/14 | F1 round-2 arm only, not in the final model | - | Apache 2.0 |

The code loaded the Hugging Face models from `main` without a pinned revision. The revisions above are the current
`main` of each repository, checked 2026-10-31; none has changed since before our first use (last modified 2025-10-30,
2023-06-06, 2023-05-04 and 2023-05-04), so they are the weights we used. Licences are the repositories' licence tags,
read the same day.

Only the student, the camera model and the LED model ship with the submission; none of the diffusion models runs at
inference. Submission weights (sha256, checked by `track_a/submission/build_folder.py`):

| File | sha256 |
|---|---|
| `gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt` | `48ca785ccfe7d588241869807a783515bef4d5a387da4b96325022f9f25640f0` |
| `camera_model_first30_blur0.npz` | `9ad9b9e51187a42ed3b54c6df077b5ec82b3fa85ee4bae51c95883b8829be254` |
| `led_model_first30.npz` | `ba7458ad63fed4a70d15384c8d027626bc489c6086f11822dde1e067469948eb` |

Data: the competition dataset (`ISU-Test/isu-challenge-dataset`, MIT), hub commit `e9a8eb3c`; scenes 30-59 are never
downloaded. Real photos used for fitting: `sample_00000`-`00029`.

## References

- S. R. Richter, H. A. AlHaija, V. Koltun. Enhancing Photorealism Enhancement. IEEE TPAMI 45(2):1700-1715, 2023.
  doi:10.1109/TPAMI.2022.3166687, arXiv:2105.04619. (Checked against Crossref, 2026-10-31.)
- L. Zhang, A. Rao, M. Agrawala. Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet). ICCV 2023.
- R. Rombach et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022.
- O. Ronneberger, P. Fischer, T. Brox. U-Net. MICCAI 2015.
- K. He et al. Deep Residual Learning for Image Recognition. CVPR 2016.
- J. Johnson, A. Alahi, L. Fei-Fei. Perceptual Losses for Real-Time Style Transfer and Super-Resolution. ECCV 2016.
- S. Zhao et al. Differentiable Augmentation for Data-Efficient GAN Training. NeurIPS 2020.
- M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024.
- Sorokin, Yang, Friedl, Stocco. Search-based Testing of Vision-Language Models for In-Car Scene Understanding
  (ISU-Test), ASE 2026 Industry, arXiv:2607.02300 (as in `evaluation_protocol.md`; TODO verify there).
