# sim2real: Track A translator (team IUT_event_horizon)

Translates the synthetic in-car scenes so they look like the real camera, while keeping geometry
fixed so the labels stay valid. It also applies appearance-only edits that make the VLM fail.

## Pipelines

**Pipeline 1** uses pretrained models only, with no training:

```
synthetic ─► input attacks ─► ControlNet img2img ─► restore protected ─► output attacks ─► camera model ─► generated
             (shirt, seats)   canny + depth maps    belts, objects        (low light)       Stage 0
```

**Pipeline 2** is a one-step student distilled from Pipeline 1, using transfer learning:

```
synthetic ─► input attacks ─► STUDENT U-Net (RGB + canny + depth) ─► low light ─► camera model ─► generated
             (shirt, suitcase)  ResNet-34 ImageNet encoder, 1 pass
```

The student is trained with L1 + VGG losses against Pipeline 1 outputs, on the ~1,000 unpaired
scenes only. It is about 10× faster than Pipeline 1 and deterministic. Since 2026-10-22 every real-photo fit (the
student's GAN fine-tune, the camera model, the LED model) uses only real photos `sample_00000`-`00029`. Scenes
30-59 are withheld for the final evaluation and never read.

| Module | What it does |
|---|---|
| `camera_model.py` | **Stage 0.** Colour/tone CDF matching, vignetting, blur, sensor noise and JPEG, all fitted from statistics pooled over the synthetic/real pairs (`--fit-on first30`: pairs 0-29 only; the older builds below used half A or all 60). The pairs are not pixel-aligned, so nothing is fitted pixel to pixel. |
| `pipeline1.py` | **Pipeline 1.** Realistic Vision 5.1 (SD 1.5) img2img with two ControlNets (canny and depth, taken from the dataset) at low denoise strength. Label-critical regions are copied back from the synthetic input afterwards. |
| `pipeline2.py` | **Pipeline 2.** Student U-Net, VGG perceptual loss, teacher-target generation, distillation training, inference. Also keeps the adversarial fine-tune (`train_student_gan`), which did not help. |
| `train_student.py` | Generates teacher targets (cached), then trains the student. |
| `segmentation.py` | Class masks from `instance_seg` (classified per unique colour and cached), ControlNet control maps, and the protection mask. |
| `attacks.py` | Appearance-only failure edits: `dark_shirt` (skin-safe), `suitcase_camo`, `suitcase_blend`, `babyseat_camo`, `low_light`, plus v3d's per-scene variation (`scene_variation`, `varied_light`). |
| `make_submission.py` | Builds an official-layout submission folder (`--method v3e --shirt-e110` is the current candidate). |

## Usage

From the `track_a` directory, with `pip install -r sim2real/requirements.txt`:

```bash
python -m sim2real.make_submission --data-dir ../data --download
python -m sim2real.make_submission --data-dir ../data --method stage0
python -m sim2real.make_submission --data-dir ../data --method pipeline1 --attacks v1 --name p1_v1
python evaluator_cli.py evaluate --submission-path submissions/p1_v1 --failure-model qwen --device cuda

# Pipeline 2: download all control maps, then distil and use the student
python -m sim2real.make_submission --data-dir ../data --download --scenes all
python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_v1 --out student_v1.pt
python -m sim2real.make_submission --data-dir ../data --method pipeline2 --student student_v1.pt --name p2_v1
```

`--attacks` takes a named set (`none`, `v1`, `v2`, `v3`) or a comma-separated list.
Pipeline 2 has the v1 attacks built in. Pipeline 1 and student training need a CUDA GPU.
The trained checkpoint is not in git (about 100 MB); ask Ishmam for it.

## Current candidate: f1cand_seed1 with cabin light 1.2x (2026-10-31)

The F1 student (`gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt`) with `--light-gain 1.2` (R1); the rest as below. Results and
the reason (overall realism is the mean of 16 metrics; our images were darker than the real photos) are in
`track_a/submission/README.md`.

```bash
python -m sim2real.make_submission --data-dir ../data --method v3e --student gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt     --scenes all --fit-on first30 --camera-model camera_model_first30_blur0.npz --led-model led_model_first30.npz     --masks-v2 <masks_v3> --shirt-e110 --light-gain 1.2 --name f1cand_seed1_light12
```

## Earlier candidate: v3e_t015_e110 (2026-10-25)

v3e with the student distilled from a teacher at strength **0.15**, camera blur off, and Farhan's E1.10 shirt rule
(black shirt on driver-belt scenes, maroon replaced). Everything real-photo-based is fitted on real photos 0-29 only.

```bash
# from track_a/; the student, camera and LED files are not in git (ask Ishmam)
python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_s15 --teacher-strength 0.15 \
    --camera-model camera_model_first30.npz --masks-v2 <masks_v2> --out student_v1_s15.pt
python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_s15 --camera-model camera_model_first30.npz \
    --masks-v2 <masks_v2> --v3c-from student_v1_s15.pt --out student_v3d_s15.pt
python -m sim2real.make_submission --data-dir ../data --method v3e --student student_v3d_s15.pt --scenes paired \
    --fit-on first30 --camera-model camera_model_first30_blur0.npz --led-model led_model_first30.npz \
    --masks-v2 <masks_v2> --shirt-e110 --name t015_seed0_e110
```

Official evaluator (starter kit `release-fixes` `5bf384f`, Qwen2.5-VL-3B, scenes 0-29, generated vs real photo):

| Build | Failure | KID ↓ | FID ↓ | SAM IoU / F1 | CLIP div. |
|---|---|---|---|---|---|
| **v3e_t015_e110, seed 0** (`shared/v3e_t015_e110_seed0_30/`) | **24/30** | **0.108** | 128.6 | **0.597** / 0.724 | 0.096 |
| v3e_t015_e110, seed 1 | 23/30 | 0.110 | 124.7 | 0.604 / 0.741 | 0.102 |
| v3e_t015 (v3e shirts), seed 0 | 24/30 | 0.108 | 127.8 | 0.593 / 0.724 | 0.098 |
| teacher 0.35 refit, blur on | 27/30 | 0.114 | 133.8 | 0.530 / 0.651 | 0.097 |

The submission translator (Docker, `create_translator`) is in `track_a/submission/`. It runs this generator from
`auxiliary_data` (label, canny, depth, instance_seg) without reading real photos. The class masks are decoded at
run time by a copy of Farhan's masks_v2 decoder, identical to masks_v2 on scenes 0-29.

## Results so far (history; the numbers below use the 60 paired scenes, before the 0-29 rule)

These come from the official evaluator on the 60 paired scenes, with Qwen2.5-VL-3B as the failure model. KID and FID compare against the real images; SAM IoU is the class-agnostic structural validity between synthetic and generated images.

| Method | Seeds | Failure rate | KID ↓ | FID ↓ | SAM IoU |
|---|---|---|---|---|---|
| identity (raw synthetic) | – | 0.817 | 0.136 | 133.2 | 1.00 |
| Stage 0 (camera model) | 1 | 0.733 | 0.130 | 131.9 | 0.71 |
| Pipeline 1, no attacks | 1 | 0.700 | 0.098 | 117.4 | 0.56 |
| **Pipeline 1 + v1 attacks** | 3 | **0.794 ± 0.025** | **0.102 ± 0.010** | **120.0 ± 5.6** | 0.52 ± 0.02 |
| Pipeline 1 + v3 attacks | 3 | 0.778 ± 0.010 | 0.112 ± 0.009 | 123.4 ± 7.8 | 0.49 ± 0.02 |
| Pipeline 1 + v3, strength 0.25 | 3 | 0.761 ± 0.051 | 0.122 ± 0.007 | 123.5 ± 5.1 | 0.56 ± 0.01 |
| Pipeline 1 + v2, strength 0.20 | 1 | 0.817 | 0.122 | 121.4 | 0.60 |
| **Pipeline 2 student v1** | det. | 0.800 | 0.123 | 125.8 | **0.61** |
| Pipeline 2 student v2 (+ GAN) | det. | 0.733 | 0.141 | 136.6 | 0.60 |

Multi-seed rows give mean ± standard deviation over seeds 0–2. "det." means deterministic: every seed gives identical output.

**Honest held-out check.** The GAN discriminator saw real photos 0–29, so methods were also compared on scenes 30–59, which no model was trained or tuned on:

| Method (scenes 30–59) | Failure rate | KID ↓ | FID ↓ | SAM IoU |
|---|---|---|---|---|
| Pipeline 1 + v1 (3 seeds) | 0.711 ± 0.019 | 0.130 ± 0.019 | 138.3 ± 8.2 | 0.53 |
| **Pipeline 2 student v1** | 0.767 | 0.137 | 141.6 | **0.64** |
| Pipeline 2 student v2 (+ plain GAN) | 0.767 | 0.154 | 153.0 | 0.63 |
| Pipeline 2 student v3 (+ EPE-style GAN) | **0.833** | **0.120** | 140.2 | 0.60 |
| Pipeline 2 student v3b (v3, LED specks removed from real photos + painted) | **0.833** | 0.126 | 135.5 | 0.63 |
| **Pipeline 2 student v3c** (v3b + no-new-red penalty + protected regions) | 0.767 | 0.130 | **135.1** | **0.65** |

**Candidates before v3c** (the main candidate is now v3c, see below):
- **Pipeline 2 student v1:** on unseen scenes its realism is within the teacher's seed noise. It has better validity and failure rate, it is deterministic and about 10× faster.
- **Pipeline 1 + v1 at strength 0.35** is the realism-first alternative.
- The plain GAN fine-tune (student v2) made realism worse. Its discriminator compared the raw student output, which comes before low light and the camera model, with real photos, so it learned the camera difference.
- **Student v3/v3b** (`train_student_v3`) follow *Enhancing Photorealism Enhancement* (Richter et al.). The output goes through a **differentiable low light + camera model** (`DiffCamera`) before a **VGG-feature discriminator**, and synthetic and real patches are **matched by content** in VGG space.
  - v3 improved KID but learned to paint the real camera's **red LED specks** as large blobs.
  - v3b removes the specks from real photos before the discriminator and paints them deterministically (`camera_model.add_led_dots`, fitted with `fit_led_model`: about 10 fixed spots plus about 15 random specks per image). v3b has the best held-out FID and keeps student-v1 validity.
  - v3b still painted red or magenta blobs (in 44/60 scenes by `camera_model.red_blob_pixels`; once over the phone).
  - **v3c** (the `train_student_v3` defaults) adds a **no-new-red penalty** (saturated red the teacher target doesn't have) and, at inference, `pipeline2(..., protect=True, led=...)` copies the phone, belt and small objects back from the input. **Red blobs: 0/60.** v3/v3b's higher failure rates were partly caused by their own blobs.
  - On all 60 scenes v3c has FID 118.0 (Pipeline 1 averages 120.0), KID 0.112, SAM 0.63 / boundary F1 0.74, failure 0.82, about 0.2 s/scene end to end.

**Superseded by v3d (below).** v3c is rebuilt with `--fit-on first30`, the old teacher attacks (`dark_shirt` + `suitcase_camo`) and `make_submission --method pipeline2 --v3c`.

## Earlier candidate: v3d (2026-10-14, superseded)

v3d is v3c with four changes, made after Farhan's mask check flagged v3c:

1. **Skin-safe shirt mask** (`attacks.attack_dark_shirt`). The old mask painted the driver's brightly lit far arm and left a white outline along the belt. Skin is warm (R > B) and the white shirt is neutral, so warm pixels are excluded. A belt-edge pass removes the outline. Drivers already in dark shirts are left alone.
2. **No suitcase camouflage, and the suitcase is protected.** `suitcase` is a fixed feature, and the camouflage made it blend into the seat without adding failures.
3. **Per-scene variation** (`attacks.scene_variation`, `varied_light`), seeded by the scene name:
   - shirt colour, one of 6 dark colours;
   - cabin light level 0.45–0.70;
   - a left/right falloff of ±30%;
   - colour temperature ±6%.
4. **Fit on half A only.** The camera model, LED model and discriminator use `data.HALF_A` (Farhan's `splits_v1`), so half B is an honest test set.

```bash
python -m sim2real.make_submission --data-dir ../data --download --scenes all
python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_v3d --out student_v1_v3d.pt
python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_v3d --v3c-from student_v1_v3d.pt --out student_v3d.pt
python -m sim2real.make_submission --data-dir ../data --method v3d --student student_v3d.pt --name v3d_div
```

Run with the v3d checkpoint, `make_submission --method v3d` reproduces our 60 scored images **pixel-identically** (checked 2026-10-14).

Official evaluator, Qwen2.5-VL-3B (kit default dtype), all 1,060 labels:

| | Failure, all 60 | Failure, half B | KID ↓ (60) | FID ↓ (60) | KID ↓ (B) | SAM IoU / F1 (60) | CLIP div. (60) |
|---|---|---|---|---|---|---|---|
| untouched renders | 0.867 | 0.933 | 0.137 | 133.2 | 0.130 | 1 / 1 | 0.080 |
| v3c, camera fitted on all 60 | 0.933 | – | 0.116 | 120.0 | – | 0.613 / 0.754 | 0.093 |
| v3c fitted on half A, with variation | 0.867 | 0.900 | 0.114 | 119.9 | 0.112 | 0.608 / 0.725 | 0.106 |
| **v3d** (with variation) | 0.833 | 0.900 | **0.113** | **119.2** | **0.108** | **0.636 / 0.755** | 0.100 |

v3d is our most valid and most realistic generator. It does **not** add Qwen-3B failures over the untouched renders (a 2-scene difference is within Qwen's noise). Farhan's Qwen-7B check also found that v3c's extra failures don't transfer to a stronger VLM. The next step is attacks that transfer.

Findings from the ablation:
- **`low_light` drives realism.** The real cabin is darker than the renders. VGG distance is about 0.52 with it and about 0.65 without, consistently across seeds.
- **`babyseat_camo` drives failures.** Baby-seat feature failures went from 26 to 35 of 45 scenes.
- **The suitcase attacks have no effect.**
- **`dark_shirt` is within noise.**
- **Single seeds are noisy on 60 images.** FID moves by 5–8 points, KID by about 0.01 and failure rate by up to 0.05 between diffusion seeds. Any input change shifts the diffusion output everywhere. Compare methods on 3 or more seeds, and trust KID, VGG distance and SAM IoU over a single FID number.

## v3e: whole-shirt mask on Farhan's masks (2026-10-15)

v3e is v3d with two changes. The student, camera, LED model, lighting and seeds are unchanged.

- **Class masks from `farhan/Scripts/seg_decode.py` (masks_v2), via `segmentation.use_masks_v2()`.** The palette decoder above only fits the 60 paired scenes. On the 1,000 synthetic scenes it finds no driver in 772. So in every earlier full 1,060 build, those scenes got no shirt attack and a protection mask built from the wrong classes.
- **`attacks.attack_dark_shirt_v3e`: the shirt as one region.**
  - It seeds on the bright neutral torso, then grows by chroma (Lab a*, b*) towards the seed's colour and away from the face's skin colour.
  - It keeps whole sleeves, caps at the neck and the waist, and never touches the belt.
  - It reads `driver_tshirt_color` from the label: BLACK is never painted, and for WHITE a smaller seed is enough. That fixes 00031 and 00048, two belt scenes that v3d left white.
  - With masks_v2 it paints 425 of the 1,060 scenes; v3d painted 157.

```bash
python -m sim2real.make_submission --data-dir ../data --method v3e --student student_v3d.pt --masks-v2 "../farhan/Processed Dataset/masks_v2" --name v3e_div
```

Results on the 60 scored scenes, same machine, with v3d_div rebuilt alongside as the reference:

| | Official Qwen-3B | Qwen-7B (full precision) | KID | FID | SAM IoU / F1 | Belt flips 3B / 7B |
|---|---|---|---|---|---|---|
| v3e_div | 0.867 (52) | 31 | 0.114 | 119.7 | 0.632 / 0.754 | 9 / 6 |
| v3d_div | 0.933 (56) | 30 | 0.113 | 119.4 | 0.635 / 0.756 | 14 / 8 |

- **Full 1,060 folder (`FINAL_v3e_div`):** official failure 0.867, KID 0.113, FID 119.7, SAM IoU / F1 0.649 / 0.782, 189 s for 1,060 images on one GPU (0.18 s/image).
- **The two are equal within VLM noise.** v3d_div scored 50/60 on 3B on an earlier machine and 56/60 here.
- **v3e is visually cleaner where manual review will look:** no half-painted sleeves.
- Which one is the candidate is decided by Farhan's genuine/anti check (the T1 in `farhan/`).

## Tried and rejected: instruction-based image editing

We tested **Qwen-Image-Edit-2509** (open weights, Apache 2.0) on 10 held-out scenes with a "same scene, real camera photo" prompt. It gave the best realism we measured (KID about 0.08–0.09) and very real-looking faces, but:
- **It changes geometry.** SAM boundary F1 was 0.28–0.34, against 0.59 for Pipeline 1: heads turn, poses shift, belts appear on empty seats. Requesting an exact 16:9 output made it worse, so it is not a resizing artifact.
- **It sometimes invents people.** In 2 of 40 edits it added a passenger or cloned the driver into an empty seat, which breaks the labels. A judge filter (Qwen2.5-VL-7B counting adults and checking for a child seat, edit vs input) catches this.
- **It is slow:** 40–55 s per image.

This matches the ISU-Test paper's finding for NanoBanana, GPT-Image-1 and Cosmos. A possible future route is the Qwen-Image base model with a structure ControlNet (canny/depth), i.e. Pipeline 1 on a stronger base model. It is untested.

## Dataset and evaluator quirks we found

- **Real image names.** They are `real/sample_XXXXX_real.jpg`, and only `sample_00000`–`00059` have them.
- **Segmentation palettes.** The `instance_seg` PNGs are legend colours tone-mapped (AgX) at each scene's exposure, so `readme_assets/instance_seg_legend.json` never matches them verbatim.
  - `segmentation.SEG_PALETTES` covers only the two exposures of the 60 paired scenes.
  - Use Farhan's AgX decoder for all 1,060 (`use_masks_v2`, see v3e).
- **Driver masks in phone scenes show the phone-at-ear pose.** In many paired scenes labelled `driver_phone: YES`, the instance mask, canny and depth show the arm raised to the ear, while the render and the real photo hold the phone low (00005 and others, see `shared/`).
  - The masks are wrong for that arm.
  - v3d/v3e are conditioned on that canny and depth.
- **Depth maps.** `depth/png` is distance (near = dark) with salt noise, so it is median-filtered and inverted for ControlNet.
- **Timing file location.** The evaluator reads `generation_times.json` from the **submission root**, but the README says `generated/`. We write both.
- **Seconds per scene counts only the scored scenes.** `track_a_metrics.efficiency` divides `total_seconds` by the number of *executed* scenes: the 60 with a real photo, not the 1,060 generated.
  - A full folder therefore reports 17.7× its real per-image time. FINAL_v3e_div: 189 s for 1,060 images, which is 0.18 s/image, but the report says 3.15 s/scene.
  - We keep `generation_times.json` honest (all 1,060). This is a question for the organisers.
- **Evaluator environment.** The evaluator needs `transformers>=4.57,<5` and `huggingface_hub<1.0`. Newer `diffusers` needs a newer hub, so keep the evaluator in its own environment. If TensorFlow is installed, set `USE_TF=0`.
