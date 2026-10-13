# sim2real: Track A translator (team IUT_event_horizon)

Translates the synthetic in-car scenes so they look like the real camera, while keeping geometry
fixed so the labels stay valid. It also applies appearance-only edits that make the VLM fail.

## Pipeline

```
synthetic ─► input attacks ─► ControlNet img2img ─► restore protected ─► output attacks ─► camera model ─► generated
             (shirt, seats)   canny + depth maps    belts, objects        (low light)       Stage 0
```

| Module | What it does |
|---|---|
| `camera_model.py` | **Stage 0.** Colour/tone CDF matching, vignetting, blur, sensor noise and JPEG, all fitted from statistics pooled over the 60 synthetic/real pairs. The pairs are not pixel-aligned, so nothing is fitted pixel to pixel. |
| `pipeline1.py` | **Pipeline 1.** Realistic Vision 5.1 (SD 1.5) img2img with two ControlNets (canny and depth, taken from the dataset) at low denoise strength. Label-critical regions are copied back from the synthetic input afterwards. |
| `segmentation.py` | Class masks from `instance_seg`, ControlNet control maps, and the protection mask. |
| `attacks.py` | Appearance-only failure edits: `dark_shirt`, `suitcase_camo`, `suitcase_blend`, `babyseat_camo`, `low_light`. |
| `make_submission.py` | Builds an official-layout submission folder. |

## Usage

From the `track_a` directory, with `pip install -r sim2real/requirements.txt`:

```bash
python -m sim2real.make_submission --data-dir ../data --download
python -m sim2real.make_submission --data-dir ../data --method stage0
python -m sim2real.make_submission --data-dir ../data --method pipeline1 --attacks v1 --name p1_v1
python evaluator_cli.py evaluate --submission-path submissions/p1_v1 --failure-model qwen --device cuda
```

`--attacks` takes a named set (`none`, `v1`, `v2`, `v3`) or a comma-separated list.
Pipeline 1 needs a CUDA GPU.

## Results so far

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

Multi-seed rows give mean ± standard deviation over seeds 0–2. **v1 at strength 0.35 is the current best.**

Findings from the ablation:
- **`low_light` drives realism.** The real cabin is darker than the renders. VGG distance is about 0.52 with it and about 0.65 without, consistently across seeds.
- **`babyseat_camo` drives failures.** Baby-seat feature failures went from 26 to 35 of 45 scenes.
- **The suitcase attacks have no effect.**
- **`dark_shirt` is within noise.**
- **Single seeds are noisy on 60 images.** FID moves by 5–8 points, KID by about 0.01 and failure rate by up to 0.05 between diffusion seeds. Any input change shifts the diffusion output everywhere. Compare methods on 3 or more seeds, and trust KID, VGG distance and SAM IoU over a single FID number.

## Dataset and evaluator quirks we found

- **Real image names.** They are `real/sample_XXXXX_real.jpg`, and only `sample_00000`–`00059` have them.
- **Segmentation palettes.** The `instance_seg` PNGs use **two palettes**, and neither matches `readme_assets/instance_seg_legend.json`. `segmentation.SEG_PALETTES` was matched against the labels.
- **Depth maps.** `depth/png` is distance (near = dark) with salt noise, so it is median-filtered and inverted for ControlNet.
- **Timing file location.** The evaluator reads `generation_times.json` from the **submission root**, but the README says `generated/`. We write both.
- **Evaluator environment.** The evaluator needs `transformers>=4.57,<5` and `huggingface_hub<1.0`. Newer `diffusers` needs a newer hub, so keep the evaluator in its own environment. If TensorFlow is installed, set `USE_TF=0`.
