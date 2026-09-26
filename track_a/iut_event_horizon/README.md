# IUT_event_horizon — Track A workspace

Team workspace for the ISU-Challenge Track A (test generation).

| File | Purpose |
| --- | --- |
| `translator.py` | `EventHorizonTranslator`: appearance-only sim-to-real baseline (numpy + Pillow, no GPU) |
| `build_submission.py` | Translates every scene and writes `track_a/submissions/IUT_event_horizon/` |

## Build and evaluate

```bash
# 1. Download the dataset into ./data (see track_a/participant_starter.ipynb)
# 2. Build the submission (use --limit 10 for a quick smoke test)
python track_a/iut_event_horizon/build_submission.py --data-dir data --clean

# 3. Score it with the official evaluator
cd track_a
python evaluator_cli.py evaluate \
    --submission-path submissions/IUT_event_horizon \
    --output track_a_evaluation_output/IUT_event_horizon.json \
    --failure-model qwen --device cuda
```

`build_submission.py` prints how many scenes have a real reference image with
the same stem. Check that number: it is how many scenes the failure rate is
computed on.

## How the evaluator scores us (from `track_a_metrics.py`)

- **Failure rate:** for each stem present in `labels/`, `generated/`, *and*
  `reference/`, the VLM classifies the generated image and the real image.
  A scene fails when any scored feature differs. Colour, emotion, gender,
  environment and lighting features are not scored. Scenes without a same-stem
  real image are not counted.
- **Realism:** per-image metrics (SSIM, PSNR, histograms, LBP, GLCM, VGG
  perceptual distance, and others) for generated vs real and simulated vs
  real, plus distribution metrics. We need generated vs real to beat
  simulated vs real.
- **Structural validity:** SAM segments simulated and generated images and
  compares them. Keep edges and object boundaries intact.
- **Diversity:** feature Hamming diversity plus CLIP visual diversity of the
  *failing* scenes.
- **Efficiency:** `total_seconds / scenes` from `generation_times.json`.

## Rules to respect

Appearance only: no cropping, resizing, flipping, or adding, removing or moving
people and objects. Seat belts, phones, bottles, cans, suitcases and baby seats
must stay visible where they are.

## Next steps

1. Run the baseline on the full dataset and record the evaluator scores.
2. Try a diffusion img2img model with ControlNet conditioned on
   `canny/` and `depth/` for photorealism, masking safety-critical objects
   with `instance_seg/` so that they are not repainted.
3. Tune the realism vs failure trade-off (the ranking is Pareto-based), and
   keep generation time low for the efficiency objective.
