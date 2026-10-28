# Track B: In-Car Scene Understanding

Implement an in-car scene understanding system that predicts categorical
features visible in an RGB image. The evaluator sends only the image to your
system; labels are used separately for scoring and are not passed to the
model.

## Requirements

- Implement the `ISUSystem` interface with `predict(image)` and `name()` methods.
- Accept a PIL RGB image and return a dictionary of feature names and values.
- Return only values from the answer options supplied in the evaluator prompt.
- Do not use ground-truth labels or label-derived data during inference.
- Keep system code separate from evaluation and scoring logic.

The provided `QwenISUSystem` in `evaluator_cli.py` and
`example_custom_system.py` show the expected system interface.

## Evaluate a System

From the `track_b` directory:

```bash
python evaluator_cli.py evaluate \
    --data-dir ../data \
    --output report.json \
    --model qwen \
    --device cuda
```

Options:

- `--data-dir`: data directory with `images/`, `real/`, and `labels/` (default: `data`).
- `--image-kind`: `real`, `synthetic`, or `both` (default: `both`).
- `--model`: `qwen` or `moondream` (default: `qwen`).
- `--device`: `cuda`, `cpu`, or `mps` (default: `cuda`).
- `--output`: report output path (default: `track_b_evaluation_output/report.json`).
- `--ignore-feature`: additional feature to exclude; repeatable.

The report contains the evaluated feature vocabulary, per-scene predictions,
feature matches, scene exact-match accuracy, aggregate feature accuracy, and
inference latency. Features containing `env` or `light` in their name are
excluded from scoring.

## Dataset Structure

```
data/
├── images/                 Synthetic RGB images, named `<stem>_sim.png`
├── real/                   Real RGB images, named `<stem>.jpg` when available
├── labels/                 Scene labels, named `<stem>_label.json`
├── depth/                  Depth channels, when available
│   ├── png/                PNG maps, named `<stem>_sim_depth.png`
│   └── exr/                EXR maps, named `<stem>_sim_depth.exr`
├── canny/                  Canny edge maps, named `<stem>_canny.png`
└── instance_seg/           Instance maps, named `<stem>_instance_seg.png`
```

Depth, Canny, and instance-segmentation files are auxiliary channels for the
same simulated camera view. They may be used as additional input by a custom
system, while the built-in evaluator systems receive only the RGB image. The
instance-segmentation color mapping is defined in
`instance_seg/instance_seg_legend.json` when provided.

## Evaluation Order

1. Implement or configure your `ISUSystem`.
2. Run it against the starter dataset with `evaluator_cli.py`.
3. Inspect the JSON report for prediction format, feature matches, and latency.
4. Test again with the image kind and device appropriate for your system.

The evaluator builds the feature vocabulary from labels, creates the prompt,
sends each RGB image to the system, and compares returned predictions with the
applicable labels.

## Quick Qwen Smoke Test

From the `track_b/test` directory, run the existing Qwen system against the
starter dataset:

```bash
python test_evaluator_qwen.py \
    --device cpu \
    --team-name sample_team
```

The smoke test writes its report to:

```text
test/test_output/sample_team/sample_team_report.json
```

Use `--image-kind synthetic`, `real`, or `both` to choose which dataset images
to evaluate. The first run may download Qwen2.5-VL-3B-Instruct from Hugging
Face and requires the model dependencies installed from `requirements.txt`.

The smoke test verifies that scenes, evaluated features, predictions, the team
name, and the JSON report are all present. It does not imply that the model
achieved a high accuracy score.

## Model Requirements

The first Qwen run may download `Qwen/Qwen2.5-VL-3B-Instruct` from Hugging
Face. Install dependencies from `requirements.txt`. CPU execution is
supported for a functional smoke test but is considerably slower.

## Our system (IUT_event_horizon)

`iut_system.py` (the `ISUSystem`) and `run_iut.py` (runs it through `EvaluatorTrackB`):

- **Classifier:** ConvNeXt-T (ImageNet) with one linear head per feature, input 512x288. Trained on the 4,000 extended
  synthetic scenes, half of them as v3e sim2real translations, then fine-tuned with the real photos `sample_00000`-`00029`
  only. Photos 30-59 are evaluation data (starter-kit PR 9) and are never used.
- **VLM:** InternVL3-2B (`OpenGVLab/InternVL3-2B-hf`) answers `driver_phone` and `driver_emotion` (and `driver_gender`,
  which is no longer scored) from one short prompt; the classifier answers the rest. Answers are restricted to the
  options in the evaluator's prompt.
- **Weights (not in git):** `trackb_b16_ft30_fp16.pt` (classifier state dict, fine-tuned on photos 0-29) and
  `b1_space.json` (head label space). Ask Ishmam. The older `trackb_b13_ft60_fp16.pt` saw photos 30-59 and must not
  be used.

```
python run_iut.py --data-dir ../data --weights trackb_b16_ft30_fp16.pt --space b1_space.json --image-kind real
```

The release-fixes evaluator (`5bf384f`) scores the 23 `TRACK_B_FEATURES`, so no `--ignore-feature` flags are needed.
The ranking metric is feature accuracy.

Results on the 23 features (2026-10-28):

| | Feature acc. | Exact match | Latency |
|---|---|---|---|
| **Real 0-29, leave-one-driver-out classifier + VLM (phone, emotion)** | **96.8%** | **60.0%** | |
| Real 0-29, leave-one-driver-out classifier only | 92.1% | 26.7% | |
| Synthetic 60-1059 through `run_iut.py` (never trained on; 970 scored) | 98.9% | 83.0% | 0.44 s/image |
| Real 0-29 through `run_iut.py` (classifier fine-tuned on these photos, so optimistic) | 98.8% | 83.3% | 0.53 s/image |

The leave-one-driver-out row is the honest estimate for real photos. Weakest features: `driver_emotion` (84-87%
everywhere) and `suitcase_pose` (73% leave-one-driver-out).
