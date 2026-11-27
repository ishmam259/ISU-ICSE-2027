# Track B codebase: IUT_event_horizon in-car scene understanding system

This folder holds the final scored Track B system, C37 (code deadline 27 Nov 2026 AoE).

| | |
|---|---|
| Official entry | C37, kit commit `7e5ed77` (pull request isu-challenge/Starterkit-ICSE-2027#20), pushed 27 Nov 2026 19:56 BDT |
| Official result (530 withheld images, NVIDIA L4, evaluator `2c0e786`) | 10,749/10,749 scored features, 530/530 images exact (30/30 real), mean `predict` latency 0.0468 s, whole run 35.7 s (start-up included) |
| Previous entries | C36, kit `ac62de4`: 10,749/10,749, 0.0486 s, whole run 36.5 s. C34, kit `8cf95c7`: 0.0518 s, 42.1 s. C35 (kit `9977826`) was cancelled before evaluation; C36 contains all of it |

## What the system does

| Step | Component | Where |
|---|---|---|
| 1 | Six ConvNeXt-T classifiers (recipes b17 and b18, seeds 0-2, input 512x288, one head per feature), softmax-averaged | `iut_system.py` |
| 2 | Routing: an image is a real photo if the real gate says so, or if it is not 960x540 and the gate gives P >= 0.3; a garage render if the garage gate says so (P >= 0.25); both gates are logistic regressions on the classifiers' pooled features | `iut_system.py`, gate JSON files |
| 3a | Outdoor renders: the classifiers answer everything. b18 seed 0 answers alone when the cascade gate rules out garage and real images (P < 0.025) and every head is at least 98.5% sure; else the three b17 networks answer when every head is at least 98% sure; else all six | `_classify_cascade` |
| 3b | Garage renders: the classifiers, the SigLIP2 phone towers for `driver_phone` and, when a suitcase is likely, the suitcase-pose specialists (no VLM since C34) | |
| 3c | Real photos: Qwen3-VL-2B answers gender, emotion (HAPPY if it says HAPPY or the towers' P(happy) > 0.4) and the seat belt on a close-up of the shoulder-to-buckle band (threshold 0.1875 on its first-token logit margin); three SigLIP2 towers answer the phone (P > 0.7); three suitcase-pose specialists read the rear-seat crop | |
| 4 | Answers restricted to the options in the evaluator's prompt; VLM answers from first-token logits | |

Speed-ups. None changed a scored answer on our test sets, which hold 134,348 scored answers:
- CUDA graphs for the classifiers;
- the VLM repacked at Docker build time (`pack_vlm.py`): the vocabulary is cut to the 69 answer tokens; the vision tower, norms, embeddings and head are stored in an exact 12-bit form; the language-layer matrices are int8 per row (`8lm`);
- the 12 `.pt` networks (6 classifiers, 3 suitcase-pose specialists, 3 phone towers) repacked as two safetensors files (`repack_specialists.py`);
- a shared-prefix KV cache for the VLM questions;
- input preparation on a CPU worker;
- no warm-up passes;
- cuDNN switched off for the ConvNeXt networks only (C36). Its planner spent 1.3-1.7 s on each new input shape;
- the phone towers stop as soon as their running mean is beyond 0.98 or 0.02, and towers 2 and 3 are loaded only when a
  scene needs them (C37). On 748 real, garage and changed images all three towers were at least 0.996 or at most 0.004;
- patch embeddings of the VLM and the phone towers computed as one matrix multiplication, which needs no cuDNN set-up (C37);
- the seat-belt close-up is asked first, so preparing the full photo overlaps it (C37).

## Layout

This folder is the root that `submission/build_folder.py` expects.

| Path | What |
|---|---|
| `iut_system.py` | The system (`IUTSystem`): classifiers, gates, router, experts, speed-ups |
| `iut_loader.py` | Fast loading of the packed VLM and the safetensors bundles |
| `repack_specialists.py` | Converts the 12 `.pt` networks into `classifiers_suit.safetensors` (classifiers and suitcase specialists) and `phone_towers.safetensors` (checks SHA-256) |
| `weights_extra/cascade_gate_b18_s0.json` | The gate for the one-network outdoor path |
| `submission/system.py` | `create_system(device)`, the official entry point |
| `submission/Dockerfile` | `FROM isu-challenge-base`; downloads Qwen3-VL-2B at a pinned revision and repacks it (`8lm`) |
| `submission/build_folder.py` | Assembles the official submission folder; checks every SHA-256 |
| `submission/pack_vlm.py`, `vocab_cut.json` | VLM repacking and the kept answer tokens |
| `tools/qwen_baseline/` | The stock Qwen2.5-VL-3B reference run we used for comparison |
| `weights/WEIGHTS.md` | The weight and gate files with SHA-256. They are not in git; ask Ishmam Tahmid |
| `docs/DEVELOPMENT_LOG_track_b.md` | The team's log of the Track B versions (C1-C35) with held-out and official numbers; C36 and C37 are described above and in the team's `docs/TEAM_UPDATE.md` |

## Build and test

You need Python with `torch` and `safetensors` to build the folder, Docker with the kit's `isu-challenge-base` image,
and an NVIDIA GPU with at least 24 GB.

1. Build the submission folder. Pass `--bits 8lm`: that is what C37 used, and the default is 12-bit.

```bash
python submission/build_folder.py --weights <folder with the files in weights/WEIGHTS.md> \
    --bits 8lm --out built/IUT_event_horizon_track_b
```

2. Test it with the restrictions of the official evaluation. Run this from the root of the
[official starter kit](https://github.com/isu-challenge/Starterkit-ICSE-2027), following its `track_b/README.md`.
`SUB` is the absolute path of the built folder and `DATA` is a dataset folder with `images/`, `real/` and `labels/`,
for example a local copy of the [dataset](https://huggingface.co/datasets/ISU-Test/isu-challenge-dataset).

```bash
docker build -t isu-challenge-base docker/            # once
docker build -t isu-track-b "$SUB"
mkdir -p out
docker run --rm -i --gpus all --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HUB_OFFLINE=1 -v "$PWD:/starterkit:ro" -v "$DATA:/data:ro" \
    -v "$SUB:/submission:ro" -v "$PWD/out:/out" \
    --workdir /submission --entrypoint python isu-track-b - <<'EOF'
import sys
sys.path[:0] = ["/submission", "/starterkit/track_b"]
from evaluator_cli import EvaluatorTrackB
from system import create_system

EvaluatorTrackB(data_dir="/data", isu_system=create_system("cuda"), output_path="/out/report.json").evaluate()
EOF
```

On Windows Git Bash, prefix the command with `MSYS_NO_PATHCONV=1`. The published real photos 0-29 were used for
training, so a local run on them is not a held-out test.

## Data rule

Classifiers, gates, towers and specialists were trained or fitted on synthetic scenes and the real photos
`sample_00000`-`00029` only. The training scripts ran on Ishmam's cloud GPU machine and are not in git; the recipes are
in `docs/DEVELOPMENT_LOG_track_b.md`.
