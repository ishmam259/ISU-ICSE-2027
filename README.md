# IUT_event_horizon at the ISU-Challenge (ICSE 2027)

This repository holds the final code and reports of team **IUT_event_horizon** (Islamic University of Technology,
Gazipur, Bangladesh) for the [ISU-Challenge](https://isu-challenge.github.io) on in-car scene understanding with
vision-language models (VLMs), held with ICSE 2027.

| | |
|---|---|
| Track A, test generation | **30/30 withheld scenes fail**, KID 0.121, 20.7 s per scene. The only team at 30/30 under the organisers' stricter failure rule |
| Track B, perception | **10,749/10,749 scored answers correct** on 530 withheld images, 0.047 s mean prediction time. One of four teams with every answer correct; third of them by mean prediction time |

## The competition in short

The organisers' [starter kit](https://github.com/isu-challenge/Starterkit-ICSE-2027) describes the challenge in full.
It builds on [ISU-Test](https://github.com/ast-fortiss-tum/ISU-Test), which renders car-cabin scenes in Blender and
searches for scenes that make a VLM answer wrongly. The [dataset](https://huggingface.co/datasets/ISU-Test/isu-challenge-dataset)
holds the renders with their labels, instance masks, Canny edges and depth maps, plus real photographs of 60 scenes
rebuilt in a real car (scenes 0-29 published, 30-59 withheld for the evaluation).

- **Track A** asks for a generator that turns a render into an image that looks like the real camera's photograph and
  makes the reference VLM (Qwen2.5-VL-3B) answer a scene question wrongly, while the scene's labels stay valid. Entries
  are ranked on failure rate, realism against the real photos, failure diversity and time per scene.
- **Track B** asks for a system that answers the scene questions (seat belt, phone, passengers, child seat, luggage,
  emotion, ...) from one image. Entries are ranked on feature accuracy on withheld images; the mean time per prediction is reported alongside.

## Our approach

**Track A: make it real, then make it fail.** Five appearance-only stages make the render look like the real camera's
photograph: label-aware light edits; a U-Net student distilled from a Stable Diffusion 1.5 + ControlNet teacher and
tuned adversarially on the 30 published real photos; a copy-back of belts, phones and small objects; a fitted camera
model; and a seat-belt guard. A sixth stage adds a colour-only, texture-masked perturbation of at most 5/255 per pixel
and keeps it only after checking, at run time, that it changes the reference VLM's answer on the saved image. Code and
details: [`track_a/`](track_a/).

**Track B: classify fast, ask when it matters.** Six ConvNeXt-T classifiers answer every feature of every image. Two
small gates on their features send real photographs and garage-like renders to experts: Qwen3-VL-2B reads the seat belt
from a close-up of the band between shoulder and buckle and answers emotion and gender; fine-tuned SigLIP2 towers answer
the phone; specialists read the suitcase pose. Speed-ups (CUDA graphs, repacked and int8 VLM weights, a shared-prefix
cache, a one-network path for sure outdoor renders, towers that stop once they are sure) were accepted only if no scored
answer changed. Code and details: [`track_b/`](track_b/).

## Official results

From the organisers' public [leaderboard](https://isu-challenge.github.io) (NVIDIA L4, evaluator `2c0e786`, data of
27 Nov 2026, 17:41 UTC). Scores on the final evaluation hardware may differ.

| Track | Final entry | Result on the withheld data |
|---|---|---|
| A | kit commit `464414d` ([PR 19](https://github.com/isu-challenge/Starterkit-ICSE-2027/pull/19)) | 30/30 failing scenes; 87 of 285 features fail; KID 0.1205, FID 136.7; SAM matched IoU 0.697; CLIP diversity 0.094; feature diversity 0.234; 20.7 s per scene, model loading included |
| B | C37, kit commit `7e5ed77` ([PR 20](https://github.com/isu-challenge/Starterkit-ICSE-2027/pull/20)) | 10,749/10,749 answers and 530/530 images exactly right (30/30 real photos); mean prediction time 0.0468 s; whole run 35.7 s, start-up included |

For comparison, the organisers' untouched renders fail 23/30 scenes at KID 0.131 (Track A), and their reference
Qwen2.5-VL-3B answers 67.8% of the Track B features correctly at 12.6 s per image. Our reports give the history of all
15 Track A and 25 Track B official runs, including the versions that did not work.

## Reports

| Report | File |
|---|---|
| ICSE ISU Challenge 2027: Two Sides of the Reality Gap — Test Generation and Perception for In-Car Vision-Language Models (both tracks) | [`reports/Common_report.pdf`](reports/Common_report.pdf) |
| ICSE ISU Challenge 2027: Make It Real, Then Make It Fail — Verified Sim-to-Real Test Generation for In-Car Vision-Language Models | [`reports/Track_A_report.pdf`](reports/Track_A_report.pdf) |
| ICSE ISU Challenge 2027: Classify Fast, Ask When It Matters — A Routed Classifier–VLM System for In-Car Scene Understanding | [`reports/Track_B_report.pdf`](reports/Track_B_report.pdf) |

## Repository layout

| Path | What |
|---|---|
| [`track_a/`](track_a/) | The final Track A generator: `submission/` (the translator the organisers run, the run-time perturbation, Dockerfile, build script) and `sim2real/` (the generator library). `README.md` explains the stages and how to build and test |
| [`track_b/`](track_b/) | The final Track B system C37: `iut_system.py` (classifiers, gates, router, experts), `iut_loader.py`, `submission/` (entry point, Dockerfile, build script, VLM repacking), `tools/qwen_baseline/` (the reference run we compared against). `README.md` explains how to build and test |
| `*/weights/WEIGHTS.md` | The weight files each system loads, with SHA-256. The weights are not in git |
| `*/docs/` | The development logs: every version with its held-out and official numbers |
| [`reports/`](reports/) | The three reports (IEEE conference format, 4 pages each) |

## Reproducing

Both systems are built as Docker images on top of the starter kit's `isu-challenge-base` image and need an NVIDIA GPU
with 24 GB. Each track's `README.md` gives the build command and a local test with the same restrictions as the official
evaluation (no network, read-only file system). Every fitted component used the published real photos 0-29 only.

## Team

| Member | Role |
|---|---|
| Ishmam Tahmid (team lead), Dept. of Computer Science and Engineering | Built both tools and the submissions, ran the official evaluations |
| Farhan Tahsin Khan, Dept. of Computer Science and Engineering | Data analysis, evaluator study, validity check, baselines and the 19-VLM panel; independent checks of candidates; Track B loading work |
| Mahmudul Hasan, Dept. of Computer Science and Engineering | Reports |
| Abdullah al Azmi, Dept. of Mechanical and Production Engineering | Reports |

## Acknowledgements

We thank the ISU-Challenge organisers for the dataset, the evaluation service and their quick answers. Third-party
models are downloaded at build time from their original sources (Qwen2.5-VL-3B-Instruct, Qwen3-VL-2B-Instruct, SigLIP2,
ConvNeXt, Stable Diffusion 1.5 and ControlNet) under their own licences.
