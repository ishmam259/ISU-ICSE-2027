<h1 align="center">IUT_event_horizon at the ISU-Challenge (ICSE 2027)</h1>

<p align="center"><b>Testing and building vision-language systems for in-car scene understanding</b><br>
Team IUT_event_horizon · Islamic University of Technology (IUT), Gazipur, Bangladesh</p>

<p align="center">
  <a href="https://isu-challenge.github.io"><img src="https://img.shields.io/badge/ISU--Challenge-ICSE%202027-42c2ff" alt="ISU-Challenge website"></a>
  <a href="https://github.com/isu-challenge/Starterkit-ICSE-2027"><img src="https://img.shields.io/badge/Starter%20kit-GitHub-181717?logo=github" alt="Starter kit"></a>
  <a href="https://huggingface.co/datasets/ISU-Test/isu-challenge-dataset"><img src="https://img.shields.io/badge/Hugging%20Face-dataset-yellow" alt="Dataset"></a>
  <a href="https://arxiv.org/abs/2607.02300"><img src="https://img.shields.io/badge/ISU--Test-paper-b31b1b" alt="ISU-Test paper"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Track%20A-30%2F30%20scenes%20fail-2ea44f" alt="Track A: 30/30 scenes fail">
  <img src="https://img.shields.io/badge/Track%20B-10%2C749%2F10%2C749%20correct-2ea44f" alt="Track B: 10,749/10,749 correct">
  <img src="https://img.shields.io/badge/Track%20B-0.047%20s%20per%20image-blue" alt="Track B: 0.047 s per image">
</p>

This repository holds our final code and reports for both tracks of the **ISU-Challenge**, the first competition on
testing and improving vision-language model (VLM) systems for in-car scene understanding (ISU), held with
[ICSE 2027](https://conf.researchr.org/home/icse-2027).

| | Our final entry | Official result on the withheld data |
| --- | --- | --- |
| 🧪 **Track A**, test generation | Make it real, then make it fail | **30/30 scenes fail**, KID 0.121, 20.7 s per scene. The only team at 30/30 under the organisers' stricter failure rule |
| 👁️ **Track B**, perception | Classify fast, ask when it matters | **10,749/10,749 answers correct**, 0.047 s per image. One of four teams with every answer correct, third of them by speed |

---

## 📌 Contents

- [The ISU-Challenge](#-the-isu-challenge)
- [The data and its ground truth](#-the-data-and-its-ground-truth)
- [The two tracks](#-the-two-tracks)
- [Our Track A generator](#-our-track-a-generator-make-it-real-then-make-it-fail)
- [Our Track B system](#-our-track-b-system-classify-fast-ask-when-it-matters)
- [Official results](#-official-results)
- [Reports](#-reports)
- [Repository layout and reproducing](#-repository-layout-and-reproducing)
- [Team](#-team)
- [Resources and references](#-resources-and-references)

---

## 🚗 The ISU-Challenge

Cars increasingly watch their own cabin: is the driver belted, holding a phone, is a child seat occupied, is a suitcase
loose on the back seat? VLMs can answer such questions from one camera image, but they can also answer wrongly and with
confidence. Real edge cases are expensive to collect, so the challenge combines rendered scenes, real photographs and
automated evaluation in two tracks:

- **Track A** builds *test generators*: turn a rendered cabin into a realistic image that makes a VLM fail, while the
  scene's ground truth stays valid.
- **Track B** builds *perception systems*: answer the scene questions correctly and fast, on rendered and real images.

The challenge builds on [ISU-Test](https://github.com/ast-fortiss-tum/ISU-Test) [1], which renders car-cabin scenes in
Blender from a vector of scene features and searches for the scenes on which a VLM answers wrongly.

## 📂 The data and its ground truth

The [dataset](https://huggingface.co/datasets/ISU-Test/isu-challenge-dataset) holds 1,030 rendered scenes, each with
auxiliary channels and a label file, plus real photographs of 60 scenes rebuilt in a real car with real people.
Scenes 0–29 were published for development; scenes 30–59 are withheld for the official evaluation.

| Rendered image | Instance segmentation | Canny edges | Real photograph |
| --- | --- | --- | --- |
| ![Rendered cabin](https://raw.githubusercontent.com/isu-challenge/Starterkit-ICSE-2027/main/readme_assets/sample_0001_sim.png) | ![Instance segmentation](https://raw.githubusercontent.com/isu-challenge/Starterkit-ICSE-2027/main/readme_assets/sample_0001_instance_seg.png) | ![Canny edges](https://raw.githubusercontent.com/isu-challenge/Starterkit-ICSE-2027/main/readme_assets/sample_0001_canny.png) | ![Real photograph](https://raw.githubusercontent.com/isu-challenge/Starterkit-ICSE-2027/main/readme_assets/20251207_110606.jpg) |
| What Track A starts from | One colour per object or person | Object outlines | A real in-car photograph |

<sub>Images from the organisers' starter kit. Each scene also has a depth map.</sub>

**The ground truth** of a scene is its label file: the scene vector it was rendered from. Because the scene was built
from it, every label is exact. A value is `null` when the object or person is absent.

| Group | Features (values) |
| --- | --- |
| Driver | `driver_gender` (MALE, FEMALE) · `driver_tshirt_color` (BLACK, WHITE) · `driver_emotion` (HAPPY, SERIOUS) · `driver_phone` (YES, NO) · `driver_safety_belt` (YES, NO) |
| Co-driver | `passenger_codriver` (YES, NO), with gender, shirt colour, emotion, head angle and `codriver_safety_belt` |
| Rear left, rear right | `passenger_rear_seat_left` / `_right` (YES, NO), each with gender, shirt colour, emotion, head angle and safety belt |
| Objects on the co-driver seat | `phone_codriver_seat` and its colour · `colabottle_codriver_seat` · `colacan_codriver_seat` |
| Luggage | `suitcase` (YES, NO) · `suitcase_color` (ANTRACITE, YELLOW) · `suitcase_location` (CO_DRIVER_SEAT, REAR_SEAT) · `suitcase_pose` (UPWARDS, FLAT) |
| Child safety | `baby_seat` (YES, NO) · `baby_seat_orientation` (FRONT_FACING, REAR_FACING) · `baby` (YES, NO) |
| Scene settings | environment and its strength, three cabin lights, camera exposure, driver height and weight (numbers, not asked) |

<details>
<summary><b>Which features each track uses</b></summary>

- **Track A** asks the reference VLM about presence, position and safety: occupancy, safety belts, phones, bottle, can,
  suitcase location and pose, baby seat and baby. Colours, emotions, genders and lighting are not asked, because a
  generator may change how a scene looks.
- **Track B** scores the 31 `TRACK_B_FEATURES` of the starter kit (every categorical feature above except the head
  angles, so including gender, shirt colour and emotion), wherever the scene has a label. On the 530 withheld images that gives 10,749 scored answers.

</details>

## 🏁 The two tracks

### 🧪 Track A: test generation

A generator receives a render with its label, instance masks, Canny edges and depth map, and returns one image of the
same scene. It may change **appearance** (light, materials, textures, clothing, camera look) but must not add, remove,
move or reshape annotated objects or people, so the labels stay valid. The organisers run the generator on the withheld
scenes and score:

| Objective | How it is measured |
| --- | --- |
| **Failure rate** | Scenes where the reference VLM, Qwen2.5-VL-3B, answers a feature correctly on the real photo and wrongly on the generated image (the stricter rule from 24 Nov 2026). An unseen industrial VLM is used in the final evaluation |
| **Realism** | 16 sim-to-real gap metrics [2] against the real photos (KID, FID, LBP, GLCM, SSIM, …), each min-max normalised across the teams |
| **Diversity** | Feature diversity and CLIP visual diversity of the failing scenes |
| **Efficiency** | Generation time per scene, model loading included |

Entries are ranked by Pareto non-dominance over these objectives.

### 👁️ Track B: perception

A system receives one image (rendered or real) and returns a JSON answer for every feature. It is scored on feature
accuracy and scene-level exact match on withheld images, with the mean time per prediction reported alongside. The
reference Qwen2.5-VL-3B answers 67.8% of the withheld features correctly at 12.6 s per image.

Both tracks run in a Docker container on an NVIDIA L4, without network access.

## 🧪 Our Track A generator: make it real, then make it fail

<p align="center"><img src="docs/figures/a_pipeline.png" alt="Track A pipeline: five appearance-only stages, then a verified perturbation" width="100%"></p>

**Stages S1–S5 change appearance only and are deterministic.** S1 sets the cabin light per scene; S2 is a U-Net student
distilled from a Stable Diffusion 1.5 + ControlNet teacher and tuned adversarially on the 30 published real photos; S3
copies belts, phones and small objects back from the render; S4 is a camera model fitted on the real photos (brightness
map, colour target, noise, LED points, JPEG); S5 re-renders the scene brighter if the belt became invisible.

**Stage S6 makes it fail.** A colour-only perturbation of at most 5/255 per pixel, limited to textured pixels and defined
on a grid 8× coarser than the image, is optimised against Qwen2.5-VL-3B at run time. It is kept only after the saved
8-bit image is checked to change the VLM's answer.

<p align="center">
  <img src="docs/figures/a_teaser.png" alt="Development scene 0: render, appearance-only output, texture mask, real photograph" width="56%">
  <img src="docs/figures/a_pareto.png" alt="KID against failing scenes for all 15 official Track A runs" width="42%">
</p>
<p align="center"><sub>Left: development scene 0 (render, appearance-only output, texture mask of S6, real photo with the face blurred).
Right: KID against failing scenes for all 15 official runs; V9 is the final entry.</sub></p>

Code: [`track_a/`](track_a/) · Details: [Track A report](reports/Track_A_report.pdf)

## 🧠 Our Track B system: classify fast, ask when it matters

<p align="center"><img src="docs/figures/b_system_wide.png" alt="Track B system: classifier ensemble, router and three expert paths" width="100%"></p>

**Six ConvNeXt-T classifiers answer every feature of every image** (about 4–8 ms on an outdoor render). Two small gates
on their features send real photographs and garage-like renders to experts:

- **Seat belt:** Qwen3-VL-2B reads a close-up of the band between shoulder and buckle, where a black belt on a black shirt is still visible;
- **Phone and emotion:** fine-tuned SigLIP2 towers, which stop as soon as they are sure, plus the VLM for smiles and gender;
- **Suitcase pose:** specialists that read a crop of the rear seat.

Every speed-up (CUDA graphs, VLM weights repacked at build time with int8 language layers, a shared-prefix cache, a
one-network path for sure outdoor renders) was accepted only if no scored answer changed on our test sets.

<p align="center">
  <img src="docs/figures/b_beltcrop.png" alt="The seat-belt close-up" width="52%">
  <img src="docs/figures/b_progression.png" alt="All 25 official Track B runs: wrong answers and latency" width="46%">
</p>
<p align="center"><sub>Left: the seat-belt view the VLM answers (face blurred). Right: all 25 official runs; from 9 Nov every answer was correct, and latency fell from 0.23 s to 0.047 s.</sub></p>

Code: [`track_b/`](track_b/) · Details: [Track B report](reports/Track_B_report.pdf)

## 📊 Official results

From the organisers' public [leaderboard](https://isu-challenge.github.io) (NVIDIA L4, evaluator `2c0e786`, 27 Nov 2026,
17:41 UTC). Scores on the final evaluation hardware may differ.

| Track | Final entry | Result on the withheld data |
| --- | --- | --- |
| A | kit commit `464414d` ([PR 19](https://github.com/isu-challenge/Starterkit-ICSE-2027/pull/19)) | **30/30 failing scenes**; 87 of 285 features fail; KID 0.1205, FID 136.7; SAM matched IoU 0.697; CLIP diversity 0.094; feature diversity 0.234; 20.7 s per scene |
| B | C37, kit commit `7e5ed77` ([PR 20](https://github.com/isu-challenge/Starterkit-ICSE-2027/pull/20)) | **10,749/10,749 answers** and 530/530 images exactly right (30/30 real photos); mean prediction time 0.0468 s; whole run 35.7 s, start-up included |

| Baseline | Result |
| --- | --- |
| Track A, untouched renders | 23/30 failing scenes, KID 0.131 |
| Track B, reference Qwen2.5-VL-3B | 67.8% of the features correct, 12.6 s per image |

The reports give the history of all 15 Track A and 25 Track B official runs, including what did not work.

## 📄 Reports

| | Report |
| --- | --- |
| Both tracks | [**Two Sides of the Reality Gap** — Test Generation and Perception for In-Car Vision-Language Models](reports/Common_report.pdf) |
| Track A | [**Make It Real, Then Make It Fail** — Verified Sim-to-Real Test Generation for In-Car Vision-Language Models](reports/Track_A_report.pdf) |
| Track B | [**Classify Fast, Ask When It Matters** — A Routed Classifier–VLM System for In-Car Scene Understanding](reports/Track_B_report.pdf) |

All three are 4-page papers in the IEEE conference format, titled "ICSE ISU Challenge 2027: …".

## 🧰 Repository layout and reproducing

```
.
├── README.md
├── reports/            the three reports (PDF)
├── track_a/            final Track A generator (kit 464414d)
│   ├── submission/     translator.py (the entry point), qwen_attack.py (S6), Dockerfile, build_folder.py
│   ├── sim2real/       generator library: student U-Net, camera model, appearance edits, belt guard
│   ├── weights/        WEIGHTS.md: weight files with SHA-256 (weights are not in git)
│   └── docs/           development log of every version
├── track_b/            final Track B system C37 (kit 7e5ed77)
│   ├── iut_system.py   classifiers, gates, router, experts, speed-ups
│   ├── iut_loader.py   fast loading of the packed VLM and networks
│   ├── submission/     system.py (the entry point), Dockerfile, build_folder.py, VLM repacking
│   ├── tools/          the reference Qwen run we compared against
│   ├── weights/        WEIGHTS.md: weight files with SHA-256 (weights are not in git)
│   └── docs/           development log and speed plan
└── docs/figures/       the figures in this README
```

Both systems are Docker images on top of the starter kit's `isu-challenge-base` image and need an NVIDIA GPU with 24 GB.
[`track_a/README.md`](track_a/README.md) and [`track_b/README.md`](track_b/README.md) give the build command and a local
test with the restrictions of the official evaluation (no network, read-only file system). Every fitted component used
the published real photos 0–29 only.

## 👥 Team

| Member | Department | Role |
| --- | --- | --- |
| **Ishmam Tahmid** (team lead) | Computer Science and Engineering | Built both tools and the submissions, ran the official evaluations |
| **Farhan Tahsin Khan** | Computer Science and Engineering | Data analysis, evaluator study, validity check, baselines and the 19-VLM panel; independent checks of candidates; Track B loading work |
| **Mahmudul Hasan** | Computer Science and Engineering | Reports |
| **Abdullah al Azmi** | Mechanical and Production Engineering | Reports |

All at the Islamic University of Technology (IUT), Gazipur, Bangladesh.

## 🔗 Resources and references

| Resource | Link |
| --- | --- |
| Competition website and leaderboard | https://isu-challenge.github.io |
| Starter kit (rules, evaluators, Docker base image) | https://github.com/isu-challenge/Starterkit-ICSE-2027 |
| Dataset | https://huggingface.co/datasets/ISU-Test/isu-challenge-dataset |
| ISU-Test | https://github.com/ast-fortiss-tum/ISU-Test |

| Date | Event |
| --- | --- |
| 27 Nov 2026 (AoE) | Code submissions |
| 4 Dec 2026 (AoE) | Reports, extended by one week |
| 25 Apr – 1 May 2027 | ICSE 2027, Dublin |

[1] L. Sorokin, C. Yang, K. E. Friedl and A. Stocco, "Search-based Testing of Vision Language Models for In-Car Scene
Understanding," ASE 2026, Industry Track. [arXiv:2607.02300](https://arxiv.org/abs/2607.02300)

[2] S. C. Lambertenghi and A. Stocco, "Assessing Quality Metrics for Neural Reality Gap Input Mitigation in Autonomous
Driving Testing," ICST 2024. [doi:10.1109/ICST60714.2024.00024](https://doi.org/10.1109/ICST60714.2024.00024)

We thank the ISU-Challenge organisers for the dataset, the evaluation service and their quick answers. Third-party
models are downloaded at build time from their original sources under their own licences.
