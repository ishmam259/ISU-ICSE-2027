# Research notes

| Paper | Idea | Expected gain | Tried? | Result |
|---|---|---|---|---|
| [1] Sorokin et al., ISU-Test (ASE 2026) | Know where VLMs fail: black seat belt on black shirt, luggage behind seats, low light, occlusion | Target transforms at these → failure rate ↑ | no | |
| [1] §5.1 | Neural style transfer (VGG fine-tuned on 300 sims + 1 real) | FID 159.5 → 151.9, KID 0.175 → 0.15; agreement +2.6% | no | cheap realism baseline |
| [1] §5.1 | NanoBanana, GPT-Image-1, Cosmos/ControlNet, inpainting **broke semantics** (arms moved, viewpoint shifted) | warning: validity risk of diffusion | no | |
| [2] Lambertenghi & Stocco (ICST 2024) | Realism metrics (13) don't consistently track task behaviour; task-specific perception metric correlates better | choose realism tricks with the official metrics in mind | no | |

## [1] Sorokin, Yang, Friedl, Stocco — Search-based Testing of VLMs for In-Car Scene Understanding (ASE 2026 Industry, arXiv:2607.02300)

File: `Sorokin2026_ISU-Test_arXiv2607.02300.pdf`. Code: `Competition Info & Starter Files/ISU-Test/`.

- ISU-Test renders cabin scenes in Blender from a feature vector and searches (GA, NSGA-style; mutation of single
  features, crossover) for failing scenes; compared with random search (RS). This is how the dataset was produced.
- Systems tested: GPT-5-Chat, Gemini-2.5-Flash, MoonDream2, two BMW industrial prototypes (ISU, ISU-Flash).
- VQA oracle: fail if any feature wrong (threshold 1.0); weighted variants use weights 0.05 (gender, emotion, cola
  bottle/can) and 0.10 (phone, seat belt, luggage, child seat/orientation/child).
- **Failure rates (VQA, threshold 1.0, ISU-Test / RS): GPT-5 88/72 %, Gemini 60/38 %, MoonDream2 100/100 %,
  ISU 67/37 %, ISU-Flash 62/30 %.** MoonDream2 fails on essentially every scene against labels. For Track A the oracle
  is different (generated vs real photo answers, see CLAUDE.md §3), but expect Moondream to be noisy: measure its
  run-to-run consistency and the baseline failure rate of untouched renders before claiming gains.
- Diversity: CLIP embeddings → k-means clusters → coverage and entropy (Track A uses mean pairwise CLIP distance instead).
- Sim vs real (RQ3): 53 reconstructed scenes, 89% agreement. Robust: emotion, phone, gender. **Weak: luggage in the
  back (occluded by front seats) and belted driver in black shirt (black belt invisible)**.
- Industrial system non-determinism: >90% consistency across repeats.
- §5.1 transforms: NST improved realism a little (FID 159.5 → 151.9, KID 0.175 → 0.15). VLM/diffusion editors
  (NanoBanana, GPT-Image-1, NVIDIA Cosmos/ControlNet, inpainting) **did not preserve geometry/semantics** in their
  preliminary tests. Lesson for us: a diffusion pipeline must be strongly structure-conditioned and masked, and
  validity measured per image.
- Construct-validity note: phone-holding is animated, not physical → hand/phone regions look synthetic.

Implications for Track A:
1. Failures that matter = the VLM changes its answer between real photo and our image. Lowering visibility of belts
   (colour/contrast close to clothing), darkening the rear seats, adding texture clutter around small objects are
   targeted ideas — but must not make the object invisible (validity).
2. Realism gains are small with classic methods; big FID drops need generative models, which risk validity.
3. Expect large variance with only 60 executed scenes: use repeats and two VLMs.

## [2] Lambertenghi & Stocco — Assessing Quality Metrics for Neural Reality Gap Input Mitigation in Autonomous Driving Testing (ICST 2024, arXiv:2404.18577)

File: `Lambertenghi2024_I2I-quality-metrics_arXiv2404.18577.pdf`. Replication: https://github.com/ast-fortiss-tum/i2i-quality-metrics-study

- Evaluates pix2pix and CycleGAN sim→real translation for vehicle detection and lane keeping, with 13 image-quality
  metrics (FID, KID, IS, Wasserstein, texture/GLCM, perceptual, etc.) — the realism metric family used by the Track A
  evaluator.
- Findings: I2I effectiveness is task-dependent; existing metrics don't consistently align with downstream behaviour;
  a task-specific fine-tuned perception metric correlates better.
- For us: the realism objective is these distribution metrics against 60 real photos (small sample → noisy FID/KID).
  Global colour/noise/blur statistics matching the real camera (1920×1080 photos, phone-camera look) may move them
  cheaply; check each metric's direction in `track_a_metrics.py`.
