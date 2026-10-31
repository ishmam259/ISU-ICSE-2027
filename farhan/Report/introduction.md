# 1 Introduction

*Draft 1, 2026-10-31. Owner: Ishmam Tahmid. Numbers are from the sections cited; failures are Qwen2.5-VL-3B (fp32,
official evaluator) on the published real photographs 0-29 unless stated. `TODO` marks references not yet checked
against the source.*

Cars now watch their own cabins. A camera above the windscreen tells the car whether the driver wears a belt or holds a
phone, whether a child seat faces backwards, whether someone is in the back. Vision-language models (VLMs) are an
attractive way to read such scenes, because one model can answer every question in plain language, and the ISU-Test
study of the organisers shows that open VLMs already answer most of them correctly on real cabin photographs (Sorokin
et al., ISU-Test). Testing them is the hard part. Real photographs of every combination of passengers, objects, clothing
and light cannot be staged, and a wrong answer on a safety feature (a belt reported fastened when it is not) is exactly
what a test must find.

Simulation is the natural answer, and the ISU-Challenge provides it: 1,060 Blender scenes of a car interior with exact
labels for 42 features and pixel-aligned depth, edge and instance-segmentation channels, 60 of them paired with a
photograph of the same scene rebuilt in a real car. But a simulator brings the *reality gap*. A clean render does not
look like a cabin camera image, so a VLM's mistake on a render may be the render's fault, and its correct answer may not
survive real light, real noise and real fabric. Track A of the challenge therefore asks for a translation: turn each
render into an image that looks like a real camera image and makes VLMs fail, **while the render's labels stay true**.
The submissions are ranked on four objectives at once (failure rate, realism, diversity and generation time) and must
pass a validity check: an image that adds, removes, moves or reshapes anything the labels describe does not count.

These goals pull against each other. Making an image more realistic tends to make a VLM *more* right, because the model
was trained on real images (we measured this repeatedly, section 5). Edits that do make it fail, such as heavy darkening,
noise or compression, push the image away from the real photographs and, past a point, erase the very structure the
labels describe. And the generative models that produce the most realistic images do not keep that structure: the
ISU-Test study found that image-editing and diffusion models (NanoBanana, GPT-Image-1, Cosmos) turned heads, moved arms
and shifted the viewpoint, and we saw the same with an instruction-based editor that invented passengers in 2 of 40 edits
(section 4.6). The work in this paper is about holding all four objectives without giving up validity.

**Approach.** Our generator is built in four layers (section 4). A camera model fitted from the render/photo pairs
reproduces the real camera's tone curve, vignetting, noise and compression; a teacher, structure-locked diffusion (Stable
Diffusion 1.5 with canny and depth ControlNets, label-critical regions restored from the render), adds real textures; a
one-pass student U-Net distilled from the teacher makes it fast and deterministic; and an adversarial fine-tune against
the real photographs, after a differentiable copy of the camera model and with content-matched patches (after Richter
et al.'s *Enhancing Photorealism Enhancement*), closes most of the remaining gap. On top of it sit appearance-only
attacks within the organisers' ruling on what may change (section 5): the driver's light shirt becomes dark, black on
scenes with a belt, so the belt loses contrast; and each scene gets its own cabin light level, side falloff and colour
temperature. Everything is seeded by the scene name, nothing queries a VLM at generation time, and the whole submission
runs offline in the organisers' container at 0.43 s per scene for 1,000 scenes on a laptop GPU (section 8).

**What we found.** On the 30 published real photographs our images are far closer to the real ones than the renders
(KID 0.134 to 0.099, FID 135.2 to 119.5) while keeping the scene structure (SAM IoU 0.697; our own mask check flags 2 of
the 30, and 74 of 1,000 overall, against 26 belt flags on the untouched renders), and Qwen-3B fails on 27 of the 30
scenes, against 26 for the renders. That last comparison is the honest summary of the attack side: on the evaluator's
VLM, a realistic translation keeps the failure rate of the renders rather than raising it, and across eight judge models
from six families our images fail about as often as the renders do (section 3.8.3). The edits that raised failures
further, found by a search over sixteen settings scored by six judge families, doubled KID and broke the structure check
(section 5.3). The one attack that carries across model families is the dark shirt under a black belt, the case the
ISU-Test study had already singled out. Along the way we found that the evaluator itself needs care before its numbers
mean anything: the 3B judge invents failures in half precision, flips its answer on 5-11 of 43 scenes for invisible
pixel changes, and the official structure score barely separates valid edits from invalid ones (section 3).

**Contributions.**

1. A structure-preserving sim-to-real generator for in-cabin scenes: camera model, ControlNet teacher with protected
   regions, distilled one-pass student and an EPE-style fine-tune with a differentiable camera, fitted only on the
   published photographs, deterministic and fast enough that container start-up is a large part of its run time
   (sections 4 and 8).
2. A record of which appearance attacks make VLMs fail on these scenes and which do not, including the negative results:
   camouflage, relighting, texture, a judge-panel search over light, noise and compression, wider variation and
   baby-seat recolouring (section 5).
3. An evaluation protocol for this track: a deterministic full-precision judge, flip confirmation against the judge's own
   noise, a mask-based validity check that replaces the official structure score as our gate, and transfer checks on
   larger and other VLMs (section 3, with section 7 on validity).
4. Everything needed to reproduce it: pinned model revisions and licences, seeds, weight hashes, a tested Docker build
   and a script that re-checks the submission on a new dataset release (sections 4.9 and 10).

**Outline.** Section 2 describes the task and the data, section 3 the evaluation protocol, section 4 the generator and
section 5 the attacks. Section 6 gives the results, section 7 the validity analysis and section 8 efficiency. Section 9
discusses the limitations: 30 published photographs, a brittle 3B judge and an unseen industrial VLM at the end.

## References

- Sorokin, Yang, Friedl, Stocco. *Search-based Testing of Vision-Language Models for In-Car Scene Understanding*
  (ISU-Test), ASE 2026 Industry, arXiv:2607.02300.
- Richter, AlHaija, Koltun. *Enhancing Photorealism Enhancement*, IEEE TPAMI 45(2):1700-1715, 2023,
  doi:10.1109/TPAMI.2022.3166687 (verified 2026-10-31, section 4).
- Baresi, Hu, Stocco, Tonella. *Efficient Domain Augmentation for Autonomous Driving Testing Using Diffusion Models*,
  ICSE 2025, arXiv:2409.13661. `TODO` verify; cite in related work (diffusion domain augmentation with a
  segmentation-based validator, the closest design to ours).
- Riccio, Tonella. *When and Why Test Generators for Deep Learning Produce Invalid Inputs: an Empirical Study*, ICSE 2023,
  arXiv:2212.11368. `TODO` verify; cite for validity of generated test inputs.
- Lambertenghi, Stocco. *Assessing Quality Metrics for Neural Reality Gap Input Mitigation in Autonomous Driving
  Testing*, ICST 2024, arXiv:2404.18577 (realism metrics; see section 3).
- Zhang, Rao, Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models* (ControlNet), ICCV 2023. `TODO`
  verify.
- Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022 (Stable Diffusion). `TODO`
  verify.
