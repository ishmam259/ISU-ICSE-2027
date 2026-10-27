# ISU-Challenge Track A: Where We Stand

As of 2026-10-18 · Farhan Tahsin Khan

## TL;DR

We compete in Track A of the ISU-Challenge (ICSE 2027): we turn fake, computer-rendered car-interior images into realistic photos that trick AI vision models into wrong answers, without changing what is actually in the scene. Our best clean pipeline (v3e_div) fools our main judge model on 53 of 60 scored scenes, against 50 of 60 for the untouched renders. The biggest open risk: other AI models are not fooled more by our images than by the plain renders, and the final judge is an unseen industrial model. Submission is due **27 Nov 2026**; the paper is due **4 Dec 2026**.

## What the competition is

Car makers (BMW is involved) use vision-language models (VLMs: AIs that look at an image and answer questions) to check what is happening inside a car. Is the driver wearing a seat belt? Holding a phone? Is there a baby seat? The challenge asks: can we generate test images that make these models fail? That exposes their weak spots.

- **Team:** IUT_event_horizon (Ishmam Tahmid, leader; Farhan Tahsin Khan).
- **Our track:** Track A, test generation. (Track B builds the answering model; Ishmam explores it on the side.)
- **What we get:** 1,060 simulated car-interior images made in Blender (960×540), each with labels (42 features such as belt, phone, passengers), segmentation masks, edge maps and depth maps. 60 of them (all in a garage, driver only) also have a **real photo** of the same scene.
- **What we must produce:** one realistic image per simulated image, same size, framing and viewpoint, plus the time each took, plus reproducible code.
- **The hard rule:** we may change only **appearance**: lighting, textures, clothes, shirt colour, environment. We may not add, remove, move or reshape people or objects. The organiser (Lev) confirmed 20 features that must keep their true value: belts, phone, passengers and their head angles, bottle/can, suitcase, baby seat and baby.
- **Deadlines:** submission 27 Nov 2026 (single final submission); solution paper 4 Dec 2026.
- **Compute:** Kaggle 2× T4 GPUs (~30 GPU-hours per week per account). Final speed is re-measured by the organisers on an L40S GPU.

## How we are scored

One pass/fail gate, then four goals. Teams are ranked by Pareto order: you rank high if no other team beats you on every goal at once. Ties are broken with weights failure 0.3, realism 0.4, diversity 0.3.

| Criterion | Goal | How it is measured, in plain words |
| --- | --- | --- |
| Validity (gate) | Must pass | A segmentation model (SAM) cuts the original and our image into regions; they must match. An image that changes the scene does not count, however well it fools the AI. |
| Failure rate | Higher | Only the 60 scenes with a real photo count. A VLM answers the questions on the real photo and on our image; if any answer differs, that scene "fails" (good for us). Our main judge is Qwen2.5-VL-3B; the final round adds an unseen industrial VLM. |
| Realism | Higher | Our images are compared with the real photos (FID, KID and similar; lower FID/KID = more realistic), against the renders' own score. |
| Diversity | Higher | How different the failing scenes are from each other, by their labels (Hamming) and by look (CLIP). |
| Efficiency | Lower | Seconds to generate each image. |

Two practical lessons: the judge model is brittle (invisible edits flip 5–11 scenes), so we treat differences under about 10 scenes as noise. And the official SAM check barely tells good edits from bad ones, so we built our own stricter mask check.

## What we have done so far

We went from studying the data (V0, 12–13 Oct) to a series of improving generators (V1, 13–17 Oct). We have a validated candidate, but no submission yet.

1. **Studied the data (V0).**
    - The 60 scored scenes differ from the other 1,000: all garage, never a passenger, only 3 real drivers.
    - Real photos are brighter (the real camera auto-exposes), about 2.7× more saturated and warmer, with blown-out windows.
    - Key insight: **a black belt on a black shirt is nearly invisible in real photos.** That makes it an attack lever, since shirt colour may change.
2. **Built tools to check our own work.**
    - A decoder for the segmentation masks (masks_v2). The first version confused the driver with the baby seat in 450 scenes; now fixed.
    - Our own validity check. It separates truly broken images from valid ones far better than the official check (AUC 0.986 vs 0.63).
    - A shared scoring template on Kaggle that runs the official evaluator.
3. **Measured the baseline.** Untouched renders already fool Qwen on 50 of 60 scenes. That is the bar to beat.
4. **Tried classical image edits (Farhan).** A camera model (`camera_v2`: colour, exposure, lens) plus targeted edits (shading, relighting, fabric textures). These gave our most realistic images (FID 116.9, KID 0.105) but did not raise the failure rate.
5. **Built a learned sim-to-real pipeline (Ishmam).** A fast "student" network (versions v3c → v3d → v3e) turns renders into photo-like images and adds attacks such as darkening the shirt under the belt. It reaches 53/60 while passing our validity check on all 60 scenes.
6. **Tested other AI judges** as stand-ins for the unseen industrial model: InternVL3 (8B/14B/38B), LLaVA-OneVision, Pixtral, Gemma 3, Llama 3.2. Most are fooled about as often by the plain renders as by ours. The belt attack does carry over to Llama (belt errors 8 → 16).
7. **Track B side work (Ishmam).** A classifier plus InternVL3-2B answers the questions on real photos with 96.9% feature accuracy.

## Current best results

v3e_div is our lead candidate: the best failure rate among images that pass our validity check on all 60 scenes. All numbers are on the 60 scored scenes.

| Pipeline | Fooled Qwen-3B (of 60) | Passes our validity check | FID (lower = more real) | KID | Speed (s/image) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Untouched renders | 50 | 60/60 | 133.2 | 0.136 | 0 | Baseline |
| camera_v2 (classical) | 50 | 60/60 | 124.2 | 0.114 | 0.37 | Fallback |
| v11 relight edit | lower than camera_v2 | yes | **116.9** | 0.107 | ~1.5 | Most realistic, fools less |
| v3c (student) | 54 | flagged on some scenes | 120.0 | 0.117 | **0.15** | Most gains on doubtful scenes |
| v3d_div (student) | 51 | 60/60 | 119.3 | 0.113 | ~0.2 | Previous lead |
| **v3e_div (student)** | **53** | **60/60** | ~120 | 0.114 | ~0.2 | **Current lead** |
| v3e_noise50 (adds grain) | 51–55 | 59/60 | 119.8 | 0.109 | ~0.2 | No real gain, dropped |

The 51–55 spread for v3e_noise50 comes from two separate runs, which shows how noisy the judge is.

## Open risks and next steps

The main risk is that our gain is tied to one judge model.

- **Transfer to the unseen judge:** our images beat the renders on Qwen, but not clearly on most other VLM families (InternVL3-14B is the exception, +5). The final industrial VLM may behave like the others.
- **Validity:** some of v3c's extra failures sit on scenes our checker flags (suitcase, phone, belt). We prefer the clean v3e_div until that is settled.
- **Noise:** with the judge this brittle, small differences (1–3 scenes) between pipelines are not proof of progress.
- **Next:** pick the final pipeline, generate and validate all 1,060 images, ask the organisers the submission time zone, and write the paper as we go.

**Glossary.** *Render:* the computer-generated image. *VLM:* an AI that answers questions about images. *Failure:* the AI's answer on our image differs from its answer on the real photo. *FID/KID:* realism scores, lower is better. *SAM:* the model that checks the scene's structure is unchanged.
