# ISU-Challenge Track A: A Detailed Guide

As of 2026-10-21 · Team IUT_event_horizon (Ishmam Tahmid, Farhan Tahsin Khan)

This guide explains the competition, how it is scored, how our image generator works, and every experiment we ran, in plain language. Technical words are explained the first time they appear; a glossary sits at the end.

---

## Part 1: The competition

### 1.1 The big picture

Modern cars use AI to watch the cabin: is the driver wearing a belt, holding a phone, is there a baby seat? The AI doing this is a **vision-language model (VLM)**: you show it a picture, ask questions in plain English, and it answers.

Testing such a system on real photos is slow and expensive, so car makers use **simulation**: a 3D program renders thousands of car interiors. But an AI that works on clean renders may still fail on real, messy photos.

The **ISU-Challenge** (part of the ICSE 2027 software engineering conference, with BMW involved) asks teams to turn simulated images into realistic test images that **make these AIs fail**. Each failure is a weak spot found before it reaches a real car.

There are two tracks:

- **Track A, test generation (ours):** build the images that try to break the AI.
- **Track B, scene understanding:** build an AI that answers correctly. Ishmam explores this on the side; we did not enter it.

### 1.2 What we are given

The dataset (from Hugging Face, `ISU-Test/isu-challenge-dataset`, MIT licence) holds 1,060 scenes. For each scene:

| Item | What it is |
|---|---|
| Rendered image | A 960×540 picture of a car interior made in Blender |
| Labels | 42 facts about the scene, e.g. "driver wears belt: yes", "phone: no", "baby seat: rear-facing" |
| Segmentation mask | A colour-coded image showing which pixel belongs to which object (driver, belt, seat...) |
| Edge map (canny) | Outline drawing of the scene |
| Depth map | How far each pixel is from the camera |

For **60 scenes** (numbered 00000–00059), the organisers rebuilt the scene in a real car and took a **real photo**. These 60 are the heart of the scoring.

The 60 photographed scenes are unusual: all in a garage, never a passenger, only three real people as drivers. The other 1,000 cover city, highway, nature and countryside, with passengers about half the time.

### 1.3 What we must deliver

- One generated image per rendered image (1,060 in total), same size, framing and viewpoint.
- `generation_times.json`: how long each image took.
- Reproducible code: anyone must be able to rerun it and get the same result.
- **Deadlines:** submission **27 Nov 2026** (one final submission only); solution paper **4 Dec 2026**.

### 1.4 The golden rule: change how it looks, never what is in it

**Allowed:** lighting, textures and materials, the environment outside the window, people's appearance and clothing (including shirt colour).

**Not allowed:** adding, removing, moving or reshaping any object or person; cropping, rotating or mirroring the picture.

Why it matters: the easy way to "fool" an AI is to cheat. Erase the belt and the AI says "no belt", but that is a broken test, not an AI failure. The organiser (Lev) confirmed by email that these **20 features must keep their true value**: driver phone, all seat belts, all passengers and their head angles, phone/bottle/can on the co-driver seat, suitcase (and its location and pose), baby seat (and its orientation), and baby. Everything else (emotion, gender, clothing, lighting, environment) may change.

---

## Part 2: How we are scored

### 2.1 The gate: validity

Before anything else counts, each image must be **valid**. The organisers run **SAM** (a model that cuts any image into regions) on the render and on our image, and the regions must line up. An image that changes the scene's structure scores nothing.

### 2.2 The four goals

| Goal | Better when | In plain words |
|---|---|---|
| **Failure rate** | Higher | On the 60 photographed scenes, the AI answers the questions on the **real photo** and on **our image**. If any answer differs, the scene counts as a failure (good for us). |
| **Realism** | Higher | Statistical scores (FID, KID and others) measure how close our images look to the real photos. Lower FID/KID means more realistic. |
| **Diversity** | Higher | How varied our failures are: in which facts fail (Hamming distance) and in how the images look (CLIP distance). |
| **Efficiency** | Lower | Seconds per image. Re-measured by the organisers on an L40S GPU. |

### 2.3 How teams are ranked

Teams are ranked by **Pareto order**: you rank high if no other team beats you on all goals at once. Ties are broken with weights: failure 0.3, realism 0.4, diversity 0.3. So winning one goal and ignoring the rest does not work.

### 2.4 Important details that are easy to miss

- **The "truth" is the AI's answer on the real photo, not the label.** If the AI is already wrong on the real photo, and our image makes it give a different answer, that still counts as a failure. We call that an *anti* failure, and a failure where the AI is right on the photo but wrong on ours a *genuine* failure. Genuine ones are the honest, valuable kind.
- **Only 60 of our 1,060 images drive the failure rate.** The rest still count for realism, validity and speed.
- **The final judge is unseen:** the organisers add an industrial VLM nobody has access to. Our test judges are stand-ins.
- **Our main judge is Qwen2.5-VL-3B** (decided after Farhan spoke with the organisers). Moondream2, the starter kit's default, is a secondary check only.

---

## Part 3: Our setup and the lessons that shaped it

### 3.1 Compute

- **Kaggle:** two T4 GPUs (16 GB each), about 30 GPU-hours per week per account, 12-hour sessions. All heavy runs happen here.
- **Local laptop:** RTX 3050 (4 GB), for small smoke tests only.

### 3.2 Lessons about the judge (learned the hard way in V0)

1. **Run Qwen at full precision (fp32).** At half precision it returned "!!!!" on 17 of 60 real photos, which the scorer counted as fake failures.
2. **Always build the question prompt from all 1,060 label files**, even when only scoring 60; that is how the official scorer does it.
3. **Qwen is deterministic** (same image, same answer), so we cache its answers on the real photos and save time.
4. **But Qwen is brittle:** changes invisible to a human flip 5–11 of 43 scenes. So **a difference of fewer than ~10 scenes is noise.** To deal with this we "confirm" each flip: we nudge the image very slightly (jitter) and check that the flip survives.
5. **Moondream is not repeatable** across Kaggle sessions, so we only compare its numbers within one run.

### 3.3 Our own validity check

The official SAM check barely separates good edits from broken ones. We tested it on deliberately broken images (erased suitcase, belt painted to shirt colour, shifted driver) versus harmless ones (blur, noise, colour change): it scored an **AUC of 0.63**, where 0.5 is a coin flip. Even simple colour matching makes its score look bad.

So we built our own check (`Scripts/validity_check.py`), using the segmentation masks: it checks that the driver's outline, the belts and the objects are still there and visible. It scores **AUC 0.986**, catching 86% of broken images while wrongly flagging only 2% of good ones. Later (v2, "lev2026 rule") we adapted it to the organiser's ruling: the driver's outline must stay, belts must stay visible against their new surroundings, and the phone is checked by eye (the organisers' phone mask turned out to be a fixed blob near the ear, not the real phone).

### 3.4 Decoding the masks

The provided segmentation images are blurred at the edges and colour-shifted, so we wrote a decoder (`Scripts/seg_decode.py`). The first version (masks_v1) mixed up the driver and the baby seat in 450 of 1,060 scenes; **masks_v2** fixed this, with zero sanity errors and all 60 scored scenes checked by eye. Every later experiment uses masks_v2.

### 3.5 How we decide if a new version is better

For each new generator we compare against a reference on the 60 scenes:

- **D+** = confirmed new failures; **D−** = confirmed lost failures; **net** = D+ minus D−.
- **Keep rule:** net at least +3 **and** D− at most 2, with the gains on scenes that pass our validity check.
- We also track how many flips are genuine versus anti.

---

## Part 4: How our generator works

### 4.1 The idea

We do not draw new images from scratch. We build a **translator**: it takes each render and makes it look like a real camera photo, while the scene's content stays locked. On top, it adds honest **attacks**: appearance changes aimed at the AI's weak spots.

### 4.2 The current pipeline (v3e, built by Ishmam)

```
render ─► attacks ─► student network ─► low light ─► camera model ─► final image
          (dark shirt) (makes it look real)            (camera "look")
```

1. **Masks.** Our masks_v2 decoder finds the driver, shirt, belt, phone, baby seat and so on. They decide what may be painted and what is protected.
2. **Attacks.** The main one: **darken a white shirt to near-black**, so a black belt becomes hard to see. This copies what we saw in real photos (black belt on black shirt is nearly invisible). It avoids the face and skin. Each scene also gets small, seeded variations so the images are not all alike.
3. **Student network.** A small neural network (a U-Net) makes the render look photographic in one quick pass. It looks at the image plus the edge and depth maps, which keeps the shapes fixed.
4. **Low light.** Varied, dimmer lighting per scene.
5. **Camera model.** Matches the colour and brightness of the real photos, adds a darker rim (vignetting), slight blur, sensor noise and JPEG compression.

Speed: **1,060 images in 189 s on one GPU (about 0.18 s per image).**

### 4.3 Where the student network came from

1. **Teacher (Pipeline 1).** A slow but strong method: Stable Diffusion 1.5 (Realistic Vision 5.1) repaints the image lightly, guided by the edge and depth maps through two ControlNets (add-ons that keep the structure fixed). Belts and objects are copied back from the render afterwards.
2. **Student (Pipeline 2).** A small network learned to copy the teacher's results on the ~1,000 unscored scenes. It is **about 10× faster** and gives the same result every time (good for reproducibility).
3. **Fine-tuning against real photos.** The student was then trained to look more like real photos 0–29 (a GAN, where a second network tries to tell real from fake), with penalties for adding red specks or changing protected areas.

### 4.4 Version history of the student

| Version | What changed |
|---|---|
| v1 | First student, copies the teacher |
| v2 | Plain GAN fine-tune: made realism worse, dropped |
| v3 / v3b | Better GAN fine-tune (EPE-style); removed LED specks from real photos |
| **v3c** | Penalty against new red, protected regions |
| **v3d** | Skin-safe shirt mask, suitcase protected (no camouflage), per-scene variation |
| **v3e** | Whole-shirt mask built on our masks_v2 (fixes 772 scenes where the old decoder found no driver) |

---

## Part 5: The experiments, step by step

Each experiment has an id (E0.x for the data phase, E1.x for generators). Full rows are in `EXPERIMENTS.md`.

### 5.1 Phase V0: understanding the data and the judge (12–13 Oct)

| Id | What we did | What we found |
|---|---|---|
| E0.1 | Deep dive into the data | Real camera brightens images automatically; real photos are 2.7× more colourful; **black belt on black shirt is almost invisible in real photos**. Mask decoder finds 96% of labelled objects. |
| E0.2 | Built the scoring setup on Kaggle | Works. Failures mostly come from the AI being wrong on the **real photo** side. About 33 s per scene for Qwen. |
| E0.0 | Scored the untouched renders | "Doing nothing" already fails 80–87%. But 17 of those failures were a bug (half precision "!!!!"). |
| E0.2c / E0.2d | Switched Qwen to full precision, cached real-photo answers | Bug gone. **Official baseline: 50/60.** Most flipped facts: baby (34), baby seat orientation (20), baby seat (20), phone (16). |
| E0.3 / E0.3b | Tested the official SAM check on broken vs harmless edits | It cannot tell them apart (AUC 0.63): it ignores an erased phone but punishes JPEG. **We need our own check.** |
| E0.4 / E0.4b | First complete submission: camera matching (camera_v2) | More realistic (FID 124 vs 133), no failures lost, slightly more diverse. Colour matching alone drags the SAM score down. |
| E0.5 | Regression test of the shared scoring template | Pass: reproduces earlier results exactly. Our validity check reaches AUC 0.986. |

### 5.2 Phase V1, part 1: classical edits by Farhan (13–14 Oct)

We tried simple, fast, safe edits inside masked regions, on top of camera_v2.

| Id | Edit | Result |
|---|---|---|
| E1.0-ref | camera_v2 as the reference | 50/60, FID 124; same pixels on Kaggle and locally. |
| E1.0 shade | Realistic shading | Best realism of V1 (FID 118.4, KID **0.105**) but **loses** failures: realistic light makes the AI more right. Dropped. |
| E1.0 glare | Window glare | No effect. Dropped. |
| E1.0 fabric | Fabric textures on seats | At strength 0.4 the closest to a win: 3 genuine new failures on baby/baby seat, but not enough. Dropped. |
| E1.0-shirt | Colour-based shirt darkening | **Invalid**: painted blotches on arms and darkened faces. Parked; needed a proper clothing mask. |
| E1.1 relight | Light from the right window, cool tone | **Best FID of anything (116.9)**, but loses failures. A realism layer, not an attack. Dropped. |
| E1.6 | Qwen-7B as a second judge | Works (no parse errors) and is less saturated (36/60 vs 50/60), but expensive (2.2 GPU-h per run). Used sparingly. |

**Lesson:** making images more realistic tends to make the AI *more* accurate. Realism and failure rate pull against each other, so realism edits alone are not attacks.

### 5.3 Phase V1, part 2: checking Ishmam's student pipelines (14–17 Oct)

| Id | What we checked | Result |
|---|---|---|
| E-v3c-3a | Our validity check on v3c | Flags: phone edges smeared (11), suitcase blending into seat (7), belts (3). |
| E-v3c-3b | v3c failure rate (full precision) | **54/60** (net +7 over camera_v2), but **6 of its 8 confirmed gains sit on scenes our check flagged**. Not clean. |
| E-v3c-3c | v3c on Qwen-7B | Only 27/60 vs camera_v2's 36/60: **v3c's failures do not transfer** to a stronger AI. |
| E-v3c-4 | Fabric edits stacked on v3c | Lose failures. No classical edit helps on top of v3c. Task closed. |
| E1.7-mask | Validity check v2 (organiser's ruling) on 4 generators | Found that the organisers' phone mask is a fixed ear blob, so all phone flags were false alarms. v3d_div passes 60/60. |
| E1.7-transfer | Which flips carry over from 3B to 7B? | **Only the seat belt (yes→no) genuinely transfers.** Attack priority: belt via dark shirt, then suitcase, then baby. |
| E1.7-v3d | v3d_div and v3cA_div vs camera_v2 | v3d_div is fully clean and all 8 gains are on clean scenes (net +3), but lost 5 (rule allows 2). v3cA_div has the best diversity but 3 gains on flagged scenes. |
| E1.8-shirt | Audit of the v3d shirt mask on all 1,060 | Face-safe and stays on the driver, but patchy (arm and neck painted, white patches). A risk if humans review it. |
| E1.8-noise50 | Film grain on v3d | Grain adds mostly **anti** failures (not genuine) and loses a genuine belt gain. Dropped. |
| E1.9-mask | Validity check on v3e | v3e_div passes **60/60**. |
| E1.9-v3e | v3e_div vs v3d_div | **53/60**, tied with v3d_div within noise; cleaner shirts. **Chosen as the candidate.** |
| E1.9-v3e-noise50 | Grain on v3e | Loses 3 genuine belt gains. Grain is out for good. |
| E1.9-shirt | Shirt audit on v3e | All 27 painted scored scenes look clean by eye: whole shirt, belt visible, no patches. Some unscored sunlit scenes paint the lap too. |

### 5.4 Other judges (Ishmam, 15 Oct)

To guess how the unseen industrial AI might behave, we scored the renders, v3d_div and v3e_div with seven other AI families (failures out of 60):

| Judge | Renders | v3d_div | v3e_div |
|---|---|---|---|
| InternVL3-8B | 54 | 52 | 52 |
| LLaVA-OneVision-7B | 21 | 23 | 26 |
| Pixtral-12B | 39 | 36 | 39 |
| Gemma 3 12B | 48 | 48 | 43 |
| Llama 3.2 11B | 36 | 34 | 35 |
| InternVL3-14B | 33 | 38 | 38 |
| InternVL3-38B | 40 | 39 | 36 |

**Most judges are fooled about as often by the plain renders as by ours.** Good signs: InternVL3-14B is clearly fooled more (+5), and on Llama the belt mistakes double (8 → 16), so the dark-shirt attack does transfer.

### 5.5 Tried and rejected

- **Qwen-Image-Edit** (an instruction-following image editor): best realism we measured (KID about 0.08–0.09), but slow and it changed scene content.
- **Pipeline 1 (the diffusion teacher) as the final method:** good, but ~10× slower than the student.
- **Plain GAN fine-tune (student v2):** worse realism.
- **Suitcase camouflage:** the suitcase is a protected fact and it added no failures.

---

## Part 6: Where we stand

### 6.1 Scoreboard (60 scored scenes)

| Pipeline | Fooled Qwen-3B (of 60) | Passes our validity check | FID ↓ | KID ↓ | Seconds per image |
|---|---|---|---|---|---|
| Untouched renders | 50 | 60/60 | 133.2 | 0.136 | 0 |
| camera_v2 (classical) | 50 | 60/60 | 124.2 | 0.114 | 0.37 |
| v11 relight 0.35 | fewer than camera_v2 (net −2) | yes | **116.9** | 0.107 | ~1.5 |
| v3c | 54 | some scenes flagged | 120.0 | 0.117 | **0.15** |
| v3d_div | 51 | 60/60 | 119.3 | 0.113 | ~0.2 |
| **v3e_div (candidate)** | **53** | **60/60** | ~120 | 0.114 | ~0.2 |

### 6.2 Main lessons

1. **Realism and failure pull against each other.** More realistic images let the AI answer correctly.
2. **The seat belt is our best honest lever.** A dark shirt under a black belt is the one attack that transfers to other AIs.
3. **The judge is noisy.** We only trust confirmed changes of several scenes.
4. **Our own validity check matters.** The official one would have let broken images through.

### 6.3 Open risks and next steps

- **Transfer:** our gain is mostly on Qwen; the unseen judge may behave like the other families.
- **Human review:** some unscored sunlit scenes paint the lap along with the shirt.
- **Timing report:** the official scorer divides total time by 60, so it reports 17.7× our real per-image time; a question for the organisers.
- **Next:** finalise the pipeline, generate and check all 1,060 images, strengthen attacks that transfer (the belt), confirm submission details, and write the paper.

---

## Glossary

| Term | Meaning |
|---|---|
| Render | Computer-generated image from Blender |
| VLM | Vision-language model: an AI that answers questions about images |
| Qwen2.5-VL-3B / 7B | Our main judge AI (3B) and its bigger sibling (7B) |
| Failure | The AI's answer on our image differs from its answer on the real photo |
| Genuine / anti failure | Genuine: AI right on the photo, wrong on ours. Anti: AI was already wrong on the photo |
| D+ / D− / net | Confirmed gained / lost failures versus a reference, and their difference |
| SAM | Segmentation model used for the official validity check |
| Mask | An image marking which pixels belong to which object |
| FID / KID | Realism scores; lower means more like real photos |
| CLIP diversity | How different our failing images look from each other |
| ControlNet | An add-on that keeps an image generator faithful to edges or depth |
| Student / teacher | A small fast network trained to copy a big slow one |
| GAN | Training with a second network that tries to tell real photos from ours |
| fp32 / fp16 | Full / half number precision on the GPU |
| AUC | How well a check separates two groups; 1.0 perfect, 0.5 a coin flip |
