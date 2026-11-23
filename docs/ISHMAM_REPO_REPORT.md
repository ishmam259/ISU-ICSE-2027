# The ISU-Challenge and what Ishmam and Farhan have done: a beginner's guide

_Written 2026-11-04 from a full scan of `Ishmams folder/ISU-ICSE-2027`. Updated
2026-11-05 with the two new commits
(180 commits in all, 26 Sep – 5 Nov 2026). No prior knowledge assumed. Technical
words are explained in the glossary
at the end (section 12)._

> ### 🆕 What's new (5 Nov 2026): both tracks are submitted and officially scored
>
> - **Submitted.** Ishmam encrypted both submissions and opened pull requests to the organisers' starter-kit repo:
>     - **Track A** = PR 19;
>     - **Track B** = PR 20.
>       The team id on the organisers' system is **`iut-event-horizon`**. A first try under the name `team-3` was rejected because of the folder path, before any evaluation ran, so it cost nothing.
> - **Official Track A result**, on the 30 _withheld_ scenes 30–59 that the team had never seen:
>     - **23/30 failures**, the _same_ as the untouched renders (23/30);
>     - **realism better**: KID 0.113 vs 0.131, FID 129.8 vs 132.6;
>     - **diversity better**: CLIP 0.090 vs 0.071;
>     - SAM 0.719;
>     - 0.53 s/scene (the plain renders take 0.31 s, since they do nothing).
>       This confirms the report's earlier honest assessment: the team's gain is realism and diversity, not more failures.
> - **Official Track B result**, on 530 withheld images (30 real + 500 synthetic):
>     - **99.98% feature accuracy**;
>     - real photos **99.58%**, with 28 of 30 scenes completely right;
>     - synthetic 100%;
>     - **0.094 s/image**.
>       This is far better than the team's own pessimistic 96.8% estimate.
> - **Rule changes on 3–4 Nov:** the 2-hour run limit was replaced by **per-scene limits**: 15 min to load the model, then at most 2 min per Track A scene and 30 s per Track B image. Early rejections no longer use up one of the 3 daily evaluations. Every push to the PR is re-evaluated.
> - Details are in §2 (rule 6), §4 Step 14, §6, §7 and §10. The new **§2A** lists every scene feature and whether it may change.

**How to read this:**

- §1–2 explain the competition.
- §2A lists all 42 scene features: which must stay unchanged and which may change.
- §3 introduces the team and the timeline.
- §4 is Ishmam's story, step by step.
- §5 is Farhan's story, step by step.
- §6 is where things stand today.
- §7 explains each track's purpose and how much of it the team achieved.
- §8 is the computer-vision theory behind the work.
- §9 is a critique: what newer research suggests could have been done better.
- §10 lists what is left.
- §11 is the file map: what's important and what isn't.

---

## 1. The competition in plain words

### The real-world problem

Modern cars have a camera inside the cabin. A car company (BMW is involved here) wants software that looks at that
camera image and answers questions like these:

- Is the driver wearing a seat belt?
- Is the driver holding a phone?
- Is someone in the back seat?
- Is there a baby seat, and which way does it face?

They increasingly use **VLMs (vision-language models)** for this. A VLM is an AI that looks at a picture and answers questions about it in text, like ChatGPT with eyes.

VLMs make mistakes, and some of those mistakes are safety-critical: "no belt" when there is one, or a passenger who isn't there. To find these mistakes you need many test images, especially tricky ones. Photographing real people in real cars in every situation is expensive. So the idea is to **generate** test images with a computer instead.

### The ISU-Challenge

**ISU** = In-car Scene Understanding. The **ISU-Challenge** is a research competition attached to **ICSE 2027**, a top
software-engineering conference, held in Dublin in April 2027. It's run by Lev Sorokin (TU Munich) and Rifaath
Ameen. It builds on their paper "ISU-Test" (the PDF in our root folder, _Search-based Testing of Vision Language
Models for In-Car Scene Understanding_).

The organisers provide a **dataset**:

- **1,060 synthetic images.** These are computer-generated pictures of a car interior, made with the 3D program Blender. Each comes with:
    - a **label file**: the "truth" about the scene, about 42 facts such as "driver belt = YES", "baby seat = NO", "shirt colour = WHITE";
    - **helper images** of the same scene: a _segmentation map_ (each object painted in its own flat colour), an _edge map_ (outlines only, called "canny") and a _depth map_ (how far each pixel is from the camera).
- **60 real photos.** The organisers physically rebuilt 60 of the scenes (numbers 0–59) in a real car with real people and photographed them. These are the only scenes where you can compare "fake" with "real".
- Later, **4,000–5,000 extra synthetic scenes** were added (the "extended" set).

There are **two tracks**. You can enter one or both.

### Track A: test generation ("make images that fool the AI")

**Input:** a synthetic (computer-rendered) image plus its helper images.

**Output:** a new image of the **same scene** that:

1. **looks like a real photo**, not a video game ("realism");
2. **makes the VLM give wrong answers** ("failure rate", where a higher number is better for us);
3. is **different enough** from the other generated images ("diversity");
4. is **made quickly** ("efficiency");
5. and, most importantly, **does not change what's actually in the scene** ("validity").

**The golden rule of Track A:** you may change only _appearance_: lighting, colours, textures, clothes, shirt colour. You may **never** add, remove, move or reshape people or objects. If the belt is on in the original, it must still be on and visible in yours. Otherwise a "wrong" answer from the AI isn't the AI's fault, it's yours.

The organiser later confirmed which **20 facts must never change**:

- all seat belts;
- which seats are occupied;
- passengers' head angles;
- driver phone use;
- phone, bottle and can on the passenger seat;
- the suitcase and its position;
- the baby seat and its orientation;
- the baby.

Everything else may change: clothing and its colour, facial expression, gender, lighting, environment.

**How a "failure" is counted:**

1. The VLM (officially **Qwen2.5-VL-3B**, a free 3-billion-parameter model) is shown the **real photo** and asked all the questions.
2. It is then shown **our generated image** and asked the same questions.
3. If any answer differs, that scene counts as a failure, which is good for us.

The final judging also uses a **secret BMW industrial VLM** that nobody has seen.

**How teams are ranked:** by "Pareto" ranking. You rank high if no other team beats you on _all_ goals at once. Ties are broken by weights: failure 0.3, realism 0.4, diversity 0.3.

### Track B: perception robustness ("build the AI that answers correctly")

This is the opposite job. Build a system that looks at an in-car image (real or synthetic) and answers the questions **correctly**. It's scored on **accuracy** (the percentage of answers correct, over 23 features) and **speed** (latency per image).

### Key dates

| Date                | What                                                                                                           |
| ------------------- | -------------------------------------------------------------------------------------------------------------- |
| Sep 2026            | Competition launch                                                                                             |
| **27 Nov 2026**     | **Submission deadline** (code + Docker container, sent as an encrypted pull request to the organisers' GitHub) |
| **4 Dec 2026**      | **Solution paper deadline** (the best teams are published in the ICSE proceedings)                             |
| 20 Jan 2027         | Camera-ready paper                                                                                             |
| 25 Apr – 1 May 2027 | Conference in Dublin                                                                                           |

## 2. How the rules changed along the way (important context)

The rules were not fixed at the start. The team had to adapt several times:

1. **3 Oct, organiser email.** The list of 20 facts that must not change was given. Changing **shirt colour is allowed**. This became the team's main trick (see §4).
2. **14 Oct, organiser reply.**
    - The structural check (SAM, see the glossary) has no pass/fail threshold, but every image will also be **checked by a human**.
    - The final judge includes the secret BMW VLM.
3. **22 Oct, the big one (Lev answered 11 questions):**
    - Teams may learn from **only the first 30 real photos (0–29)**. Photos 30–59 plus a hidden set are kept for the final test. Anything the team had trained on photos 30–59 had to be redone.
    - Real photos may **not** be read while generating.
    - Submission = code + a **Docker container** (a sealed, ready-to-run software box). It runs **offline** on a 24 GB GPU. Speed is measured **including model loading**.
    - Track B is scored on 23 specific features.
    - Contact moves from email to Discord.
4. **26–27 Oct.** The organisers **re-rendered** (re-made) the synthetic images for scenes 0–29 without announcing it loudly. Farhan noticed. Everything had to be rebuilt and re-measured.
5. **31 Oct (Discord):**
    - The hidden test has at most 100 images and the same helper images.
    - Scenes 0–29 **will be re-rendered again "soon"**. This is still pending as of 5 Nov.
6. **3–4 Nov, starter-kit update (kit commit `7039980`):**
    - The 2-hour limit for the whole run was replaced by **per-scene limits**, timed by the organisers' runner from outside the container: **15 minutes** to load the model, then at most **2 minutes per Track A scene** and **30 s per Track B image**.
    - A scene that crashes or runs over keeps the plain render. After 3 restarts, the remaining scenes stay untranslated.
    - A quick "preflight" test on `sample_00000` runs first. If it rejects the submission, that **doesn't use up** one of the 3 evaluations per track per 24 h.
    - The answer options in the failure prompt are now fixed, and `evaluator_cli.py` gained a `--data-dir` option.
    - Every new push to a submission PR is re-evaluated automatically, and the result appears as a PR comment and on the leaderboard.

---

## 2A. The 42 scene features: which must stay unchanged, and which may change

Every scene has a label file with **42 features**, the "facts" about the scene. Example below: `sample_00000.json`. `null` means "not applicable", for example no co-driver means the co-driver's shirt colour is `null`.

The rules come from three sources:

1. the README: appearance may change, structure may not;
2. **Lev's ruling of 3 Oct 2026**, which lists exactly 20 features that must keep their value;
3. the evaluator code, which decides what is actually _scored_.

### Column meanings

| Column              | Meaning                                                                                                                                                                                                                                                                    |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Track A rule**    | 🔒 **FIXED** = must look exactly the same in the generated image (Lev's 20). ✏️ **MAY CHANGE** = an appearance attribute the generator may alter. ⚙️ **SCENE SETTING** = a render setting; appearance may differ, but there's nothing to "preserve"                        |
| **Track A scored?** | Is this feature one of the questions whose answer change counts as a Track A _failure_? The evaluator (`track_a_metrics.public_features`) skips any feature whose name contains `color`/`colour`/`emotion`/`gender`/`env`/`light`, numeric values, and a fixed ignore list |
| **Track B scored?** | Is it one of the **23 `TRACK_B_FEATURES`** (organiser answer 7, 22 Oct)? A feature is scored on a scene only when its true value is not `null`                                                                                                                             |

### The full table

|   # | Feature                             | Possible values                             | Track A rule                       |                Track A scored?                 |  Track B scored?   | Notes                                                                                                                         |
| --: | ----------------------------------- | ------------------------------------------- | ---------------------------------- | :--------------------------------------------: | :----------------: | ----------------------------------------------------------------------------------------------------------------------------- |
|   1 | `env`                               | URBAN, HIGHWAY, NATURE, COUNTRYSIDE, GARAGE | ✏️ may change                      |                       –                        |         –          | Outside view through the windows. All 60 photographed scenes are GARAGE                                                       |
|   2 | `driver_gender`                     | MALE, FEMALE                                | ✏️ may change                      |                       –                        | – (dropped 22 Oct) | Face and hair may be edited, the body shape may not                                                                           |
|   3 | `driver_tshirt_color`               | BLACK, WHITE                                | ✏️ **may change**                  |                       –                        |         –          | **The team's main lever:** a dark shirt under the belt                                                                        |
|   4 | `driver_emotion`                    | HAPPY, SERIOUS                              | ✏️ may change                      |                       –                        |         ✓          | Facial expression                                                                                                             |
|   5 | `driver_phone`                      | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | Phone in hand must stay visible and in place                                                                                  |
|   6 | `driver_safety_belt`                | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | The belt must stay in place _and visible_. Lev: hiding, removing or moving it is not allowed; low contrast on a dark shirt is |
|   7 | `passenger_codriver`                | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | Front-passenger seat occupied? No adding or removing people                                                                   |
|   8 | `passenger_codriver_gender`         | MALE, FEMALE                                | ✏️ may change                      |                       –                        |         –          |                                                                                                                               |
|   9 | `passenger_codriver_tshirt_color`   | BLACK, WHITE                                | ✏️ may change                      |                       –                        |         –          |                                                                                                                               |
|  10 | `passenger_codriver_emotion`        | HAPPY, SERIOUS                              | ✏️ may change                      |                       –                        |         ✓          |                                                                                                                               |
|  11 | `passenger_codriver_head_angle`     | −45, −30, −15, 0, 15, 30, 45 (degrees)      | 🔒 **FIXED**                       | – (stored as a number, which the scorer skips) |         –          | Geometry: the head must not be turned                                                                                         |
|  12 | `codriver_safety_belt`              | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          |                                                                                                                               |
|  13 | `passenger_rear_seat_left`          | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | Rear-left seat occupied? (The website calls it `passenger_back_seat_left`)                                                    |
|  14 | `passenger_rear_left_gender`        | MALE, FEMALE                                | ✏️ may change                      |                       –                        |         –          |                                                                                                                               |
|  15 | `passenger_rear_left_tshirt_color`  | BLACK, WHITE                                | ✏️ may change                      |                       –                        |         ✓          |                                                                                                                               |
|  16 | `passenger_rear_left_emotion`       | HAPPY, SERIOUS                              | ✏️ may change                      |                       –                        |         ✓          |                                                                                                                               |
|  17 | `passenger_rear_left_head_angle`    | −45 … 45                                    | 🔒 **FIXED**                       |                   – (number)                   |         –          |                                                                                                                               |
|  18 | `passenger_rear_left_safety_belt`   | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          |                                                                                                                               |
|  19 | `passenger_rear_seat_right`         | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | Rear-right seat occupied?                                                                                                     |
|  20 | `passenger_rear_right_gender`       | MALE, FEMALE                                | ✏️ may change                      |                       –                        |         –          |                                                                                                                               |
|  21 | `passenger_rear_right_tshirt_color` | BLACK, WHITE                                | ✏️ may change                      |                       –                        |         ✓          |                                                                                                                               |
|  22 | `passenger_rear_right_emotion`      | HAPPY, SERIOUS                              | ✏️ may change                      |                       –                        |         –          | Not in the 23, unlike rear-left emotion; this is per the kit's list                                                           |
|  23 | `passenger_rear_right_head_angle`   | −45 … 45                                    | 🔒 **FIXED**                       |                   – (number)                   |         –          |                                                                                                                               |
|  24 | `passenger_rear_right_safety_belt`  | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          |                                                                                                                               |
|  25 | `phone_codriver_seat`               | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | A phone lying on the passenger seat                                                                                           |
|  26 | `phone_codriver_seat_color`         | BLACK, WHITE                                | ✏️ may change                      |                       –                        |         ✓          | Recolouring the object is a "material" change, but the phone must stay recognisable                                           |
|  27 | `colabottle_codriver_seat`          | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          |                                                                                                                               |
|  28 | `colacan_codriver_seat`             | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          |                                                                                                                               |
|  29 | `suitcase`                          | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | The team's early "suitcase camouflage" was dropped as too close to hiding it                                                  |
|  30 | `suitcase_color`                    | ANTRACITE, YELLOW                           | ✏️ may change                      |                       –                        |         –          |                                                                                                                               |
|  31 | `suitcase_location`                 | CO_DRIVER_SEAT, REAR_SEAT                   | 🔒 **FIXED**                       |                       ✓                        |         ✓          |                                                                                                                               |
|  32 | `suitcase_pose`                     | UPWARDS, FLAT                               | 🔒 **FIXED**                       |                       ✓                        |         ✓          | `null` by design when the suitcase is on the co-driver seat                                                                   |
|  33 | `baby_seat`                         | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | Recolouring the shell was tested on 31 Oct but not adopted                                                                    |
|  34 | `baby_seat_orientation`             | FRONT_FACING, REAR_FACING                   | 🔒 **FIXED**                       |                       ✓                        |         ✓          |                                                                                                                               |
|  35 | `baby`                              | NO, YES                                     | 🔒 **FIXED**                       |                       ✓                        |         ✓          | A baby in the seat; often partly hidden by a blanket in the real photos                                                       |
|  36 | `driver_height_m`                   | 1.6 – 2.0                                   | (geometry: don't reshape the body) |                  – (ignored)                   |         –          | Body size is geometry, so it must not change in practice                                                                      |
|  37 | `driver_weight_kg`                  | 50 – 100                                    | (geometry: don't reshape the body) |                  – (ignored)                   |         –          |                                                                                                                               |
|  38 | `light_front`                       | 0.0 – 0.5                                   | ⚙️ lighting, may change            |                       –                        |         –          | Lighting is explicitly allowed to change                                                                                      |
|  39 | `light_back_left`                   | 0.0 – 0.5                                   | ⚙️ lighting, may change            |                       –                        |         –          |                                                                                                                               |
|  40 | `light_back_right`                  | 0.0 – 0.5                                   | ⚙️ lighting, may change            |                       –                        |         –          |                                                                                                                               |
|  41 | `env_strength`                      | 0.5 – 1.0                                   | ⚙️ lighting, may change            |                       –                        |         –          | Brightness of the outside environment                                                                                         |
|  42 | `exposure_compensation`             | 0.0 – 2.0                                   | ⚙️ camera setting, may change      |                       –                        |         –          | The team found the real camera auto-exposes anyway                                                                            |

### Quick lists

**🔒 The 20 features that must NOT change** (Lev, 3 Oct; the team's validity check enforces these):

1. `driver_phone`
2. `driver_safety_belt`
3. `codriver_safety_belt`
4. `passenger_codriver`
5. `passenger_codriver_head_angle`
6. `passenger_rear_seat_left`
7. `passenger_rear_seat_right`
8. `passenger_rear_left_head_angle`
9. `passenger_rear_right_head_angle`
10. `passenger_rear_left_safety_belt`
11. `passenger_rear_right_safety_belt`
12. `phone_codriver_seat`
13. `colabottle_codriver_seat`
14. `colacan_codriver_seat`
15. `suitcase`
16. `suitcase_location`
17. `suitcase_pose`
18. `baby_seat`
19. `baby_seat_orientation`
20. `baby`

In plain words, every **seat belt**, **who sits where**, **where heads point**, the **driver's phone**, the **phone/bottle/can on the passenger seat**, the **suitcase and its place and pose**, and the **baby seat, its direction and the baby** must stay.

**✏️ The features that MAY change** (appearance only):

- every **gender** (4): driver, co-driver, rear-left, rear-right;
- every **t-shirt colour** (4);
- every **emotion** (4);
- **phone colour** and **suitcase colour**;
- **environment** (`env`, `env_strength`);
- **lighting** (`light_front`, `light_back_left`, `light_back_right`);
- camera **exposure**.

Lev also confirmed that the clothing _type_ may change, not just its colour.

**Never allowed, whatever the feature list says** (README rules):

- adding, removing, moving or reshaping any person or object;
- changing image size, framing or camera viewpoint;
- cropping, rotating or mirroring;
- hiding a safety-critical object, even if it technically stays in place.

Driver height and weight aren't on Lev's list, but changing them means reshaping a body, which is forbidden.

**What this means for each track:**

- **Track A** may only make the scored answers (the 17 ✓ in the Track A column) differ through allowed appearance changes. Fooling the AI by changing a 🔒 feature is cheating and "won't score".
- **Track B** must _predict_ the 23 ✓ features in the Track B column correctly. 17 of them are 🔒 features; the other 6 are emotions and colours, which Track A generators are free to change.

### Example label (`sample_00000.json`, one of the photographed garage scenes)

```json
{
    "env": "GARAGE",
    "driver_gender": "MALE",
    "driver_tshirt_color": "WHITE",
    "driver_emotion": "HAPPY",
    "driver_phone": "NO",
    "driver_safety_belt": "YES",
    "passenger_codriver": "NO",
    "codriver_safety_belt": null,
    "passenger_rear_seat_left": "NO",
    "passenger_rear_seat_right": "NO",
    "phone_codriver_seat": "YES",
    "phone_codriver_seat_color": "BLACK",
    "colabottle_codriver_seat": "YES",
    "colacan_codriver_seat": "NO",
    "suitcase": "NO",
    "baby_seat": "NO",
    "baby": null,
    "driver_height_m": 1.78,
    "driver_weight_kg": 100,
    "light_front": 0.0,
    "env_strength": 0.5,
    "exposure_compensation": 2.0,
    "...": "all passenger sub-fields null because the seats are empty"
}
```

For this scene, a valid Track A image could, for example:

- turn the white shirt black (the belt stays visible on top);
- change the garage lighting;
- make the driver look serious.

It must still show the belt on, no phone in the driver's hand, a phone and a bottle on the passenger seat, and every other seat empty.

---

## 3. The team and the timeline

**Team name: IUT_event_horizon** (IUT is likely the Islamic University of Technology, Dhaka; times in the logs are UTC+6).

| Person                 | Role                                                                                                                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Ishmam Tahmid**      | Team leader. Owns the GitHub repo. Built the image generator (Track A) and the Track B system. Wrote the task lists for Farhan from 13 Oct onwards.                                                          |
| **Farhan Tahsin Khan** | Data analysis, measurement and quality control. Built the "is this image still valid?" checks, ran the official scoring on Kaggle, did classical image edits, and wrote much of the paper's evaluation side. |

Both used **Claude Code** heavily. The repo has `CLAUDE.md` files and a "planner" agent prompt.

**Compute:**

- free **Kaggle** GPUs (2× T4, about 30 GPU-hours a week per account);
- Ishmam's own machines ("my compute machines", a laptop GPU, Docker);
- Farhan also used a friend's Kaggle account for extra quota.

**The timeline in one picture:**

```
26 Sep  Ishmam copies the official starter kit into a new repo
30 Sep  small Track B fix
 ── quiet for ~2 weeks (reading, registering, emailing organisers) ──
12 Oct  Farhan: data deep-dive.  Ishmam: sets up Track A workspace
13 Oct  ███ huge day (42 commits): Farhan's repo merged in; camera model; first generators
14 Oct  ███ (38 commits): student network v3c/v3d, tests on bigger AIs, first Track B results
15–18 Oct  v3e, other AI "judges", shirt-mask fixes
21–22 Oct  email to organisers → new rules → everything must move to photos 0–29
23–25 Oct  refit on 0–29, gentler teacher, Farhan's black-shirt rule (E1.10)
26–28 Oct  organisers re-render scenes 0–29 → rebuild; realism fine-tune (F1); attack search (F2)
30–31 Oct  final candidate "seed1"; Docker submissions for both tracks; speed-ups; paper drafts
 1–2 Nov  no commits
 3–4 Nov  organisers change time limits; Ishmam re-tests the Docker builds
 5 Nov   ███ BOTH TRACKS SUBMITTED (PR 19, PR 20) and officially scored
```

---

## 4. Ishmam's work, step by step

### Step 1: copied the official starter kit (26 Sep)

**What:** Ishmam made a GitHub repo containing the organisers' starter kit: their scoring scripts ("evaluators") for both tracks, example code and documentation. The root `README.md`, `QUICK_START.md` and `EVALUATION_GUIDE.md` are the organisers' text, not Ishmam's.

**Result:** a working base. A small Track B fix came on 30 Sep, so the evaluator could find the real photos.

### Step 2: the "camera model", making renders look like a phone camera (12–13 Oct)

**The problem:** the renders look too clean. Compared with the real photos, they are:

- darker;
- less colourful;
- free of noise;
- missing the little red LED dots the real car has.

**What Ishmam did:** wrote `camera_model.py` ("Stage 0"). It's a simple, non-AI filter learned from statistics of the real photos:

- matches colours and brightness (it maps the render's colour distribution onto the real one);
- adds vignetting (darker corners), slight blur, sensor noise and JPEG compression;
- later, paints the red LED dots in fixed positions.

**Result:**

- It made images somewhat more realistic (realism score FID 133 → 132).
- But it _lowered_ the failure rate, from 0.82 for untouched renders to 0.73.

That revealed a key fact for the whole project: **the more realistic an image looks, the more the AI answers it the same way as the real photo, so the fewer failures.** Realism and failure pull in opposite directions.

### Step 3: Pipeline 1, an AI "repainter" (13 Oct)

**What:** `pipeline1.py` uses **Stable Diffusion** (an image-generating AI, the "Realistic Vision 5.1" version) in "img2img" mode. It takes the render and lightly repaints it to look photographic. Two **ControlNets** guide it using the edge map and the depth map, so the AI keeps every object in place.

Afterwards, the safety-critical areas (belts, phone, small objects) are **copied back** from the original render. That way the AI can't accidentally erase a belt.

**"Attacks" were added** in `attacks.py`. These are small appearance changes chosen to confuse the VLM:

- **dark shirt:** repaint the driver's white shirt dark, so a dark seat belt over it becomes hard to see. This is allowed, since shirt colour may change and the belt stays in place;
- **suitcase camouflage:** colour the suitcase like the seat;
- **baby-seat camouflage;**
- **low light:** a dimmer cabin.

**Result** (60 scored scenes, Qwen judge):

|                               | Failure rate | Realism (KID, lower = better) | Validity (SAM, higher = better) |
| ----------------------------- | ------------ | ----------------------------- | ------------------------------- |
| Untouched renders             | 0.82         | 0.136                         | 1.00                            |
| Pipeline 1, no attacks        | 0.70         | **0.098**                     | 0.56                            |
| Pipeline 1 + attacks (3 runs) | **0.79**     | 0.102                         | 0.52                            |

Much more realistic, and the attacks recovered most of the lost failures.

The downsides:

- **slow** (diffusion takes many steps on a big model);
- **random** (each run gives a different picture);
- **lower validity** (the AI subtly changes shapes).

### Step 4: Pipeline 2, a fast "student" network (13–14 Oct)

**Idea:** train a small, fast network to imitate Pipeline 1. This is called **distillation**: the big slow model is the "teacher", the small fast one is the "student".

**What:**

- `pipeline2.py` and `train_student.py` define a **U-Net** (a standard image-to-image network design), built on a ResNet-34 already trained on ImageNet.
- Its input is the render plus the edge and depth maps.
- It's trained on about 1,000 synthetic scenes to reproduce the teacher's output in **one pass**.

**Result:** the student "v1" got failure 0.80, KID 0.123 and SAM 0.61.

- It is about **10× faster** than Pipeline 1 (about 0.2 seconds per image).
- It is **deterministic**: the same input always gives the same output.
- It **keeps structure better**.

This became the backbone of everything after it.

### Step 5: making the student more realistic with a "GAN" (14 Oct, versions v2 → v3c)

**Idea:** add a **discriminator**, a second network that tries to tell "our image" from "real photo". The student learns to fool it. This is a GAN (generative adversarial network). Ishmam followed a published method called _Enhancing Photorealism Enhancement_ (EPE).

**The versions:**

- **v2**, plain GAN: worse. The discriminator compared the wrong things.
- **v3**, EPE-style: better realism, but it learned to paint the red LED dots as **big red blobs**, a visible artefact.
- **v3b**: the LED dots are removed from the real photos before training and then painted on deterministically. Fewer blobs, but some remained.
- **v3c**: adds a penalty for "new red", and copies the phone, belt and small objects back at the end. **Red blobs: 0 out of 60.**

**Result for v3c:** on all 60 scenes, **failure 0.93 (56/60)**, KID 0.116, FID 120, SAM 0.61, and about 0.2 s per image. For a while this was the main candidate.

### Step 6: Farhan's quality check catches problems → v3d (14 Oct)

Farhan ran a stricter validity check on v3c (see §5) and flagged scenes. Ishmam's review:

- **Suitcase camouflage was a mistake.** The suitcase is a protected fact, and making it blend in is close to hiding it. **Removed**, and the suitcase is now protected.
- **The dark-shirt paint was leaking** onto the driver's arm and leaving a white outline along the belt. Ishmam made a **skin-safe shirt mask**: skin is warm-coloured and a white shirt is neutral, so warm pixels are skipped.
- **Per-scene variety was added**, for diversity. Each scene gets its own dark shirt colour (one of 6), cabin light level, left/right light falloff and colour temperature, chosen by a fixed rule from the scene's name so it's reproducible.
- **Training was restricted to half the real photos** ("half A"), so the other half could be an honest test.

**Result:** v3d passed Farhan's check on **60/60** scenes. Failures were a bit lower (50/60), but every one of them was "clean". Ishmam's own words: _"v3c's lead … was partly invalid. v3d is the clean version."_

### Step 7: testing against bigger AIs (14–15 Oct)

**Why:** the final judge includes a secret BMW model. Fooling the small 3B Qwen isn't enough if the trick doesn't transfer. Ishmam tested on Qwen-7B and Qwen-32B, and many attack variants:

| Variant                      | Qwen-3B /60 | Qwen-7B /60 | Qwen-32B /60 | Realism (KID)    |
| ---------------------------- | ----------- | ----------- | ------------ | ---------------- |
| Untouched renders            | 52          | 36          | 52           | 0.137            |
| v3d                          | 50          | 30          | 57           | 0.113            |
| v3d + sensor grain (noise50) | **54**      | 32          | 57           | **0.110**        |
| very dark cabin              | 55          | 35          | 56           | 0.258 (terrible) |
| motion blur                  | 55          | **23**      | –            | –                |

**Findings:**

- **On the stronger 7B model, more realism means fewer failures** (renders 36 → v3d 30).
- **Darkening the cabin works but ruins realism.** The real camera auto-adjusts brightness, so real photos are never that dark.
- **Blur only fools the small model** (+5 on 3B, −7 on 7B), so it was dropped.
- **Sensor grain** at half strength was the one attack that helped on both, at no realism cost. It briefly became the candidate.
- **Each AI size fails for different reasons:**
    - 3B fails on belts and phones;
    - 7B fails on belts;
    - 32B **hallucinates passengers and suitcases**.

### Step 8: v3e and "other AI families as judges" (15–22 Oct)

- **v3e** improved the shirt mask further. It uses the label (which says whether the shirt is white) and Farhan's masks, and fixes the shirt hem in the lap ("lap fix"). **v3e_div** became the candidate: 53–54/60 on Qwen-3B, passing the validity check on 60/60.
- Ishmam ran a **judge panel**: the attack variants scored by **19 different VLMs** from 5+ families (Gemma, InternVL, Llama, Llava, Pixtral, MiniCPM, Molmo, Kimi, larger Qwens).
- **Honest result** (`shared/judges_dev30_2026-10-22.md`): averaged over all judges, the attacks barely beat the plain renders (21.9 vs 21.4 failures out of 30). The belt trick does transfer to some models (Llama's belt errors doubled). Ishmam's conclusion: _"Our attacks barely beat the plain render on failure… so realism and time have to carry us."_

### Step 9: questions to the organisers → refit everything on photos 0–29 (21–25 Oct)

- **Questions:** Ishmam collected the team's questions and **emailed the organiser 11 questions on 21 Oct** (`ORGANISER_EMAIL_2026-10-21.md`). The answers came the next day (`ORGANISER_REPLY_2026-10-22.md`, see §2).
- **The fix:** Ishmam moved all of scenes 30–59 out of the data folders so they couldn't be used by accident. Then they **refitted** the camera model, the LED model and the student's GAN step on photos 0–29 only.
- **A surprise:** the refit got **blurrier** (SAM fell to 0.53).
    - Ishmam traced it: the diffusion teacher at strength 0.35 changed faces and objects so much that the student learned to blur.
    - The fix was a **gentler teacher (strength 0.15)**: sharper output, SAM back up to 0.59, and the best realism so far (KID 0.108).
- **Shirts:** Farhan's **E1.10 rule** was added: a **black** shirt on scenes where the driver wears a belt, and the maroon option dropped.
- **Result:** candidate **v3e_t015_e110**, 24/30 failures, KID 0.108, SAM 0.597.
- **Tried and dropped:** a "refine people" diffusion pass (`refine_people.py`). It gave no gain and cost +0.7 s per image.

### Step 10: the re-render, then two rounds of improvement (26–30 Oct)

- **The re-render:** Farhan noticed that the organisers had re-made the renders of scenes 0–29. Ishmam downloaded the fresh dataset and decoded the new segmentation masks ("masks_v3"). Then they rebuilt the candidate: 25/30, KID 0.101, SAM 0.664, **better on the new renders**.
- **Another honest check:** an 8-judge panel on the new renders. The candidate was within noise of the untouched renders overall, but the **best of the three on the official Qwen judge** (27/30).
- **F1, the realism fine-tune** (a GAN round 2 with many settings, cross-validated within photos 0–29):
    - Round 1 found nothing.
    - Round 2 produced **"seed1"**: Qwen 28/30, KID **0.1001**, SAM 0.68. Farhan's independent check agreed, and both picked seed1 as **the candidate**.
- **F2, an attack-settings search** (darker, grain, JPEG, shirt palette and so on): combinations gained 2–3 failures but **doubled the realism error and broke the SAM limit**. Single settings were within noise. **Closed as a negative result.**
- **A machine crash:** on 28 Oct both of Ishmam's compute machines went down mid-run, and the runs restarted from scratch.

### Step 11: packaging the Track A submission (30–31 Oct)

`track_a/submission/` holds the code that actually gets submitted:

- **`translator.py`:** the function the organisers will call for each scene. It is robust: if anything goes wrong on one scene, it returns the original render, so one bad scene can't crash the whole evaluation.
- **`Dockerfile`:** builds the sealed container.
- **`build_folder.py`:** assembles everything and checks the weight files' fingerprints (sha256).
- **`recheck.py`:** one command to re-validate everything when the organisers re-render again.

Tested in Docker under the organisers' strict conditions (no internet, read-only, limited memory):

- **A memory bug:** the first full run crashed at scene 927. Memory grew about 7.5 MB per scene. Ishmam found the cause (caches and temporary files) and fixed it.
- **R1, a brighter cabin (×1.2):**
    - Why: realism is ranked as the average of **16 metrics** compared across teams, and the team's images were darker than the real photos.
    - Result: same 27/30 failures, realism up (KID 0.0987), validity up (SAM 0.697).
- **Belt guard:** if the driver's belt becomes invisible in the output but was visible in the render, that scene is redone with brighter light (×1.6). It fires on 19 of 1,000 scenes and flagged scenes dropped 91 → 74.
- **Speed-ups with no change to the output:**
    - keeping data in memory instead of writing temporary files;
    - computing the camera noise once.

    Speed went from 0.80 → **0.43 s per scene**, all-in, in Docker.

- **15 odd-input tests passed:** missing files, wrong sizes, grayscale, an all-black image and so on.
- **A copy check passed:** no output is too similar to any real photo (max similarity 0.457, the limit is 0.75).

### Step 12: Track B, the "answering" system (14–31 Oct, in parallel)

Ishmam also built a Track B entry (`track_b/iut_system.py`):

- **A classifier:** a ConvNeXt-T network (a modern image-recognition model) with one small "head" per question.
    - It's trained on 4,000 synthetic scenes, half of them passed through the sim2real generator so they look real.
    - It's then fine-tuned on real photos 0–29.
- **A VLM helper (InternVL3-2B)** for the questions the classifier is bad at: driver **phone** and driver **emotion**.
    - With only 3 real drivers in the photos, the classifier learns _the people_, not the attribute.
    - A small "garage gate" decides when to ask the VLM: on real photos and garage-style renders only. That keeps it fast.

**Result journey:**

| System                                             | Accuracy on real photos                     | Speed           |
| -------------------------------------------------- | ------------------------------------------- | --------------- |
| Official baseline (Qwen-3B)                        | 79.0%                                       | 5.7 s/image     |
| Classifier only                                    | 87–90%                                      | 0.01 s          |
| Classifier + Qwen for 2 questions                  | 95.3%                                       | 1.1 s           |
| **Final: classifier + InternVL3-2B + garage gate** | **96.8%** (tested on a driver it never saw) | **0.06–0.11 s** |

On 1,000 synthetic scenes it scores 99.99%. The Docker image is built and tested (99.97% on 1,030 public images, 18.9 GB image).

### Step 13: writing the paper (31 Oct)

Ishmam drafted these sections of the solution paper (in `farhan/Report/`):

- **1, Introduction**, including related work with 13 references checked against arXiv;
- **4, Generators**;
- **5, Attacks**;
- **8, Efficiency.**

### Step 14 (NEW): submission and the first official results (3–5 Nov)

**What Ishmam did:**

- Rechecked the submission against the organisers' new per-scene time limits (3 Nov): about 40 s to load and 0.25 s per scene in Docker, far inside the 15 min / 2 min limits.
- **Encrypted** both submissions with the kit's `tools/encrypt_submission.py`. The Track A folder is 15 files, 93.8 MB, in 2 encrypted parts.
- Pushed them to a fork (`ishmam259/Starterkit-ICSE-2027`) and opened **PR 19 (Track A)** and **PR 20 (Track B)** on `isu-challenge/Starterkit-ICSE-2027`.
- The first push under the folder name `team-3` was rejected for the path before any evaluation. It was then resubmitted as `iut-event-horizon`.
- The organisers' runner evaluated both on an **NVIDIA L4 GPU**, with evaluator commit `7039980`.

**Result, Track A (PR 19)**, on the withheld scenes 30–59:

|                                  | Untouched renders (organisers' dry run) | **Team's submission** | Better?                                   |
| -------------------------------- | --------------------------------------- | --------------------- | ----------------------------------------- |
| Failures (Qwen)                  | 23/30 (0.767)                           | **23/30 (0.767)**     | Tie                                       |
| Realism, KID ↓                   | 0.1307                                  | **0.1132**            | ✅ Yes                                    |
| Realism, FID ↓                   | 132.6                                   | **129.8**             | ✅ Yes (small)                            |
| Visual diversity, CLIP ↑         | 0.071                                   | **0.090**             | ✅ Yes                                    |
| Feature diversity ↑              | 0.226                                   | **0.233**             | ✅ Slightly                               |
| Structure, SAM IoU ↑             | 1.0 (identical by definition)           | 0.719                 | – (expected to drop)                      |
| Speed, s/scene ↓ (incl. loading) | 0.31                                    | 0.53                  | ❌ Slower (the renders do no work at all) |
| Untranslated scenes / timeouts   | –                                       | 0 / 0                 | ✅                                        |

What this says:

- The generator **generalises** to scenes it never saw: realism and diversity are better than the plain renders. But the realism gain is **smaller** than on the practice scenes: KID improved 0.134 → 0.099 on 0–29, but only 0.131 → 0.113 on 30–59. Ishmam's note gives the reason: the generator was fitted on only 30 photos, so some of its realism was "memorised" for those scenes.
- **Failures are exactly level with doing nothing.** The +3 seen on practice scenes 0–29 was noise or overfitting, as the team's own analysis warned.

**Result, Track B (PR 20)**, on 530 withheld images (real photos 30–59 + 500 synthetic):

| Metric                              | Value                                                          |
| ----------------------------------- | -------------------------------------------------------------- |
| Feature accuracy, overall           | **99.98%** (10,747 of 10,749 answers)                          |
| Scene exact match, overall          | 99.62%                                                         |
| Real photos                         | **99.58%** feature accuracy, **28 of 30** scenes fully correct |
| Synthetic                           | 100% / 100%                                                    |
| Latency                             | **0.094 s/image** (runner-timed 0.122 s/image; 64.7 s in all)  |
| Errors / timeouts / missing answers | 0 / 0 / 0                                                      |

This is much better than the team's own leave-one-driver-out estimate (96.8%). The likely reason: the withheld real photos 30–59 show the **same 3 drivers** the system was fine-tuned on (photos 0–29), so the "never-seen person" worry didn't apply to this test set.

**Leaderboard:** the repo doesn't record other teams' scores, so the team's **rank is not yet known** from this folder. Check https://isu-challenge.github.io/#leaderboard.

---

## 5. Farhan's work, step by step

Farhan worked in a separate repo until 13 Oct. It was then merged into Ishmam's repo as the `farhan/` folder, with full history. Farhan's style is very methodical:

- a written **plan** before work starts (`farhan/Plans/`);
- **every run logged** with an ID (E0.0, E1.0, …) in `farhan/EXPERIMENTS.md` (about 48 entries);
- **notes per run** in `farhan/Kernels/<run>/NOTES.md`.

### Step 1: data deep-dive (12 Oct, "E0.1")

Farhan studied the data before building anything. **Discoveries:**

- **The 60 scored scenes are special.** All are in a garage, there are never passengers, and only 3 real people appear as drivers. The other 1,000 scenes are in cities, highways and nature, with passengers.
- **The real camera auto-adjusts brightness.** Real photos are always about the same brightness; the renders vary a lot. Real photos are also about 2.7× more colourful, warmer, with blown-out windows.
- **A black belt on a black shirt is nearly invisible in real photos.** This became the team's main attack idea.
- **The segmentation maps aren't usable as-is.** Their colours are distorted, so Farhan built a **decoder** (`Scripts/seg_decode.py`) to recover clean object masks.
    - The first version (masks_v1) confused the driver with the baby seat in 450 scenes.
    - masks_v2 fixed that, and every scored overlay was checked by eye.
- Farhan made **fair splits** (halves A/B of the 60, balanced on features).

### Step 2: learning how the official scorer really behaves (12–13 Oct, E0.0–E0.3)

Farhan set up the official evaluator on Kaggle and ran it on the **untouched renders** (the "do nothing" baseline). **Discoveries:**

- **"Doing nothing" already scores 80–87% failures.** The renders alone fool the AI a lot. That's the bar to beat.
- **A hidden bug:** running Qwen in half precision (fp16) returns garbage ("!!!!") on 17 of the 60 real photos. Those show up as fake failures. **Fix: run in full precision (fp32).**
- **The question prompt is built from all label files.** Scoring only 60 scenes asks a _different_ question than the official run, so all 1,060 labels must always be included.
- **Qwen is "brittle".** Invisible changes (a tiny blur, JPEG, ±1 pixel value) flip 5–11 of 43 scenes. **Any difference under about 10 scenes is just noise.** The team used this rule all along.
- **The official validity check (SAM) can't tell good edits from bad ones.** Erasing the suitcase scored about the same as a harmless brightness change. So the team needed its **own** check.
- **Moondream** (the default judge) isn't even repeatable between sessions. The team decided **Qwen is the main judge**.

### Step 3: built the team's own validity check (13–14 Oct)

`Scripts/validity_check.py` compares each generated image with the original **object by object**, using the decoded masks:

- Is the belt still visible?
- Are the edges still in the same place?
- Is the contrast kept?

**Result:** it separates valid from broken images far better than the official check: a score (AUC) of 0.986 vs 0.63, where 1.0 is perfect. It was rewritten after Lev's ruling (version 2, then "validity_v3" for the new renders). This check is the team's quality gate, and it's how Farhan caught Ishmam's suitcase and shirt-mask problems.

### Step 4: classical (non-AI) generators (13–14 Oct, E0.4, E1.0, E1.1)

Farhan built a **camera-matching filter** (`camera_v1` → `camera_v2`): exposure, colour lookup table, bloom, vignette, blur, noise, hot pixels, JPEG. Then came **targeted edits**:

- shading;
- glare;
- fabric textures;
- relighting from the right window.

**Result:**

- These gave the **most realistic images of the whole project**: relight edit FID 116.9, KID about 0.105.
- But they **didn't raise the failure rate** (about 50/60, the same as the renders).
- **Farhan's key pattern:** _every edit that makes images more photo-like makes the AI answer more like it does on the real photo._ Same lesson as Ishmam's Step 2.
- `camera_v2` was kept as a fallback.

### Step 5: shared scoring template + bigger-model checks (13–14 Oct, E0.5, E1.6, E1.7)

- **Scoring template:** a reusable **scoring template** for Kaggle (`Kernels/_eval_template/`), so every candidate is scored the same way, with a regression test.
- **Qwen-7B as a second judge:** v3c, the best on Qwen-3B, was the **weakest** on Qwen-7B (27 vs 36). A warning: more realism lets a stronger AI answer correctly.
- **Which attacks transfer:** Farhan analysed which features flip. **Only the belt trick genuinely transfers** to the bigger model. The attack priority became: belt (via dark shirt) > suitcase > baby.

### Step 6: quality control of Ishmam's generators (14–17 Oct, E-v3c-3, E1.8, E1.9)

Farhan acted as the team's **independent checker**:

- checked v3c → found suitcase and shirt-paint problems (§4, Step 6);
- audited Ishmam's shirt mask on **all 1,060** scenes;
- checked v3d, v3d_noise50, v3e and v3e_noise50 with the "T1" protocol.

**What T1 is:** a 3-vote confirmation of each failure, sorting it into:

- "genuine": the AI is wrong on a valid image;
- "anti": the image is wrong, or the failure doesn't repeat.

**Result:** v3d passed 60/60 → v3e_div passed 60/60 → **v3e_div confirmed as the lead** (18 Oct). Grain gave no real gain and was dropped.

### Step 7: the black-shirt rule (24 Oct, E1.10)

**Question:** which shirt colour best hides a belt from the AI? Farhan tested 9 colours on 44 belt scenes.

**Result:**

- **Black** never lost and got the most belt mistakes (36 vs 23 for the earlier pick).
- Maroon added nothing and looked red: dropped.
- The difference is suggestive, not statistically proven.

This became the "E110" rule in the final generator.

### Step 8: re-baseline on photos 0–29 (24 Oct, E1.11, E1.12)

After the new rules, Farhan:

- refitted `camera_v2` on photos 0–29;
- recalibrated the check's thresholds;
- re-ran the regression test (it passed);
- confirmed Ishmam's gentler-teacher candidate (E1.12): it won on validity, realism and SAM, with failures tied.

### Step 9: caught the silent re-render (26–27 Oct)

**Farhan noticed** that the organisers had quietly replaced the renders and segmentation images of scenes 0–29. Ishmam called it one of "the most important finds of the week". Farhan:

- built **masks_v3** and **validity_v3** for the new format;
- re-ran E1.13 on the new images.

### Step 10: final checks and the belt gate (28–30 Oct, E1.13b, E1.13c)

- **E1.13b:** Farhan independently compared the old candidate with **seed1**. seed1 had more genuine failures (22 genuine / 3 anti), better realism and a low similarity to the real photos. **Recommended seed1.**
- **E1.13c:** the official SAM score on the new renders: seed1 0.684 vs 0.665.
- **Belt-visibility gate** (`Scripts/belt_visibility.py`):
    - Farhan hand-traced belts on real black-shirt photos to set a minimum "visibility" level.
    - seed1 falls below it on only 3 of 458 belt scenes.
    - Ishmam ported this test into the generator as the "belt guard".
- **Submission checklist** (`farhan/Report/submission_checklist.md`): Ishmam ticked it off on the Docker build.

### Step 11: paper and presentations

Farhan wrote:

- **Section 3, Evaluation protocol** (a full draft);
- the paper outline (`farhan/Report/README.md`);
- a plain-English status summary and speech (`farhan/Presentation/status_summary.md`, `status_speech.md`, 18 Oct);
- a technical guide.

Farhan also owns the skeleton sections 2 (Task & data), 6 (Results), 7 (Validity) and 10 (Reproducibility).

---

## 6. Where things stand today (last commit 5 Nov, 15:55 +06)

**Both tracks are submitted and officially scored** (PR 19 and PR 20). The team can still improve and re-push before 27 Nov: every push is re-evaluated, with up to 3 evaluations per track per 24 h.

### Track A: submitted; official 23/30 failures on the withheld scenes, with better realism and diversity than the renders

The final generator, in plain words:

1. Take the render.
2. Repaint the driver's shirt dark: black if they wear a belt, one of 6 dark colours otherwise.
3. Set a per-scene cabin light.
4. Run the fast student network, which makes it look like a real photo.
5. Copy back the belts, phone and small objects.
6. Apply the camera look: colour, noise, JPEG and the red LED dots.
7. Redo the scene brighter if the belt became invisible.

|                             | Renders, practice 0–29 | **Ours, practice 0–29** (team's own run) | Renders, withheld 30–59 (official) | **Ours, withheld 30–59 (official)**      |
| --------------------------- | ---------------------- | ---------------------------------------- | ---------------------------------- | ---------------------------------------- |
| Qwen failures               | 24/30                  | 27/30                                    | 23/30                              | **23/30**                                |
| Realism, KID ↓              | about 0.134            | 0.099                                    | 0.131                              | **0.113**                                |
| Realism, FID ↓              | about 133              | 119.5                                    | 132.6                              | **129.8**                                |
| CLIP diversity ↑            | about 0.08             | about 0.10                               | 0.071                              | **0.090**                                |
| Structure kept (SAM) ↑      | 1.00                   | 0.697                                    | 1.00                               | **0.719**                                |
| Speed, s/scene              | –                      | 0.43 (laptop Docker)                     | 0.31                               | **0.53** (organisers' L4, incl. loading) |
| Own validity check, flagged | –                      | 74 of 1,000 (eyeballed, nothing moved)   | –                                  | –                                        |

### Track B: submitted; official 99.98% accuracy, 0.094 s/image

On real photos the score is 99.58%, with 28 of 30 scenes fully right. Synthetic scenes are 100%.

### The honest big picture (now confirmed by the official numbers)

- **Track A:**
    - The team's real achievements are **realism, diversity and validity**, and they hold on unseen scenes, though the realism gain shrinks.
    - **Failures are no better than doing nothing** (23 = 23). The +3 seen during practice didn't survive.
    - The secret BMW judge is still to come and could rank things differently.
    - With Pareto ranking, the team's position depends on how other teams trade failures against realism. **The rank is not yet known.**
- **Track B:** a very strong result, with near-perfect accuracy at a fraction of the baseline's time.

## 7. Each track: its purpose, and how much of it the team achieved

### Track A: "test generation"

**Purpose:** This track is about **software testing**. A safety system has to be tested before it ships, and the test cases that matter most are the rare, tricky ones: low light, a dark belt on a dark shirt, objects that look like people. Track A asks teams to build a machine that manufactures such test cases. Each one must be:

- **realistic**, so a failure is a failure that could happen on the road, not an artefact of video-game graphics;
- **valid**, so the "correct answer" is still known: the label of the original render;
- **failure-revealing**, so the AI actually gets it wrong;
- **diverse**, so it doesn't find the same bug 1,000 times;
- **cheap**, so it can scale.

In testing language, the generator applies **label-preserving transformations**. These are _metamorphic tests_: "if I only change the lighting, the answer must not change".

**Scorecard (updated 5 Nov with the official result on the withheld scenes 30–59):**

| Objective       | What "good" means                     | Untouched renders (official) | Team (official, 30–59)    | Team (practice, 0–29)                                          | How much achieved                                                                                                                                       |
| --------------- | ------------------------------------- | ---------------------------- | ------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Validity (gate) | Scene structure unchanged             | SAM 1.00                     | SAM 0.719                 | SAM 0.697; own check flags 74/1,000, none structurally changed | **Strong.** A stricter in-house check than the official one, and passed                                                                                 |
| Realism         | Looks like the real photos            | KID 0.131, FID 132.6         | KID 0.113, FID 129.8      | KID 0.099, FID 119.5                                           | **Good.** About 14% closer on KID on unseen scenes (28% on practice ones). Ranked relative to other teams across 16 metrics, so the standing is unknown |
| Failure rate    | AI answers wrongly                    | 23/30                        | **23/30**                 | 27/30                                                          | **Not achieved.** Equal to doing nothing; the practice gain was noise                                                                                   |
| Diversity       | Failing images differ from each other | CLIP 0.071, feature 0.226    | CLIP 0.090, feature 0.233 | CLIP about 0.10                                                | **Moderate.** A clear CLIP gain (+27%) that holds on unseen scenes                                                                                      |
| Efficiency      | Fast                                  | 0.31 s/scene (no work done)  | 0.53 s/scene              | 0.43 s/scene                                                   | **Good.** Well within the limits, but slower than the "do nothing" baseline it's compared to                                                            |

**Overall:** Track A's purpose is about **half to two-thirds achieved**. That's slightly lower than the earlier estimate now that the official failure number is in.

- The team built a realistic, valid, fast generator, and a careful measurement system around it.
- It found real VLM weaknesses:
    - belts hidden on dark shirts (the one effect that transferred to other AIs);
    - big models hallucinating passengers and suitcases;
    - the baby and baby-seat answers.
- The weak part is the core "testing" goal: the official run shows the generated images expose **no more failures** than the plain renders (23 = 23). The team's own conclusion was that _"realism and time have to carry us."_
- **What would raise the failure count:** the critique in §9.1–9.2 (per-scene search against several judges, more allowed appearance levers). That is the main thing to work on before the 27 Nov deadline.

### Track B: "perception robustness"

**Purpose:** This is the **engineering** side: build the in-car AI itself, and make it robust. It must work on both synthetic and real images (the _domain gap_), on people it has never seen, and fast enough to run in a car.

**Scorecard (updated 5 Nov with the official result, PR 20, 530 withheld images):**

| Objective                              | Official baseline (Qwen-3B) | Team, own test (unseen driver) | **Team, official**             | How much achieved                                 |
| -------------------------------------- | --------------------------- | ------------------------------ | ------------------------------ | ------------------------------------------------- |
| Accuracy on real photos (23 features)  | 79.0%                       | 96.8%                          | **99.58%**                     | **Excellent**                                     |
| Accuracy on synthetic scenes           | 58.3%                       | 99.99%                         | **100%**                       | **Excellent**                                     |
| Overall feature accuracy               | –                           | –                              | **99.98%** (2 wrong of 10,749) | **Excellent**                                     |
| Whole scene exactly right, real photos | 1.7%                        | 60.0%                          | **28/30 (93%)**                | **Very good**                                     |
| Speed                                  | 5.7 s/image                 | 0.06–0.11 s                    | **0.094 s/image**              | **Excellent**: about 60× faster than the baseline |

**Overall:** Track B is **about 95%+ achieved** on the official test.

- **The caveat:** the withheld real photos show the same 3 drivers the system learned from. A test with new people (and the "extended evaluation" the README mentions) could be harder.
- Collecting more real data (§9.7) is the insurance against that.

---

## 8. The computer-vision theory behind the work

Each idea below is something the team actually used, explained simply, with where it shows up in the code.

### 8.1 How a camera turns light into a photo (the "camera model")

A real photo is light passed through a lens and a sensor, then through the camera's processing chip (the **ISP**).

**Auto-exposure** keeps average brightness roughly constant. That's why the real photos all averaged 88-98 out of 255 while the renders ranged from 62 to 90 (Farhan's E0.1).

The ISP also applies:

- **white balance** (colour temperature);
- a **tone curve** (an S-curve plus gamma);
- **saturation** boosts;
- **JPEG compression** (8×8 blocks with quantised frequencies, which softens detail).

The sensor itself adds **noise**:

- _shot noise_, which grows with brightness (Poisson);
- _read noise_, which is constant (Gaussian).

So dark areas look grainy. The lens adds **vignetting** (darker corners) and **distortion** (the real photos had stronger fisheye).

**What the team did:** `camera_model.py` and Farhan's `camera_v2` imitate these steps. Lens distortion was **not** imitated, correctly: it would move pixels and break validity.

### 8.2 Colour transfer by histogram (CDF) matching

**The idea:** if you sort all the pixel brightnesses of the render and of the real photos, you can map the render's 10th percentile onto the real 10th percentile, and so on. This makes the two colour distributions match without needing pixel-aligned pairs. It's a classic method: Reinhard et al. 2001 for colour statistics, and histogram specification in general.

**Why it fits here:** the render/photo pairs are _not_ pixel-aligned (the real framing is wider). So only statistics can be matched, which is exactly what the camera model does.

### 8.3 The domain gap and image-to-image translation

**The theory:** a model trained on one "domain" (renders) performs worse on another (photos). This is **domain shift**. _Sim2real_ translation tries to close the gap by changing how images look.

There are two settings:

- **paired translation** (pix2pix): you have exact before/after pairs;
- **unpaired translation** (CycleGAN, CUT): you only have two piles of images.

This competition is basically unpaired, since the pairs aren't aligned. That's why the team used distribution-level losses (GAN, statistics) rather than pixel-to-pixel ones.

### 8.4 Diffusion models, img2img and the "strength" trade-off

**The theory:** a diffusion model (DDPM, Ho et al. 2020; Latent/Stable Diffusion, Rombach et al. 2022) learns to remove noise step by step.

"img2img" (_SDEdit_, Meng et al. 2022) works like this:

1. Add some noise to an existing image.
2. Let the model denoise it.

The **strength** setting controls how much noise is added. That's a direct dial between **faithfulness** to the input and **realism / creativity**.

**The team hit this trade-off exactly:**

- At strength 0.35 the teacher changed faces and objects, so the student learned blur and validity fell (SAM 0.53).
- At 0.15 it stayed faithful (SAM 0.59) and realism even improved.

### 8.5 ControlNet: keeping geometry fixed

**The theory:** ControlNet (Zhang et al. 2023) adds a trainable copy of the diffusion network that reads a control image, such as an edge or depth map, and steers generation to follow it. Edges pin down outlines and depth pins down 3D layout, so objects stay put.

**Where it's used:** Pipeline 1 uses both, with the canny and depth maps taken from the dataset.

### 8.6 Masking and compositing: protecting what must not change

**The theory:** with a pixel mask for an object, you can paste the original pixels back over the generated ones (_compositing_). That guarantees the object is unchanged. Soft edges (alpha blending) avoid visible seams.

**Where it's used:**

- the "protect" step, which copies back belts, phone and small objects;
- the shirt repaint, which only touches shirt pixels.

**Masks from a messy segmentation map:** the provided masks were tone-mapped and anti-aliased. Colours along edges are mixtures, not legend colours. Farhan's decoder treats it as a small classification problem: which class does each colour most likely belong to?

### 8.7 Knowledge distillation, U-Nets and transfer learning

- **Distillation** (Hinton et al. 2015): a small "student" learns to copy a big "teacher". The student is far faster, and deterministic, because it doesn't sample random noise.
- **U-Net** (Ronneberger et al. 2015): an encoder shrinks the image to capture context, a decoder expands it back, and _skip connections_ carry fine detail across. It's ideal when output pixels must line up with input pixels.
- **Transfer learning:** the encoder starts from ResNet-34 trained on ImageNet, so it already "knows" edges, textures and objects, and only about 1,000 scenes are needed.

### 8.8 Loss functions: L1 and perceptual (VGG) loss

- **L1 loss** compares pixels directly. It's stable, but on its own it gives blurry results.
- **Perceptual loss** (Johnson et al. 2016) compares images inside a pretrained VGG network. Two images that "look" the same have similar features even if their pixels differ slightly, which gives sharper and more natural results.

### 8.9 GANs and Enhancing Photorealism Enhancement (EPE)

**The theory:** a GAN (Goodfellow et al. 2014) pits a generator against a **discriminator** that tries to spot fakes. The generator improves until fakes and reals can't be told apart. The catch: the discriminator may latch onto _any_ difference, and the generator will then "hallucinate" to remove it.

**EPE** (Richter et al. 2021/2022) is the method for making game graphics photoreal. Its key ideas:

- the discriminator sees **features** rather than raw pixels;
- synthetic and real patches are **matched by content** (sky with sky, seat with seat), so the generator isn't pushed to add things that don't exist.

**The team's experience is a textbook case:**

- The plain GAN (v2) learned the _camera_ difference instead of the content difference.
- v3 learned that "real photos have red specks" and painted red blobs.
- The fixes were classic GAN hygiene: remove the specks from the real side, add an explicit penalty for new red, and put the camera model _inside_ the training loop (`DiffCamera`, a differentiable camera).

**Stabilisers used in F1 round 2:**

- **R1 penalty** (Mescheder et al. 2018): keeps the discriminator smooth;
- **DiffAugment** (Zhao et al. 2020): augments both real and fake images, so a discriminator with only 30 photos doesn't memorise them;
- **EMA of weights:** averages the model over training steps for a steadier result;
- **DINOv2 feature discriminators** (Oquab et al. 2023; the "vision-aided GAN" idea of Kumari et al. 2022): judges realism in a strong pretrained feature space.

### 8.10 Colour science: why a black belt disappears on a black shirt

**The theory:** visibility depends on **contrast** between an object and its background, not on the object itself.

- Colour difference is measured in the perceptual **CIELAB** space as **ΔE**. ΔE about 1 is the "just noticeable difference" for humans.
- A dark belt on a white shirt has a huge ΔE; on a black shirt the ΔE is tiny.
- Low light, noise and JPEG reduce contrast further.

**What the team did:** Farhan's belt gate uses exactly this. A belt passes if its ΔE against the surrounding shirt is at least 1.22, a floor measured on hand-traced real belts. Ishmam's belt guard redoes a scene brighter if the belt falls below it. This is the physics behind the team's most transferable attack, and it is within the rules because the belt stays present.

### 8.11 Measuring realism: FID, KID, IS, and why small samples are hard

All three run images through a pretrained network (Inception) and compare **feature distributions**:

- **FID** (Heusel et al. 2017) fits a Gaussian to each set of features and measures the distance between them. It's **biased with small samples**: with only 30 real photos, FID swings by 5-8 points between seeds.
- **KID** (Bińkowski et al. 2018) uses kernel MMD instead. It's unbiased and better for small sets, which is why the team trusted KID over FID.
- **IS** (Inception Score) measures how confidently Inception recognises objects.

Other measures the team used:

- **CLIP diversity:** CLIP (Radford et al. 2021) turns images into vectors; the average distance between failing images measures visual variety.
- **SSIM (copy check):** structural similarity between two images. The organisers reject outputs too similar (≥ 0.75) to a real photo, which stops anyone from just pasting in the real photo.

### 8.12 Measuring structure: SAM

**The theory:** Segment Anything (Kirillov et al. 2023) cuts any image into regions without knowing class names. The evaluator segments both the render and the output and measures the overlap (IoU).

**Its weakness, which Farhan proved:** a big brightness change can move SAM's regions as much as erasing a suitcase does (AUC 0.63). It measures "do the regions look alike", not "is the scene still the same". Hence the team's own class-aware check (AUC 0.986).

### 8.13 Why VLMs fail, and how testing exploits it

- **Hallucination from priors:** VLMs partly answer from language habits ("cars usually have passengers"). Object-hallucination benchmarks like POPE (Li et al. 2023) measure exactly this. It explains why Qwen-32B "saw" co-drivers and suitcases.
- **Weak fine-grained perception:** CLIP-style image encoders miss small details (the "CLIP-blind pairs" of MMVP, Tong et al. 2024). Thin belts, the phone in a hand and the baby under a blanket are all small details.
- **Brittleness:** tiny invisible changes flip answers (adversarial examples, Szegedy et al. 2014). Farhan measured 5-11 flipped scenes from invisible edits.
- **Metamorphic and search-based testing:** in software testing (DeepTest, Tian et al. 2018; DeepXplore, Pei et al. 2017), you transform inputs in ways that shouldn't change the answer and look for answers that do change. The organisers' own ISU-Test paper goes further: it _searches_ scene parameters with an evolutionary algorithm (multi-objective, NSGA-II-style) to find failures.

### 8.14 Statistics: telling a real gain from noise

With 30 scored scenes and a judge that randomly flips 5-11 of them, most differences are noise. The team used:

- **repeated runs and seeds** ("3-vote confirmation" in T1);
- **paired comparisons:** the same scenes, judged with and without the change;
- **McNemar-style reasoning** for paired yes/no outcomes ("p about 0.13, direction only");
- **bootstrap** confidence intervals (Farhan's ΔKID);
- **held-out testing:** choose on one half, measure on the other. That's how they caught the GAN's in-sample optimism.

### 8.15 Track B theory: multi-task learning, shortcuts and routing

- **Multi-task learning:** one shared backbone (ConvNeXt-T, Liu et al. 2022, a modern CNN) with one small head per question. All questions share what the backbone learns, which helps with limited data.
- **Shortcut learning** (Geirhos et al. 2020): a model learns the easiest cue, not the intended one. With 3 drivers, "driver gender" became "which of these 3 people is it". **Leave-one-driver-out testing** is the correct defence: group-wise cross-validation.
- **Sim2real data augmentation:** training on renders passed through the Track A translator reduced a domain-gap error ("empty rear seat read as occupied") from 28% to 2%. That's domain adaptation by changing how the training data looks.
- **Model cascades / routing:** a cheap model answers most questions and an expensive one (the VLM) only the hard ones, chosen by a small gate (logistic regression). This is the standard accuracy-vs-latency trade-off.
- **Constrained answers:** every output is forced into the allowed options, so the system never returns an invalid value. This is a simple form of structured prediction.

---

## 9. Critique: what could have been done better, according to recent research

These are constructive points: what a reviewer of the paper might ask, and what newer methods offer.

> **Note on sources:** these references come from the literature up to mid-2026, which I know without searching. I did not run a live search for papers from the last few months. Before citing any of them in the paper, check them against arXiv, as the team did for the introduction.

### 9.1 Track A: the failure objective was optimised too narrowly

**Critique:** almost every choice was tuned against one small judge (Qwen-3B) and a handful of global settings, such as one light gain for all scenes. The 19-judge and 8-judge panels showed that the gains don't transfer. Adversarial-ML research has long shown that attacks tuned on one model transfer poorly, while attacks optimised against an **ensemble** of models transfer much better (Liu et al., ICLR 2017; for VLMs, Zhao et al., NeurIPS 2023).

**What could be done:**

- **Per-scene search over allowed appearance parameters**, scored by an _ensemble_ of judges with realism as a constraint. The allowed parameters are shirt colour and texture, light direction and strength, colour temperature, window glare and shadow placement.
    - This is exactly the ISU-Test paper's own method (search-based, multi-objective), applied at the image level instead of the Blender level.
    - The F2 grid search was global. A per-scene evolutionary search (NSGA-II, or CMA-ES on a few parameters) is the natural upgrade, and the student network is fast enough (0.2 s) to run hundreds of variants per scene.
- **Optimise for failure against the label on the synthetic scenes too.** The final metric on hidden synthetic scenes compares against labels. The team noticed this (22 Oct) but kept choosing on real-photo scenes 0-29, which risks overfitting to 30 garage scenes with 3 people.

### 9.2 Track A: target the VLMs' known weaknesses more deliberately

Research on VLM failures points to specific, _allowed_ levers that were barely used:

- **Hallucination via context** (POPE, Li et al. 2023): VLMs "see" objects that usually co-occur. Clothing on the rear seat isn't allowed (it adds an object), but **seat-cover textures and prints** are a material change, and patterned or person-coloured upholstery could trigger "passenger present" hallucinations. Validity would need careful checking.
- **Fine-grained, small-detail failures** (MMVP, Tong et al. 2024): belts, the phone and the baby are small. **Physically plausible hard shadows** across the belt, or **sun glare** from the windows, are "illumination" changes that lower local contrast without hiding the belt. Glare was tried only briefly, on the old 60-scene protocol.
- **Clothing beyond colour:** stripes, logos, textures, and dark straps in the clothing pattern that resemble a belt. Lev's rules allow "passenger appearance and clothing", but only colour was changed.
- **Person appearance:** gender, emotion, hair and skin tone are explicitly allowed to change. Identity-preserving face and appearance editing (IP-Adapter, InstantID-style tools on a masked region) would raise **diversity**, the one objective that barely moved.

### 9.3 Track A: newer and stronger realism generators

The team stayed with a 2023-era stack: SD 1.5 plus ControlNet as the teacher, distilled into a CNN. That was a sensible choice for free T4 GPUs. But since 2024:

- **One-step diffusion translators:** pix2pix-Turbo / CycleGAN-Turbo (Parmar et al. 2024) do unpaired image translation in a single step, at near-GAN speed with diffusion quality. They are a direct alternative to the "teacher → student" route. The team's own paper introduction cites pix2pix-Turbo, but it was never tried.
- **Adversarial / consistency distillation:** SDXL-Turbo / ADD (Sauer et al. 2023) and LCM (Luo et al. 2023) let a strong SDXL-class teacher run in 1-4 steps. This would have allowed a stronger teacher than SD 1.5.
- **Sim2real "world models" with multiple controls:** NVIDIA Cosmos-Transfer1 (2025) is built for exactly this (sim → real with segmentation, depth and edge controls). It's too heavy for the 0.43 s budget, but it could serve as a _teacher_ to distil from.
- **Instruction-based editors** (FLUX.1 Kontext, Qwen-Image-Edit, both 2025) can change clothing or lighting realistically from a text instruction. They are slow, so they're best used offline to create teacher targets.

The team noted that FLUX-class models don't fit a 16 GB T4. That is a real compute constraint, not an oversight; renting one large GPU for a day to build better teacher targets would likely have paid off.

### 9.4 Track A: the realism objective could be attacked more systematically

- The R1 change (a brighter cabin, found on 31 Oct) showed that simple photometric gaps were still open late in the project. A more principled **camera/ISP simulation** would close more of them, for example "unprocessing" the image to a sensor-like state and re-processing it with a realistic camera pipeline (Brooks et al. 2019). That means per-image auto-exposure, a proper tone curve, heteroscedastic (brightness-dependent) noise and window bloom, instead of one global gain.
- Because realism is a mean of **16 normalised metrics**, the team could have built a local copy of all 16 and optimised them directly. It was only done as a proxy at the very end.
- FID and KID are known to be unreliable on tiny sets. **CMMD** (Jayasumana et al., CVPR 2024, "Rethinking FID") uses CLIP features and an unbiased MMD and is more stable on small samples. It would have been a useful extra internal metric for decisions.

### 9.5 Track A: validity checking could use semantic models

- The team's mask check is strong, but it looks only at pixels: edges, contrast, ΔE.
- Open-vocabulary detectors (Grounding DINO, OWL-ViT/OWLv2) or **SAM 2** (Ravi et al. 2024) prompted with "seat belt" could give a second, _semantic_ opinion: "is a belt still detectable here?" That mirrors what the human reviewers will do.
- It would also help answer the hard question of whether a low-contrast belt counts as "hidden".

### 9.6 Track A: things wisely _not_ done

- **Imperceptible adversarial noise:** Qwen flips on invisible changes, so pixel-level adversarial perturbations (PGD on a surrogate model) could technically raise failures while staying "appearance-only".
- The team didn't do this, and that was right:
    - such noise transfers poorly to an unseen BMW model;
    - it would likely be judged against the spirit of "realistic test inputs" in manual review and in the paper;
    - it says nothing about real-world safety.
- Worth stating explicitly in the paper as a considered and rejected option.

### 9.7 Track B: the data is the bottleneck

- **Collect real data.** The organisers explicitly invited it and provided a recording script. With only **3 real drivers**, the system's real-world accuracy is uncertain, and gender/emotion shortcut learning was already observed. Even 100-200 photos of new people in a real car would be the single biggest improvement.
- **Fine-tune the VLM itself** (LoRA, Hu et al. 2021) on synthetic plus real data, instead of only routing questions to an off-the-shelf InternVL3-2B. Small VLMs fine-tuned on a narrow task often beat larger zero-shot ones.
- **Uncertainty-based routing instead of a "garage gate":** send a question to the VLM when the classifier is _unsure_, using its confidence (selective prediction), rather than based on what the scene looks like. The current gate is a hand-designed rule that may not generalise to the hidden set's new scenes.
- **Domain randomisation** (Tobin et al. 2017) and **test-time augmentation:** train on many randomised looks (light, colour, blur, JPEG), and average predictions over flipped or brightened copies at test time. Both are cheap robustness gains.
- **Scene-level consistency:** 40% of real scenes still have at least one error. Enforcing logical rules (no co-driver ⇒ no co-driver belt; no baby seat ⇒ no baby) as a structured decoding step can fix whole-scene answers.

### 9.8 Process critique

**Strengths** (worth keeping in the paper):

- very careful measurement;
- an honest noise analysis;
- logging every run;
- independent cross-checking between the two teammates;
- reproducible Docker builds.

**Weaknesses:**

- **A lot of effort went into re-measuring after rule changes.** That was unavoidable, but it left little time for new generator ideas after 22 Oct.
- **Many decisions were made on differences inside the noise band.** The team knew and said so; the paper should present them as "no significant difference" rather than wins.
- **Diversity was never really optimised.** It's 30% of the tie-break weight.
- **Only 30 scored scenes from one garage with 3 people drove every Track A decision.** The hidden set will be different, so robustness across scene types matters more than another point on scenes 0-29.

---

## 10. What is still left to do

| Item                                                             | Who               | Notes                                                                                                       |
| ---------------------------------------------------------------- | ----------------- | ----------------------------------------------------------------------------------------------------------- |
| ~~Get the team id~~                                              | Ishmam            | ✅ **Done 5 Nov:** `iut-event-horizon`                                                                      |
| ~~Encrypt and open the PRs~~                                     | Ishmam            | ✅ **Done 5 Nov:** PR 19 (Track A), PR 20 (Track B), both scored                                            |
| **Raise Track A failures above the renders' 23/30**              | both              | The one objective with no gain; ideas in §9.1–9.2. Re-push before 27 Nov (3 evaluations per track per 24 h) |
| Check the leaderboard rank                                       | –                 | https://isu-challenge.github.io/#leaderboard (not recorded in the repo)                                     |
| **Re-check after the next re-render of scenes 0–29**             | Ishmam (+ Farhan) | Still pending from the organisers; `recheck.py` exists for this                                             |
| Write the official results into the paper (Results, Limitations) | both              | The paper sections still use the 0–29 numbers                                                               |
| Paper sections 0, 2, 6, 7, 9, 10, 11                             | both              | Due 4 Dec; the page limit is still unknown                                                                  |
| Weights and data                                                 | Ishmam has them   | **Not in this folder.** You can't rebuild the submission from it alone                                      |

---

## 11. File map: what each part is and how important it is

★★ = critical · ★ = important · ○ = reference · ✗ = ignore

```
ISU-ICSE-2027/
├── README.md, QUICK_START.md, EVALUATION_GUIDE.md, LICENSE   ✗ organisers' starter-kit docs (but README = good rules intro)
├── CLAUDE.md                        ○ map for Claude sessions: who owns which folder
├── .claude/agents/planner.md        ○ the "planner" AI prompt Farhan used to write plans
├── TEAM_UPDATE.md                   ★★ Ishmam's diary (85 KB), NEWEST AT THE TOP; every result & decision
├── ORGANISER_REPLY_2026-10-22.md    ★★ the 11 binding rule answers + what each meant for the team
├── ORGANISER_QUESTIONS.md           ★  open/answered questions incl. 31 Oct Discord answers
├── ORGANISER_EMAIL_2026-10-21.md    ○  the email that was sent
│
├── track_a/                         TRACK A
│   ├── sim2real/                    ★★ ISHMAM'S GENERATOR (the core code)
│   │   ├── pipeline2.py             ★★ the fast student network + GAN training + the final generate function
│   │   ├── attacks.py               ★★ shirt repaint, light, belt guard, grain, camouflage (unused)
│   │   ├── camera_model.py          ★  the "real camera look" filter + LED dots
│   │   ├── segmentation.py          ★  object masks, protection mask
│   │   ├── pipeline1.py             ○  the slow diffusion "teacher"
│   │   ├── train_student.py         ○  training script
│   │   ├── make_submission.py       ○  builds a full output folder for any version
│   │   ├── data.py                  ○  data loading, which photos may be used
│   │   ├── refine_people.py         ✗  tried, dropped
│   │   └── README.md                ★  full version history with results tables
│   ├── submission/                  ★★ WHAT GETS SUBMITTED
│   │   ├── translator.py            ★★ the entry point the organisers call
│   │   ├── README.md                ★★ every Docker test, timing, checklist → best "current state" doc
│   │   ├── Dockerfile, build_folder.py, recheck.py   ★
│   │   └── seg_decode_rt.py, check_decoder.py, assets/   ○ mask decoder for old-format images
│   ├── evaluator_cli.py, track_a_metrics.py, image_metrics_utils.py, *.ipynb, test/   ✗ organisers' scorer (unchanged)
│
├── track_b/                         TRACK B
│   ├── iut_system.py                ★★ Ishmam's classifier + VLM system
│   ├── run_iut.py                   ★  runs it through the official scorer
│   ├── submission/                  ★  system.py, Dockerfile, build_folder.py
│   ├── README.md                    ★  bottom section "Our system" = all results
│   └── evaluator_cli.py, track_b_evaluator.py, example_custom_system.py, *.ipynb, test/   ✗ organisers' (tiny patch)
│
├── kernels/track_b_baseline/        ✗  early Kaggle job: stock Qwen baseline
├── readme_assets/                   ✗  pictures for the README
│
├── shared/  (563 MB)                images & results passed between Ishmam and Farhan
│   ├── f1cand_seed1_1000/           ★  the 1,000 images of the FINAL candidate + timings + mask check
│   ├── README.md                    ○  what each image set is
│   ├── judges_dev30_2026-10-22.md, judges_2026-10-15/   ○ other-AI judge results
│   ├── vlm_*_failures_*.json, *.jpg ○  raw failure dumps, contact sheets
│   └── v3c_*, v3d_*, v3e_*_seed0_60|30/   ✗ old candidates (history; *_60 contain now-forbidden scenes 30–59)
│
└── farhan/  (37 MB)                 FARHAN'S WORK
    ├── CLAUDE.md                    ★★ best one-file summary of the rules, data facts and scorer pitfalls
    ├── EXPERIMENTS.md               ★  every run (E0.0 … E1.13c) with numbers and one-line findings
    ├── RESULTS.md                   ○  best scores per goal
    ├── Report/                      ★★ THE PAPER: introduction, evaluation_protocol, generators, attacks,
    │                                   efficiency, submission_checklist, README (outline + status)
    ├── Presentation/                ★  status_summary.md = the best plain-English overview (18 Oct); speech;
    │                                   technical_guide; messages to Ishmam (○)
    ├── Scripts/                     Farhan's tools
    │   ├── validity_check.py, belt_visibility.py, seg_decode.py   ★ the quality gates the team relies on
    │   ├── camera_model.py, relight.py, targeted.py, v03_edits.py ○ classical edits
    │   ├── tier0_*.py, collect_t1.py, make_kernel.py, …           ○ scoring helpers
    │   └── hf_train_template.py, llm_train_template.py, ensemble.py, merge_folds.py, explain.py, debug_model.py
    │                                ✗ generic datathon templates, unused here
    ├── Plans/                       ○  PLAN V0, PLAN V1 (+ review), GPU cost plan (closed plans)
    ├── Kernels/                     ○  one folder per run with code + NOTES.md (read NOTES only; outputs ✗)
    ├── Processed Dataset/           derived data
    │   ├── masks_v3/, validity_v3/, belt_vis_v1/   ★ current masks / check thresholds
    │   ├── splits_v1/, camera_v1/, deep_dive_v1/   ○
    │   └── masks_v1/, masks_v2/, tier0_v1/, validity_v1/   ✗ superseded
    ├── Research Papers/             ○  ISU-Test paper + realism-metrics paper + NOTES
    ├── TASKS_REPORT_*.md            ○  Farhan's reports back to Ishmam (14–17 Oct)
    ├── Competition Info & Starter Files/   ○ rules text (Competition Info.md); saved web pages ✗
    └── KAGGLE_RUN_GUIDE.md, requirements-*.txt   ○
```

**If you only read five things:**

1. `farhan/Presentation/status_summary.md`: a plain-English overview (as of 18 Oct).
2. The top three sections of `TEAM_UPDATE.md`: the latest state.
3. `ORGANISER_REPLY_2026-10-22.md`: the rules.
4. `track_a/submission/README.md`: the final Track A build.
5. `farhan/Report/README.md`: the paper status.

---

## 12. Glossary

| Term                                 | Plain meaning                                                                                                                                                                       |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **VLM**                              | Vision-language model: an AI that looks at an image and answers questions in text.                                                                                                  |
| **Qwen2.5-VL-3B / 7B / 32B**         | Free VLMs from Alibaba; the number is the size (billions of parameters). 3B is the official judge.                                                                                  |
| **Render / synthetic image**         | A computer-generated image (here made with Blender), not a photo.                                                                                                                   |
| **Sim2real**                         | "Simulation to real": making computer images look like real photos.                                                                                                                 |
| **Segmentation map / mask**          | An image where each object is painted in its own flat colour, so you know which pixel belongs to what.                                                                              |
| **Canny / edge map**                 | An image showing only outlines.                                                                                                                                                     |
| **Depth map**                        | An image where brightness means distance from the camera.                                                                                                                           |
| **Diffusion / Stable Diffusion**     | A type of image-generating AI that builds a picture step by step from noise. "img2img" = start from an existing picture instead.                                                    |
| **ControlNet**                       | An add-on that makes a diffusion model follow a given edge or depth map, so objects stay in place.                                                                                  |
| **Teacher / student / distillation** | Train a small fast network (the student) to copy a big slow one (the teacher).                                                                                                      |
| **U-Net**                            | A common network design for image-in, image-out tasks.                                                                                                                              |
| **GAN / discriminator**              | Two networks competing: one makes images, the other tries to spot the fakes. It pushes realism up.                                                                                  |
| **EPE**                              | _Enhancing Photorealism Enhancement_, a published GAN method for making game graphics look real.                                                                                    |
| **Attack**                           | A small, allowed appearance change chosen to make the AI answer wrongly (e.g. a dark shirt under a dark belt).                                                                      |
| **Failure rate**                     | Share of scenes where the AI's answers on our image differ from its answers on the real photo. Higher is better for Track A.                                                        |
| **FID / KID**                        | Standard realism scores: how far our images' "look" is from real photos. **Lower is better.**                                                                                       |
| **SAM / SAM IoU**                    | Meta's "Segment Anything" model. It cuts images into regions; comparing the regions of original vs generated checks that the structure is kept. Higher is better (1.0 = identical). |
| **CLIP diversity**                   | How visually different the failing images are from each other (CLIP is an AI that turns images into comparable numbers).                                                            |
| **AUC**                              | How well a check separates good from bad (1.0 = perfect, 0.5 = coin flip).                                                                                                          |
| **fp16 / fp32**                      | Half vs full numeric precision. fp16 is faster, but here it broke Qwen.                                                                                                             |
| **Seed**                             | The number that fixes "randomness" so a run can be repeated exactly.                                                                                                                |
| **Kaggle**                           | A website that gives free GPU time; used to run the heavy jobs.                                                                                                                     |
| **Docker / container**               | A sealed box with the code and all its software, so it runs the same on the organisers' machine.                                                                                    |
| **Pareto ranking**                   | You rank high if no one beats you on every goal at once.                                                                                                                            |
| **Candidate**                        | The current best version the team plans to submit.                                                                                                                                  |
| **T1 / genuine vs anti**             | Farhan's protocol: re-check each failure 3 times; "genuine" = a real AI mistake on a valid image, "anti" = not trustworthy.                                                         |
| **v1, v3c, v3d, v3e, seed1**         | Successive versions of Ishmam's generator; **seed1** (an F1 fine-tune, training seed 1) is the final one.                                                                           |
| **E0.x / E1.x**                      | Farhan's experiment IDs (logged in `farhan/EXPERIMENTS.md`).                                                                                                                        |
