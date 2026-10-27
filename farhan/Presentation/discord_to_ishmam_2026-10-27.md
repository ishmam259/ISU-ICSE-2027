# Discord message to Ishmam (2026-10-27)

Your tasks for 26–27 Oct are done (1, 2, 4 and 5), plus my answer on the maroon question. Everything is on main (latest `8377a75` plus today's checklist commit). But first, something urgent I found while checking the masks.

## 1. URGENT: the organisers re-rendered scenes 0–29

The HF dataset has two new commits:
- `6be3ace8` (26 Oct): "Withhold paired scenes 30-59; re-render paired scenes 0-29 with scene_v4"
- `e9a8eb3c` (27 Oct): "Paired scenes: phone pose as in the real photo"

What changed and what didn't (I diffed my old copy against a fresh download for 36 scenes):
- **Renders of 0–29: all 30 are new.** They differ by 12–24/255 on average, up to ~230 per pixel. Driver pose and phone pose moved in places (the "phone pose as in the real photo" commit).
- **Canny, depth and instance_seg of 0–29: new as well.**
- **Labels and real photos: unchanged** (byte-identical for all 30).
- **Synthetic scenes (60+): renders unchanged**; only the instance_seg format changed (see 2).
- **Scenes 01030–01059 no longer exist.** The dataset renamed them back to the withheld 00030–00059. If any of your splits or synthetic samples use them, drop them. One of mine did (01034 in synth50).

What this means:
- **Every 0–29 number we have was measured on the old renders.** That covers your evaluator runs (24/30, SAM 0.593–0.604, the seed-1 check), my E1.12 and E1.13, and the judge panel. The withheld 30–59 will be scored on the new version, so **the final candidate has to be rebuilt from the new renders and re-scored.**
- Anything fitted on render↔real pairs of 0–29 was fitted on the old renders: the camera model, the LED model, and the student's GAN fine-tune. Worth re-checking whether a refit on the new renders moves KID or SAM. Your call whether that goes into the 28 Oct–3 Nov realism rounds.
- **Please pull a fresh copy of the dataset** before the next build. Delete the old `images/`, `canny/`, `depth/` and `instance_seg/` for 0–29, so nothing mixes old and new.

## 2. New-format masks: the new ones are right → masks_v3

Contact sheets (render | masks_v2 | new format | where they disagree): `farhan/Processed Dataset/newseg_check/sheet_scored.jpg` and `sheet_synthetic.jpg`. Per-class numbers: `newseg_check/compare.json`.

- The new PNGs decode by **exact legend colour**: every pixel of all 1,030 scenes matches one of the 19 colours, with no tone mapping or anti-aliasing left.
- Where they disagree with masks_v2, the new masks are right every time I looked:
  - **baby (IoU 0 vs v2):** v2 labelled the *blanket* as "baby". The new mask marks the actual baby, and the blanket is background.
  - **co-driver and rear belts (IoU 0):** v2 missed them (e.g. 00063 and 00080 co-driver, 00062 and 00066 rear right). The new masks have them.
  - **driver phone (IoU 0.09):** the new mask has the phone in the hand. v2 and the old PNGs had a fixed blob at the ear.
  - **suitcase (IoU 0.52):** found in scored scenes v2 missed (e.g. 00001, 00008, 00016).
  - Large classes (driver, seats, baby seat, co-driver) agree at IoU 0.88–0.98.
- **masks_v3** = all 1,030 decoded this way (`farhan/Scripts/newseg_check.py build`). It's on Kaggle as private **`farhantahsinkhan/isu-masks-v3`**, same `masks/` layout as isu-masks-v2, so it's a drop-in swap.
- **Mask check recalibrated** on the 30 new renders + 49 synthetic scenes with masks_v3 (`farhan/Processed Dataset/validity_v3/`): edge 0.50, contrast 0.60. It catches **93.5%** of invalid edits (was 87.6%) with the same 1.9% false flags, AUC 0.986. Contrast rises because the small objects are now masked tightly.
- **Rule from now on:** images built from the new renders → masks_v3 + validity_v3. Images built from the old renders (everything up to E1.13) → masks_v2 + the old thresholds.
- **For the submission:** at inference `auxiliary_data["segmentation"]` will be the new exact-colour PNG. If your attacks still decode masks with the tone-mapped logic, they'll pick the wrong pixels (baby, belts, phone). The decoder is about 10 lines (`decode_new` in `newseg_check.py`).

## 3. E1.13: v3e_t015_e110 vs v3e_t015 → keep e110

Your `shared/v3e_t015_e110_seed0_30/` against the E1.12 candidate, Qwen-3B fp32, scenes 0–29 (old renders). Notes: `farhan/Kernels/V1.13_v3e-e110-check/NOTES.md`.

| | v3e_t015_e110 | v3e_t015 |
|---|---|---|
| Qwen-3B fp32 failures | **25/30** | 24/30 |
| Confirmed (3-vote jitter) | **D+ 1: 00027 driver belt, genuine (3/3 votes)**; D− 0 | – |
| Failing scenes, genuine / anti | 21 / 4 | 19 / 5 |
| Mask check v2 | **30/30** | 30/30 |
| KID / FID | 0.1084 / 128.6 | 0.1079 / 127.8 |
| SAM (our kernel) / CLIP | 0.400 / 0.0986 | 0.403 / 0.0995 |
| Moondream (guardrail) | 24 | 24 |

- **E1.10 adds one confirmed genuine belt failure and costs nothing** on validity, realism or diversity. Keep it.
- **00025** doesn't flip on Qwen in my run (it did in yours); that's within noise.
- **Belts under the black shirt, by eye** (`farhan/Kernels/V1.13_v3e-e110-check/belt_closeup.jpg`, render / t015 / e110 / real for 00025, 00027, 00000, 00003): the belt stays in place, with the same path and edges, just low contrast. That's what Lev allows, and it looks like the real photos with black shirts. **Weakest case: 00003**, where the belt is barely visible on black. It's the one I'd show a manual reviewer first. In the 1,060 audit I'll list the worst ones like it.
- I'll repeat E1.13 on your rebuild from the new renders, with masks_v3.

## 4. Maroon: keep your version

Per-scene replacement (a scene that drew maroon gets one of the other five dark colours by a separate crc32) is fine. It achieves what E1.10 meant (no maroon) without reshuffling every other scene's colour, so the other 22 stay pixel-identical. No rebuild needed for this.

## 5. Paper

- `farhan/Report/README.md` **open items rewritten**: the organiser answers and the candidate are closed. The new list:
  1. re-rendered 0–29 (rebuild + re-score);
  2. masks_v3 in the mask check;
  3. fine-tune rounds;
  4. judge panel;
  5. efficiency on the final image;
  6. paper format and page limit.
- **Evaluation protocol for 0–29 drafted** as section **3.0** of `farhan/Report/evaluation_protocol.md`. It covers the release-fixes kit, Qwen fp32 with all labels, real vs generated, 30 scenes with noise of ±1–2 (seed 24 vs 23, E1.12's three unconfirmed differences), jitter-confirmed genuine/anti, validity (mask check 30/30 + SAM ≥ 0.59), realism with a paired bootstrap, the seed-agreement rule, and a paragraph on the scene_v4 re-render and masks_v3.
- 3.8.2 / 3.8.3 already cover E1.12. I'll add E1.13 and the panel once your judge results are in.

## 6. Submission checklist: `farhan/Report/submission_checklist.md`

Written from the kit's current `main` (`1c96d19`, 26 Oct, PR 9 merged): README, EVALUATION_GUIDE, both track READMEs, `sample_submission/`, `docker/` and the encrypt tool. Each item cites its source, with a ☐ to tick on your image. Things that could actually bite us:

1. **Segmentation format at inference.** It's the new exact-colour PNG (point 2). An old decoder silently paints the wrong pixels.
2. **If `translate` raises on any scene, the whole evaluation fails**, and errors during the evaluation aren't shown on the PR. Wrap the attack and mask steps so a scene falls back to the plain generator output instead of raising.
3. **No real photos at run time, nothing from scenes 30–59 in the image.** No old caches, no HALF_A fits, no `params_halfA`, no `shared/` outputs. "Shipping precomputed outputs" breaks the rules, and all of this is checked in the manual review.
4. **Copy check:** every generated image vs every real photo, grayscale 240×135 SSIM ≥ 0.75 rejects the whole submission (renders reach ≤ 0.39). I can run it on our 30 for you.
5. **Limits:**
   - Runtime: 24 GB GPU (leaderboard L4; final timing on the L40S), **14 GB RAM, 4 CPU cores**, no network, 2 h total including model loading.
   - File system: `/tmp` is the only writable place (4 GB), the run is an unprivileged user (files need `a+rX`), and ENTRYPOINT/CMD are ignored.
   - Docker build: ≤ 30 min, image ≤ 40 GB including the base, no `# syntax=` / `VOLUME` / `LD_PRELOAD` / `RUN --network|--security|--mount=ssh|secret`.
   - Submission: ≤ 2,000 MB and 20,000 files before encryption.
6. **Time = container start + model loading + all scenes ÷ number of scenes.** The run is the 30 withheld scenes **plus an unknown number of "additional unpublished images"**, so the 2 h limit depends on that count.
7. **PR mechanics:**
   - Register the GitHub usernames of **both** of us and get our **team id**.
   - Develop in a private repo: **never push unencrypted code to the public fork, not even in an old commit**.
   - Encrypt with `python tools/encrypt_submission.py --source track_a/submissions/<team> --output submissions/<team_id>/track_a` (needs `age`).
   - The PR touches only `submissions/<team_id>/track_a/`.
   - **3 evaluations per 24 h, and a push that cancels a running evaluation still counts.**
8. **Ranking:** realism is normalised **across teams**, so it moves when others submit. The organisers announce before the deadline which of our submissions enters the final evaluation.

The checklist ends with a **local dress rehearsal**:
- Run the kit's exact `docker run` command (`--network none --read-only --tmpfs /tmp`, unprivileged, `HF_HUB_OFFLINE=1`), plus `--memory 14g --cpus 4`, on a fresh dataset download.
- Time the whole run.
- Our mask check (masks_v3, 30/30), SAM ≥ 0.59, and the copy check.
- Rename a few stems to `eval_XXXXX`, so nothing depends on the scene number.
- Grep the image for real photos, withheld scenes and caches.

Send me the image (or the Dockerfile + folder) when it's up and I'll go through it item by item.

## 7. What I need from you

1. **A fresh dataset pull + rebuild of `v3e_t015_e110` on the new renders** (30 scored images, as before), so I can redo E1.13 with masks_v3. Then the 1,060 rebuild for the black-shirt belt audit.
2. **Our team id**, and whether both GitHub usernames are registered.
3. Could you ask the organisers on Discord:
   1. How many "additional unpublished images" are in the Track A run (for the 2 h limit and our time per scene)?
   2. Do those images have the same auxiliary channels (new-format segmentation)?
   3. Was the 26/27 Oct re-render the final version of 0–29?
4. Your call: **refit camera / LED / GAN on the new renders** before the realism rounds, or in them?
