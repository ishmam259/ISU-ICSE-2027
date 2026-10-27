# Track A submission checklist (review only; Ishmam submits)

*Written 2026-10-27 by Farhan (TEAM_UPDATE 2026-10-26, task 5) from the starter kit `main` at **`1c96d19`** (26 Oct 2026,
after PR 9 was merged): `README.md` ("Submission Format", "Submitting via pull request", FAQs), `EVALUATION_GUIDE.md`
§1-§8, `track_a/README.md` "Official Submission", `track_b/README.md` "Docker image / Checks / Runtime" (which Track A
refers to), `sample_submission/track_a/`, `docker/`, `tools/encrypt_submission.py`. Re-check against the kit on the day
we submit; the organisers have changed it twice in October.*

Legend: ☐ to check on the Docker image, **(us)** = a risk specific to our pipeline.

## 1. What goes into the folder

| ☐ | Item | Source |
|---|---|---|
| ☐ | `translator.py` defines **`create_translator(device)` at module level**; it returns a `Translator` whose `translate(image, auxiliary_data)` returns one RGB `PIL.Image` of the input size. Files are *parsed* (not run) before the build: a syntax error or a missing module-level entry point rejects the submission. | track_a README; guide §5.1 |
| ☐ | `Dockerfile` whose **last stage starts with `FROM isu-challenge-base`**, built from the kit's `docker/` (Python 3.11, torch 2.6.0 CUDA 12.4, transformers 4.x). Keep torch and the base packages working: the evaluator code runs in our image too. | track_b README "Docker image" |
| ☐ | Any other files the translator needs (student checkpoint, camera model, LED model, palettes), read relative to the folder (`/submission`, read-only). | track_a README |
| ☐ | **Nothing else**: no `generated/`, `simulated/`, `reference/`, `labels/`, `generation_times.json` (the encrypt tool drops these, but keep the folder clean anyway), no masks, no notebooks. | encrypt tool; track_a README |
| ☐ | **(us) No precomputed outputs**: nothing from `shared/*_seed0_30/`, no generated images, no answer caches. "Shipping precomputed outputs" breaks the rules. | guide §3.4 |
| ☐ | **(us) No trace of scenes 30-59**: no file, cache, fit or lookup table built from the withheld scenes or from the old dataset versions that held them (our old Qwen/Moondream caches, `params_halfA` camera fits, HALF_A splits). Checked in the manual review. | guide §2, §3.4 |
| ☐ | **(us) No real photos and nothing fitted at run time from `real/`**: the camera and LED models are fitted once on real 0-29 and shipped as files. At inference the real photo "is not accessible and must not be used". | README FAQ; Lev 2026-10-22 (answer 3) |
| ☐ | Size: ≤ **2,000 MB and 20,000 files** before encryption. Larger weights: download them in the Docker build. | guide §5 |
| ☐ | Fixed seeds everywhere (torch, numpy, random, the crc32 colour picks). Bit-identical output is not required; the same content is. | README FAQ |

## 2. Docker image rules

| ☐ | Rule | Source |
|---|---|---|
| ☐ | No `# syntax=` line, no `VOLUME`, no `LD_PRELOAD` / `LD_AUDIT`, no `RUN --security`, `RUN --network`, `RUN --mount=type=ssh` or `type=secret`. Checked before and after the build. | guide §5.1 |
| ☐ | Build: internet allowed, **≤ 30 minutes**, image **≤ 40 GB including the base**, must not fill the runner's disk. | guide §5 |
| ☐ | All models downloaded **during the build** (e.g. `RUN hf download <repo>` into `HF_HOME=/opt/huggingface`); pinned revisions. Nothing may download at run time (no network). Test with `HF_HUB_OFFLINE=1`. | track_b README; sample Dockerfile |
| ☐ | Files in the image readable by **all users** (`chmod -R a+rX`); the run is an unprivileged user. | track_b README "Runtime" |
| ☐ | `ENTRYPOINT`/`CMD` are ignored; the runner calls the kit's `translate_cli.py` with `--translator-dir /submission`. | track_b README "Runtime" |

## 3. Runtime limits

| ☐ | Limit | Source |
|---|---|---|
| ☐ | GPU ≥ 24 GB (leaderboard: **NVIDIA L4 24 GB**; final timing on `g6e.2xlarge`, L40S), **14 GB RAM**, **4 CPU cores**, **no network**. | guide §5, §6 |
| ☐ | **2 hours for all scenes including model loading**. The scene count is 30 withheld paired scenes **plus "additional unpublished images"** of unknown number, so do not plan on 30. | guide §3, §5 |
| ☐ | File system read-only except **`/tmp` (4 GB)**; `HOME=/tmp`. Caches (torch compile, HF modules) must go to `/tmp` or be baked in. | guide §5; local test command |
| ☐ | ≤ 2 GB output per step. | guide §5.1 |
| ☐ | If `translate` raises for **any** scene, the whole evaluation fails. Wrap scene-specific steps (mask decoding, attack painting) so that a failure falls back to the plain generator output, never an exception. | guide §3.1 |
| ☐ | Errors during the evaluation are **not shown** on the PR (only preflight errors are). Logs are shared on request. | guide §5.1 |

## 4. Inputs at inference, and the mask format (us: main technical risk)

| ☐ | Item | Source |
|---|---|---|
| ☐ | `auxiliary_data` = `stem`, full `label`, `canny`, `segmentation` (= `instance_seg/<stem>_instance_seg.png`, colours in `instance_seg_class_map.json`), `depth` (`depth/png/<stem>_depth.png`). | guide §2, §3.1; `translate_cli.py` |
| ☐ | **(us) The segmentation is the new exact-colour format** (since 17 Oct; scenes 0-29 re-rendered 26/27 Oct). Our old tone-mapped decoder (`seg_decode.py` / masks_v2) does **not** apply: decode by exact legend colour, as `Scripts/newseg_check.py decode_new` does (all pixels of all 1,030 published scenes match). Check the shirt, belt and baby-seat masks the attacks read on the new PNGs. | `Processed Dataset/masks_v3/README.md` |
| ☐ | **(us) The renders of 0-29 changed** (scene_v4). Whatever was fitted on render↔real pairs of the old renders (camera, LED, GAN) should be re-checked on the new renders before the final build. The withheld 30-59 will be in the new version. | dataset commits `6be3ace8`, `e9a8eb3c` |
| ☐ | Unknown stems (`eval_XXXXX` style or other names) must work: no lookup by scene number, no per-stem tables except hash-based picks. | guide §2 |

## 5. Output rules checked in the evaluation

| ☐ | Rule | Source |
|---|---|---|
| ☐ | Exactly one readable image per scene, **same size as its simulated image** (960×540), saved as `generated/<stem>.png` by the runner. | guide §3.1 |
| ☐ | **Copy check:** every generated image vs every real photo (grayscale, 240×135, SSIM); **≥ 0.75 rejects the whole submission**. Renders reach ≤ 0.39. Run this check on our 30 before submitting. | guide §3.4 |
| ☐ | Keep size, framing, viewpoint, objects and geometry; no crop/rotate/mirror; no added/removed/moved objects; no masks or metadata in the image. Validity is also reviewed by hand. | track_a README "Requirements"; guide §3.4 |
| ☐ | Belt under a dark shirt: belt stays in place and is not hidden, removed or moved (Lev 2026-10-22, answer 1). | ORGANISER_REPLY_2026-10-22 |

## 6. How it is scored and timed

- **Preflight**: the same command first translates public `sample_00000`; it must produce one image.
- **Generation time** = wall-clock of the whole generate step (**container start, model loading, all scenes**) ÷ number
  of scenes. Lower ranks better. Re-measured on L40S for the final evaluation.
- **Ranked**: scene failure rate (Qwen2.5-VL-3B on the leaderboard; the final evaluation adds an industrial SUT),
  overall realism (mean of min-max normalised realism metrics **across teams**, so it moves when others submit),
  feature diversity (Hamming), generation time. Pareto fronts, tie-break 0.3 / 0.4 / 0.3. A team missing any objective
  is not ranked.
- Reported only: SAM structure, CLIP diversity, per-feature failure rate.
- Each team's **best** submission is ranked; the organisers announce before the deadline which submission enters the
  final evaluation.

## 7. Encrypting and opening the PR

| ☐ | Step | Source |
|---|---|---|
| ☐ | Team registered with the GitHub usernames of **all** members; we need our **team id** (e.g. `team-07`). Only PRs from registered accounts are evaluated. Do we have it? | README "Participation" |
| ☐ | Develop in a **private** repo. The fork is public: **never push unencrypted code to it, not even in an earlier commit**. | README step 3 |
| ☐ | Install `age`; from the kit root: `python tools/encrypt_submission.py --source track_a/submissions/<team_name> --output submissions/<team_id>/track_a`. Writes `submission.tar.age.000, .001, …` (< 90 MiB each). Commit only these. Organiser key `age126thdf…qzfx329` is in the tool. | README step 3; tool |
| ☐ | PR against `main` changing **only `submissions/<team_id>/track_a/`**, one track per PR. | README step 4; guide §5 |
| ☐ | **3 evaluations per track per 24 h**; every started evaluation counts, **including one cancelled by a newer push**. Do not push fix-ups in quick succession. | README; guide §5 |
| ☐ | Result: PR comment (raw metrics, evaluator commit) + leaderboard (ranking, overall realism). PRs are not merged. | guide §6 |
| ☐ | Deadline **27 Nov 2026 AoE** (code and report); paper 4 Dec. | README "Timeline"; Lev |

## 8. Local dress rehearsal (before the first PR)

From the kit root, with the base image built (`docker build -t isu-challenge-base docker/`):

```bash
TEAM=track_a/submissions/<team_name>
docker build -t isu-track-a "$TEAM"
docker run --rm --gpus all --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HUB_OFFLINE=1 -v "$PWD:/starterkit:ro" -v "$PWD/data:/data:ro" \
    -v "$PWD/$TEAM:/submission:ro" -v "$PWD/$TEAM:/out" \
    --workdir /submission --entrypoint python isu-track-a \
    /starterkit/track_a/translate_cli.py --translator-dir /submission --data-dir /data --output /out --limit 30
```

Then score with `evaluator_cli.py evaluate --failure-model qwen` (track_a README) and, on our side:

1. Data = a **fresh download** of the dataset (new renders, new segmentation), not our old copy.
2. Run once with `--memory 14g --cpus 4` added, to match the RAM/CPU limits.
3. Time the whole `docker run` (container start included) and divide by 30; the official number will differ by hardware.
4. Our mask check on the 30 with **masks_v3 + validity_v3** (30/30), SAM IoU ≥ 0.59, copy-check SSIM < 0.75 vs every real photo.
5. Rename a few stems (e.g. `eval_00001`) to check that nothing depends on the scene number.
6. Inspect the image: `docker run --rm --entrypoint sh isu-track-a -c "find / -xdev -newer /etc/hostname 2>/dev/null | grep -i -E 'real|_0003[0-9]|_0004[0-9]|_0005[0-9]|cache'"`: no real photos, no withheld scenes, no answer caches.

## Open questions for the organisers (via Discord, Ishmam)

1. How many "additional unpublished images" are in the run (the 2-hour limit and our time per scene depend on it)?
2. Do the additional images come with real photos and the same auxiliary channels (segmentation in the new format)?
3. Is the leaderboard time on the L4 used for ranking until the deadline, with only the final ranking on the L40S?
