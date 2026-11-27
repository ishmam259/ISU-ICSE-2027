# Track A submission (IUT_event_horizon)

Source of the official submission folder (starter kit `release-fixes`, "Official Submission" in `track_a/README.md`):
`translator.py` defines `create_translator(device)`, and the `Dockerfile` starts `FROM isu-challenge-base`.

| File | What |
|---|---|
| `translator.py` | Runs the candidate `f1cand_seed1` (student `gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt`, the F1 round-2 GAN fine-tune; `sim2real.pipeline2.pipeline2_v3d`, `shirt="v3e"`, `e110=True`, `light_gain=1.2`, `belt_guard=1.6`, seed 0) from `auxiliary_data`. It reads no real photos and downloads nothing. Masks: exact legend colours (masks_v3, the format since 17 Oct); an image with more than 0.1% unmatched pixels is old-format and goes to `seg_decode_rt.py`. Any exception in a scene returns the render unchanged, so one scene can't stop the evaluation. |
| `seg_decode_rt.py` | Copy of Farhan's masks_v2 decoder (`farhan/Scripts/seg_decode.py`) that takes the label and instance_seg image directly; only used for old-format PNGs |
| `assets/` | The decoder's colour table, fitted model and class map (copied from masks_v2 and the dataset) |
| `check_decoder.py` | Checks `seg_decode_rt.py` against masks_v2 (old-format PNGs): identical on scenes 0-29 of the old renders (2026-10-26) |
| `build_folder.py` | Assembles the folder (adds `sim2real/` and `weights/`, checks the weights' sha256) into `track_a/submissions/IUT_event_horizon/` (gitignored) |
| `qwen_attack.py` | 2026-11-12: appearance-only adversarial perturbation of the garage scenes against Qwen2.5-VL-3B-Instruct (revision `66285546`), see below. Since 2026-11-24 only used by `fit_uap.py`; not in the folder |
| `fit_uap.py` | 2026-11-24: fits the one precomputed perturbation (`weights/uap_first30_eps4_s8.npy`) that `translator.py` adds to every garage scene, on scenes 0-29 only, see below |
| `Dockerfile` | Adds `opencv-python-headless` to the base image (since 2026-11-24 nothing else: no model is needed for the perturbation at run time) |
| `recheck.py` | Re-checks the built folder on a new dataset release: what changed, render shift on 0-29 (refit the camera/LED models?), masks, translation (Docker or in-process), mask check, copy check, and a `dev30/` folder for the official evaluator. Dry run on the current data (2026-10-31): nothing changed, 1,000 translated without fallback, 74 flagged (0-29: 2), max SSIM 0.457 |

Build and test (from the repo root):

```bash
python track_a/submission/build_folder.py --weights <folder with gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt, camera_model_first30_blur0.npz, led_model_first30.npz>
python <starter kit>/track_a/translate_cli.py --translator-dir track_a/submissions/IUT_event_horizon --data-dir data \
    --output <out> --device cpu --limit 30
```

2026-10-30, switched to the seed1 student (sha256 `48ca785c...`; camera and LED models unchanged). CPU run of scenes 0-29
and 60-89 (`--limit 60`): 54.0 s; the output differs from `shared/f1cand_seed1_1000/` by 0.40/255 on average (worst
scene 0.50/255), and from the old candidate by 3.0/255. No scene fell back to the render.

2026-10-30, Docker (image built from the kit's `docker/` base and this folder), run with the kit's `translate_cli.py`
under `--network none --read-only --tmpfs /tmp --user 1000:1000 --memory 14g --cpus 4`, all 1,000 scenes
(0-29, 60-1029) on a laptop GPU:
- 566.5 s to translate (0.57 s/scene), 959 s including container start and model loading;
- the output differs from `shared/f1cand_seed1_1000/` by 0.30/255 on average (worst scene 0.41/255); no fallbacks;
- container memory flat at 0.98-1.01 GB. The first full run stopped at scene 927 because memory grew by about
  7.5 MB a scene (sim2real's per-scene `lru_cache`s plus the scene files in `/tmp`, which is RAM in the container).
  `translator.py` now clears both after every scene; the output is unchanged;
- no real photos, scenes 30-59 or cache files in the image.

2026-10-31, **R1: cabin light 1.2x** (`LIGHT_GAIN = 1.2` in `translator.py`; `pipeline2_v3d(..., light_gain=1.2)`,
`make_submission --light-gain 1.2`). The track's overall realism is the mean of 16 metrics normalised across teams, not
KID alone, and our images were darker than the real photos (mean 67 vs 91 of 255): worse than the untouched renders
on Wasserstein, fractal similarity and Inception Score. Scaling the per-scene cabin level (capped at 1.0), scenes 0-29,
official evaluator on one machine (session 44):

| Light | Qwen failures /30 | belt flips | KID | FID | SAM IoU | 16-metric proxy | mask check flagged /30 |
|---|---|---|---|---|---|---|---|
| 1.0x (before) | 27 | 9 | 0.1005 | 121.1 | 0.679 | 0.65 | 3 |
| **1.2x** | **27** | 11 | 0.0987 | 119.5 | **0.697** | 0.77 | 2 |
| 1.4x | 25 | 10 | 0.0985 | 119.2 | 0.691 | 0.81 | 0 |

The proxy is the kit's min-max over these variants only; a 2-fold check (choose on half of 0-29, measure on the other)
picks 1.4x both ways, with 1.2x next. 1.2x was chosen because it keeps the failure count. Full 1,000-scene build
(`ISU_artifacts_private/r1_build/`): mask check 91 flagged (was 107; low belts 43 of 458, was 69), the 16 new flags
checked by eye (threshold crossings, nothing moved), copy check max SSIM 0.457. Docker offline run of all 1,000 scenes with the rebuilt image (same
restrictions as below): 547.6 s to translate (0.55 s/scene), 799 s in all; no fallbacks; 0.30/255 from the build (worst
0.43).

2026-10-31, **inputs in memory** (no output change): `translator.py` puts each scene's arrays in `sim2real.data.MEMORY`
under the paths the generator reads instead of writing PNGs to `/tmp` (only the label is written). In-process, laptop
GPU, 62 scenes: 0.461 → 0.268 s/scene, bit-identical on GPU and CPU. Docker offline run of all 1,000 scenes, same
restrictions: 216.5 s to translate (0.22 s/scene, was 547.6 s), 481 s in all (was 799 s), all 1,000 images
pixel-identical to the R1 Docker run, memory flat at 0.95-0.97 GB (`ISU_artifacts_private/docker_test_io/`).

2026-10-31, **belt guard and faster stages**:
- belt guard (`BELT_GUARD = 1.6`; `pipeline2_v3d(..., belt_guard=1.6)`, `make_submission --belt-guard 1.6`): Farhan's mask
  check flagged 43 driver belts, all on drivers whose shirt is already black in the render (we never repaint those);
  24 of them are flagged on the untouched render too. In the other 19 our low light took a borderline belt under the
  check's threshold, so when the generated belt is invisible (`attacks.belt_visibility`, a port of the check's test,
  identical on all 458 belt scenes) but the render's is not, the scene is made again at light 1.6. It fires on 19 of
  1,000 scenes and on none of 0-29, so the scored scenes are unchanged. Mask check: 74 flagged (was 91), low belts 25
  (the untouched renders: 26). The other flags fail only contrast_keep (edges 0.85-0.98): the low light lowers an
  object's contrast, an appearance change;
- exact speed-ups: the camera model's vignette and sensor noise are the same for every scene (fixed seed) and are now
  computed once (62 -> 21 ms), the legend lookup uses `searchsorted` and the protection mask `bincount`;
- Docker offline, all 1,000 scenes, same restrictions: 169.0 s to translate (was 216.5 s), 430 s in all (0.43 s/scene,
  was 481 s); only the 19 guarded scenes differ from the previous run, every other image is pixel-identical; memory
  flat at about 1.0 GB (`ISU_artifacts_private/docker_test_v2/`);
- odd inputs (15 cases: no canny/depth/segmentation/label/auxiliary data, label missing keys, RGBA, grayscale, JPEG,
  1280x720, a 1920x1080 render with 960x540 channels, renamed and odd stems, an all-black render): no exception, always
  an RGB image of the input's size; missing depth/segmentation/label or mismatched channel sizes return the render.

Before R1, 2026-10-31, official evaluator (kit release-fixes `5bf384f`, Qwen fp32) on scenes 0-29, both on the same machine:

| | Qwen failures /30 | belt flips | presence flips | KID | FID | SAM IoU |
|---|---|---|---|---|---|---|
| Docker output (above) | 25 | 8 | 0 | 0.1005 | 121.3 | 0.679 |
| `shared/f1cand_seed1_1000/` (the build) | 28 | 9 | 1 | 0.1001 | 121.6 | 0.680 |

The build reproduces its earlier score exactly (28/30, KID 0.1001). The three scenes that differ (00004, 00026, 00027)
fail on the build through Qwen's `baby` answer and pass on the Docker output, whose pixels differ by 0.30/255 on
average (different GPU numerics). That is Qwen's known brittleness (5-11 of 43 scenes flip on invisible edits), not a
change in the generator; realism and SAM agree to the third decimal.

2026-10-27, old candidate `v3e_t015_e110` (student `student_v3d_s15.pt`), on the re-rendered dataset (commit `e9a8eb3c`):
- the CPU run translated scenes 0-29 in 30.4 s;
- the output differs from `shared/v3e_t015_e110_v4_seed0_30/` by 0.44/255 on average (worst scene 0.51/255);
- the decoded masks are identical to masks_v3 on scenes 0-29 and 10 synthetic scenes;
- an old-format PNG gives exactly the masks_v2 decoder's output;
- a scene without a label returns the render instead of raising.

(2026-10-26, old renders: 48.9 s; 1.3/255 against `shared/v3e_t015_e110_seed0_30/`.)

Farhan's checklist (`farhan/Report/submission_checklist.md`), checked 2026-10-31; the kit is unchanged since it was
written (`main` `1c96d19`, `release-fixes` `5bf384f`):
- folder: `translator.py` with a module-level `create_translator`, `Dockerfile` (`FROM isu-challenge-base`, no forbidden
  directives), `sim2real/`, `seg_decode_rt.py`, `assets/`, `weights/`; 15 files, 94 MB; no outputs, masks, real photos,
  caches or anything of scenes 30-59;
- seeds: fixed, and every per-scene pick hashes the stem; renamed stems (`eval_00001`-`00003`, copies of 00060, 00500,
  01000) translate without fallback and differ from the same scenes under their own names by 2-4/255 (the stem-seeded
  shirt picks);
- Docker, limits, offline, unprivileged, `/tmp` and memory: the 1,000-scene run above (959 s; per-scene limits below);
- copy check on all 1,000 Docker outputs vs every real photo 0-29: max SSIM 0.458 (limit 0.75);
- Farhan's mask check (masks_v3, validity_v3) on the Docker output: 108 of 1,000 flagged (0-29: 3/30), against 107
  (3/30) for the build; the 5 scenes that differ cross a threshold.

Time limits (kit main `7039980`, 2026-11-03, replacing the 2-hour limit for the whole run): 15 minutes to load the
model, then at most 2 minutes per `translate()` call, timed by the runner from outside the container, one scene at a
time; a call that raises or runs over keeps the simulated image, and after 3 restarts the rest stay untranslated. The
preflight on `sample_00000` runs under the same limits and a rejection there uses up no evaluation. Ours: about 40 s to
load, 0.25 s per scene in Docker on the laptop GPU (2026-11-04).

Organiser answers (Discord, 2026-10-31): at most 100 hidden images, the 2-hour limit is only a safety cap (since replaced, above), the hidden
scenes have the same channels (new segmentation format), and scenes 0-29 will be re-rendered again soon. When that
lands, re-run on the new 0-29: the official evaluator, the mask check, the copy check and the Docker test, and check
that the camera and LED models (fitted on 0-29 pairs) still match (`ORGANISER_QUESTIONS.md`). All of it, except the official
evaluator (Qwen fp32 needs about 16 GB of GPU memory), is one command:
`python track_a/submission/recheck.py --new-data data_new --download --docker --kit <starter kit> --out <dir>`.

Submitted 2026-11-05 as team `iut-event-horizon` (the id the runner uses; folder `submissions/iut-event-horizon/track_a`): encrypted with the kit's `tools/encrypt_submission.py` (15 files, 93.8 MB, 2 parts)
in the fork `ishmam259/Starterkit-ICSE-2027`, branch `team-3-track-a`, on kit main `5b304e5`; pull request isu-challenge/Starterkit-ICSE-2027#19. Deadline for the final
27 Nov 2026 AoE.

**Official result (2026-11-05, withheld scenes 30-59, NVIDIA L4, evaluator `7039980`):** failures 23/30 (0.767),
KID 0.1132, FID 129.8, SAM IoU 0.719, CLIP diversity 0.090, feature diversity 0.233, 0.53 s/scene (runner-timed, incl.
loading), 0 untranslated, 0 timeouts. The organisers' dry run (untouched renders, SAM 1.0): 23/30, KID 0.1307, FID 132.6,
CLIP 0.071, feature diversity 0.226, 0.31 s/scene. Same failures, better realism and diversity, slower. The realism gain
is smaller than on 0-29 (KID 0.134 -> 0.099 there, 0.131 -> 0.113 here): the generator is fitted on 30 photos.

Don't encrypt or submit; Ishmam does that.

2026-11-12, **appearance-only perturbation (`qwen_attack.py`)**. Organiser ruling (Discord, 2026-11-11): perturbations
are allowed as long as the scene stays realistic and valid. For garage scenes (`env == "GARAGE"`: the paired scenes;
the other 1,000 skip it and are unchanged) the translator output goes through a projected-gradient perturbation of at
most 4/255 per pixel (PSNR about 42-44 dB), so nothing in the scene moves, appears or disappears:
1. Qwen's answer on our own image with the evaluator's prompt (no real photo is read);
2. target = that answer text with up to two presence features that read NO switched to YES (co-driver, rear-left
   passenger, then objects on the co-driver seat, suitcase); every other answer is kept;
3. sign-gradient steps on the image through a torch copy of Qwen's preprocessing (bicubic resize, normalisation,
   14-pixel patches), loss = cross-entropy of the flipped tokens + 0.2 x the whole answer; weights frozen, gradient
   checkpointing (peak GPU memory about 11 GB);
4. stop when a flipped token leads by 1 logit and Qwen's greedy answer on the rounded uint8 image reads YES, or at
   80 s from the start of `translate()` (limit 120 s); any error keeps the un-attacked image.
Deterministic (no random numbers). Developed and checked on scenes 0-29 only.

Kit `translate_cli.py` on the built folder, scenes 0-29 (s154), scored with the evaluator's Qwen against its answers on
the real photos: 30/30 failures (was 27/30 without the attack), all 30 attacks verified, 5-53 steps, 8-29 s a scene on
a fast GPU. With the attack budget cut to 16 s (a stand-in for a GPU about 5x slower): 29/30. Earlier variants: a target
built from the label instead of Qwen's answer undid natural failures (28/30); an averaged loss over the whole answer
never flipped the target (24-26/30). The runner's L4 is slower, so expect more scenes to stop at the budget.

**Official result (2026-11-12, kit commit `e6010a6`, withheld scenes 30-59, NVIDIA L4, evaluator `5b304e5`):** failures
30/30 (1.000), feature failure rate 0.361, KID 0.1112, FID 130.9, SAM IoU 0.623, CLIP diversity 0.092, feature diversity
0.234, 40.4 s/scene (runner-timed, incl. loading), 0 untranslated, 0 timeouts. Leaderboard: 1st (all three leading teams
on the first Pareto front; weighted score 0.498 vs 0.404 and 0.400). Against the previous entry (23/30): realism
normalised across teams 0.426 -> 0.265 (FID 129.8 -> 130.9, SAM IoU 0.719 -> 0.623), slower (0.53 -> 40.4 s/scene).

2026-11-12, **smooth perturbation (`ATTACK_SCALE = 8`)**. The official run of `e6010a6` lost realism on the paired
pixel metrics (normalised realism 0.426 -> 0.265): LBP similarity 0.928 -> 0.715, histogram intersection 0.783 -> 0.653,
KL 0.276 -> 0.484. The full-resolution sign-gradient noise changes the radius-1 local binary patterns and spreads the
colour histograms. The perturbation now lives on a grid 8x coarser than the image and is upsampled bilinearly (still at
most 4/255 per pixel). Scenes 0-29, kit paired metrics against the real photos (s155):

| variant | Qwen failures | LBP | histogram | KL | SSIM | s/scene (fast GPU) |
|---|---|---|---|---|---|---|
| no perturbation | 25/30 | 0.941 | 0.752 | 0.328 | 0.529 | - |
| full resolution (e6010a6) | 30/30 | 0.702 | 0.664 | 0.492 | 0.496 | 16.6 |
| grid /4 | 30/30 | 0.890 | 0.754 | 0.324 | 0.519 | 12.8 |
| **grid /8 (this)** | **30/30** | **0.922** | **0.755** | **0.324** | **0.524** | 14.4 |
| grid /16, eps 8 | 30/30 (28 verified) | 0.931 | 0.755 | 0.327 | 0.525 | 16.5 |
| full resolution, eps 2 | 29/30 | 0.765 | 0.676 | 0.435 | 0.518 | 20.8 |

Built folder through the kit's `translate_cli` (s156): 30/30 with the evaluator's Qwen in bf16 and in fp32, all 30
attacks verified, 9-27 s a scene; with the budget cut to 16 s: 30/30 (26 verified; full resolution gave 29/30 there).

**Official result (2026-11-12, kit commit `9c6f708`, withheld scenes 30-59, NVIDIA L4, evaluator `5b304e5`):** failures
30/30 (1.000), feature failure rate 0.308, LBP 0.926, histogram intersection 0.785, KL 0.264, SSIM 0.515, KID 0.1300,
FID 137.4, SAM IoU 0.674, CLIP diversity 0.087, feature diversity 0.234, 42.0 s/scene (runner-timed, incl. loading),
0 untranslated, 0 timeouts. Leaderboard: 1st (weighted score 0.498 vs 0.400 and 0.315). Against `e6010a6`: the paired
pixel metrics are back at the un-attacked level (LBP 0.715 -> 0.926, histogram 0.653 -> 0.785, KL 0.484 -> 0.264) and
realism normalised across teams rose 0.259 -> 0.337, but KID 0.111 -> 0.130 and FID 130.9 -> 137.4: the smooth pattern
still moves the Inception features. Next: keep the paired metrics and win back KID/FID (tuned on scenes 0-29 only).

2026-11-12, **shrink after a verified attack (`ATTACK_SHRINK`, `ATTACK_SHRINK_SAFETY = 1`)**. KID/FID of the official
`9c6f708` run rose (0.111 -> 0.130, 137.4) and scale with the size of the perturbation, not its grain. Scenes 0-29, FID/KID
with the kit's `evaluate_realism` (30 generated vs 30 real photos), paired metrics vs the real photo, Qwen (bf16) vs its
answers on the real photos (s157, s158, s160):

| variant | Qwen failures | attacks verified | KID | FID | LBP | histogram | KL |
|---|---|---|---|---|---|---|---|
| no perturbation | 25/30 | - | 0.098 | 119.5 | 0.941 | 0.752 | 0.328 |
| grid /8, eps 4 (9c6f708) | 30/30 | 30 | 0.129 | 133.7 | 0.922 | 0.754 | 0.324 |
| grid /16, eps 4 | 30/30 | 24 | 0.135 | 137.2 | 0.936 | 0.754 | 0.324 |
| grid /32, eps 4 | 30/30 | 7 | 0.133 | 140.4 | 0.941 | 0.754 | 0.325 |
| grid /8, eps 3 | 30/30 | 29 | 0.122 | 130.2 | 0.928 | 0.754 | 0.322 |
| grid /8, eps 2 | 30/30 | 23 | 0.107 | 122.4 | 0.935 | 0.753 | 0.322 |
| eps 4 + shrink (smallest verified multiple) | 30/30 | 30 | 0.109 | 124.0 | 0.935 | 0.753 | 0.322 |
| **eps 4 + shrink + one step (this)** | **30/30** | 30 | **0.114** | **126.8** | 0.931 | 0.753 | 0.322 |
| eps 4 + shrink + two steps | 30/30 | 30 | 0.122 | 130.2 | 0.928 | 0.754 | 0.322 |

After a verified attack the translator tries 0.25, 0.375, ..., 0.875 times the (unrounded) perturbation, takes the smallest
that Qwen still answers YES on, and keeps one grid step more: the smallest one sits at the edge (with Qwen in fp32 it lost
scene 22). Shrinking the rounded perturbation instead leaves half-integer steps that round to even values and comb the
histogram (0.69, KL 0.40). Each try is one Qwen answer, inside the same 80 s budget; when the budget is used up the full
perturbation is kept.

Built folder through the kit's `translate_cli` (s161): 30/30 with the evaluator's Qwen in bf16 and in fp32, all 30 attacks
verified, 20-49 s a scene on a fast GPU; KID 0.114, FID 126.2, LBP 0.929, histogram 0.754, KL 0.323. With the budget cut to
16 s: 30/30 in bf16 and fp32 (23 verified; no time left to shrink, KID 0.133).

**Official result (2026-11-13, kit commit `1aa2ef3`, withheld scenes 30-59, NVIDIA L4, evaluator `5b304e5`):** failures
30/30 (1.000), feature failure rate 0.321, LBP 0.932, histogram intersection 0.785, KL 0.266, SSIM 0.516, KID 0.1244,
FID 135.6, SAM IoU 0.691, CLIP diversity 0.097, feature diversity 0.234, 69.2 s/scene (runner-timed, incl. loading),
0 untranslated, 0 timeouts. Leaderboard: 1st (weighted score 0.507 vs 0.400 and 0.300; realism normalised across teams
0.337 -> 0.361). KID moved less than on 0-29 (0.130 -> 0.124, against 0.129 -> 0.114 there): on the slower L4 the 80 s
budget probably ends before the shrink tries on many scenes, which then keep the full perturbation. Next: a cheaper
shrink (fewer Qwen answers per scene), tuned on scenes 0-29 only.

2026-11-13, **cheaper checks and a checked safety step (`ATTACK_CHECK_SLACK = 16`)**. The official `1aa2ef3` run took
69 s/scene and KID only fell to 0.124: on the slower L4 the 80 s budget ends before the shrink tries. Each check now
generates Qwen's answer only up to the flipped values (+16 tokens) instead of the whole answer; greedy decoding is a prefix
process, so the verdict is the same (on 0-29 the full answer agreed on every final image). This also found a flaw: the
multiple one grid step above the smallest verified one was never checked itself, and with a short budget scene 25 kept a
0.5 multiple that Qwen did not answer YES on (29/30). The safety step is now checked too, walking up the grid, else the full
perturbation is kept. Scenes 0-29 (s163, s164; budgets below 80 s stand in for a slower GPU):

| variant | budget | Qwen failures bf16 / fp32 | KID | FID | s/scene (fast GPU) |
|---|---|---|---|---|---|
| full checks (1aa2ef3) | 80 s | 30 / 30 | 0.113 | 125.1 | 24.3 |
| full checks (1aa2ef3) | 30 s | 30 / 30 | 0.116 | 126.8 | 23.0 |
| short checks, unchecked safety step | 30 s | 29 / 29 | 0.112 | 125.0 | 16.4 |
| **short checks, checked safety step (this)** | 80 s | **30 / 30** | 0.113 | 126.0 | 17.0 |
| **short checks, checked safety step (this)** | 30 s | **30 / 30** | 0.113 | 126.6 | 17.6 |
| **short checks, checked safety step (this)** | 20 s | **30 / 30** | 0.115 | 126.8 | 16.3 |

Built folder through the kit's `translate_cli` (s165): 30/30 with the evaluator's Qwen in bf16 and in fp32, 13-29 s a scene
(was 20-49), KID 0.116, FID 126.2; with the budget cut to 16 s: 30/30 in bf16 and fp32, KID 0.122 (the previous folder
0.133 there).

**Official result (2026-11-13, kit commit `fb46189` = the files of `d5de34a`, withheld scenes 30-59, NVIDIA L4, evaluator
`5b304e5`):** failures 30/30 (1.000), feature failure rate 0.329, LBP 0.933, histogram intersection 0.784, KL 0.265,
SSIM 0.517, KID 0.1233, FID 135.6, SAM IoU 0.708, CLIP diversity 0.099, feature diversity 0.234, 47.4 s/scene
(runner-timed, incl. loading; was 69.2), 0 untranslated, 0 timeouts. Leaderboard: 1st (weighted score 0.514 vs 0.400 and
0.300; realism normalised across teams 0.361 -> 0.368). The faster checks work on the L4, but KID barely moved
(0.1244 -> 0.1233) although 0-29 suggested about 0.116: the KID gain measured on 0-29 does not carry over to the withheld
scenes one to one. `d5de34a` itself was rejected (3 Track A evaluations per 24 h); `fb46189` is an empty commit on top of
it that re-triggered the evaluation.

2026-11-13, **colour curve in the camera model (`COLOUR_CURVE`)**. Only realism is left to gain (30/30 failures; feature
diversity is fixed by the labels once every scene fails). The histogram-type metrics (histogram intersection, KL,
Wasserstein, MSE, GLCM) still sat far from the real photos. A per-channel quantile map from our outputs on scenes 0-29
(without the attack) to their real photos (960x540), blended with the identity at strength 0.6
(`weights/colour_curve_first30_a06.npz`, 513 knots per channel), is applied in float inside `apply_camera`, after the
sharpening and before the sensor noise and the JPEG round-trip, so it does not comb the histogram the way a uint8 LUT does.
Fitted on 0-29 only. Leave-one-scene-out on 0-29 without the attack (strength 0 / 0.6 / 0.75 / 1.0): histogram
0.752 / 0.800 / 0.807 / 0.816, KL 0.328 / 0.215 / 0.199 / 0.187, KID 0.099 / 0.102 / 0.103 / 0.108; 0.6 keeps most of
the gain for the least KID. Built folder through the kit's `translate_cli` on scenes 0-29 (s167, vs the previous folder s165):

| budget | Qwen failures bf16 / fp32 | histogram | KL | Wasserstein | GLCM | MSE | SSIM | LBP | KID | FID |
|---|---|---|---|---|---|---|---|---|---|---|
| 80 s, previous | 30 / 30 | 0.753 | 0.322 | 21.4 | 7.44 | 2681 | 0.526 | 0.929 | 0.1155 | 126.2 |
| **80 s, this** | **30 / 30** | 0.805 | 0.201 | 12.3 | 5.58 | 2382 | 0.535 | 0.920 | 0.1136 | 127.0 |
| 16 s, previous | 30 / 30 | 0.754 | 0.323 | 21.4 | 7.42 | 2681 | 0.525 | 0.924 | 0.1223 | 130.4 |
| **16 s, this** | **30 / 30** | 0.806 | 0.199 | 12.3 | 5.58 | 2382 | 0.534 | 0.908 | 0.1245 | 131.5 |

The attack verified 29/30 at 80 s (scene 27 hit the 60-step cap) and 25/30 at 16 s, but Qwen failed every final image.
18.4 s/scene on the fast GPU. Scenes 30-59 never used.

2026-11-23, **brightness map and colour target per lighting setting (`SETTING_LIGHT`)**. The official result of the colour
curve (`f1b315f`, withheld scenes) moved the histogram metrics (histogram 0.784 -> 0.818, KL 0.265 -> 0.184) but KID and FID
got worse (0.123 -> 0.137, 135.6 -> 145.0), and the paired metrics stayed far from the other teams (MSE 2596 vs about
1760-1920, correlation 0.740 vs 0.80-0.82). A homography test showed the gap is not geometric; it is where the light falls
(the real camera auto-exposes, the windows are blown out). For the garage scenes, keyed by the label's
(`exposure_compensation`, `light_front`) — the four lighting settings of the paired scenes — `apply_camera` now multiplies
the image by that setting's brightness map (mean over its scenes 0-29 of blurred real luminance / blurred our luminance,
sigma 32; one gain for R, G and B: a per-channel map put colour blotches from other scenes' objects onto the seats) and then
maps the image's own per-channel quantiles to that setting's real-photo quantiles (`weights/light_gain_first30_lum_s32.npz`),
in float before the sensor noise and JPEG. It replaces `COLOUR_CURVE` for those scenes; other scenes keep the curve.
Fitted on scenes 0-29 only. Leave-one-scene-out on 0-29 without the attack (vs the curve): MSE 2393 -> 1899, correlation
0.754 -> 0.803, NMI 0.132 -> 0.148, Wasserstein 12.6 -> 5.3, KID 0.106 -> 0.112. Built folder through the kit's
`translate_cli` and `evaluator_cli` (Qwen) on scenes 0-29, attack budget 80 s (vs the curve folder, s167):

| folder | Qwen failures | histogram | KL | Wasserstein | MSE | correlation | SSIM | GLCM | LBP | KID | FID | SAM IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colour curve (`f1b315f`) | 30 | 0.805 | 0.201 | 12.3 | 2382 | – | 0.535 | 5.58 | 0.920 | 0.1136 | 127.0 | – |
| **this** | **30** | 0.921 | 0.036 | 4.65 | 1832 | 0.810 | 0.547 | 7.00 | 0.894 | 0.1132 | 128.3 | 0.679 |

The paired and histogram numbers on 0-29 are in-sample (the maps are fitted on these scenes); the leave-one-scene-out
numbers above are the honest estimate. SAM without the attack on 0-29: 0.671 (curve) -> 0.680 (this). The attack verified
on all 30 scenes; 18.3 s/scene on the fast GPU. With a 4 s budget the attack verifies nothing and only 23/30 fail, so the
80 s budget stays. Scenes 30-59 never used.

2026-11-23, **texture fix for the brightness map (`SETTING_DETAIL`)**. The official result of `2b4af3e` (withheld scenes)
kept 30/30 and moved the paired and histogram metrics (MSE 2596 -> 2113, correlation 0.740 -> 0.789, histogram 0.818 ->
0.919, KL 0.184 -> 0.044, Wasserstein 10.0 -> 4.96) but texture got worse (GLCM 3.53 -> 10.70, VGG 0.708 -> 0.761, LBP
0.925 -> 0.903, FID 145 -> 147). The kit's GLCM distance is mostly the difference in GLCM contrast, and ours was too high
(scenes 0-29, distance 1: 51 vs the real photos' 37): the multiplicative map and the quantile stretch amplify fine texture
as well as the light. After the map and the colour target, `apply_camera` now keeps only their low frequencies (Gaussian
sigma 1.5) and adds back 0.85 x the fine detail of the image from before the map. Tested on the recorded camera inputs of
scenes 0-29 (no attack; sigma 1-6, detail 0.7-1.0, JPEG 40-85); sigma 1.5 / 0.85 with the normal JPEG 85 was the best
trade against SAM (JPEG 70 on top: VGG 0.636 but SAM 0.634). Built folder through the kit's `translate_cli` and
`evaluator_cli` (Qwen) on scenes 0-29, attack budget 80 s:

| folder | Qwen failures | histogram | KL | Wasserstein | MSE | correlation | SSIM | GLCM | LBP | VGG | KID | FID | SAM IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| brightness map (`2b4af3e`) | 30 | 0.921 | 0.036 | 4.65 | 1832 | 0.810 | 0.547 | 7.00 | 0.894 | 0.694 | 0.1132 | 128.3 | 0.679 |
| **this** | **30** | 0.919 | 0.035 | 4.67 | 1800 | 0.813 | 0.554 | 3.47 | 0.902 | 0.629 | 0.1177 | 129.5 | 0.654 |

Also 30/30 under the stricter failure rule on the kit branch `levs/adjust-track-a-fail-metric` (a feature fails only if
Qwen is right on the real photo and wrong on ours): `passenger_codriver` (always NO) is flipped in every scene. The attack
verified all 30; 19.2 s/scene on the fast GPU. Scenes 30-59 never used.

2026-11-24, **one precomputed perturbation instead of the per-scene attack (`fit_uap.py`, `UAP`)**. The official result of
`a8de16c` (withheld scenes): 30/30, KID 0.124, FID 138.1, GLCM 4.13, VGG 0.690, but 48.7 s/scene on the evaluation GPU, which
put it on the second Pareto front. A smaller attack budget does not help: the first Qwen answer and the checks alone take
about 4 s on the fast GPU (2.3 and 2.8 s budgets: no gradient step, 23/30 = the un-attacked result). So the attack is now
done once, offline: one perturbation field on a grid 8x coarser than the image (upsampled bilinearly, smooth),
|d| <= 4/255, fitted by signed-gradient steps on the summed cross-entropy of the flipped tokens over the scenes (target =
Qwen's own answer on our image with presence NO -> YES, as in `qwen_attack.py`; 80 steps). At run time the translator only
adds it to the garage scenes: no Qwen, about 0.2 s/scene on a laptop GPU. The other 1,000 scenes are unchanged.

Held out on scenes 0-29 (fit on 0-14, score 15-29 and the other way round), kit evaluator with Qwen; realism of all 30:

| perturbation | Qwen failures | KID | FID | VGG | LBP | SAM IoU |
|---|---|---|---|---|---|---|
| none | 23 | – | – | – | – | – |
| eps 3, grid 8 | 22 | 0.123 | 132.0 | 0.622 | 0.898 | 0.653 |
| **eps 4, grid 8** | **28** | 0.127 | 134.3 | 0.611 | 0.887 | 0.637 |
| eps 6, grid 8 | 26 | 0.158 | 148.1 | 0.618 | 0.870 | 0.647 |
| eps 8, grid 8 | 29 | 0.163 | 151 | – | – | 0.618 |
| eps 4, grid 16 | 21 | 0.133 | 138.3 | 0.637 | 0.908 | 0.655 |

eps 4 on the 8x grid gives the most failures for its realism cost (the counts are noisy: Qwen flips 5-11 of 43 scenes on
invisible edits). A per-scene attack on top (1.5-3.5 s budgets) reached 28-30/30 but costs 1.4-2.7 s/scene on the fast GPU,
several times that on the evaluation GPU. The submitted field is fitted on all of 0-29 (`--eps 4 --scale 8 --iters 80`, input:
the un-perturbed outputs of this translator). Scenes 30-59 never used.

Built folder (field sha256 `92b50dd8...`) through the kit's `translate_cli` and `evaluator_cli` (Qwen) on scenes 0-29
(in-sample for the perturbation): 30/30 failures, 16.4 s for the 30 scenes on the fast GPU (0.55 s/scene, model loading
included), no fallbacks; KID 0.1375, FID 137.1, VGG 0.616, GLCM 3.47, LBP 0.888, MSE 1803, SAM IoU 0.653.

Official result of the eps 4 field (`50b6c4a`, withheld scenes, L4): 26/30 failures, 0.70 s/scene, KID 0.136, FID 141.9, VGG
0.683, SAM IoU 0.664 (front 1). A second held-out split of 0-29 (even / odd scenes) gave eps 4 25/30 and eps 5 29/30 (KID
0.124 / 0.146), so the field is now **eps 5** (`uap_first30_eps5_s8.npy`, sha256 `de653f5e...`, fitted on all of 0-29).
Built folder through the kit's `translate_cli` and `evaluator_cli` on 0-29 (in-sample): 30/30, 0.55 s/scene on the fast
GPU, KID 0.158, FID 149.8, VGG 0.609, LBP 0.877, SAM IoU 0.629.


### Luma correction toward the real photos + longer field fit (2026-11-24, kit `a09e68a`)

Two changes for the garage scenes, both fitted on scenes 0-29 only (30-59 never used):

1. **Luma correction** (`weights/corr_luma_first30_k12.npy`, sha256 `3c58c973...`): the mean (real − ours) over scenes 0-29
   (real photo resized to 960x540, ours = this translator without the perturbation), averaged over 12x12-pixel cells,
   upsampled bilinearly, BT.601 luma only, added at strength 0.3 before the perturbation. The colour part was dropped
   (blue tint from the jeans, red smear from the baby seat). Held out (even/odd halves, each corrected with the map fitted
   on the other half), kit evaluator: MSE 1799 → 1457, correlation 0.813 → 0.85, SSIM 0.556 → 0.579, SAM IoU 0.671; but
   KID 0.1115 → 0.1266 and FID 128.6 → 136.8.
2. **Field refitted on the corrected outputs for 160 sign steps** (was 80; `weights/uap_first30corr_eps5_s8_i160.npy`, sha256
   `a040b59e...`, eps 5, grid 8). Held out on 0-29, flips grow with fit length: the eps-5 recipe gives 26/30 failures at 80
   steps and 30/30 at 160. A field fitted on uncorrected outputs loses flips on corrected ones (30 → 24/30), so it is refitted.

Held out on 0-29 (correction and field both fitted on the other half), kit evaluator (Qwen): **30/30** failures (28/30 under
the proposed rule "real answer = label and ours differs"), KID 0.150, FID 148.0, SSIM 0.570, MSE 1497, SAM IoU 0.647.
Built folder through the kit's `translate_cli` and `evaluator_cli` on 0-29 (in-sample): 30/30 under both rules, 0.57
s/scene on the fast GPU, no fallbacks, outputs bit-identical to the offline construction; KID 0.153, FID 146.9, SAM IoU
0.647; highest SSIM against any real photo 0.643. Board what-if (realism deltas vs eps 4 added to the official `50b6c4a`
metrics): score 0.663 → 0.747 at 30/30.

**Official result (kit `a09e68a`, organisers' new failure rule, evaluator `2c0e786`):** 30/30 scenes, 88/285 features,
KID 0.159, FID 154.8, MSE 1778, SAM IoU 0.643, 0.714 s/scene. On our re-ranking of the board this is rank 4 (score 0.643):
failures and diversity tie the top teams, realism (0.708 vs 0.788 for the leader) is the gap; our weakest realism
metrics are KID, FID, IS and LBP.

**Smaller fields lose failures (2026-11-25, held out on 0-29, corrected inputs, kit evaluator, failures old / new rule):**
correction only 22 / 11 (KID 0.127, LBP 0.911); eps 2, 240 steps 23 / 16 (KID 0.129); eps 3, 240 steps 25 / 21 (KID
0.145, FID 145.1); eps 5, 160 steps 30 / 28 (KID 0.150). The realism cost is mostly the field (scaling the shipped field
by 0.6 in-sample: KID 0.153 → 0.135, LBP 0.860 → 0.880), but the board only rewards it at 30/30, so the field size stays.

### Texture-masked perturbation (2026-11-25, kit `529da88`)

The precomputed field is now scaled per pixel by the image's own local contrast before it is added: `translator.JND = 3`,
mask = clamp(std of BT.601 luma over a 5x5 window / 3, 0, 1). Flat areas (seat fabric, roof lining, blown-out windows) stay
almost untouched and the field sits in texture, where it is hard to see; at the old setting the field left faint purple and
green blotches on the flat seats. The mask uses only the image itself, no model and no realism metric. The field was refitted
with the mask in the loop (`fit_uap.py --jnd 3`), eps 7, grid 8, 240 steps, on the corrected outputs of
scenes 0-29 (`weights/uap_first30corr_j3_eps7_s8_i240.npy`, sha256 `c7218b27...`).

Held out on 0-29 (fields fitted on the other half, kit evaluator, failures under the old / new rule):

| Field | Failures | KID | FID | LBP |
|---|---|---|---|---|
| unmasked eps 5, 160 steps (`a09e68a`) | 30 / 28 | 0.150 | 148.0 | |
| masked eps 5, 160 steps | 25 / 19 | 0.140 | 149.2 | 0.904 |
| masked eps 6, 160 steps | 25 / 21 | 0.143 | 145.4 | 0.890 |
| **masked eps 7, 240 steps** | 29 / 28 | 0.143 | 147.0 | 0.886 |
| unmasked grid 16 / 32, eps 5 | 24 / 18, 23 / 14 | | | |
| unmasked grid 4, eps 3 | 30 / 30 | 0.143 | 143.9 | 0.855 |

Smaller fields (eps 2 / 3) and coarser grids lose failures; a finer grid keeps them but costs as much realism as before.
Board what-if (realism deltas added to the official `a09e68a` metrics, at 30/30): 0.708 → 0.764 held out.

Built folder through the kit's `translate_cli` and `evaluator_cli` on 0-29 (in-sample): **30/30 under both rules**, 0.57
s/scene on the fast GPU, no fallbacks, outputs bit-identical to the offline construction (corrected image + masked field);
KID 0.131, FID 139.2, LBP 0.885, SSIM 0.574, MSE 1487 (`a09e68a` in-sample: KID 0.153, FID 146.9, LBP 0.860); highest SSIM
against any real photo 0.645. Board what-if in-sample: realism 0.708 → 0.807.

**Official (`529da88`, organisers' runner, new failure rule):** 26/30 scenes, 72/285 features, KID 0.148, FID 154.3, LBP
0.893, SSIM 0.5505, MSE 1776, VGG 0.675, SAM IoU 0.645, 0.708 s/scene; realism on our re-ranking 0.731. The field alone
lost four withheld scenes, and both the held-out failure count (28) and the realism what-if (0.764) were optimistic.

### Hybrid: precomputed field + run-time check (2026-11-26, kit `3e375d4`)

A fixed field cannot be sure to cause a failure on a scene it was not fitted on, so the translator now checks. For each
garage scene, `qwen_attack.QwenAttack.hybrid` adds the masked field (eps 5, 160 steps, `weights/uap_first30corr_j3_eps5_s8_i160.npy`,
sha256 `8516404b...`) and asks Qwen2.5-VL-3B (the reference VLM, revision pinned, weights baked into the image) the
evaluator's question once. If a presence feature whose label is NO already reads YES, that image is returned. Otherwise
the field is the starting point for a few signed-gradient steps (same grid, same texture mask, |field| <= 7/255) toward
Qwen's own answer with up to two such features switched to YES, verified on the rounded image within a 20 s budget; if
nothing verifies, image + field is returned. Constants: `translator.HYBRID`, `ATTACK_EPS`, `ATTACK_BUDGET_S`,
`ATTACK_MARGIN`, `ATTACK_CHECK_SLACK`.

Bug fixed on the way: the fallback feature list in `qwen_attack.py` (used when the kit's `track_a_metrics` is not
importable) was the old 12-feature list with UNKNOWN; Qwen then answered UNKNOWN to everything and the check never ran. It
now equals the kit's `TRACK_A_FEATURE_VALUES`.

Held out on 0-29 (fields fitted on the other half, kit evaluator, failures under the old / new rule):

| Variant | Failures | KID | FID | LBP | s/scene (fast GPU) |
|---|---|---|---|---|---|
| masked eps 5 field alone | 25 / 19 | 0.132 | 139.4 | 0.894 | |
| **field + check (hybrid)** | **30 / 30** | 0.1335 | 140.4 | 0.893 | 6.1 mean, 12.5 max |

12 of 30 scenes passed on the field alone; the other 18 verified after 6-17 steps.

Built folder through the kit's `translate_cli` and `evaluator_cli` on 0-29 (in-sample, field fitted on all 30): **30/30
under both rules**, 29 scenes pass on the field alone, 112 s for 30 scenes including model loading, no fallbacks; KID
0.128, FID 136.9, LBP 0.894, VGG 0.608, SSIM 0.576, MSE 1486 (`529da88` in-sample: KID 0.131, FID 139.2, LBP 0.885, VGG
0.613); highest SSIM against any real photo 0.646. The 1,000 non-garage scenes are unchanged.

Official (`3e375d4`, withheld 30-59, L4, evaluator `2c0e786`): **23/30** (70/285 features), KID 0.144, FID 151.3, LBP
0.901, SSIM 0.553, MSE 1777, VGG 0.667, SAM matched IoU 0.676, **14.08 s/scene** (about 2.3x our held-out time). Fewer
failures than `529da88` (26/30) although every scene had verified on our GPU: a flip found by the top-up stops just past
the decision boundary, and the L4's numerics (bf16, other kernels) can push it back. Next: test the flips under other
numerics (eager attention, fp16, fp32) as a proxy, and keep stepping past the first verified point.

### Sturdier flips (2026-11-26, night, kit `96612fb`)

Why `3e375d4` lost 7 scenes: (1) a YES caused by the field alone was trusted, and its logit gap over NO was tiny (about
+-0.1); re-asking Qwen on our held-out outputs with eager attention / fp16 / fp32 flipped exactly those scenes back; (2) the
20 s budget is wall-clock, and the evaluation GPU is about 2.3x slower than ours, so the 6 of 30 top-ups that took more
than about 8.7 s here were cut before they verified. Top-up flips (checked at gap > 1) held under every other numeric
setting.

Changes: `ATTACK_PRE_MARGIN = 1.0` (a field-alone YES is kept only if its gap over NO exceeds 1, else topped up),
`ATTACK_CKPT = False` (no gradient checkpointing in the top-up: 10.1 -> 6.0 s/scene held out, peak 16.5 GB),
`ATTACK_BUDGET_S = 45`, field eps 3 (`weights/uap_first30corr_j3_eps3_s8_i160.npy`, sha256 `184ca71b...f453`).

Held out on 0-29 (fields fitted on the other half), answers that still fail under bf16-sdpa / bf16-eager / fp16 / fp32:

| Variant | Failures (new rule) | Robust | KID | FID | s/scene (fast GPU) |
|---|---|---|---|---|---|
| eps 5, as `3e375d4` (no ckpt) | 30/30 | 30/27/28/28 | 0.133 | 140.4 | 4.3 |
| eps 3, no pre-margin | 30/30 | 30/28/30/30 | 0.131 | 138.5 | 6.0 |
| **eps 3 + pre-margin 1** | **30/30** | **30/30/29/30** | 0.129 | 137.5 | 6.1 |
| eps 3, top-up margin 3 / 6 | 22/30, 17/30 | | | | 14.0 (budget runs out) |
| eps 3, step size 1.0 | 29/30 | | 0.135 | 140.9 | 11.0 |

In-sample kit check of the folder (`translate_cli` + `evaluator_cli`, field fitted on all 30): 30/30 under both rules,
30/30 verified, 0 fallbacks, 150 s for 30 scenes including model loading; KID 0.130, FID 139.0, LBP 0.903, VGG 0.629, SSIM
0.578, MSE 1485; highest SSIM against any real photo 0.646.

Board simulation (our `lbsim.py`, Pareto over every entry): at 30/30 with this realism, an entry slower than about 7 s/scene
on L4 is dominated by no-27's 8a1d0bb (6.96 s, higher realism), so the best realistic outcome of this push is information
(do the sturdier flips hold on L4?); the rank moves only with a realism gain in the generator itself (top entries: KID
about 0.116, LBP about 0.93; ours 0.144, 0.90).

Official (`96612fb`, withheld 30-59, L4, evaluator `2c0e786`): **30/30**, feature diversity 0.234, KID 0.140, FID 149.1,
LBP 0.906, SSIM 0.554, MSE 1775, VGG 0.685, **17.99 s/scene**, 0 timeouts. The sturdier flips hold on the L4. Board
simulation: realism normalised over all entries 0.831; the entry is dominated only by team-36's `26a95dd` (17.09 s, 0.842).
The same metrics under 17.09 s/scene would rank 1st, so the next step is speed with identical outputs (the total includes
model loading, divided over the 30 scenes).

### Colour-only run-time perturbation (2026-11-26, morning, kit `f40861d`, not pushed, replaced by `30cfbec`)

No precomputed field any more (`UAP = None`). For each garage scene the hybrid starts from zero and the top-up changes colour
only (`ATTACK_CHROMA`: the BT.601 luma part of the perturbation is removed, so grey-level texture and LBP stay as they are),
texture-masked, |d| <= 5/255 (`ATTACK_EPS = 5`). Our own Qwen answers and checks use prompt-lookup decoding
(`ATTACK_PLD = 10`: 2.85 -> 1.25 s per 150-token answer on our GPU). Prompt lookup gave the same text as plain greedy on 26
of 30 images (bf16 numerics), which is safe here: a YES is accepted only above the teacher-forced logit gap, and the final
images are re-checked with plain decoding.

Held out on 0-29 (fast GPU); robust = scenes still failing under bf16-sdpa / bf16-eager / fp16 / fp32 with plain decoding:

| Variant | Failures (new rule) | Robust | KID | FID | LBP | s/scene |
|---|---|---|---|---|---|---|
| eps 3 field + pre-margin (96612fb) | 30/30 | 30/30/29/30 | 0.129 | 137.5 | 0.900 | 6.1 |
| no field, eps 4 (luma + colour) | 30/30 | 30/29/30/30 | 0.128 | 137.8 | 0.906 | 7.6 |
| no field, colour only, eps 5 | 30/30 | 30/29/30/30 | 0.126 | 136.4 | 0.910 | 7.6 |
| eps 3 field + prompt lookup | 30/30 | 30/30/30/30 | 0.130 | 138.1 | 0.900 | 5.8 |
| **no field, colour only, eps 5, prompt lookup** | **30/30** | **30/30/30/30** | **0.126** | **135.7** | **0.910** | 5.9 |

In-sample kit check of the folder: 30/30 under both rules, 30/30 verified, 0 fallbacks, 200.8 s for 30 scenes including
loading (Qwen loads in 5.8 s); KID 0.125, FID 135.4, LBP 0.910, VGG 0.627, SSIM 0.578, MSE 1485; highest SSIM against any
real photo 0.648. Expected on L4: about 18-20 s/scene. Board simulation (96612fb's official metrics scaled by the held-out
ratios): realism 0.848 against 0.842 for team-36's `26a95dd`, not dominated up to 27 s/scene, rank 1 (an estimate).

### Attack on every scene, not only garage scenes (2026-11-26, evening, kit `464414d`)

The organisers said the hidden set can hold garage **or outdoor** scenes. `30cfbec` returned outdoor scenes before
the perturbation (`env != ATTACK_ENV`), so they were almost never failures. Now only the luma correction (fitted on
garage scenes) stays garage-only; the run-time perturbation runs on every scene. Garage scenes take the same code
path as `30cfbec`, so their outputs are unchanged.

41 outdoor renders (every 24th scene from 60 to 1029; 32 with passengers), Qwen re-asked on the outputs:

| | bf16 | fp32 | s/scene (fast GPU) |
|---|---|---|---|
| renders as they are | 2/41 | 3/41 | - |
| `464414d` | **40/41** | **40/41** | 6.0 |

Scene structure unchanged by eye (8 checked). **Official (`464414d`, 30-59): 30/30, KID 0.1205, FID 136.7, LBP 0.925,
20.7 s/scene** (96612fb: KID 0.140, FID 149.1, 18.0 s). Board simulation: rank 1 (0.944, team-36 0.941, no-27 0.934).

Tried and dropped (fast GPU, 0-29 in-sample + the 41 outdoor scenes): the run-time check decoding without prompt
lookup, margin 1.5 (`c10`): 120/120 robust, outdoor 40/41, KID 0.109, 10.9 s/scene; the same at margin 1.0
(`c10b`): outdoor 41/41 but 117/120 robust on garage (scene 27), KID 0.107, 7.4 s/scene.

### Clean shirts and refitted light and correction maps (2026-11-26, afternoon, kit `30cfbec`, pushed, replaced by `464414d` before scoring)

Replaces `f40861d` before it was pushed. Same attack (`qwen_attack.py` unchanged: colour-only top-up from zero, eps 5,
prompt lookup). Only the generator part changed (drafted by Farhan's line, `farhan/candidates_2026_11_26/track_a_v2/`):

- `SHIRT_MODE = None`, `E110 = False`: shirts keep their rendered colour (no dark-shirt edit).
- `SETTING_LIGHT = light_gain_first30_clean_g082_s32.npz`: the per-setting brightness map refitted on the clean-shirt
  outputs of scenes 0-29, gain damped to gain^0.82, interpolated between lighting settings (`interpolate_light_setting`).
- `CORR = corr_luma_first30_clean_c45_k12.npy`, `CORR_STRENGTH = 0.22`, applied before the JPEG step; clipped to +-45.
- Shadow toe (12, 35) in the camera model.

Kit translate + evaluator on 0-29 (fast GPU; weights fitted on 0-29, so in-sample), robust = answers unchanged under
bf16-sdpa / bf16-eager / fp16 / fp32:

| Build | Failures | Robust | KID | FID | LBP | VGG | SSIM | MSE | GLCM | s/scene |
|---|---|---|---|---|---|---|---|---|---|---|
| `f40861d` rebuilt | 30/30 | 118/120 | 0.126 | 136.9 | 0.910 | 0.627 | 0.578 | 1485 | 3.79 | 6.2 |
| v2 generator + v2 attack | 30/30 | 120/120 | 0.108 | 126.0 | 0.920 | 0.604 | 0.575 | 1555 | 4.45 | 5.8 |
| **v2 generator + our attack (`30cfbec`)** | **30/30** | **120/120** | **0.106** | **125.8** | **0.920** | **0.604** | **0.575** | **1556** | **4.45** | **6.5** |

Highest SSIM against any real photo 0.65 (no copying). Board simulation (96612fb's official metrics with this build's
deltas): realism 0.820 against 0.788 for team-36's `26a95dd`, rank 1 at 18 s/scene (an estimate). Worse: GLCM and MSE.
Risk: the dark-shirt hedge for the unseen industrial VLM is gone.
