# v3e_t015_e110_seed0_30: the candidate with Farhan's E1.10 shirts, scenes 0-29

**This is the candidate for your T1.** It's the same student, camera and LED as `v3e_t015_seed0_30`, plus your E1.10 shirt rule. Scenes 30-59 are withheld and are not here.

- 30 files `sample_000XX.png` (00000-00029), 960x540 RGB, the generator's direct output (no `_sim` suffix).
- Code: commit `7b10c70` (`track_a/sim2real`, flag `--shirt-e110`).
- Student, teacher strength, camera (blur off) and LED: identical to `../v3e_t015_seed0_30/README.md` (student `student_v3d_s15.pt`, sha256 `96ba09d6ee637db059053db213dbb11b2f9e157d0fb4bc9f21f0b7c08f1fa957`, training seed 0).
- Build command (run from `track_a/`), the `v3e_t015_seed0_30` command with `--shirt-e110` added:

  ```
  python -m sim2real.make_submission --data-dir ../data --method v3e --student student_v3d_s15.pt \
    --out-dir <out> --name t015_seed0_e110 --scenes paired --fit-on first30 \
    --camera-model camera_model_first30_blur0.npz --led-model led_model_first30.npz --masks-v2 <masks_v2> \
    --shirt-e110 --overwrite
  ```

  These files are the ones that were scored.
- **Shirt rule (`attacks.shirt_e110`):**
  - A scene whose driver wears a belt gets a black shirt (10, 10, 12).
  - A scene that drew maroon gets one of the other five dark colours instead, picked by crc32 of `<scene>/shirt`. The other per-scene draws stay unchanged.
  - Shirts labelled BLACK stay unpainted, as before.
- **What changed on 0-29 (8 scenes):**
  - Belt scenes now black: 00000 (was near-black), 00003 (olive), 00025 (maroon), 00027 (maroon).
  - Maroon replaced: 00007 to olive, 00008 to charcoal, 00012 to olive, 00028 to navy.
  - The other 22 images are pixel-identical to `v3e_t015_seed0_30`.
  - The `v3e_t015_seed0_30` README said only 00003, 00025 and 00027 would change. That was wrong: the maroon replacement and 00000 were missed.
- **Official evaluator** (starter kit `release-fixes` `5bf384f`, Qwen2.5-VL-3B, scenes 0-29, generated vs real photo):

  | | Failure | Driver-belt flips | KID | FID | SAM IoU | SAM boundary F1 | CLIP diversity |
  |---|---|---|---|---|---|---|---|
  | **these images (seed 0, E1.10)** | **24/30** | **9** | **0.108** | 128.6 | **0.597** | 0.724 | 0.096 |
  | `v3e_t015_seed0_30` (seed 0, v3e shirts) | 24/30 | 7 | 0.108 | 127.8 | 0.593 | 0.724 | 0.098 |
  | seed 1, v3e shirts (not shared) | 23/30 | 6 | 0.109 | 123.6 | 0.603 | 0.743 | 0.102 |
  | seed 1, E1.10 (not shared) | 23/30 | 8 | 0.110 | 124.7 | 0.604 | 0.741 | 0.102 |

- **Feature changes against `v3e_t015_seed0_30`** (only scenes that were already failing changed):
  - 00025 adds `driver_safety_belt`.
  - 00027 changes from `baby` to `driver_safety_belt`.
  - 00008 adds `suitcase_location` and `suitcase_pose`.
  - On seed 1, E1.10 also adds 2 driver-belt flips (6 to 8): 00003, 00025 and 00027 gain one and 00000 loses its one. Same failure count (23/30). **00025 and 00027 gain the belt flip on both seeds.**
- **Second training seed:** distillation and GAN with seed 1 agree with seed 0 to within noise (1 failure, KID +0.001), so the teacher-0.15 result isn't a lucky seed. Seed 1 is softer (synthetic sharpness 37.8 vs 43.5) but scores a little better on FID, SAM and CLIP. Seed 0 stays the shared build because it's the one your E1.12 checked.
