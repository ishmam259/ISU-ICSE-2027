# v3e_t015_seed0_30: the new Track A candidate, scenes 0-29

**This is the candidate.** v3e student refit on real photos `sample_00000`-`00029` only, diffusion teacher at strength **0.15**, camera blur off. Scenes 30-59 are withheld and are not here.

- 30 files `sample_000XX.png` (00000-00029), 960x540 RGB, the generator's direct output (no `_sim` suffix).
- Code: commit `8d5f629` (`track_a/sim2real`).
- Student: `student_v3d_s15.pt`, sha256 `96ba09d6ee637db059053db213dbb11b2f9e157d0fb4bc9f21f0b7c08f1fa957` (distilled from the 0.15 teacher, then GAN fine-tune on real 0-29). Training seed 0 for distillation and GAN.
- Teacher strength 0.15 (`train_student --teacher-strength 0.15`).
- Camera: `camera_model_first30.npz` (sha256 `707becc1f4cced6e47ae96a83cd6655bc383e9e8c3c552d0c7028d2841f8f7e3`) with `blur_sigma` set to 0 (`save_camera_model(dict(load_camera_model(cam), blur_sigma=0.0), "camera_model_first30_blur0.npz")`). LED model `led_model_first30.npz` (sha256 `ba7458ad63fed4a70d15384c8d027626bc489c6086f11822dde1e067469948eb`). Both fitted on real 0-29 only. Checkpoint and model files: ask Ishmam (too big for git).
- Build command (run from `track_a/`):

  ```
  python -m sim2real.make_submission --data-dir ../data --method v3e --student student_v3d_s15.pt \
    --out-dir <out> --name teacher_s15_blur0 --scenes paired --fit-on first30 \
    --camera-model camera_model_first30_blur0.npz --led-model led_model_first30.npz --masks-v2 <masks_v2> --overwrite
  ```

  A rebuild on another GPU differs by GPU rounding (mean absolute difference about 1.2 of 255 between a second build and these files). These files are the ones that were scored.
- Shirt colours (v3e rule, unchanged): the per-scene colour from `attacks.SHIRT_COLOURS`, picked by crc32 of the scene name; shirts labelled BLACK are left unpainted. On 0-29: 17 unpainted (BLACK), maroon 6, near-black 2, olive 2, charcoal 1, dark green 1, navy 1. Belt scenes with a painted shirt: 00000 near-black, 00003 olive, 00025 and 00027 maroon (the other 7 belt scenes are BLACK, unpainted). **Your E1.10 change (black on belt scenes, no maroon) is not applied here.** It would only change 00003, 00025 and 00027.
- Official evaluator (starter kit `release-fixes` `5bf384f`, Qwen2.5-VL-3B, scenes 0-29, generated vs real photo):

  | | Failure | KID | FID | SAM IoU | SAM boundary F1 | CLIP diversity |
  |---|---|---|---|---|---|---|
  | **these images** | **24/30** | **0.108** | 127.8 | **0.593** | 0.724 | 0.098 |
  | reference `v3e_t035_seed0_30` | 27/30 | 0.114 | 133.8 | 0.530 | 0.651 | 0.097 |

- No second training seed at 0.15 yet.
