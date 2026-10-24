# v3e_t035_seed0_30: reference for the T1, teacher strength 0.35, scenes 0-29

The same v3e refit on real photos 0-29 as `v3e_t015_seed0_30`, with the old teacher strength **0.35**. Use it to compare the two teachers. Scenes 30-59 are withheld and are not here.

- 30 files `sample_000XX.png` (00000-00029), 960x540 RGB, the generator's direct output.
- **One difference besides the teacher: the camera blur is ON here (`blur_sigma` 0.6).** These are the exact images scored at 27/30; the blur-off build of this student was scored (25/30, KID 0.113, SAM 0.544) but its images were not kept. Blur off alone moved SAM by +0.014 and failure by 2 scenes (noise), much less than the teacher change.
- Code: commit `8d5f629` (the build path is unchanged since `85bdeef`, which built these).
- Student: `student_v3d_first30.pt`, sha256 `8e657fba315c2bd00a7ba35ef41078746b3b69e30ddee55683d8520beabe1a9f` (teacher 0.35, GAN fine-tune on real 0-29). Training seed 0.
- Camera `camera_model_first30.npz` (sha256 `707becc1f4cced6e47ae96a83cd6655bc383e9e8c3c552d0c7028d2841f8f7e3`), LED `led_model_first30.npz` (sha256 `ba7458ad63fed4a70d15384c8d027626bc489c6086f11822dde1e067469948eb`), both fitted on real 0-29 only.
- Build command (run from `track_a/`; these 30 were taken from the full 1,030-scene build):

  ```
  python -m sim2real.make_submission --data-dir ../data --method v3e --student student_v3d_first30.pt \
    --out-dir <out> --name FINAL_v3e_div_first30 --scenes all --fit-on first30 \
    --camera-model camera_model_first30.npz --led-model led_model_first30.npz --masks-v2 <masks_v2> --overwrite
  ```

- Shirt colours: same v3e rule and same per-scene colours as `v3e_t015_seed0_30` (17 BLACK unpainted, maroon 6, near-black 2, olive 2, charcoal, dark green, navy). E1.10 not applied.
- Official evaluator (starter kit `release-fixes` `5bf384f`, Qwen2.5-VL-3B, scenes 0-29, generated vs real photo): failure **27/30**, KID 0.114, FID 133.8, SAM IoU 0.530, boundary F1 0.651, CLIP diversity 0.097.
