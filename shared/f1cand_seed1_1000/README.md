# f1cand_seed1_1000: proposed new candidate (F1 round 2, seed 1), all 1,000 scenes

**For your task 2 eyeball** (TEAM_UPDATE 2026-10-30). Scenes 30-59 are withheld and are not here.

- 1,000 files `sample_XXXXX.png` (00000-00029 and 00060-01029), 960x540 RGB, the generator's direct output.
- `generation_times.json`: 166 s in total (0.17 s/image).
- `maskcheck_v3.json`: your `validity_check.py` per scene (lev2026 ruling, masks_v3, validity_v3 thresholds), for
  `seed0`, `seed1` and `candidate` (= the current candidate, e110 on the new renders). Per build: `pass`, the `failed`
  objects, and the driver belt's numbers (`belt_vis`, `edge_corr`).
  - seed1: 107 of 1,000 flagged (driver belt 69, suitcase 24, baby seat 10, rear-left passenger 4, co-driver belt 2,
    rear-left belt 2); 0-29: 3 of 30.
  - candidate: 106 flagged; 0-29: 4 of 30 (your E1.13 30/30 was on the old renders and masks_v2).
  - The untouched renders already score belt_vis < 0.5 in 26 of the 458 belt scenes.
  - seed1 flags 13 scenes the candidate passes: 00264, 00448, 00488, 00514, 00595, 00611, 00617, 00685, 00691, 00835,
    00877, 00887, 00953. I saw no structural change in any of them.
- **Official evaluator on 0-29** (Qwen fp32, release-fixes kit): 28/30 failures, KID 0.1001, FID 121.6, SAM IoU 0.680
  (candidate: 25/30, 0.101, 123.4, 0.664).
- **Dataset:** the same scene_v4 copy as `../v3e_t015_e110_v4_seed0_30/` (commit `e9a8eb3c`).
- **Weights:**
  - student `gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt` (md5 `22362d552327...`), the F1 round-2 GAN fine-tune on
    real photos 0-29;
  - `camera_model_first30_blur0.npz` and `led_model_first30.npz`, unchanged from the current candidate.
- **Code:** `track_a/sim2real` with the F1 options of commit `d2a3c66`. Build command (run from `track_a/`):

  ```
  python -m sim2real.make_submission --data-dir <data> --method v3e --student gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt \
    --out-dir <out> --name f1cand_seed1 --scenes all --fit-on first30 --camera-model camera_model_first30_blur0.npz \
    --led-model led_model_first30.npz --masks-v2 <masks_v3> --shirt-e110 --hardware gpu --overwrite
  ```
