# V0.0 identity baseline — notes (E0.0)

Kaggle `isu-v0-0-identity` v2 (v1 sat 5 h with an empty log and was cancelled; v2 adds startup check, heartbeat,
watchdog). Wall 2 h 16 min. All stages exit 0. Reports in `output/reports/`, per-scene table `output/summary_tables/`.

| Run | Failure | Parse errors | Top flipped features |
|---|---|---|---|
| Qwen full eval (fp16) | 52/60 = 0.867 (A 0.80, B 0.93) | 17 | baby 41, baby_seat_orientation 31, driver_phone 31, baby_seat 28, belt 22 |
| Qwen repeat | 50/60 = 0.833 | 17 (same scenes) | |
| Moondream full eval | 48/60 = 0.800 | 0 | colabottle 16, suitcase 15, phone_codriver 13, belt 11 |
| Moondream repeat | 53/60 = 0.883 | 0 | |

- **Harness fault (must fix before any Qwen number counts):** on 17 real photos (00003, 07, 09, 15, 19, 20, 22, 23, 35,
  36, 38, 39, 41, 42, 43, 46, 59) fp16 Qwen outputs only "!!!!…" (numeric overflow), so `real_prediction` is empty and
  the scene is an automatic failure, identically in both runs. The official final evaluation will not run fp16 on a
  T4, so these 17 are not real failures. Excluding them: 35/43 = 81%. Fix: run Qwen's real-photo side in fp32 (or
  fp32 fallback when the output is unparseable) and cache the real-photo answers.
- Repeatability (gate G2): failure flag identical in 52/60 (Qwen) and 53/60 (Moondream) scenes, but the exact set of
  flipped features matches in only 25/60 (Qwen) and 32/60 (Moondream) → single-run differences of a few scenes are noise.
- Qwen vs labels on 100 renders: only 1% of scenes fully right; weakest baby_seat_orientation 0.26, suitcase_pose 0.32,
  passenger_rear_seat_right 0.45. So "Qwen is right on renders" (V0.2 smoke) does not hold in general.
- Realism (generated = render): FID 133.2, KID 0.137, SSIM 0.457, VGG 0.79, GLCM 21.1 — identical to sim-vs-real, as expected.
- Diversity: Hamming 0.271 (52 failing), CLIP 0.079.
- Timing on T4: SAM ~5.5 s/scene (identical pair, one pass), realism ~2 s/scene (60 only), Qwen failure ~29 s/scene,
  Moondream failure ~13 s/scene.
- The SAM cache was not saved (wrong path: the kit writes `<out>/<sub>/sam/simulated_vs_generated/simulated`); V0.3 now
  computes the render partitions itself.
