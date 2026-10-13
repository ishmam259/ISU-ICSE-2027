# V0.4 camera-match — notes (E0.4, E0.4b)

Generator: `Scripts/camera_model.py` (params `Processed Dataset/camera_v1/params.json`, LUT + exposure target fitted on
half A only), wrapped as `CameraMatchTranslator` in `Scripts/translator.py`; seed per scene = scene number.

| Measure | camera_v1 | untouched renders | Source |
|---|---|---|---|
| Qwen fp32 failure (official 967-char prompt) | 50/60 | 50/60 | short + full + regression runs (identical) |
| Confirmed flips vs renders (jittered re-checks) | D+ 00006, 00031 (genuine: suitcase_location, driver_safety_belt); D− 00021; 00040 noise | – | eval-regression |
| Moondream (same run) | 24/60 · 40/60 | 25/60 · 42/60 | full run · regression run |
| R_win vs renders | 13/16 (60), 14/16 (full run), 12/16 half A, 13/16 half B | – | short, full, Tier 0 |
| FID / KID (60) | 124.2 / 0.114 | 133.2 / 0.136 | realism60 |
| CLIP diversity (official failing / fixed 60) | 0.100 / 0.102 | 0.078 / 0.083 | regression |
| SAM mean / p95 / max / ≤ 0.10 | 0.249 / 0.328 / 0.365 / 0% | 0 | sam60 |
| Speed | 0.384 s/image on Kaggle CPU (CLI-style ÷60: 6.8 s/scene) | – | generation_times.json |
| Folder | verify OK: 1,060/1,060, 960×540 RGB, stems match | – | log_verify |

Findings:
- Realism improves on both halves at no failure cost; the filter neither helps nor hurts Qwen failure (net +1 confirmed).
- SAM is driven by the colour/exposure change itself (E0.4b: colour-only 0.201); JPEG/noise/blur add ≈ 0.05. If the
  organisers enforce SAM ≤ 0.10 per image, no photometric camera model passes — ask them (PLAN V1 §8).
- **Moondream is not repeatable across Kaggle sessions** (real-photo answers equal in 21/60 between two runs; it says
  YES to most features). Only within-run comparisons are meaningful; the eval template no longer reuses its cache.
- The first two pushes of a new kernel on nasreenakhter229 failed at start-up with an empty log; re-push worked.
- Contact sheet: `Processed Dataset/camera_v1/contact_sheet_v04.jpg`. Submission folder: `submissions/v04_camera_v1/`
  (gitignored), rebuilt locally by `Scripts/make_submission.py`.

## Reproducibility check (2026-10-13)
Rebuilt all 1,060 locally with `Scripts/make_submission.py` (verify OK, 0.29 s/image on the laptop) and compared with
the 580 images downloaded from the Kaggle full run: **229 identical, 351 differ by at most 11 grey levels** (not
bitwise). Likely cause: different Pillow / libjpeg-turbo / numpy builds (JPEG round-trip, Gaussian blur, RNG). Action
for the final package (PLAN V0 V4.1): pin Pillow + numpy versions in the generator environment and regenerate the
final folder in that pinned environment; until then, the Kaggle folder and the local folder are not interchangeable.
