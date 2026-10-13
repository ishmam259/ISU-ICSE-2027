# V0.3 noise floors — notes (E0.3)

Kaggle `isu-v0-3-noise-floors` (farhantahsinkhan), 4 h 01 min. qwen_tiny and sam_gpu1 exit 0; **sam_gpu0 killed by
its 4 h watchdog** after 10 of 14 edits (missing noise_s8, jpeg_q70, erase_phone). Cause: the kit only skips SAM when
*both* sides of a pair are cached, so pre-filling the render side did nothing; every edit took ~11 s/scene (20 min).

## SAM validity score (official `semantic_segmentation_score` = 1 − matched IoU; higher = more different)

| Edit | Kind | n | mean | p95 | max |
|---|---|---|---|---|---|
| bright ×0.8/0.9/1.1/1.2 | valid | 110 | 0.045–0.064 | 0.09–0.12 | 0.15–0.32 |
| gamma 0.8 / 1.25 | valid | 110 | 0.071 / 0.083 | 0.14 / 0.16 | 0.24 / 0.26 |
| warm_look | valid | 110 | 0.092 | 0.15 | 0.27 |
| noise σ2 / σ4 | valid | 110 | 0.134 / 0.196 | 0.24 / 0.30 | 0.34 / 0.37 |
| blur r1 / r2 | valid | 110 | 0.172 / 0.283 | 0.29 / 0.37 | 0.33 / 0.41 |
| erase_can | invalid | 9 | 0.040 | 0.07 | 0.07 |
| erase_suitcase | invalid | 52 | 0.074 | 0.15 | 0.22 |
| belt_to_shirt | invalid | 45 | 0.079 | 0.21 | 0.23 |
| shift_driver_8px | invalid | 110 | 0.157 | 0.24 | 0.38 |

- AUC(invalid vs mild valid edits) = 0.63. No threshold works: at 0.25 it flags 10% of valid edits and catches 2% of
  invalid ones. **SAM is a weak judge of our structure changes** — it reacts to texture (blur, noise) more than to an
  erased suitcase or a removed belt. Implications: (a) validity must be guarded by our own mask-based checks and
  eyeballing, not by SAM; (b) heavy blur/noise raise the official SAM score, so avoid them if the organisers threshold it.

## Qwen noise floor (fp16, 60-scene prompt, compare with the V0.0 fp16 repeat that used the same prompt)

On the 43 scenes without the fp16 fault: real-photo answers identical in 43/43 (Qwen is deterministic for the same
image + prompt). Generated-side answers changed in 17 (jpeg q95), 19 (±1 LSB), 23 (blur 0.5) scenes; pass/fail changed
in 11 / 8 / 5 scenes; failures 28 / 31 / 32 vs 33. → Qwen is extremely brittle; a gap of under ~10 scenes between two
generators is noise. Good news for failure rate, bad news for measuring it.

## Prompt depends on the submission's labels

The evaluator builds the allowed-values list from all label files in `labels/`. With 1,060 labels the prompt is 967
characters (adds belt questions for co-driver/rear passengers, CO_DRIVER_SEAT suitcase location); with only the 60 it is
788. The V0.0 full run (1,060) and its failure-only repeat (60) therefore asked different questions — that, not
randomness, explains most of their differences. **Every future failure run must put all 1,060 labels in `labels/`.**

## V0.3b — the 3 missing edits (Kaggle `isu-v0-3b-sam-rest`, 43 min, both stages exit 0)

| Edit | Kind | n | mean | max |
|---|---|---|---|---|
| noise σ8 | valid | 110 | 0.273 | 0.540 |
| JPEG q70 | valid | 110 | 0.260 | 0.538 |
| erase_phone | invalid | 73 | 0.038 | 0.254 |

Confirms the V0.3 conclusion: SAM barely reacts to erasing a phone (0.038, lower than any valid edit) but reacts strongly
to JPEG compression and noise. **JPEG q70 alone scores like V0.4's whole camera model (0.249)** → JPEG artefacts are a
prime suspect for V0.4's high SAM score.
