# Kernels

One folder per run: `V<major>.<minor>_<slug>/` (bump minor for a tweak, major for a new approach). Made by
`Scripts/make_kernel.py`. Each holds `train.py`, `kernel-metadata.json`, `NOTES.md`, and after the run:

## Prediction contract (`preds/`, committed)

| File | Shape / content |
|---|---|
| `oof_probs.npy` | float32 (n_train, n_classes): out-of-fold probabilities, rows sorted by id, NaN = not covered |
| `test_probs.npy` | float32 (n_test, n_classes): mean of the fold models, rows sorted by id |
| `metrics.json` | config, folds_md5, OOF score and per-class report, per-fold logs, GPU, timings |
| `curve.png` | training loss and dev score per epoch |

Every run uses the same folds (asserted by `FOLDS_MD5`), so any set of runs can be ensembled without leakage.
`output/` (raw Kaggle downloads, model weights) is gitignored.

> **ISU-Challenge Track A:** no folds/OOF/preds contract. Each kernel holds generator code + config, evaluator reports (moondream, qwen), a sample contact sheet, generation_times.json and NOTES.md (CLAUDE.md §4).
