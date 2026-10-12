# Scripts

Shared code for every model. Edit here, never inside a generated kernel.

| File | What it does |
|---|---|
| `common.py` | **The one file to edit per competition** (CONFIG block at the top: slug, column names, labels, metric, folds). Loads data, builds pinned folds, metric, report, class weights, offset tuning, submission writer and validator. `python Scripts/common.py` prints shapes, class mix, fold sizes and the `FOLDS_MD5` to pin. |
| `hf_train_template.py` | Encoder fine-tune (BERT / XLM-R / DeBERTa / e5 ...) with a fresh classification head, K folds, best epoch per fold. |
| `llm_train_template.py` | Decoder LLM classifier with 4-bit QLoRA (Qwen / Gemma / Llama ...), one fold per GPU, per-fold files saved as each fold finishes. `dtype="bf16"` on A100/H100/H200. `--time_steps 60` prints minutes per epoch. |
| `make_kernel.py` | Builds `Kernels/V<x.y>_<slug>/` = `train.py` (common.py + template + CONFIG), `kernel-metadata.json` (private, GPU, competition attached) and `NOTES.md`. |
| `merge_folds.py` | Joins runs that split the folds across several kernels/machines into one `preds/`. |
| `debug_model.py` | Error analysis from saved OOF predictions: confusion, per-class scores, subgroups, calibration, the errors to read, disagreement between runs → `Kernels/<ver>/debug/REPORT.md` + `errors.csv`. |
| `explain.py` | Why a model predicted what it did: class probabilities and the words that pushed the prediction (occlusion), for chosen ids, the top errors, or what-if texts. Needs weights saved with `save_model=True` / `save_adapter=True`. |
| `ensemble.py` | Weighted probability blend + per-class offsets, fit without the audit fold and scored on it. |

## Order of work

1. Fill the CONFIG block in `common.py`, put the data in `Competition Info & Starter Files/data/`.
2. `python Scripts/common.py` → paste the printed `FOLDS_MD5` into `common.py`. Never change the folds after this.
3. `python Scripts/make_kernel.py --version V1.0 --slug <name> --model <hf-id> --owner <kaggle-user>`
4. `python "Kernels/V1.0_<name>/train.py" --smoke` (local, CPU is fine), then push it (`KAGGLE_RUN_GUIDE.md`).
5. When it finishes: copy `preds/` into the kernel folder, run `python Scripts/debug_model.py V1.0`, read the
   errors (`CLAUDE.md` §5.4), write the findings in its `NOTES.md`, add a row to `EXPERIMENTS.md`.
6. `python Scripts/ensemble.py V1.0 V1.1 ... --out V3.0` → `Kernels/V3.0_ensemble/submission.csv`.

## Rented GPUs (RunPod / Vast.ai)

The templates also run outside Kaggle: copy `train.py` and the data to the machine and run
`python train.py --folds 0` (one fold per machine), then bring `output/preds/` back and join with `merge_folds.py`.
Cost and card choice: `Plans/GPU_COST_PLAN.md`.

> **ISU-Challenge Track A:** the training/ensembling templates here are for text classification and are not used. Track A generators live in `Kernels/V<x.y>_<slug>/` and implement the starter-kit `Translator` interface (see CLAUDE.md §5.3). `download_data.py` fetches the dataset into `Raw Dataset Collection/V0/`.
