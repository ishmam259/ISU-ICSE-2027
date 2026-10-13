# KAGGLE RUN GUIDE — <Competition name>

> How to run compute and submit for this competition. **This file is committed; it contains no secrets.**
> Replace `<slug>` with the competition slug (the same value as `COMPETITION` in `Scripts/common.py`).

---

## 0. Read this first

- **Never run `kaggle competitions submit` without an explicit go-ahead.**
- Check the limits once and write them here: submissions per day, daily reset time, team size, deadline (UTC and local).

  ```python
  from kaggle.api.kaggle_api_extended import KaggleApi
  api = KaggleApi(); api.authenticate()
  for c in api.competitions_list(group="entered"):
      print(c.ref, c.deadline, c.max_daily_submissions, c.max_team_size)
  ```

## 1. Auth

Tokens live only in the gitignored env files in the repo root (`kaggle.env`, `teammate.env`, `KEYS.env`).
Never print a token, paste it into a kernel or notebook, or commit it. If one leaks, regenerate it at
kaggle.com → Settings → API.

Every fresh shell (variables do not persist between shells):

```bash
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
set -a; source kaggle.env; set +a          # or teammate.env to act as the teammate's account
kaggle config view | grep -v outdated      # -> username: <your kaggle username>
```

If a command fails with `403`, the competition rules haven't been accepted on that account: accept them in the web UI.

## 2. Data

```bash
kaggle competitions files <slug>
kaggle competitions download <slug> -p "Competition Info & Starter Files/data"
```

Then unzip into the same folder. In a Kaggle kernel, `"competition_sources": ["<slug>"]` in `kernel-metadata.json`
mounts the data. The mount path changes between Kaggle images, so `Scripts/common.py` searches `/kaggle/input` for
`train.csv` instead of hard-coding it.

## 3. Kernels (GPU runs)

```bash
python Scripts/make_kernel.py --version V1.0 --slug <name> --model <hf-id> --owner <kaggle-user>
python "Kernels/V1.0_<name>/train.py" --smoke                     # local check first
kaggle kernels push -p "Kernels/V1.0_<name>"
kaggle kernels status <kaggle-user>/<kernel-slug>
kaggle kernels output <kaggle-user>/<kernel-slug> -p "Kernels/V1.0_<name>/output"
cp "Kernels/V1.0_<name>/output/preds/"* "Kernels/V1.0_<name>/preds/"
```

- `kaggle kernels output` returns nothing while the kernel is still running.
- Kernels are pushed **private** (`is_private: true`); keep them private unless the team decides otherwise.
- Kaggle's 2×T4 machines: run one fold per GPU (the LLM template does this). Hugging Face Trainer with DataParallel
  doubles the effective batch and halves the optimiser steps.
- Session limit 12 h; GPU quota about 30 h per week per account.
- Large models that don't fit or finish on T4s: rent GPUs (`Plans/GPU_COST_PLAN.md`).

## 4. Submitting

```bash
kaggle competitions submit <slug> -f submission.csv -m "V3.0: short description"
kaggle competitions submissions <slug>
kaggle competitions leaderboard <slug> -s
```

`Scripts/common.py: write_submission` validates columns, ids, nulls and label values before writing. Log every
submission in `RESULTS.md`. **Only submit after an explicit go-ahead.**

## 5. Notes

<add platform quirks here as you find them>
