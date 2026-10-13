# GPU cost plan: fine-tuning large models inside a 24-hour datathon

Written 2026-10-08 after HerWILL X UAP Datathon 2026. Goal: next time, fine-tune the same large models that 2nd-place
team IUT BakeNekos used (they had free access to a university cluster), within 24 hours and as cheaply as possible.

## What BakeNekos fine-tuned and on what

Source: their repo `IUT_BakeNekos-HerWillxUAP-Datathon-1st-Runners-up-Solution-main` (training logs `notebooks/*/outputs/log_*.json`,
research report Table 3). All logs carry `"sent_from": "CHPC (Bhaiya)"`: a university Slurm cluster run by a collaborator
outside the team.

| Model / seed | GPUs used | Minutes per fold (folds 0–4) |
|---|---|---|
| Gemma 4 31B, seed 42 | H200, RTX A6000 | 217, 216, 104, 218, 219 |
| Gemma 4 31B, seed 2 | A100 80GB, H200, RTX 6000 Ada, RTX A6000 | 100, 170, 115, 217, 219 |
| Gemma 4 31B, seed 3 | A100 80GB, RTX A6000 | 227, 223, 220, 113, 216 |
| Gemma 4 31B, seed 4 | H200, RTX 6000 Ada, RTX A6000 | 214, 103, 103, 170, 217 |
| Qwen3-32B, seed 42 | H200, RTX 6000 Ada, RTX A6000 | 84, 128, 130, 99, 132 |
| Qwen3-32B, seed 2 | RTX PRO 4000 Blackwell | 130, 133, 134, 131, 131 |
| multilingual-e5-large, seeds 1–3 | RTX PRO 4000 Blackwell | 12 each |
| Qwen3-14B | Kaggle T4 pilot (5.2 h/fold) and cluster (time not reported) | — |

Total measured: about 85 GPU-hours. Gemma peaked at about 21 GiB of GPU memory (4-bit QLoRA, max length 128, batch 8).

What each model was worth to their stack (removal test): Gemma −0.0105; Qwen3-32B +0.0007; e5-large +0.0008 (noise).
One Gemma seed scored 0.6239 and the 4-seed mean 0.6248.

## Prices (checked 2026-10-08; Vast.ai prices change hourly, re-check before buying)

| GPU | Memory | Vast.ai median (lowest) | RunPod Community | RunPod Secure |
|---|---|---|---|---|
| H200 | 141 GB | $5.14 ($3.95) | $3.59 | $4.59 |
| H100 SXM | 80 GB | $1.80 ($1.48) | $2.69 | $3.49 |
| A100 80GB PCIe | 80 GB | **$0.56** ($0.40) | $1.19 | $1.59 |
| A100 SXM | 80 GB | $0.77 ($0.31) | $1.39 | $1.59 |
| RTX 6000 Ada | 48 GB | $0.60 ($0.47) | $0.74 | $0.84 |
| L40S | 48 GB | $0.57 ($0.40) | $0.79 | $1.09 |
| A40 | 48 GB | ($0.40) | $0.35 | $0.49 |
| RTX A6000 | 48 GB | $0.40 ($0.32) | **$0.33** | $0.53 |
| RTX PRO 4000 Blackwell | 20–24 GB | **$0.27** ($0.20) | not offered as a pod | — |

Sources: https://vast.ai/pricing, https://www.runpod.io/pricing. Vast.ai "interruptible" instances are about 50% cheaper but
can be reclaimed mid-run; not recommended inside a 24-hour competition.

## Time per fold by card

| Model (folds) | H200 | A100 | RTX A6000 | RTX PRO 4000 |
|---|---|---|---|---|
| Gemma 4 31B (4 seeds = 20 folds) | ~1.5 h | ~1.8 h | ~3.6 h | does not fit (needs ~21 GB) |
| Qwen3-32B (2 seeds = 10 folds) | ~1.4 h | ~1.6 h | ~2.2 h | 2.2 h |
| Qwen3-14B (1 seed = 5 folds) | ~0.6 h | ~0.7 h | ~1.4 h | ~1.1 h |
| e5-large (3 seeds = 15 folds) | ~0.1 h | ~0.15 h | ~0.2 h | 0.2 h |

RTX PRO 4000 and A6000 times are from their logs. H200/A100 are estimates (their fast folds were 100–115 min, but the logs
don't say which of the two ran them). Qwen3-14B times are estimates (about half of Qwen3-32B).

## Plans and costs (all four models, 10-hour fine-tuning window)

| Plan | Machines at once | GPU hours | Cost (incl. ~10% overhead) |
|---|---|---|---|
| **A. Gemma on A100; Qwen3-32B, Qwen3-14B, e5 on RTX PRO 4000 (Vast.ai)** | 4 × A100 + 3 × PRO 4000 | 36 + 31 | **~$32** |
| A100 for everything (Vast.ai) | 7 × A100 | ~66 | ~$37 |
| RTX A6000 for everything (RunPod Community) | 12 × A6000 | ~120 | ~$40 |
| RTX A6000 for everything (Vast.ai) | 12 × A6000 | ~120 | ~$48 |
| RTX A6000 for everything (RunPod Secure) | 12 × A6000 | ~120 | ~$64 |
| A100 for everything (RunPod Community) | 7 × A100 | ~66 | ~$79 |
| B. Gemma on H200, the rest on PRO 4000 | 3 × H200 + 3 × PRO 4000 | 30 + 31 | ~$125 (RunPod H200) / ~$180 (Vast H200) |
| C. Everything on H200 | 5 × H200 | ~49 | ~$195 (RunPod) / ~$275 (Vast) |
| Minimum: Gemma × 1 seed only, 5 × A6000 (RunPod Community) | 5 × A6000 | ~23 | ~$8 |

Cost per Gemma fold: A100 1.8 h × $0.56 = **$1.00**; H200 1.5 h × $3.59 = **$5.40**. The H200 saves about 20 minutes per
fold at about five times the cost.

Storage: a 100–150 GB network volume for the model weights is about $7–10 per month, charged for the days you keep it (~$1–2).

## Recommendation: Plan A, load about $50

1. **Gemma 4 31B: 4 × A100 80GB on Vast.ai**, 5 folds per machine, about 9 hours.
2. **3 × RTX PRO 4000 on Vast.ai:**
   - machine 1: Qwen3-32B seed 42;
   - machine 2: Qwen3-32B seed 2;
   - machine 3: Qwen3-14B, then all e5-large runs.
3. Everything finishes in about 10 hours, leaving time for stacking and choosing submissions.

Fallbacks if Vast.ai lacks good machines on the day:
- RunPod RTX A6000 Community (~$40 for everything, 12 pods).
- RunPod H200 at $3.59 rather than Vast's $5.14 median, if H200 is the only option.

## 24-hour schedule

| Hours | What happens |
|---|---|
| 0–3 | Read the data, Kaggle baseline, test the training script on one rented machine with a 1,000-row check |
| 3–4 | Start all machines; weights load from a pre-filled volume |
| **4–14** | **Fine-tuning window (~10 hours)** |
| 14–20 | Stacking and calibration (CPU / Kaggle) |
| 20–24 | Choose finals by validation, not public score; submit |

## Checklist before the next competition

- [ ] Test the full QLoRA pipeline on the chosen platform beforehand (train, save fold outputs, copy back).
- [ ] Pre-download Gemma (~60 GB) and Qwen weights to a persistent volume in the region you'll use.
- [ ] Vast.ai: filter for reliability above 99%, datacenter hosts, fast download speed; avoid interruptible instances.
- [ ] Write each fold's outputs to persistent storage as soon as it finishes, so a lost machine costs at most one fold.
- [ ] Check machine availability the day before; keep about $50 on a second platform as backup.
- [ ] Set a spending limit so a forgotten machine can't run up a bill.
- [ ] Keep encoders and small models on Kaggle's free GPUs.

## Context: GPUs were not why we lost 2nd

- Our unselected V6.10 scored 0.75602 private, above BakeNekos's selected 0.75543. Selecting finals by validation would have
  won 2nd place.
- Their cluster models added about 0.01 to their stack; the id-structure features (which we also had) added about 0.12.
