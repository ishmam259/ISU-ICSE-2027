# ==== Encoder fine-tune template. make_kernel.py prepends Scripts/common.py and fills CONFIG. ====
# Architecture: pretrained encoder + fresh N-way classification head (AutoModelForSequenceClassification).
# Trains K-fold on the pinned folds; saves OOF + test softmax probs from the best epoch of each fold (by the metric).
# Local smoke test: python Kernels/<ver>/train.py --smoke   (400 train rows, 1 fold, a few steps, CPU is fine)
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

CONFIG = {}  # __CONFIG__ (replaced by make_kernel.py)

DEFAULTS = dict(max_len=128, lr=2e-5, weight_decay=0.01, warmup=0.1, epochs=3, batch=32, grad_accum=1,
                label_smoothing=0.1, class_weights="sqrt_inv", clip=1.0, seed=42, eval_batch=128,
                save_model=False)  # save_model=True keeps each fold's best weights for Scripts/explain.py


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_loader(tok, texts, labels, bs, max_len, shuffle, seed=0):
    enc = tok(list(texts), truncation=True, max_length=max_len)
    ids = enc["input_ids"]
    idx = np.arange(len(ids))
    if shuffle:
        rng = np.random.default_rng(seed); rng.shuffle(idx)
        # bucket by length inside chunks of 50 batches: faster, still random
        chunks = [idx[i:i + bs * 50] for i in range(0, len(idx), bs * 50)]
        idx = np.concatenate([c[np.argsort([len(ids[j]) for j in c])] for c in chunks])
        batches = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        rng.shuffle(batches)
    else:
        idx = idx[np.argsort([len(ids[j]) for j in idx])]
        batches = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    pad = tok.pad_token_id

    def collate(b):
        b = b[0]
        L = max(len(ids[j]) for j in b)
        x = torch.full((len(b), L), pad, dtype=torch.long)
        m = torch.zeros((len(b), L), dtype=torch.long)
        for r, j in enumerate(b):
            x[r, :len(ids[j])] = torch.tensor(ids[j]); m[r, :len(ids[j])] = 1
        yb = torch.tensor(labels[b]) if labels is not None else None
        return x, m, yb, torch.tensor(b)
    trunc = float(np.mean([len(t) >= max_len for t in ids]))
    return DataLoader(batches, batch_size=1, shuffle=False, collate_fn=collate), trunc


@torch.no_grad()
def predict(model, loader, n, dev):
    model.eval()
    out = np.zeros((n, N_CLASSES), np.float32)  # noqa: F821
    for x, m, _, b in loader:
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
        out[b.numpy()] = torch.softmax(logits.float(), -1).cpu().numpy()
    return out


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    import transformers
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--folds", default=None)
    args, _ = ap.parse_known_args()
    cfg = {**DEFAULTS, **CONFIG}
    folds_run = [int(f) for f in (args.folds or cfg.get("folds", ",".join(map(str, range(N_FOLDS))))).split(",")]  # noqa: F821
    on_kaggle = os.path.exists("/kaggle/working")
    out_dir = "/kaggle/working/preds" if on_kaggle else os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "preds")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    t0 = time.time()

    tr, te = load_data()  # noqa: F821  (from common.py, prepended)
    md5 = check_folds(tr.fold.values)  # noqa: F821
    tr_mask, te_mask = np.ones(len(tr), bool), np.ones(len(te), bool)
    if args.smoke:
        tr_mask = np.arange(len(tr)) < 400
        te_mask = np.arange(len(te)) < 200
        folds_run = folds_run[:1]; cfg["epochs"] = 1
    y_all = tr[TARGET_COL].values  # noqa: F821
    tr_text, te_text = list(tr.text_n.values), list(te.text_n.values)
    tok = AutoTokenizer.from_pretrained(cfg["model"])

    oof = np.full((len(tr), N_CLASSES), np.nan, np.float32)  # noqa: F821
    test_sum = np.zeros((len(te), N_CLASSES), np.float32); n_test = 0  # noqa: F821
    te_idx = np.where(te_mask)[0]
    te_loader, te_trunc = make_loader(tok, [te_text[i] for i in te_idx], None, cfg["eval_batch"], cfg["max_len"], False)
    log = {"folds": {}}
    for k in folds_run:
        a = np.where(tr_mask & (tr.fold.values != k))[0]
        b = np.where(tr_mask & (tr.fold.values == k))[0]
        ya, yb = y_all[a], y_all[b]
        w = class_weights(ya, cfg["class_weights"])  # noqa: F821
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev),
                                            label_smoothing=cfg["label_smoothing"])
        # .float(): some checkpoints load fp16 weights -> "Attempting to unscale FP16 gradients".
        # Master weights must be fp32; autocast still runs the forward pass in fp16.
        model = AutoModelForSequenceClassification.from_pretrained(cfg["model"], num_labels=N_CLASSES).float().to(dev)  # noqa: F821
        nd = ["bias", "LayerNorm.weight", "layer_norm.weight", "LayerNorm.bias"]
        params = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)], "weight_decay": cfg["weight_decay"]},
                  {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0}]
        opt = torch.optim.AdamW(params, lr=cfg["lr"])
        va_loader, va_trunc = make_loader(tok, [tr_text[i] for i in b], None, cfg["eval_batch"], cfg["max_len"], False)
        # On Kaggle's 2-GPU machines, run one fold per GPU (see llm template) rather than DataParallel: DataParallel
        # doubles the effective batch and halves the optimiser steps.
        steps_per_epoch = math.ceil(len(a) / cfg["batch"] / cfg["grad_accum"])
        total = steps_per_epoch * cfg["epochs"]
        sch = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * total), total)
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
        best_s, best_probs, best_test, flog = -1, None, None, {"epochs": [], "train_loss": []}
        for ep in range(cfg["epochs"]):
            model.train()
            tl, trunc_tr = make_loader(tok, [tr_text[i] for i in a], ya, cfg["batch"], cfg["max_len"], True, seed=cfg["seed"] + 100 * k + ep)
            te0, losses = time.time(), []
            for step, (x, m, yy, _) in enumerate(tl):
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
                loss = loss_fn(logits.float(), yy.to(dev)) / cfg["grad_accum"]
                scaler.scale(loss).backward()
                if (step + 1) % cfg["grad_accum"] == 0 or step + 1 == len(tl):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
                losses.append(loss.item() * cfg["grad_accum"])
                if args.smoke and step >= 5:
                    break
            probs = predict(model, va_loader, len(b), dev)
            s = score(yb, probs.argmax(1))  # noqa: F821
            shares = (np.bincount(probs.argmax(1), minlength=N_CLASSES) / len(b)).round(3).tolist()  # noqa: F821
            flog["epochs"].append({"epoch": ep + 1, "dev_score": s, "train_loss": float(np.mean(losses)),
                                   "pred_shares": shares, "trunc_train_rate": trunc_tr, "seconds": round(time.time() - te0)})
            flog["train_loss"].append([float(v) for v in losses[::20]])
            print(f"fold {k} epoch {ep+1}: loss {np.mean(losses):.4f} dev {METRIC} {s:.4f} shares {shares} "  # noqa: F821
                  f"({time.time()-te0:.0f}s, total {time.time()-t0:.0f}s)", flush=True)
            if s > best_s:
                best_s, best_probs = s, probs
                best_test = predict(model, te_loader, len(te_idx), dev)
                if cfg.get("save_model"):  # keep the best epoch's weights, for Scripts/explain.py
                    model.save_pretrained(os.path.join(out_dir, f"fold{k}_model")); tok.save_pretrained(os.path.join(out_dir, f"fold{k}_model"))
        oof[b] = best_probs
        test_sum[te_idx] += best_test; n_test += 1
        flog.update(best_dev_score=float(best_s), trunc_valid_rate=va_trunc)
        log["folds"][str(k)] = flog
        np.save(os.path.join(out_dir, "oof_probs.npy"), oof)  # checkpoint per fold
        del model, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    test = np.where(te_mask[:, None], test_sum / max(n_test, 1), np.nan).astype(np.float32)
    np.save(os.path.join(out_dir, "oof_probs.npy"), oof)
    np.save(os.path.join(out_dir, "test_probs.npy"), test)
    done = ~np.isnan(oof[:, 0])
    rep = report(y_all[done], oof[done], cfg.get("version", "")) if done.any() else {}  # noqa: F821
    try:
        from huggingface_hub import HfApi
        rev = HfApi().model_info(cfg["model"]).sha
    except Exception:
        rev = "unknown"
    meta = {"version": cfg.get("version"), "model": cfg["model"], "hf_revision": rev, "config": cfg,
            "folds_run": folds_run, "folds_md5": md5, "oof": rep, "trunc_test_rate": te_trunc,
            "fold_logs": log["folds"], "seconds_total": round(time.time() - t0),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__, "smoke": args.smoke}
    json.dump(meta, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1, default=str)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for kk, fl in log["folds"].items():
            ax[0].plot(np.concatenate(fl["train_loss"]), label=f"fold {kk}")
            ax[1].plot([e["epoch"] for e in fl["epochs"]], [e["dev_score"] for e in fl["epochs"]], marker="o", label=f"fold {kk}")
        ax[0].set_title("train loss"); ax[1].set_title(f"dev {METRIC}"); ax[1].legend()  # noqa: F821
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "curve.png"), dpi=100)
    except Exception as e:
        print("plot failed", e)
    print("DONE", out_dir, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
