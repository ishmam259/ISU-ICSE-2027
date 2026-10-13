# ==== Decoder-LLM classifier template (QLoRA). make_kernel.py --template llm prepends Scripts/common.py and fills CONFIG. ====
# Architecture: decoder LLM (Qwen / Gemma / Llama style) + fresh N-way classification head on the last non-pad token
# (AutoModelForSequenceClassification). The base model is loaded in 4-bit NF4 and adapted with LoRA on all linear
# layers (QLoRA); the head is trained fully.
# Parallelism: one fold per GPU. The launcher starts one worker process per visible GPU, each running its share of
# the folds, then merges the per-fold files into the prediction contract (Kernels/README.md).
# Runs the same on Kaggle (2x T4, fp16) and on rented GPUs (A100/H100/H200: set CONFIG dtype="bf16").
# Smoke test: --smoke (tiny model, 400 rows, 1 fold). Timing probe: --time_steps 60 (prints minutes per epoch).
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

CONFIG = {}  # __CONFIG__ (replaced by make_kernel.py)

DEFAULTS = dict(max_len=160, lr=1e-4, weight_decay=0.0, warmup=0.05, epochs=1, batch=8, grad_accum=2,
                label_smoothing=0.1, class_weights="sqrt_inv", clip=1.0, seed=42, dtype="fp16",
                lora_r=16, lora_alpha=32, lora_dropout=0.05, eval_batch=32, load_4bit=True,
                lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                smoke_model="Qwen/Qwen2.5-0.5B", time_steps=0)


def ensure_packages():
    for mod, pkg in (("peft", "peft"), ("bitsandbytes", "bitsandbytes")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def out_dir():
    on_kaggle = os.path.exists("/kaggle/working")
    d = "/kaggle/working/preds" if on_kaggle else os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "preds")
    os.makedirs(d, exist_ok=True)
    return d


def batches_by_length(lengths, bs, shuffle, rng):
    idx = np.arange(len(lengths))
    if shuffle:
        rng.shuffle(idx)
        chunks = [idx[i:i + bs * 50] for i in range(0, len(idx), bs * 50)]  # sort inside chunks: less padding, still random
        idx = np.concatenate([c[np.argsort([lengths[j] for j in c])] for c in chunks])
        out = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        rng.shuffle(out)
        return out
    idx = idx[np.argsort(lengths)]
    return [idx[i:i + bs] for i in range(0, len(idx), bs)]


def collate(ids, rows, pad_id, torch):
    L = max(len(ids[j]) for j in rows)
    x = torch.full((len(rows), L), pad_id, dtype=torch.long)
    m = torch.zeros((len(rows), L), dtype=torch.long)
    for r, j in enumerate(rows):  # right padding: HF seq-cls pools the last non-pad token
        x[r, :len(ids[j])] = torch.tensor(ids[j]); m[r, :len(ids[j])] = 1
    return x, m


def build_model(cfg, model_name, torch, dtype):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
    kw = dict(num_labels=N_CLASSES, torch_dtype=dtype)  # noqa: F821
    if cfg["load_4bit"]:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        kw["device_map"] = {"": 0}
    model = AutoModelForSequenceClassification.from_pretrained(model_name, **kw)
    if cfg["load_4bit"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], task_type="SEQ_CLS",
                      target_modules=cfg["lora_targets"])
    model = get_peft_model(model, lcfg)
    for n, p in model.named_parameters():  # trainable params in fp32 so GradScaler can unscale them
        if p.requires_grad:
            p.data = p.data.float()
    return model


def worker(cfg, folds, smoke):
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    dev = torch.device("cuda")
    dtype = torch.bfloat16 if cfg["dtype"] == "bf16" else torch.float16
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    model_name = cfg["smoke_model"] if smoke else cfg["model"]
    tr, te = load_data()  # noqa: F821  (common.py, prepended)
    check_folds(tr.fold.values)  # noqa: F821
    tr_mask, te_mask = np.ones(len(tr), bool), np.ones(len(te), bool)
    if smoke:
        tr_mask = np.arange(len(tr)) < 400
        te_mask = np.arange(len(te)) < 200
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    enc_tr = tok(list(tr.text_n.values), truncation=True, max_length=cfg["max_len"])["input_ids"]
    te_idx = np.where(te_mask)[0]
    enc_te = tok([te.text_n.values[i] for i in te_idx], truncation=True, max_length=cfg["max_len"])["input_ids"]
    y_all = tr[TARGET_COL].values  # noqa: F821
    od = out_dir()

    @torch.no_grad()
    def predict(model, ids):
        model.eval()
        out = np.zeros((len(ids), N_CLASSES), np.float32)  # noqa: F821
        for rows in batches_by_length([len(t) for t in ids], cfg["eval_batch"], False, None):
            x, m = collate(ids, rows, tok.pad_token_id, torch)
            with torch.autocast("cuda", dtype=dtype):
                lg = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
            out[rows] = torch.softmax(lg.float(), -1).cpu().numpy()
        return out

    for k in folds:
        t0 = time.time()
        a = np.where(tr_mask & (tr.fold.values != k))[0]
        b = np.where(tr_mask & (tr.fold.values == k))[0]
        ya = y_all[a]
        w = class_weights(ya, cfg["class_weights"])  # noqa: F821
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev),
                                            label_smoothing=cfg["label_smoothing"])
        model = build_model(cfg, model_name, torch, dtype)
        model.config.pad_token_id = tok.pad_token_id
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        steps_per_epoch = math.ceil(len(a) / cfg["batch"] / cfg["grad_accum"])
        total = steps_per_epoch * cfg["epochs"]
        sch = get_linear_schedule_with_warmup(opt, max(1, int(cfg["warmup"] * total)), total)
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        ids_a = [enc_tr[i] for i in a]; ids_b = [enc_tr[i] for i in b]
        best = (-1, None, None); flog = {"epochs": []}
        for ep in range(cfg["epochs"]):
            model.train(); rng = np.random.default_rng(cfg["seed"] + 100 * k + ep)
            losses, te0 = [], time.time()
            bl = batches_by_length([len(t) for t in ids_a], cfg["batch"], True, rng)
            for step, rows in enumerate(bl):
                x, m = collate(ids_a, rows, tok.pad_token_id, torch)
                with torch.autocast("cuda", dtype=dtype):
                    lg = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
                loss = loss_fn(lg.float(), torch.tensor(ya[rows], device=dev)) / cfg["grad_accum"]
                scaler.scale(loss).backward()
                if (step + 1) % cfg["grad_accum"] == 0 or step + 1 == len(bl):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
                losses.append(loss.item() * cfg["grad_accum"])
                if step % 100 == 0:
                    el = time.time() - te0
                    print(f"[fold {k}] ep {ep+1} step {step}/{len(bl)} loss {np.mean(losses[-100:]):.4f} "
                          f"{el/(step+1):.2f}s/batch eta_epoch {el/(step+1)*len(bl)/60:.0f}min", flush=True)
                if cfg["time_steps"] and step + 1 >= cfg["time_steps"]:
                    print(f"TIMING {model_name}: {(time.time()-te0)/(step+1):.3f}s per batch of {cfg['batch']}; "
                          f"full epoch ~{(time.time()-te0)/(step+1)*len(bl)/60:.0f} min on this GPU", flush=True)
                    return
                if smoke and step >= 20:
                    break
            probs = predict(model, ids_b)
            s = score(y_all[b], probs.argmax(1))  # noqa: F821
            shares = (np.bincount(probs.argmax(1), minlength=N_CLASSES) / len(b)).round(3).tolist()  # noqa: F821
            flog["epochs"].append({"epoch": ep + 1, "dev_score": s, "train_loss": float(np.mean(losses)),
                                   "pred_shares": shares, "seconds": round(time.time() - te0)})
            print(f"[fold {k}] epoch {ep+1}: loss {np.mean(losses):.4f} dev {METRIC} {s:.4f} shares {shares} "  # noqa: F821
                  f"({time.time()-te0:.0f}s)", flush=True)
            if s > best[0]:
                best = (s, probs, predict(model, enc_te))
        flog.update(best_dev_score=float(best[0]), seconds=round(time.time() - t0), gpu=torch.cuda.get_device_name(0))
        # per-fold files are written as soon as the fold ends, so a lost machine costs at most one fold
        np.save(os.path.join(od, f"fold{k}_oof.npy"), best[1]); np.save(os.path.join(od, f"fold{k}_rows.npy"), b)
        np.save(os.path.join(od, f"fold{k}_test.npy"), best[2]); np.save(os.path.join(od, "test_rows.npy"), te_idx)
        json.dump(flog, open(os.path.join(od, f"fold{k}_log.json"), "w"))
        if cfg.get("save_adapter"):  # last epoch's adapter + head, for Scripts/explain.py
            model.save_pretrained(os.path.join(od, f"fold{k}_adapter")); tok.save_pretrained(os.path.join(od, f"fold{k}_adapter"))
        del model, opt; torch.cuda.empty_cache()


def merge(cfg, folds, smoke, t0):
    import torch
    import transformers
    tr, te = load_data()  # noqa: F821
    od = out_dir()
    oof = np.full((len(tr), N_CLASSES), np.nan, np.float32)  # noqa: F821
    test_sum = np.zeros((len(te), N_CLASSES), np.float32); n = 0; logs = {}  # noqa: F821
    te_idx = np.load(os.path.join(od, "test_rows.npy"))
    for k in folds:
        if not os.path.exists(os.path.join(od, f"fold{k}_oof.npy")):
            print("MISSING fold", k); continue
        oof[np.load(os.path.join(od, f"fold{k}_rows.npy"))] = np.load(os.path.join(od, f"fold{k}_oof.npy"))
        test_sum[te_idx] += np.load(os.path.join(od, f"fold{k}_test.npy")); n += 1
        logs[str(k)] = json.load(open(os.path.join(od, f"fold{k}_log.json")))
    te_mask = np.zeros(len(te), bool); te_mask[te_idx] = True
    test = np.where(te_mask[:, None], test_sum / max(n, 1), np.nan).astype(np.float32)
    np.save(os.path.join(od, "oof_probs.npy"), oof); np.save(os.path.join(od, "test_probs.npy"), test)
    done = ~np.isnan(oof[:, 0])
    rep = report(tr[TARGET_COL].values[done], oof[done], cfg.get("version", "")) if done.any() else {}  # noqa: F821
    meta = {"version": cfg.get("version"), "model": cfg["smoke_model"] if smoke else cfg["model"], "config": cfg,
            "folds_run": [int(k) for k in logs], "folds_md5": folds_md5(tr.fold.values), "oof": rep, "fold_logs": logs,  # noqa: F821
            "seconds_total": round(time.time() - t0), "gpus": torch.cuda.device_count(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__, "smoke": smoke}
    json.dump(meta, open(os.path.join(od, "metrics.json"), "w"), indent=1, default=str)
    print("DONE", od, f"{time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--time_steps", type=int, default=None)
    ap.add_argument("--model", default=None)
    args, _ = ap.parse_known_args()
    cfg = {**DEFAULTS, **CONFIG}
    if args.time_steps is not None:
        cfg["time_steps"] = args.time_steps
    if args.model:
        cfg["model"] = args.model
    folds = [int(f) for f in (args.folds or cfg.get("folds", ",".join(map(str, range(N_FOLDS))))).split(",")]  # noqa: F821
    if args.worker:
        worker(cfg, folds, args.smoke); return
    ensure_packages()
    import torch
    t0 = time.time()
    n_gpu = max(1, torch.cuda.device_count())
    shares = [folds[i::n_gpu] for i in range(n_gpu)]
    procs = []
    for g, fs in enumerate(shares):
        if not fs:
            continue
        cmd = [sys.executable, __file__, "--worker", "--folds", ",".join(map(str, fs))] + (["--smoke"] if args.smoke else [])
        if args.time_steps is not None:
            cmd += ["--time_steps", str(args.time_steps)]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}))
        print(f"GPU {g}: folds {fs}", flush=True)
    codes = [p.wait() for p in procs]
    print("worker exit codes", codes, flush=True)
    if not cfg["time_steps"]:
        merge(cfg, folds, args.smoke, t0)


if __name__ == "__main__":
    main()
