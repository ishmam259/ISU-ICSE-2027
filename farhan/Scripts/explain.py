"""Why did the model predict that? Word-level attribution for single rows, from a saved fold model.

Usage:
  python Scripts/explain.py --model "Kernels/V1.0_x/output/preds/fold0_model" --ids 123 456 789
  python Scripts/explain.py --model <dir> --from-errors V1.0 --n 20      # the most confident errors of that fold
  python Scripts/explain.py --model <dir> --text "some text to probe"   # what-if probes
The model folder comes from a run with CONFIG save_model=True (encoders) or save_adapter=True (QLoRA LLMs).
Use rows from the model's OWN validation fold, otherwise you explain memorised training rows.

Method: occlusion. Each word is removed in turn and the drop in the predicted class's probability is that word's
importance. It is model-agnostic (works for any classifier, including LLM heads) and easy to read: words in **bold**
pushed the prediction, words in ~~strikethrough~~ pushed against it. Also prints the probability of every class.
Writes a Markdown report next to the model (explain_<n>.md).
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def load(model_dir):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if os.path.exists(os.path.join(model_dir, "adapter_config.json")):  # QLoRA adapter
        from peft import AutoPeftModelForSequenceClassification
        model = AutoPeftModelForSequenceClassification.from_pretrained(model_dir, num_labels=C.N_CLASSES,
                                                                       device_map="auto", torch_dtype=torch.float16)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id
    model.eval()
    return model, tok


def probs(model, tok, texts, max_len, bs=32):
    import torch
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def explain(model, tok, text, max_len):
    words = text.split()
    base = probs(model, tok, [text], max_len)[0]
    c = int(base.argmax())
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    drops = base[c] - probs(model, tok, variants, max_len)[:, c] if words else np.array([])
    return base, c, words, drops


def render(words, drops, k=5):
    if not len(words):
        return ""
    top = set(np.argsort(-drops)[:k][drops[np.argsort(-drops)[:k]] > 0.02])
    neg = set(np.argsort(drops)[:k][drops[np.argsort(drops)[:k]] < -0.02])
    return " ".join(f"**{w}**" if i in top else f"~~{w}~~" if i in neg else w for i, w in enumerate(words))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", nargs="*", type=int, default=[])
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--from-errors", default=None, help="version whose debug/errors.csv to sample (run debug_model.py first)")
    ap.add_argument("--fold", type=int, default=None, help="fold of this model (default: read from the folder name foldK_)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=256)
    a = ap.parse_args()
    model, tok = load(a.model)
    tr, _ = C.load_data()
    fold = a.fold
    if fold is None and "fold" in os.path.basename(a.model.rstrip("/\\")):
        fold = int(os.path.basename(a.model.rstrip("/\\")).split("fold")[1].split("_")[0])
    items = []  # (label, text, true)
    by_id = tr.set_index(C.ID_COL)
    ids = list(a.ids)
    if a.from_errors:
        d = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Kernels", f"{a.from_errors}_*", "debug", "errors.csv"))
        import pandas as pd
        e = pd.read_csv(d[0])
        if fold is not None:
            e = e[e.fold == fold]
        ids += e[C.ID_COL].head(a.n).tolist()
    for i in ids:
        r = by_id.loc[i]
        if fold is not None and r.fold != fold:
            print(f"WARNING id {i} is in fold {r.fold}, not this model's validation fold {fold}: it was trained on")
        items.append((f"id {i}", r.text_n, int(r[C.TARGET_COL])))
    items += [(f"probe {j}", t, None) for j, t in enumerate(a.text)]
    L = [f"# Explanations: `{a.model}`", "",
         "**bold** = words that pushed the prediction; ~~strike~~ = words that pushed against it (occlusion).", ""]
    for name, text, true in items:
        base, c, words, drops = explain(model, tok, text, a.max_len)
        verdict = "" if true is None else (" ✔" if c == true else f" ✘ (true: {C.LABEL_NAMES[C.LABELS.index(true)]})")
        L += [f"## {name}: predicted {C.LABEL_NAMES[c]}{verdict}", "",
              "probabilities: " + ", ".join(f"{n} {p:.2f}" for n, p in zip(C.LABEL_NAMES, base)), "",
              "> " + render(words, drops), "",
              "top words: " + ", ".join(f"`{words[i]}` {drops[i]:+.2f}" for i in np.argsort(-np.abs(drops))[:8]), ""]
    path = os.path.join(a.model, f"explain_{len(items)}.md")
    open(path, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L[:40]))
    print("wrote", path)


if __name__ == "__main__":
    main()
