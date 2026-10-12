"""Error analysis for one or more runs, from their saved out-of-fold predictions (no model weights needed).

Usage: python Scripts/debug_model.py V1.0 [V1.1 ...] [--top 30]
Writes Kernels/<ver>_*/debug/REPORT.md (+ errors.csv) for the first version given, comparing against the others.

What it answers:
  - Where is the model wrong?   confusion matrix, per-class P/R/F1, scores by subgroup (length, script, duplicate status,
                                 fold, id block) and by confidence bucket.
  - Is it calibrated?           accuracy vs confidence; a confident-and-wrong model needs different fixes than an unsure one.
  - Which errors to read?       most confident errors (often label noise or a pattern the model latched onto),
                                 least confident correct rows (the decision boundary), duplicates with conflicting labels.
  - Do models disagree?         rows where the compared runs disagree, and which one was right (ensemble headroom).
Read the listed rows by eye. Then write what you found in the kernel's NOTES.md and in the plan's Observations.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def kernel_dir(ver):
    d = glob.glob(os.path.join(ROOT, "Kernels", f"{ver}_*"))
    assert d, f"no kernel folder for {ver}"
    return d[0]


def subgroup_table(y, pred, groups, name):
    rows = []
    for g in sorted(pd.unique(groups), key=str):
        m = groups == g
        if m.sum() < 20:
            continue
        rows.append({name: g, "n": int(m.sum()), "share": round(m.mean(), 3), C.METRIC: round(C.score(y[m], pred[m]), 4),
                     "accuracy": round(float((y[m] == pred[m]).mean()), 4)})
    return pd.DataFrame(rows)


def md(df):
    return df.to_markdown(index=False) if len(df) else "_none_"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="+")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    tr, _ = C.load_data()
    y = tr[C.TARGET_COL].values
    P = {v: np.load(os.path.join(kernel_dir(v), "preds", "oof_probs.npy")) for v in a.versions}
    main_v = a.versions[0]
    p = P[main_v]
    ok = ~np.isnan(p[:, 0])
    tr, y, p = tr[ok].reset_index(drop=True), y[ok], p[ok]
    P = {v: q[ok] for v, q in P.items()}
    pred, conf = p.argmax(1), p.max(1)
    out = os.path.join(kernel_dir(main_v), "debug")
    os.makedirs(out, exist_ok=True)
    L = [f"# Error analysis: {main_v}", "", f"{len(y):,} out-of-fold rows. Metric {C.METRIC}: **{C.score(y, pred):.4f}**.", ""]

    # 1. confusion and per class
    rep = C.report(y, pred, main_v)
    cm = pd.DataFrame(rep["confusion"], index=[f"true {n}" for n in C.LABEL_NAMES], columns=[f"pred {n}" for n in C.LABEL_NAMES])
    L += ["## 1. Confusion matrix", "", cm.to_markdown(), "",
          md(pd.DataFrame([{"class": n, **{k: round(v, 3) for k, v in rep["per_class"][str(c)].items()}}
                           for c, n in zip(C.LABELS, C.LABEL_NAMES)])), ""]

    # 2. subgroups
    text = tr["text_n"].astype(str)
    nchar = text.str.len().values
    length = pd.cut(nchar, [-1, 20, 50, 100, 200, 10**9], labels=["<=20", "21-50", "51-100", "101-200", ">200"]).astype(str)
    script = np.where(text.str.contains(r"[^\x00-\x7F]"), "non-ASCII", "ASCII")
    key = tr[C.TEXT_COL].map(C.dedup_key)
    dup_n = key.map(key.value_counts()).values
    dup_lab = key.map(pd.Series(y).groupby(key.values).nunique()).values
    dup = np.where(dup_n == 1, "unique", np.where(dup_lab > 1, "duplicate, conflicting labels", "duplicate, same label"))
    idblock = pd.qcut(tr[C.ID_COL].rank(method="first"), 10, labels=False).values
    L += ["## 2. Where it fails (subgroups)", "",
          "Large gaps between subgroups point at what to fix (data, preprocessing, max length, a specialist model).", ""]
    for name, g in [("length (chars)", length), ("script", script), ("duplicates", dup), ("fold", tr.fold.values),
                    ("id decile", idblock)]:
        L += [f"### by {name}", "", md(subgroup_table(y, pred, np.asarray(g), name)), ""]

    # 3. calibration
    bins = pd.cut(conf, [0, .4, .5, .6, .7, .8, .9, .95, 1.0], include_lowest=True).astype(str)
    cal = pd.DataFrame({"confidence": bins, "correct": y == pred}).groupby("confidence")["correct"].agg(["size", "mean"])
    cal = cal.reset_index().rename(columns={"size": "n", "mean": "accuracy"})
    L += ["## 3. Calibration (accuracy by confidence)", "",
          "Accuracy far below confidence = over-confident (memorising, label noise); far above = under-confident.", "",
          md(cal.round(3)), ""]

    # 4. rows to read
    err = pd.DataFrame({C.ID_COL: tr[C.ID_COL].values, "fold": tr.fold.values, "true": y, "pred": pred,
                        "confidence": conf.round(3), "text": text.str.slice(0, 300)})
    for v in a.versions[1:]:
        err[f"pred_{v}"] = P[v].argmax(1)
    wrong = err[err.true != err.pred]
    wrong.sort_values("confidence", ascending=False).to_csv(os.path.join(out, "errors.csv"), index=False)
    cols = [C.ID_COL, "true", "pred", "confidence", "text"]
    L += ["## 4. Rows to read by eye", "",
          "### Most confident errors", "", "Often label noise, or a shortcut the model learned. Check each: is the label right?", "",
          md(wrong.sort_values("confidence", ascending=False).head(a.top)[cols]), "",
          "### Least confident correct rows (the decision boundary)", "",
          md(err[err.true == err.pred].sort_values("confidence").head(a.top)[cols]), "",
          "### Duplicates with conflicting labels", "",
          md(err[dup == "duplicate, conflicting labels"].sort_values("text").head(a.top)[cols]), "",
          f"All {len(wrong):,} errors, most confident first: `debug/errors.csv`.", ""]

    # 5. disagreement between runs
    if len(a.versions) > 1:
        rows = []
        for v in a.versions[1:]:
            q = P[v].argmax(1)
            d = q != pred
            rows.append({"other run": v, "disagree": int(d.sum()), "share": round(d.mean(), 3),
                         f"{main_v} right": int((d & (pred == y)).sum()), f"{v} right": int((d & (q == y)).sum()),
                         "both wrong": int((d & (pred != y) & (q != y)).sum())})
        oracle = np.zeros(len(y), bool)
        for q in P.values():
            oracle |= q.argmax(1) == y
        L += ["## 5. Disagreement with other runs", "",
              "Many disagreements where the other run is right = room for an ensemble.", "", md(pd.DataFrame(rows)), "",
              f"Oracle (any run right): accuracy {oracle.mean():.3f} vs {main_v} {(pred == y).mean():.3f}.", ""]

    L += ["## 6. Findings (fill in after reading)", "", "- ", ""]
    open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8").write("\n".join(L))
    print("wrote", os.path.join(out, "REPORT.md"))


if __name__ == "__main__":
    main()
