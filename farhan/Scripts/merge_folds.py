"""Merge fold-split runs of one model into a single preds/ folder (prediction contract, Kernels/README.md).

Usage: python Scripts/merge_folds.py <out_ver_dir> <part_preds_dir> [<part_preds_dir> ...]
OOF: each row taken from the part that covered it. Test: fold-weighted average of the parts' test probs.
Prints per-fold scores and predicted class shares (collapse check: a collapsed fold predicts ~one class).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    out, parts = sys.argv[1], sys.argv[2:]
    tr, te = C.load_data()
    y, f = tr[C.TARGET_COL].values, tr.fold.values
    md5 = C.check_folds(f)
    oof = np.full((len(tr), C.N_CLASSES), np.nan, np.float32)
    test = np.zeros((len(te), C.N_CLASSES), np.float64); nf = 0; metas = []
    for p in parts:
        o, t = np.load(os.path.join(p, "oof_probs.npy")), np.load(os.path.join(p, "test_probs.npy"))
        m = json.load(open(os.path.join(p, "metrics.json")))
        assert m["folds_md5"] == md5 and not m.get("smoke"), p
        ok = ~np.isnan(o[:, 0])
        assert np.isnan(oof[ok, 0]).all(), "parts overlap"
        oof[ok] = o[ok]
        k = len(m["folds_run"]); test += np.nan_to_num(t) * k; nf += k; metas.append(m)
    assert not np.isnan(oof[:, 0]).any(), "some folds missing"
    test = (test / nf).astype(np.float32)
    for k in range(C.N_FOLDS):
        r = f == k; pr = oof[r].argmax(1)
        print(f"fold {k}: {C.METRIC} {C.score(y[r], pr):.4f}  pred shares {np.round(np.bincount(pr, minlength=C.N_CLASSES) / r.sum(), 3)}")
    print("true shares", np.round(np.bincount(y, minlength=C.N_CLASSES) / len(y), 3),
          "| test pred shares", np.round(np.bincount(test.argmax(1), minlength=C.N_CLASSES) / len(te), 3))
    rep = C.report(y, oof, "merged OOF")
    os.makedirs(os.path.join(out, "preds"), exist_ok=True)
    np.save(os.path.join(out, "preds", "oof_probs.npy"), oof)
    np.save(os.path.join(out, "preds", "test_probs.npy"), test)
    json.dump({"version": metas[0].get("version"), "model": metas[0]["model"], "merged_from": parts,
               "folds_md5": md5, "folds_run": list(range(C.N_FOLDS)), "oof": rep, "part_metrics": metas},
              open(os.path.join(out, "preds", "metrics.json"), "w"), indent=1, default=str)
    print("wrote", out)


if __name__ == "__main__":
    main()
