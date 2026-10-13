"""Ensemble committed preds: weighted probability average + per-class offsets, checked on a held-out fold.

Usage: python Scripts/ensemble.py V1.0 V1.1 V2.0 ... [--out V3.0] [--audit-fold 4]
Reads Kernels/<ver>_*/preds/{oof,test}_probs.npy (rows sorted by id; NaN = row not covered by that model).
Weights and offsets are fit on all folds except the audit fold, scored on the audit fold (honest estimate), then
refit on all OOF for the final test predictions. Pick finals by these numbers, not by the public leaderboard.
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load(ver):
    d = glob.glob(os.path.join(ROOT, "Kernels", f"{ver}_*", "preds"))
    assert d, f"no preds for {ver}"
    return np.load(os.path.join(d[0], "oof_probs.npy")), np.load(os.path.join(d[0], "test_probs.npy"))


def blend(P, w):
    """Weighted average over models that cover the row (NaN-aware); weights renormalised per row."""
    num = np.zeros(P[0].shape); den = np.zeros((P[0].shape[0], 1))
    for p, wi in zip(P, w):
        ok = ~np.isnan(p[:, :1])
        num += np.where(ok, np.nan_to_num(p) * wi, 0); den += ok * wi
    return num / np.maximum(den, 1e-12)


def fit_weights(y, P, step=0.1):
    """Coarse simplex grid search on the OOF metric (plain argmax). For more than ~5 models, use a stacker instead."""
    if len(P) == 1:
        return [1.0]
    grid = [round(float(v), 6) for v in np.arange(0, 1 + 1e-9, step)]
    best = (-1, None)
    for w in itertools.product(grid, repeat=len(P) - 1):
        if sum(w) > 1 + 1e-9:
            continue
        w = list(w) + [1 - sum(w)]
        s = C.score(y, blend(P, w).argmax(1))
        if s > best[0]:
            best = (s, w)
    return best[1]


def fit_recipe(y, P, mask):
    w = fit_weights(y[mask], [p[mask] for p in P])
    b, _ = C.tune_offsets(y[mask], blend(P, w)[mask])
    return w, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--audit-fold", type=int, default=C.N_FOLDS - 1)
    a = ap.parse_args()
    tr, te = C.load_data()
    y = tr[C.TARGET_COL].values
    O, T = zip(*[load(v) for v in a.versions])
    for v, o in zip(a.versions, O):
        ok = ~np.isnan(o[:, 0])
        C.report(y[ok], o[ok], f"{v} alone")
    audit = tr.fold.values == a.audit_fold
    w, b = fit_recipe(y, O, ~audit)
    held = C.report(y[audit], C.apply_offsets(blend(O, w)[audit], b), f"AUDIT fold {a.audit_fold} (honest)")
    w, b = fit_recipe(y, O, np.ones(len(y), bool))  # refit on all OOF
    oofp = blend(O, w)
    full = C.report(y, C.apply_offsets(oofp, b), "FINAL recipe on full OOF (optimistic)")
    print("weights", {v: round(x, 2) for v, x in zip(a.versions, w)}, "offsets", b)
    if a.out:
        d = os.path.join(ROOT, "Kernels", f"{a.out}_ensemble", "preds")
        os.makedirs(d, exist_ok=True)
        testp = blend(T, w)
        np.save(os.path.join(d, "oof_probs.npy"), oofp.astype(np.float32))
        np.save(os.path.join(d, "test_probs.npy"), testp.astype(np.float32))
        json.dump({"members": a.versions, "weights": dict(zip(a.versions, w)), "offsets": b,
                   "audit": held, "oof_full": full}, open(os.path.join(d, "metrics.json"), "w"), indent=1)
        C.write_submission(te, C.apply_offsets(testp, b), os.path.join(d, "..", "submission.csv"))
        print("wrote", d)


if __name__ == "__main__":
    main()
