"""Shared, dependency-light helpers used by every model and kernel.

Kept self-contained (numpy/pandas/sklearn only) so make_kernel.py can paste it verbatim into Kaggle kernels.
Edit the CONFIG block below once per competition; everything else reads from it.
"""
import hashlib
import os
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

# ============================== COMPETITION CONFIG (fill in per competition) ==============================
COMPETITION = "<kaggle-competition-slug>"  # as in `kaggle competitions download <slug>`
DATA_SUBDIR = "data"                        # local data lives in "Competition Info & Starter Files/<DATA_SUBDIR>"
ID_COL, TEXT_COL, TARGET_COL = "id", "text", "y"
PRED_COL = "y_pred"                         # target column name in sample_submission.csv
LABELS = [0, 1, 2]                          # integer class labels, in order
LABEL_NAMES = ["class 0", "class 1", "class 2"]
METRIC = "macro_f1"                         # one of METRICS below; add your own if needed
N_FOLDS = 5
# md5 of the fold array (train sorted by id). Leave None until the first `python Scripts/common.py`, then paste
# the printed value here so every kernel asserts the same split.
FOLDS_MD5 = None
# ==========================================================================================================

N_CLASSES = len(LABELS)
METRICS = {
    "macro_f1": lambda y, p: f1_score(y, p, labels=LABELS, average="macro", zero_division=0),
    "micro_f1": lambda y, p: f1_score(y, p, labels=LABELS, average="micro", zero_division=0),
    "weighted_f1": lambda y, p: f1_score(y, p, labels=LABELS, average="weighted", zero_division=0),
    "accuracy": lambda y, p: accuracy_score(y, p),
}


def score(y, pred):
    """The competition metric on hard class predictions."""
    return float(METRICS[METRIC](np.asarray(y), np.asarray(pred)))


def find_data_dir():
    """Local template path, or the Kaggle mount (searched, because the mount path changes between images)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for up in range(4):
        d = os.path.join(here, *[".."] * up, "Competition Info & Starter Files", DATA_SUBDIR)
        if os.path.exists(os.path.join(d, "train.csv")):
            return d
    if os.path.exists("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            if "train.csv" in files and "test.csv" in files:
                return root
    raise FileNotFoundError("train.csv not found")


def normalize(text):
    """Minimal normalisation: NFC, collapse whitespace, cap length. Keeps case, emoji and punctuation."""
    t = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", t).strip()[:2000]


def dedup_key(text):
    """Key used to keep duplicate texts in the same fold."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text)).lower()).strip()


def load_data(data_dir=None):
    """Train and test, each sorted by ascending id (the row order of every .npy contract file)."""
    d = data_dir or find_data_dir()
    tr = pd.read_csv(os.path.join(d, "train.csv")).sort_values(ID_COL).reset_index(drop=True)
    te = pd.read_csv(os.path.join(d, "test.csv")).sort_values(ID_COL).reset_index(drop=True)
    for df in (tr, te):
        df["text_n"] = df[TEXT_COL].map(normalize)
    tr["fold"] = make_folds(tr)
    return tr, te


def make_folds(tr):
    """Stratified, duplicate-grouped, library-version-independent folds.

    Duplicate texts share a fold (labelled by their majority class); groups are ordered by md5 of the text inside
    each class and dealt round-robin, so the split never depends on a random generator or sklearn version.
    tr must be sorted by id. Returns an int array aligned to tr.
    """
    key = tr[TEXT_COL].map(dedup_key)
    g = pd.DataFrame({"key": key, "y": tr[TARGET_COL].values})
    glab = g.groupby("key")["y"].agg(lambda s: s.value_counts().sort_index().idxmax())  # mode, ties -> smallest
    gdf = glab.rename("y").reset_index()
    gdf["h"] = gdf["key"].map(lambda k: hashlib.md5(k.encode("utf-8")).hexdigest())
    gdf = gdf.sort_values(["y", "h"]).reset_index(drop=True)
    gdf["fold"] = gdf.groupby("y").cumcount() % N_FOLDS
    return key.map(dict(zip(gdf["key"], gdf["fold"]))).values.astype(int)


def folds_md5(folds):
    return hashlib.md5(np.asarray(folds, dtype=np.int8).tobytes()).hexdigest()


def check_folds(folds):
    """Assert the pinned split (skipped, with a warning, until FOLDS_MD5 is filled in)."""
    m = folds_md5(folds)
    if FOLDS_MD5 is None:
        print(f"WARNING: FOLDS_MD5 not set in common.py; this split is {m}")
    else:
        assert m == FOLDS_MD5, f"fold mismatch: {m} != {FOLDS_MD5}"
    return m


def class_weights(y, mode="sqrt_inv"):
    """Per-class loss weights, normalised so the average weight per row is 1. mode: sqrt_inv | inv | none."""
    cnt = np.bincount(y, minlength=N_CLASSES).astype(float)
    if mode == "none":
        return np.ones(N_CLASSES)
    w = len(y) / (N_CLASSES * np.maximum(cnt, 1))
    w = np.sqrt(w) if mode == "sqrt_inv" else w
    return w / (w * cnt).sum() * cnt.sum()


def report(y, probs_or_pred, name=""):
    """Standard report. Returns a dict; also prints a compact summary."""
    a = np.asarray(probs_or_pred)
    pred = a.argmax(1) if a.ndim == 2 else a
    y = np.asarray(y)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    out = {"metric": METRIC, "score": score(y, pred),
           "per_class": {str(c): {"p": float(p[i]), "r": float(r[i]), "f1": float(f[i]), "n": int(s[i])}
                         for i, c in enumerate(LABELS)},
           "confusion": confusion_matrix(y, pred, labels=LABELS).tolist()}
    print(f"[{name}] {METRIC} {out['score']:.4f} | class F1 "
          + " / ".join(f"{out['per_class'][str(c)]['f1']:.3f}" for c in LABELS))
    return out


def apply_offsets(probs, b):
    """pred = argmax_c log(max(p_c, 1e-8)) + b_c."""
    return (np.log(np.maximum(probs, 1e-8)) + np.asarray(b)[None, :]).argmax(1)


def tune_offsets(y, probs, grid=np.arange(-1.0, 1.001, 0.05), rounds=3):
    """Coordinate ascent over per-class log-offsets (b_0 fixed at 0) to maximise the metric.

    Useful when the metric rewards rare classes (macro F1). Fit on OOF only; check on held-out folds before trusting.
    """
    b = np.zeros(N_CLASSES)
    best = score(y, apply_offsets(probs, b))
    for _ in range(rounds):
        moved = False
        for c in range(1, N_CLASSES):
            for v in grid:
                trial = b.copy(); trial[c] = v
                s = score(y, apply_offsets(probs, trial))
                if s > best + 1e-6 or (abs(s - best) <= 1e-6 and abs(v) < abs(b[c])):
                    best, b, moved = s, trial, moved or s > best + 1e-6
        if not moved:
            break
    return tuple(round(float(v), 3) for v in b), best


def validate_submission(sub, test_ids):
    """Hard checks before anything reaches `kaggle competitions submit`."""
    assert list(sub.columns) == [ID_COL, PRED_COL], sub.columns
    assert len(sub) == len(test_ids), len(sub)
    assert sub[ID_COL].is_unique and set(sub[ID_COL]) == set(test_ids)
    assert sub[PRED_COL].notna().all() and set(sub[PRED_COL].unique()) <= set(LABELS)
    return True


def write_submission(test_df, pred, path):
    """Writes the submission in sample_submission row order, after validation."""
    ss = pd.read_csv(os.path.join(find_data_dir(), "sample_submission.csv"))
    m = dict(zip(test_df[ID_COL].values, np.asarray(pred).astype(int)))
    sub = pd.DataFrame({ID_COL: ss[ID_COL].values, PRED_COL: ss[ID_COL].map(m).astype(int).values})
    validate_submission(sub, test_df[ID_COL].values)
    sub.to_csv(path, index=False)
    return sub


if __name__ == "__main__":  # quick data check: shapes, class mix, fold sizes and the FOLDS_MD5 to pin
    tr, te = load_data()
    print(f"train {tr.shape}, test {te.shape}")
    print("class shares:", dict(zip(LABELS, np.round(np.bincount(tr[TARGET_COL], minlength=N_CLASSES) / len(tr), 4))))
    print("fold sizes:", np.bincount(tr.fold).tolist())
    print("FOLDS_MD5 =", repr(folds_md5(tr.fold.values)))
