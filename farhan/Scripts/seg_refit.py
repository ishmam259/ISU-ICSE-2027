"""Refit the seg_decode colour correction on every class (not only the 4 always-present ones).

For scenes where the label says a class is present, decode with the label constraint, take the mode colour of the
pixels assigned to that class, and refit the quadratic correction on all (AgX guess -> observed) pairs. Iterates
3 times; drops the worst 5% residuals as outliers. Uses every 4th scene.
  python Scripts/seg_refit.py
"""
import json

import numpy as np

import seg_decode as S


def main(iters=3):
    stems = sorted(p.stem for p in (S.DATA / "labels").glob("*.json"))[::4]
    model = json.loads((S.OUT / "seg_model.json").read_text())
    for it in range(iters):
        X, Y, names = [], [], []
        for stem in stems:
            lab, seg = S.label_of(stem), S.seg_of(stem)
            base = S.agx(S.LEGEND / 255 * 2 ** lab["exposure_compensation"])
            cls, dist = S.decode(stem, model, constrain=True)
            for name in S.allowed_classes(lab):
                m = (cls == S.ID[name]) & (dist < 25)
                if m.sum() < 150:
                    continue
                u, n = np.unique(seg[m].astype(int), axis=0, return_counts=True)
                if n.max() < 60:
                    continue
                X.append(S.features(base[S.ID[name]]))
                Y.append(u[n.argmax()].astype(float))
                names.append(name)
        X, Y, names = np.array(X), np.array(Y), np.array(names)
        W, *_ = np.linalg.lstsq(X, Y, rcond=None)
        r = np.abs(X @ W - Y).max(1)
        keep = r < np.percentile(r, 95)
        W, *_ = np.linalg.lstsq(X[keep], Y[keep], rcond=None)
        r = np.abs(X @ W - Y).max(1)
        per = {c: round(float(np.median(r[names == c])), 1) for c in sorted(set(names))}
        print(f"iter {it}: {len(X)} points; median max-abs residual per class {per}", flush=True)
        model = {"W": W.tolist(), "fit_classes": "all, harvested via label-constrained decode",
                 "n_points": int(keep.sum()), "fit_mae": float(np.abs(X[keep] @ W - Y[keep]).mean())}
    (S.OUT / "seg_model.json").write_text(json.dumps(model, indent=1))


if __name__ == "__main__":
    main()
