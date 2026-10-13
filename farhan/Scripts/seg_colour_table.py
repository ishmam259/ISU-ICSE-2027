"""Empirical class-colour table for the instance-seg PNGs (replaces the AgX colour model in seg_decode).

The seg colour of a class depends only on the scene's exposure_compensation, and repeats exactly between scenes with
the same exposure. At the three common exposures (1.1: 547 scenes, 2.0: 41, 0.0: 22) we find each class's colour by
co-occurrence: a "plateau" colour (>= MIN_PX pixels in a scene) that appears in exactly the scenes whose label says
the class is present. Always-present classes are the plateau colours found in (almost) every scene. Other exposures
are interpolated per channel (piecewise linear in exposure); the error of that is measured on the always-present
classes at all 91 exposures.

  python Scripts/seg_colour_table.py   -> Processed Dataset/masks_v1/colour_table.json
"""
import json
from collections import defaultdict

import numpy as np

import seg_decode as S

MIN_PX = 25
KEY_EXPOSURES = (0.0, 1.1, 2.0)
LABEL_KEY = {"driver_seatbelt": "driver_safety_belt", "driver_phone": "driver_phone",
             "passenger_codriver": "passenger_codriver", "codriver_seatbelt": "codriver_safety_belt",
             "passenger_rear_left": "passenger_rear_seat_left", "rear_left_seatbelt": "passenger_rear_left_safety_belt",
             "passenger_rear_right": "passenger_rear_seat_right",
             "rear_right_seatbelt": "passenger_rear_right_safety_belt", "phone_codriver": "phone_codriver_seat",
             "cola_bottle": "colabottle_codriver_seat", "cola_can": "colacan_codriver_seat", "suitcase": "suitcase",
             "baby_seat": "baby_seat", "baby": "baby"}
ALWAYS = ("background", "seat", "car_interior", "exterior", "driver")


def plateaus(stem):
    u, n = np.unique(S.seg_of(stem).reshape(-1, 3).astype(int), axis=0, return_counts=True)
    return {tuple(c): int(k) for c, k in zip(u, n) if k >= MIN_PX}


def discover(stems):
    """Return {class: colour} for one exposure group."""
    pres = {s: plateaus(s) for s in stems}
    labs = {s: S.label_of(s) for s in stems}
    count = defaultdict(int)
    for p in pres.values():
        for c in p:
            count[c] += 1
    cand = [c for c, k in count.items() if k >= 2]
    table, score = {}, {}
    # always-present colours (in >= 90% of scenes) can never be an optional class
    taken = {c for c, k in count.items() if k >= 0.9 * len(stems)}
    for cls, key in sorted(LABEL_KEY.items(), key=lambda kv: -sum(labs[s].get(kv[1]) == "YES" for s in stems)):
        y = np.array([labs[s].get(key) == "YES" for s in stems])
        if y.sum() == 0:
            continue
        best = None
        for c in cand:
            if c in taken:
                continue
            x = np.array([c in pres[s] for s in stems])
            tp, fp, fn = (x & y).sum(), (x & ~y).sum(), (~x & y).sum()
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if best is None or f1 > best[0]:
                best = (f1, c)
        if best is None:
            continue
        table[cls], score[cls] = best[1], round(float(best[0]), 3)
        if best[0] >= 0.9:
            taken.add(best[1])
    # always-present classes: colours in >= 90% of scenes; name them by nearest AgX-model prediction
    model = json.loads((S.OUT / "seg_model.json").read_text())
    pred = S.predict_colours(S.label_of(stems[0])["exposure_compensation"], model)
    common = [c for c, k in count.items() if k >= 0.9 * len(stems)]
    for cls in ALWAYS:
        if not common:
            break
        d = [np.abs(np.array(c) - pred[S.ID[cls]]).max() for c in common]
        if min(d) < 30:
            table[cls], score[cls] = common[int(np.argmin(d))], 1.0
    return table, score


def main():
    stems = sorted(p.stem for p in (S.DATA / "labels").glob("*.json"))
    by_e = defaultdict(list)
    for s in stems:
        by_e[S.label_of(s)["exposure_compensation"]].append(s)
    tables, scores = {}, {}
    for e in KEY_EXPOSURES:
        group = by_e[e][:300]
        tables[e], scores[e] = discover(group)
        print(f"exposure {e}: {len(group)} scenes; F1 per class {scores[e]}", flush=True)
    # interpolation check on always-present classes at every exposure
    errs = []
    for e, group in by_e.items():
        p = plateaus(group[0])
        for cls in ("car_interior", "seat", "exterior"):
            if all(cls in tables[k] for k in KEY_EXPOSURES):
                guess = interp(tables, cls, e)
                errs.append(min(np.abs(np.array(c) - guess).max() for c in p))
    print(f"interpolation error on always-present classes over {len(by_e)} exposures: "
          f"median {np.median(errs):.1f}, max {np.max(errs):.1f}")
    out = {"key_exposures": list(KEY_EXPOSURES), "min_px": MIN_PX,
           "colours": {str(e): {c: list(map(int, v)) for c, v in tables[e].items()} for e in KEY_EXPOSURES},
           "discovery_f1": {str(e): scores[e] for e in KEY_EXPOSURES},
           "interp_error_median": float(np.median(errs)), "interp_error_max": float(np.max(errs))}
    (S.OUT / "colour_table.json").write_text(json.dumps(out, indent=1))


def interp(tables, cls, e):
    xs = [k for k in KEY_EXPOSURES if cls in tables[k]]
    ys = np.array([tables[k][cls] for k in xs], float)
    return np.array([np.interp(e, xs, ys[:, ch]) for ch in range(3)])


if __name__ == "__main__":
    main()
