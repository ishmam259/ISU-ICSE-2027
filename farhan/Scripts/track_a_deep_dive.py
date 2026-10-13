"""V0.1 deep dive (CPU): label and photometric statistics for Track A.

Writes Processed Dataset/deep_dive_v1/stats.json and prints a summary used for CLAUDE.md section 2.
  python Scripts/track_a_deep_dive.py
"""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Raw Dataset Collection" / "V0" / "base"
OUT = ROOT / "Processed Dataset" / "deep_dive_v1"

# Features the Track A failure check scores (track_a_metrics.public_features: excludes colour/emotion/gender/env/light,
# height, weight, head angle, and nulls except baby -> UNKNOWN)
IGNORED = {"participant_driver", "car", "height_m", "weight_kg", "light_front", "light_back_left", "light_back_right",
           "env_strength", "exposure_compensation"}
IGNORED_PARTS = ("color", "colour", "emotion", "gender", "env", "light")


def public_features(label):
    out = {}
    for k, v in label.items():
        if k in IGNORED or any(p in k.lower() for p in IGNORED_PARTS):
            continue
        if k == "baby" and v is None:
            out[k] = "UNKNOWN"
        elif v is not None and isinstance(v, (str, bool)):
            out[k] = v
    return out


def labels():
    return {p.stem: json.loads(p.read_text()) for p in sorted((DATA / "labels").glob("*.json"))}


def photometrics(path, size=(480, 270)):
    a = np.asarray(Image.open(path).convert("RGB").resize(size), float)
    hsv = np.asarray(Image.open(path).convert("RGB").resize(size).convert("HSV"), float)
    g = a.mean(-1)
    grad = np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    return {"mean": g.mean(), "r": a[..., 0].mean(), "g": a[..., 1].mean(), "b": a[..., 2].mean(),
            "sat": hsv[..., 1].mean() / 2.55, "grad": grad / 2, "p1": np.percentile(g, 1), "p99": np.percentile(g, 99)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = labels()
    stems = sorted(L)
    paired = [s for s in stems if (DATA / "real" / f"{s}_real.jpg").exists()]
    synth = [s for s in stems if s not in paired]
    stats = {"n_scenes": len(stems), "n_paired": len(paired), "n_synth": len(synth)}

    # scored-feature distributions, 60 vs 1000
    dist = {}
    for name, group in (("paired", paired), ("synth", synth)):
        c = {}
        for s in group:
            for k, v in public_features(L[s]).items():
                c.setdefault(k, Counter())[v] += 1
        dist[name] = {k: dict(v) for k, v in sorted(c.items())}
    stats["scored_feature_distribution"] = dist

    # scored features per paired scene, Hamming diversity if all 60 fail
    vecs = [public_features(L[s]) for s in paired]
    stats["scored_per_paired_scene"] = dict(Counter(len(v) for v in vecs))
    d = [np.mean([a[k] != b[k] for k in set(a) & set(b)]) for a, b in combinations(vecs, 2)]
    stats["hamming_if_all_60_fail"] = float(np.mean(d))
    stats["distinct_paired_vectors"] = len({json.dumps(v, sort_keys=True) for v in vecs})
    dup = [(a, b) for a, b in combinations(paired, 2) if L[a] == L[b]]
    stats["identical_label_pairs_paired"] = dup

    # null pattern sanity: attribute present iff its parent is YES
    parents = {"passenger_codriver": "passenger_codriver_", "passenger_rear_seat_left": "passenger_rear_left_",
               "passenger_rear_seat_right": "passenger_rear_right_", "suitcase": "suitcase_",
               "baby_seat": "baby_seat_", "phone_codriver_seat": "phone_codriver_seat_"}
    viol = Counter()
    for s in stems:
        for p, pref in parents.items():
            for k, v in L[s].items():
                if k.startswith(pref) and k != p and (v is None) == (L[s][p] == "YES"):
                    viol[f"{p}->{k}"] += 1
    stats["null_pattern_violations"] = dict(viol)
    stats["baby_null_when_baby_seat"] = {
        "baby_seat_YES_baby_null": sum(L[s]["baby_seat"] == "YES" and L[s]["baby"] is None for s in stems),
        "baby_seat_NO_baby_not_null": sum(L[s]["baby_seat"] == "NO" and L[s]["baby"] is not None for s in stems)}

    # photometrics per lighting setting (paired: sim vs real) and synth sample
    rows = {}
    for s in paired:
        lab = L[s]
        key = f"light_front={lab['light_front']},env_strength={lab['env_strength']},exposure={lab['exposure_compensation']}"
        rows.setdefault(key, {"sim": [], "real": []})
        rows[key]["sim"].append(photometrics(DATA / "images" / f"{s}_sim.png"))
        rows[key]["real"].append(photometrics(DATA / "real" / f"{s}_real.jpg"))
    agg = lambda xs: {k: round(float(np.mean([x[k] for x in xs])), 1) for k in xs[0]}
    stats["photometrics_by_lighting"] = {k: {"n": len(v["sim"]), "sim": agg(v["sim"]), "real": agg(v["real"])}
                                         for k, v in sorted(rows.items())}
    stats["photometrics_synth100_sample"] = agg([photometrics(DATA / "images" / f"{s}_sim.png") for s in synth[::10]])

    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "scored_feature_distribution"}, indent=1))


if __name__ == "__main__":
    main()
