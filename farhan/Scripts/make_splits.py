"""Pinned splits for Track A validation (PLAN V0 §3.1). Writes Processed Dataset/splits_v1/.

- paired_halves.json: the 60 real-photo scenes split 30/30 into A and B, stratified by driver identity (3) x
  lighting setting (4), alternating within each stratum after sorting by (belt, suitcase, baby_seat, driver_phone,
  stem). sample_00023 and sample_00026 (identical labels) are forced into the same half.
- synth100.json: 100 synthetic-core scenes (00060-01059), stratified by env x occupancy, fixed seed.
Deterministic: re-running gives identical files (md5 recorded in the README).
"""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Raw Dataset Collection" / "V0" / "base" / "labels"
OUT = ROOT / "Processed Dataset" / "splits_v1"


def lab(i):
    return json.loads((DATA / f"sample_{i:05d}.json").read_text())


def paired_halves(seed=20261012, tries=20000):
    """Stratified by driver identity x lighting; among random stratified splits, keep the one with the smallest
    worst-case A/B imbalance over the scored features (belt, suitcase, pose, baby seat, orientation, baby, phone,
    co-driver-seat objects) and exposure. 00023/00026 stay together."""
    labels = {i: lab(i) for i in range(60)}
    strata = defaultdict(list)
    for i, L in labels.items():
        driver = (L["driver_gender"], L["driver_height_m"], L["driver_weight_kg"])
        light = (L["light_front"], L["env_strength"], L["exposure_compensation"])
        strata[(driver, light)].append(i)
    feats = [lambda L: L["driver_safety_belt"] == "YES", lambda L: L["suitcase"] == "YES",
             lambda L: L["suitcase_pose"] == "FLAT", lambda L: L["baby_seat"] == "YES",
             lambda L: L["baby_seat_orientation"] == "REAR_FACING", lambda L: L["baby"] == "YES",
             lambda L: L["driver_phone"] == "YES", lambda L: L["exposure_compensation"] == 2.0,
             lambda L: L["driver_tshirt_color"] == "BLACK" and L["driver_safety_belt"] == "YES",
             lambda L: "YES" in (L["phone_codriver_seat"], L["colabottle_codriver_seat"], L["colacan_codriver_seat"])]
    rng = random.Random(seed)
    best = None
    for _ in range(tries):
        A = []
        carry = 0
        for s in sorted(strata, key=str):
            m = strata[s][:]
            rng.shuffle(m)
            k = len(m) // 2 + (len(m) % 2 if carry == 0 else 0)
            carry ^= len(m) % 2
            A += m[:k]
        if len(A) != 30 or (23 in A) != (26 in A):
            continue
        B = [i for i in range(60) if i not in A]
        cost = max(abs(sum(f(labels[i]) for i in A) - sum(f(labels[i]) for i in B)) for f in feats)
        if best is None or cost < best[0]:
            best = (cost, sorted(A), sorted(B))
    fmt = lambda xs: [f"sample_{i:05d}" for i in xs]
    return {"A": fmt(best[1]), "B": fmt(best[2]), "max_feature_imbalance": best[0], "seed": seed}


def synth100(seed=20261012):
    strata = defaultdict(list)
    for i in range(60, 1060):
        L = lab(i)
        occ = sum(L[k] == "YES" for k in ("passenger_codriver", "passenger_rear_seat_left", "passenger_rear_seat_right"))
        strata[(L["env"], min(occ, 2))].append(i)
    rng = random.Random(seed)
    keys = sorted(strata)
    total = sum(len(v) for v in strata.values())
    quota = {k: max(1, round(100 * len(strata[k]) / total)) for k in keys}
    while sum(quota.values()) > 100:
        quota[max(keys, key=lambda k: quota[k])] -= 1
    while sum(quota.values()) < 100:
        quota[max(keys, key=lambda k: len(strata[k]) - quota[k])] += 1
    pick = []
    for k in keys:
        pick += rng.sample(sorted(strata[k]), quota[k])
    return [f"sample_{i:05d}" for i in sorted(pick)]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"paired_halves.json": paired_halves(), "synth100.json": synth100()}
    md5 = {}
    for name, obj in files.items():
        text = json.dumps(obj, indent=1)
        (OUT / name).write_text(text)
        md5[name] = hashlib.md5(text.encode()).hexdigest()
    print(json.dumps(md5, indent=1))
