"""Summarise the V1.7 mask-check run: pass counts per generator (old v1 rule vs lev2026), per-object fail table.
  python Kernels/V1.7_mask-check-v2/summarize.py [dir with tier0/*.json]"""
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "Processed Dataset/tier0_v1/kaggle_isu-mask-check-v2") / "tier0"
rows = {}
for f in sorted(root.glob("*.json")):
    for name, c in json.loads(f.read_text())["cands"].items():
        rows[name] = c
print("| generator | v1 rule | lev2026 | KID dKID vs render |")
print("|---|---|---|---|")
for name, c in rows.items():
    n = len(c["validity_objects"])
    print(f"| {name} | {n - len(c['validity_v1_fail'])}/{n} | {n - len(c['validity_fail'])}/{n} | {c['all']['dkid']:+.4f} |")
print()
objs = sorted({o for c in rows.values() for p in c["validity_objects"].values() for o in p["new"]})
print("| generator | " + " | ".join(objs) + " |")
print("|---|" + "---|" * len(objs))
fails = {}
for name, c in rows.items():
    cnt = Counter()
    fails[name] = defaultdict(list)
    for s, p in c["validity_objects"].items():
        for o, v in p["new"].items():
            if not v[0]:
                cnt[o] += 1
                fails[name][o].append(s[-5:])
    print(f"| {name} | " + " | ".join(str(cnt.get(o, 0)) for o in objs) + " |")
print()
for name in rows:
    print(name, {o: v for o, v in fails[name].items()})
print()
print("v1-rule failing objects (worst object per failing scene):")
for name, c in rows.items():
    print(name, Counter(ast.literal_eval(w)["object"] for _, w in c["validity_v1_fail"]))
