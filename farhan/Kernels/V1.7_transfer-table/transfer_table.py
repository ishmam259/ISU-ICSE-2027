"""V1.7 transfer table: which scored features flip on Qwen2.5-VL-7B vs 3B, genuine vs anti.

Run from farhan/:  python Kernels/V1.7_transfer-table/transfer_table.py
Reads existing reports only (no model runs). Writes transfer_table.json and tables.md next to this script
(NOTES.md embeds tables.md).
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
FARHAN = os.path.dirname(os.path.dirname(HERE))
K = os.path.join(FARHAN, "Kernels")
LABELS = os.path.join(FARHAN, "Raw Dataset Collection", "V0", "base", "labels")

REPORTS = {  # (vlm, generator) -> path under Kernels/
    ("3B", "camera_v2"): "V3c_t1/output/reports/fail60_ref_camera_v2.json",
    ("3B", "v3c"): "V3c_t1/output/reports/fail60_candidate_v3c.json",
    ("7B", "camera_v2"): "V3c_proxy-7b/output/reports/proxy60_camera_v2.json",
    ("7B", "v3c"): "V3c_proxy-7b/output/reports/proxy60_v3c.json",
    ("7B", "identity"): "V1.6_proxy-7b/output/reports/proxy60_identity.json",
}
CROSSCHECK = {  # secondary copies of the same run, compared only
    ("3B", "camera_v2"): "V1.0_ref-camera-v2/output/reports/fail60_candidate_camera_v2.json",
    ("7B", "camera_v2"): "V1.6_proxy-7b/output/reports/proxy60_camera_v2.json",
}
RUNS = [("3B", "camera_v2"), ("3B", "v3c"), ("7B", "camera_v2"), ("7B", "v3c"), ("7B", "identity")]


def norm(v):
    # a None label (feature not applicable) is what the evaluator prompt calls UNKNOWN
    return "UNKNOWN" if v is None else str(v).strip().upper()


def load(rel):
    with open(os.path.join(K, rel), encoding="utf-8") as f:
        return {r["image"]: r for r in json.load(f)["failure_raw"]["images"]}


def label(stem):
    with open(os.path.join(LABELS, stem + ".json"), encoding="utf-8") as f:
        return json.load(f)


def classify(rec, lab):
    out = {}
    for f, ok in rec["feature_matches"].items():
        lv = norm(lab.get(f))
        rv = norm(rec["real_prediction"].get(f))
        gv = norm(rec["generated_prediction"].get(f))
        flip = not ok
        kind = None
        if flip:
            if rec["real_prediction"].get(f) is None or rec["generated_prediction"].get(f) is None:
                kind = "other"  # a null answer (evaluator quirk: null vs UNKNOWN), not a real VLM disagreement
            elif rv == lv and gv != lv:
                kind = "genuine"
            elif rv != lv:
                kind = "anti"
            else:
                kind = "other"
        out[f] = dict(flip=flip, kind=kind, label=lv, real=rv, gen=gv)
    return out


def main():
    data = {k: load(REPORTS[k]) for k in RUNS}
    cross = {}
    for k, p in CROSSCHECK.items():
        d = load(p)
        diff = sum(1 for s in d if d[s]["feature_matches"] != data[k][s]["feature_matches"]
                   or d[s]["generated_prediction"] != data[k][s]["generated_prediction"])
        cross[f"{k[0]}_{k[1]}"] = {"path": p, "scenes": len(d), "scenes_differing_from_primary": diff}
    stems = sorted(data[("3B", "camera_v2")])
    for k, d in data.items():
        assert sorted(d) == stems, k
    labs = {s: label(s) for s in stems}
    cls = {k: {s: classify(data[k][s], labs[s]) for s in stems} for k in RUNS}
    feats = sorted({f for k in cls for s in cls[k] for f in cls[k][s]})

    counts = {f: {} for f in feats}
    for f in feats:
        for k in RUNS:
            c = dict(genuine=0, anti=0, other=0, scored=0)
            for s in stems:
                x = cls[k][s].get(f)
                if x is None:
                    continue
                c["scored"] += 1
                if x["flip"]:
                    c[x["kind"]] += 1
            counts[f][k] = c
    transfers = {f: {} for f in feats}
    for f in feats:
        for g in ("camera_v2", "v3c"):
            transfers[f][g] = [s for s in stems
                               if cls[("3B", g)][s].get(f, {}).get("kind") == "genuine"
                               and cls[("7B", g)][s].get(f, {}).get("kind") == "genuine"]
    fail = {k: {s: data[k][s]["failure"] for s in stems} for k in RUNS}

    js = {
        "definitions": {
            "flip": "feature_matches[f] is False (VLM answer on generated differs from its answer on the real photo)",
            "genuine": "VLM answer on real photo == label and answer on generated != label",
            "anti": "VLM answer on real photo != label",
            "other": "flip where one of the two predictions is null (null vs UNKNOWN evaluator quirk); not a real disagreement",
            "label_none": "label None is read as UNKNOWN (as the evaluator prompt does)",
        },
        "sources": {f"{k[0]}_{k[1]}": v for k, v in REPORTS.items()},
        "crosscheck_copies": cross,
        "per_scene": {s: {f"{k[0]}_{k[1]}": {"failure": fail[k][s], "features": cls[k][s]} for k in RUNS} for s in stems},
        "per_feature_counts": {f: {f"{k[0]}_{k[1]}": counts[f][k] for k in RUNS} for f in feats},
        "transfers": transfers,
        "failures_per_run": {f"{k[0]}_{k[1]}": sum(fail[k].values()) for k in RUNS},
    }
    with open(os.path.join(HERE, "transfer_table.json"), "w", encoding="utf-8") as fh:
        json.dump(js, fh, indent=1)

    def cell(f, k):
        c = counts[f][k]
        t = c["genuine"] + c["anti"] + c["other"]
        return (f"{t} ({c['genuine']}/{c['anti']})" + (f" +{c['other']}n" if c["other"] else "")) if t else "0"

    L = ["Cell = total flips (genuine/anti); 'n' = null-answer artefact flips, counted in the total but neither genuine nor anti. Transfers = scenes where the flip is genuine on both 3B and 7B.\n",
         "| feature | scenes scored | 3B camera_v2 | 3B v3c | 7B camera_v2 | 7B v3c | 7B identity | transfers camera_v2 | transfers v3c |",
         "|---|---:|---|---|---|---|---|---:|---:|"]
    tot = defaultdict(lambda: [0, 0, 0])
    order = sorted(feats, key=lambda f: -(counts[f][("7B", "camera_v2")]["genuine"] + counts[f][("7B", "v3c")]["genuine"]))
    for f in order:
        L.append(f"| `{f}` | {counts[f][('7B', 'v3c')]['scored']} | " + " | ".join(cell(f, k) for k in RUNS)
                 + f" | {len(transfers[f]['camera_v2'])} | {len(transfers[f]['v3c'])} |")
        for k in RUNS:
            c = counts[f][k]
            tot[k][0] += c["genuine"]
            tot[k][1] += c["anti"]
            tot[k][2] += c["other"]
    L.append("| **total flips** | | " + " | ".join(f"{sum(tot[k])} ({tot[k][0]}/{tot[k][1]})" for k in RUNS)
             + f" | {sum(len(transfers[f]['camera_v2']) for f in feats)} | {sum(len(transfers[f]['v3c']) for f in feats)} |")
    L.append("")
    L.append("Scene-level failures (any feature flipped): " + ", ".join(f"{k[0]} {k[1]} {sum(fail[k].values())}/60" for k in RUNS))
    A = "\n".join(L)

    def tag(k, s):
        x = cls[k][s]
        fl = [f"{f}:{x[f]['kind'][0].upper()}" for f in sorted(x) if x[f]["flip"]]
        return ", ".join(fl) if fl else "-"

    B = ["G = genuine, A = anti, O = null-answer artefact. Scenes where scene-level fail/pass differs between 3B and 7B for at least one generator.\n",
         "| scene | 3B camera_v2 | 7B camera_v2 | 3B v3c | 7B v3c |", "|---|---|---|---|---|"]
    n = 0
    for s in stems:
        if any(fail[("3B", g)][s] != fail[("7B", g)][s] for g in ("camera_v2", "v3c")):
            n += 1
            B.append(f"| {s[-5:]} | " + " | ".join(tag(k, s) for k in RUNS[:4][0:1] + RUNS[2:3] + RUNS[1:2] + RUNS[3:4]) + " |")
    B.append(f"\n{n} scenes listed.")

    S = []
    for g in ("camera_v2", "v3c"):
        both = sum(fail[("3B", g)][s] and fail[("7B", g)][s] for s in stems)
        o3 = sum(fail[("3B", g)][s] and not fail[("7B", g)][s] for s in stems)
        o7 = sum(fail[("7B", g)][s] and not fail[("3B", g)][s] for s in stems)
        S.append(f"- {g}: fail on both {both}, only 3B {o3}, only 7B {o7}, neither {60 - both - o3 - o7}")
    idg = {s for s in stems if any(x["flip"] and x["kind"] == "genuine" for x in cls[("7B", "identity")][s].values())}
    for g in ("camera_v2", "v3c"):
        for v in ("3B", "7B"):
            gen = {s for s in stems if any(x["flip"] and x["kind"] == "genuine" for x in cls[(v, g)][s].values())}
            S.append(f"- {v} {g}: {len(gen)} scenes with >=1 genuine flip"
                     + (f"; {len(gen - idg)} of them have no genuine flip on the untouched render (7B identity: {len(idg)} scenes)" if v == "7B" else ""))
    with open(os.path.join(HERE, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("## Table A\n\n" + A + "\n\n## Scene agreement\n\n" + "\n".join(S) + "\n\n## Table B\n\n" + "\n".join(B) + "\n")
    with open(os.path.join(HERE, "tables.md"), encoding="utf-8") as fh:
        print(fh.read())
    print(json.dumps(cross, indent=1))


if __name__ == "__main__":
    sys.exit(main())
