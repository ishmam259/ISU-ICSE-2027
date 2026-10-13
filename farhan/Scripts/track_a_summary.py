"""Summarise official Track A evaluator reports (PLAN V0 §3.2, §3.6).

  python Scripts/track_a_summary.py <report_qwen.json> [<report_moondream.json> ...] [--out DIR] [--halves]

Writes per_scene.csv (one row per scene x VLM: failure, flipped features, parse error) and summary.json (failure rate
per VLM, per half A/B, flip counts per feature, realism headline metrics, diversity, SAM score stats, efficiency).
Qwen is the primary VLM (CLAUDE.md §3).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HALVES = ROOT / "Processed Dataset" / "splits_v1" / "paired_halves.json"


def vlm_name(report, path):
    model = (report.get("failure_raw", {}).get("inference") or {}).get("model", "")
    for key in ("qwen", "moondream"):
        if key in model.lower() or key in path.name.lower():
            return key
    return path.stem


def summarise(path, halves):
    r = json.loads(Path(path).read_text())
    vlm = vlm_name(r, Path(path))
    fr = r.get("failure_raw", {})
    rows, flips, parse_err = [], Counter(), 0
    for row in fr.get("images", []):
        gen = row.get("generated_prediction") or {}
        real = row.get("real_prediction") or {}
        flipped = sorted(k for k, ok in row.get("feature_matches", {}).items() if not ok)
        empty = (gen == {}) or (real == {})
        parse_err += empty
        flips.update(flipped)
        rows.append({"vlm": vlm, "stem": row["image"], "half": halves.get(row["image"], "-"),
                     "failure": int(bool(row.get("failure"))), "n_flipped": len(flipped),
                     "flipped": ";".join(flipped), "parse_error": int(empty),
                     "seconds": round(row.get("inference_seconds", 0), 2)})
    by_half = {}
    for h in ("A", "B"):
        sub = [x for x in rows if x["half"] == h]
        if sub:
            by_half[h] = {"failure_rate": round(sum(x["failure"] for x in sub) / len(sub), 4), "n": len(sub)}
    real = (r.get("realism_raw") or {}).get("generated_vs_real", {}).get("summary", {})
    sim = (r.get("realism_raw") or {}).get("simulated_vs_real", {}).get("summary", {})
    headline = {k: {"generated": real.get(k), "simulated": sim.get(k)}
                for k in ("fid", "kid_mean", "inception_score_mean", "ssim", "wasserstein_distance") if k in real or k in sim}
    final = r.get("final", {})
    sam = r.get("sam", {}).get("simulated_vs_generated", {})
    summary = {
        "vlm": vlm, "failure_rate": fr.get("failure_rate"), "failures": fr.get("failures"), "executed": fr.get("executed"),
        "by_half": by_half, "parse_errors": parse_err, "flips_per_feature": dict(flips.most_common()),
        "realism_headline": headline,
        "diversity": {"hamming": final.get("feature_diversity", {}).get("mean_pairwise_hamming"),
                      "clip": final.get("clip_visual_diversity", {}).get("mean_cosine_distance")},
        "sam_summary": sam.get("summary", {k: v for k, v in sam.items() if not isinstance(v, (list, dict))}),
        "efficiency": r.get("efficiency"),
    }
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    halves = {}
    if HALVES.exists():
        h = json.loads(HALVES.read_text())
        halves = {s: k for k in ("A", "B") for s in h[k]}
    out = Path(a.out or Path(a.reports[0]).parent)
    out.mkdir(parents=True, exist_ok=True)
    summaries, rows = [], []
    for p in a.reports:
        s, r = summarise(p, halves)
        summaries.append(s)
        rows += r
    (out / "summary.json").write_text(json.dumps(summaries, indent=1, default=str))
    if rows:
        with open(out / "per_scene.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for s in summaries:
        print(f"{s['vlm']:>10}: failure {s['failure_rate']} ({s['failures']}/{s['executed']}), "
              f"halves {s['by_half']}, parse errors {s['parse_errors']}, top flips "
              f"{dict(list(s['flips_per_feature'].items())[:5])}")


if __name__ == "__main__":
    main()
