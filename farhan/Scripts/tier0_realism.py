"""Tier 0: official realism metrics on one half of the 60 paired scenes, on the local CPU (no Kaggle).

Runs the starter kit's evaluate_public_realism unchanged on a temporary folder (generated = camera-model output,
simulated = untouched render, reference = real photo) and reports, per metric, generated vs simulated, plus R_win =
number of metrics where the generated images are closer to the real photos than the renders are.

  python Scripts/tier0_realism.py --half A [--set saturation=1.2 blur=0.8 ...] [--tag name]
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "Competition Info & Starter Files" / "Starterkit-ICSE-2027" / "track_a"))
from camera_model import CameraModel, DATA, OUT  # noqa: E402
from PIL import Image  # noqa: E402


def run(half, overrides, tag):
    import track_a_metrics as M
    from allowed_scenes import allowed  # real photos 00000-00029 only (Lev, 2026-10-22)
    stems = sorted(s for s in json.loads((ROOT / "Processed Dataset" / "splits_v1" / "paired_halves.json").read_text())[half]
                   if allowed(s)) if half in ("A", "B") else __import__("allowed_scenes").ALLOWED_REAL
    params = dict(json.loads((OUT / "params.json").read_text()), **overrides)
    cm = CameraModel(params)
    tmp = Path(tempfile.mkdtemp(prefix="tier0_"))
    for n in ("simulated", "generated", "reference"):
        (tmp / n).mkdir()
    t = time.perf_counter()
    for s in stems:
        shutil.copy(DATA / "images" / f"{s}_sim.png", tmp / "simulated" / f"{s}_sim.png")
        shutil.copy(DATA / "real" / f"{s}_real.jpg", tmp / "reference" / f"{s}_real.jpg")
        cm.translate(Image.open(DATA / "images" / f"{s}_sim.png"), seed=int(s[-5:])).save(tmp / "generated" / f"{s}.png")
    gen_s = (time.perf_counter() - t) / len(stems)
    r = M.evaluate_public_realism({n: tmp / n for n in ("simulated", "generated", "reference")})
    shutil.rmtree(tmp, ignore_errors=True)
    d = r["metric_directions"]
    g = dict(r["generated_vs_real"]["summary"], **r["generated_vs_real"]["distribution"])
    s = dict(r["simulated_vs_real"]["summary"], **r["simulated_vs_real"]["distribution"])
    rows, wins = {}, 0
    for k, direction in d.items():
        if g.get(k) is None or s.get(k) is None:
            continue
        better = g[k] > s[k] if direction == "higher" else g[k] < s[k]
        wins += better
        rows[k] = {"generated": g[k], "simulated": s[k], "better": bool(better)}
    out = {"half": half, "tag": tag, "overrides": overrides, "R_win": wins, "n_metrics": len(rows),
           "gen_seconds_per_image": round(gen_s, 3), "metrics": rows}
    dest = OUT / "tier0"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{tag}_{half}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="A")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="default")
    a = ap.parse_args()
    ov = {k: float(v) for k, v in (x.split("=") for x in a.set)}
    o = run(a.half, ov, a.tag)
    for k, v in o["metrics"].items():
        print(f"  {k:32s} gen {v['generated']:10.4f}  sim {v['simulated']:10.4f}  {'WIN' if v['better'] else '-'}")
    print(f"R_win {o['R_win']}/{o['n_metrics']}  half {o['half']}  {o['gen_seconds_per_image']} s/img  {o['overrides']}")
