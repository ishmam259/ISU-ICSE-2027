"""Write the official Track A submission folder and check it.

  python Scripts/make_submission.py --translator camera_v1 --team <team_name> [--out submissions] [--limit N]
  python Scripts/make_submission.py --verify-only submissions/<team_name>

Layout (starter kit track_a/README.md):
  submissions/<team>/simulated/<stem>_sim.png     provided renders, copied unchanged
  submissions/<team>/generated/<stem>.png         our output, one per render, same size, RGB
  submissions/<team>/reference/<stem>_real.jpg    provided real photos, copied unchanged
  submissions/<team>/labels/<stem>_label.json     provided labels, copied unchanged
  submissions/<team>/generation_times.json        {"total_seconds": ..., "hardware": ...}
Nothing else goes in the folder (no masks, models or metadata — rule in track_a/README.md).
total_seconds counts load + translate + save of every generated image (the efficiency objective).
"""
import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Raw Dataset Collection" / "V0" / "base"
sys.path.insert(0, str(ROOT / "Scripts"))


def build(translator_name, team, out_root, limit=None):
    from translator import TRANSLATORS
    tr = TRANSLATORS[translator_name]()
    sub = Path(out_root) / team
    if sub.exists():
        shutil.rmtree(sub)
    for n in ("simulated", "generated", "reference", "labels"):
        (sub / n).mkdir(parents=True)
    stems = sorted(p.stem for p in (DATA / "labels").glob("*.json"))[:limit]
    for s in stems:
        shutil.copy(DATA / "images" / f"{s}_sim.png", sub / "simulated" / f"{s}_sim.png")
        shutil.copy(DATA / "labels" / f"{s}.json", sub / "labels" / f"{s}_label.json")
    for p in (DATA / "real").glob("*_real.jpg"):
        if int(p.name[-14:-9]) < 30:  # 00030-00059 are withheld (Lev, 2026-10-22)
            shutil.copy(p, sub / "reference" / p.name)
    t0 = time.perf_counter()
    for i, s in enumerate(stems, 1):
        img = Image.open(DATA / "images" / f"{s}_sim.png").convert("RGB")
        tr.translate(img, {"stem": s}).save(sub / "generated" / f"{s}.png")
        if i % 100 == 0 or i == len(stems):
            el = time.perf_counter() - t0
            print(f"generated {i}/{len(stems)}  {el / i:.3f} s/scene  ETA {el / i * (len(stems) - i):.0f}s", flush=True)
    total = time.perf_counter() - t0
    (sub / "generation_times.json").write_text(json.dumps(
        {"total_seconds": round(total, 3), "hardware": f"{platform.processor() or platform.machine()} (cpu, 1 process)"},
        indent=2))
    return sub


def verify(sub, expect_all=True):
    sub = Path(sub)
    problems = []
    for n in ("simulated", "generated", "reference", "labels"):
        if not (sub / n).is_dir():
            problems.append(f"missing folder {n}/")
    extra = sorted(p.name for p in sub.iterdir() if p.name not in
                   {"simulated", "generated", "reference", "labels", "generation_times.json"})
    if extra:
        problems.append(f"unexpected entries {extra}")
    gt = sub / "generation_times.json"
    if not gt.exists():
        problems.append("missing generation_times.json")
    else:
        d = json.loads(gt.read_text())
        if not isinstance(d.get("total_seconds"), (int, float)) or "hardware" not in d:
            problems.append("generation_times.json needs total_seconds (number) and hardware")
    sims = sorted(p.name[:-8] for p in (sub / "simulated").glob("*_sim.png"))
    gens = sorted(p.stem for p in (sub / "generated").glob("*.png"))
    if expect_all:
        provided = sorted(p.stem for p in (DATA / "labels").glob("*.json"))
        if sims != provided:
            problems.append(f"simulated/ has {len(sims)} renders, expected {len(provided)}")
    if gens != sims:
        problems.append(f"generated vs simulated mismatch: missing {sorted(set(sims) - set(gens))[:5]}, "
                        f"extra {sorted(set(gens) - set(sims))[:5]}")
    for s in gens:
        g = Image.open(sub / "generated" / f"{s}.png")
        r = Image.open(sub / "simulated" / f"{s}_sim.png")
        if g.mode != "RGB" or g.size != r.size:
            problems.append(f"{s}: generated {g.mode} {g.size} vs simulated {r.size}")
            break
    for s in sims:  # provided folders must be unmodified
        if (sub / "simulated" / f"{s}_sim.png").read_bytes() != (DATA / "images" / f"{s}_sim.png").read_bytes():
            problems.append(f"{s}: simulated image differs from the provided file")
            break
    n_ref = len(list((sub / "reference").glob("*.jpg")))
    if n_ref != len([p for p in (DATA / "real").glob("*_real.jpg") if int(p.name[-14:-9]) < 30]):
        problems.append(f"reference/ has {n_ref} photos")
    print(f"verify {sub}: {len(gens)} generated, {n_ref} reference -> {'OK' if not problems else 'PROBLEMS'}")
    for p in problems:
        print("  -", p)
    return not problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--translator", default="camera_v1")
    ap.add_argument("--team", default="team_name_tbd")
    ap.add_argument("--out", default=str(ROOT / "submissions"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--verify-only")
    a = ap.parse_args()
    if a.verify_only:
        sys.exit(0 if verify(a.verify_only) else 1)
    sub = build(a.translator, a.team, a.out, a.limit)
    sys.exit(0 if verify(sub, expect_all=a.limit is None) else 1)
