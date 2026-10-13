"""Reproducibility hash test (PLAN V1 entry condition 6): generate a fixed set of scenes and hash the files.

  python Scripts/repro_check.py make  --translator camera_v2 --out hashes_local.json   # writes sha256 per stem
  python Scripts/repro_check.py compare hashes_local.json hashes_kaggle.json            # exit 1 if any differ
The eval template runs `make` on Kaggle inside the pinned environment (reports/repro_<translator>.json).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
# 20 fixed scenes: 10 scored (5 per half) + 10 synthetic, incl. baby seats, suitcases, passengers, exposures 0/1.1/2
STEMS = ["sample_00000", "sample_00001", "sample_00003", "sample_00009", "sample_00021", "sample_00031", "sample_00036",
         "sample_00040", "sample_00047", "sample_00058", "sample_00060", "sample_00065", "sample_00072", "sample_00078",
         "sample_00084", "sample_00148", "sample_00353", "sample_00600", "sample_00860", "sample_01034"]


def versions():
    import numpy
    import PIL
    return {"pillow": PIL.__version__, "numpy": numpy.__version__, "python": sys.version.split()[0]}


def make(translator, data, stems=STEMS):
    from PIL import Image
    from translator import TRANSLATORS
    tr = TRANSLATORS[translator]()
    out = {}
    for s in stems:
        img = tr.translate(Image.open(Path(data) / "images" / f"{s}_sim.png").convert("RGB"), {"stem": s})
        # hash the decoded pixels, not the PNG bytes: zlib builds differ between Windows and Linux (same pixels,
        # different compressed bytes; found 2026-10-13)
        import numpy as np
        a = np.ascontiguousarray(np.asarray(img.convert("RGB")))
        out[s] = hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()
    return {"translator": translator, "versions": versions(), "hashes": out}


def compare(a, b):
    ha, hb = a["hashes"], b["hashes"]
    diff = [s for s in ha if s in hb and ha[s] != hb[s]]
    print(f"{a['translator']}: {len(ha) - len(diff)}/{len(ha)} identical; versions {a['versions']} vs {b['versions']}")
    if diff:
        print("  differ:", diff)
    return not diff


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "compare"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--translator", default="camera_v2")
    ap.add_argument("--data", default=str(ROOT / "Raw Dataset Collection" / "V0" / "base"))
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "make":
        r = make(a.translator, a.data)
        Path(a.out or f"repro_{a.translator}.json").write_text(json.dumps(r, indent=1))
        print("wrote", len(r["hashes"]), "hashes", r["versions"])
    else:
        ok = compare(json.loads(Path(a.files[0]).read_text()), json.loads(Path(a.files[1]).read_text()))
        sys.exit(0 if ok else 1)
