"""Check that seg_decode_rt.py gives the same class masks as Farhan's masks_v2 files.

    python track_a/submission/check_decoder.py --data-dir data --masks-v2 <masks_v2 folder> [--every 25]

Scenes 30-59 are skipped (withheld)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_decode_rt as sd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", type=Path, required=True)
ap.add_argument("--masks-v2", type=Path, required=True)
ap.add_argument("--every", type=int, default=25, help="besides 0-29, every n-th synthetic scene (0: none)")
ap.add_argument("--skip-paired", action="store_true", help="leave out scenes 0-29")
a = ap.parse_args()
model = json.loads((sd.OUT / "seg_model.json").read_text())
paired = [] if a.skip_paired else list(range(30))
stems = [f"sample_{i:05d}" for i in paired + (list(range(60, 1060, a.every)) if a.every else [])]
bad = []
for s in stems:
    lab = json.loads((a.data_dir / "labels" / f"{s}.json").read_text())
    seg = np.array(Image.open(a.data_dir / "instance_seg" / f"{s}_instance_seg.png").convert("RGB")).astype(float)
    cls, _ = sd.decode(lab, seg, model)
    ref = np.asarray(Image.open(a.masks_v2 / f"{s}_mask.png"))
    if not np.array_equal(cls, ref):
        bad.append((s, int((cls != ref).sum())))
print(f"{len(stems) - len(bad)}/{len(stems)} scenes identical to masks_v2", bad[:10])
sys.exit(1 if bad else 0)
