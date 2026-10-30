"""E1.13c: official SAM agreement (facebook/sam-vit-base, starter-kit evaluate_validity) on scenes 0-29 against the
scene_v4 renders, for e110 v4 and F1 seed1; references: old render vs new render, old-render e110 vs old render."""
import json, shutil, sys
from pathlib import Path
import numpy as np
util = next(Path("/kaggle/input").rglob("image_metrics_utils.py"))
sys.path.insert(0, str(util.parent))
from image_metrics_utils import TransformersSamSegmenter, evaluate_validity
R = util.parent
def d(n): return next(p for p in Path("/kaggle/input").rglob(n) if p.is_dir())
sets = {"v3e_t015_e110_v4": ("v4", "new"), "f1cand_seed1": ("seed1", "new"),
        "render_old_vs_new": ("old", "new"), "v3e_t015_e110_old": ("e110", "old")}
seg = TransformersSamSegmenter("facebook/sam-vit-base")
W = Path("/kaggle/working"); out = {}
for name, (g, s) in sets.items():
    t = Path("/tmp") / name; (t / "sim").mkdir(parents=True, exist_ok=True); (t / "gen").mkdir(exist_ok=True)
    for i in range(30):
        st = f"sample_{i:05d}"
        shutil.copy(d(s) / f"{st}_sim.png", t / "sim" / f"{st}_sim.png")
        src = d(g) / (f"{st}_sim.png" if g in ("old", "new") else f"{st}.png")
        shutil.copy(src, t / "gen" / f"{st}.png")
    r = evaluate_validity(t / "sim", t / "gen", seg, t / "cache")
    out[name] = r
    (W / "sam_newrender.json").write_text(json.dumps(out, indent=1, default=str))
    print("RESULT", name, str(r.get("summary", ""))[:300] if isinstance(r, dict) else r, flush=True)
