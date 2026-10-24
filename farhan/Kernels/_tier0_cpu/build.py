"""Build a Kaggle CPU kernel that runs Scripts/tier0_v1.py (validity/fallback + paired-bootstrap KID vs the ref).

  python Kernels/_tier0_cpu/build.py --ref camera_v2 --cands v11_left_soft v11_right_soft --slug isu-v1-1-tier0

CPU kernels have no weekly quota, so Tier-0 never runs on the laptop. Embeds the Scripts the translators need, their
params and the splits; data from isu-challenge-base-v0, masks from isu-masks-v2. Output: tier0_*.json + log.
"""
import argparse
import json
from pathlib import Path

here = Path(__file__).parent
root = here.parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="camera_v2")
ap.add_argument("--cands", nargs="+", required=True)
ap.add_argument("--owner", default="farhantahsinkhan")
ap.add_argument("--slug", required=True)
ap.add_argument("--clip", action="store_true", help="also CLIP diversity on the fixed 60 (V1.2)")
ap.add_argument("--validity", action="store_true", help="also our mask check vs the ref (task 3a)")
ap.add_argument("--datasets", nargs="*", default=[], help="extra Kaggle datasets, e.g. Ishmam's v3c images")
a = ap.parse_args()
files = {f"Scripts/{n}": (root / "Scripts" / n).read_text(encoding="utf-8")
         for n in ("camera_model.py", "translator.py", "targeted.py", "validity_check.py", "relight.py", "tier0_v1.py", "allowed_scenes.py")}
for p in list((root / "Processed Dataset").glob("camera_v*/params.json")) + [
        root / "Processed Dataset" / "validity_v1" / "thresholds.json",
        root / "Processed Dataset" / "splits_v1" / "paired_halves.json"]:
    files[str(p.relative_to(root)).replace("\\", "/")] = p.read_text()
run = f'''"""Tier-0 on Kaggle CPU (built by Kernels/_tier0_cpu/build.py). Live log per candidate."""
import os, subprocess, sys, time
from pathlib import Path
FILES = {files!r}
REF, CANDS, CLIP, VAL = {a.ref!r}, {a.cands!r}, {a.clip!r}, {a.validity!r}
T = Path("/tmp/isu"); W = Path("/kaggle/working")
for rel, txt in FILES.items():
    (T / rel).parent.mkdir(parents=True, exist_ok=True); (T / rel).write_text(txt, encoding="utf-8")
data = next(Path("/kaggle/input").rglob("scene_manifest.json")).parent
masks = next(Path("/kaggle/input").rglob("sample_00000_mask.png")).parent
env = dict(os.environ, ISU_DATA=str(data), ISU_MASKS=str(masks), ISU_TIER0_OUT=str(W / "tier0"), PYTHONUNBUFFERED="1")
print("data", data, "masks", masks, flush=True)
subprocess.run('pip install -q torchmetrics torch-fidelity "transformers>=4.57,<5"', shell=True)
t0 = time.time()
for i, c in enumerate(CANDS, 1):
    print(f"[{{time.time()-t0:7.0f}}s] candidate {{i}}/{{len(CANDS)}} {{c}}", flush=True)
    subprocess.run([sys.executable, str(T / "Scripts" / "tier0_v1.py"), "--ref", REF, "--cands", c] + (["--clip"] if CLIP else []) + (["--validity"] if VAL else []), env=env, check=False)
import json
for f in sorted((W / "tier0").glob("*.json")):
    for k, v in json.loads(f.read_text())["cands"].items():
        print("FALLBACKS", k, v["fallbacks"], flush=True)
print(f"ALL DONE {{time.time()-t0:.0f}}s", flush=True)
'''
push = here.parent / f"_push_{a.slug}"
push.mkdir(exist_ok=True)
(push / "run.py").write_text(run, encoding="utf-8")
meta = {"id": f"{a.owner}/{a.slug}", "title": a.slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
        "dataset_sources": ["farhantahsinkhan/isu-challenge-base-v0", "farhantahsinkhan/isu-masks-v2"] + a.datasets,
        "competition_sources": [], "kernel_sources": [], "model_sources": []}
(push / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("built", push, meta["id"])
