"""Build pushable kernels: embed Scripts/camera_model.py + Processed Dataset/camera_v1/params.json.

  python Kernels/V0.4_camera-match/build.py short|full [owner]
"""
import json
import sys
from pathlib import Path

here = Path(__file__).parent
root = here.parents[1]
mode = sys.argv[1]
owner = sys.argv[2] if len(sys.argv) > 2 else "nasreenakhter229"
t = (here / "run.py").read_text(encoding="utf-8")
t = t.replace('MODE = "short"  # set by build.py', f'MODE = "{mode}"')
t = t.replace('CAMERA_SRC = ""  # filled by build.py',
              f"CAMERA_SRC = {(root / 'Scripts' / 'camera_model.py').read_text(encoding='utf-8')!r}")
t = t.replace("PARAMS = {}  # filled by build.py",
              f"PARAMS = {(root / 'Processed Dataset' / 'camera_v1' / 'params.json').read_text()}")
push = here / f"push_{mode}"
push.mkdir(exist_ok=True)
(push / "run.py").write_text(t, encoding="utf-8")
slug = f"isu-v0-4-camera-{mode}"
sources = [f"{owner}/isu-v0-2d-failure-cache"] + ([f"{owner}/isu-v0-4-camera-short"] if mode == "full" else [])
meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["farhantahsinkhan/isu-challenge-base-v0"], "competition_sources": [],
        "kernel_sources": sources, "model_sources": []}
(push / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("built", push, meta["id"], "sources", sources)
