"""Build the Kaggle push folder for V1.10 (shirt colour vs belt flips). Run from farhan/:
  python Kernels/V1.10_shirt-colour-belt/build.py
Embeds belt_colour.py, the sim2real modules it imports (from ../track_a/sim2real) and the eval template (for
patch_pins, CachedAnalyzer, seeded_cache, the pinned starter kit)."""
import json
from pathlib import Path

here = Path(__file__).parent
farhan = here.parents[1]
s2r = farhan.parent / "track_a" / "sim2real"
files = {"belt_colour.py": (here / "belt_colour.py").read_text(encoding="utf-8"),
         "tpl/evaltpl.py": (farhan / "Kernels" / "_eval_template" / "run.py").read_text(encoding="utf-8")}
for m in ("__init__.py", "data.py", "segmentation.py", "attacks.py"):
    files[f"pkg/sim2real/{m}"] = (s2r / m).read_text(encoding="utf-8")

RUN = '''"""V1.10 shirt colour vs belt flips (Kaggle 2x T4). Built by Kernels/V1.10_shirt-colour-belt/build.py."""
import os, subprocess, sys
from pathlib import Path
FILES = __FILES__
T = Path("/tmp/isu")
for rel, txt in FILES.items():
    (T / rel).parent.mkdir(parents=True, exist_ok=True); (T / rel).write_text(txt, encoding="utf-8")
sys.path.insert(0, str(T / "tpl"))
import evaltpl as E
E.log("setup: pip install + clone starter kit")
E.sh('pip install -q "transformers>=4.57,<5" accelerate einops')
E.sh(f"git clone -q {E.STARTER_KIT[0]} {E.KIT} && git -C {E.KIT} checkout -q {E.STARTER_KIT[1]}")
data = next(Path("/kaggle/input").rglob("scene_manifest.json")).parent
masks = next(Path("/kaggle/input").rglob("sample_00000_mask.png")).parent
E.log(f"data {data} masks {masks} caches {[str(p) for p in Path('/kaggle/input').rglob('*_cache.json')]}")
env = dict(os.environ, ISU_DATA=str(data), ISU_MASKS=str(masks), ISU_SIM2REAL=str(T / "pkg"), ISU_KIT=str(E.KIT),
           ISU_TPL=str(T / "tpl"), ISU_OUT="/kaggle/working/belt_colour", PYTHONUNBUFFERED="1")
sys.exit(subprocess.run([sys.executable, str(T / "belt_colour.py")], env=env).returncode)
'''
push = here / "push"
push.mkdir(exist_ok=True)
(push / "run.py").write_text(RUN.replace("__FILES__", json.dumps(files)), encoding="utf-8")
(push / "kernel-metadata.json").write_text(json.dumps({
    "id": "farhantahsinkhan/isu-v110-shirt-colour-belt", "title": "isu-v110-shirt-colour-belt", "code_file": "run.py",
    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["farhantahsinkhan/isu-challenge-base-v0", "farhantahsinkhan/isu-masks-v2",
                        "farhantahsinkhan/isu-answer-cache"],
    "competition_sources": [], "kernel_sources": ["nasreenakhter229/isu-v0-2d-failure-cache"],
    "model_sources": []}, indent=1))
print("built", push)
