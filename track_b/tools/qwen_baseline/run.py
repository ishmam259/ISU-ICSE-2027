"""Track B baseline on Kaggle: stock Qwen2.5-VL-3B evaluator on the 60 paired scenes.

Clones the official starter kit, downloads the 60 scenes that have real
counterparts (real/, images/ *_sim.png, labels/) from Hugging Face, and runs
the unmodified track_b_evaluator.py once on real and once on synthetic images.
Reports land in /kaggle/working/report_{real,synthetic}.json.
"""

import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "ISU-Test/isu-challenge-dataset"
N_PAIRED = 60
WORK = Path("/kaggle/working")
KIT = WORK / "starterkit"
DATA = WORK / "data"


def run(cmd, **kwargs):
	print("$", " ".join(map(str, cmd)), flush=True)
	subprocess.run(cmd, check=True, **kwargs)


if not KIT.exists():
	run(["git", "clone", "--depth", "1",
		 "https://github.com/isu-challenge/Starterkit-ICSE-2027", str(KIT)])
run(["git", "-C", str(KIT), "log", "--oneline", "-1"])

# Legacy layout the stock loader understands: images/<stem>.jpg (real) and
# images/<stem>_sim.png (synthetic) next to labels/<stem>.json.
(DATA / "images").mkdir(parents=True, exist_ok=True)
(DATA / "labels").mkdir(parents=True, exist_ok=True)
for i in range(N_PAIRED):
	stem = f"sample_{i:05d}"
	for remote, local in (
		(f"real/{stem}_real.jpg", DATA / "images" / f"{stem}.jpg"),
		(f"images/{stem}_sim.png", DATA / "images" / f"{stem}_sim.png"),
		(f"labels/{stem}.json", DATA / "labels" / f"{stem}.json"),
	):
		if not local.exists():
			shutil.copy(hf_hub_download(REPO, remote, repo_type="dataset"), local)
print(f"Downloaded {N_PAIRED} paired scenes", flush=True)

# The stock evaluator prints every generated token tensor; drop that debug line only.
evaluator = KIT / "track_b" / "track_b_evaluator.py"
source = evaluator.read_text()
evaluator.write_text(source.replace('\tprint("Generated tokens:", generated)\n', ""))

for kind in ("real", "synthetic"):
	run([sys.executable, "track_b_evaluator.py",
		 "--data-dir", str(DATA), "--image-kind", kind,
		 "--team-name", "IUT_event_horizon",
		 "--output", str(WORK / f"report_{kind}.json")],
		cwd=KIT / "track_b")

shutil.rmtree(KIT)
shutil.rmtree(DATA)
