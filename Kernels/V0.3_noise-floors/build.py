"""Build the pushable kernel: embed Scripts/v03_edits.py and the synth50 list into push/run.py."""
import json
from pathlib import Path

here = Path(__file__).parent
root = here.parents[1]
t = (here / "run.py").read_text()
synth = json.loads((root / "Processed Dataset" / "splits_v1" / "synth100.json").read_text())[::2]
src = (root / "Scripts" / "v03_edits.py").read_text()
t = t.replace('SYNTH50 = []        # filled at build time (first 50 of splits_v1/synth100 taken every other)',
              f"SYNTH50 = {json.dumps(synth)}")
t = t.replace('V03_EDITS_SRC = ""  # filled at build time (Scripts/v03_edits.py)', f"V03_EDITS_SRC = {src!r}")
push = here / "push"
push.mkdir(exist_ok=True)
(push / "run.py").write_text(t)
meta = {"id": "farhantahsinkhan/isu-v0-3-noise-floors", "title": "isu-v0-3-noise-floors", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["farhantahsinkhan/isu-challenge-base-v0", "farhantahsinkhan/isu-masks-v1"],
        "competition_sources": [], "kernel_sources": ["farhantahsinkhan/isu-v0-0-identity"], "model_sources": []}
(push / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("built", push, len(synth), "synth scenes")
