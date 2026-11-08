"""IUT_event_horizon Track B submission: `create_system(device)` for the official evaluation.

The system is `iut_system.IUTSystem` (copied next to this file by build_folder.py): three ConvNeXt-T multi-head
classifiers (b17, seeds 0-2, probabilities averaged), plus InternVL3-2B for driver gender and Qwen3-VL-4B for driver
phone and emotion on real photos and garage renders. Files next to this one: iut_system.py, weights/
(trackb_b17_512_s0/s1/s2_ft30_fp16.pt, b1_space.json, garage_gate.json). Both VLMs are downloaded into the image by the
Dockerfile; nothing is downloaded at run time.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from iut_system import IUTSystem  # noqa: E402

WEIGHTS = HERE / "weights"
CLASSIFIERS = [WEIGHTS / f"trackb_b17_512_s{s}_ft30_fp16.pt" for s in (0, 1, 2)]  # gate order: s0, s1, s2


def create_system(device: str) -> IUTSystem:
    return IUTSystem(CLASSIFIERS, WEIGHTS / "b1_space.json", device, use_vlm=True,
                     garage_gate=WEIGHTS / "garage_gate.json")
