"""IUT_event_horizon Track B submission: `create_system(device)` for the official evaluation.

The system is `iut_system.IUTSystem` (copied next to this file by build_folder.py): a ConvNeXt-T multi-head classifier,
plus InternVL3-2B for driver phone, Qwen3-VL-4B for driver emotion and three belt-only ConvNeXt-Ts on a driver-torso crop
for driver_safety_belt, on real photos and garage renders. Files next to this one: iut_system.py, weights/
(trackb_b16_ft30_fp16.pt, b1_space.json, garage_gate.json, belt_crop_s{0,1,2}_fp16.pt). Both VLMs are downloaded
into the image by the Dockerfile; nothing is downloaded at run time.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from iut_system import IUTSystem  # noqa: E402

WEIGHTS = HERE / "weights"


def create_system(device: str) -> IUTSystem:
    return IUTSystem(WEIGHTS / "trackb_b16_ft30_fp16.pt", WEIGHTS / "b1_space.json", device, use_vlm=True,
                     garage_gate=WEIGHTS / "garage_gate.json",
                     belt_weights=[WEIGHTS / f"belt_crop_s{s}_fp16.pt" for s in range(3)])
