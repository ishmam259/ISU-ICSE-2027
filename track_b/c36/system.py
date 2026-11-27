"""IUT_event_horizon Track B C33 submission: `create_system(device)` for official evaluation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from iut_system import IUTSystem  # noqa: E402

WEIGHTS = HERE / "weights"
CLASSIFIERS = [WEIGHTS / f"trackb_{r}_512_s{s}_ft30_fp16.pt" for r in ("b17", "b18") for s in (0, 1, 2)]
SUITCASE_POSE = [WEIGHTS / f"trackb_suitpose_s{s}_ft30_fp16.pt" for s in (0, 1, 2)]
PACKED = Path(os.environ.get("IUT_PACKED_DIR", "/opt/iut"))
PHONE = [WEIGHTS / f"trackb_phone_siglip2_s{s}_int8.pt" for s in (0, 1, 2)]


def create_system(device: str) -> IUTSystem:
    return IUTSystem(CLASSIFIERS, WEIGHTS / "b1_space.json", device, use_vlm=True,
                     garage_gate=WEIGHTS / "garage_gate.json", suitcase_pose=SUITCASE_POSE,
                     phone=PHONE, phone_config=WEIGHTS / "siglip2_vision_config.json",
                     real_gate=WEIGHTS / "real_gate.json", real_vlm=True, belt_mix=True,
                     fast=True, warm_up=False, real_gate_b17=WEIGHTS / "real_gate_b17.json",
                     cascade_gate=WEIGHTS / "cascade_gate_b18_s0.json",
                     fast_load=True, fast_inputs=True, graph_nets=True,
                     packed={"main": PACKED / "qwen3vl4b", "real": PACKED / "qwen3vl2b"}, prefetch=True)
