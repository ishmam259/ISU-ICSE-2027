"""IUT_event_horizon Track B submission: `create_system(device)` for the official evaluation.

The system is `iut_system.IUTSystem` (copied next to this file by build_folder.py): six ConvNeXt-T multi-head
classifiers (b17 and b18, seeds 0-2 each, probabilities averaged), plus Qwen3-VL-4B for driver gender, phone, emotion
and seat belt (the belt on a close-up of the shoulder-to-buckle band) on real photos and garage renders (the garage
gate reads the b17 three; on real photos Qwen3-VL-2B answers gender and emotion instead,
and its belt margin is mixed with the 4B's when the 4B is unsure), and three suitcase-pose
specialists on the rear-seat crop for those images too. Files next
to this one: iut_system.py, weights/ (trackb_b17_512_s0/s1/s2_ft30_fp16.pt, trackb_b18_512_s0/s1/s2_ft30_fp16.pt,
trackb_suitpose_s0/s1/s2_ft30_fp16.pt, trackb_phone_siglip2_s0/s1/s2_int8.pt, siglip2_vision_config.json,
b1_space.json, garage_gate.json, real_gate.json, real_gate_b17.json). The VLMs
are downloaded into the image by the Dockerfile and repacked there by pack_vlm.py (C18: chunks, the vocabulary
cut to the token ids of our fixed questions in vocab_cut.json, exact 12-bit storage; iut_loader.py reads the chunks
still in the page cache first). Every weight is bit-identical to the downloaded model; nothing is downloaded at run
time.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from iut_system import IUTSystem  # noqa: E402

WEIGHTS = HERE / "weights"
# the garage gate reads the first three (b17 s0, s1, s2, in this order)
CLASSIFIERS = [WEIGHTS / f"trackb_{r}_512_s{s}_ft30_fp16.pt" for r in ("b17", "b18") for s in (0, 1, 2)]
SUITCASE_POSE = [WEIGHTS / f"trackb_suitpose_s{s}_ft30_fp16.pt" for s in (0, 1, 2)]
# C18: the VLMs repacked by pack_vlm.py while the image is built (Dockerfile)
PACKED = Path("/opt/iut")
PHONE = [WEIGHTS / f"trackb_phone_siglip2_s{s}_int8.pt" for s in (0, 1, 2)]


def create_system(device: str) -> IUTSystem:
    return IUTSystem(CLASSIFIERS, WEIGHTS / "b1_space.json", device, use_vlm=True,
                     garage_gate=WEIGHTS / "garage_gate.json", suitcase_pose=SUITCASE_POSE,
                     phone=PHONE, phone_config=WEIGHTS / "siglip2_vision_config.json",
                     real_gate=WEIGHTS / "real_gate.json", real_vlm=True, belt_mix=True,
                     fast=True, warm_up=True, real_gate_b17=WEIGHTS / "real_gate_b17.json",
                     fast_load=True, fast_inputs=True, graph_nets=True,
                     packed={"main": PACKED / "qwen3vl4b", "real": PACKED / "qwen3vl2b"}, prefetch=True)
