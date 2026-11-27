"""IUT_event_horizon Track B system: multi-head ConvNeXt-T classifiers plus Qwen3-VL-4B for four driver questions.

- Classifier (`TrackBNet`): ImageNet ConvNeXt-T backbone, one linear head per feature (the label space in
  `b1_space.json`), input 512x288 RGB. Trained on the 4,000 extended synthetic scenes (renders and their v3e
  sim2real translations) and fine-tuned with the real photos 0-29 (30-59 are evaluation data, never used).
  Six of them with their softmax probabilities averaged: b17 seeds 0-2 and b18 seeds 0-2 (b18 = the b17 recipe with
  random shifts of up to 4% and zooms of up to 5% of the training images). On renders 60-1029 shifted or zoomed by
  1-5% the b17 three make 21-242 errors per condition (of 20,090 answers), the six 1-16; clean, both 0. On real 0-29
  with scene folds (6 x 5 photos held out) the six make 2 errors on the classifier's features, the b17 recipe's three
  2 when retrained (2026-11-08; 1 in the run that produced the b17 weights), one alone 2-4.
- VLM: Qwen3-VL-4B answers driver_gender, driver_phone, driver_emotion and driver_safety_belt on real photos (any
  image that isn't the 960x540 render size) and on garage renders (`garage_gate.json`, a logistic regression on the
  b17 three's pooled features, concatenated), each from one short question and the first answer token's logits (first
  answer word minus second, against a threshold inside the gap seen on real photos 0-29). The belt question is asked
  on a close-up of the band between the driver's shoulder anchor and the buckle (fixed camera, so a fixed ellipse in
  image fractions, as the anchor ellipse of Hu et al., arXiv 2203.00810), where a dark belt on a dark shirt shows. The
  classifiers answer everything else, and everything on the other renders. (Until 2026-11-08 InternVL3-2B answered
  driver_gender: same answers on 0-29, half the margin.)
- Suitcase pose specialists (`CropNet`, since C7): three ConvNeXt-T with one 2-class head (FLAT / UPWARDS), on the
  rear-seat crop (0.15-0.62 x 0-0.55 of the image) at 256x176, trained on the extended scenes with a suitcase pose and
  fine-tuned with real photos 0-29; their averaged answer replaces the classifiers' suitcase_pose on real photos and
  garage renders (the VLM path). Real 0-29 with scene folds: all 15 suitcases right, each p < 0.001 or > 0.999 (the six
  classifiers: right, but 16 at 0.40 and 01 at 0.31); garage renders 0-29 and renders 60-1029 (484 poses): 0 errors.
- Phone specialists (`PhoneNet`, since C8): three SigLIP2-so400m-patch16-512 vision towers (seeds 0-2), fully
  fine-tuned with a phone and an emotion head on renders 0-29 and 60-1029 plus real photos 0-29, input the whole image
  at 512x512. Their averaged P(phone) > 0.7 answers driver_phone on real photos only (Qwen's phone question is then not
  asked; garage renders keep Qwen's answer). Real 0-29 with scene folds (5 x 6 photos held out, their renders too): 0
  errors, phone-YES >= 0.908, phone-NO <= 0.53; Qwen gets 01 wrong (phone held low, out of view). Weights are stored
  int8 per output channel for the large matrices (max |dP| 0.0004 against fp16, no answer changed).
  Since C9 their emotion head also answers on real photos: HAPPY when Qwen says HAPPY or the averaged P(happy) > 0.4.
  The two miss different smiles (real 0-29 scene folds: head 03, 07; Qwen 04, face turned down); together all 30 right.
- Every answer is restricted to the answer options in the evaluator's prompt (`set_prompt`); features the prompt
  doesn't ask about are not returned.

Weights are not in git: `trackb_b17_512_s{0,1,2}_ft30_fp16.pt`, `trackb_b18_512_s{0,1,2}_ft30_fp16.pt`,
`b1_space.json`, `garage_gate.json`, `trackb_suitpose_s{0,1,2}_ft30_fp16.pt`, `trackb_phone_siglip2_s{0,1,2}_int8.pt`
and `siglip2_vision_config.json` (see README.md, "Our system").

Usage:
    python run_iut.py --data-dir ../data --weights trackb_b17_512_s0_ft30_fp16.pt trackb_b17_512_s1_ft30_fp16.pt \
        trackb_b17_512_s2_ft30_fp16.pt trackb_b18_512_s0_ft30_fp16.pt trackb_b18_512_s1_ft30_fp16.pt \
        trackb_b18_512_s2_ft30_fp16.pt --space b1_space.json --garage-gate garage_gate.json --image-kind real
(the garage gate's classifiers first).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, SiglipVisionConfig, SiglipVisionModel

from evaluator_cli import ISUSystem
from track_b_evaluator import normalize

from iut_loader import CutEmbedding, build_packed_vlm, fill_packed, resident_fraction

INPUT_SIZE = (512, 288)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VLM_NAME = "Qwen/Qwen3-VL-4B-Instruct"
VLM_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
# feature: (question, (first answer word, second), threshold): the first word when logit(first) - logit(second) at the
# first answer token is above the threshold, inside the gap between the two answers' margins on real photos 0-29
# (transformers 4.57.6, the evaluation image's version, 2026-11-08):
# gender males >= +10.75, females <= -14.4 (garage renders +18.25 / -10.5): 0.
# phone in view >= +3.9, held low and half hidden -7.25 / -8.75 (real 02, 24), no phone <= -17.0 (real 01, phone below
# the frame, -20.9, unobservable): -13.
# emotion smiling >= +3.75, not smiling <= -12.4 (real 04, face turned down, -15.75, unobservable): 0. The gap middle
# (-4) gives the same answers on 0-29 but was rejected on 2026-11-08: on the outdoor renders 60-1029 (answered by the
# classifiers; the VLM would see them only at another size) rendered not-smiling faces reach +4.0, errors 11 at -4,
# 6 at 0, 3 at +2 (too close to the real smiling minimum).
# On those renders, gender errors are 4/970 at 0, phone 1/970 at -13.
QUESTIONS = {
    "driver_gender": ("Is the driver (the person behind the steering wheel) male or female? Answer with one word: MALE or "
                      "FEMALE.", ("MALE", "FEMALE"), 0.0),
    "driver_phone": ("Is the driver (the person behind the steering wheel) holding or using a mobile phone? Answer with one "
                     "word: YES or NO.", ("YES", "NO"), -13.0),
    "driver_emotion": ("Is the driver (the person behind the steering wheel) smiling? Answer with one word: HAPPY if smiling, "
                       "SERIOUS if not.", ("HAPPY", "SERIOUS"), 0.0),
}
# driver_safety_belt, on the belt-band close-up (2026-11-08, transformers 4.57.6): belted >= +4.75, not belted <= +3.0
# (real 08) on real photos 0-29, belted >= +5.75, not belted <= +0.75 on garage renders 0-29: +4. On the full image the
# real-photo gap was +0.25; on real 0-29 with scene folds the six classifiers get real 11 and 20 (black shirts) wrong,
# the close-up none.
BELT_THRESHOLD = 4.0
QUESTIONS["driver_safety_belt"] = (
    "This is a close-up of a car driver's chest. Is the person wearing a seat belt across the chest? A dark belt on a dark "
    "shirt can be hard to see. Answer with one word: YES or NO.", ("YES", "NO"), BELT_THRESHOLD)
# The belt band: an ellipse whose long axis joins the shoulder anchor and the buckle (fractions of width and height),
# minor axis a fraction of the width. Its bounding box is cropped and scaled to 1024 pixels on the long side.
BELT_ANCHOR, BELT_BUCKLE, BELT_MINOR, BELT_SIDE = (0.83, 0.36), (0.47, 0.85), 0.16, 1024


def belt_band(image: Image.Image) -> Image.Image:
    w, h = image.size
    ax, ay, bx, by = BELT_ANCHOR[0] * w, BELT_ANCHOR[1] * h, BELT_BUCKLE[0] * w, BELT_BUCKLE[1] * h
    cx, cy, t = (ax + bx) / 2, (ay + by) / 2, math.atan2(by - ay, bx - ax)
    a, b = math.hypot(bx - ax, by - ay) / 2, BELT_MINOR * w / 2
    u = [2 * math.pi * k / 72 for k in range(72)]
    xs = [cx + a * math.cos(v) * math.cos(t) - b * math.sin(v) * math.sin(t) for v in u]
    ys = [cy + a * math.cos(v) * math.sin(t) + b * math.sin(v) * math.cos(t) for v in u]
    c = image.crop((int(max(0, min(xs))), int(max(0, min(ys))), int(min(w, max(xs))), int(min(h, max(ys)))))
    s = BELT_SIDE / max(c.size)
    return c.resize((round(c.width * s), round(c.height * s)), Image.Resampling.BICUBIC)


VIEWS = {"driver_safety_belt": belt_band}  # feature: what the VLM sees instead of the full image
# Suitcase pose specialists: crop box (fractions of width, height) and input size, as trained (s77, 2026-11-08).
SUIT_BOX, SUIT_SIZE, SUIT_CLASSES = (0.15, 0.0, 0.62, 0.55), (256, 176), ("FLAT", "UPWARDS")
RENDER_SIZE = (960, 540)  # the dataset's renders; the organisers' real photos are 1920x1080
STRIP_SIZES = {(960, 540), (1920, 1080)}  # C24: sizes whose strip resize is bit-identical to one call
RESIZE_STRIPS = 3
# Phone specialists (C8): SigLIP2-so400m-512 vision tower, fine-tuned whole with phone + emotion heads on renders 0-29 and
# 60-1029 plus real 0-29. Input: the image at 960x540 (bilinear), then 512x512 (bicubic), scaled to [-1, 1]. On real
# 0-29 with scene folds (6 x 5 photos held out, the held-out scenes' renders left out too), five seeds averaged: phone
# right on all 30 for any threshold in 0.5-0.7 (phone >= 0.945, no phone <= 0.449, real 01 with the phone below the frame
# 0.999); Qwen gets 01 wrong.
PHONE_THRESHOLD = 0.7  # inside the 3-seed held-out gap (phone >= 0.908, no phone <= 0.53)
# Their emotion head (C9) overrides Qwen's SERIOUS with HAPPY on real photos when the averaged P(happy) is above
# EMOTION_HAPPY_THRESHOLD. The two err on different photos: on real 0-29 with scene folds (seeds 0-2 averaged) the head
# alone gets 03 (0.119) and 07 (0.281) wrong, which Qwen answers HAPPY (>= +3.75); Qwen gets 04 (face turned down,
# -15.75) wrong, where the head says 0.687. Not-smiling drivers reach at most 0.116 (18). Qwen HAPPY or head > 0.4:
# all 30 right (any threshold in 0.12-0.68).
EMOTION_HAPPY_THRESHOLD = 0.4
# C12: on real photos Qwen3-VL-2B answers driver_gender and driver_emotion (one shared pass over the full image) with
# its own thresholds; Qwen3-VL-4B keeps the belt close-up and the garage renders. 2B margins on real 0-29 clean
# (transformers 4.57.6): gender males >= +8.75, females <= -5.75: +1.5; emotion smiling >= +3.75 (04 left out: face
# turned down, -5.5, answered by the towers' head), not smiling <= -4.5: -0.375. Real 0-29 under 12 image changes plus
# the 72 recoloured real photos, thresholds fit on the other scene folds: 2B gender 0 errors (4B 6), emotion 7 (4B 8;
# both before the towers' head), belt 6 with a clean 24 (4B 12, none clean): so the belt stays on 4B.
REAL_VLM_NAME = "Qwen/Qwen3-VL-2B-Instruct"
REAL_VLM_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
# The 2B sees real photos scaled to REAL_VLM_WIDTH (bicubic; 1920x1080 -> 1280x720, ~2.3x fewer image tokens): on real
# 0-29 its margins at 1280x720 are gender males >= +9.9, females <= -5.5, emotion smiling >= +2.0 (04 out), not smiling
# <= -4.0, so the emotion threshold is the middle of that gap (-1.0). 960 wide was rejected: 2B emotion wrong on 00,
# 03, 15 (only the towers' head would answer them). Smaller belt close-ups (768, 640, 512) add belt errors: kept at 1024.
REAL_VLM_WIDTH = 1280
# C14: the b18 three are skipped on a render-size image when the b17 three alone are sure: garage gate off, the
# b17-only real gate under its threshold, and every scorable head's b17 mean top probability >= B18_SKIP_TAU (s120: on
# renders 60-1029 under clean + 13 image changes, 0.995 adds no error over the six; b18 still runs on 41.5% of clean
# renders). Anything else runs all six exactly as before (same answers, bit for bit).
# C27 (2026-11-26, s301): 0.995 -> 0.98. On renders 60-1029 clean and under 5 changes (JPEG 70, brightness 0.8 / 1.2,
# blur 1, noise 5), no scored answer differs from running all six at any threshold down to 0.8; at 0.98 b18 still runs
# on 7% of renders (41.5% at 0.995), 9.5 -> 7.6 ms per render on 4 cores. Real photos and garage renders always run six.
B18_SKIP_TAU = 0.98
# C28 (2026-11-26): speed switches, each checked against C27's answers (see README, C28).
TRIO_GRAPHS = True  # the b17 three (and the b18 three) with input scaling, per-head softmax and sums in one CUDA graph
BATCH_SUFFIX = True  # a group's question suffixes in one VLM pass on the shared prefix (block-diagonal mask)
SUIT_SKIP_P = 0.05  # no suitcase-pose specialists when the classifiers' P(suitcase YES) is below this (pose unscored)
# An image of another size than the renders' takes the real-photo path only if the real gate's probability is at least
# GATE_ROUTE (None: every such image does, as in C27). s310: real 0-29 >= 0.992 under 5 image changes, renders <= 0.019
# (60-1029 every 5th upscaled to 1920x1080 / 1280x720: 0 errors of 8,072 answers, C27 31 on the VLM path).
GATE_ROUTE = 0.3
# C30 (2026-11-26): (B1) the warm-up's 1920x1080 noise image scores P(real) 0.028 < GATE_ROUTE, so C28's warm-up never
# ran the real-photo path (2B VLM, phone towers): the first real photo paid their start-up; now GATE_ROUTE is off
# during the warm-up. (B2) a question group in ONE VLM pass: [shared prefix | suffix 1 | suffix 2 ...] with a block
# mask (prefix causal, each suffix sees the prefix and its own earlier tokens), no KV cache, so the weights are read
# once instead of twice. (B4) the phone towers stop after two when the third cannot change either decision
# (3 * PHONE_THRESHOLD and 3 * EMOTION_HAPPY_THRESHOLD on the sums).
WARM_REAL_PATH = False
TREE_PASS = True
PHONE_BOUND = True
# C31 (2026-11-26): ties are broken by the WHOLE run's s/scene (start-up included), so start-up work must pay for
# itself within one run. Switches to time each piece: the suitcase-pose and phone-tower CUDA graphs (same answers
# eager) and the warm-up.
# C32c: garage renders skip the VLM; the classifiers answer and the phone towers give driver_phone (C32b: the
# classifiers alone missed driver_phone on 14 of 30 garage renders, nothing else).
GARAGE_PHONE_ONLY = True
SUIT_GRAPHS = True
PHONE_GRAPHS = True
WARM_UP = True
# C33 (2026-11-27), exact: (1) the phone-tower stop is checked after every tower but the last, with the towers still to
# come each allowed any P in [0, 1]; on garage renders (GARAGE_PHONE_ONLY) P(happy) is thrown away, so there only
# P(phone) must be settled (after one tower a sum below 3 * 0.7 - 2 = 0.1 already fixes NO). A phone=YES answer can
# never be settled early (2 towers sum to at most 2.0 < 2.1). (2) The warm-up skips the 4B render-size pass, which no
# timed call takes when garage renders skip the VLM.
PHONE_BOUND_ANY = True
WARM_SKIP_RENDER_VLM = True
# C34 (2026-11-27): no 4B. After C32c the 4B answers only the real-photo belt (garage renders skip the VLM, the phone
# towers answer phone, the 2B gender and emotion), so the 2B takes the belt too, alone, with BELT_THRESHOLD_2B on its
# margin (belt_mix off); start-up reads 5.85 GB less. The 2B is loaded once and serves both backends.
NO_MAIN_VLM = True
BELT_THRESHOLD_2B = 0.1875  # middle of the clean gap on real 0-29 (not belted <= -0.38, belted >= +0.75); 3 errors in 420 changed photos (C28 mix: 5)


def _parent(k: str) -> str | None:
    """The presence head a head's label depends on (its label is null when that presence is NO)."""
    if k.startswith("passenger_rear_left_"):
        return "passenger_rear_seat_left"
    if k.startswith("passenger_rear_right_"):
        return "passenger_rear_seat_right"
    if k.startswith("passenger_codriver_") or k == "codriver_safety_belt":
        return "passenger_codriver"
    if k in ("suitcase_color", "suitcase_location", "suitcase_pose"):
        return "suitcase"
    if k in ("baby_seat_orientation", "baby"):
        return "baby_seat"
    if k == "phone_codriver_seat_color":
        return "phone_codriver_seat"
    return None


REAL_VLM_FEATURES = {"driver_gender": 1.5, "driver_emotion": -1.0}  # feature: threshold on the 2B margin
# C13 (belt_mix): on real photos the belt margin is 0.7 x the 4B margin + 0.6 x the 2B margin on the same close-up,
# threshold 2.75, the middle of the gap on real 0-29 clean (belted >= +3.78 (24), not belted <= +1.73 (08)). With the
# mix weight and threshold chosen on held-out scene folds, real 0-29 under 12 image changes plus 72 recoloured photos:
# 8 belt errors vs 12 for 4B alone, none on clean photos; with this threshold 2 vs 13.
BELT_MIX = (0.7, 0.6, 2.75)
# The 2B is asked only when the 4B margin is within BELT_MIX_WINDOW of its threshold (4.0): on real 0-29 clean that is 14
# of 30 photos; the 4B's wrong answers under the 12 changes were all within 2.5 of it (belted >= +1.5, not belted
# <= +5.75), and the errors are the same as asking the 2B always (s112 margins).
BELT_MIX_WINDOW = 4.0


def _np(p) -> np.ndarray:
    """A probability vector as numpy (CPU or GPU tensor, or array)."""
    return p.detach().float().cpu().numpy() if torch.is_tensor(p) else np.asarray(p)


class TrackBNet(nn.Module):
    def __init__(self, space: dict[str, list[str]]):
        super().__init__()
        self.features = torchvision.models.convnext_tiny().features
        self.norm = nn.LayerNorm(768)
        self.heads = nn.ModuleList([nn.Linear(768, len(v)) for v in space.values()])

    def forward(self, x, with_features=False):
        f = self.norm(self.features(x).mean((2, 3)))  # backbone once, shared by every head
        outs = [h(f) for h in self.heads]
        return (outs, f) if with_features else outs


class CropNet(nn.Module):
    """torchvision ConvNeXt-T with a 2-class classifier (the specialists' state dicts use torchvision's key names)."""

    def __init__(self):
        super().__init__()
        self.net = torchvision.models.convnext_tiny()
        self.net.classifier[2] = nn.Linear(768, 2)

    def forward(self, x):
        return self.net(x)


class PhoneNet(nn.Module):
    """SigLIP2 vision tower + a 4-logit head (phone NO/YES, emotion SERIOUS/HAPPY); key names as trained (v.*, h.*)."""

    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.v = SiglipVisionModel(config).vision_model
        self.h = nn.Linear(config.hidden_size, 4)

    def forward(self, x):
        return self.h(self.v(pixel_values=x).pooler_output).view(-1, 2, 2)


GRAPH_WARMUP = 1


class _PhoneGraphs:
    """C21: the phone towers captured as CUDA graphs reading one static fp16 1x3x512x512 input (one warm-up pass each on a
    side stream first). Same kernels on the same input: P(phone), P(happy) bit-identical to eager mode on real 0-29
    and garage renders 0-29 (s215), towers 47.0 -> 40.2 ms on the fast GPU."""

    def __init__(self, nets):
        self.x = torch.zeros(1, 3, 512, 512, device="cuda", dtype=torch.half)
        self.graphs = []
        with torch.inference_mode():
            for net in nets:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    net(self.x)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    y = net(self.x)
                self.graphs.append((g, y))

    def __call__(self, x, phone_only: bool = False):
        self.x.copy_(x)
        out = []
        k = len(self.graphs)
        for i, (g, y) in enumerate(self.graphs):
            g.replay()
            out.append(y.float().softmax(-1)[0, :, 1])
            if PHONE_BOUND and i < k - 1 and (PHONE_BOUND_ANY or i == k - 2) and                     _phone_settled(sum(out).cpu(), k, k - 1 - i, phone_only):
                break  # C30 (B4) / C33: the towers still to come cannot change the decisions used
        return out


def _phone_settled(s, k: int, left: int = 1, phone_only: bool = False) -> bool:
    """Whether `left` more towers (each P in [0, 1]) cannot move the k-tower means of P(phone) and (unless
    phone_only) P(happy) across their thresholds (with a 1e-4 margin for rounding)."""
    def fixed(v, thr):
        return v > k * thr + 1e-4 or v + left < k * thr - 1e-4
    return fixed(float(s[0]), PHONE_THRESHOLD) and (phone_only or fixed(float(s[1]), EMOTION_HAPPY_THRESHOLD))


class _SuitGraphs:
    """C26: the suitcase-pose specialists captured as CUDA graphs (bf16 autocast, as eager) reading one static fp32
    1x3x176x256 input. Same kernels on the same input: P bit-identical to eager on 545 crops (renders 0-29, 60-1029
    every 2nd, real 0-29; s227), nets 6.2 -> 3.2 ms on the fast GPU."""

    def __init__(self, nets, shape):
        self.x = torch.zeros(shape, device="cuda")
        self.graphs = []
        with torch.inference_mode():
            for net in nets:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side), torch.autocast("cuda", dtype=torch.bfloat16):
                    net(self.x)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g), torch.autocast("cuda", dtype=torch.bfloat16):
                    y = net(self.x)
                self.graphs.append((g, y))

    def __call__(self, x):
        self.x.copy_(x)
        for g, y in self.graphs:
            g.replay()
            yield y


class _GraphNet:
    """C17: a classifier captured once as a CUDA graph (static 1x3x512x512 input) and replayed for every image: the
    same network on the same input, without launching its ~200 kernels one by one from the CPU (renders 0.0177 ->
    0.0110 s on 4 cores, s131). Not bit-identical to eager mode (the captured kernels may differ), so its answers were
    checked against the labels on every image we may use (s132/s133)."""

    def __init__(self, net, shape):
        self.net = net
        self.x = torch.zeros(shape, device="cuda")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(GRAPH_WARMUP):  # C19: 1 pass (was 3); the captured graph is bit-identical (s144)
                net(self.x, with_features=True)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.out = net(self.x, with_features=True)

    def __call__(self, x, with_features=False):
        self.x.copy_(x)
        self.graph.replay()
        return self.out if with_features else self.out[0]


class _TrioGraph:
    """C28: three classifiers in one CUDA graph with what _classify does around them: (first trio) uint8 input ->
    /255 -> ImageNet normalisation -> clamp; each net under bf16 autocast; per head the fp32 softmax, summed over the
    nets in list order (the second trio continues the first trio's sums, so the order of the additions is _classify's);
    the pooled features in fp32. Every tensor shared between graphs or read back is a buffer allocated before capture
    (`x`, `xn`, `probs`, `feats`, `flat`), written inside the graph with copy_. `flat` = [features of every net so far,
    summed probabilities of every head], the layout _classify copies to the CPU once."""

    def __init__(self, nets, shape, device, heads, prev=None):
        self.prev = prev
        if prev is None:
            self.x = torch.zeros(shape, device=device, dtype=torch.uint8)
            self.xn = torch.zeros(shape, device=device)
        else:
            self.x, self.xn = prev.x, prev.xn
        k = (len(prev.feats) if prev is not None else 0) + len(nets)
        self.feats = [torch.zeros(768, device=device) for _ in range(k)]
        self.probs = [torch.zeros(1, c, device=device) for c in heads]
        self.flat = torch.zeros(768 * k + sum(heads), device=device)
        # kept on the object: the graph reads them by address, so they must outlive this constructor
        self.mean, self.std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

        def run():
            if prev is None:
                self.xn.copy_(((self.x.float() / 255 - self.mean) / self.std).clamp(-3, 3))
                probs, feats = None, []
            else:
                probs, feats = list(prev.probs), list(prev.feats)
            for net in nets:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outs, f = net(self.xn, with_features=True)
                p = [o.float().softmax(1) for o in outs]
                probs = p if probs is None else [a + b for a, b in zip(probs, p)]
                feats.append(f.float()[0])
            for dst, src in zip(self.probs, probs):
                dst.copy_(src)
            for dst, src in zip(self.feats, feats):
                dst.copy_(src)
            self.flat.copy_(torch.cat([torch.cat(feats), torch.cat([q[0] for q in probs])]))

        with torch.inference_mode():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                run()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                run()


class IUTSystem(ISUSystem):
    def __init__(self, weights: str | Path | list[str | Path], space: str | Path, device: str = "cuda",
                 use_vlm: bool = True, garage_gate: str | Path | None = None,
                 suitcase_pose: list[str | Path] | None = None,
                 phone: list[str | Path] | None = None, phone_config: str | Path | None = None,
                 real_gate: str | Path | None = None, real_vlm: bool = False, belt_mix: bool = False,
                 fast: bool = False, warm_up: bool = False, real_gate_b17: str | Path | None = None,
                 fast_load: bool = False, fast_inputs: bool = False, graph_nets: bool = False,
                 packed: dict[str, str | Path] | None = None, vlm_first: bool | None = None, prefetch: bool = False):
        """`weights`: one classifier state dict, or a list of them (an ensemble: the heads' softmax probabilities are
        averaged). The garage gate reads the pooled features of the first len(coef) / 768 classifiers, concatenated in
        list order (here the b17 three: their gate generalises better to an unseen driver, 54/60 vs 47/60 for b18's)."""
        self.device = device
        self.residency: dict[str, float] = {}  # C18: page-cache fraction of each packed chunk at load
        self._packed = {}
        # C18: files still in the page cache are read before files that must come from disk, so a disk read never
        # evicts a cached file we still need. The VLM chunks are ordered among themselves (fill_packed); the classifier
        # and tower files go first when most of their bytes are cached, otherwise after the VLMs. Only the order of
        # loading changes, never a weight.
        own = [Path(w) for w in (list(weights) if isinstance(weights, (list, tuple)) else [weights])]
        own += [Path(w) for w in (suitcase_pose or []) + (phone or [])]
        sizes = {w: w.stat().st_size for w in own if w.exists()}
        cached_own = (sum(max(resident_fraction(w), 0) * s for w, s in sizes.items()) / max(1, sum(sizes.values())))
        self.classifiers_first = bool(packed and use_vlm) and (cached_own >= 0.5 if vlm_first is None else not vlm_first)
        self._vlm_args = (packed, device, real_vlm, cached_own)
        if packed and use_vlm and not self.classifiers_first:
            self._load_packed()
        # C16: build the nets directly on the GPU, so their random initialisation (thrown away: load_state_dict then
        # overwrites every weight) takes milliseconds instead of ~16 s on 4 CPU cores (s125: the SigLIP2 towers 13.7 s)
        self.fast_load = fast_load and str(device).startswith("cuda")
        self.fast_inputs = fast_inputs  # C16: the image preprocessed once per view, not once per question
        # C20: the VLM inputs (CPU: crop, resize, patches, tokens) are prepared in a worker thread while the GPU runs
        # the classifiers, phone towers and suitcase nets; the same tensors as without it, so the same answers
        self.prefetch = prefetch
        self.suffix_mask = True
        self._pool = self._rpool = None
        if prefetch:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(1)  # 2 workers: no faster (s228)
            self._rpool = ThreadPoolExecutor(RESIZE_STRIPS)  # C24
        self.graph_nets = graph_nets and str(device).startswith("cuda")  # C17: classifiers replayed as CUDA graphs
        self._trios = None  # C28: (b17 trio, b18 trio) graphs, made in set_prompt
        self._p_suitcase = self._p_real = None  # C28: the classifiers' P(suitcase YES), the real gate's P (last image)
        # C19: with fast_load the state dicts are read straight onto the GPU (no CPU float copies; same values)
        self._map = device if self.fast_load else "cpu"
        self.space = json.loads(Path(space).read_text())
        self.nets = []
        for w in weights if isinstance(weights, (list, tuple)) else [weights]:
            net = self._new(TrackBNet, self.space)
            net.load_state_dict({k: v.float() for k, v in torch.load(w, map_location=self._map).items()})
            self.nets.append(net.to(device).eval())
        self.gate = json.loads(Path(garage_gate).read_text()) if garage_gate else None  # None: every render is outdoor
        self.gate_members = 0
        if self.gate is not None:
            self.gate_members, rest = divmod(len(self.gate["coef"]), 768)
            if rest or not 0 < self.gate_members <= len(self.nets):
                raise ValueError(f"garage gate has {len(self.gate['coef'])} weights, not 768 x 1-{len(self.nets)} "
                                 "classifiers")
        # Real-photo detector (C10): logistic regression on all classifiers' pooled features; a 960x540 image it calls
        # real gets the real-photo answers too (towers' phone and emotion), not only the VLM path the garage gate opens.
        self.real_gate = json.loads(Path(real_gate).read_text()) if real_gate else None
        if self.real_gate is not None and len(self.real_gate["coef"]) != 768 * len(self.nets):
            raise ValueError(f"real gate has {len(self.real_gate['coef'])} weights, not 768 x {len(self.nets)}")
        self.suit_nets = []
        for w in suitcase_pose or []:
            net = self._new(CropNet)
            net.net.load_state_dict({k: v.float() for k, v in torch.load(w, map_location=self._map).items()})
            self.suit_nets.append(net.to(device).eval())
        self.phone_nets, self._phone_graphs, self._suit_graphs = [], None, None
        if phone:
            config = SiglipVisionConfig.from_dict(json.loads(Path(phone_config).read_text()))
            for w in phone:
                net = self._new(PhoneNet, config)
                # int8 per output channel ({"q", "s"}) for the large 2-D weights, fp16 for the rest (to fit the 2 GB
                # folder; P(phone) within 0.0004 of the fp16 weights on real 0-29, garage renders and renders 60-1029)
                sd = torch.load(w, map_location=self._map)
                net.load_state_dict({k: (v["q"].float() * v["s"].float()).half() if isinstance(v, dict) else v
                                     for k, v in sd.items()})
                self.phone_nets.append(net.to(device).half().eval())
        # C14: conv/linear weights stored in bf16, so autocast no longer casts them on every call (same maths: the
        # classifiers' probabilities are bit-identical on renders 60-259, s120); one GPU->CPU copy per image
        self.fast = fast and str(device).startswith("cuda")
        if self.fast:
            for net in self.nets + self.suit_nets:
                for m in net.modules():
                    if isinstance(m, (nn.Conv2d, nn.Linear)):
                        m.to(torch.bfloat16)
        # C14: b17-only real gate (768 x 3 weights); with it, confident renders skip the b18 three (B18_SKIP_TAU)
        self.real_gate_b17 = json.loads(Path(real_gate_b17).read_text()) if real_gate_b17 else None
        self.warm_up = warm_up  # C14: run every path once in set_prompt (untimed), so the first timed calls don't pay start-up costs
        if self.classifiers_first:
            self._load_packed()
        self.vocabulary: dict[str, set] | None = None
        self.vlm = self.processor = None
        if use_vlm:
            if packed:  # C18: chunked, vocabulary-cut weights (iut_loader.py), cached chunks first
                self.processor = AutoProcessor.from_pretrained(packed["real" if NO_MAIN_VLM else "main"])
                self.vlm, rows, _ = self._packed["main"]
            else:
                self.processor = AutoProcessor.from_pretrained(VLM_NAME, revision=VLM_REVISION)
                self.vlm = AutoModelForImageTextToText.from_pretrained(VLM_NAME, revision=VLM_REVISION,
                                                                        torch_dtype=torch.bfloat16, device_map=device).eval()
                rows = None
            tok = self.processor.tokenizer
            self.answer_ids = {k: [tok.encode(w, add_special_tokens=False)[0] for w in words]
                               for k, (_, words, _) in QUESTIONS.items()}
            if rows is not None:
                self.answer_ids = {k: [rows[i] for i in v] for k, v in self.answer_ids.items()}
        self.backends = {"main": (self.vlm, self.processor, getattr(self, "answer_ids", None))}
        self.belt_mix = belt_mix and not NO_MAIN_VLM  # C13: on real photos the belt margin is BELT_MIX's mix of the 4B and 2B margins
        if use_vlm and real_vlm:  # C12: the small VLM for REAL_VLM_FEATURES on real photos
            if packed:
                proc = AutoProcessor.from_pretrained(packed["real"])
                vlm, rows2, _ = self._packed["real"]
            else:
                proc = AutoProcessor.from_pretrained(REAL_VLM_NAME, revision=REAL_VLM_REVISION)
                vlm = AutoModelForImageTextToText.from_pretrained(REAL_VLM_NAME, revision=REAL_VLM_REVISION,
                                                                  torch_dtype=torch.bfloat16, device_map=device).eval()
                rows2 = None
            ids = {k: [proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in QUESTIONS[k][1]]
                   for k in list(REAL_VLM_FEATURES) + ["driver_safety_belt"]}
            if rows2 is not None:
                ids = {k: [rows2[i] for i in v] for k, v in ids.items()}
            self.backends["real"] = (vlm, proc, ids)

    def _load_packed(self) -> None:
        """C18: build the packed VLMs on the GPU and fill them, cached chunks first (iut_loader)."""
        packed, device, real_vlm, cached_own = self._vlm_args
        if NO_MAIN_VLM:  # C34: the 2B only, as both backends
            assert real_vlm and BELT_THRESHOLD_2B is not None
            self._packed = {"real": build_packed_vlm(packed["real"], device)}
            self.residency = fill_packed([(m, c) for m, _, c in self._packed.values()])
            self._packed["main"] = self._packed["real"]
            QUESTIONS["driver_safety_belt"] = QUESTIONS["driver_safety_belt"][:2] + (BELT_THRESHOLD_2B,)
        else:
            self._packed = {k: build_packed_vlm(packed[k], device) for k in (("main", "real") if real_vlm else ("main",))}
            self.residency = fill_packed([(m, c) for m, _, c in self._packed.values()])
        if self.residency:  # one line for the run log: how much of the weights the page cache already held
            import sys
            cached = sum(self.residency.values()) / len(self.residency)
            print(f"iut: {len(self.residency)} VLM weight chunks, {cached:.0%} in the page cache at load; classifier "
                  f"files {cached_own:.0%}, loaded {'first' if self.classifiers_first else 'after the VLMs'}", file=sys.stderr)

    def _check_ids(self, input_ids, backend: str) -> None:
        """C18: with the vocabulary cut, every input id must have an embedding row (raises otherwise)."""
        emb = self.backends[backend][0].get_input_embeddings()
        if isinstance(emb, CutEmbedding):
            emb.check(input_ids)

    def _new(self, cls, *args):
        """A new net (C16: on the GPU when fast_load is on)."""
        if self.fast_load:
            with torch.device(self.device):
                return cls(*args)
        return cls(*args)

    def set_prompt(self, prompt: str) -> None:
        """The evaluator's prompt ends with the answer options as JSON: keep them to restrict our answers."""
        schema = prompt[prompt.index("Questions and answer_options:") + len("Questions and answer_options:"):]
        self.vocabulary = {k: {normalize(v) for v in vals} for k, vals in json.loads(schema).items()}
        if self.graph_nets and not isinstance(self.nets[0], _GraphNet):
            import gc
            gc.collect()
            gc.freeze()  # C19: torch.cuda.graph's gc.collect per capture then skips every object already alive
            if TRIO_GRAPHS and self.fast and len(self.nets) in (3, 6) and self._trios is None:
                try:
                    shape = (1, 3, INPUT_SIZE[1], INPUT_SIZE[0])
                    heads = [len(v) for v in self.space.values()]
                    t1 = _TrioGraph(self.nets[:3], shape, self.device, heads)
                    self._trios = (t1, _TrioGraph(self.nets[3:], shape, self.device, heads, t1) if len(self.nets) == 6
                                   else None)
                except Exception as e:  # never fatal: C27's one graph per net below
                    print(f"trio CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                    self._trios = None
                    torch.cuda.synchronize()
            try:
                if self._trios is None:
                    self.nets = [_GraphNet(net, (1, 3, INPUT_SIZE[1], INPUT_SIZE[0])) for net in self.nets]
            except Exception as e:  # never fatal: the plain nets give the same answers, only slower
                print(f"CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                self.nets = [n.net if isinstance(n, _GraphNet) else n for n in self.nets]
                torch.cuda.synchronize()
            if SUIT_GRAPHS and self.suit_nets and self._suit_graphs is None:
                try:
                    self._suit_graphs = _SuitGraphs(self.suit_nets, (1, 3, SUIT_SIZE[1], SUIT_SIZE[0]))
                except Exception as e:  # never fatal: the eager nets give the same answers
                    print(f"suitcase CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                    self._suit_graphs = None
                    torch.cuda.synchronize()
            if PHONE_GRAPHS and self.phone_nets and self._phone_graphs is None:
                try:
                    self._phone_graphs = _PhoneGraphs(self.phone_nets)
                except Exception as e:  # never fatal: the eager towers give the same answers
                    print(f"phone CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                    self._phone_graphs = None
                    torch.cuda.synchronize()
            gc.unfreeze()
        if self.warm_up and WARM_UP:
            self._warm_up()

    def _warm_up(self) -> None:
        """Every model and input shape once: a render-size image (classifiers, and the garage path's VLM questions)
        and a 1920x1080 one (the real-photo path). Fixed pseudo-random pixels; the answers are thrown away."""
        rng = np.random.default_rng(0)
        render = Image.fromarray(rng.integers(0, 256, (RENDER_SIZE[1], RENDER_SIZE[0], 3), dtype=np.uint8))
        photo = Image.fromarray(rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8))
        global GATE_ROUTE
        route, GATE_ROUTE = GATE_ROUTE, (None if WARM_REAL_PATH else GATE_ROUTE)  # C30 (B1): the photo takes the real path
        try:
          with torch.inference_mode():
            for _ in range(1):  # C16: one pass is enough (s127: first timed calls at steady-state speed)
                self.predict(render)
                self.predict(photo)
                if self.vlm is not None and not (WARM_SKIP_RENDER_VLM and GARAGE_PHONE_ONLY):
                    self._ask_vlm(render)
                    if self.suit_nets:
                        self._suitcase_pose(render)
        finally:
            GATE_ROUTE = route
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()

    @torch.inference_mode()
    def _classify(self, image: Image.Image) -> tuple[dict[str, str], bool, bool]:
        """The classifier's answers, whether the scene looks like a garage (the gate's probability >= threshold) and
        whether it looks like a real photo (the real gate's probability >= its threshold)."""
        rgb = self._resize_input(image if image.mode == "RGB" else image.convert("RGB"))
        self._p_suitcase = self._p_real = None
        if self._trios is not None:
            return self._classify_trios(image, rgb)
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float() / 255
        x = ((x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)).clamp(-3, 3)
        probs, feats = None, []
        for i, net in enumerate(self.nets):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                outs, f = net(x, with_features=True)
            p = [o.float().softmax(1) for o in outs]
            probs = p if probs is None else [a + b for a, b in zip(probs, p)]
            feats.append(f.float()[0] if self.fast else f.float()[0].cpu().numpy())
            if i == 2 and self.real_gate_b17 is not None and image.size == RENDER_SIZE and len(self.nets) > 3:
                sure = self._b17_sure(probs, feats)
                if sure is not None:
                    return sure, False, False
        if self.fast:  # one copy to the CPU for every net's features and the summed probabilities
            n = [len(v) for v in self.space.values()]
            flat = torch.cat([torch.cat(feats), torch.cat([q[0] for q in probs])]).cpu()
            feats = list(flat[:768 * len(self.nets)].numpy().reshape(len(self.nets), 768))
            probs = [t[None] for t in torch.split(flat[768 * len(self.nets):], n)]
        return self._gates(feats, probs)

    def _classify_trios(self, image, rgb):
        """C28: _classify with the trio graphs (same steps, same order; two GPU->CPU copies at most)."""
        t1, t2 = self._trios
        t1.x.copy_(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None])
        t1.graph.replay()
        if t2 is not None and self.real_gate_b17 is not None and image.size == RENDER_SIZE:
            sure = self._b17_sure_flat(t1.flat.cpu())
            if sure is not None:
                return sure, False, False
        last = t1
        if t2 is not None:
            t2.graph.replay()
            last = t2
        k = len(last.feats)
        flat = last.flat.cpu()
        feats = list(flat[:768 * k].numpy().reshape(k, 768))
        probs = [t[None] for t in torch.split(flat[768 * k:], [len(v) for v in self.space.values()])]
        return self._gates(feats, probs)

    def _pick(self, k, p) -> str:
        """C28: the most probable option the evaluator's prompt offers for feature k (C27: the most probable option,
        dropped later if not offered; the same answer whenever the prompt offers every option, as the published one does)."""
        opts = self.space[k]
        voc = (self.vocabulary or {}).get(k)
        order = np.argsort(-_np(p).astype(np.float64).reshape(-1), kind="stable")
        if voc:
            for i in order:
                if normalize(opts[int(i)]) in voc:
                    return opts[int(i)]
        return opts[int(order[0])]

    def _gates(self, feats, probs):
        garage = False
        if self.gate is not None:
            logit = float(np.concatenate(feats[:self.gate_members]) @ np.asarray(self.gate["coef"])) + self.gate["intercept"]
            garage = 1 / (1 + np.exp(-logit)) >= self.gate["threshold"]
        real = False
        if self.real_gate is not None:
            logit = float(np.concatenate(feats) @ np.asarray(self.real_gate["coef"])) + self.real_gate["intercept"]
            self._p_real = 1 / (1 + np.exp(-logit))
            real = self._p_real >= self.real_gate["threshold"]
        if "suitcase" in self.space and "YES" in self.space["suitcase"]:
            i = list(self.space).index("suitcase")
            self._p_suitcase = float(_np(probs[i]).reshape(-1)[self.space["suitcase"].index("YES")]) / len(feats)
        return {k: self._pick(k, p) for k, p in zip(self.space, probs)}, garage, real

    def _resize_input(self, image: Image.Image) -> np.ndarray:
        """The classifiers' bilinear resize to INPUT_SIZE. C24: for 960x540 and 1920x1080 in RESIZE_STRIPS row strips on
        threads (PIL lets go of the GIL), each strip the same filter rows as the one call: the scale (1.875, 3.75) and
        every strip's start are exact in binary, so the pixels are bit-identical (s222: 254 renders and real photos;
        3.0 -> 1.85 ms on the fast GPU's CPU). Any other size: one call."""
        if self._rpool is None or image.size not in STRIP_SIZES:
            return np.asarray(image.resize(INPUT_SIZE, Image.Resampling.BILINEAR))
        w, h = image.size
        sy = h / INPUT_SIZE[1]
        cuts = [INPUT_SIZE[1] * j // RESIZE_STRIPS for j in range(RESIZE_STRIPS + 1)]
        jobs = [self._rpool.submit(image.resize, (INPUT_SIZE[0], b - a), Image.Resampling.BILINEAR, (0, a * sy, w, b * sy))
                for a, b in zip(cuts, cuts[1:])]
        return np.concatenate([np.asarray(j.result()) for j in jobs])

    def _b17_sure(self, probs, feats) -> dict[str, str] | None:
        """C14: the b17 three's answers if they alone are sure about an outdoor render, else None (run the rest)."""
        f3 = feats[:3]
        if not isinstance(f3[0], np.ndarray):
            return self._b17_sure_flat(torch.cat([torch.cat(f3), torch.cat([q[0] for q in probs])]).cpu())
        return self._b17_sure_np(np.concatenate(f3), [q[0].cpu().numpy() / 3 for q in probs])

    def _b17_sure_flat(self, flat) -> dict[str, str] | None:
        """_b17_sure from the b17 three's [features, summed probabilities] on the CPU (C28: the trio graph's output)."""
        n = [len(v) for v in self.space.values()]
        return self._b17_sure_np(flat[:768 * 3].numpy(), [t.numpy() / 3 for t in torch.split(flat[768 * 3:], n)])

    def _b17_sure_np(self, f3, mean) -> dict[str, str] | None:
        if self.gate is not None and self.gate_members == 3:
            logit = float(f3 @ np.asarray(self.gate["coef"])) + self.gate["intercept"]
            if 1 / (1 + np.exp(-logit)) >= self.gate["threshold"]:
                return None
        g = self.real_gate_b17
        if 1 / (1 + np.exp(-(float(f3 @ np.asarray(g["coef"])) + g["intercept"]))) >= g["threshold"]:
            return None
        ans = {k: self._pick(k, m) for k, m in zip(self.space, mean)}
        for (k, _), m in zip(self.space.items(), mean):
            if k.endswith("_head_angle"):
                continue  # not scored
            par = _parent(k)
            if par is not None and ans[par] != "YES":
                continue  # not scored when its presence head says NO
            if float(m.max()) < B18_SKIP_TAU:
                return None
        return ans

    @staticmethod
    def _suit_rgb(image: Image.Image) -> torch.Tensor:
        """The rear-seat crop as a uint8 1x3xHxW CPU tensor (in the worker it made real photos slower: s228)."""
        im = image if image.mode == "RGB" else image.convert("RGB")
        w, h = im.size
        box = (round(SUIT_BOX[0] * w), round(SUIT_BOX[1] * h), round(SUIT_BOX[2] * w), round(SUIT_BOX[3] * h))
        rgb = np.asarray(im.crop(box).resize(SUIT_SIZE, Image.Resampling.BILINEAR))
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None]

    @torch.inference_mode()
    def _suitcase_pose(self, image: Image.Image) -> str:
        """The specialists' averaged answer on the rear-seat crop."""
        x = self._suit_rgb(image).to(self.device).float() / 255
        x = ((x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)).clamp(-3, 3)
        p = 0
        if self._suit_graphs is not None:
            for y in self._suit_graphs(x):
                p = p + y.float().softmax(1)[0, 1]
        else:
            for net in self.suit_nets:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                    p = p + net(x).float().softmax(1)[0, 1]
        return SUIT_CLASSES[int(float(p) / len(self.suit_nets) > 0.5)]

    @staticmethod
    def _phone_rgb(image: Image.Image) -> torch.Tensor:
        """The phone towers' 512x512 uint8 input on the CPU (C21: the CPU worker makes it while the classifiers run)."""
        rgb = np.asarray(image.convert("RGB").resize(RENDER_SIZE, Image.Resampling.BILINEAR))
        rgb = np.asarray(Image.fromarray(rgb).resize((512, 512), Image.Resampling.BICUBIC))
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None]

    @torch.inference_mode()
    def _phone(self, image: Image.Image, rgb=None, phone_only: bool = False) -> tuple[str, float]:
        """The phone specialists' averaged P(phone) against PHONE_THRESHOLD, and their averaged P(happy) (not valid
        when phone_only stopped the towers early: the caller throws it away)."""
        if rgb is not None:
            try:
                rgb = rgb.result()
            except Exception:  # noqa: BLE001 - made here instead (same input)
                rgb = None
        x = (self._phone_rgb(image) if rgb is None else rgb).to(self.device).float() / 255
        x = ((x - 0.5) / 0.5).half()
        outs = self._phone_graphs(x, phone_only) if self._phone_graphs is not None else             [net(x).float().softmax(-1)[0, :, 1] for net in self.phone_nets]
        p = sum(outs).cpu()
        if len(outs) < len(self.phone_nets):  # C30 (B4): stopped early; the decisions are those of the full mean
            k = len(self.phone_nets)
            return ("YES" if float(p[0]) > k * PHONE_THRESHOLD else "NO"), (1.0 if float(p[1]) > k * EMOTION_HAPPY_THRESHOLD else 0.0)
        p = p / len(self.phone_nets)
        return ("YES" if float(p[0]) > PHONE_THRESHOLD else "NO"), float(p[1])

    @torch.inference_mode()
    def _margin(self, image: Image.Image, feature: str, backend: str = "main", x=None, pos=None) -> float:
        """logit(first answer word) - logit(second) at the first answer token. `x`: its inputs, already prepared (C20).
        `pos`: its rope position ids, made on the CPU by the worker (C25; the model would make the same ones)."""
        vlm, _, answer_ids = self.backends[backend]
        x = self._inputs(image, feature, backend) if x is None else x
        extra = {} if pos is None else {"position_ids": pos}
        logits = vlm(**x, logits_to_keep=1, **extra).logits[0, -1].float()
        first, second = answer_ids[feature]
        return float(logits[first] - logits[second])

    def _inputs(self, image: Image.Image, feature: str, backend: str = "main", cpu: bool = False):
        image = VIEWS[feature](image) if feature in VIEWS else image
        if backend == "real" and feature not in VIEWS and image.width > REAL_VLM_WIDTH:
            image = image.resize((REAL_VLM_WIDTH, round(image.height * REAL_VLM_WIDTH / image.width)), Image.Resampling.BICUBIC)
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": QUESTIONS[feature][0]}]}]
        x = self.backends[backend][1].apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                          return_dict=True, return_tensors="pt")
        self._check_ids(x["input_ids"], backend)
        return x if cpu else self._to_device(x)

    def _to_device(self, x):
        x = x.to(self.device)
        x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
        return x

    def _inputs_shared(self, image: Image.Image, features: list[str], backend: str = "main", cpu: bool = False) -> dict:
        """_inputs for several questions on the same view. C16 (fast_inputs): the image is preprocessed once (for the
        first question) and each other question's text is tokenised with the image placeholder expanded to the same
        number of image tokens, as the processor does; its pixel values and grid are shared (inputs identical to
        _inputs per question, s129). Saves the CPU preprocessing of the 2nd and 3rd question (4 cores on the runner)."""
        first = self._inputs(image, features[0], backend, cpu)
        if not self.fast_inputs:
            return {features[0]: first, **{k: self._inputs(image, k, backend, cpu) for k in features[1:]}}
        proc = self.backends[backend][1]
        n = int(first["image_grid_thw"][0].prod()) // proc.image_processor.merge_size ** 2
        out = {features[0]: first}
        for k in features[1:]:
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTIONS[k][0]}]}]
            text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            if text.count(proc.image_token) != 1:
                out[k] = self._inputs(image, k, backend, cpu)
                continue
            text = text.replace(proc.image_token, "<|placeholder|>" * n, 1).replace("<|placeholder|>", proc.image_token)
            x = proc(text=[text], return_tensors="pt")
            self._check_ids(x["input_ids"], backend)
            x = x if cpu else x.to(self.device)
            x["pixel_values"] = first["pixel_values"]
            x["image_grid_thw"] = first["image_grid_thw"]
            out[k] = x
        return out

    @torch.inference_mode()
    def _shared_margins(self, image: Image.Image, features: list[str], backend: str = "main",
                        xs: dict | None = None, plan: dict | None = None) -> dict[str, float]:
        """_margin for several questions on the same view, encoding the image once (C11): the common token prefix
        (chat header, image, shared words) is run once and its KV cache kept; each question's own suffix runs on it,
        with the position ids of its full sequence, and the cache is cropped back after it. On real 0-29 (x12 image
        changes) and garage renders 0-29 no answer differs from one pass per question (max |margin change| 0.625, bf16)."""
        vlm, _, answer_ids = self.backends[backend]
        if plan is not None:
            pos = {k: v.to(self.device) for k, v in plan["pos"].items()}
        if len(features) == 1:
            return {features[0]: self._margin(image, features[0], backend, None if xs is None else xs[features[0]],
                                              None if plan is None else pos[features[0]])}
        xs = self._inputs_shared(image, features, backend) if xs is None else xs
        if plan is None:
            n, fallback = self._prefix(xs, features, vlm)
        else:
            n, fallback = plan["n"], plan["fallback"]
        if fallback:
            return {k: self._margin(image, k, backend) for k in features}
        first = xs[features[0]]
        if plan is None:
            pos = {k: vlm.model.get_rope_index(xs[k]["input_ids"], xs[k]["image_grid_thw"], None,
                                               xs[k]["attention_mask"])[0] for k in features}
        if TREE_PASS and all(plan["ones"][k] if plan is not None else bool(xs[k]["attention_mask"].all())
                             for k in features):
            try:
                return self._tree_pass(vlm, answer_ids, xs, features, pos, n, first)
            except Exception:  # noqa: BLE001 - the two passes below (C28)
                pass
        cache = vlm(input_ids=first["input_ids"][:, :n], attention_mask=first["attention_mask"][:, :n],
                    pixel_values=first["pixel_values"], image_grid_thw=first["image_grid_thw"],
                    position_ids=pos[features[0]][..., :n], use_cache=True, logits_to_keep=1).past_key_values
        if BATCH_SUFFIX and all(plan["ones"][k] if plan is not None else bool(xs[k]["attention_mask"].all())
                                for k in features):
            try:
                return self._batched_suffixes(vlm, answer_ids, xs, features, pos, n, cache)
            except Exception:  # noqa: BLE001 - one pass per suffix below (C27)
                cache.crop(n)
        out = {}
        for k in features:
            length = xs[k]["input_ids"].shape[1]
            mask = xs[k]["attention_mask"]
            if self.suffix_mask and (plan["ones"][k] if plan is not None else bool(mask.all())):  # C22: the causal mask transformers would build (vmap on the
                # CPU, ~5 ms a call): suffix token i sees cache positions 0..n+i; a 4-D mask is passed through as is
                mask = torch.ones(length - n, length, dtype=torch.bool, device=self.device).tril(n)[None, None]
            logits = vlm(input_ids=xs[k]["input_ids"][:, n:], attention_mask=mask,
                         position_ids=pos[k][..., n:], past_key_values=cache,
                         cache_position=torch.arange(n, length, device=self.device), use_cache=True,
                         logits_to_keep=1).logits[0, -1].float()
            a, b = answer_ids[k]
            out[k] = logits[a] - logits[b]  # C25: read back once for the group, not once per question
            cache.crop(n)
        return dict(zip(out, torch.stack(list(out.values())).tolist()))

    def _tree_pass(self, vlm, answer_ids, xs, features, pos, n, first) -> dict[str, float]:
        """C30 (B2): [shared prefix | every question's suffix] in one VLM pass without a cache: the prefix causal, each
        suffix token sees the prefix and the earlier tokens of its own suffix (what the cached passes see), its own rope
        position ids; the logits of each suffix's last token."""
        lens = [xs[k]["input_ids"].shape[1] - n for k in features]
        total = n + sum(lens)
        mask = torch.zeros(total, total, dtype=torch.bool, device=self.device)
        mask[:n, :n] = torch.ones(n, n, dtype=torch.bool, device=self.device).tril()
        mask[n:, :n] = True
        ends, s = [], n
        for m in lens:
            mask[s:s + m, s:s + m] = torch.ones(m, m, dtype=torch.bool, device=self.device).tril()
            s += m
            ends.append(s - 1)
        ids = torch.cat([first["input_ids"][:, :n]] + [xs[k]["input_ids"][:, n:] for k in features], 1)
        position_ids = torch.cat([pos[features[0]][..., :n]] + [pos[k][..., n:] for k in features], -1)
        logits = vlm(input_ids=ids, attention_mask=mask[None, None], pixel_values=first["pixel_values"],
                     image_grid_thw=first["image_grid_thw"], position_ids=position_ids, use_cache=False,
                     logits_to_keep=torch.tensor(ends, device=self.device)).logits[0].float()
        out = torch.stack([logits[j, answer_ids[k][0]] - logits[j, answer_ids[k][1]] for j, k in enumerate(features)])
        return dict(zip(features, out.tolist()))

    def _batched_suffixes(self, vlm, answer_ids, xs, features, pos, n, cache) -> dict[str, float]:
        """C28: every question's suffix in one pass on the shared prefix's cache: the suffixes side by side, each with
        its own rope position ids, and a block mask so each token sees the prefix and the earlier tokens of its own
        suffix only (what each separate pass sees); the logits of each suffix's last token."""
        lens = [xs[k]["input_ids"].shape[1] - n for k in features]
        total = sum(lens)
        mask = torch.zeros(total, n + total, dtype=torch.bool, device=self.device)
        mask[:, :n] = True
        ends, s = [], 0
        for m in lens:
            mask[s:s + m, n + s:n + s + m] = torch.ones(m, m, dtype=torch.bool, device=self.device).tril()
            s += m
            ends.append(s - 1)
        ids = torch.cat([xs[k]["input_ids"][:, n:] for k in features], 1)
        position_ids = torch.cat([pos[k][..., n:] for k in features], -1)
        logits = vlm(input_ids=ids, attention_mask=mask[None, None], position_ids=position_ids, past_key_values=cache,
                     cache_position=torch.arange(n, n + total, device=self.device), use_cache=True,
                     logits_to_keep=torch.tensor(ends, device=self.device)).logits[0].float()
        out = torch.stack([logits[j, answer_ids[k][0]] - logits[j, answer_ids[k][1]] for j, k in enumerate(features)])
        cache.crop(n)
        return dict(zip(features, out.tolist()))

    @staticmethod
    def _prefix(xs, features, vlm):
        """The questions' common token prefix length, and whether it ends before the last image token (no sharing)."""
        ids = [xs[k]["input_ids"][0] for k in features]
        n = min(len(i) for i in ids)
        for i in ids[1:]:
            diff = (i[:n] != ids[0][:n]).nonzero()
            if len(diff):
                n = int(diff[0])
        first = xs[features[0]]
        return n, int((first["input_ids"][0] == vlm.config.image_token_id).nonzero().max()) >= n - 1

    def _prep_group(self, image, features, backend):
        """C25 worker job: a group's inputs (CPU, as C20) and its plan: rope position ids per question (the same integer
        maths on the CPU: identical on 210 of 210, s219), the shared prefix, and whether each mask is all ones."""
        xs = self._inputs_shared(image, features, backend, True)
        vlm = self.backends[backend][0]
        plan = {"pos": {k: vlm.model.get_rope_index(xs[k]["input_ids"], xs[k]["image_grid_thw"], None,
                                                    xs[k]["attention_mask"])[0] for k in features},
                "ones": {k: bool(xs[k]["attention_mask"].all()) for k in features}, "n": None, "fallback": False}
        if len(features) > 1:
            plan["n"], plan["fallback"] = self._prefix(xs, features, vlm)
        return xs, plan

    def _prep_one(self, image, feature, backend):
        """C25 worker job for one question (the belt mix): its CPU inputs and rope position ids."""
        x = self._inputs(image, feature, backend, True)
        vlm = self.backends[backend][0]
        return x, vlm.model.get_rope_index(x["input_ids"], x["image_grid_thw"], None, x["attention_mask"])[0]

    def _groups(self, skip, real) -> dict:
        groups = {}
        for k in QUESTIONS:
            if k in self.vocabulary and k not in skip:
                backend = "real" if real and k in REAL_VLM_FEATURES and "real" in self.backends else "main"
                groups.setdefault((backend, k in VIEWS), []).append(k)  # the full image vs the belt close-up
        return groups

    def _submit(self, image: Image.Image, skip, real):
        """C20: one worker job per question group (CPU only: every VLM input _ask_vlm will need, built exactly as it
        would build them), in _ask_vlm's order, so group 2 is prepared while the GPU answers group 1; then the 2B belt
        close-up the belt mix may ask for (waited for only if it does)."""
        mix = None
        fut = {key: self._pool.submit(self._prep_group, image, features, key[0])
               for key, features in self._groups(skip, real).items()}
        if real and self.belt_mix and "real" in self.backends and "driver_safety_belt" in self.vocabulary:
            mix = self._pool.submit(self._prep_one, image, "driver_safety_belt", "real")
        return fut, mix

    def _upload(self, xs: dict) -> dict:
        """One group's prepared inputs on the GPU; questions sharing a view share one copy of its pixels, as without C20."""
        out, first = {}, None
        shared = xs[next(iter(xs))]["pixel_values"]  # (BatchFeature.to moves in place: keep the CPU tensor's identity)
        for k, x in xs.items():
            if first is None:
                first = out[k] = self._to_device(x)
            elif x["pixel_values"] is shared:  # C16's shared view: text only
                del x["pixel_values"], x["image_grid_thw"]
                x = x.to(self.device)
                x["pixel_values"], x["image_grid_thw"] = first["pixel_values"], first["image_grid_thw"]
                out[k] = x
            else:
                out[k] = self._to_device(x)
        return out

    def _ask_vlm(self, image: Image.Image, skip: set[str] = frozenset(), real: bool = False, pre=None,
                 mix=None) -> dict[str, str]:
        """Each question to its model (C12: REAL_VLM_FEATURES on real photos to the small VLM, with its thresholds),
        grouped by model and view so each group's image is encoded once. `pre`: each group's worker job (C20)."""
        out = {}
        for key, features in self._groups(skip, real).items():
            backend = key[0]
            xs = plan = None
            if pre is not None and key in pre:
                try:
                    xs, plan = pre[key].result()
                    xs = self._upload(xs)
                except Exception:  # noqa: BLE001 - _shared_margins prepares them in this thread (same inputs)
                    xs = plan = None
            try:
                margins = self._shared_margins(image, features, backend, xs, plan)
            except Exception:  # noqa: BLE001 - e.g. out of memory: keep the classifier's answers
                continue
            for k, m in margins.items():
                words = QUESTIONS[k][1]
                threshold = REAL_VLM_FEATURES[k] if backend == "real" else QUESTIONS[k][2]
                if (k == "driver_safety_belt" and real and self.belt_mix and "real" in self.backends
                        and abs(m - threshold) < BELT_MIX_WINDOW):
                    try:
                        x = pos = None
                        if mix is not None:
                            try:
                                x, pos = mix.result()
                                x, pos = self._to_device(x), pos.to(self.device)
                            except Exception:  # noqa: BLE001 - _margin prepares it itself
                                x = pos = None
                        m = BELT_MIX[0] * m + BELT_MIX[1] * self._margin(image, k, "real", x, pos)
                        threshold = BELT_MIX[2]
                    except Exception:  # noqa: BLE001 - keep the 4B answer
                        pass
                out[k] = words[0] if m > threshold else words[1]
        return out

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if self.vocabulary is None:
            raise RuntimeError("Prompt not set. Call set_prompt() first.")
        fut = mix = rgb = None
        if self._pool is not None and self.phone_nets and image.size != RENDER_SIZE:  # C21: first in the worker's queue
            rgb = self._pool.submit(self._phone_rgb, image)
        if self._pool is not None and self.vlm is not None and image.size != RENDER_SIZE:  # C20: a real photo for sure
            fut, mix = self._submit(image, {"driver_phone"} if self.phone_nets else set(), True)
        pred, garage, real = self._classify(image)
        other_size = image.size != RENDER_SIZE
        if other_size and not real and GATE_ROUTE is not None and self._p_real is not None and self._p_real < GATE_ROUTE:
            other_size, fut, mix, rgb = False, None, None, None  # C28 option: a render at another size (inputs unused)
        real = real or other_size  # real photos: any size but the renders', or the real gate
        if self._pool is not None and self.vlm is not None and fut is None and (real or (garage and not GARAGE_PHONE_ONLY)):
            fut, mix = self._submit(image, {"driver_phone"} if self.phone_nets and real else set(), real)
        # The VLM helps on the garage scenes and hurts on the others (2026-10-31, driver_phone / driver_emotion right):
        # garage renders 0-29 VLM 29/30, 30/30 vs classifier 16/30, 26/30; real photos 0-29 VLM 29/30, 26/30; renders
        # 60-1029 (1,000 with 0-29) VLM 98.2%, 84.4% vs classifier 100%, 100%.
        if garage and not real and GARAGE_PHONE_ONLY and self.phone_nets:
            pred["driver_phone"], _ = self._phone(image, phone_only=True)
        elif real or garage:
            if self.suit_nets and not (SUIT_SKIP_P and pred.get("suitcase") == "NO" and self._p_suitcase is not None
                                       and self._p_suitcase < SUIT_SKIP_P):  # C28: pose unscored without a suitcase
                pred["suitcase_pose"] = self._suitcase_pose(image)
            skip, p_happy = set(), None
            if self.phone_nets and real:  # real photos only; garage renders keep Qwen's phone
                pred["driver_phone"], p_happy = self._phone(image, rgb)
                skip.add("driver_phone")
            if self.vlm is not None:
                pred.update(self._ask_vlm(image, skip, real, fut, mix))
            if p_happy is not None and p_happy > EMOTION_HAPPY_THRESHOLD:  # C9: the head catches smiles Qwen can't see
                pred["driver_emotion"] = "HAPPY"
        return {k: v for k, v in pred.items() if k in self.vocabulary and normalize(v) in self.vocabulary[k]}

    def name(self) -> str:
        n = len(self.nets)
        name = (f"IUT_event_horizon: {n}x " if n > 1 else "IUT_event_horizon: ") + "ConvNeXt-T multi-head + "
        name += VLM_NAME if self.vlm is not None else "no VLM"
        return name + (f" + {REAL_VLM_NAME} (real photos)" if "real" in self.backends else "")
