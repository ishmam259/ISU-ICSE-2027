"""IUT_event_horizon Track B C33 system: whole-run s/scene optimized (`pack8`/`8lm` VLM support + zero-copy safetensors
specialist loading + fixed 2-tower PhoneNet bound + garage no-VLM routing + 1-net b18_s0 outdoor cascade + 1-pass VLM).

Built cleanly on top of C32c (`16209b0`) + verified C29 components, preserving every C28/C32c fallback switch.
Withheld scenes 30-59 are never read, inspected, or used anywhere.
"""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoProcessor, SiglipVisionConfig, SiglipVisionModel
try:
    from transformers.modeling_utils import no_init_weights
except ImportError:
    try:
        from transformers.initialization import no_init_weights
    except ImportError:
        from contextlib import nullcontext as no_init_weights

from evaluator_cli import ISUSystem
from track_b_evaluator import normalize

from iut_loader import CutEmbedding, build_packed_vlm, fill_packed, resident_fraction

INPUT_SIZE = (512, 288)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VLM_NAME = "Qwen/Qwen3-VL-4B-Instruct"
VLM_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"

QUESTIONS = {
    "driver_gender": ("Is the driver (the person behind the steering wheel) male or female? Answer with one word: MALE or "
                      "FEMALE.", ("MALE", "FEMALE"), 0.0),
    "driver_phone": ("Is the driver (the person behind the steering wheel) holding or using a mobile phone? Answer with one "
                     "word: YES or NO.", ("YES", "NO"), -13.0),
    "driver_emotion": ("Is the driver (the person behind the steering wheel) smiling? Answer with one word: HAPPY if smiling, "
                       "SERIOUS if not.", ("HAPPY", "SERIOUS"), 0.0),
}
BELT_THRESHOLD = 4.0
QUESTIONS["driver_safety_belt"] = (
    "This is a close-up of a car driver's chest. Is the person wearing a seat belt across the chest? A dark belt on a dark "
    "shirt can be hard to see. Answer with one word: YES or NO.", ("YES", "NO"), BELT_THRESHOLD)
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


VIEWS = {"driver_safety_belt": belt_band}
SUIT_BOX, SUIT_SIZE, SUIT_CLASSES = (0.15, 0.0, 0.62, 0.55), (256, 176), ("FLAT", "UPWARDS")
RENDER_SIZE = (960, 540)
STRIP_SIZES = {(960, 540), (1920, 1080)}
RESIZE_STRIPS = 3

# C33/C35: exact PHONE_THRESHOLD = 0.70 with generalized early stop after tower 0 or 1 (PHONE_BOUND_ANY = True)
PHONE_THRESHOLD = 0.7
EMOTION_HAPPY_THRESHOLD = 0.4

REAL_VLM_NAME = "Qwen/Qwen3-VL-2B-Instruct"
REAL_VLM_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
REAL_VLM_WIDTH = 1280
B18_SKIP_TAU = 0.98

# C28 + C30 + C32c + C34 + C35 switches:
TRIO_GRAPHS = True
BATCH_SUFFIX = True
SUIT_SKIP_P = 0.05
GATE_ROUTE = 0.3
WARM_REAL_PATH = False
TREE_PASS = True
PHONE_BOUND = True
PHONE_BOUND_ANY = True       # Check early stop after tower 0 (fixes garage phone=NO in 1 tower) and tower 1
GARAGE_PHONE_ONLY = True
GARAGE_SUIT_POSE = True      # Keep CropNet suitcase-pose specialists active on garage renders with a suitcase
SUIT_GRAPHS = False          # Eager CropNet (~15 calls/run) avoids capturing 3 CUDA graphs at startup
PHONE_GRAPHS = False         # Eager PhoneNet with generalized early-stop avoids capturing 3x 400M ViT CUDA graphs
WARM_UP = False              # set_prompt is inside timed wall_seconds_total; skip throwaway warm-up passes
FUSED_HEADS = True           # 34 linear heads fused into 1 nn.Linear(768, 83) (bit-identical)
GPU_RESIZE = True            # GPU bilinear antialias resize inside CUDA graphs (zero CPU PIL strip threads)
CASCADE_1NET_TAU = 0.985     # 1-net b18_s0 outdoor fast path when cascade_gate < 0.025
SKIP_HAPPY_EMOTION = True    # Skip 2B emotion suffix when PhoneNet P(happy) > 0.4 (algebraically exact)
SHARE_BELT_INPUTS = True     # Reuse 4B belt close-up pixel_values & rope pos if 4B+2B belt_mix fallback is enabled
CONV_WARM = False            # C36 trial: a warm-up thread did not help (cuDNN set-up is per thread and CPU-bound)
NO_CUDNN = True              # C36: ConvNeXt convs skip cuDNN, whose v8/v9 API spends 1.3-1.7 s planning each new conv shape
                             # (native convs: 0.03-0.26 s, same speed after); VLM and phone towers keep cuDNN
FAST_PROC_REPR = True        # C36: transformers builds a 0.5 s JSON repr of the processor only to log it; skip that
PHONE_SURE = 0.98            # C37: stop the phone towers once their running mean is beyond 0.98 / 0.02 (phone, and P(happy) when
                             # needed); all 3 towers are >= 0.996 or <= 0.004 on 748 real/garage/upscaled images incl. 5 image changes
PHONE_LAZY = True            # C37: build phone towers 1-2 only when a scene needs them (the sure-stop rarely does)
BELT_FIRST = True            # C37: prepare and ask the belt close-up group first (25 ms CPU prep) so the full photo's prep overlaps it
PATCH_LINEAR = True          # C37: VLM Conv3d and phone Conv2d patch embeds (kernel == stride) as one matmul: no cuDNN set-up
NO_MAIN_VLM = True           # C34/C35: Qwen3-VL-2B answers real-photo belt alone (drops 5.85 GB 4B VLM)
BELT_THRESHOLD_2B = 0.1875   # Middle of clean real 0-29 gap [-0.38, +0.75]; 3 errs vs 5 on 420 changed photos

REAL_VLM_FEATURES = {"driver_gender": 1.5, "driver_emotion": -1.0}
BELT_MIX = (0.7, 0.6, 2.75)
BELT_MIX_WINDOW = 4.0
GRAPH_WARMUP = 1


def _convnext_flags():
    return torch.backends.cudnn.flags(enabled=False) if NO_CUDNN else contextlib.nullcontext()


def _linear_patch_embeds(vlm=None, phone_nets=()) -> None:
    """Patch embeddings whose kernel equals their stride are a matmul over flattened patches; cuDNN plans each new conv
    shape for 0.2-0.4 s on first use, F.linear needs no plan."""
    import types
    if vlm is not None:
        pe = vlm.model.visual.patch_embed
        w = pe.proj.weight.reshape(pe.embed_dim, -1)
        b = pe.proj.bias

        def fwd_v(self, hidden_states):
            x = hidden_states.reshape(-1, w.shape[1]).to(dtype=w.dtype)
            return torch.nn.functional.linear(x, w, b)
        pe.forward = types.MethodType(fwd_v, pe)
    for net in phone_nets:
        emb = net.v.embeddings
        conv = emb.patch_embedding
        k = conv.kernel_size[0]
        if tuple(conv.kernel_size) != tuple(conv.stride) or conv.padding not in ((0, 0), "valid"):
            continue
        wp = conv.weight.reshape(conv.out_channels, -1)
        bp = conv.bias

        def fwd_p(self, pixel_values, interpolate_pos_encoding=False, _w=wp, _b=bp, _k=k):
            n, c, h, w_ = pixel_values.shape
            x = pixel_values.to(dtype=_w.dtype).reshape(n, c, h // _k, _k, w_ // _k, _k)
            x = x.permute(0, 2, 4, 1, 3, 5).reshape(n, (h // _k) * (w_ // _k), c * _k * _k)
            emb_ = torch.nn.functional.linear(x, _w, _b)
            if interpolate_pos_encoding:
                return emb_ + self.interpolate_pos_encoding(emb_, h, w_)
            return emb_ + self.position_embedding(self.position_ids)
        emb.forward = types.MethodType(fwd_p, emb)


def _load_processor(path):
    if not FAST_PROC_REPR:
        return AutoProcessor.from_pretrained(path)
    from transformers import processing_utils as pu
    old = pu.ProcessorMixin.__repr__
    pu.ProcessorMixin.__repr__ = lambda self: type(self).__name__
    try:
        return AutoProcessor.from_pretrained(path)
    finally:
        pu.ProcessorMixin.__repr__ = old


def _parent(k: str) -> str | None:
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


def _np(p) -> np.ndarray:
    return p.detach().float().cpu().numpy() if torch.is_tensor(p) else np.asarray(p)


class TrackBNet(nn.Module):
    def __init__(self, space: dict[str, list[str]]):
        super().__init__()
        self.features = torchvision.models.convnext_tiny().features
        self.norm = nn.LayerNorm(768)
        self.heads = nn.ModuleList([nn.Linear(768, len(v)) for v in space.values()])
        self._fused: nn.Linear | None = None
        self._dims = [len(v) for v in space.values()]

    def fuse_heads(self) -> None:
        w = torch.cat([h.weight.data for h in self.heads], dim=0)
        b = torch.cat([h.bias.data for h in self.heads], dim=0)
        fused = nn.Linear(768, w.shape[0], device=w.device, dtype=w.dtype)
        fused.weight.data.copy_(w)
        fused.bias.data.copy_(b)
        self._fused = fused

    def forward(self, x, with_features=False):
        f = self.norm(self.features(x).mean((2, 3)))
        if self._fused is not None:
            outs = list(self._fused(f).split(self._dims, dim=1))
        else:
            outs = [h(f) for h in self.heads]
        return (outs, f) if with_features else outs


class CropNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torchvision.models.convnext_tiny()
        self.net.classifier[2] = nn.Linear(768, 2)

    def forward(self, x):
        return self.net(x)


class PhoneNet(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        vm = SiglipVisionModel(config)
        self.v = getattr(vm, "vision_model", vm)
        self.h = nn.Linear(config.hidden_size, 4)

    def forward(self, x):
        return self.h(self.v(pixel_values=x).pooler_output).view(-1, 2, 2)


def _phone_settled(s, k: int, left: int = 1, need_emotion: bool = True) -> bool:
    """Whether `left` remaining tower(s) (each P in [0, 1]) cannot move the k-tower mean across threshold."""
    def fixed(v, thr):
        return v > k * thr + 1e-4 or v + left < k * thr - 1e-4
    ok = fixed(float(s[0]), PHONE_THRESHOLD)
    return (ok and fixed(float(s[1]), EMOTION_HAPPY_THRESHOLD)) if need_emotion else ok


class _PhoneGraphs:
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

    def __call__(self, x, need_emotion: bool = True):
        self.x.copy_(x)
        out = []
        k = len(self.graphs)
        for i, (g, y) in enumerate(self.graphs):
            g.replay()
            out.append(y.float().softmax(-1)[0, :, 1])
            if PHONE_BOUND and i < k - 1 and (PHONE_BOUND_ANY or i == k - 2) and _phone_settled(sum(out).cpu(), k, k - 1 - i, need_emotion):
                break
        return out


class _SuitGraphs:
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
    def __init__(self, net, shape):
        self.net = net
        self.x = torch.zeros(shape, device="cuda")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(GRAPH_WARMUP):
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


class _CascadeGraphs:
    """GPU-resized 3-stage classifier graphs (1-net b18_s0 -> 3-net b17 -> 2-net b18[1..2]), capturing
    each of the 6 nets only ONCE while supporting any input resolution via a shared 512x288 input buffer."""

    def __init__(self, nets, device="cuda"):
        assert len(nets) == 6
        self.device = device
        self.mean, self.std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
        self.xn = torch.zeros((1, 3, INPUT_SIZE[1], INPUT_SIZE[0]), device=device)
        self.raw_render = torch.zeros((1, RENDER_SIZE[1], RENDER_SIZE[0], 3), device=device, dtype=torch.uint8)
        self.pin_render = torch.empty((1, RENDER_SIZE[1], RENDER_SIZE[0], 3), dtype=torch.uint8, pin_memory=True)
        self.raw_photo = torch.zeros((1, 1080, 1920, 3), device=device, dtype=torch.uint8)
        self.pin_photo = torch.empty((1, 1080, 1920, 3), dtype=torch.uint8, pin_memory=True)

        def _capture(fn):
            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                fn()
            torch.cuda.current_stream(device).wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = fn()
            return g, out

        with torch.inference_mode():
            def s1():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outs, f = nets[3](self.xn, with_features=True)
                p3 = [o.float().softmax(1) for o in outs]
                f3 = f.float()[0]
                flat1 = torch.cat([f3, torch.cat([q[0] for q in p3])])
                return p3, f3, flat1

            self.g_s1, (self.p_b18_0, self.f_b18_0, self.flat_s1) = _capture(s1)

            def s2():
                probs, feats = None, []
                for net in nets[:3]:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        outs, f = net(self.xn, with_features=True)
                    p = [o.float().softmax(1) for o in outs]
                    probs = p if probs is None else [a + b for a, b in zip(probs, p)]
                    feats.append(f.float()[0])
                flat_b17 = torch.cat([torch.cat(feats), torch.cat([q[0] for q in probs])])
                return probs, feats, flat_b17

            self.g_s2, (self.p_b17, self.f_b17, self.flat_b17) = _capture(s2)

            def s3():
                probs = [a + b for a, b in zip(self.p_b17, self.p_b18_0)]
                feats = list(self.f_b17) + [self.f_b18_0]
                for net in nets[4:]:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        outs, f = net(self.xn, with_features=True)
                    p = [o.float().softmax(1) for o in outs]
                    probs = [a + b for a, b in zip(probs, p)]
                    feats.append(f.float()[0])
                return torch.cat([torch.cat(feats), torch.cat([q[0] for q in probs])])

            self.g_s3, self.flat_6 = _capture(s3)

    def load_image(self, im: Image.Image) -> None:
        sz = im.size
        arr = torch.from_numpy(np.array(im, copy=True))
        if sz == RENDER_SIZE:
            self.pin_render[0].copy_(arr)
            self.raw_render.copy_(self.pin_render, non_blocking=True)
            raw = self.raw_render
        elif sz == (1920, 1080):
            self.pin_photo[0].copy_(arr)
            self.raw_photo.copy_(self.pin_photo, non_blocking=True)
            raw = self.raw_photo
        else:
            raw = arr.unsqueeze(0).to(self.device)
        xf = torch.nn.functional.interpolate(
            raw.permute(0, 3, 1, 2).float(), size=(INPUT_SIZE[1], INPUT_SIZE[0]),
            mode="bilinear", align_corners=False, antialias=True
        )
        self.xn.copy_(((xf / 255.0 - self.mean) / self.std).clamp(-3, 3))


class IUTSystem(ISUSystem):
    def __init__(self, weights: str | Path | list[str | Path], space: str | Path, device: str = "cuda",
                 use_vlm: bool = True, garage_gate: str | Path | None = None,
                 suitcase_pose: list[str | Path] | None = None,
                 phone: list[str | Path] | None = None, phone_config: str | Path | None = None,
                 real_gate: str | Path | None = None, real_vlm: bool = False, belt_mix: bool = False,
                 fast: bool = False, warm_up: bool = False, real_gate_b17: str | Path | None = None,
                 cascade_gate: str | Path | None = None,
                 fast_load: bool = False, fast_inputs: bool = False, graph_nets: bool = False,
                 packed: dict[str, str | Path] | None = None, vlm_first: bool | None = None, prefetch: bool = False):
        self.device = device
        self.residency: dict[str, float] = {}
        self._packed = {}

        w_list = [Path(w) for w in (list(weights) if isinstance(weights, (list, tuple)) else [weights])]
        w_dir = w_list[0].parent if w_list else Path(".")
        cs_st = w_dir / "classifiers_suit.safetensors"
        ph_st = w_dir / "phone_towers.safetensors"
        use_st_cs = cs_st.is_file() and len(w_list) == 6
        use_st_ph = ph_st.is_file() and bool(phone) and len(phone) == 3

        own = ([cs_st] if use_st_cs else w_list + [Path(w) for w in (suitcase_pose or [])])
        own += ([ph_st] if use_st_ph else [Path(w) for w in (phone or [])])
        sizes = {w: w.stat().st_size for w in own if w.exists()}
        cached_own = (sum(max(resident_fraction(w), 0) * s for w, s in sizes.items()) / max(1, sum(sizes.values())))
        self.classifiers_first = bool(packed and use_vlm) and (cached_own >= 0.5 if vlm_first is None else not vlm_first)
        self._vlm_args = (packed, device, real_vlm, cached_own)
        if packed and use_vlm and not self.classifiers_first:
            self._load_packed()

        self.fast_load = fast_load and str(device).startswith("cuda")
        self.fast_inputs = fast_inputs
        self.prefetch = prefetch
        self.suffix_mask = True
        self._pool = self._rpool = None
        if prefetch:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(1)
            if not (GPU_RESIZE and str(device).startswith("cuda")):
                self._rpool = ThreadPoolExecutor(RESIZE_STRIPS)
        self.graph_nets = graph_nets and str(device).startswith("cuda")
        self._trios = None
        self._cascade_graphs: _CascadeGraphs | None = None
        self._plan_cache: dict = {}
        self._p_suitcase = self._p_real = None
        self._map = device if self.fast_load else "cpu"
        self.space = json.loads(Path(space).read_text())
        self.fast = fast and str(device).startswith("cuda")

        self.nets = []
        self.suit_nets = []
        if use_st_cs and self.fast:
            dims_sum = sum(len(v) for v in self.space.values())
            for _ in range(6):
                net = self._new(TrackBNet, self.space)
                for m in net.modules():
                    if isinstance(m, (nn.Conv2d, nn.Linear)):
                        m.to(torch.bfloat16)
                if FUSED_HEADS:
                    net._fused = nn.Linear(768, dims_sum, device=device, dtype=torch.bfloat16)
                self.nets.append(net.to(device).eval())
            for _ in range(len(suitcase_pose or [])):
                snet = self._new(CropNet)
                for m in snet.modules():
                    if isinstance(m, (nn.Conv2d, nn.Linear)):
                        m.to(torch.bfloat16)
                self.suit_nets.append(snet.to(device).eval())
            clf_params = [dict(n.named_parameters()) for n in self.nets]
            suit_params = [dict(n.net.named_parameters()) for n in self.suit_nets]
            with safe_open(str(cs_st), framework="pt", device="cpu") as f:
                for key in f.keys():
                    kind, idx_s, rest = key.split(".", 2)
                    idx = int(idx_s)
                    if kind == "clf":
                        if rest.startswith("_fused.") and not FUSED_HEADS:
                            continue
                        clf_params[idx][rest].data.copy_(f.get_tensor(key), non_blocking=True)
                    elif kind == "suit" and idx < len(suit_params):
                        suit_params[idx][rest].data.copy_(f.get_tensor(key), non_blocking=True)
        else:
            for w in w_list:
                net = self._new(TrackBNet, self.space)
                net.load_state_dict({k: v.float() for k, v in torch.load(w, map_location=self._map).items()})
                self.nets.append(net.to(device).eval())
            for w in suitcase_pose or []:
                snet = self._new(CropNet)
                snet.net.load_state_dict({k: v.float() for k, v in torch.load(w, map_location=self._map).items()})
                self.suit_nets.append(snet.to(device).eval())
            if self.fast:
                for net in self.nets + self.suit_nets:
                    for m in net.modules():
                        if isinstance(m, (nn.Conv2d, nn.Linear)):
                            m.to(torch.bfloat16)
                if FUSED_HEADS:
                    for net in self.nets:
                        net.fuse_heads()

        self._warm_thread = None
        if CONV_WARM and self.fast and str(device).startswith("cuda") and len(self.nets) == 6:
            import threading
            self._warm_thread = threading.Thread(target=self._conv_warm, daemon=True)
            self._warm_thread.start()
        self.gate = json.loads(Path(garage_gate).read_text()) if garage_gate else None
        self.gate_members = 0
        if self.gate is not None:
            self.gate_members, rest = divmod(len(self.gate["coef"]), 768)
            if rest or not 0 < self.gate_members <= len(self.nets):
                raise ValueError(f"garage gate has {len(self.gate['coef'])} weights, not 768 x 1-{len(self.nets)} classifiers")
        self.real_gate = json.loads(Path(real_gate).read_text()) if real_gate else None
        if self.real_gate is not None and len(self.real_gate["coef"]) != 768 * len(self.nets):
            raise ValueError(f"real gate has {len(self.real_gate['coef'])} weights, not 768 x {len(self.nets)}")

        self.phone_nets, self._phone_graphs, self._suit_graphs = [], None, None
        if phone:
            config = SiglipVisionConfig.from_dict(json.loads(Path(phone_config).read_text()))
            if use_st_ph:
                self._ph_src = (config, ph_st)
                for idx in range(3):
                    self.phone_nets.append(self._build_tower(idx) if idx == 0 or not PHONE_LAZY else None)
            else:
                for w in phone:
                    net = self._new(PhoneNet, config)
                    sd = torch.load(w, map_location=self._map)
                    model_keys = set(net.state_dict().keys())
                    mapped = {}
                    for k, v in sd.items():
                        val = (v["q"].half() * v["s"]) if isinstance(v, dict) else v
                        mk = k if k in model_keys else (
                            k.replace("v.", "v.vision_model.", 1)
                            if k.replace("v.", "v.vision_model.", 1) in model_keys
                            else k.replace("v.vision_model.", "v.", 1)
                        )
                        mapped[mk] = val
                    net.load_state_dict(mapped)
                    self.phone_nets.append(net.to(device).half().eval())

        self.real_gate_b17 = json.loads(Path(real_gate_b17).read_text()) if real_gate_b17 else None
        cg_path = Path(cascade_gate) if cascade_gate else (w_dir / "cascade_gate_b18_s0.json")
        self.cascade_gate = json.loads(cg_path.read_text()) if cg_path.is_file() else None
        self.warm_up = warm_up
        if self.classifiers_first:
            self._load_packed()

        self.vocabulary: dict[str, set] | None = None
        self.vlm = self.processor = None
        if use_vlm:
            if packed:
                p_key = "real" if (NO_MAIN_VLM and real_vlm) else "main"
                self.processor = _load_processor(packed[p_key])
                self.vlm, rows, _ = self._packed[p_key]
            else:
                v_name = REAL_VLM_NAME if (NO_MAIN_VLM and real_vlm) else VLM_NAME
                v_rev = REAL_VLM_REVISION if (NO_MAIN_VLM and real_vlm) else VLM_REVISION
                self.processor = AutoProcessor.from_pretrained(v_name, revision=v_rev)
                self.vlm = AutoModelForImageTextToText.from_pretrained(v_name, revision=v_rev,
                                                                        torch_dtype=torch.bfloat16, device_map=device).eval()
                rows = None
            tok = self.processor.tokenizer
            self.answer_ids = {k: [tok.encode(w, add_special_tokens=False)[0] for w in words]
                               for k, (_, words, _) in QUESTIONS.items()}
            if rows is not None:
                self.answer_ids = {k: [rows[i] for i in v] for k, v in self.answer_ids.items()}
        if PATCH_LINEAR and str(device).startswith("cuda"):
            try:
                _linear_patch_embeds(self.vlm, [n for n in self.phone_nets if n is not None])
                self._patched = True
            except Exception as e:  # noqa: BLE001
                print(f"linear patch embeds off ({type(e).__name__}: {e})", flush=True)
        self.backends = {"main": (self.vlm, self.processor, getattr(self, "answer_ids", None))}
        self.belt_mix = belt_mix and not NO_MAIN_VLM
        if use_vlm and real_vlm:
            if NO_MAIN_VLM:
                # Reuse already-loaded 2B processor and model (avoids parsing 11 MB tokenizer.json twice!)
                proc = self.processor
                vlm = self.vlm
                ids = {k: self.answer_ids[k] for k in list(REAL_VLM_FEATURES) + ["driver_safety_belt"]}
            else:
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

    def _conv_warm(self) -> None:
        try:
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.inference_mode(), torch.cuda.stream(side):
                x = torch.zeros((1, 3, INPUT_SIZE[1], INPUT_SIZE[0]), device=self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self.nets[3](x, with_features=True)
                if self.suit_nets:
                    y = torch.zeros((1, 3, SUIT_SIZE[1], SUIT_SIZE[0]), device=self.device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        self.suit_nets[0](y)
            side.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"conv warm-up off ({type(e).__name__}: {e})", flush=True)

    def _join_warm(self) -> None:
        t = getattr(self, "_warm_thread", None)
        if t is not None:
            t.join()
            self._warm_thread = None

    def _build_tower(self, idx: int):
        config, ph_st = self._ph_src
        device = self.device
        net = self._new(PhoneNet, config).to(device).half().eval()
        params = dict(net.named_parameters())
        model_keys = set(params.keys())

        def _map_pk(raw_k: str) -> str:
            if raw_k in model_keys:
                return raw_k
            alt1 = raw_k.replace("v.", "v.vision_model.", 1)
            if alt1 in model_keys:
                return alt1
            alt2 = raw_k.replace("v.vision_model.", "v.", 1)
            return alt2 if alt2 in model_keys else raw_k

        tag = f"p{idx}"
        with safe_open(str(ph_st), framework="pt", device="cpu") as f:
            for key in sorted(f.keys()):
                if key.endswith(".s"):
                    continue
                p_tag, rest = key.split(".", 1)
                if p_tag != tag:
                    continue
                if key.endswith(".q"):
                    base = rest[:-2]
                    q = f.get_tensor(key).to(device, non_blocking=True)
                    sc = f.get_tensor(f"{p_tag}.{base}.s").to(device, non_blocking=True)
                    params[_map_pk(base)].data.copy_(q.half().mul_(sc))
                else:
                    params[_map_pk(rest)].data.copy_(f.get_tensor(key), non_blocking=True)
        if PATCH_LINEAR and str(device).startswith("cuda") and getattr(self, "_patched", False):
            _linear_patch_embeds(None, [net])
        return net

    def _tower(self, idx: int):
        net = self.phone_nets[idx]
        if net is None:
            net = self.phone_nets[idx] = self._build_tower(idx)
        return net

    def _load_packed(self) -> None:
        packed, device, real_vlm, cached_own = self._vlm_args
        if NO_MAIN_VLM and real_vlm:
            self._packed = {"real": build_packed_vlm(packed["real"], device)}
            self.residency = fill_packed([(m, c) for m, _, c in self._packed.values()])
            self._packed["main"] = self._packed["real"]
        else:
            self._packed = {k: build_packed_vlm(packed[k], device) for k in (("main", "real") if real_vlm else ("main",))}
            self.residency = fill_packed([(m, c) for m, _, c in self._packed.values()])
        if self.residency:
            import sys
            cached = sum(self.residency.values()) / len(self.residency)
            print(f"iut: {len(self.residency)} VLM weight chunks, {cached:.0%} in the page cache at load; classifier "
                  f"files {cached_own:.0%}, loaded {'first' if self.classifiers_first else 'after the VLMs'}", file=sys.stderr)

    def _check_ids(self, input_ids, backend: str) -> None:
        emb = self.backends[backend][0].get_input_embeddings()
        if isinstance(emb, CutEmbedding):
            emb.check(input_ids)

    def _new(self, cls, *args):
        if self.fast_load:
            with no_init_weights(), torch.device(self.device):
                return cls(*args)
        return cls(*args)

    def set_prompt(self, prompt: str) -> None:
        self._join_warm()
        schema = prompt[prompt.index("Questions and answer_options:") + len("Questions and answer_options:"):]
        self.vocabulary = {k: {normalize(v) for v in vals} for k, vals in json.loads(schema).items()}
        if self.graph_nets and not isinstance(self.nets[0], _GraphNet):
            import gc
            gc.collect()
            gc.freeze()
            if GPU_RESIZE and self.fast and len(self.nets) == 6 and self._cascade_graphs is None:
                try:
                    with _convnext_flags():
                        self._cascade_graphs = _CascadeGraphs(self.nets, self.device)
                except Exception as e:
                    print(f"cascade CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                    self._cascade_graphs = None
                    torch.cuda.synchronize()
            if self._cascade_graphs is None and TRIO_GRAPHS and self.fast and len(self.nets) in (3, 6) and self._trios is None:
                try:
                    shape = (1, 3, INPUT_SIZE[1], INPUT_SIZE[0])
                    heads = [len(v) for v in self.space.values()]
                    t1 = _TrioGraph(self.nets[:3], shape, self.device, heads)
                    self._trios = (t1, _TrioGraph(self.nets[3:], shape, self.device, heads, t1) if len(self.nets) == 6
                                   else None)
                except Exception as e:
                    print(f"trio CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                    self._trios = None
                    torch.cuda.synchronize()
            try:
                if self._trios is None and self._cascade_graphs is None:
                    self.nets = [_GraphNet(net, (1, 3, INPUT_SIZE[1], INPUT_SIZE[0])) for net in self.nets]
            except Exception as e:
                print(f"CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                self.nets = [n.net if isinstance(n, _GraphNet) else n for n in self.nets]
                torch.cuda.synchronize()
            if SUIT_GRAPHS and self.suit_nets and self._suit_graphs is None:
                try:
                    self._suit_graphs = _SuitGraphs(self.suit_nets, (1, 3, SUIT_SIZE[1], SUIT_SIZE[0]))
                except Exception as e:
                    print(f"suitcase CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                    self._suit_graphs = None
                    torch.cuda.synchronize()
            if PHONE_GRAPHS and self.phone_nets and self._phone_graphs is None:
                try:
                    self._phone_graphs = _PhoneGraphs(self.phone_nets)
                except Exception as e:
                    print(f"phone CUDA graphs off ({type(e).__name__}: {e})", flush=True)
                    self._phone_graphs = None
                    torch.cuda.synchronize()
            gc.unfreeze()
        if self.warm_up and WARM_UP:
            self._warm_up()

    def _warm_up(self) -> None:
        rng = np.random.default_rng(0)
        render = Image.fromarray(rng.integers(0, 256, (RENDER_SIZE[1], RENDER_SIZE[0], 3), dtype=np.uint8))
        photo = Image.fromarray(rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8))
        global GATE_ROUTE
        route, GATE_ROUTE = GATE_ROUTE, (None if WARM_REAL_PATH else GATE_ROUTE)
        try:
            with torch.inference_mode():
                self.predict(render)
                self.predict(photo)
                if self.vlm is not None and not GARAGE_PHONE_ONLY:
                    self._ask_vlm(render)
                    if self.suit_nets:
                        self._suitcase_pose(render)
        finally:
            GATE_ROUTE = route
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()

    @torch.inference_mode()
    def _classify(self, image: Image.Image) -> tuple[dict[str, str], bool, bool]:
        self._p_suitcase = self._p_real = None
        if self._cascade_graphs is not None:
            return self._classify_cascade(image)
        rgb = self._resize_input(image if image.mode == "RGB" else image.convert("RGB"))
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
        if self.fast:
            n = [len(v) for v in self.space.values()]
            flat = torch.cat([torch.cat(feats), torch.cat([q[0] for q in probs])]).cpu()
            feats = list(flat[:768 * len(self.nets)].numpy().reshape(len(self.nets), 768))
            probs = [t[None] for t in torch.split(flat[768 * len(self.nets):], n)]
        return self._gates(feats, probs)

    def _classify_cascade(self, image: Image.Image):
        cg = self._cascade_graphs
        im = image if image.mode == "RGB" else image.convert("RGB")
        sz = im.size
        dims = [len(v) for v in self.space.values()]
        cg.load_image(im)
        cg.g_s1.replay()
        if sz == RENDER_SIZE and CASCADE_1NET_TAU and self.cascade_gate is not None:
            sure1 = self._b18_s0_sure(cg.flat_s1.cpu(), dims)
            if sure1 is not None:
                return sure1, False, False
        cg.g_s2.replay()
        if sz == RENDER_SIZE and self.real_gate_b17 is not None:
            sure3 = self._b17_sure_flat(cg.flat_b17.cpu())
            if sure3 is not None:
                return sure3, False, False
        cg.g_s3.replay()
        flat = cg.flat_6.cpu()
        feats = list(flat[:768 * 6].numpy().reshape(6, 768))
        probs = [t[None] for t in torch.split(flat[768 * 6:], dims)]
        return self._gates(feats, probs)

    def _b18_s0_sure(self, flat1: torch.Tensor, dims: list[int]) -> dict[str, str] | None:
        f1 = flat1[:768].numpy()
        g = self.cascade_gate
        logit = float(f1 @ np.asarray(g["coef"])) + g["intercept"]
        if 1.0 / (1.0 + np.exp(-logit)) >= g["threshold"]:
            return None
        ps = [t.numpy() for t in torch.split(flat1[768:], dims)]
        ans = {k: self._pick(k, p) for k, p in zip(self.space, ps)}
        for (k, _), p in zip(self.space.items(), ps):
            if k.endswith("_head_angle"):
                continue
            par = _parent(k)
            if par is not None and ans[par] != "YES":
                continue
            if float(p.max()) < CASCADE_1NET_TAU:
                return None
        return ans

    def _classify_trios(self, image, rgb):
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
        if self._rpool is None or image.size not in STRIP_SIZES:
            return np.asarray(image.resize(INPUT_SIZE, Image.Resampling.BILINEAR))
        w, h = image.size
        sy = h / INPUT_SIZE[1]
        cuts = [INPUT_SIZE[1] * j // RESIZE_STRIPS for j in range(RESIZE_STRIPS + 1)]
        jobs = [self._rpool.submit(image.resize, (INPUT_SIZE[0], b - a), Image.Resampling.BILINEAR, (0, a * sy, w, b * sy))
                for a, b in zip(cuts, cuts[1:])]
        return np.concatenate([np.asarray(j.result()) for j in jobs])

    def _b17_sure(self, probs, feats) -> dict[str, str] | None:
        f3 = feats[:3]
        if not isinstance(f3[0], np.ndarray):
            return self._b17_sure_flat(torch.cat([torch.cat(f3), torch.cat([q[0] for q in probs])]).cpu())
        return self._b17_sure_np(np.concatenate(f3), [q[0].cpu().numpy() / 3 for q in probs])

    def _b17_sure_flat(self, flat) -> dict[str, str] | None:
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
                continue
            par = _parent(k)
            if par is not None and ans[par] != "YES":
                continue
            if float(m.max()) < B18_SKIP_TAU:
                return None
        return ans

    @staticmethod
    def _suit_rgb(image: Image.Image) -> torch.Tensor:
        im = image if image.mode == "RGB" else image.convert("RGB")
        w, h = im.size
        box = (round(SUIT_BOX[0] * w), round(SUIT_BOX[1] * h), round(SUIT_BOX[2] * w), round(SUIT_BOX[3] * h))
        rgb = np.asarray(im.crop(box).resize(SUIT_SIZE, Image.Resampling.BILINEAR))
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None]

    @torch.inference_mode()
    def _suitcase_pose(self, image: Image.Image) -> str:
        x = self._suit_rgb(image).to(self.device).float() / 255
        x = ((x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)).clamp(-3, 3)
        p = 0
        if self._suit_graphs is not None:
            for y in self._suit_graphs(x):
                p = p + y.float().softmax(1)[0, 1]
        else:
            with _convnext_flags():
                for net in self.suit_nets:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                        p = p + net(x).float().softmax(1)[0, 1]
        return SUIT_CLASSES[int(float(p) / len(self.suit_nets) > 0.5)]

    @staticmethod
    def _phone_rgb(image: Image.Image) -> torch.Tensor:
        im = image if image.mode == "RGB" else image.convert("RGB")
        if im.size != RENDER_SIZE:
            im = im.resize(RENDER_SIZE, Image.Resampling.BILINEAR)
        rgb = np.asarray(im.resize((512, 512), Image.Resampling.BICUBIC))
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None]

    @torch.inference_mode()
    def _phone(self, image: Image.Image, rgb=None, need_emotion: bool = True) -> tuple[str, float]:
        if rgb is not None:
            try:
                rgb = rgb.result()
            except Exception:  # noqa: BLE001
                rgb = None
        x = (self._phone_rgb(image) if rgb is None else rgb).to(self.device).float() / 255
        x = ((x - 0.5) / 0.5).half()
        if self._phone_graphs is not None:
            outs = self._phone_graphs(x, need_emotion)
        else:
            outs = []
            k = len(self.phone_nets)
            for i in range(k):
                net = self._tower(i)
                outs.append(net(x).float().softmax(-1)[0, :, 1])
                if PHONE_SURE and i < k - 1:
                    m = (sum(outs) / len(outs)).cpu()
                    lo = 1.0 - PHONE_SURE
                    if all(min(float(v), 1.0 - float(v)) < lo for v in (m[:2] if need_emotion else m[:1])):
                        return ("YES" if float(m[0]) > PHONE_THRESHOLD else "NO"), float(m[1])
                if PHONE_BOUND and i < k - 1 and (PHONE_BOUND_ANY or i == k - 2) and _phone_settled(sum(outs).cpu(), k, k - 1 - i, need_emotion):
                    break
        p = sum(outs).cpu()
        if len(outs) < len(self.phone_nets):
            k = len(self.phone_nets)
            return ("YES" if float(p[0]) > k * PHONE_THRESHOLD else "NO"), (1.0 if float(p[1]) > k * EMOTION_HAPPY_THRESHOLD else 0.0)
        p = p / len(self.phone_nets)
        return ("YES" if float(p[0]) > PHONE_THRESHOLD else "NO"), float(p[1])

    @torch.inference_mode()
    def _margin(self, image: Image.Image, feature: str, backend: str = "main", x=None, pos=None) -> float:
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
        return {
            k: (v.to(self.device, dtype=torch.bfloat16) if k == "pixel_values"
                else (v.to(self.device) if isinstance(v, torch.Tensor) else v))
            for k, v in x.items()
        }

    def _inputs_shared(self, image: Image.Image, features: list[str], backend: str = "main", cpu: bool = False) -> dict:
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
            except Exception:  # noqa: BLE001
                pass
        cache = vlm(input_ids=first["input_ids"][:, :n], attention_mask=first["attention_mask"][:, :n],
                    pixel_values=first["pixel_values"], image_grid_thw=first["image_grid_thw"],
                    position_ids=pos[features[0]][..., :n], use_cache=True, logits_to_keep=1).past_key_values
        if BATCH_SUFFIX and all(plan["ones"][k] if plan is not None else bool(xs[k]["attention_mask"].all())
                                for k in features):
            try:
                return self._batched_suffixes(vlm, answer_ids, xs, features, pos, n, cache)
            except Exception:  # noqa: BLE001
                cache.crop(n)
        out = {}
        for k in features:
            length = xs[k]["input_ids"].shape[1]
            mask = xs[k]["attention_mask"]
            if self.suffix_mask and (plan["ones"][k] if plan is not None else bool(mask.all())):
                mask = torch.ones(length - n, length, dtype=torch.bool, device=self.device).tril(n)[None, None]
            logits = vlm(input_ids=xs[k]["input_ids"][:, n:], attention_mask=mask,
                         position_ids=pos[k][..., n:], past_key_values=cache,
                         cache_position=torch.arange(n, length, device=self.device), use_cache=True,
                         logits_to_keep=1).logits[0, -1].float()
            a, b = answer_ids[k]
            out[k] = logits[a] - logits[b]
            cache.crop(n)
        return dict(zip(out, torch.stack(list(out.values())).tolist()))

    def _tree_pass(self, vlm, answer_ids, xs, features, pos, n, first) -> dict[str, float]:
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
        ids = [xs[k]["input_ids"][0] for k in features]
        n = min(len(i) for i in ids)
        for i in ids[1:]:
            diff = (i[:n] != ids[0][:n]).nonzero()
            if len(diff):
                n = int(diff[0])
        first = xs[features[0]]
        return n, int((first["input_ids"][0] == vlm.config.image_token_id).nonzero().max()) >= n - 1

    def _prep_group(self, image, features, backend):
        first = self._inputs(image, features[0], backend, True)
        thw_t = tuple(int(v) for v in first["image_grid_thw"][0].tolist())
        ckey = (backend, tuple(features), thw_t)
        cached = self._plan_cache.get(ckey)
        if cached is not None:
            ids_map, mask_map, plan = cached
            xs = {k: {"input_ids": ids_map[k], "attention_mask": mask_map[k],
                      "pixel_values": first["pixel_values"], "image_grid_thw": first["image_grid_thw"]}
                  for k in features}
            return xs, plan
        if len(features) == 1 or not self.fast_inputs:
            xs = {features[0]: first, **{k: self._inputs(image, k, backend, True) for k in features[1:]}}
        else:
            proc = self.backends[backend][1]
            n_tok = int(first["image_grid_thw"][0].prod()) // proc.image_processor.merge_size ** 2
            xs = {features[0]: first}
            for k in features[1:]:
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTIONS[k][0]}]}]
                text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                if text.count(proc.image_token) != 1:
                    xs[k] = self._inputs(image, k, backend, True)
                    continue
                text = text.replace(proc.image_token, "<|placeholder|>" * n_tok, 1).replace("<|placeholder|>", proc.image_token)
                x = proc(text=[text], return_tensors="pt")
                self._check_ids(x["input_ids"], backend)
                x["pixel_values"] = first["pixel_values"]
                x["image_grid_thw"] = first["image_grid_thw"]
                xs[k] = x
        vlm = self.backends[backend][0]
        plan = {"pos": {k: vlm.model.get_rope_index(xs[k]["input_ids"], xs[k]["image_grid_thw"], None,
                                                    xs[k]["attention_mask"])[0] for k in features},
                "ones": {k: bool(xs[k]["attention_mask"].all()) for k in features}, "n": None, "fallback": False}
        if len(features) > 1:
            plan["n"], plan["fallback"] = self._prefix(xs, features, vlm)
        if all(xs[k]["pixel_values"] is first["pixel_values"] for k in features):
            self._plan_cache[ckey] = ({k: xs[k]["input_ids"] for k in features},
                                      {k: xs[k]["attention_mask"] for k in features}, plan)
        return xs, plan

    def _prep_one(self, image, feature, backend):
        x = self._inputs(image, feature, backend, True)
        vlm = self.backends[backend][0]
        return x, vlm.model.get_rope_index(x["input_ids"], x["image_grid_thw"], None, x["attention_mask"])[0]

    def _groups(self, skip, real) -> dict:
        groups = {}
        for k in QUESTIONS:
            if k in self.vocabulary and k not in skip:
                backend = "real" if real and k in REAL_VLM_FEATURES and "real" in self.backends else "main"
                groups.setdefault((backend, k in VIEWS), []).append(k)
        if BELT_FIRST:
            groups = dict(sorted(groups.items(), key=lambda kv: not kv[0][1]))
        return groups

    def _submit(self, image: Image.Image, skip, real):
        mix = None
        fut = {key: self._pool.submit(self._prep_group, image, features, key[0])
               for key, features in self._groups(skip, real).items()}
        if (real and self.belt_mix and "real" in self.backends and "driver_safety_belt" in self.vocabulary
                and not SHARE_BELT_INPUTS):
            mix = self._pool.submit(self._prep_one, image, "driver_safety_belt", "real")
        return fut, mix

    def _upload(self, xs: dict) -> dict:
        out, first = {}, None
        shared = xs[next(iter(xs))]["pixel_values"]
        for k, x in xs.items():
            if first is None:
                first = out[k] = self._to_device(x)
            elif x["pixel_values"] is shared:
                x = {kk: (vv.to(self.device) if kk != "pixel_values" else vv) for kk, vv in x.items()
                     if kk not in ("pixel_values", "image_grid_thw")}
                x["pixel_values"], x["image_grid_thw"] = first["pixel_values"], first["image_grid_thw"]
                out[k] = x
            else:
                out[k] = self._to_device(x)
        return out

    def _ask_vlm(self, image: Image.Image, skip: set[str] = frozenset(), real: bool = False, pre=None,
                 mix=None) -> dict[str, str]:
        out = {}
        for key, features in self._groups(skip, real).items():
            backend = key[0]
            xs = plan = None
            if pre is not None and key in pre:
                try:
                    xs_all, plan_all = pre[key].result()
                    xs_sub = {k: xs_all[k] for k in features if k in xs_all}
                    if len(xs_sub) == len(features):
                        xs = self._upload(xs_sub)
                        plan = plan_all if len(xs_sub) == len(xs_all) else {
                            "pos": {k: plan_all["pos"][k] for k in features},
                            "ones": {k: plan_all["ones"][k] for k in features},
                            "n": None, "fallback": False,
                        }
                except Exception:  # noqa: BLE001
                    xs = plan = None
            try:
                margins = self._shared_margins(image, features, backend, xs, plan)
            except Exception:  # noqa: BLE001
                continue
            for k, m in margins.items():
                words = QUESTIONS[k][1]
                if backend == "real":
                    threshold = REAL_VLM_FEATURES[k]
                elif k == "driver_safety_belt" and NO_MAIN_VLM and BELT_THRESHOLD_2B is not None:
                    threshold = BELT_THRESHOLD_2B
                else:
                    threshold = QUESTIONS[k][2]
                if (k == "driver_safety_belt" and real and self.belt_mix and "real" in self.backends
                        and abs(m - threshold) < BELT_MIX_WINDOW):
                    try:
                        x = pos = None
                        if SHARE_BELT_INPUTS and xs is not None and k in xs:
                            try:
                                self._check_ids(xs[k]["input_ids"].cpu(), "real")
                                x = xs[k]
                                pos = plan["pos"][k].to(self.device) if plan is not None else None
                            except Exception:  # noqa: BLE001
                                x = pos = None
                        elif mix is not None:
                            try:
                                x, pos = mix.result()
                                x, pos = self._to_device(x), pos.to(self.device)
                            except Exception:  # noqa: BLE001
                                x = pos = None
                        m = BELT_MIX[0] * m + BELT_MIX[1] * self._margin(image, k, "real", x, pos)
                        threshold = BELT_MIX[2]
                    except Exception:  # noqa: BLE001
                        pass
                out[k] = words[0] if m > threshold else words[1]
        return out

    def predict(self, image: Image.Image) -> dict[str, Any]:
        self._join_warm()
        if self.vocabulary is None:
            raise RuntimeError("Prompt not set. Call set_prompt() first.")
        fut = mix = rgb = None
        if self._pool is not None and self.phone_nets and image.size != RENDER_SIZE:
            rgb = self._pool.submit(self._phone_rgb, image)
        if self._pool is not None and self.vlm is not None and image.size != RENDER_SIZE:
            fut, mix = self._submit(image, {"driver_phone"} if self.phone_nets else set(), True)
        pred, garage, real = self._classify(image)
        other_size = image.size != RENDER_SIZE
        if other_size and not real and GATE_ROUTE is not None and self._p_real is not None and self._p_real < GATE_ROUTE:
            for f_job in ([rgb, mix] + (list(fut.values()) if fut else [])):
                if f_job is not None:
                    f_job.cancel()
            other_size, fut, mix, rgb = False, None, None, None
        real = real or other_size
        if self._pool is not None and self.vlm is not None and fut is None and (real or (garage and not GARAGE_PHONE_ONLY)):
            fut, mix = self._submit(image, {"driver_phone"} if self.phone_nets and real else set(), real)

        if garage and not real and GARAGE_PHONE_ONLY and self.phone_nets:
            if self._pool is not None and rgb is None:
                rgb = self._pool.submit(self._phone_rgb, image)
            if GARAGE_SUIT_POSE and self.suit_nets and not (
                SUIT_SKIP_P and pred.get("suitcase") == "NO" and self._p_suitcase is not None and self._p_suitcase < SUIT_SKIP_P
            ):
                pred["suitcase_pose"] = self._suitcase_pose(image)
            pred["driver_phone"], _ = self._phone(image, rgb, need_emotion=False)
        elif real or garage:
            if self.suit_nets and not (SUIT_SKIP_P and pred.get("suitcase") == "NO" and self._p_suitcase is not None
                                       and self._p_suitcase < SUIT_SKIP_P):
                pred["suitcase_pose"] = self._suitcase_pose(image)
            skip, p_happy = set(), None
            if self.phone_nets and real:
                pred["driver_phone"], p_happy = self._phone(image, rgb, need_emotion=True)
                skip.add("driver_phone")
                if SKIP_HAPPY_EMOTION and p_happy is not None and p_happy > EMOTION_HAPPY_THRESHOLD:
                    skip.add("driver_emotion")
            if self.vlm is not None:
                pred.update(self._ask_vlm(image, skip, real, fut, mix))
            if p_happy is not None and p_happy > EMOTION_HAPPY_THRESHOLD:
                pred["driver_emotion"] = "HAPPY"
        return {k: v for k, v in pred.items() if k in self.vocabulary and normalize(v) in self.vocabulary[k]}

    def name(self) -> str:
        n = len(self.nets)
        name = (f"IUT_event_horizon: {n}x " if n > 1 else "IUT_event_horizon: ") + "ConvNeXt-T multi-head + "
        name += VLM_NAME if self.vlm is not None else "no VLM"
        return name + (f" + {REAL_VLM_NAME} (real photos)" if "real" in self.backends else "")
