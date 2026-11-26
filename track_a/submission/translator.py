"""IUT_event_horizon Track A v2 translator (maximum-realism NO_e110 + shadow-toe detail mask + pre-camera luma correction
+ continuous lighting interpolation + 2D chroma-only fast QwenAttack)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from evaluator_cli import Translator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import seg_decode_rt  # noqa: E402
from sim2real.camera_model import (  # noqa: E402
    interpolate_light_setting, load_camera_model, load_colour_curve, load_led_model, load_light_model,
)
from sim2real.data import MEMORY  # noqa: E402
from sim2real.pipeline2 import load_student, pipeline2_v3d  # noqa: E402
from sim2real.segmentation import _class_map_cached, _protect_mask_cached, use_masks_v2  # noqa: E402
from qwen_attack import SAFE, QwenAttack  # noqa: E402

WEIGHTS = HERE / "weights"
STUDENT = "gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt"
SEED = 0
LIGHT_GAIN = 1.2
BELT_GUARD = 1.6
SHIRT_MODE = None  # Maximum-realism setting (user decision #1): keep original shirt colour (no e110 dark-shirt override)
E110 = False
ATTACK_ENV = "GARAGE"
UAP = None  # Optional: set to "uap_chroma_eps25_s8.npy" once fitted via fit_chroma_uap.py for ~2x fewer top-up steps
JND = 3.0
HYBRID = True
ATTACK_EPS = 5.0
ATTACK_CHROMA = True
ATTACK_PLD = 10
ATTACK_BUDGET_S = 45.0
ATTACK_MARGIN = 1.0
ATTACK_CHECK_SLACK = 12
ATTACK_PRE_TOKENS = 150
ATTACK_PRE_MARGIN = 1.0
ATTACK_CKPT = False
ATTACK_SHRINK = (0.75,)

COLOUR_CURVE = "colour_curve_first30_a06.npz"
SETTING_LIGHT = "light_gain_first30_clean_g082_s32.npz"
SETTING_DETAIL = (1.5, 0.85)
SHADOW_TOE = (12.0, 35.0)  # Preserves flat black shadow blocks (LBP bin 8) in dark exposures
CORR = "corr_luma_first30_clean_c45_k12.npy"
CORR_STRENGTH = 0.22
CORR_STAGE = "before_jpeg"  # Applied inside apply_camera before JPEG 85 (options: "before_target", "before_jpeg", "after")


class IUTTranslator(Translator):
    def __init__(self, device: str, enable_attack: bool | None = None):
        self.device = device
        self.net = load_student(WEIGHTS / STUDENT, device)
        self.camera = load_camera_model(WEIGHTS / "camera_model_first30_blur0.npz")
        self.curve = load_colour_curve(WEIGHTS / COLOUR_CURVE)
        self.setting_light = load_light_model(WEIGHTS / SETTING_LIGHT)
        self.led = load_led_model(WEIGHTS / "led_model_first30.npz")
        self.seg_model = json.loads((seg_decode_rt.OUT / "seg_model.json").read_text())
        legend = json.loads((seg_decode_rt.OUT / "instance_seg_class_map.json").read_text())
        keys = {(c["color_rgb"][0] << 16) | (c["color_rgb"][1] << 8) | c["color_rgb"][2]: c["id"] for c in legend}
        self.legend_keys = np.array(sorted(keys), np.int64)
        self.legend_ids = np.array([keys[k] for k in self.legend_keys], np.uint8)
        self.root = Path(tempfile.mkdtemp(prefix="iut_"))
        self.data = self.root / "data"
        self.masks = self.root / "masks_v2"
        for sub in ("labels", "instance_seg"):
            (self.data / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy(seg_decode_rt.OUT / "instance_seg_class_map.json", self.data / "instance_seg")
        use_masks_v2(self.masks)
        uap_file = (WEIGHTS / UAP) if UAP else None
        z = (torch.tensor(np.load(uap_file), dtype=torch.float32, device=device)
             if (uap_file is not None and uap_file.exists()) else
             torch.zeros((3, 68, 120), dtype=torch.float32, device=device))
        self.uap = {}
        self.uap_grid = z
        self.corr_map = np.load(WEIGHTS / CORR).astype(np.float32)
        self.corr = {}
        use_atk = HYBRID if enable_attack is None else bool(enable_attack)
        self.attack = (QwenAttack(device, eps=ATTACK_EPS, margin=ATTACK_MARGIN, budget_s=ATTACK_BUDGET_S, scale=8,
                                  shrink=ATTACK_SHRINK, check_slack=ATTACK_CHECK_SLACK, ckpt=ATTACK_CKPT,
                                  pre_margin=ATTACK_PRE_MARGIN, chroma=ATTACK_CHROMA, pld=ATTACK_PLD)
                       if use_atk else None)

    def decode(self, label, segmentation):
        a = np.asarray(segmentation.convert("RGB")).astype(np.int64)
        key = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
        pos = np.searchsorted(self.legend_keys, key).clip(0, len(self.legend_keys) - 1)
        ids = np.where(self.legend_keys[pos] == key, self.legend_ids[pos], 255).astype(np.uint8)
        if (ids == 255).mean() <= 0.001:
            ids[ids == 255] = 0
            return ids
        classes, _ = seg_decode_rt.decode(label, a.astype(float), self.seg_model)
        return classes

    def _get_corr(self, size: tuple[int, int]) -> np.ndarray:
        if size not in self.corr:
            c = self.corr_map
            if c.shape != size:
                c = F.interpolate(torch.from_numpy(c)[None, None], size=size, mode="bilinear", align_corners=False)[0, 0].numpy()
            self.corr[size] = (CORR_STRENGTH * c[..., None]).astype(np.float32)
        return self.corr[size]

    def translate(self, image: Image.Image, auxiliary_data: Optional[dict] = None) -> Image.Image:
        started = time.perf_counter()
        aux = auxiliary_data or {}
        try:
            out = self._translate(image, auxiliary_data)
        except Exception as e:  # noqa: BLE001
            print(f"IUTTranslator: {type(e).__name__}: {e}; returning the render", file=sys.stderr, flush=True)
            return image.convert("RGB")
        finally:
            self.cleanup(aux.get("stem"))
        if str((aux.get("label") or {}).get("env", "")).upper() != ATTACK_ENV:
            return out
        if CORR_STAGE == "after":
            try:
                out = self.correct_after(out)
            except Exception as e:  # noqa: BLE001
                print(f"IUTTranslator correction: {type(e).__name__}: {e}; keeping uncorrected", file=sys.stderr, flush=True)
        try:
            return self.perturb(out, (aux.get("label") or {}), started)
        except Exception as e:  # noqa: BLE001
            print(f"IUTTranslator perturbation: {type(e).__name__}: {e}; returning un-perturbed", file=sys.stderr, flush=True)
            return out

    def correct_after(self, image):
        x = np.asarray(image.convert("RGB"), dtype=np.float32)
        return Image.fromarray(np.clip(np.round(x + self._get_corr(x.shape[:2])), 0, 255).astype(np.uint8))

    def perturb(self, image, label=None, started=None):
        x = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).to(self.uap_grid.device).permute(2, 0, 1).float()
        size = tuple(x.shape[1:])
        if size not in self.uap:
            self.uap[size] = F.interpolate(self.uap_grid[None], size=size, mode="bilinear", align_corners=False)[0]
        d, m = self.uap[size], None
        if JND > 0:
            lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None, None]
            m1 = F.avg_pool2d(lum, 5, 1, 2, count_include_pad=False)
            m2 = F.avg_pool2d(lum * lum, 5, 1, 2, count_include_pad=False)
            m = ((m2 - m1 * m1).clamp_min(0).sqrt() / JND).clamp(0, 1)[0]
            d = d * m
        y = (x + d).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        if self.attack is None or m is None:
            return Image.fromarray(y)
        allowed = [k for k in SAFE if str((label or {}).get(k, "")).upper() == "NO"]
        if not allowed:
            return Image.fromarray(y)
        try:
            out, info = self.attack.hybrid(image, self.uap_grid, m, allowed, started, ATTACK_PRE_TOKENS)
            print(f"IUTTranslator hybrid: {json.dumps(info)}", file=sys.stderr, flush=True)
            return out
        except Exception as e:  # noqa: BLE001
            print(f"IUTTranslator hybrid: {type(e).__name__}: {e}; returning image + field", file=sys.stderr, flush=True)
            return Image.fromarray(y)

    def cleanup(self, stem):
        _class_map_cached.cache_clear()
        _protect_mask_cached.cache_clear()
        MEMORY.clear()
        if stem:
            (self.data / "labels" / f"{stem}.json").unlink(missing_ok=True)
        for k in ("pre_corr", "shadow_toe", "setting_gain", "setting_target", "setting_detail"):
            self.camera.pop(k, None)

    def put(self, path, a):
        a = np.ascontiguousarray(a)
        a.setflags(write=False)
        MEMORY[str(path)] = a

    def _translate(self, image: Image.Image, auxiliary_data: Optional[dict] = None) -> Image.Image:
        aux = auxiliary_data or {}
        stem = aux["stem"]
        label = aux["label"]
        (self.data / "labels" / f"{stem}.json").write_text(json.dumps(label))
        rgb = np.asarray(image.convert("RGB"))
        self.put(self.data / "images" / f"{stem}_sim.png", rgb)
        if aux.get("canny") is not None:
            self.put(self.data / "canny" / f"{stem}_canny.png", np.asarray(aux["canny"].convert("L")))
        self.put(self.data / "depth" / "png" / f"{stem}_depth.png", np.asarray(aux["depth"]))
        self.put(self.data / "instance_seg" / f"{stem}_instance_seg.png",
                 np.asarray(aux["segmentation"].convert("RGB")))
        self.put(self.masks / f"{stem}_mask.png", self.decode(label, aux["segmentation"]))

        is_garage = str(label.get("env", "")).upper() == ATTACK_ENV
        setting = (interpolate_light_setting(self.setting_light,
                                             float(label.get("exposure_compensation", 0.0)),
                                             float(label.get("light_front", 0.0)))
                   if is_garage else None)
        self.camera["curve"] = None if setting else self.curve
        self.camera["setting_gain"], self.camera["setting_target"] = setting or (None, None)
        self.camera["setting_detail"] = SETTING_DETAIL if setting else None
        self.camera["shadow_toe"] = SHADOW_TOE if setting else None
        self.camera["pre_corr_stage"] = CORR_STAGE
        self.camera["pre_corr"] = self._get_corr(rgb.shape[:2]) if (is_garage and CORR_STAGE in ("before_target", "before_jpeg")) else None

        out = pipeline2_v3d(self.net, self.camera, self.led, self.data, stem, seed=SEED, shirt=SHIRT_MODE, e110=E110,
                            light_gain=LIGHT_GAIN, belt_guard=BELT_GUARD)
        return Image.fromarray(out)


def create_translator(device: str) -> IUTTranslator:
    return IUTTranslator(device)
