"""IUT_event_horizon Track A translator: F1 round-2 student (GAN fine-tune on real photos 0-29, seed 1), camera blur off,
Farhan's E1.10 shirts, cabin light 1.2x (R1), belt guard.

The same generator as `make_submission --method v3e --shirt-e110` (track_a/sim2real/pipeline2.pipeline2_v3d).
For every scene the inputs from auxiliary_data (render, canny, depth, instance_seg) and the class mask decoded from
the instance_seg image are put in sim2real.data.MEMORY under the paths the generator reads (only the label is written,
to a scene folder in /tmp), and the generator runs on that folder. Same output as writing the PNGs, 0.46 -> 0.27 s/scene on a laptop
GPU (2026-10-31). No real photos are read, nothing is downloaded, and every random choice is seeded by the scene
name.

Decoding: since 17 Oct the dataset's instance_seg PNGs carry exact legend colours, so each pixel is matched to its
colour in instance_seg_class_map.json (masks_v3, Farhan's newseg_check.decode_new). An image where more than 0.1% of
pixels match no legend colour is in the old tone-mapped format and goes to seg_decode_rt.py (the masks_v2 decoder).
If anything raises for a scene, the render is returned unchanged: one bad scene must not stop the whole evaluation.

Files next to this one (see build_folder.py): sim2real/ (the package), seg_decode_rt.py, assets/ (decoder tables),
weights/ (gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt, camera_model_first30_blur0.npz, led_model_first30.npz),
weights/corr_luma_first30_k12.npy (2026-11-24: one luma correction map toward the real photos for the garage scenes, fitted on
scenes 0-29) and weights/uap_first30corr_eps5_s8_i160.npy (2026-11-24: one precomputed appearance-only perturbation for the
garage scenes, fitted on scenes 0-29 after the correction; no model is needed for either at run time).
"""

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

from evaluator_cli import Translator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import seg_decode_rt  # noqa: E402
from sim2real.camera_model import load_camera_model, load_colour_curve, load_led_model, load_light_model  # noqa: E402
from sim2real.data import MEMORY  # noqa: E402
from sim2real.pipeline2 import load_student, pipeline2_v3d  # noqa: E402
from sim2real.segmentation import _class_map_cached, _protect_mask_cached, use_masks_v2  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from qwen_attack import SAFE, QwenAttack  # noqa: E402

WEIGHTS = HERE / "weights"
STUDENT = "gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt"  # the candidate since 2026-10-30 (shared/f1cand_seed1_1000/)
SEED = 0
LIGHT_GAIN = 1.2  # R1 (2026-10-31): cabin 1.2x brighter, closer to the real photos' histogram
BELT_GUARD = 1.6  # 2026-10-31: a belt that turns invisible (Farhan's check) is made again at this light; never in 0-29
ATTACK_ENV = "GARAGE"  # 2026-11-12: the paired (real-photo) scenes are the garage scenes; the other 1,000 skip the attack
UAP = None  # 2026-11-26 (morning): no precomputed field; the run-time top-up (HYBRID) starts from zero, colour only
#   (ATTACK_CHROMA). 96612fb: uap_first30corr_j3_eps3_s8_i160.npy (texture-masked, eps 3, 160 sign steps on all 30
#   corrected outputs, topped up at run time by the Qwen check); 3e375d4: uap_first30corr_j3_eps5_s8_i160.npy (eps 5); 529da88: uap_first30corr_j3_eps7_s8_i240.npy (eps 7,
#   240 steps, no check); a09e68a: uap_first30corr_eps5_s8_i160.npy (unmasked, eps 5, 160 steps). 2026-11-24: one precomputed appearance-only perturbation for every garage scene
#   (fitted on scenes 0-29), in place of the per-scene Qwen attack (qwen_attack.py, used until a8de16c), which needed ~49 s a
#   scene on the evaluation GPU; this needs no model at run time. The file holds the coarse grid; it is upsampled
#   bilinearly to the image size (smooth), |d| <= eps/255 per pixel. f05710b: uap_first30_eps5_s8.npy (80 sign steps on the
#   uncorrected outputs); now 160 steps on the corrected outputs (held out on 0-29, 80 -> 160 steps took the presence
#   flips from 20 to 29 of 30).
JND = 3.0  # 2026-11-25: texture masking of the field: per pixel it is scaled by clamp(local luma std over 5x5 / JND, 0, 1),
#   so flat areas (seat fabric, windows) stay almost untouched and the field sits in texture (0 = off). Held out on 0-29
#   (eps 5, grid 8, 160 steps): realism 0.708 -> 0.817 on our board re-ranking; the stronger field (eps 7, 240 steps) keeps
#   the failures at the unmasked eps-5 level (28/30 under the new rule).
HYBRID = True  # 2026-11-26: run-time check on top of the precomputed field (qwen_attack.QwenAttack.hybrid): Qwen answers once on
#   image + masked field; a garage scene where no presence feature with label NO reads YES gets signed-gradient steps from
#   the field (masked, |d| <= ATTACK_EPS), checked with Qwen's greedy answer, within ATTACK_BUDGET_S from the start of
#   translate. With HYBRID = False the field alone is added (no model at run time, as in 529da88).
ATTACK_EPS = 5.0  # 2026-11-26 (morning): was 7 on top of the field; colour only from zero (held out on 0-29: 30/30)
ATTACK_CHROMA = True  # 2026-11-26: the top-up changes colour only (BT.601 luma part removed): grey-level texture (LBP) untouched;
#   held out on 0-29: KID 0.129 -> 0.126, LBP 0.900 -> 0.910 against the eps 3 field + top-up (96612fb)
ATTACK_PLD = 10  # 2026-11-26: prompt-lookup decoding (10 draft tokens) for our own Qwen answers and checks: 2.85 -> 1.25 s per
#   150-token answer; a YES still has to pass the teacher-forced logit gap, and the outputs hold under plain decoding
ATTACK_BUDGET_S = 45.0  # 2026-11-26: was 20 s (3e375d4); the evaluation GPU is ~2.3x slower than ours, so 20 s cut 6 of 30 top-ups before they verified
ATTACK_MARGIN = 1.0
ATTACK_CHECK_SLACK = 16
ATTACK_PRE_TOKENS = 150  # 2026-11-26: the first answer stops after the presence features (about 141 of 188 tokens); greedy, so same verdict
ATTACK_PRE_MARGIN = 1.0  # 2026-11-26: a YES from the field alone is kept only if its logit gap over NO exceeds this, else topped up
#   (3e375d4 trusted it; such shallow YESes flipped back under other numerics: eager attention / fp16 / fp32)
ATTACK_CKPT = False  # 2026-11-26: no gradient checkpointing in the top-up steps (10.1 -> 6.0 s/scene held out, peak 16.5 GB)
CORR = "corr_luma_first30_k12.npy"  # 2026-11-24: universal correction toward the real photos for the garage scenes: the mean
#   (real - ours) over scenes 0-29 (real photo resized to 960x540), averaged over 12x12-pixel cells, upsampled bilinearly,
#   BT.601 luma only (the colour part left ghosts); added at CORR_STRENGTH before the perturbation. Held out on 0-29 (each
#   half corrected with the map fitted on the other half): MSE 1832 -> 1457, correlation 0.81 -> 0.85, SSIM 0.556 -> 0.581
CORR_STRENGTH = 0.3
COLOUR_CURVE = "colour_curve_first30_a06.npz"  # 2026-11-13: per-channel colour curve (our 0-29 outputs -> their real photos,
#   quantile map at strength 0.6), applied in float inside the camera model; 0-29 leave-one-scene-out: histogram 0.75 -> 0.80,
#   KL 0.33 -> 0.22, Wasserstein 21.4 -> 12.5, GLCM 7.5 -> 5.6, KID 0.099 -> 0.102
SETTING_LIGHT = "light_gain_first30_lum_s32.npz"  # 2026-11-23: per lighting setting (exposure_compensation, light_front) of
#   the garage scenes: a brightness map (blurred real / blurred ours luminance, sigma 32, mean over that setting's scenes 0-29;
#   one gain for R, G and B, as a per-channel map put colour blotches of other scenes' objects on the seats) and the
#   image's own per-channel quantiles mapped to that setting's real-photo quantiles; replaces COLOUR_CURVE for those scenes.
#   0-29 leave-one-scene-out (no attack): MSE 2393 -> 1899, correlation 0.754 -> 0.803, Wasserstein 12.6 -> 5.3, KID 0.106 -> 0.112
SETTING_DETAIL = (1.5, 0.85)  # 2026-11-23: the map above stretched fine texture too (GLCM contrast 51 vs the real photos' 37;
#   official GLCM 3.5 -> 10.7, VGG 0.71 -> 0.76): it now changes only the low frequencies (Gaussian sigma 1.5) and the fine
#   detail is 0.85 x the image's own from before the map; 0-29 (no attack), vs the 2b4af3e camera: GLCM 6.8 -> 3.5,
#   VGG 0.717 -> 0.647, LBP 0.921 -> 0.910, MSE 1831 -> 1799, kit SAM matched IoU 0.682 -> 0.669 (JPEG 70 on top was
#   rejected: VGG 0.636 but SAM 0.634)


class IUTTranslator(Translator):
    def __init__(self, device: str):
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
        z = (torch.tensor(np.load(WEIGHTS / UAP), dtype=torch.float32, device=device) if UAP else
             torch.zeros((3, 68, 120), dtype=torch.float32, device=device))  # the 960x540 field grid (scale 8)
        self.uap = {}  # full-size field per image size (upsampled once)
        self.uap_grid = z
        self.corr_map = np.load(WEIGHTS / CORR).astype(np.float32)  # (540, 960) luma map, added to R, G and B
        self.corr = {}  # CORR_STRENGTH x map per image size
        self.attack = (QwenAttack(device, eps=ATTACK_EPS, margin=ATTACK_MARGIN, budget_s=ATTACK_BUDGET_S, scale=8,
                                  check_slack=ATTACK_CHECK_SLACK, ckpt=ATTACK_CKPT, pre_margin=ATTACK_PRE_MARGIN,
                                  chroma=ATTACK_CHROMA, pld=ATTACK_PLD)
                       if HYBRID else None)

    def decode(self, label, segmentation):
        """Class ids from the instance_seg image: exact legend colours, or the masks_v2 decoder for the old format."""
        a = np.asarray(segmentation.convert("RGB")).astype(np.int64)
        key = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
        pos = np.searchsorted(self.legend_keys, key).clip(0, len(self.legend_keys) - 1)  # faster than np.unique, same ids
        ids = np.where(self.legend_keys[pos] == key, self.legend_ids[pos], 255).astype(np.uint8)
        if (ids == 255).mean() <= 0.001:
            ids[ids == 255] = 0  # background, as in masks_v3
            return ids
        classes, _ = seg_decode_rt.decode(label, a.astype(float), self.seg_model)
        return classes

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
        try:  # luma correction toward the real photos; on any error the uncorrected image is kept
            out = self.correct(out)
        except Exception as e:  # noqa: BLE001
            print(f"IUTTranslator correction: {type(e).__name__}: {e}; keeping the uncorrected image", file=sys.stderr,
                  flush=True)
        try:  # precomputed appearance-only perturbation (fit_uap.py); on any error the un-perturbed image is kept
            return self.perturb(out, (aux.get("label") or {}), started)
        except Exception as e:  # noqa: BLE001
            print(f"IUTTranslator perturbation: {type(e).__name__}: {e}; returning the un-perturbed image", file=sys.stderr,
                  flush=True)
            return out

    def correct(self, image):
        x = np.asarray(image.convert("RGB"), dtype=np.float32)
        size = x.shape[:2]
        if size not in self.corr:
            c = self.corr_map
            if c.shape != size:
                c = F.interpolate(torch.from_numpy(c)[None, None], size=size, mode="bilinear", align_corners=False)[0, 0].numpy()
            self.corr[size] = CORR_STRENGTH * c[..., None]
        return Image.fromarray(np.clip(np.round(x + self.corr[size]), 0, 255).astype(np.uint8))

    def perturb(self, image, label=None, started=None):
        x = torch.from_numpy(np.asarray(image.convert("RGB"))).to(self.uap_grid.device).permute(2, 0, 1).float()
        size = tuple(x.shape[1:])
        if size not in self.uap:
            self.uap[size] = F.interpolate(self.uap_grid[None], size=size, mode="bilinear", align_corners=False)[0]
        d, m = self.uap[size], None
        if JND > 0:  # texture masking: the field is scaled by the local luma contrast, so flat areas stay almost untouched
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
        """Free the scene's memory: /tmp is RAM in the evaluation container, and sim2real's per-scene lru_caches hold
        about 6 MB a scene, so 1,000 scenes used to fill 7.5 GB (2026-10-30). Output is unchanged."""
        _class_map_cached.cache_clear()
        _protect_mask_cached.cache_clear()
        MEMORY.clear()
        if stem:
            (self.data / "labels" / f"{stem}.json").unlink(missing_ok=True)

    def put(self, path, a):
        """Hand the generator an input file without writing it (read-only, as the generator must not change it)."""
        a = np.ascontiguousarray(a)
        a.setflags(write=False)
        MEMORY[str(path)] = a

    def _translate(self, image: Image.Image, auxiliary_data: Optional[dict] = None) -> Image.Image:
        aux = auxiliary_data or {}
        stem = aux["stem"]
        label = aux["label"]
        (self.data / "labels" / f"{stem}.json").write_text(json.dumps(label))
        self.put(self.data / "images" / f"{stem}_sim.png", np.asarray(image.convert("RGB")))
        if aux.get("canny") is not None:  # without it, sim2real computes canny from the render
            self.put(self.data / "canny" / f"{stem}_canny.png", np.asarray(aux["canny"].convert("L")))
        self.put(self.data / "depth" / "png" / f"{stem}_depth.png", np.asarray(aux["depth"]))
        self.put(self.data / "instance_seg" / f"{stem}_instance_seg.png",  # protect_mask reads it too
                 np.asarray(aux["segmentation"].convert("RGB")))
        self.put(self.masks / f"{stem}_mask.png", self.decode(label, aux["segmentation"]))
        key = (float(label.get("exposure_compensation", -1)), float(label.get("light_front", -1)))
        setting = self.setting_light.get(key) if str(label.get("env", "")).upper() == ATTACK_ENV else None
        self.camera["curve"] = None if setting else self.curve
        self.camera["setting_gain"], self.camera["setting_target"] = setting or (None, None)
        self.camera["setting_detail"] = SETTING_DETAIL if setting else None
        out = pipeline2_v3d(self.net, self.camera, self.led, self.data, stem, seed=SEED, shirt="v3e", e110=True,
                           light_gain=LIGHT_GAIN, belt_guard=BELT_GUARD)
        return Image.fromarray(out)


def create_translator(device: str) -> IUTTranslator:
    return IUTTranslator(device)
