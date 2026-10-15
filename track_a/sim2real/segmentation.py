"""Class masks from the instance_seg PNGs, ControlNet control maps and protection masks."""

import functools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .data import load_sim

# The instance_seg PNGs use two palettes, neither matching readme_assets/instance_seg_legend.json.
# These colours were matched against the scene labels (100% agreement on the 60 paired scenes).
SEG_PALETTES = {
    "A": {
        "interior": [(165, 165, 231)], "exterior": [(159, 195, 219)],
        "seat": [(183, 129, 69), (183, 129, 75)], "driver": [(243, 147, 153), (249, 147, 153)],
        "driver_belt": [(243, 171, 135), (243, 177, 135)], "suitcase": [(159, 207, 225)],
        "baby_seat": [(237, 141, 189)], "baby": [(129, 195, 177)],
        "phone_codriver": [(225, 123, 153)], "cola_bottle": [(225, 177, 123), (225, 183, 123)],
        "cola_can": [(153, 213, 195)],
    },
    "B": {
        "interior": [(87, 93, 183), (93, 93, 183)], "exterior": [(63, 135, 171), (69, 135, 171)],
        "seat": [(105, 63, 15), (105, 63, 21)], "driver": [(201, 57, 69)],
        "driver_belt": [(195, 105, 15), (195, 105, 21)], "suitcase": [(57, 153, 177)],
        "baby_seat": [(183, 51, 129)], "baby": [(15, 135, 111)],
        "phone_codriver": [(165, 39, 81)], "cola_bottle": [(177, 117, 3)],
        "cola_can": [(45, 159, 135)],
    },
}
SEG_CLASSES = list(SEG_PALETTES["A"])
PALETTE_CLASSES = list(SEG_CLASSES)  # the classes the palettes cover
# The palettes above only fit the 60 paired scenes: the 1,000 synthetic scenes are tone-mapped at other exposures
# and decode wrongly (no driver in most of them). Farhan's decoder (farhan/Scripts/seg_decode.py, AgX model, its
# "masks_v2") gets all 1,060 right; use_masks_v2() switches class_map to its <stem>_mask.png files. Its extra
# classes are appended here so the first 11 indices stay as they were.
SEG_CLASSES += ["driver_phone", "passenger_codriver", "codriver_belt", "passenger_rear_left", "rear_left_belt",
                "passenger_rear_right", "rear_right_belt"]
_V2_NAMES = {"car_interior": "interior", "driver_seatbelt": "driver_belt", "codriver_seatbelt": "codriver_belt",
             "rear_left_seatbelt": "rear_left_belt", "rear_right_seatbelt": "rear_right_belt"}
MASKS_V2_DIR = None


def use_masks_v2(masks_dir):
    """Decode classes from Farhan's masks_v2 (<stem>_mask.png, ids in instance_seg_class_map.json order).
    Pass None to go back to the palette decoder (v3d's behaviour)."""
    global MASKS_V2_DIR
    MASKS_V2_DIR = None if masks_dir is None else Path(masks_dir)
    _class_map_cached.cache_clear()
    _protect_mask_cached.cache_clear()


@functools.lru_cache(maxsize=4)
def _v2_lookup(data_dir):
    names = [c["name"] for c in json.loads((Path(data_dir) / "instance_seg" / "instance_seg_class_map.json").read_text())]
    lut = np.full(256, -1, np.int64)
    for i, n in enumerate(names):
        n = _V2_NAMES.get(n, n)
        if n in SEG_CLASSES:
            lut[i] = SEG_CLASSES.index(n)
    return lut
# Label-critical regions that diffusion must not repaint. The suitcase was added for v3d: it is a fixed
# feature, and repainting it (v3c) made it blend into the seat
PROTECTED_CLASSES = ("driver_belt", "baby_seat", "baby", "phone_codriver", "cola_bottle", "cola_can", "suitcase")


def _seg_image(data_dir, stem):
    return np.asarray(Image.open(Path(data_dir) / "instance_seg" / f"{stem}_instance_seg.png").convert("RGB"))


def load_canny(data_dir, stem):
    path = Path(data_dir) / "canny" / f"{stem}_canny.png"
    if path.exists():
        return np.asarray(Image.open(path).convert("L"))
    return cv2.Canny(cv2.cvtColor(load_sim(data_dir, stem), cv2.COLOR_RGB2GRAY), 100, 200)


def load_depth(data_dir, stem):
    """Provided depth is distance (near = dark) with salt noise; ControlNet wants near = bright."""
    d = np.asarray(Image.open(Path(data_dir) / "depth" / "png" / f"{stem}_depth.png")).astype(np.float32)
    d = cv2.medianBlur(d, 5)
    lo, hi = np.percentile(d, [1, 95])
    d = np.clip((d - lo) / max(hi - lo, 1.0), 0, 1)
    return ((1.0 - d) * 255).astype(np.uint8)


@functools.lru_cache(maxsize=2048)
def _class_map_cached(data_dir, stem):
    if MASKS_V2_DIR is not None:
        ids = np.asarray(Image.open(MASKS_V2_DIR / f"{stem}_mask.png"))
        out = _v2_lookup(data_dir)[ids]
        out.setflags(write=False)
        return out
    seg = _seg_image(data_dir, stem)
    # Classify each unique colour once (a few thousand) instead of every pixel
    packed = (seg[..., 0].astype(np.int32) << 16) | (seg[..., 1].astype(np.int32) << 8) | seg[..., 2]
    uniq, inv = np.unique(packed.ravel(), return_inverse=True)
    ucol = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], -1).astype(np.float32)
    # Palette choice: mean distance to the nearest palette colour over a pixel subsample
    sample_idx = inv[::97]
    scores = {}
    for name, pal in SEG_PALETTES.items():
        cols = np.array([c for cl in PALETTE_CLASSES for c in pal[cl]], np.float32)
        scores[name] = np.linalg.norm(ucol[:, None] - cols[None], axis=-1).min(1)[sample_idx].mean()
    pal = SEG_PALETTES[min(scores, key=scores.get)]
    cols = np.array([c for cl in PALETTE_CLASSES for c in pal[cl]], np.float32)
    owner = np.array([i for i, cl in enumerate(PALETTE_CLASSES) for _ in pal[cl]])
    dist = np.linalg.norm(ucol[:, None] - cols[None], axis=-1)
    ucls = owner[dist.argmin(-1)]
    ucls[dist.min(-1) > 40] = -1
    out = ucls[inv].reshape(seg.shape[:2])
    out.setflags(write=False)
    return out


def class_map(data_dir, stem):
    """Per-pixel index into SEG_CLASSES (nearest palette colour), -1 if nothing is close. Cached."""
    return _class_map_cached(str(data_dir), stem)


def class_mask(classes, names):
    return np.isin(classes, [SEG_CLASSES.index(n) for n in names])


@functools.lru_cache(maxsize=2048)
def _protect_mask_cached(data_dir, stem, max_area, min_pixels, feather):
    seg = _seg_image(data_dir, stem)
    q = seg.astype(np.int32) // 6
    packed = ((q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2]).ravel()  # 1-D unique is much faster
    _, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
    small = (counts >= min_pixels) & (counts <= max_area * packed.shape[0])
    mask = small[inv].reshape(seg.shape[:2]) | class_mask(class_map(data_dir, stem), PROTECTED_CLASSES)
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    out = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), feather)
    out.setflags(write=False)
    return out


def protect_mask(data_dir, stem, classes=None, max_area=0.025, min_pixels=300, feather=3):
    """Soft mask (1 = keep synthetic pixels): label-critical classes plus any other small region. Cached.

    `classes` is accepted for backward compatibility; the class map is looked up (cached) internally.
    """
    return _protect_mask_cached(str(data_dir), stem, max_area, min_pixels, feather)
