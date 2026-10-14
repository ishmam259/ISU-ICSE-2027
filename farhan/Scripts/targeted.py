"""V1.0 targeted appearance edits (PLAN V1 §4, V1.0). Applied to the render, then camera_v2 runs last (the sensor).

Families (each a separate flag, scored separately):
  shade   (a) rear-cabin + baby-seat/suitcase zone shading: luminance falls off with depth toward the rear of the cabin
              (front seats occlude the cabin light) plus a soft occluder shadow over the baby seat and suitcase.
              Exterior (windows) untouched.
  glare   (b) light on small objects: a specular highlight on phones, can, bottle and suitcase from the window side
              (left objects lit from the left window, right objects from the right) + phone screen glow.
  fabric  (c) baby-seat fabric: a woven texture modulating luminance inside the baby-seat mask (hue kept).
Guards (PLAN V1 §3.3), measured against camera_v2(render) with the same seed:
  mask check (edge_corr/contrast_keep >= calibrated tau), relative visibility floor (object luminance >= 0.5 x ref),
  belt guard (driver_seatbelt contrast_keep >= 0.9). Any failure -> fall back to camera_v2 for that scene.
Belt-contrast edits do not exist here (Farhan's rule); edits never touch the belt mask directly.
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ISU_DATA", ROOT / "Raw Dataset Collection" / "V0" / "base"))
MASKS = Path(os.environ.get("ISU_MASKS", ROOT / "Processed Dataset" / "masks_v2"))

DRIVER, BELT, PHONE_CO, BOTTLE, CAN, SUITCASE, BABY_SEAT, BABY, DRIVER_PHONE, EXTERIOR = 1, 5, 9, 10, 11, 12, 13, 14, 15, 18
SMALL = (PHONE_CO, BOTTLE, CAN, SUITCASE, DRIVER_PHONE)


def _blur(a, r):
    if r <= 0:
        return a
    im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255


def _luma(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def load_aux(stem):
    mask = np.asarray(Image.open(MASKS / f"{stem}_mask.png"))
    depth = np.asarray(Image.open(DATA / "depth" / "png" / f"{stem}_depth.png")).astype(np.float32)
    return mask, depth


def shade(a, mask, depth, s):
    """Rear-cabin falloff with depth + soft occluder shadow on baby seat / suitcase. a: float RGB 0..1."""
    inside = mask != EXTERIOR
    d = depth.copy()
    lo, hi = np.percentile(d[inside], 20), np.percentile(d[inside], 95)
    w = np.clip((d - lo) / max(hi - lo, 1), 0, 1) * inside           # 0 front .. 1 rear of cabin
    occl = np.isin(mask, [BABY_SEAT, SUITCASE, BABY]).astype(np.float32)
    occl = _blur(occl, 18)                                            # soft-edged shadow, larger than the objects
    f = 1 - s * (0.6 * _blur(w, 10) + 0.6 * occl)
    return a * np.clip(f, 0.35, 1)[..., None]


def glare(a, mask, s):
    """Specular highlight on small objects, lit from the nearer window, + phone screen glow."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    add = np.zeros((h, w), np.float32)
    tint = np.zeros((h, w, 3), np.float32)
    for c in SMALL:
        m = mask == c
        if m.sum() < 60:
            continue
        ys, xs = np.nonzero(m)
        cy, cx = ys.mean(), xs.mean()
        hy, hx = max(ys.std(), 2), max(xs.std(), 2)
        side = -1 if cx < w / 2 else 1                                # highlight toward the nearer window
        gy, gx = cy - 0.6 * hy, cx + side * 0.6 * hx
        spot = np.exp(-(((yy - gy) / (0.8 * hy)) ** 2 + ((xx - gx) / (0.8 * hx)) ** 2))
        add += spot * m
        if c in (PHONE_CO, DRIVER_PHONE):                              # screen glow: cool, uniform
            tint[m] += np.array([0.75, 0.85, 1.0], np.float32) * 0.5
    add = np.clip(add, 0, 1)
    a = a + s * add[..., None] * (1 - a)
    return np.clip(a + s * 0.4 * tint * (1 - a), 0, 1)


def fabric(a, mask, s, seed):
    """Woven fabric texture inside the baby seat: luminance modulation, hue kept."""
    m = mask == BABY_SEAT
    if m.sum() < 500:
        return a
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(seed)
    weave = 0.5 * np.sin(xx * 1.9 + yy * 0.35) + 0.5 * np.sin(yy * 1.7 - xx * 0.3)
    grain = _blur(rng.random((h, w)).astype(np.float32), 1.2) - 0.5
    pat = 0.6 * weave + 1.4 * grain
    f = 1 + s * pat * _blur(m.astype(np.float32), 1.5)
    return a * f[..., None]


def shirt(a, mask, s):
    """Dark clothing (Lev 2026-10-03: clothing colour may change). No shirt mask exists, so the shirt = driver pixels
    within 60 px of the belt whose colour is close to the median colour there; darkened toward near-black, hue kept.
    The belt (its own class) is never touched."""
    belt, drv = mask == BELT, mask == DRIVER
    if belt.sum() < 50 or drv.sum() < 500:
        return a
    near = (_blur(belt.astype(np.float32), 20) > 0.01) & drv
    if near.sum() < 100:
        return a
    ref = np.median(a[near], axis=0)
    dist = np.abs(a - ref).sum(-1)
    m = drv & (dist < 0.25)
    m = _blur(m.astype(np.float32), 1.5)
    return a * (1 - s * m)[..., None]


FAMILIES = {"shade": lambda a, m, d, s, seed: shade(a, m, d, s),
            "glare": lambda a, m, d, s, seed: glare(a, m, s),
            "fabric": lambda a, m, d, s, seed: fabric(a, m, s, seed),
            "shirt": lambda a, m, d, s, seed: shirt(a, m, s)}


def apply(render, stem, edits, seed):
    """edits: {family: strength}. Returns the edited render (before the camera model)."""
    mask, depth = load_aux(stem)
    a = np.asarray(render.convert("RGB"), dtype=np.float32) / 255
    for fam, s in edits.items():
        if s:
            a = FAMILIES[fam](a, mask, depth, s, seed)
    return Image.fromarray(np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)), mask


def guard(ref, out, mask, belt_min=0.9, skip_floor=()):
    """PLAN V1 §3.3 checks 1, 3, 4 against camera_v2(render). Returns (ok, reason).
    belt_min: belt contrast_keep floor (0.9 = PLAN V1; a shirt edit may need a lower floor, Farhan/Ishmam decide).
    skip_floor: classes exempt from the luminance floor (the driver, when the edit darkens their clothing)."""
    import sys
    sys.path.insert(0, str(ROOT / "Scripts"))
    from validity_check import check, TAU
    r = check(ref, out, mask, tau=TAU)
    if not r["pass"]:
        return False, f"mask check: {r['worst']}"
    belt = r["objects"].get("driver_seatbelt")
    if belt and belt["contrast_keep"] < belt_min:
        return False, f"belt guard: contrast_keep {belt['contrast_keep']}"
    lr, lo = _luma(np.asarray(ref, np.float32)), _luma(np.asarray(out, np.float32))
    for c in (DRIVER, BELT, PHONE_CO, BOTTLE, CAN, SUITCASE, BABY_SEAT, BABY, DRIVER_PHONE):
        if c in skip_floor:
            continue
        m = mask == c
        if m.sum() >= 150 and lo[m].mean() < 0.5 * lr[m].mean():
            return False, f"visibility floor: class {c} {lo[m].mean():.0f} < 0.5 x {lr[m].mean():.0f}"
    return True, ""


class TargetedState:
    fallbacks = []


def make_translator(camera, edits, ref_camera=None, belt_min=0.9):
    """camera: a CameraMatchTranslator (camera_v2), or a function seed -> camera (V1.2 per-scene exposure).
    edits: {family: strength}, or a function seed -> edits (V1.2 per-scene variation).
    Returns a translate(image, aux) function with fallback.
    ref_camera (default: camera) is what the guards compare against and what a failing scene falls back to; V1.1's
    low-light variant runs its own camera but is still checked against camera_v2."""
    ref_camera = ref_camera or camera
    assert not callable(ref_camera) or hasattr(ref_camera, "translate"), "ref_camera must be fixed"

    def translate(image, auxiliary_data=None):
        stem = (auxiliary_data or {}).get("stem", "")
        seed = int(stem[-5:]) if stem[-5:].isdigit() else 0
        ref = ref_camera.translate(image, {"stem": stem})
        try:
            edited, mask = apply(image, stem, edits(seed) if callable(edits) else edits, seed)
        except FileNotFoundError:
            TargetedState.fallbacks.append((stem, "no mask/depth"))
            return ref
        cam = camera if hasattr(camera, "translate") else camera(seed)
        out = cam.translate(edited, {"stem": stem})
        e = edits(seed) if callable(edits) else edits
        ok, why = guard(ref, out, mask, belt_min=belt_min, skip_floor=(DRIVER,) if e.get("shirt") else ())
        if not ok:
            TargetedState.fallbacks.append((stem, why))
            return ref
        return out
    return translate
