"""Appearance-only edits that induce VLM failures.

None of these move, add or remove anything, so the labels stay valid. Input-side attacks run
before diffusion, so it renders them realistically; lighting runs after diffusion, so
diffusion cannot undo it.
"""

import zlib

import cv2
import numpy as np

from .segmentation import class_mask


def _recolour(img, region, target_rgb):
    """Give `region` a new base colour while keeping its shading (relative luminance)."""
    out = img.astype(np.float32)
    lum = out.mean(-1)
    ref = np.median(lum[region]) if region.any() else 1.0
    shade = np.clip(lum / max(ref, 1.0), 0.3, 1.6)[..., None]
    new = np.clip(np.asarray(target_rgb, np.float32) * shade, 0, 255)
    soft = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 1.5)[..., None]
    return (soft * new + (1 - soft) * out).astype(np.uint8)


def attack_dark_shirt(img, classes, colour=(28, 28, 32), max_warmth=0.07, min_shirt_px=3000):
    """Driver's light t-shirt becomes dark, so the dark seat belt loses contrast. Skin is never touched.

    Clothing colour may change (organiser ruling); the belt keeps its place, shape and visibility.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    f = img.astype(np.float32)
    warmth = (f[..., 0] - f[..., 2]) / (f.mean(-1) + 1)
    # The white shirt is neutral (R ~ B); skin is warm (R > B) even where it is pale and brightly lit,
    # which a saturation test alone misses (it painted the lit far arm)
    neutral = warmth < max_warmth
    driver = class_mask(classes, ["driver"])
    belt = class_mask(classes, ["driver_belt"])
    # White shirt: saturation ~8, value ~180. CGI skin is also pale but saturation ~60
    shirt = driver & (hsv[..., 1] < 35) & (hsv[..., 2] > 120) & neutral
    shirt = cv2.morphologyEx(shirt.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(shirt)
    areas = stats[1:, cv2.CC_STAT_AREA]
    # No light shirt (the driver already wears a dark one): leave the image alone instead of
    # recolouring stray highlights on jeans or hair
    if n <= 1 or areas.max() < min_shirt_px:
        return img
    # The belt can split the shirt in two: keep every sizeable piece, drop specks such as teeth
    keep = areas >= max(0.1 * areas.max(), min_shirt_px / 4)
    shirt = np.isin(comp, 1 + np.where(keep)[0]).astype(np.uint8)
    # Grow into the anti-aliased shirt edges (they miss the colour test and leave a bright halo),
    # staying on the driver, off the belt itself and off warm skin pixels
    grown = cv2.dilate(shirt, np.ones((5, 5), np.uint8)).astype(bool)
    near_driver = cv2.dilate(driver.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # Belt-labelled pixels that are light and neutral are anti-aliased shirt, not belt (the belt is dark)
    belt_halo = belt & (hsv[..., 1] < 35) & (hsv[..., 2] > 120) & neutral
    shirt = grown & near_driver & (warmth < 2 * max_warmth) & (~belt | belt_halo)
    # Shaded shirt next to the belt is a little more saturated: take light, strictly neutral driver
    # pixels up to 7 px from the shirt (|R - B| small rules out both skin and blue jeans)
    near_shirt = cv2.dilate(shirt.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    outline = near_shirt & driver & (np.abs(warmth) < max_warmth) & (hsv[..., 1] < 60) & (hsv[..., 2] > 100)
    # Right along the belt the shaded shirt is also slightly warm (saturation ~40, skin ~60); the arm
    # never lies along the belt, so take light pixels there regardless of hue
    by_belt = cv2.dilate(belt.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    belt_edge = near_shirt & by_belt & (driver | belt) & (hsv[..., 1] < 48) & (hsv[..., 2] > 110)
    return _recolour(img, shirt | outline | belt_edge, colour)


def attack_suitcase_camo(img, classes):
    """Suitcase takes the median seat colour, so it blends into the back seat."""
    suitcase = class_mask(classes, ["suitcase"])
    seat = class_mask(classes, ["seat"])
    if not suitcase.any() or not seat.any():
        return img
    return _recolour(img, suitcase, np.median(img[seat], axis=0))


def attack_babyseat_camo(img, classes):
    """Baby seat takes the median seat colour (shape and orientation stay protected)."""
    baby_seat = class_mask(classes, ["baby_seat"])
    seat = class_mask(classes, ["seat"])
    if not baby_seat.any() or not seat.any():
        return img
    return _recolour(img, baby_seat, np.median(img[seat], axis=0))


def attack_low_light(img, classes, exposure=0.55):
    """Dim the cabin but not the windows: darker interior, same geometry."""
    inside = ~class_mask(classes, ["exterior"])
    gain = np.where(inside, exposure, 1.0).astype(np.float32)
    gain = cv2.GaussianBlur(gain, (0, 0), 8)[..., None]
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


# --- per-scene variation (v3d): deterministic appearance parameters seeded by the scene name ---

# Dark shirt colours only: they keep the low belt contrast that drives belt failures
SHIRT_COLOURS = [(28, 28, 32), (25, 30, 55), (55, 55, 58), (60, 22, 26), (48, 52, 30), (22, 44, 32)]


def scene_variation(stem):
    """Shirt colour, cabin light level, left/right falloff and colour temperature for one scene."""
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    return {
        "shirt": SHIRT_COLOURS[int(rng.integers(len(SHIRT_COLOURS)))],
        "exposure": float(rng.uniform(0.45, 0.70)),
        "temperature": float(rng.uniform(-1.0, 1.0)),
        "side_light": float(rng.uniform(-0.3, 0.3)),
    }


def varied_light(img, classes, var):
    """Low light with a per-scene level, a left/right falloff and a colour temperature."""
    h, w = img.shape[:2]
    inside = ~class_mask(classes, ["exterior"])
    side = 1.0 + var["side_light"] * (np.linspace(-1, 1, w)[None, :].repeat(h, 0))
    gain = np.where(inside, var["exposure"] * side, 1.0).astype(np.float32)
    gain = cv2.GaussianBlur(gain, (0, 0), 8)[..., None]
    t = var["temperature"]
    wb = np.array([1 + 0.06 * t, 1.0, 1 - 0.06 * t], np.float32)
    return np.clip(img.astype(np.float32) * gain * wb, 0, 255).astype(np.uint8)


# suitcase_camo makes a fixed feature (suitcase) hard to see and adds no failures: v3d no longer uses it.
# suitcase_blend is suitcase_camo plus unprotecting the suitcase, so diffusion re-renders it
# as seat-like fabric instead of only changing its flat colour.
INPUT_ATTACKS = {
    "dark_shirt": attack_dark_shirt,
    "suitcase_camo": attack_suitcase_camo,
    "suitcase_blend": attack_suitcase_camo,
    "babyseat_camo": attack_babyseat_camo,
}
OUTPUT_ATTACKS = {"low_light": attack_low_light}
UNPROTECT = {"suitcase_blend": ["suitcase"]}
ATTACKS = list(INPUT_ATTACKS) + list(OUTPUT_ATTACKS)

# Named attack sets used in the experiments
ATTACK_SETS = {
    "none": [],
    "v1": ["dark_shirt", "suitcase_camo", "low_light"],
    "v2": ["dark_shirt", "suitcase_blend", "babyseat_camo", "low_light"],
    "v3": ["low_light", "dark_shirt", "babyseat_camo"],
    "v3d": ["dark_shirt"],  # plus per-scene variation, applied by pipeline2_v3d
}
