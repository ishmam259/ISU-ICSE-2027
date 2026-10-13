"""Appearance-only edits that induce VLM failures.

None of these move, add or remove anything, so the labels stay valid. Input-side attacks run
before diffusion, so it renders them realistically; lighting runs after diffusion, so
diffusion cannot undo it.
"""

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


def attack_dark_shirt(img, classes, colour=(28, 28, 32)):
    """Driver's light t-shirt becomes near black, so the dark seat belt loses contrast."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    driver = class_mask(classes, ["driver"])
    # White shirt: saturation ~8, value ~180. CGI skin is also pale but saturation ~60,
    # so a tight saturation limit keeps the face out
    shirt = driver & (hsv[..., 1] < 35) & (hsv[..., 2] > 120)
    shirt = cv2.morphologyEx(shirt.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(shirt)
    if n <= 1:
        return img
    # The belt can split the shirt in two: keep every sizeable piece, drop specks such as teeth
    areas = stats[1:, cv2.CC_STAT_AREA]
    shirt = np.isin(comp, 1 + np.where(areas >= 0.1 * areas.max())[0]).astype(np.uint8)
    # Grow into the anti-aliased shirt edges (they miss the colour test and leave a bright halo),
    # staying on the driver and off the belt itself
    grown = cv2.dilate(shirt, np.ones((5, 5), np.uint8)).astype(bool)
    near_driver = cv2.dilate(driver.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    shirt = grown & near_driver & ~class_mask(classes, ["driver_belt"])
    return _recolour(img, shirt, colour)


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
}
