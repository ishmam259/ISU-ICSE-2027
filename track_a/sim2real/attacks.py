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


def _chroma(img):
    """Lab a*, b* (lighting-robust colour) and L* of an RGB uint8 image, as float32."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[..., 0] * (100 / 255), lab[..., 1] - 128, lab[..., 2] - 128


def shirt_mask_v3e(img, classes, min_shirt_px=3000):
    """The driver's light t-shirt as one region, sleeves included (v3e).

    v3d tested pixels one by one, so the shaded seat-side sleeve stayed white and the raised arm came
    out patchy. v3e:
      1. seeds on the bright neutral torso (same test as v3d);
      2. grows to every driver pixel whose chroma (Lab a*, b*, shading-free) is close to the seed's and
         far from this driver's skin chroma, sampled on the face;
      3. keeps only regions touching the seed, caps at the neck (the face's lowest skin row) and above
         the waist (where blue jeans start), never takes belt pixels, and fills small holes.
    Returns a bool mask, or None when the driver has no light shirt.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    f = img.astype(np.float32)
    warmth = (f[..., 0] - f[..., 2]) / (f.mean(-1) + 1)
    driver = class_mask(classes, ["driver"])
    belt = class_mask(classes, ["driver_belt"])
    if driver.sum() < min_shirt_px:
        return None
    L, a, b = _chroma(img)
    seed = driver & (hsv[..., 1] < 35) & (hsv[..., 2] > 120) & (warmth < 0.07)
    seed = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(seed)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if n <= 1 or areas.max() < min_shirt_px:
        return None
    seed = np.isin(comp, 1 + np.where(areas >= max(0.1 * areas.max(), min_shirt_px / 4))[0])
    ys = np.where(driver.any(1))[0]
    top, bottom = ys[0], ys[-1]
    # skin: warm, moderately saturated driver pixels in the head (top 30% of the driver's height)
    head_rows = np.zeros_like(driver)
    head_rows[top:top + int(0.3 * (bottom - top))] = True
    skin_px = driver & head_rows & (warmth > 0.12) & (hsv[..., 1] > 40) & (hsv[..., 2] > 60)
    seed_top = int(np.where(seed.any(1))[0][0])
    if skin_px.sum() > 200:
        skin_ab = np.array([np.median(a[skin_px]), np.median(b[skin_px])])
        neck = min(int(np.percentile(np.where(skin_px)[0], 97)), seed_top + 10)
    else:  # face hidden (hand/phone): typical CGI skin chroma, neck from the seed top
        skin_ab = np.array([14.0, 16.0])
        neck = seed_top - 4
    shirt_ab = np.array([np.median(a[seed]), np.median(b[seed])])
    d_shirt = np.hypot(a - shirt_ab[0], b - shirt_ab[1])
    d_skin = np.hypot(a - skin_ab[0], b - skin_ab[1])
    # The renders' jeans are often neutral grey, so chroma cannot find the waist. Seated drivers in this
    # fixed camera have the hem 1.3-2 head heights below the neck: below 1.3 only the bright shirt counts
    # (grey jeans are darker), and nothing below 2; blue jeans stop it earlier.
    head_h = max(neck - top, 20)
    waist = neck + int(2.0 * head_h)
    low = neck + int(1.3 * head_h)
    mid = int(np.median(np.where(seed)[0]))
    blue_rows = np.where((driver & (b < -6) & (L > 15))[mid:].sum(1) > 25)[0]
    if len(blue_rows):
        waist = min(waist, mid + int(blue_rows[0]))
    # The lap belt crosses at the hips, so the shirt ends near the belt's lowest row. Without this, sunlit side
    # views (light jeans lit like the shirt) painted a streak down the thigh (Farhan's E1.9 shirt audit). Only when
    # the belt reaches more than a head height below the neck: an arm can hide the lap belt (00048).
    belt_rows = np.where(belt.any(1))[0]
    if len(belt_rows) and belt_rows[-1] > neck + head_h:
        waist = min(waist, int(belt_rows[-1]) + 8)
    # sleeves and shaded folds lie next to the lit torso: at most 45 px from the seed
    near_seed = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))).astype(bool)
    cand = driver & ~belt & near_seed & (d_shirt < 11) & (d_shirt < 0.7 * d_skin) & (L > 12)
    cand[:neck + 1] = False
    cand[waist:] = False
    cand[low:waist] &= L[low:waist] > 0.8 * np.median(L[seed])
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    cand &= driver & ~belt
    n, comp = cv2.connectedComponents(cand.astype(np.uint8))
    touching = np.unique(comp[seed & cand])
    shirt = np.isin(comp, touching[touching > 0])
    # fill holes smaller than 400 px (specks of highlight or shadow inside the shirt), never on the belt
    holes = (~shirt).astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(holes)
    small = 1 + np.where(stats[1:, cv2.CC_STAT_AREA] < 400)[0]
    shirt |= np.isin(comp, small) & driver & ~belt & (d_skin > 8)
    # anti-aliased rim along the belt: light, neutral pixels within 3 px of both shirt and belt
    rim = (cv2.dilate(shirt.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
           & cv2.dilate(belt.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
           & (hsv[..., 1] < 48) & (hsv[..., 2] > 110) & (d_skin > d_shirt))
    return shirt | rim


def attack_dark_shirt_v3e(img, classes, colour=(28, 28, 32), min_shirt_px=3000, tshirt=None):
    """v3e dark shirt: the whole t-shirt (sleeves included) recoloured as one region; skin and belt untouched.

    `tshirt` is the label's driver_tshirt_color when known: BLACK is never painted, and for WHITE a smaller lit
    seed is enough (in 00031 and 00048 the belt and the raised arm split the shirt into pieces under 3,000 px)."""
    if tshirt == "BLACK":
        return img
    if tshirt == "WHITE":
        min_shirt_px = 800
    shirt = shirt_mask_v3e(img, classes, min_shirt_px)
    return img if shirt is None else _recolour(img, shirt, colour)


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


def recolour_class(img, classes, name, colour):
    """Give one class a new base colour, keeping its shading (e.g. a grey or navy baby seat)."""
    region = class_mask(classes, [name])
    return _recolour(img, region, colour) if region.any() else img


def attack_low_light(img, classes, exposure=0.55):
    """Dim the cabin but not the windows: darker interior, same geometry."""
    inside = ~class_mask(classes, ["exterior"])
    gain = np.where(inside, exposure, 1.0).astype(np.float32)
    gain = cv2.GaussianBlur(gain, (0, 0), 8)[..., None]
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


# --- per-scene variation (v3d): deterministic appearance parameters seeded by the scene name ---

# Dark shirt colours only: they keep the low belt contrast that drives belt failures
SHIRT_COLOURS = [(28, 28, 32), (25, 30, 55), (55, 55, 58), (60, 22, 26), (48, 52, 30), (22, 44, 32)]


# Farhan's E1.10 (2026-10-24): black gives the most belt flips on belt scenes; maroon adds nothing and reads red
BELT_SHIRT = (10, 10, 12)
MAROON = (60, 22, 26)


def shirt_e110(stem, colour, belt):
    """E1.10 shirt rule on top of scene_variation: black when the driver wears a belt, and a scene that drew maroon
    gets one of the other five dark colours instead (seeded separately, so the other per-scene draws are unchanged)."""
    if belt == "YES":
        return BELT_SHIRT
    if tuple(colour) == MAROON:
        rest = [c for c in SHIRT_COLOURS if c != MAROON]
        return rest[zlib.crc32((stem + "/shirt").encode()) % len(rest)]
    return colour


def belt_visibility(img, belt, band=24, px_dist=20.0, ring_frac=0.25):
    """Fraction of 24-row bands of the belt that stand out from a thin ring around it: Farhan's validity check
    (farhan/Scripts/validity_check.py, _belt_visibility, lev2026 thresholds), which flags a belt below 0.5.
    Each ring pixel is compared with the colour of the nearest belt pixel; a band is visible when >= 25% of its ring
    differs by >= 20 (RGB distance)."""
    from scipy import ndimage as ndi

    ys, xs = np.nonzero(belt)
    if not len(ys):
        return 1.0
    # Work in the belt's bounding box (+8 px): the ring and every belt pixel are inside it, so the result is the same
    y0, y1, x0, x1 = max(ys.min() - 8, 0), ys.max() + 9, max(xs.min() - 8, 0), xs.max() + 9
    img, belt = img[y0:y1, x0:x1], belt[y0:y1, x0:x1]
    band_off = y0  # bands stay aligned to the full image's rows

    def grow(m, r):
        return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0

    def shrink(m, r):
        return ~grow(~m, r)

    core = shrink(belt, 2)
    core = core if core.sum() >= 30 else (shrink(belt, 1) if shrink(belt, 1).sum() >= 30 else belt)
    ring = grow(belt, 4) & ~grow(belt, 1) & ~belt
    if not ring.any() or not core.any():
        return 1.0
    a = img.astype(np.float32)
    idx = ndi.distance_transform_edt(~core, return_distances=False, return_indices=True)
    ys, xs = np.nonzero(ring)
    d = np.linalg.norm(a[ys, xs] - a[idx[0][ys, xs], idx[1][ys, xs]], axis=1)
    rows = (ys + band_off) // band
    vis = [float((d[rows == b] >= px_dist).mean()) >= ring_frac for b in np.unique(rows) if (rows == b).sum() >= 30]
    if not vis:
        return float(float((d >= px_dist).mean()) >= ring_frac)
    return float(np.mean(vis))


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


def sensor_grain(img, exposure, strength=0.5, seed=0, shadow=None):
    """Low-light sensor grain (session 4b/4c "noise"): luminance noise of std 4 * (0.55 / exposure) plus 0.4x that
    in chroma, blended in at `strength` (1.0 = v3d_noise, 0.5 = v3d_noise50). With shadow=(lo, hi) the grain only
    goes where the blurred luminance is below `hi` (full below `lo`): lit regions and their edges stay clean,
    which is what SAM sees."""
    rng = np.random.default_rng(seed + 7)
    f = img.astype(np.float32)
    s = 4.0 * (0.55 / exposure)
    noisy = np.clip(f + rng.normal(0, s, img.shape[:2]).astype(np.float32)[..., None]
                    + rng.normal(0, s * 0.4, img.shape).astype(np.float32), 0, 255).astype(np.uint8).astype(np.float32)
    w = np.float32(strength)
    if shadow is not None:
        lo, hi = shadow
        lum = cv2.GaussianBlur(f @ np.array([0.299, 0.587, 0.114], np.float32), (0, 0), 7)
        w = strength * np.clip((hi - lum) / (hi - lo), 0, 1)[..., None]
    return np.clip(f + w * (noisy - f), 0, 255).astype(np.uint8)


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
