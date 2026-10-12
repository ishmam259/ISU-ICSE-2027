"""V0.3 edit ladder (PLAN V0, V0.3): valid appearance edits vs deliberately invalid structural edits.

Valid edits change appearance only (a validity check must NOT flag them). Invalid edits change scene structure using
the decoded masks (masks_v1): a validity check SHOULD flag them. Used to calibrate tau_SAM and our own checks.
Also the "imperceptible" perturbations used to measure how often the VLM flips by chance.

  python Scripts/v03_edits.py --stems sample_00001 sample_00023 --out <dir>   # local preview
Library use: EDITS (name -> fn(img, mask) -> img or None when not applicable).
"""
import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2
except ImportError:  # local preview without opencv: inpainting falls back to a blurred fill
    cv2 = None

# class ids (instance_seg_class_map.json)
DRIVER, DRIVER_BELT, PHONE_CODRIVER, COLA_CAN, SUITCASE, DRIVER_PHONE, SEAT = 1, 5, 9, 11, 12, 15, 16


def arr(img):
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def to_img(a):
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))


def jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def noise(img, sigma, seed=0):
    rng = np.random.default_rng(seed)
    return to_img(arr(img) + rng.normal(0, sigma, arr(img).shape))


def lsb(img, seed=0):  # +-1 grey level, imperceptible
    rng = np.random.default_rng(seed)
    return to_img(arr(img) + rng.integers(-1, 2, arr(img).shape))


def gamma(img, g):
    return to_img(255 * (arr(img) / 255) ** g)


def warm_look(img):
    """A plausible 'real camera' colour look: warmer, more saturated, lifted blacks (not fitted to the real photos)."""
    a = arr(img) / 255
    grey = a.mean(-1, keepdims=True)
    a = grey + 1.8 * (a - grey)                      # saturation x1.8
    a = a * np.array([1.06, 1.02, 0.92])             # warmer
    a = 0.05 + 0.95 * a                              # lifted blacks
    return to_img(255 * np.clip(a, 0, 1))


def dilate(m, r):
    if cv2 is not None:
        return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    from scipy.ndimage import binary_dilation
    return binary_dilation(m, iterations=r)


def inpaint(img, m, r=4):
    a = np.asarray(img.convert("RGB"))
    m = dilate(m, r)
    if cv2 is not None:
        return Image.fromarray(cv2.inpaint(a, m.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA))
    blur = np.asarray(img.filter(ImageFilter.GaussianBlur(25)))
    out = a.copy()
    out[m] = blur[m]
    return Image.fromarray(out)


# ---------------------------------------------------------------- invalid (structural) edits
def erase(cls_ids, min_px=150):
    def fn(img, mask):
        m = np.isin(mask, cls_ids)
        return inpaint(img, m) if m.sum() >= min_px else None
    return fn


def belt_to_shirt(img, mask, min_px=300):
    """Paint the driver belt with the colour of the driver's body around it: the belt disappears (forbidden)."""
    belt = mask == DRIVER_BELT
    if belt.sum() < min_px:
        return None
    ring = dilate(belt, 6) & ~dilate(belt, 1) & (mask == DRIVER)
    if ring.sum() < 50:
        return None
    a = arr(img)
    a[belt] = np.median(a[ring], axis=0)
    return to_img(a)


def shift_driver(img, mask, dx=8):
    """Move the driver (with belt and phone) dx pixels right; the hole is inpainted (forbidden: moves a person)."""
    m = np.isin(mask, [DRIVER, DRIVER_BELT, DRIVER_PHONE])
    if m.sum() < 2000:
        return None
    a = np.asarray(img.convert("RGB"))
    base = np.asarray(inpaint(img, m, r=2))
    out = base.copy()
    ys, xs = np.nonzero(m)
    xs2 = np.clip(xs + dx, 0, a.shape[1] - 1)
    out[ys, xs2] = a[ys, xs]
    return Image.fromarray(out)


# name -> (kind, fn(img, mask))
EDITS = {
    # valid ladder (appearance only)
    "bright_0.8": ("valid", lambda im, m: to_img(arr(im) * 0.8)),
    "bright_0.9": ("valid", lambda im, m: to_img(arr(im) * 0.9)),
    "bright_1.1": ("valid", lambda im, m: to_img(arr(im) * 1.1)),
    "bright_1.2": ("valid", lambda im, m: to_img(arr(im) * 1.2)),
    "gamma_0.8": ("valid", lambda im, m: gamma(im, 0.8)),
    "gamma_1.25": ("valid", lambda im, m: gamma(im, 1.25)),
    "warm_look": ("valid", lambda im, m: warm_look(im)),
    "blur_r1": ("valid", lambda im, m: im.filter(ImageFilter.GaussianBlur(1))),
    "blur_r2": ("valid", lambda im, m: im.filter(ImageFilter.GaussianBlur(2))),
    "noise_s2": ("valid", lambda im, m: noise(im, 2)),
    "noise_s4": ("valid", lambda im, m: noise(im, 4)),
    "noise_s8": ("valid", lambda im, m: noise(im, 8)),
    "jpeg_q70": ("valid", lambda im, m: jpeg(im, 70)),
    # invalid (structure changed)
    "erase_phone": ("invalid", erase([DRIVER_PHONE, PHONE_CODRIVER])),
    "erase_can": ("invalid", erase([COLA_CAN])),
    "erase_suitcase": ("invalid", erase([SUITCASE], min_px=500)),
    "belt_to_shirt": ("invalid", belt_to_shirt),
    "shift_driver_8px": ("invalid", shift_driver),
    # imperceptible perturbations (VLM noise floor; part a)
    "jpeg_q95": ("tiny", lambda im, m: jpeg(im, 95)),
    "lsb_pm1": ("tiny", lambda im, m: lsb(im)),
    "blur_r0.5": ("tiny", lambda im, m: im.filter(ImageFilter.GaussianBlur(0.5))),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = root / "Raw Dataset Collection" / "V0" / "base"
    masks = root / "Processed Dataset" / "masks_v1"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in a.stems:
        img = Image.open(data / "images" / f"{s}_sim.png").convert("RGB")
        mask = np.asarray(Image.open(masks / f"{s}_mask.png"))
        tiles = [("sim", img)]
        for name, (kind, fn) in EDITS.items():
            if kind == "invalid":
                r = fn(img, mask)
                tiles.append((name, r if r is not None else Image.new("RGB", img.size, (60, 0, 0))))
        W, H = 480, 270
        sheet = Image.new("RGB", (W * 3, H * 2))
        for i, (n, t) in enumerate(tiles[:6]):
            sheet.paste(t.resize((W, H)), ((i % 3) * W, (i // 3) * H))
        sheet.save(out / f"{s}_invalid_edits.jpg", quality=88)
        print(s, [n for n, _ in tiles])
