"""V0.4 camera-match model: make a Blender render look like the real in-car camera, appearance only.

Every step is a per-pixel or small-neighbourhood photometric operation; nothing is moved, added or removed, so the
scene structure (and its labels) stays valid by construction. Steps, in order:
  1. auto-exposure: scale luminance so the image mean matches the real camera's (the real camera auto-exposes; E0.1)
  2. per-channel tone/colour LUT fitted by quantile matching pooled renders -> pooled real photos (half A only)
  3. saturation boost (real photos ~2.7x more saturated)
  4. window bloom: soft glow around near-white regions (real windows are blown out)
  5. vignetting (lens shading)
  6. slight optical blur (real photos are smoother)
  7. sensor noise (luminance-dependent, seeded per scene)
  8. sparse red hot pixels (seen in the real photos)
  9. JPEG round-trip (real photos are JPEG)

  python Scripts/camera_model.py fit                      # fit LUT + targets on half A -> Processed Dataset/camera_v1/
  python Scripts/camera_model.py apply --stems ... --out D  # preview
Library: CameraModel(params).translate(image, seed) -> image.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Raw Dataset Collection" / "V0" / "base"
OUT = ROOT / "Processed Dataset" / "camera_v1"

DEFAULTS = {  # tuned on half A (Tier 0); every value is overridable
    "target_mean": None,      # filled by fit (real-photo mean luminance, half A)
    "max_gain": 2.5,
    "lut": None,              # 3 x 256 list, filled by fit
    "saturation": 1.0,        # extra saturation on top of the LUT (tuned)
    "bloom_threshold": 235,
    "bloom_radius": 12,
    "bloom_strength": 0.35,
    "vignette": 0.25,         # brightness drop at the corners
    "blur": 0.6,              # Gaussian radius, px at 960x540
    "noise": 2.0,             # sigma at mid-grey
    "hot_pixels": 40,         # red hot pixels per image
    "jpeg_quality": 88,
}


def luma(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def small(img, size=(480, 270)):
    return np.asarray(img.convert("RGB").resize(size, Image.BILINEAR), dtype=np.float32)


class CameraModel:
    def __init__(self, params):
        self.p = dict(DEFAULTS, **params)
        self.lut = np.asarray(self.p["lut"], dtype=np.float32) if self.p["lut"] is not None else None

    def exposure(self, a):
        g = self.p["target_mean"] / max(luma(a).mean(), 1.0)
        g = min(max(g, 1 / self.p["max_gain"]), self.p["max_gain"])
        return np.clip(a * g, 0, 255)

    def translate(self, image, seed=0):
        p = self.p
        rng = np.random.default_rng(seed)
        a = np.asarray(image.convert("RGB"), dtype=np.float32)
        h, w = a.shape[:2]
        if p["target_mean"]:
            a = self.exposure(a)
        if self.lut is not None:
            idx = np.clip(a, 0, 255)
            lo = np.floor(idx).astype(np.int32)
            hi = np.minimum(lo + 1, 255)
            f = idx - lo
            a = np.stack([self.lut[c][lo[..., c]] * (1 - f[..., c]) + self.lut[c][hi[..., c]] * f[..., c]
                          for c in range(3)], -1)
        if p["saturation"] != 1.0:
            g = luma(a)[..., None]
            a = g + p["saturation"] * (a - g)
        if p["bloom_strength"] > 0:
            bright = np.clip((luma(a) - p["bloom_threshold"]) / (255 - p["bloom_threshold"] + 1e-6), 0, 1)
            glow = np.asarray(Image.fromarray((bright * 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(p["bloom_radius"])), dtype=np.float32) / 255
            a = a + p["bloom_strength"] * glow[..., None] * (255 - a)
        if p["vignette"] > 0:
            yy, xx = np.mgrid[0:h, 0:w]
            r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
            a = a * (1 - p["vignette"] * np.clip(r2 / 2, 0, 1))[..., None]
        img = Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))
        if p["blur"] > 0:
            img = img.filter(ImageFilter.GaussianBlur(p["blur"]))
        a = np.asarray(img, dtype=np.float32)
        if p["noise"] > 0:
            sigma = p["noise"] * np.sqrt(np.clip(luma(a), 1, 255) / 128)[..., None]
            a = a + rng.normal(0, 1, a.shape) * sigma
        if p["hot_pixels"] > 0:
            ys, xs = rng.integers(0, h, p["hot_pixels"]), rng.integers(0, w, p["hot_pixels"])
            a[ys, xs] = np.maximum(a[ys, xs], [235, 40, 40])
        img = Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))
        if p["jpeg_quality"] < 100:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=int(p["jpeg_quality"]))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


def quantile_lut(src, dst):
    """Per-channel monotone map from pooled src pixel values to pooled dst pixel values (3 x 256)."""
    q = np.linspace(0, 1, 257)[:-1] + 1 / 512
    lut = []
    for c in range(3):
        sq = np.quantile(src[:, c], q)
        dq = np.quantile(dst[:, c], q)
        sq = np.maximum.accumulate(sq + np.arange(256) * 1e-6)
        lut.append(np.interp(np.arange(256), sq, dq).tolist())
    return lut


def fit(stems):
    reals = [small(Image.open(DATA / "real" / f"{s}_real.jpg")) for s in stems]
    target = float(np.mean([luma(r).mean() for r in reals]))
    cm = CameraModel({"target_mean": target})
    sims = [cm.exposure(small(Image.open(DATA / "images" / f"{s}_sim.png"))) for s in stems]
    src = np.concatenate([s.reshape(-1, 3) for s in sims])
    dst = np.concatenate([r.reshape(-1, 3) for r in reals])
    rng = np.random.default_rng(0)
    pick = lambda x: x[rng.choice(len(x), min(len(x), 2_000_000), replace=False)]
    return {"target_mean": target, "lut": quantile_lut(pick(src), pick(dst)), "fit_stems": stems}


def saturation(a):
    mx, mn = a.max(-1), a.min(-1)
    return float(np.mean((mx - mn) / np.maximum(mx, 1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "apply"])
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--params", default=str(OUT / "params.json"))
    args = ap.parse_args()
    if args.cmd == "fit":
        halves = json.loads((ROOT / "Processed Dataset" / "splits_v1" / "paired_halves.json").read_text())
        params = fit(sorted(halves["A"]))
        OUT.mkdir(parents=True, exist_ok=True)
        Path(args.params).write_text(json.dumps(params))
        print("fitted on half A:", len(params["fit_stems"]), "scenes, target mean", round(params["target_mean"], 1))
    else:
        cm = CameraModel(json.loads(Path(args.params).read_text()))
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for s in args.stems:
            cm.translate(Image.open(DATA / "images" / f"{s}_sim.png"), seed=int(s[-5:])).save(out / f"{s}.png")
            print("wrote", s)
