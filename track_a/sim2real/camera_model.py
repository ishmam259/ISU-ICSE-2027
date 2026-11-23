"""Stage 0: a camera model fitted on the synthetic/real pairs.

The pairs show the same scene but are not pixel-aligned (poses differ, the real lens is
wider), so everything is fitted from statistics pooled over the pairs. Every step changes
appearance only, never geometry.

    colour/tone  per-channel CDF matching (synthetic -> real histograms)
    vignetting   radial brightness falloff ratio, real vs synthetic
    blur         Gaussian sigma that matches real sharpness (Laplacian variance)
    sharpen      optional unsharp-mask amount (sigma 1), for inputs softer than the real photos
    noise        missing noise std (real residual minus synthetic residual)
    compression  JPEG round-trip
    LED specks   optional: the real camera's small red points (fixed spots + random specks),
                 fitted with fit_led_model and painted with add_led_dots
"""

import functools

import cv2
import numpy as np

from .data import load_real, load_sim


def radial_grid(shape):
    h, w = shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    return np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / np.sqrt(2)


def sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()


def noise_std(img):
    """Robust per-channel noise estimate from the median-filter residual (MAD)."""
    res = img.astype(np.float32) - cv2.medianBlur(img, 3).astype(np.float32)
    return 1.4826 * np.median(np.abs(res), axis=(0, 1))


def fit_camera_model(data_dir, stems, n_bins=16):
    sims = [load_sim(data_dir, s) for s in stems]
    reals = [load_real(data_dir, s) for s in stems]

    # 1) Colour/tone: map the pooled synthetic CDF onto the pooled real CDF per channel
    lut = np.zeros((3, 256), np.uint8)
    for c in range(3):
        hs = sum(np.bincount(im[..., c].ravel(), minlength=256) for im in sims)
        hr = sum(np.bincount(im[..., c].ravel(), minlength=256) for im in reals)
        cs, cr = np.cumsum(hs) / hs.sum(), np.cumsum(hr) / hr.sum()
        lut[c] = np.clip(np.interp(cs, cr, np.arange(256)), 0, 255).astype(np.uint8)
    mapped = [np.stack([lut[c][im[..., c]] for c in range(3)], -1) for im in sims]

    # 2) Vignetting: ratio of radial brightness profiles (each normalised to its centre)
    bins = np.minimum((radial_grid(sims[0].shape) * n_bins).astype(int), n_bins - 1)

    def profile(img):
        lum = img.mean(-1)
        p = np.array([lum[bins == b].mean() for b in range(n_bins)])
        return p / max(p[0], 1e-6)

    ratio = np.mean([profile(r) for r in reals], 0) / np.mean([profile(m) for m in mapped], 0)
    centres = (np.arange(n_bins) + 0.5) / n_bins
    vignette = np.polyfit(centres**2, np.clip(ratio, 0.4, 1.2), 3)

    # 3) Blur: smallest Gaussian sigma whose sharpness matches the real images
    target = np.median([sharpness(r) for r in reals])
    blur_sigma = 0.0
    for sigma in np.arange(0.0, 3.01, 0.1):
        cur = np.median([sharpness(cv2.GaussianBlur(m, (0, 0), sigma) if sigma else m) for m in mapped])
        blur_sigma = float(sigma)
        if cur <= target:
            break

    # 4) Noise: what the real camera has on top of the (blurred) synthetic render
    real_noise = np.median([noise_std(r) for r in reals], 0)
    sim_noise = np.median(
        [noise_std(cv2.GaussianBlur(m, (0, 0), blur_sigma) if blur_sigma else m) for m in mapped], 0
    )
    noise = np.sqrt(np.maximum(real_noise**2 - sim_noise**2, 0))

    return {"lut": lut, "vignette": vignette, "blur_sigma": blur_sigma, "noise": noise, "jpeg_quality": 85}


@functools.lru_cache(maxsize=4)
def _vignette_gain(shape, vignette):
    return np.clip(np.polyval(np.frombuffer(vignette), radial_grid(shape) ** 2), 0.3, 1.3)[..., None]


@functools.lru_cache(maxsize=2)
def _sensor_noise(shape, seed, noise, dtype):
    """The same for every image of a size, model and seed, so it is drawn once (2026-10-31: 44 ms/scene saved)."""
    out = np.random.default_rng(seed).normal(0, 1, shape).astype(np.float32) * np.frombuffer(noise, dtype)
    out.setflags(write=False)
    return out


def apply_camera(img, cam, seed=0):
    out = np.stack([cam["lut"][c][img[..., c]] for c in range(3)], -1).astype(np.float32)
    out *= _vignette_gain(img.shape, np.asarray(cam["vignette"], np.float64).tobytes())
    if cam["blur_sigma"]:
        out = cv2.GaussianBlur(out, (0, 0), cam["blur_sigma"])
    if cam.get("sharpen"):
        out += cam["sharpen"] * (out - cv2.GaussianBlur(out, (0, 0), 1.0))
    if cam.get("curve") is not None:  # per-channel colour curve (knots), in float before noise and JPEG: no histogram comb
        out = np.stack([np.interp(out[..., c], *cam["curve"][c]).astype(np.float32) for c in range(3)], -1)
    pre = out
    if cam.get("setting_gain") is not None:  # brightness map of the scene's lighting setting (illumination only), in float
        h, w = out.shape[:2]
        out = out * cv2.resize(cam["setting_gain"], (w, h), interpolation=cv2.INTER_LINEAR)
    if cam.get("setting_target") is not None:  # this image's own per-channel quantiles -> the setting's real-photo quantiles
        q = np.linspace(0, 1, cam["setting_target"].shape[1])
        out = np.stack([np.interp(out[..., c], *_unique_knots(np.quantile(out[..., c], q), cam["setting_target"][c]))
                        .astype(np.float32) for c in range(3)], -1)
    if cam.get("setting_detail") is not None:  # (sigma, k): the mapping changes only the low frequencies; fine detail is
        sig, k = cam["setting_detail"]        # k x the image's own before the map (the map otherwise over-sharpens texture)
        out = cv2.GaussianBlur(out, (0, 0), sig) + k * (pre - cv2.GaussianBlur(pre, (0, 0), sig))
    noise = np.asarray(cam["noise"])
    out += _sensor_noise(out.shape, seed, noise.tobytes(), noise.dtype.str)
    out = np.clip(out, 0, 255).astype(np.uint8)
    _, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, cam["jpeg_quality"]])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def save_camera_model(cam, path):
    np.savez(path, **{k: np.asarray(v) for k, v in cam.items()})


def _unique_knots(x, y):
    x, i = np.unique(x, return_index=True)
    return x, y[i]


def load_light_model(path):
    """Per lighting setting (exposure_compensation, light_front): {key: (gain map 135x240x3, target quantiles 3xN)}."""
    z = np.load(path)
    n = sum(1 for k in z.files if k.startswith("key"))
    return {tuple(float(v) for v in z[f"key{i}"]): (z[f"gain{i}"].astype(np.float32), z[f"target{i}"].astype(np.float64))
            for i in range(n)}


def load_colour_curve(path):
    """Per-channel colour curve for apply_camera: [(x knots, y knots)] x 3, saved by save_colour_curve."""
    z = np.load(path)
    return [(z[f"x{c}"].astype(np.float64), z[f"y{c}"].astype(np.float64)) for c in range(3)]


def save_colour_curve(curve, path):
    np.savez(path, **{f"{k}{c}": np.asarray(v) for c, xy in enumerate(curve) for k, v in zip("xy", xy)})


def load_camera_model(path):
    z = np.load(path)
    return {
        "lut": z["lut"], "vignette": z["vignette"], "blur_sigma": float(z["blur_sigma"]),
        "noise": z["noise"], "jpeg_quality": int(z["jpeg_quality"]),
        "sharpen": float(z["sharpen"]) if "sharpen" in z else 0.0,
    }


# --- LED specks ---------------------------------------------------------------
# The real camera shows small saturated red points: about 10 fixed spots (hot pixels or LED
# reflections, each present in 30-90% of photos) plus ~15 random specks per photo. A learned
# discriminator latches onto them (student v3 painted red blobs), so they are painted here
# deterministically instead, and removed from real photos before any discriminator sees them.

def red_speck_mask(img, max_area=40):
    """Small saturated red points (the real camera's LED / hot-pixel specks)."""
    f = img.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    cand = (r > 150) & (r - np.maximum(g, b) > 70) & ((r - cv2.medianBlur(img[..., 0], 9).astype(np.int16)) > 40)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] <= max_area]
    return np.isin(comp, keep)


def remove_red_specks(img):
    """Inpaint the specks away (two passes catch partly removed ones)."""
    out = img
    for _ in range(2):
        m = cv2.dilate(red_speck_mask(out).astype(np.uint8), np.ones((5, 5), np.uint8))
        if not m.any():
            break
        out = cv2.inpaint(out, m, 3, cv2.INPAINT_TELEA)
    return out


def fit_led_model(data_dir, stems, min_frac=0.3):
    """Fixed spots (position, how often they appear) and the rate and colour of random specks."""
    masks = [red_speck_mask(load_real(data_dir, s)) for s in stems]
    heat = cv2.GaussianBlur(cv2.dilate(np.sum(masks, 0).astype(np.float32), np.ones((7, 7), np.uint8)), (0, 0), 2)
    n, comp, _, cent = cv2.connectedComponentsWithStats((heat >= min_frac * len(stems)).astype(np.uint8))
    fixed = [(int(cx), int(cy), float(min(1.0, heat[int(cy), int(cx)] / len(stems)))) for cx, cy in cent[1:]]
    fixed_area = np.isin(comp, list(range(1, n)))
    colours, random_counts = [], []
    for s, m in zip(stems, masks):
        colours.append(load_real(data_dir, s)[m])
        k, _, _, _ = cv2.connectedComponentsWithStats((m & ~fixed_area).astype(np.uint8))
        random_counts.append(k - 1)
    col = np.concatenate(colours).astype(np.float32)
    return {"fixed": fixed, "random_rate": float(np.mean(random_counts)),
            "colour": np.median(col, 0), "colour_std": col.std(0)}


def save_led_model(led, path):
    """Fitted once from the real photos and shipped: the photos may not be read at inference (Lev, 2026-10-22)."""
    np.savez(path, fixed=np.asarray(led["fixed"], np.float64).reshape(-1, 3), random_rate=led["random_rate"],
             colour=led["colour"], colour_std=led["colour_std"])


def load_led_model(path):
    z = np.load(path)
    return {"fixed": [(int(x), int(y), float(p)) for x, y, p in z["fixed"]], "random_rate": float(z["random_rate"]),
            "colour": z["colour"], "colour_std": z["colour_std"]}


def add_led_dots(img, led, seed=0):
    """Paint the camera's red specks: fixed spots with their observed frequency plus random ones."""
    rng = np.random.default_rng(seed + 12345)
    out = img.astype(np.float32).copy()
    h, w = out.shape[:2]
    pts = [(x, y) for x, y, p in led["fixed"] if rng.random() < p]
    pts += [(int(rng.integers(0, w)), int(rng.integers(0, h))) for _ in range(rng.poisson(led["random_rate"]))]
    m = 5  # dots are tiny: draw and blur only a small window around each one
    for x, y in pts:
        col = np.clip(led["colour"] + rng.normal(0, 1, 3) * led["colour_std"] * 0.5, 0, 255)
        radius = 1 if rng.random() < 0.7 else 2
        x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(w, x + m + 1), min(h, y + m + 1)
        patch = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.circle(patch, (int(x - x0), int(y - y0)), radius, 1.0, -1)
        a = cv2.GaussianBlur(patch, (0, 0), 0.6)[..., None]
        out[y0:y1, x0:x1] = a * col + (1 - a) * out[y0:y1, x0:x1]
    return np.clip(out, 0, 255).astype(np.uint8)


def red_blob_pixels(img, ref, min_area=40):
    """Pixels in saturated-red blobs larger than an LED speck that are not red in `ref`.

    A sanity check for generated images (student v3 painted such blobs in 57/60 scenes, v3b in
    44/60, v3c in 0/60). `ref` is the input the image was generated from.
    """
    f = img.astype(np.int16)
    red = (f[..., 0] > 150) & (f[..., 0] - np.maximum(f[..., 1], f[..., 2]) > 70)
    rf = ref.astype(np.int16)
    was_red = rf[..., 0] - np.maximum(rf[..., 1], rf[..., 2]) > 40
    new = red & ~cv2.dilate(was_red.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    n, _, stats, _ = cv2.connectedComponentsWithStats(new.astype(np.uint8))
    return int(sum(stats[i, cv2.CC_STAT_AREA] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > min_area))
