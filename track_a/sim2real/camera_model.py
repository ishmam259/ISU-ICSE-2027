"""Stage 0: camera model fitted on synthetic/real pairs (Track A v2 drop-in with shadow-toe detail mask, pre-JPEG/pre-target
luma correction, and continuous lighting interpolation)."""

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
    res = img.astype(np.float32) - cv2.medianBlur(img, 3).astype(np.float32)
    return 1.4826 * np.median(np.abs(res), axis=(0, 1))


def fit_camera_model(data_dir, stems, n_bins=16):
    sims = [load_sim(data_dir, s) for s in stems]
    reals = [load_real(data_dir, s) for s in stems]

    lut = np.zeros((3, 256), np.uint8)
    for c in range(3):
        hs = sum(np.bincount(im[..., c].ravel(), minlength=256) for im in sims)
        hr = sum(np.bincount(im[..., c].ravel(), minlength=256) for im in reals)
        cs, cr = np.cumsum(hs) / hs.sum(), np.cumsum(hr) / hr.sum()
        lut[c] = np.clip(np.interp(cs, cr, np.arange(256)), 0, 255).astype(np.uint8)
    mapped = [np.stack([lut[c][im[..., c]] for c in range(3)], -1) for im in sims]

    bins = np.minimum((radial_grid(sims[0].shape) * n_bins).astype(int), n_bins - 1)

    def profile(img):
        lum = img.mean(-1)
        p = np.array([lum[bins == b].mean() for b in range(n_bins)])
        return p / max(p[0], 1e-6)

    ratio = np.mean([profile(r) for r in reals], 0) / np.mean([profile(m) for m in mapped], 0)
    centres = (np.arange(n_bins) + 0.5) / n_bins
    vignette = np.polyfit(centres**2, np.clip(ratio, 0.4, 1.2), 3)

    target = np.median([sharpness(r) for r in reals])
    blur_sigma = 0.0
    for sigma in np.arange(0.0, 3.01, 0.1):
        cur = np.median([sharpness(cv2.GaussianBlur(m, (0, 0), sigma) if sigma else m) for m in mapped])
        blur_sigma = float(sigma)
        if cur <= target:
            break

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
    out = np.random.default_rng(seed).normal(0, 1, shape).astype(np.float32) * np.frombuffer(noise, dtype)
    out.setflags(write=False)
    return out


def interpolate_light_setting(setting_light: dict, exp_val: float, lf_val: float):
    """Exact match within <= 0.05 float tolerance; continuous bilinear / inverse-distance interpolation for unseen tuples."""
    if not setting_light:
        return None
    key = (float(exp_val), float(lf_val))
    if key in setting_light:
        return setting_light[key]
    near = min(setting_light, key=lambda k: max(abs(a - b) for a, b in zip(k, key)))
    if max(abs(a - b) for a, b in zip(near, key)) <= 0.05:
        return setting_light[near]
    # Inverse-distance interpolation in normalized (exp / 2.0, light_front / 0.5) coordinates
    weights, gains, targs = [], [], []
    for k, (g, t) in setting_light.items():
        d = float(np.hypot((k[0] - key[0]) / 2.0, (k[1] - key[1]) / 0.5))
        w = 1.0 / max(d, 1e-4) ** 2
        weights.append(w)
        gains.append(g)
        targs.append(t)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    g_interp = sum(float(w) * g for w, g in zip(w_arr, gains)).astype(np.float32)
    t_interp = sum(float(w) * t for w, t in zip(w_arr, targs)).astype(np.float64)
    return g_interp, t_interp


def apply_camera(img, cam, seed=0):
    out = np.stack([cam["lut"][c][img[..., c]] for c in range(3)], -1).astype(np.float32)
    out *= _vignette_gain(img.shape, np.asarray(cam["vignette"], np.float64).tobytes())
    if cam["blur_sigma"]:
        out = cv2.GaussianBlur(out, (0, 0), cam["blur_sigma"])
    if cam.get("sharpen"):
        out += cam["sharpen"] * (out - cv2.GaussianBlur(out, (0, 0), 1.0))
    if cam.get("curve") is not None:
        out = np.stack([np.interp(out[..., c], *cam["curve"][c]).astype(np.float32) for c in range(3)], -1)
    pre = out
    pre_corr = cam.get("pre_corr")
    pre_corr_stage = cam.get("pre_corr_stage", "before_jpeg")
    if cam.get("setting_gain") is not None:
        h, w = out.shape[:2]
        out = out * cv2.resize(cam["setting_gain"], (w, h), interpolation=cv2.INTER_LINEAR)
    if pre_corr is not None and pre_corr_stage == "before_target":
        out = np.clip(out + pre_corr, 0, 255)
    if cam.get("setting_target") is not None:
        q = np.linspace(0, 1, cam["setting_target"].shape[1])
        out = np.stack([np.interp(out[..., c], *_unique_knots(np.quantile(out[..., c], q), cam["setting_target"][c]))
                        .astype(np.float32) for c in range(3)], -1)
    if cam.get("setting_detail") is not None:
        sig, k = cam["setting_detail"]
        low = cv2.GaussianBlur(out, (0, 0), sig)
        hi = pre - cv2.GaussianBlur(pre, (0, 0), sig)
        toe = cam.get("shadow_toe")
        if toe is not None:
            # Preserve flat clipped black blocks (LBP bin 8) in dark exposures instead of injecting pre-map micro-ramps
            t0, t1 = toe
            lum_low = 0.299 * low[..., 0] + 0.587 * low[..., 1] + 0.114 * low[..., 2]
            w_sh = np.clip((lum_low - t0) / max(t1 - t0, 1.0), 0.0, 1.0)[..., None]
            out = low + (k * w_sh) * hi
        else:
            out = low + k * hi
    if pre_corr is not None and pre_corr_stage == "before_jpeg":
        out = np.clip(out + pre_corr, 0, 255)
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
    z = np.load(path)
    n = sum(1 for k in z.files if k.startswith("key"))
    return {tuple(float(v) for v in z[f"key{i}"]): (z[f"gain{i}"].astype(np.float32), z[f"target{i}"].astype(np.float64))
            for i in range(n)}


def load_colour_curve(path):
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


def red_speck_mask(img, max_area=40):
    f = img.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    cand = (r > 150) & (r - np.maximum(g, b) > 70) & ((r - cv2.medianBlur(img[..., 0], 9).astype(np.int16)) > 40)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] <= max_area]
    return np.isin(comp, keep)


def remove_red_specks(img):
    out = img
    for _ in range(2):
        m = cv2.dilate(red_speck_mask(out).astype(np.uint8), np.ones((5, 5), np.uint8))
        if not m.any():
            break
        out = cv2.inpaint(out, m, 3, cv2.INPAINT_TELEA)
    return out


def fit_led_model(data_dir, stems, min_frac=0.3):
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
    np.savez(path, fixed=np.asarray(led["fixed"], np.float64).reshape(-1, 3), random_rate=led["random_rate"],
             colour=led["colour"], colour_std=led["colour_std"])


def load_led_model(path):
    z = np.load(path)
    return {"fixed": [(int(x), int(y), float(p)) for x, y, p in z["fixed"]], "random_rate": float(z["random_rate"]),
            "colour": z["colour"], "colour_std": z["colour_std"]}


def add_led_dots(img, led, seed=0):
    rng = np.random.default_rng(seed + 12345)
    out = img.astype(np.float32).copy()
    h, w = out.shape[:2]
    pts = [(x, y) for x, y, p in led["fixed"] if rng.random() < p]
    pts += [(int(rng.integers(0, w)), int(rng.integers(0, h))) for _ in range(rng.poisson(led["random_rate"]))]
    m = 5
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
    f = img.astype(np.int16)
    red = (f[..., 0] > 150) & (f[..., 0] - np.maximum(f[..., 1], f[..., 2]) > 70)
    rf = ref.astype(np.int16)
    was_red = rf[..., 0] - np.maximum(rf[..., 1], rf[..., 2]) > 40
    new = red & ~cv2.dilate(was_red.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    n, _, stats, _ = cv2.connectedComponentsWithStats(new.astype(np.uint8))
    return int(sum(stats[i, cv2.CC_STAT_AREA] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > min_area))
