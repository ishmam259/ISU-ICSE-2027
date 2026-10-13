"""Stage 0: a camera model fitted on the synthetic/real pairs.

The pairs show the same scene but are not pixel-aligned (poses differ, the real lens is
wider), so everything is fitted from statistics pooled over the pairs. Every step changes
appearance only, never geometry.

    colour/tone  per-channel CDF matching (synthetic -> real histograms)
    vignetting   radial brightness falloff ratio, real vs synthetic
    blur         Gaussian sigma that matches real sharpness (Laplacian variance)
    noise        missing noise std (real residual minus synthetic residual)
    compression  JPEG round-trip
"""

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


def apply_camera(img, cam, seed=0):
    out = np.stack([cam["lut"][c][img[..., c]] for c in range(3)], -1).astype(np.float32)
    gain = np.polyval(cam["vignette"], radial_grid(img.shape) ** 2)
    out *= np.clip(gain, 0.3, 1.3)[..., None]
    if cam["blur_sigma"]:
        out = cv2.GaussianBlur(out, (0, 0), cam["blur_sigma"])
    rng = np.random.default_rng(seed)
    out += rng.normal(0, 1, out.shape).astype(np.float32) * cam["noise"]
    out = np.clip(out, 0, 255).astype(np.uint8)
    _, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, cam["jpeg_quality"]])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def save_camera_model(cam, path):
    np.savez(path, **{k: np.asarray(v) for k, v in cam.items()})


def load_camera_model(path):
    z = np.load(path)
    return {
        "lut": z["lut"], "vignette": z["vignette"], "blur_sigma": float(z["blur_sigma"]),
        "noise": z["noise"], "jpeg_quality": int(z["jpeg_quality"]),
    }
