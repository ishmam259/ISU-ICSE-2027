"""IUT_event_horizon Track A translator.

Baseline: appearance-only sim-to-real translation that needs no GPU and no
model downloads. It never moves pixels, so scene geometry, framing, and the
ground-truth labels of the source scene stay valid.

Pipeline per image:
1. Colour transfer toward the real reference photos (Reinhard statistics
   matching in Reinhard's l-alpha-beta space), blended with ``strength``.
2. Per-scene lighting jitter (brightness, contrast, warmth), seeded by the
   scene stem so outputs are reproducible and diverse across scenes.
3. Camera effects seen in real cabin photos: slight lens blur, vignetting,
   sensor noise, and JPEG compression artefacts.

Replace or extend ``translate`` with a stronger model (for example a
ControlNet conditioned on the Canny/depth/segmentation channels) while
keeping the same interface.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageFilter


# Reinhard et al. (2001) decorrelated l-alpha-beta colour space.
_RGB_TO_LMS = np.array([[0.3811, 0.5783, 0.0402],
                        [0.1967, 0.7244, 0.0782],
                        [0.0241, 0.1288, 0.8444]], dtype=np.float32)
_LMS_TO_LAB = (np.diag([1 / np.sqrt(3), 1 / np.sqrt(6), 1 / np.sqrt(2)])
               @ np.array([[1, 1, 1], [1, 1, -2], [1, -1, 0]])).astype(np.float32)


def _rgb_to_lab(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    lms = np.log10(np.clip(rgb @ _RGB_TO_LMS.T, 1e-4, None))
    return lms @ _LMS_TO_LAB.T


def _lab_to_rgb(lab: np.ndarray) -> Image.Image:
    lms = 10 ** (lab @ np.linalg.inv(_LMS_TO_LAB).T)
    rgb = lms @ np.linalg.inv(_RGB_TO_LMS).T
    return Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))


def _lab_stats(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    flat = _rgb_to_lab(image).reshape(-1, 3)
    return flat.mean(axis=0), flat.std(axis=0) + 1e-6


def _stem_rng(stem: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{stem}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


class EventHorizonTranslator:
    """Deterministic appearance translator (same interface as ``Translator``)."""

    def __init__(
        self,
        strength: float = 0.6,
        jitter: float = 0.5,
        noise_sigma: float = 3.0,
        blur_radius: float = 0.6,
        vignette: float = 0.25,
        jpeg_quality: int = 88,
        seed: int = 0,
    ):
        self.strength = strength
        self.jitter = jitter
        self.noise_sigma = noise_sigma
        self.blur_radius = blur_radius
        self.vignette = vignette
        self.jpeg_quality = jpeg_quality
        self.seed = seed
        self.target_mean: Optional[np.ndarray] = None
        self.target_std: Optional[np.ndarray] = None

    def fit(self, reference_paths: Iterable[Path]) -> "EventHorizonTranslator":
        """Estimate the target colour statistics from real reference photos."""
        means, stds = [], []
        for path in reference_paths:
            with Image.open(path) as image:
                image.thumbnail((512, 512))
                mean, std = _lab_stats(image)
            means.append(mean)
            stds.append(std)
        if means:
            self.target_mean = np.mean(means, axis=0)
            self.target_std = np.mean(stds, axis=0)
        return self

    def translate(
        self,
        image: Image.Image,
        auxiliary_data: Optional[dict] = None,
        stem: str = "",
    ) -> Image.Image:
        """Return an RGB image with the same size and scene structure."""
        rng = _stem_rng(stem, self.seed)
        rgb = image.convert("RGB")
        result = self._colour_transfer(rgb)
        result = self._lighting(result, rng)
        result = self._camera(result, rng)
        assert result.size == image.size
        return result

    def _colour_transfer(self, image: Image.Image) -> Image.Image:
        if self.target_mean is None or self.strength <= 0:
            return image
        lab = _rgb_to_lab(image)
        flat = lab.reshape(-1, 3)
        mean, std = flat.mean(axis=0), flat.std(axis=0) + 1e-6
        matched = (lab - mean) / std * self.target_std + self.target_mean
        return _lab_to_rgb((1 - self.strength) * lab + self.strength * matched)

    def _lighting(self, image: Image.Image, rng: np.random.Generator) -> Image.Image:
        pixels = np.asarray(image, dtype=np.float32)
        brightness = 1.0 + rng.uniform(-0.15, 0.15) * self.jitter
        contrast = 1.0 + rng.uniform(-0.2, 0.2) * self.jitter
        warmth = rng.uniform(-0.06, 0.06) * self.jitter
        mean = pixels.mean()
        pixels = (pixels - mean) * contrast + mean * brightness
        pixels *= np.array([1 + warmth, 1.0, 1 - warmth], dtype=np.float32)
        return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))

    def _camera(self, image: Image.Image, rng: np.random.Generator) -> Image.Image:
        if self.blur_radius > 0:
            image = image.filter(ImageFilter.GaussianBlur(self.blur_radius))
        pixels = np.asarray(image, dtype=np.float32)
        if self.vignette > 0:
            height, width = pixels.shape[:2]
            y, x = np.ogrid[-1:1:complex(height), -1:1:complex(width)]
            falloff = 1 - self.vignette * np.clip((x ** 2 + y ** 2) / 2, 0, 1)
            pixels *= falloff[..., None]
        if self.noise_sigma > 0:
            pixels += rng.normal(0, self.noise_sigma, pixels.shape)
        image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
        if self.jpeg_quality:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=self.jpeg_quality)
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")
        return image
