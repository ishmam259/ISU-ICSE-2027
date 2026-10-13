"""V1.1 depth-based relighting at constant mean exposure (PLAN V1 §4, V1.1). Applied to the render, then camera_v2.

The real camera auto-exposes (photo means 88-98 whatever the setting, E0.1), so relighting redistributes light inside
the frame and never changes the mean: after the edit the cabin's mean luminance is scaled back to the render's.
  side      -1 = light from the left window, +1 = from the right
  s         strength of the window falloff and the cast shadows (0..1)
  hard      shadow edge radius in px (small = hard light, large = soft overcast light)
  temp      colour temperature shift: > 0 warmer (sun), < 0 cooler (overcast/shade)
Cast shadows come from depth only: a pixel is shadowed when a point a little toward the light is clearly nearer the
camera (an occluder between it and the window). Exterior (windows) is left alone. Nothing moves; guards and fallback
are targeted.make_translator's (mask check, visibility floor, belt guard vs camera_v2).
"""
import numpy as np

from targeted import BELT, EXTERIOR, _blur, _luma


def cast_shadow(depth, inside, side, hard, reach=(8, 16, 28, 44)):
    """Fraction of light blocked: max over offsets toward the light of 'the pixel there is nearer by > thr'."""
    d = depth.astype(np.float32)
    span = max(np.percentile(d[inside], 95) - np.percentile(d[inside], 5), 1)
    thr = 0.06 * span
    sh = np.zeros_like(d)
    for k in reach:
        dx, dy = side * k, -k // 2                                     # light from the window side and slightly above
        shifted = np.roll(np.roll(d, -dy, 0), -dx, 1)
        sh = np.maximum(sh, np.clip((d - shifted - thr) / thr, 0, 1))  # larger depth = farther (targeted.shade)
    return _blur(sh * inside, hard)


def relight(a, mask, depth, side=-1, s=0.3, hard=8, temp=0.0):
    """a: float RGB 0..1 (render). Returns the relit render with the cabin's mean luminance unchanged."""
    inside = mask != EXTERIOR
    h, w = mask.shape
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :].repeat(h, 0)
    toward = x if side > 0 else 1 - x                                  # 1 next to the lit window, 0 across
    fall = 0.5 + toward                                                # window falloff, 0.5 .. 1.5 before strength
    sh = cast_shadow(depth, inside, side, hard)
    f = (1 - s) + s * fall * (1 - 0.7 * sh)
    belt = mask == BELT                                                # T0 (2026-10-13): every fallback was the belt
    if belt.sum():                                                     # guard -> one uniform factor around the belt,
        band = _blur(belt.astype(np.float32), 6) > 0.02                # so it keeps its contrast with what is beside it
        w = np.clip(_blur(band.astype(np.float32), 4) * 1.5, 0, 1)
        f = w * f[band].mean() + (1 - w) * f
    out = a * np.where(inside, f, 1)[..., None]
    if temp:
        tint = np.array([1 + 0.08 * temp, 1 + 0.01 * temp, 1 - 0.10 * temp], np.float32)
        out = np.where(inside[..., None], out * tint, out)
    m0, m1 = _luma(a)[inside].mean(), _luma(out)[inside].mean()       # constant mean exposure inside the cabin
    out = np.where(inside[..., None], out * (m0 / max(m1, 1e-6)), out)
    return np.clip(out, 0, 1)
