"""Belt-visibility gate (TEAM_UPDATE 2026-10-28, task 3).

"Is the driver's belt still visible?" as one number per image: the colour contrast between the belt and the shirt
around it, measured in CIELAB on masks_v3.

  belt  = masks_v3 class 5 (driver_seatbelt), eroded by 1 px (keeps the measure off the anti-aliased edge)
  ring  = driver pixels (class 1) within RING px of the belt, minus the belt dilated by 2 px
  contrast = Euclidean distance between the median Lab colour of belt and ring (Delta E 76)

Calibration (the floor): the real photos 0-29 with belt YES and a BLACK shirt (00001, 02, 20, 23, 24, 26). Masks
cannot be put on a real photo (the real pose differs from the reconstruction), so the belt there is hand-traced
(REAL_BELTS; check `Processed Dataset/belt_vis_v1/real_belts_traced.jpg`). Floor = the lowest real contrast: a belt at
least as visible as the real camera shows it on a black shirt is defensible.

Gate per scene: PASS if dE >= floor, or dE >= the untouched render's own dE (57 of the 458 renders are already below the
floor; those are not ours to fix). A variant passes when it has no more gate failures than the current candidate.

  python Scripts/belt_visibility.py calibrate                 -> Processed Dataset/belt_vis_v1/{calibration.json, ...}
  python Scripts/belt_visibility.py score <img_dir> [--masks D] [--out F.json]
      scores every <stem>.png that has a belt in its mask. Gate per scene: dE >= threshold OR dE >= the untouched
      render's dE. A variant passes when its gate failures are not more than the current candidate's.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Raw Dataset Collection" / "V1_newseg"  # scene_v4 renders + real photos (dataset e9a8eb3c)
LABELS = ROOT / "Raw Dataset Collection" / "V0" / "base" / "labels"  # labels unchanged by the re-render
MASKS = ROOT / "Processed Dataset" / "masks_v3"
OUT = ROOT / "Processed Dataset" / "belt_vis_v1"
BELT, DRIVER, RING = 5, 1, 12


def lab(rgb):
    """sRGB uint8 (..., 3) -> CIELAB (D65)."""
    c = rgb.astype(float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def regions(mask):
    belt = ndimage.binary_erosion(mask == BELT, iterations=1)
    near = ndimage.binary_dilation(mask == BELT, iterations=RING)
    ring = near & (mask == DRIVER) & ~ndimage.binary_dilation(mask == BELT, iterations=2)
    return belt, ring


def contrast(img, mask):
    """Delta E between median belt and median ring colour; None when either region is too small to judge."""
    belt, ring = regions(mask)
    if belt.sum() < 80 or ring.sum() < 200:
        return None
    L = lab(np.asarray(img.convert("RGB")))
    b, r = np.median(L[belt], 0), np.median(L[ring], 0)
    return {"dE": round(float(np.linalg.norm(b - r)), 2), "dL": round(float(b[0] - r[0]), 2),
            "belt_px": int(belt.sum()), "ring_px": int(ring.sum())}


# ---------------------------------------------------------------- calibration on the real photos
# Belt centre lines in the real black-shirt photos (960x540 coords), read by eye from grid images
# (belt_vis_v1/grid_*.jpg), visible part only (shoulder strap and/or lap belt). The masks cannot be put on the real
# photos: a scale + shift warp fitted on edges (tried first) lands the belt off the belt in most scenes, because the
# real person's pose differs from the reconstruction.
REAL_BELTS = {
    "sample_00001": [[(715, 280), (630, 390)], [(565, 405), (650, 400)]],
    "sample_00002": [[(700, 290), (625, 380)]],
    "sample_00020": [[(535, 405), (630, 387)]],
    "sample_00023": [[(685, 300), (620, 380)]],
    "sample_00024": [[(690, 295), (630, 370)]],
    "sample_00026": [[(690, 300), (635, 360)], [(565, 407), (640, 400)]],
}
HALF_W, RING_IN, RING_OUT = 4, 9, 16  # belt about 10 px wide at 960x540


def line_regions(lines, shape=(540, 960)):
    """Belt = within HALF_W px of the centre lines; ring = RING_IN..RING_OUT px from them."""
    from PIL import ImageDraw
    im = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(im)
    for ln in lines:
        d.line(ln, fill=255, width=1)
    dist = ndimage.distance_transform_edt(np.asarray(im) == 0)
    return dist <= HALF_W, (dist >= RING_IN) & (dist <= RING_OUT)


def real_contrast(stem):
    img = Image.open(DATA / "real" / f"{stem}_real.jpg").convert("RGB").resize((960, 540))
    belt, ring = line_regions(REAL_BELTS[stem])
    L = lab(np.asarray(img))
    b, r = np.median(L[belt], 0), np.median(L[ring], 0)
    a = np.asarray(img, float).copy()
    a[belt] = 0.6 * a[belt] + 0.4 * np.array([255, 255, 0])
    a[ring] = 0.8 * a[ring] + 0.2 * np.array([0, 255, 255])
    return {"dE": round(float(np.linalg.norm(b - r)), 2), "dL": round(float(b[0] - r[0]), 2)}, a


def calibrate():
    """Floor = lowest belt contrast on the real black-shirt photos (hand-traced belts); renders for reference."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows, tiles = {}, []
    for s in REAL_BELTS:
        c, a = real_contrast(s)
        rows[s] = {"real": c, "render": contrast(Image.open(DATA / "images" / f"{s}_sim.png"),
                                                 np.asarray(Image.open(MASKS / f"{s}_mask.png")))}
        tiles.append(Image.fromarray(a.astype(np.uint8)).crop((500, 230, 800, 470)))
        print(s, rows[s])
    real = sorted(r["real"]["dE"] for r in rows.values())
    cal = {"threshold_dE": real[0], "real_black_dE": real, "scenes": rows,
           "definition": "Delta E76 between median Lab of the belt and of the shirt next to it. Generated images: belt "
                         "= masks_v3 class 5 eroded 1 px, ring = driver pixels within 12 px of the belt minus the belt "
                         "dilated 2 px. Real photos: hand-traced centre lines, belt within 4 px, ring 9-16 px."}
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=1))
    canvas = Image.new("RGB", (300 * 3, 240 * 2))
    for k, t in enumerate(tiles):
        canvas.paste(t, ((k % 3) * 300, (k // 3) * 240))
    canvas.save(OUT / "real_belts_traced.jpg", quality=88)
    print("threshold:", real[0], "| real black-shirt dE:", real)


# ---------------------------------------------------------------- gate on generated images
RENDERS_OLD = ROOT / "Raw Dataset Collection" / "V0" / "base" / "images"  # synthetic renders: unchanged by scene_v4


def render_path(stem):
    return (DATA / "images" if int(stem[-5:]) < 30 else RENDERS_OLD) / f"{stem}_sim.png"


def score(img_dir, masks=MASKS, out=None, thr=None):
    """Gate per scene: PASS if dE >= thr (lowest real black-shirt belt) or dE >= the untouched render's own dE (we may
    not be less visible than the organisers' render, but a render that is already below the real floor is not ours)."""
    thr = thr if thr is not None else json.loads((OUT / "calibration.json").read_text())["threshold_dE"]
    rows = {}
    for p in sorted(Path(img_dir).glob("sample_*.png")):
        m = Path(masks) / f"{p.stem}_mask.png"
        if not m.exists():
            continue
        mask = np.asarray(Image.open(m))
        if (mask == BELT).sum() < 80:
            continue
        c = contrast(Image.open(p), mask)
        if not c:
            continue
        rp = render_path(p.stem)
        r = contrast(Image.open(rp), mask) if rp.exists() else None
        r_dE = r["dE"] if r else None
        c.update(render_dE=r_dE, gate=bool(c["dE"] >= thr or (r_dE is not None and c["dE"] >= r_dE)))
        rows[p.stem] = c
    fail = sorted((r["dE"], r["render_dE"], s) for s, r in rows.items() if not r["gate"])
    below = sum(r["dE"] < thr for r in rows.values())
    res = {"threshold_dE": thr, "n_belt_scenes": len(rows), "n_below_floor": below, "n_gate_fail": len(fail),
           "gate_fail": fail, "median_dE": float(np.median([r["dE"] for r in rows.values()])) if rows else None,
           "scenes": rows}
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    print(f"{img_dir}: {len(rows)} belt scenes, {below} below the floor dE {thr}, GATE FAIL {len(fail)}: {fail[:15]}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "score"])
    ap.add_argument("img_dir", nargs="?")
    ap.add_argument("--masks", default=str(MASKS))
    ap.add_argument("--out")
    ap.add_argument("--thr", type=float)
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.img_dir, a.masks, a.out, a.thr)
    else:
        calibrate()
