"""Our own per-image structure check (replaces SAM as the validity gate; V0.3 showed SAM AUC = 0.63).

For every annotated object in the decoded mask (masks_v2: people, belts, phones, bottle, can, suitcase, baby seat),
compare the render and the generated image inside the object's neighbourhood:
  edge_corr     Pearson correlation of gradient magnitudes (after per-region z-scoring, so global brightness,
                gamma and colour changes do not matter). Erasing or moving an object breaks it.
  contrast_keep |mean(object) - mean(ring around it)| in generated / same in render, on z-scored luminance.
                Painting a belt the shirt's colour (the object disappears) drops it towards 0.
An image passes if every object with >= MIN_PX pixels has edge_corr >= tau_edge and contrast_keep >= tau_contrast
(thresholds calibrated on the V0.3 valid/invalid edit ladder: `python Scripts/validity_check.py calibrate`).

  from validity_check import check
  rep = check(sim_img, gen_img, mask)   # {"pass": bool, "worst": {...}, "objects": {...}, "skipped": {...}}

CHANGES 2026-10-14 (TEAM_UPDATE task 2, Lev's ruling: clothing colour may change; the 20 public features must stay)
  `check(..., ruling="lev2026")` is now the default; `ruling="v1"` reproduces the old behaviour exactly (and is what
  `calibrate` uses, so the AUC-calibrated tau_edge / tau_contrast and the 0.986 AUC are unchanged).
  lev2026 differs from v1 for three objects only; every other object keeps the v1 rule (edge_corr + contrast_keep):
  * driver (1): structure only. edge_corr is computed on a band around the silhouette (dilate 6 px minus erode 6 px),
    i.e. the driver's outline against its surroundings, and there is NO contrast_keep test. A repainted shirt used to
    fail because the shirt/skin/background contrast inside the (whole-body) mask changed.
  * driver_seatbelt (5): visibility only, measured in the GENERATED image with absolute thresholds (nothing is
    relative to the render). The belt is cut into horizontal bands of 24 rows; each pixel of the thin ring around it
    (dilate 4 px minus dilate 1 px, belt excluded) is compared with the colour of the NEAREST belt pixel (mask eroded
    2 px), i.e. per side, not against a mean over a ring that mixes shirt and background (a mean-RGB version flagged
    belts that are plainly visible by eye). A band is visible if >= tau["belt_ring_frac"] (0.25) of its ring pixels
    differ by >= tau["belt_px_dist"] (20, Euclidean RGB on 0-255). The belt passes if >= tau["belt_vis"] (0.5) of its
    bands are visible. Measured on 7 scenes: untouched renders 0.75-0.93, v3c/v3d 0.63-1.0, the same renders darkened
    to 25% brightness 0.38-0.85 (the belt melts into the dark). Limitation: a belt painted over with its neighbours'
    colours is NOT reliably caught (0.5-0.9); v3c/v3d never do that, they recolour the shirt.
    A coarse safety net is added: the belt must also keep edge_corr >= tau["belt_edge"] (0.3, absolute and much looser
    than the v1 0.59; recoloured shirts give 0.45-0.90, a belt shifted by 8 px 0.02-0.19). V0.3's `belt_to_shirt`
    (flat paint-over) gave 0.25-0.54, so it is caught in 1 of 7 scenes only: a clean paint-over cannot be told from a
    shirt recolour by edges once edge contrast is no longer compared with the render (Lev's ruling) - eyeball it.
  * driver_phone (15): SKIPPED (listed under rep["skipped"]). The id mapping is right (15 = driver_phone in the legend,
    the colour table and targeted.py; the decoded colour matches the legend at that exposure) but the ORGANISERS'
    instance_seg puts the phone label on the phone-at-the-ear pose in every scene: a near constant blob (bbox x 626-667,
    y 211-287 in 34 of the 39 YES paired scenes). It sits on the phone only when the render also has the phone at the
    ear (00006, 00009); when the phone is in the lap/hand (00008, 00047, 00054, ...) it lies on the neck/chin, and the
    real phone pixels are labelled `driver`. edge_corr there only measured skin smoothing on the neck (v3c: 11 false
    flags). Figure: Kernels/V1.7_mask-check-v2/figures/phone_mask_vs_render.jpg.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
# env overrides (2026-10-27): ISU_VC_DATA / ISU_VC_MASKS / ISU_VC_OUT calibrate on the scene_v4 renders + masks_v3
DATA = Path(os.environ.get("ISU_VC_DATA", ROOT / "Raw Dataset Collection" / "V0" / "base"))
MASKS = Path(os.environ.get("ISU_VC_MASKS", ROOT / "Processed Dataset" / "masks_v2"))
OUT = Path(os.environ.get("ISU_VC_OUT", ROOT / "Processed Dataset" / "validity_v1"))
MIN_PX = 150
PROTECTED = {1: "driver", 2: "passenger_codriver", 3: "passenger_rear_left", 4: "passenger_rear_right",
             5: "driver_seatbelt", 6: "codriver_seatbelt", 7: "rear_left_seatbelt", 8: "rear_right_seatbelt",
             9: "phone_codriver", 10: "cola_bottle", 11: "cola_can", 12: "suitcase", 13: "baby_seat",
             14: "baby", 15: "driver_phone"}
TAU = {"edge": 0.6, "contrast": 0.5, "belt_vis": 0.5, "belt_edge": 0.3, "belt_px_dist": 20.0, "belt_ring_frac": 0.25, "belt_band": 24}  # overwritten by calibrate -> validity_v1/thresholds.json
if (OUT / "thresholds.json").exists():
    TAU.update(json.loads((OUT / "thresholds.json").read_text()))


def _luma(img):
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _grad(l):
    gy, gx = np.gradient(l)
    return np.hypot(gx, gy)


def _dilate(m, r):
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * r + 1))) > 0


def _erode(m, r):
    return ~_dilate(~m, r)


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


# lev2026 ruling: objects the mask cannot judge, and why
SKIP_LEV2026 = {"driver_phone": "instance_seg class 15 is a fixed phone-at-ear blob, not on the phone in lap scenes (see header)"}


def _edge_corr(gs, gg, region):
    a, b = gs[region], gg[region]
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 1.0


def _belt_visibility(garr, m, tau):
    """Fraction of 24-row bands of the belt that stand out from their thin surrounding ring (see header)."""
    from scipy import ndimage as ndi
    core = _erode(m, 2)
    core = core if core.sum() >= 30 else (_erode(m, 1) if _erode(m, 1).sum() >= 30 else m)
    ring = _dilate(m, 4) & ~_dilate(m, 1) & ~m
    if not ring.any() or not core.any():
        return 1.0, 0
    idx = ndi.distance_transform_edt(~core, return_distances=False, return_indices=True)
    ys, xs = np.nonzero(ring)
    nearest = garr[idx[0][ys, xs], idx[1][ys, xs]]               # colour of the closest belt-core pixel
    d = np.linalg.norm(garr[ys, xs] - nearest, axis=1)
    band = ys // int(tau["belt_band"])
    vis = []
    for b in np.unique(band):
        sel = band == b
        if sel.sum() >= 30:
            vis.append(float((d[sel] >= tau["belt_px_dist"]).mean()) >= tau["belt_ring_frac"])
    if not vis:
        return float((d >= tau["belt_px_dist"]).mean() >= tau["belt_ring_frac"]), 1
    return float(np.mean(vis)), len(vis)


def check(sim, gen, mask, tau=None, ruling="lev2026"):
    assert ruling in ("lev2026", "v1"), ruling
    tau = {**TAU, **(tau or {})}
    ls, lg = _luma(sim), _luma(gen)
    gs, gg = _grad(ls), _grad(lg)
    garr = np.asarray(gen.convert("RGB"), dtype=np.float32)
    objects, skipped = {}, {}
    for cid, name in PROTECTED.items():
        m = mask == cid
        if m.sum() < MIN_PX:
            continue
        if ruling == "lev2026" and name in SKIP_LEV2026:
            skipped[name] = SKIP_LEV2026[name]
            continue
        if ruling == "lev2026" and name == "driver":
            band = _dilate(m, 6) & ~_erode(m, 6)
            edge = _edge_corr(gs, gg, band)
            objects[name] = {"px": int(m.sum()), "edge_corr": round(edge, 4), "contrast_keep": None,
                             "pass": edge >= tau["edge"]}
            continue
        if ruling == "lev2026" and name == "driver_seatbelt":
            vis, n = _belt_visibility(garr, m, tau)
            edge = _edge_corr(gs, gg, _dilate(m, 6))
            objects[name] = {"px": int(m.sum()), "edge_corr": round(edge, 4), "belt_vis": round(vis, 3),
                             "belt_bands": n, "contrast_keep": None,
                             "pass": vis >= tau["belt_vis"] and edge >= tau["belt_edge"]}
            continue
        region = _dilate(m, 6)
        ring = region & ~_dilate(m, 2)
        edge = _edge_corr(gs, gg, region)
        zs, zg = _z(ls[region]), _z(lg[region])
        ins, rin = m[region], ring[region]
        cs = abs(zs[ins].mean() - zs[rin].mean()) if rin.any() else 0.0
        cg = abs(zg[ins].mean() - zg[rin].mean()) if rin.any() else 0.0
        keep = float(cg / cs) if cs > 0.15 else 1.0  # low-contrast objects in the render: ratio is meaningless
        objects[name] = {"px": int(m.sum()), "edge_corr": round(edge, 4), "contrast_keep": round(keep, 4),
                         "pass": edge >= tau["edge"] and keep >= tau["contrast"]}
    # worst = first failing object (lowest edge_corr; belt/visibility failures sort by their own score), else lowest edge
    def key(kv):
        o = kv[1]
        sc = o["edge_corr"] if o.get("edge_corr") is not None else o.get("belt_vis", 0)
        return (o["pass"], sc)
    worst = min(objects.items(), key=key, default=(None, {}))
    return {"pass": all(o["pass"] for o in objects.values()), "worst": {"object": worst[0], **worst[1]},
            "objects": objects, "skipped": skipped, "ruling": ruling}


def calibrate():
    """Score the V0.3 ladder locally (60 paired + synth50) and pick thresholds."""
    import sys
    sys.path.insert(0, str(ROOT / "Scripts"))
    import v03_edits as V
    synth = [s for s in json.loads((ROOT / "Processed Dataset" / "splits_v1" / "synth100.json").read_text())[::2]
             if (MASKS / f"{s}_mask.png").exists()]  # 01030-01059 are renamed back to the withheld 00030-00059 (2026-10-27)
    from allowed_scenes import allowed  # scenes 00030-00059 are withheld (Lev, 2026-10-22)
    paired = sorted(p.name[:-9] for p in (DATA / "real").glob("*_real.jpg") if allowed(p.name[:-9]))
    rows = []
    for s in paired + synth:
        sim = Image.open(DATA / "images" / f"{s}_sim.png").convert("RGB")
        mask = np.asarray(Image.open(MASKS / f"{s}_mask.png"))
        for e, (kind, fn) in V.EDITS.items():
            if kind == "tiny":
                continue
            out = fn(sim, mask)
            if out is None:
                continue
            r = check(sim, out, mask, tau={"edge": -1, "contrast": -1}, ruling="v1")
            objs = r["objects"]
            if not objs:
                continue
            rows.append({"stem": s, "edit": e, "kind": kind,
                         "min_edge": min(o["edge_corr"] for o in objs.values()),
                         "min_contrast": min(o["contrast_keep"] for o in objs.values())})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ladder_scores.json").write_text(json.dumps(rows))
    valid = [r for r in rows if r["kind"] == "valid"]
    invalid = [r for r in rows if r["kind"] == "invalid"]
    best = None
    for te in np.arange(0.30, 0.96, 0.01):
        for tc in np.arange(0.10, 0.91, 0.02):
            fp = np.mean([(r["min_edge"] < te) or (r["min_contrast"] < tc) for r in valid])
            tp = np.mean([(r["min_edge"] < te) or (r["min_contrast"] < tc) for r in invalid])
            if fp <= 0.02 and (best is None or tp > best[2]):
                best = (round(float(te), 2), round(float(tc), 2), float(tp), float(fp))
    te, tc, tp, fp = best
    (OUT / "thresholds.json").write_text(json.dumps({"edge": te, "contrast": tc}))
    print(f"thresholds edge={te} contrast={tc}: invalid caught {tp:.1%}, valid flagged {fp:.1%}")
    for e in sorted({r["edit"] for r in rows}):
        rs = [r for r in rows if r["edit"] == e]
        caught = np.mean([(r["min_edge"] < te) or (r["min_contrast"] < tc) for r in rs])
        print(f"  {e:18s} {rs[0]['kind']:7s} n={len(rs):3d} flagged {caught:6.1%}  "
              f"median min_edge {np.median([r['min_edge'] for r in rs]):.3f}  "
              f"median min_contrast {np.median([r['min_contrast'] for r in rs]):.3f}")
    ye = [r["min_edge"] for r in invalid]
    ne = [r["min_edge"] for r in valid]
    auc = np.mean([(a < b) + 0.5 * (a == b) for a in ye for b in ne])
    print(f"AUC (edge score, invalid vs valid) = {auc:.3f}   (SAM in V0.3: 0.63)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate"])
    ap.parse_args()
    calibrate()
