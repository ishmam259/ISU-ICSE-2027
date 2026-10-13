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
  rep = check(sim_img, gen_img, mask)   # {"pass": bool, "worst": {...}, "objects": {...}}
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Raw Dataset Collection" / "V0" / "base"
MASKS = ROOT / "Processed Dataset" / "masks_v2"
OUT = ROOT / "Processed Dataset" / "validity_v1"
MIN_PX = 150
PROTECTED = {1: "driver", 2: "passenger_codriver", 3: "passenger_rear_left", 4: "passenger_rear_right",
             5: "driver_seatbelt", 6: "codriver_seatbelt", 7: "rear_left_seatbelt", 8: "rear_right_seatbelt",
             9: "phone_codriver", 10: "cola_bottle", 11: "cola_can", 12: "suitcase", 13: "baby_seat",
             14: "baby", 15: "driver_phone"}
TAU = {"edge": 0.6, "contrast": 0.5}  # overwritten by calibrate -> validity_v1/thresholds.json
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


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def check(sim, gen, mask, tau=None):
    tau = tau or TAU
    ls, lg = _luma(sim), _luma(gen)
    gs, gg = _grad(ls), _grad(lg)
    objects = {}
    for cid, name in PROTECTED.items():
        m = mask == cid
        if m.sum() < MIN_PX:
            continue
        region = _dilate(m, 6)
        ring = region & ~_dilate(m, 2)
        a, b = gs[region], gg[region]
        edge = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 1.0
        zs, zg = _z(ls[region]), _z(lg[region])
        ins, rin = m[region], ring[region]
        cs = abs(zs[ins].mean() - zs[rin].mean()) if rin.any() else 0.0
        cg = abs(zg[ins].mean() - zg[rin].mean()) if rin.any() else 0.0
        keep = float(cg / cs) if cs > 0.15 else 1.0  # low-contrast objects in the render: ratio is meaningless
        objects[name] = {"px": int(m.sum()), "edge_corr": round(edge, 4), "contrast_keep": round(keep, 4),
                         "pass": edge >= tau["edge"] and keep >= tau["contrast"]}
    worst = min(objects.items(), key=lambda kv: (kv[1]["pass"], kv[1]["edge_corr"]), default=(None, {}))
    return {"pass": all(o["pass"] for o in objects.values()), "worst": {"object": worst[0], **worst[1]},
            "objects": objects}


def calibrate():
    """Score the V0.3 ladder locally (60 paired + synth50) and pick thresholds."""
    import sys
    sys.path.insert(0, str(ROOT / "Scripts"))
    import v03_edits as V
    synth = json.loads((ROOT / "Processed Dataset" / "splits_v1" / "synth100.json").read_text())[::2]
    paired = sorted(p.name[:-9] for p in (DATA / "real").glob("*_real.jpg"))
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
            r = check(sim, out, mask, tau={"edge": -1, "contrast": -1})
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
