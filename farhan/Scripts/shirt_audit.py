"""TEAM_UPDATE 2026-10-14 (third list) task 2: audit Ishmam's `attack_dark_shirt` mask on all 1,060 renders.

For every render, run attack_dark_shirt (track_a/sim2real/attacks.py, default colour) and take the painted region
(pixels the attack changed). Compare it with our masks_v2 driver silhouette (class 1) and driver belt (class 5):
  out_px   painted pixels more than 2 px outside driver + belt   (should be 0)
  warm_px  painted pixels that were warm in the render (R > B, skin: face, neck, arms)  (should be ~0)
  head_px  painted pixels in the top 22% of the driver's bounding box (face, hair, neck)
Writes shirt_audit.json (per scene + summary) and a contact sheet of the worst scenes (render | attacked | overlay).

  ISU_DATA=<base> ISU_MASKS=<masks_v2> ISU_SIM2REAL=<dir holding the sim2real package> python Scripts/shirt_audit.py

ISU_SHIRT=v3e (fourth task list, 2026-10-15) audits Ishmam's v3e mask instead: attack_dark_shirt_v3e with the label's
driver_tshirt_color, class map from masks_v2 (segmentation.use_masks_v2). ISU_GEN=<dir of generated <stem>.png> adds
a contact sheet of render | attacked | generated for every painted scored scene (the misfires are judged by eye there).
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

DATA = Path(os.environ["ISU_DATA"])
MASKS = Path(os.environ["ISU_MASKS"])
OUT = Path(os.environ.get("ISU_OUT", "shirt_audit"))
sys.path.insert(0, os.environ["ISU_SIM2REAL"])
from sim2real.attacks import attack_dark_shirt  # noqa: E402
from sim2real import segmentation  # noqa: E402
from sim2real.segmentation import class_map  # noqa: E402

SHIRT = os.environ.get("ISU_SHIRT", "v3d")
GEN = Path(os.environ["ISU_GEN"]) if os.environ.get("ISU_GEN") else None
if SHIRT == "v3e":
    from sim2real.attacks import attack_dark_shirt_v3e  # noqa: E402
    segmentation.use_masks_v2(MASKS)


def attack(img, stem):
    if SHIRT != "v3e":
        return attack_dark_shirt(img, class_map(DATA, stem))
    label = json.loads((DATA / "labels" / f"{stem}.json").read_text())
    return attack_dark_shirt_v3e(img, class_map(DATA, stem), tshirt=label.get("driver_tshirt_color"))

DRIVER, BELT = 1, 5
HEAD_FRAC, WARM, CHANGE = 0.22, 0.07, 6


def audit(stem):
    img = np.asarray(Image.open(DATA / "images" / f"{stem}_sim.png").convert("RGB"))
    out = attack(img, stem)
    painted = np.abs(out.astype(int) - img.astype(int)).max(-1) > CHANGE
    m = np.asarray(Image.open(MASKS / f"{stem}_mask.png"))
    person = cv2.dilate(np.isin(m, [DRIVER, BELT]).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    f = img.astype(np.float32)
    warm = (f[..., 0] - f[..., 2]) / (f.mean(-1) + 1) > WARM
    head = np.zeros_like(painted)
    ys, xs = np.nonzero(m == DRIVER)
    if len(ys):
        y0, y1 = ys.min(), ys.max()
        head[y0:int(y0 + HEAD_FRAC * (y1 - y0)), xs.min():xs.max() + 1] = True
        head &= m == DRIVER
    r = {"painted_px": int(painted.sum()), "out_px": int((painted & ~person).sum()),
         "warm_px": int((painted & warm).sum()), "head_px": int((painted & head).sum())}
    r["bad_px"] = r["out_px"] + r["warm_px"] + r["head_px"]
    return r, img, out, painted & ~person, painted & (warm | head)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.name[:-8] for p in (DATA / "images").glob("*_sim.png"))
    res, t0 = {}, time.time()
    for i, s in enumerate(stems, 1):
        res[s] = audit(s)[0]
        if i % 50 == 0 or i == len(stems):
            el = time.time() - t0
            print(f"[{el:6.0f}s] {i}/{len(stems)} ETA {el / i * (len(stems) - i):.0f}s", flush=True)
    hit = {s: r for s, r in res.items() if r["painted_px"]}
    worst = sorted(hit, key=lambda s: -hit[s]["bad_px"])[:12]
    q = lambda k: [int(np.percentile([r[k] for r in hit.values()], p)) for p in (50, 95, 100)] if hit else []  # noqa: E731
    summary = {
        "shirt_mask": SHIRT, "scenes": len(res), "painted": len(hit), "skipped_no_light_shirt": len(res) - len(hit),
        "scored60_painted": sum(1 for s in hit if int(s[-5:]) < 60),
        **{f"{k}_p50_p95_max": q(k) for k in ("painted_px", "out_px", "warm_px", "head_px")},
        **{f"scenes_{k}_over_{t}": sum(1 for r in hit.values() if r[k] > t)
           for k in ("out_px", "warm_px", "head_px") for t in (50, 500)},
        "worst": worst, "scored60_painted_stems": sorted(s for s in hit if int(s[-5:]) < 60)}
    (OUT / "shirt_audit.json").write_text(json.dumps({"summary": summary, "scenes": res}, indent=1))
    print("SUMMARY", json.dumps(summary), flush=True)
    rows = []
    for s in worst:
        r, img, out, outside, skin = audit(s)
        ov = out.copy()
        ov[outside] = (255, 0, 255)
        ov[skin] = (0, 255, 0)
        row = Image.fromarray(np.concatenate([img, out, ov], 1)).resize((1440, 270))
        ImageDraw.Draw(row).text((6, 4), f"{s} out {r['out_px']} warm {r['warm_px']} head {r['head_px']}",
                                 fill=(255, 255, 0))
        rows.append(np.asarray(row))
    if rows:
        Image.fromarray(np.concatenate(rows, 0)).save(OUT / "worst_scenes.jpg", quality=88)
    if GEN is not None:
        rows = []
        for s in summary["scored60_painted_stems"]:
            img = np.asarray(Image.open(DATA / "images" / f"{s}_sim.png").convert("RGB"))
            gen = np.asarray(Image.open(GEN / f"{s}.png").convert("RGB").resize((960, 540)))
            row = Image.fromarray(np.concatenate([img, attack(img, s), gen], 1)).resize((1440, 270))
            ImageDraw.Draw(row).text((6, 4), s, fill=(255, 255, 0))
            rows.append(np.asarray(row))
        for k in range(0, len(rows), 10):
            Image.fromarray(np.concatenate(rows[k:k + 10], 0)).save(OUT / f"scored_painted_{k // 10}.jpg", quality=88)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
