"""Task 1 (TEAM_UPDATE 2026-10-26): the dataset's instance_seg PNGs since 17 Oct carry exact legend colours. Decode them by
exact colour match and compare class by class with masks_v2 (decoded from the old tone-mapped PNGs).

  python Scripts/newseg_check.py   -> Processed Dataset/newseg_check/{compare.json, sheet_*.jpg}
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "Raw Dataset Collection" / "V1_newseg"
OLD = ROOT / "Raw Dataset Collection" / "V0" / "base"
V2 = ROOT / "Processed Dataset" / "masks_v2"
OUT = ROOT / "Processed Dataset" / "newseg_check"
CLASSES = json.loads((NEW / "instance_seg" / "instance_seg_class_map.json").read_text())
NAMES = {c["id"]: c["name"] for c in CLASSES}


def decode_new(stem):
    """Exact legend colour -> class id; 255 where no legend colour matches."""
    a = np.asarray(Image.open(NEW / "instance_seg" / f"{stem}_instance_seg.png").convert("RGB")).astype(int)
    key = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    out = np.full(key.shape, 255, np.uint8)
    for c in CLASSES:
        r, g, b = c["color_rgb"]
        out[key == ((r << 16) | (g << 8) | b)] = c["id"]
    return out


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.name[:12] for p in (NEW / "instance_seg").glob("*_instance_seg.png"))
    rows, totals = {}, {}
    for s in stems:
        n, o = decode_new(s), np.asarray(Image.open(V2 / f"{s}_mask.png"))
        lab = json.loads((OLD / "labels" / f"{s}.json").read_text())
        r = {"render_same": md5(NEW / "images" / f"{s}_sim.png") == md5(OLD / "images" / f"{s}_sim.png"),
             "unmatched_px": int((n == 255).sum()), "agree": round(float((n == o).mean()), 4), "classes": {}}
        for cid, name in NAMES.items():
            pn, po = n == cid, o == cid
            if not pn.any() and not po.any():
                continue
            inter, union = int((pn & po).sum()), int((pn | po).sum())
            r["classes"][name] = {"new_px": int(pn.sum()), "v2_px": int(po.sum()), "iou": round(inter / union, 3)}
            t = totals.setdefault(name, [0, 0, 0, 0])
            t[0] += inter; t[1] += union; t[2] += int(pn.sum()); t[3] += int(po.sum())
        r["labels"] = {k: lab.get(k) for k in ("baby", "baby_seat", "driver_safety_belt", "codriver_safety_belt",
                                              "passenger_rear_right_safety_belt", "suitcase")}
        rows[s] = r
    summary = {k: {"iou": round(v[0] / max(v[1], 1), 3), "new_px": v[2], "v2_px": v[3]} for k, v in totals.items()}
    (OUT / "compare.json").write_text(json.dumps({"summary": summary, "scenes": rows}, indent=1))
    for k, v in sorted(summary.items(), key=lambda kv: kv[1]["iou"]):
        print(f"{k:22s} IoU {v['iou']:.3f}  new {v['new_px']:8d}  v2 {v['v2_px']:8d}")
    print("renders unchanged:", sum(r["render_same"] for r in rows.values()), "/", len(rows),
          "| unmatched px max:", max(r["unmatched_px"] for r in rows.values()))
    return rows


COL = {5: (255, 230, 0), 6: (255, 230, 0), 8: (255, 230, 0), 7: (255, 230, 0), 13: (0, 120, 255), 14: (0, 255, 255),
       12: (255, 0, 255), 1: (255, 40, 40), 15: (0, 255, 0)}


def overlay(img, m):
    a = np.asarray(img, float).copy()
    for cid, c in COL.items():
        a[m == cid] = 0.45 * a[m == cid] + 0.55 * np.array(c)
    return Image.fromarray(a.astype(np.uint8))


def sheet(stems, path):
    """Per scene: render | masks_v2 overlay | new-format overlay | difference (white = classes disagree)."""
    w, h = 320, 180
    canvas = Image.new("RGB", (4 * w, 18 + h * len(stems)), "white")
    d = ImageDraw.Draw(canvas)
    for j, t in enumerate(["render", "masks_v2", "new format (exact colour)", "disagree"]):
        d.text((j * w + 4, 3), t, fill="black")
    for i, s in enumerate(stems):
        img = Image.open(NEW / "images" / f"{s}_sim.png").convert("RGB")
        n, o = decode_new(s), np.asarray(Image.open(V2 / f"{s}_mask.png"))
        tiles = [img, overlay(img, o), overlay(img, n), Image.fromarray(((n != o) * 255).astype(np.uint8)).convert("RGB")]
        for j, t in enumerate(tiles):
            canvas.paste(t.resize((w, h)), (j * w, 18 + i * h))
        d.text((4, 18 + i * h + 4), s[-5:], fill="yellow")
    canvas.save(path, quality=90)


def build_v3():
    """masks_v3: every new-format instance_seg PNG decoded by exact legend colour (unmatched -> 0 background)."""
    out = ROOT / "Processed Dataset" / "masks_v3"
    out.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.name[:12] for p in (NEW / "instance_seg").glob("*_instance_seg.png"))
    bad = 0
    for s in stems:
        m = decode_new(s)
        bad += int((m == 255).sum())
        m[m == 255] = 0
        Image.fromarray(m).save(out / f"{s}_mask.png")
    print(f"masks_v3: {len(stems)} scenes, unmatched px {bad}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["build"]:
        build_v3()
        raise SystemExit
    rows = main()
    pick = ["sample_00001", "sample_00003", "sample_00008", "sample_00013", "sample_00025", "sample_00027",
            "sample_00060", "sample_00062", "sample_00063", "sample_00066", "sample_00067", "sample_00080"]
    sheet(pick[:6], OUT / "sheet_scored.jpg")
    sheet(pick[6:], OUT / "sheet_synthetic.jpg")
