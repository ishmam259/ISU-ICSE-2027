"""Decode the ISU-Challenge instance-segmentation PNGs into class-id masks.

The PNGs are the legend colours rendered through Blender's AgX view transform at the scene's
`exposure_compensation`, then anti-aliased, so legend colours never appear verbatim. We model
    observed = C( AgX( legend/255 * 2**exposure ) )
with AgX approximated (Sobotka's polynomial) and C a quadratic colour correction fitted on the
always-present classes (car_interior, seat, exterior, driver). Each pixel gets the nearest predicted class
colour among the classes the label says can be present; cola_bottle vs driver_seatbelt (nearly the
same colour) is resolved with a location prior.

  python Scripts/seg_decode.py fit                  # fit C -> Processed Dataset/masks_v2/seg_model.json
  python Scripts/seg_decode.py decode [--stems ..]  # masks_v2/<stem>_mask.png (uint8 class ids) + report
  python Scripts/seg_decode.py decode --unconstrained   # ignore labels; tests presence agreement honestly
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Raw Dataset Collection" / "V0" / "base"
OUT = ROOT / "Processed Dataset" / "masks_v2"  # v2 (2026-10-13): driver/baby-seat swap fix
CLASSES = json.loads((DATA / "instance_seg" / "instance_seg_class_map.json").read_text())
NAMES = [c["name"] for c in CLASSES]
LEGEND = np.array([c["color_rgb"] for c in CLASSES], float)
ID = {n: i for i, n in enumerate(NAMES)}

INSET = np.array([[0.842479062253094, 0.0423282422610123, 0.0423756549057051],
                  [0.0784335999999992, 0.878468636469772, 0.0784336],
                  [0.0792237451477643, 0.0791661274605434, 0.879142973793104]])
OUTSET = np.array([[1.19687900512017, -0.0528968517574562, -0.0529716355144438],
                   [-0.0980208811401368, 1.15190312990417, -0.0980434501171241],
                   [-0.0990297440797205, -0.0989611768448433, 1.15107367264116]])


def agx(lin):
    v = np.log2(np.maximum(lin @ INSET, 1e-10))
    v = np.clip((v + 12.47393) / 16.5, 0, 1)
    v2 = v * v
    v4 = v2 * v2
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232
    return np.clip(v @ OUTSET, 0, 1) * 255


def features(rgb):
    r, g, b = rgb[..., 0] / 255, rgb[..., 1] / 255, rgb[..., 2] / 255
    return np.stack([r, g, b, r * g, r * b, g * b, r * r, g * g, b * b, np.ones_like(r)], -1)


def predict_colours_model(exposure, model):
    base = agx(LEGEND / 255 * 2 ** exposure)
    return np.clip(features(base) @ np.array(model["W"]), 0, 255)


_TABLE = None


def predict_colours(exposure, model, min_f1=0.9):
    """Class colours at an exposure: empirical table (colour_table.json) where discovery was reliable, interpolated
    in exposure; endpoints missing for a class are filled with the 1.1 colour shifted by the AgX model's change;
    classes never discovered fall back to the AgX model."""
    global _TABLE
    path = OUT / "colour_table.json"
    if not path.exists():
        return predict_colours_model(exposure, model)
    if _TABLE is None:
        _TABLE = json.loads(path.read_text())
    keys = [float(k) for k in _TABLE["key_exposures"]]
    out = predict_colours_model(exposure, model)
    for name, i in ID.items():
        pts = {}
        for k in keys:
            col = _TABLE["colours"][str(k)].get(name)
            if col is None or _TABLE["discovery_f1"][str(k)].get(name, 0) < min_f1:
                continue
            # an optional class whose discovered colour is (almost) an always-present class colour is a
            # co-occurrence artefact (e.g. cola_bottle ~ seat at exposure 2.0): do not trust it
            always = [_TABLE["colours"][str(k)].get(a) for a in ("seat", "car_interior", "exterior", "driver")]
            if name not in ("seat", "car_interior", "exterior", "driver", "background") and any(
                    a is not None and np.abs(np.array(a) - np.array(col)).max() < 10 for a in always):
                continue
            pts[k] = np.array(col, float)
        if not pts:
            continue
        anchor = 1.1 if 1.1 in pts else next(iter(pts))
        for k in keys:
            if k not in pts:
                pts[k] = pts[anchor] + predict_colours_model(k, model)[i] - predict_colours_model(anchor, model)[i]
        xs = sorted(pts)
        out[i] = [np.interp(exposure, xs, [pts[x][ch] for x in xs]) for ch in range(3)]
    return np.clip(out, 0, 255)


def label_of(stem):
    return json.loads((DATA / "labels" / f"{stem}.json").read_text())


def seg_of(stem):
    return np.array(Image.open(DATA / "instance_seg" / f"{stem}_instance_seg.png").convert("RGB")).astype(float)


def big_colours(seg, min_px=1500):
    u, n = np.unique(seg.reshape(-1, 3).astype(int), axis=0, return_counts=True)
    return u[n >= min_px].astype(float), n[n >= min_px]


def fit(stems, fit_classes=("car_interior", "seat", "exterior", "driver"), tol=45):
    X, Y = [], []
    for stem in stems:
        lab, seg = label_of(stem), seg_of(stem)
        base = agx(LEGEND / 255 * 2 ** lab["exposure_compensation"])
        u, _ = big_colours(seg)
        for name in fit_classes:
            d = np.abs(u - base[ID[name]]).max(1)
            if len(d) and d.min() < tol:
                X.append(features(base[ID[name]]))
                Y.append(u[d.argmin()])
    X, Y = np.array(X), np.array(Y)
    W, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = np.abs(X @ W - Y)
    return {"W": W.tolist(), "fit_classes": list(fit_classes), "n_points": len(X),
            "fit_mae": float(res.mean()), "fit_max": float(res.max())}


def allowed_classes(lab):
    yes = lambda k: lab.get(k) == "YES"
    allow = {"background", "seat", "car_interior", "exterior", "driver"}
    pairs = [("driver_safety_belt", "driver_seatbelt"), ("driver_phone", "driver_phone"),
             ("passenger_codriver", "passenger_codriver"), ("codriver_safety_belt", "codriver_seatbelt"),
             ("passenger_rear_seat_left", "passenger_rear_left"),
             ("passenger_rear_left_safety_belt", "rear_left_seatbelt"),
             ("passenger_rear_seat_right", "passenger_rear_right"),
             ("passenger_rear_right_safety_belt", "rear_right_seatbelt"),
             ("phone_codriver_seat", "phone_codriver"), ("colabottle_codriver_seat", "cola_bottle"),
             ("colacan_codriver_seat", "cola_can"), ("suitcase", "suitcase"), ("baby_seat", "baby_seat"),
             ("baby", "baby")]
    for key, cls in pairs:
        if yes(key):
            allow.add(cls)
    return allow


ALWAYS_PRESENT = ("background", "seat", "car_interior", "exterior", "driver")


def self_calibrate(seg, pred, allow, model_pred, tol=6.0, min_px=25, min_found=60, max_jump=70.0):
    """Per image: a labelled class with < min_found pixels near its predicted colour takes the largest colour
    plateau that no allowed class explains, choosing the plateau nearest to the class's predicted colour (table or
    AgX model). Fixes classes whose table colour is missing or wrong at this exposure."""
    pred = pred.copy()
    u, inv, n = np.unique(seg.reshape(-1, 3).astype(int), axis=0, return_inverse=True, return_counts=True)
    xs = np.broadcast_to(np.arange(seg.shape[1])[None, :], seg.shape[:2]).ravel()
    right = np.bincount(inv.ravel(), weights=(xs >= seg.shape[1] // 2).astype(float), minlength=len(u))
    keep = n >= min_px
    u, n, right = u[keep].astype(float), n[keep], right[keep]
    # always-present classes first: snap each to the largest plateau within 40 of its prediction
    claimed = np.zeros(len(u), bool)
    for name in ("car_interior", "exterior", "seat", "driver"):
        i = ID[name]
        near = (np.abs(u - pred[i]).max(1) < 40) & ~claimed
        if near.any():
            # the driver sits on the image right; the baby seat (similar colour after tone mapping, often larger)
            # sits on the left. Rank driver candidates by their right-half pixels, not total size (masks_v2 fix).
            score = right[near] if name == "driver" else n[near]
            k = np.where(near)[0][score.argmax()]
            pred[i] = u[k]
            claimed |= np.abs(u - u[k]).max(1) < tol
    for _ in range(3):
        ids = [ID[c] for c in allow]
        d = np.sqrt(((u[:, None, :] - pred[None, ids, :]) ** 2).sum(-1))
        explained = d.min(1) < tol
        found = {i: n[(d.argmin(1) == j) & explained].sum() for j, i in enumerate(ids)}
        missing = [i for i in ids if found[i] < min_found and NAMES[i] not in ALWAYS_PRESENT]
        # a plateau near any expected class colour (or near an always-present class) is never up for grabs
        near = d.min(1) < 2.5 * tol
        free = ~near
        if not missing or not free.any():
            break
        changed = False
        for i in sorted(missing, key=lambda i: -found[i]):
            cand = np.where(free)[0]
            if not len(cand):
                break
            guess = [pred[i], model_pred[i]]
            dist = np.min([np.abs(u[cand] - g).max(1) for g in guess], axis=0)
            k = cand[dist.argmin()]
            if dist.min() > max_jump:
                continue
            # take the plateau with that colour and its near neighbours
            pred[i] = u[k]
            free &= np.abs(u - u[k]).max(1) >= tol
            changed = True
        if not changed:
            break
    return pred


def decode(stem, model, constrain=True):
    lab, seg = label_of(stem), seg_of(stem)
    pred = predict_colours(lab["exposure_compensation"], model)
    allow = allowed_classes(lab) if constrain else set(NAMES)
    if constrain:
        pred = self_calibrate(seg, pred, allow, predict_colours_model(lab["exposure_compensation"], model))
    ids = np.array(sorted(ID[n] for n in allow))
    # classify each distinct colour once (a few thousand) instead of every pixel (518k)
    u, inv = np.unique(seg.reshape(-1, 3), axis=0, return_inverse=True)
    d = ((u[:, None, :] - pred[None, ids, :]) ** 2).sum(-1)
    ucls = ids[d.argmin(-1)].astype(np.uint8)
    # masks_v2 fix: the driver is always on the image right. A colour plateau decoded as "driver" whose pixels are
    # centred on the left half is the baby seat (similar colour after tone mapping) when the label has one.
    if "baby_seat" in allow:
        xs_all = np.broadcast_to(np.arange(seg.shape[1])[None, :], seg.shape[:2]).ravel()
        cnt = np.bincount(inv.ravel(), minlength=len(u))
        mean_x = np.bincount(inv.ravel(), weights=xs_all, minlength=len(u)) / np.maximum(cnt, 1)
        ucls[(ucls == ID["driver"]) & (mean_x < 0.42 * seg.shape[1]) & (cnt >= 200)] = ID["baby_seat"]
    cls = ucls[inv.ravel()].reshape(seg.shape[:2])
    dist = np.sqrt(d.min(-1))[inv.ravel()].reshape(seg.shape[:2])
    # belt vs bottle share a colour: the bottle lies on the co-driver seat (image left), the belt crosses
    # the driver (image right). Without labels, keep both and split by side.
    pair = [ID["cola_bottle"], ID["driver_seatbelt"]]
    both = np.isin(cls, pair)
    xx = np.broadcast_to(np.arange(seg.shape[1])[None, :], cls.shape)
    if "driver_seatbelt" in allow:
        cls[both & (xx >= 480)] = ID["driver_seatbelt"]
    if "cola_bottle" in allow:
        cls[both & (xx < 480)] = ID["cola_bottle"]
    # side prior: driver_phone sits with the driver (image right); co-driver-seat objects on the left. At exposure
    # 0.0 the colour table confuses driver_phone with cola_bottle (they co-occur), so a driver_phone blob centred on
    # the co-driver side is relabelled as the co-driver-seat object the label allows.
    dp = cls == ID["driver_phone"]
    if dp.sum() and xx[dp].mean() < 480:
        left = dp & (xx < 480)
        target = next((c for c in ("cola_bottle", "phone_codriver", "cola_can") if c in allow), None)
        cls[left] = ID[target] if target else ID["seat"]
    return cls, dist


def presence(cls, min_px, dist=None, tol=6.0):
    """Classes with >= min_px pixels whose colour is within tol of the class colour (anti-aliased edge pixels,
    which blend two classes, are not counted)."""
    if dist is not None:
        cls = np.where(dist < tol, cls, 255)
    ids, n = np.unique(cls, return_counts=True)
    keep = ids != 255
    ids, n = ids[keep], n[keep]
    return {NAMES[i]: int(c) for i, c in zip(ids, n) if c >= min_px}


CHECK = {"driver_seatbelt": "driver_safety_belt", "driver_phone": "driver_phone",
         "passenger_codriver": "passenger_codriver", "passenger_rear_left": "passenger_rear_seat_left",
         "passenger_rear_right": "passenger_rear_seat_right", "phone_codriver": "phone_codriver_seat",
         "cola_bottle": "colabottle_codriver_seat", "cola_can": "colacan_codriver_seat",
         "suitcase": "suitcase", "baby_seat": "baby_seat", "baby": "baby",
         "codriver_seatbelt": "codriver_safety_belt", "rear_left_seatbelt": "passenger_rear_left_safety_belt",
         "rear_right_seatbelt": "passenger_rear_right_safety_belt"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "decode"])
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--unconstrained", action="store_true")
    ap.add_argument("--min-px", type=int, default=60)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    all_stems = sorted(p.stem for p in (DATA / "labels").glob("*.json"))
    stems = a.stems or all_stems
    if a.cmd == "fit":
        m = fit(stems[::3])
        (OUT / "seg_model.json").write_text(json.dumps(m, indent=1))
        print({k: v for k, v in m.items() if k != "W"})
    else:
        model = json.loads((OUT / "seg_model.json").read_text())
        rows = []
        for stem in stems:
            cls, dist = decode(stem, model, constrain=not a.unconstrained)
            if not a.unconstrained:
                Image.fromarray(cls).save(OUT / f"{stem}_mask.png")
            pres = presence(cls, a.min_px, dist)
            lab = label_of(stem)
            rows.append({"stem": stem, "dist_p50": float(np.median(dist)), "dist_p99": float(np.percentile(dist, 99)),
                         "present": pres,
                         "agree": {c: (c in pres) == (lab.get(k) == "YES") for c, k in CHECK.items()}})
        name = "decode_report_unconstrained.json" if a.unconstrained else "decode_report.json"
        (OUT / name).write_text(json.dumps(rows, indent=1))
        pairs = [v for r in rows for v in r["agree"].values()]
        print(f"scenes {len(rows)}  presence agreement {np.mean(pairs):.4f} ({sum(pairs)}/{len(pairs)})"
              f"  colour dist median {np.median([r['dist_p50'] for r in rows]):.1f}")
        bad = {}
        for r in rows:
            for c, ok in r["agree"].items():
                if not ok:
                    bad[c] = bad.get(c, 0) + 1
        print("disagreements by class:", dict(sorted(bad.items(), key=lambda x: -x[1])))
