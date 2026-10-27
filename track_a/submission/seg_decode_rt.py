"""Runtime copy of Farhan's segmentation decoder (farhan/Scripts/seg_decode.py, masks_v2), for the submission image.

Unchanged except: the colour table, fitted model and class map are read from ./assets, decode() takes the label and
the instance_seg image instead of a scene name, and the fitting / CLI code is left out. Must give the same masks as
masks_v2 (checked with track_a/submission/check_decoder.py).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent / "assets"  # colour_table.json, seg_model.json, instance_seg_class_map.json
CLASSES = json.loads((OUT / "instance_seg_class_map.json").read_text())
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


def big_colours(seg, min_px=1500):
    u, n = np.unique(seg.reshape(-1, 3).astype(int), axis=0, return_counts=True)
    return u[n >= min_px].astype(float), n[n >= min_px]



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


def decode(lab, seg, model, constrain=True):
    """lab: the scene's label dict; seg: its instance_seg image as a float HxWx3 array."""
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
