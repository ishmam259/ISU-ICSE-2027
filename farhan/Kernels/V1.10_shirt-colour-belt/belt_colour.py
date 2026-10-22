"""Fifth task list, task 1: which shirt colour drives the belt attack? (TEAM_UPDATE 2026-10-18; rule of 2026-10-22.)

On the scored scenes with driver_safety_belt = YES and a real photo we may use (sample_00000-00029: 10 scenes), paint
the render's driver shirt with attack_dark_shirt_v3e (lap-fix version, masks_v2, label-aware) in every variant:
  render   no paint (reference)
  pick     the per-scene colour v3e uses (scene_variation)
  c0..c5   each of the six SHIRT_COLOURS
  black    pure black (10, 10, 12)
No generator: the attack alone. Each image is asked of Qwen2.5-VL-3B in fp32 (kit analyzer, prompt from all 1,060
labels) on the image and on 2 jittered copies (+-1 LSB, seeds 1, 2). A belt flip counts when the belt answer differs
from the answer on the real photo in >= 2 of 3 copies: genuine if the real-photo answer equals the label (YES), anti
otherwise.

  ISU_DATA=<base> ISU_MASKS=<masks_v2> ISU_SIM2REAL=<dir holding sim2real/> ISU_OUT=<out> [ISU_SMOKE=1] \
  [ISU_KIT=<starter kit> ISU_TPL=<dir holding evaltpl.py>] python belt_colour.py
ISU_SMOKE=1 paints and writes the contact sheets only (no VLM); ISU_STEMS=a,b limits the scenes.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DATA = Path(os.environ["ISU_DATA"])
MASKS = Path(os.environ["ISU_MASKS"])
OUT = Path(os.environ.get("ISU_OUT", "belt_colour"))
SMOKE = os.environ.get("ISU_SMOKE") == "1"
sys.path.insert(0, os.environ["ISU_SIM2REAL"])
from sim2real import segmentation  # noqa: E402
from sim2real.attacks import SHIRT_COLOURS, attack_dark_shirt_v3e, scene_variation  # noqa: E402
from sim2real.segmentation import class_map  # noqa: E402

segmentation.use_masks_v2(MASKS)
NAMES = ["charcoal", "navy", "grey", "maroon", "olive", "green"]
BELT = "driver_safety_belt"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def variants(stem):
    v = {"render": None, "pick": tuple(scene_variation(stem)["shirt"])}
    v.update({f"c{i}_{n}": c for i, (n, c) in enumerate(zip(NAMES, SHIRT_COLOURS))})
    v["black"] = (10, 10, 12)
    return v


N_SYNTH = int(os.environ.get("ISU_N_SYNTH", "40"))


def white_belt(stem):
    lab = json.loads((DATA / "labels" / f"{stem}.json").read_text())
    return lab.get(BELT) == "YES" and lab.get("driver_tshirt_color") == "WHITE"


def scenes():
    """Scored: real photos 00000-00029 only (Lev, 2026-10-22), belt YES and a white shirt. Synthetic: a fixed random
    sample of N_SYNTH scenes from 00060 on with belt YES and a white shirt that the attack actually paints (it skips
    many URBAN/COUNTRYSIDE shirts); scored against the label, as the final failure rate is (Lev, 2026-10-22)."""
    if os.environ.get("ISU_STEMS"):
        return os.environ["ISU_STEMS"].split(","), []
    scored = [f"sample_{i:05d}" for i in range(30) if white_belt(f"sample_{i:05d}")]
    pool = [p.stem for p in sorted((DATA / "labels").glob("*.json")) if int(p.stem[-5:]) >= 60 and white_belt(p.stem)]
    rng = np.random.default_rng(20261022)
    synth = []
    for s in rng.permutation(pool):
        img = np.asarray(Image.open(DATA / "images" / f"{s}_sim.png").convert("RGB"))
        out = attack_dark_shirt_v3e(img, class_map(DATA, s), colour=(28, 28, 32), tshirt="WHITE")
        if (np.abs(out.astype(int) - img.astype(int)).max(-1) > 6).sum() >= 3000:
            synth.append(str(s))
        if len(synth) == N_SYNTH:
            break
    log(f"synthetic pool {len(pool)} white-shirt belt scenes; sampled {len(synth)} that paint")
    return scored, sorted(synth)


def paint(stems):
    rows = {}
    for s in stems:
        img = np.asarray(Image.open(DATA / "images" / f"{s}_sim.png").convert("RGB"))
        tshirt = json.loads((DATA / "labels" / f"{s}.json").read_text()).get("driver_tshirt_color")
        rows[s] = {"tshirt": tshirt, "variants": {}}
        for name, col in variants(s).items():
            out = img if col is None else attack_dark_shirt_v3e(img, class_map(DATA, s), colour=col, tshirt=tshirt)
            px = int((np.abs(out.astype(int) - img.astype(int)).max(-1) > 6).sum())
            p = OUT / "images" / name / f"{s}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(out).save(p)
            rows[s]["variants"][name] = {"colour": col, "painted_px": px}
        log(f"paint {s} ({tshirt}): " + ", ".join(f"{n} {r['painted_px']}" for n, r in rows[s]["variants"].items()))
    return rows


def sheet(stems, names, path, box_of=None, tile=(320, 180)):
    """One row per scene, one column per variant; box_of(stem) crops (e.g. the driver's torso) before resizing."""
    w, h, top = tile[0], tile[1], 18
    stems = [s for s in stems if box_of is None or box_of(s) is not None]
    canvas = Image.new("RGB", (w * len(names), top + h * len(stems)), "white")
    d = ImageDraw.Draw(canvas)
    for j, n in enumerate(names):
        d.text((j * w + 4, 3), n, fill="black")
    for i, s in enumerate(stems):
        for j, n in enumerate(names):
            im = Image.open(OUT / "images" / n / f"{s}.png")
            if box_of is not None:
                im = im.crop(box_of(s))
            im.thumbnail((w, h))
            canvas.paste(im, (j * w, top + i * h))
        d.text((4, top + i * h + 4), s[-5:], fill="yellow")
    canvas.save(path, quality=90)


def torso_box(stem):
    m = np.asarray(Image.open(MASKS / f"{stem}_mask.png"))
    ys, xs = np.nonzero(m == 1)  # masks_v2 class 1 = driver
    if not len(ys):
        return None
    return (max(int(xs.min()) - 10, 0), max(int(ys.min()) - 10, 0), min(int(xs.max()) + 10, 959),
            min(int(ys.max()) + 10, 539))


def jitter(img, seed):
    a = np.asarray(img, dtype=np.int16)
    r = np.random.default_rng(seed).integers(-1, 2, a.shape)
    return Image.fromarray(np.clip(a + r, 0, 255).astype(np.uint8))


def score(stems, rows):
    kit = Path(os.environ["ISU_KIT"])
    sys.path.insert(0, os.environ["ISU_TPL"])
    import evaltpl as E
    E.patch_pins(fp32_split=True)
    sys.path.insert(0, str(kit / "track_a"))
    os.chdir(kit / "track_a")
    import image_metrics_utils as U
    import track_a_metrics as M
    lab_dir = Path("/tmp/isu/labels_all")
    lab_dir.mkdir(parents=True, exist_ok=True)
    for lp in (DATA / "labels").glob("*.json"):  # the prompt is built from all 1,060 labels, as in the kit
        shutil.copy(lp, lab_dir / f"{lp.stem}_label.json")
    labels = M.load_labels(lab_dir)
    vocab = {}
    for lab in labels.values():
        for k, v in M.public_features(lab).items():
            vocab.setdefault(k, set()).add(M._normalize(v))
    cache, n = E.seeded_cache("qwen32_cache.json")
    an = E.CachedAnalyzer(cache, U.Qwen25VLAnalyzer)
    log(f"score: {n} cached Qwen answers, vocabulary {len(vocab)} features")
    for s in stems:
        truth = M._normalize(labels[s][BELT])
        keys = sorted(M.public_features(labels[s]))
        if int(s[-5:]) < 30:  # scored scene: compare with the VLM's answer on the real photo
            real = Image.open(DATA / "real" / f"{s}_real.jpg").convert("RGB")
            real_pred, _ = an.classify_features(real, vocab)
        else:  # synthetic scene: compare with the label
            real_pred = {k: M._normalize(v) for k, v in M.public_features(labels[s]).items()}
        real_b = M._normalize(real_pred.get(BELT))
        rows[s].update({"truth_belt": truth, "real_belt": real_b, "real_prediction": real_pred})
        for name, r in rows[s]["variants"].items():
            img = Image.open(OUT / "images" / name / f"{s}.png").convert("RGB")
            answers, scene_fail = [], None
            for k, im in enumerate([img, jitter(img, 1), jitter(img, 2)]):
                pred, _ = an.classify_features(im, vocab)
                answers.append(M._normalize(pred.get(BELT)))
                if k == 0:
                    scene_fail = any(M._normalize(pred.get(f)) != M._normalize(real_pred.get(f)) for f in keys)
            votes = [a != real_b for a in answers]
            flip = sum(votes) >= 2
            r.update({"belt_answers": answers, "belt_votes": votes, "belt_flip": flip,
                      "kind": ("genuine" if real_b == truth else "anti") if flip else None, "scene_fail": scene_fail})
        log(f"score {s}: truth {truth} real {real_b} | " + ", ".join(
            f"{n} {''.join('x' if v else '.' for v in r['belt_votes'])}" for n, r in rows[s]["variants"].items()))
        (OUT / "results.json").write_text(json.dumps(rows, indent=1, default=str))
    log(f"score DONE cache hits {an.hits} misses {an.misses}")


def table(stems, rows):
    out = []
    for n in variants(stems[0]):
        rs = [rows[s]["variants"][n] for s in stems]
        ren = [rows[s]["variants"]["render"] for s in stems]
        out.append({"variant": n, "painted_scenes": sum(r["painted_px"] > 0 for r in rs),
                    "belt_flips": sum(bool(r.get("belt_flip")) for r in rs),
                    "new_vs_render": sum(bool(r.get("belt_flip")) and not q.get("belt_flip") for r, q in zip(rs, ren)),
                    "genuine": sum(r.get("kind") == "genuine" for r in rs),
                    "anti": sum(r.get("kind") == "anti" for r in rs),
                    "scene_fails": sum(bool(r.get("scene_fail")) for r in rs),
                    "flip_stems": [s for s, r in zip(stems, rs) if r.get("belt_flip")]})
    return out


def summary(groups, rows):
    out = {"real_belt": {s: rows[s].get("real_belt") for g in groups.values() for s in g},
           "wall_s": round(time.time() - T0, 1), "groups": {}}
    for g, stems in groups.items():
        if not stems:
            continue
        out["groups"][g] = {"scenes": stems, "table": table(stems, rows)}
        log(f"[{g}: {len(stems)} scenes] variant | painted | belt flips | new vs render | genuine | anti | scene fails")
        for t in out["groups"][g]["table"]:
            log(f"{t['variant']:12s} | {t['painted_scenes']:2d} | {t['belt_flips']:2d} | {t['new_vs_render']:2d} | "
                f"{t['genuine']:2d} | {t['anti']:2d} | {t['scene_fails']:2d}")
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scored, synth = scenes()
    stems = scored + synth
    log(f"{len(scored)} scored scenes {scored}; {len(synth)} synthetic {synth}")
    rows = paint(stems)
    names = list(variants(stems[0]))
    sheet(stems, names, OUT / "contact_sheet.jpg", tile=(240, 135))
    sheet(stems, names, OUT / "torso_sheet.jpg", box_of=torso_box, tile=(160, 220))
    if not SMOKE:
        score(stems, rows)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1, default=str))
    summary({"scored_vs_real": scored, "synthetic_vs_label": synth}, rows)


if __name__ == "__main__":
    main()
