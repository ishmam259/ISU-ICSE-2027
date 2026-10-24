"""Tier 0 for V1 generators (PLAN V1 §3.2, §4.3.3): validity/fallback + realism vs the reference, local CPU, no VLM.

For each candidate translator on the 60 paired scenes (reported per half): fallback rate (targeted.TargetedState),
Inception pool features of the generated images and of the 60 real photos, then KID(candidate) - KID(ref) with a
paired bootstrap over scenes (500 resamples). Non-inferior: 90% CI upper bound of ΔKID <= +5% of KID(ref).

  python Scripts/tier0_v1.py --ref camera_v2 --cands v10_shade_0.2 v10_shade_0.4 ...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
DATA = Path(os.environ.get("ISU_DATA", ROOT / "Raw Dataset Collection" / "V0" / "base"))
OUT = Path(os.environ.get("ISU_TIER0_OUT", ROOT / "Processed Dataset" / "tier0_v1"))


def inception():
    import torch
    from torchmetrics.image.kid import KernelInceptionDistance
    kid = KernelInceptionDistance(subset_size=2)
    kid.inception.eval()

    def feats(images):
        out = []
        with torch.no_grad():
            for im in images:
                t = torch.from_numpy(np.asarray(im.convert("RGB").resize((299, 299), Image.BILINEAR))).permute(2, 0, 1)[None]
                out.append(kid.inception(t).double().numpy()[0])
        return np.stack(out)
    return feats


def clip_div():
    """CLIP ViT-B/32 (pinned, as the official evaluator) mean pairwise cosine distance over a set of images."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    name, rev = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    model, proc = CLIPModel.from_pretrained(name, revision=rev).eval(), CLIPProcessor.from_pretrained(name, revision=rev)

    def div(images):
        with torch.no_grad():
            f = torch.cat([model.get_image_features(**proc(images=images[i:i + 16], return_tensors="pt"))
                           for i in range(0, len(images), 16)])
        f = torch.nn.functional.normalize(f, dim=-1)
        s = f @ f.T
        n = len(images)
        return float((1 - s)[torch.triu(torch.ones(n, n, dtype=torch.bool), 1)].mean())
    return div


def kid_mmd(x, y):
    """Unbiased polynomial-kernel MMD^2 (the KID estimator) between feature sets x (gen) and y (real)."""
    d = x.shape[1]
    k = lambda a, b: (a @ b.T / d + 1) ** 3
    m, n = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
            - 2 * kxy.mean())


def run(ref, cands, n_boot=500, clip=False, validity=False):
    from translator import TRANSLATORS
    import targeted
    from allowed_scenes import allowed  # real photos 00000-00029 only (Lev, 2026-10-22)
    halves = {k: [s for s in v if allowed(s)]
              for k, v in json.loads((ROOT / "Processed Dataset" / "splits_v1" / "paired_halves.json").read_text()).items() if k in ("A", "B")}
    stems = sorted(halves["A"] + halves["B"])
    feats = inception()
    cdiv = clip_div() if clip else None
    real = feats([Image.open(DATA / "real" / f"{s}_real.jpg") for s in stems])
    res = {}
    for name in [ref] + cands:
        targeted.TargetedState.fallbacks = []
        tr = TRANSLATORS[name]()
        t = time.perf_counter()
        imgs = [tr.translate(Image.open(DATA / "images" / f"{s}_sim.png").convert("RGB"), {"stem": s}) for s in stems]
        sec = (time.perf_counter() - t) / len(stems)
        sheet = Image.new("RGB", (480 * 4, 270 * 3))                      # 12 scenes, for the eyeball check
        for i, im in enumerate(imgs[:12]):
            sheet.paste(im.resize((480, 270)), (480 * (i % 4), 270 * (i // 4)))
        (OUT / "sheets").mkdir(parents=True, exist_ok=True)
        sheet.save(OUT / "sheets" / f"{name}.jpg", quality=85)
        if validity:
            res[name + ":imgs"] = imgs
        res[name] = {"feats": feats(imgs), "fallbacks": list(targeted.TargetedState.fallbacks), "s_per_img": sec,
                     "clip60": cdiv(imgs) if cdiv else None}
        print(f"{name}: generated 60, {len(res[name]['fallbacks'])} fallbacks, {sec:.2f} s/img", flush=True)
    rng = np.random.default_rng(0)
    rf = res[ref]["feats"]
    out = {"ref": ref, "kid_ref": float(kid_mmd(rf, real)), "clip60_ref": res[ref]["clip60"], "cands": {}}
    for name in cands:
        cf = res[name]["feats"]
        row = {"kid": float(kid_mmd(cf, real)), "fallbacks": res[name]["fallbacks"],
               "fallback_pct": len(res[name]["fallbacks"]) / len(stems), "s_per_img": res[name]["s_per_img"],
               "clip60": res[name]["clip60"]}
        for half in ("A", "B", "all"):
            idx = np.array([i for i, s in enumerate(stems) if half == "all" or s in halves[half]])
            deltas = []
            for _ in range(n_boot):
                b = rng.choice(idx, len(idx), replace=True)
                deltas.append(kid_mmd(cf[b], real[b]) - kid_mmd(rf[b], real[b]))
            deltas = np.array(deltas)
            k_ref = kid_mmd(rf[idx], real[idx])
            lo, hi = np.percentile(deltas, [5, 95])
            row[half] = {"dkid": float(kid_mmd(cf[idx], real[idx]) - k_ref), "ci90": [float(lo), float(hi)],
                         "kid_ref": float(k_ref), "non_inferior": bool(hi <= 0.05 * abs(k_ref)),
                         "better": bool(hi < 0)}
        if validity:  # TEAM_UPDATE task 3a: our mask check (masks_v2) of the candidate vs the ref, per scene
            from validity_check import check, TAU
            fails, fails_v1, per = [], [], {}
            for s, ri, ci in zip(stems, res[ref + ":imgs"], res[name + ":imgs"]):
                m = np.asarray(Image.open(targeted.MASKS / f"{s}_mask.png"))
                r = check(ri, ci, m, tau=TAU)                       # default ruling = lev2026 (V1.7)
                r1 = check(ri, ci, m, tau=TAU, ruling="v1")          # the old rule, for comparison
                if not r["pass"]:
                    fails.append([s, str(r["worst"])])
                if not r1["pass"]:
                    fails_v1.append([s, str(r1["worst"])])
                per[s] = {"new": {k: [o["pass"], o["edge_corr"], o["contrast_keep"], o.get("belt_vis")]
                                  for k, o in r["objects"].items()},
                          "v1": {k: [o["pass"], o["edge_corr"], o["contrast_keep"]] for k, o in r1["objects"].items()}}
            row["validity_fail"], row["validity_v1_fail"], row["validity_objects"] = fails, fails_v1, per
            print(f"  {name}: mask check vs {ref}: lev2026 {len(stems) - len(fails)}/{len(stems)} pass "
                  f"(v1 rule {len(stems) - len(fails_v1)}/{len(stems)}); fails {fails[:8]}", flush=True)
        out["cands"][name] = row
        print(f"  {name}: fallback {row['fallback_pct']:.0%}  dKID all {row['all']['dkid']:+.4f} "
              f"CI90 [{row['all']['ci90'][0]:+.4f},{row['all']['ci90'][1]:+.4f}]  non-inf A/B "
              f"{row['A']['non_inferior']}/{row['B']['non_inferior']}  better A/B {row['A']['better']}/{row['B']['better']}",
              flush=True)
        if cdiv:
            print(f"  {name}: CLIP fixed60 {row['clip60']:.4f} vs ref {out['clip60_ref']:.4f} "
                  f"(delta {row['clip60'] - out['clip60_ref']:+.4f}, V1.2 bar +0.03)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(cands)[:80]
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="camera_v2")
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--clip", action="store_true", help="also CLIP diversity on the fixed 60 (V1.2)")
    ap.add_argument("--validity", action="store_true", help="also our mask check of each candidate vs the ref")
    a = ap.parse_args()
    run(a.ref, a.cands, clip=a.clip, validity=a.validity)
