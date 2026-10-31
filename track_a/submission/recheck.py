"""Re-check the submission on a new dataset release (the organisers will re-render scenes 0-29 again, Discord 2026-10-31).

    python track_a/submission/recheck.py --new-data data_new --out <dir> [--download] [--docker] [--old-data data]

Steps, each written to <dir>/recheck.json:
  1. download (with --download): the dataset's main branch into --new-data, never scenes 30-59;
  2. what changed: sha256 of every file in --new-data against --old-data, per folder, and the 0-29 renders' mean level and
     saturation per file, old vs new (the camera and LED models were fitted on the old 0-29 pairs: a shift of more than
     3 grey levels or 2 saturation points means refitting them);
  3. masks: exact-legend-colour decode of the new instance_seg (masks_v3 format) and its unmatched pixels;
  4. translate every scene with the built folder (track_a/submissions/IUT_event_horizon), in Docker with the official
     restrictions (--docker) or in-process; counts fallbacks (outputs equal to the render);
  5. Farhan's mask check (validity_check, lev2026, validity_v3 thresholds) on the outputs;
  6. copy check: every output vs every real photo, grayscale 240x135 SSIM (0.75 or more rejects the submission);
  7. dev30/: simulated, generated, reference, labels for scenes 0-29, ready for the official evaluator (Qwen fp32 needs
     a GPU with about 16 GB; the command is printed at the end).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
BUILD = REPO / "track_a" / "submissions" / "IUT_event_horizon"
WITHHELD = {f"sample_{i:05d}" for i in range(30, 60)}
DEV = [f"sample_{i:05d}" for i in range(30)]
CHANNELS = ("images", "labels", "real", "canny", "depth/png", "instance_seg")


def stem_of(p):
    return p.name[:12]


def withheld(p):
    return p.name.startswith("sample_") and stem_of(p) in WITHHELD


def download(dst):
    from huggingface_hub import snapshot_download

    snapshot_download("ISU-Test/isu-challenge-dataset", repo_type="dataset", local_dir=str(dst),
                      allow_patterns=[f"{c}/*" for c in CHANNELS] + ["scene_manifest.json"],
                      ignore_patterns=["*sample_0003?_*", "*sample_0004?_*", "*sample_0005?_*",
                                       "*sample_0003?.json", "*sample_0004?.json", "*sample_0005?.json"])
    for f in Path(dst).rglob("sample_000[3-5][0-9]*"):
        if withheld(f):
            f.unlink()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def changes(old, new):
    out = {}
    for c in CHANNELS:
        o = {p.name: p for p in (old / c).glob("*") if p.is_file() and not withheld(p)} if (old / c).exists() else {}
        n = {p.name: p for p in (new / c).glob("*") if p.is_file() and not withheld(p)}
        changed = sorted(k for k in o.keys() & n.keys() if sha(o[k]) != sha(n[k]))
        out[c] = {"new_files": len(n), "added": len(n.keys() - o.keys()), "removed": len(o.keys() - n.keys()),
                  "changed": len(changed), "changed_0_29": sorted({k[:12] for k in changed if k[:12] in DEV})}
    return out


def level_sat(path):
    a = np.asarray(Image.open(path).convert("RGB").resize((480, 270)), np.float32)
    return float(a.mean()), float((a.max(-1) - a.min(-1)).mean())


def photometry(old, new):
    rows = {}
    for s in DEV:
        o, n = old / "images" / f"{s}_sim.png", new / "images" / f"{s}_sim.png"
        if o.exists() and n.exists():
            (lo, so), (ln, sn) = level_sat(o), level_sat(n)
            rows[s] = {"mean_old": round(lo, 1), "mean_new": round(ln, 1), "sat_old": round(so, 1), "sat_new": round(sn, 1)}
    if not rows:
        return {"scenes": 0}
    dm = [r["mean_new"] - r["mean_old"] for r in rows.values()]
    ds = [r["sat_new"] - r["sat_old"] for r in rows.values()]
    return {"scenes": len(rows), "mean_shift": round(float(np.mean(dm)), 2), "sat_shift": round(float(np.mean(ds)), 2),
            "refit_camera": bool(abs(np.mean(dm)) > 3 or abs(np.mean(ds)) > 2), "per_scene": rows}


def decode_masks(data, out):
    classes = json.loads((data / "instance_seg" / "instance_seg_class_map.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    keys = {(c["color_rgb"][0] << 16) | (c["color_rgb"][1] << 8) | c["color_rgb"][2]: c["id"] for c in classes}
    legend_keys = np.array(sorted(keys), np.int64)
    legend_ids = np.array([keys[k] for k in legend_keys], np.uint8)
    unmatched = {}
    for p in sorted((data / "instance_seg").glob("*_instance_seg.png")):
        a = np.asarray(Image.open(p).convert("RGB")).astype(np.int64)
        key = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
        pos = np.searchsorted(legend_keys, key).clip(0, len(legend_keys) - 1)
        hit = legend_keys[pos] == key
        unmatched[stem_of(p)] = float(1 - hit.mean())
        Image.fromarray(np.where(hit, legend_ids[pos], 0).astype(np.uint8)).save(out / f"{stem_of(p)}_mask.png")
    bad = {s: round(v, 4) for s, v in unmatched.items() if v > 0.001}
    return {"masks": len(unmatched), "old_format_scenes": bad}


def translate(data, out, docker, kit):
    out.mkdir(parents=True, exist_ok=True)
    if docker:
        cmd = ["docker", "run", "--rm", "--gpus", "all", "--network", "none", "--read-only", "--tmpfs", "/tmp",
               "--user", "1000:1000", "--memory", "14g", "--cpus", "4", "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1",
               "-e", "PYTHONIOENCODING=utf-8", "-v", f"{kit}:/starterkit:ro", "-v", f"{data.resolve()}:/data:ro",
               "-v", f"{BUILD}:/submission:ro", "-v", f"{out.resolve()}:/out", "--workdir", "/submission", "isu-track-a",
               "python", "/starterkit/track_a/translate_cli.py", "--translator-dir", "/submission", "--data-dir", "/data",
               "--output", "/out", "--device", "cuda"]
    else:
        cmd = [sys.executable, str(Path(kit) / "track_a" / "translate_cli.py"), "--translator-dir", str(BUILD),
               "--data-dir", str(data), "--output", str(out), "--device", "cuda"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MSYS_NO_PATHCONV="1")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    log = r.stdout + r.stderr
    (out / "translate.log").write_text(log, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"translate failed ({r.returncode}), see {out / 'translate.log'}")
    gen = sorted((out / "generated").glob("*.png"))
    fallbacks = [p.stem for p in gen if np.array_equal(np.asarray(Image.open(p).convert("RGB")),
                                                       np.asarray(Image.open(data / "images" / f"{p.stem}_sim.png").convert("RGB")))]
    times = json.loads((out / "generation_times.json").read_text())
    return {"generated": len(gen), "fallbacks": fallbacks, "translate_s": times.get("total_seconds"),
            "errors_in_log": log.count("returning the render")}


def mask_check(data, gen, masks):
    os.environ["ISU_VC_MASKS"] = str(masks)
    os.environ["ISU_VC_OUT"] = str(REPO / "farhan" / "Processed Dataset" / "validity_v3")
    sys.path.insert(0, str(REPO / "farhan" / "Scripts"))
    import validity_check as V

    flagged, by = {}, {}
    for p in sorted(gen.glob("*.png")):
        r = V.check(Image.open(data / "images" / f"{p.stem}_sim.png").convert("RGB"), Image.open(p).convert("RGB"),
                    np.asarray(Image.open(masks / f"{p.stem}_mask.png")))
        if not r["pass"]:
            flagged[p.stem] = [k for k, o in r["objects"].items() if not o["pass"]]
            for k in flagged[p.stem]:
                by[k] = by.get(k, 0) + 1
    return {"flagged": len(flagged), "flagged_0_29": sorted(s for s in flagged if s in DEV), "by_class": by,
            "scenes": flagged}


def copy_check(data, gen):
    from skimage.metrics import structural_similarity

    def small(p):
        return np.asarray(Image.open(p).convert("L").resize((240, 135), Image.Resampling.BILINEAR))

    reals = [small(p) for p in sorted((data / "real").glob("*_real.jpg")) if not withheld(p)]
    worst = (0.0, "")
    for p in sorted(gen.glob("*.png")):
        g = small(p)
        m = max(structural_similarity(g, r, data_range=255) for r in reals)
        worst = max(worst, (m, p.stem))
    return {"real_photos": len(reals), "max_ssim": round(float(worst[0]), 3), "scene": worst[1], "rejects": bool(worst[0] >= 0.75)}


def dev30(data, gen, out):
    for sub in ("simulated", "generated", "reference", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        (out / sub).mkdir(parents=True)
    for s in DEV:
        shutil.copy(data / "images" / f"{s}_sim.png", out / "simulated")
        shutil.copy(gen / f"{s}.png", out / "generated")
        shutil.copy(data / "labels" / f"{s}.json", out / "labels")
        shutil.copy(data / "real" / f"{s}_real.jpg", out / "reference")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new-data", type=Path, required=True)
    ap.add_argument("--old-data", type=Path, default=REPO / "data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kit", type=Path, required=True, help="starter kit checkout (release-fixes)")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--docker", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}

    def save():
        (a.out / "recheck.json").write_text(json.dumps(report, indent=1))

    if a.download:
        download(a.new_data)
    # .cache holds huggingface_hub's download metadata (etag and commit only, no data)
    assert not [p for p in a.new_data.rglob("*") if withheld(p) and ".cache" not in p.parts], "scenes 30-59 in the new data"
    report["changes"] = changes(a.old_data, a.new_data)
    report["photometry_0_29"] = photometry(a.old_data, a.new_data)
    save()
    report["masks"] = decode_masks(a.new_data, a.out / "masks_v3")
    save()
    report["translate"] = translate(a.new_data, a.out / "run", a.docker, a.kit)
    save()
    gen = a.out / "run" / "generated"
    report["mask_check"] = mask_check(a.new_data, gen, a.out / "masks_v3")
    save()
    report["copy_check"] = copy_check(a.new_data, gen)
    dev30(a.new_data, gen, a.out / "dev30")
    save()
    p, t, m, c = report["photometry_0_29"], report["translate"], report["mask_check"], report["copy_check"]
    print(f"changed files: { {k: v['changed'] for k, v in report['changes'].items()} }")
    print(f"0-29 renders: mean shift {p.get('mean_shift')}, saturation shift {p.get('sat_shift')}, "
          f"refit camera/LED: {p.get('refit_camera')}")
    print(f"old-format segmentation scenes: {len(report['masks']['old_format_scenes'])}")
    print(f"translated {t['generated']}, fallbacks {len(t['fallbacks'])}, translate {t['translate_s']} s")
    print(f"mask check: {m['flagged']} flagged (0-29: {len(m['flagged_0_29'])}), {m['by_class']}")
    print(f"copy check: max SSIM {c['max_ssim']} ({c['scene']}), rejects: {c['rejects']}")
    print(f"official evaluator, on a GPU: python evaluator_cli.py evaluate --submission-path {a.out / 'dev30'} "
          f"--failure-model qwen --device cuda")


if __name__ == "__main__":
    main()
