"""Build a pushable evaluation kernel from the template.

  python Kernels/_eval_template/build.py --candidate camera_v2_halfA --ref identity --tier t1 --regression \
      --owner nasreenakhter229 --slug isu-eval-regression [--sources owner/kernel ...]

Embeds Scripts/{camera_model,translator,make_submission}.py and every params file the translators read, plus the
regression expectations (E0.2d identity flags, E0.4-short camera_v1 flags + SAM mean). Caches come from the attached
kernel outputs (default: V0.2d and V0.4-short, which hold the Qwen and Moondream answers so far).
"""
import argparse
import json
from pathlib import Path

here = Path(__file__).parent
root = here.parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--candidate", required=True, nargs="+")
ap.add_argument("--ref", default="identity")
ap.add_argument("--tier", default="t1", choices=["t1", "t2"])
ap.add_argument("--regression", action="store_true")
ap.add_argument("--proxy", action="store_true", help="V1.6: third-VLM proxy (Qwen2.5-VL-7B 4-bit) instead of fail..moon")
ap.add_argument("--owner", default="farhantahsinkhan")
ap.add_argument("--slug", required=True)
ap.add_argument("--datasets", nargs="*", default=[], help="extra Kaggle datasets, e.g. owner/isu-masks-v2")
ap.add_argument("--sources", nargs="*", default=["nasreenakhter229/isu-v0-2d-failure-cache",
                                                  "nasreenakhter229/isu-v0-4-camera-short"])
a = ap.parse_args()


def flags(path):
    """Expected per-scene flags on the scored set, real photos 00000-00029 only (2026-10-22 rule). The prompt from the
    1,030 remaining labels equals the one from all 1,060 (same vocabulary, checked 2026-10-24) and Qwen is
    deterministic, so the E0.2d / E0.4 flags of these 30 scenes still hold."""
    fr = json.loads(Path(path).read_text())["failure_raw"]
    f = {r["image"]: r["failure"] for r in fr["images"] if int(r["image"][-5:]) < 30}
    return {"failures": sum(f.values()), "flags": f}


sam30 = json.loads((root / "Kernels/V0.4_camera-match/output_short/reports/sam60.json").read_text())["scores"]
expect = {
    "identity": flags(root / "Kernels/V0.2d_failure-cache/output/reports/report_qwen32_identity60_full_prompt.json"),
    # camera_v2 with the old half-A parameters = the images E0.4 scored (camera_v1 / camera_v2 are now the 0-29 refit)
    "camera_v2_halfA": dict(flags(root / "Kernels/V0.4_camera-match/output_short/reports/report_fail60_qwen32.json"),
                            sam_mean=sum(v for k, v in sam30.items() if int(k[-5:]) < 30) / 30),
}
sources = {n: (root / "Scripts" / n).read_text(encoding="utf-8")
           for n in ("camera_model.py", "translator.py", "make_submission.py", "repro_check.py", "targeted.py",
                     "validity_check.py", "relight.py", "allowed_scenes.py")}
assets = {str(p.relative_to(root)).replace("\\", "/"): p.read_text()
          for p in list((root / "Processed Dataset").glob("camera_v*/params*.json"))
          + [root / "Processed Dataset" / "validity_v1" / "thresholds.json"]}
t = (here / "run.py").read_text(encoding="utf-8")
cfg = {"candidate": a.candidate if len(a.candidate) > 1 else a.candidate[0], "ref": a.ref, "tier": a.tier, "regression": a.regression,
       **({"proxy": True} if a.proxy else {})}
t = t.replace('CONFIG = {"candidate": "camera_v1", "ref": "identity", "tier": "t1", "regression": False}  # set by build.py',
              f"CONFIG = {cfg!r}")
t = t.replace("SOURCES = {}  # Scripts/<filename>", f"SOURCES = {sources!r}  # Scripts/<filename>")
t = t.replace("ASSETS = {}   # path relative", f"ASSETS = {assets!r}   # path relative")
t = t.replace("EXPECT = {}   # regression", f"EXPECT = {expect!r}   # regression")
t = t.replace('GEN_REQS = ""  # requirements', f"GEN_REQS = {(root / 'requirements-generator.txt').read_text()!r}  # requirements")
push = here.parent / f"_push_{a.slug}"
push.mkdir(exist_ok=True)
(push / "run.py").write_text(t, encoding="utf-8")
meta = {"id": f"{a.owner}/{a.slug}", "title": a.slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["farhantahsinkhan/isu-challenge-base-v0"] + a.datasets,
        "competition_sources": [], "kernel_sources": a.sources, "model_sources": []}
(push / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("built", push, meta["id"], cfg)
