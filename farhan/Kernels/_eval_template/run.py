"""Shared evaluation template (PLAN V1 §3.2): score a generator against a reference generator on Kaggle 2x T4.

CONFIG (set by build.py):
  candidate / ref   names in Scripts/translator.py TRANSLATORS (embedded sources)
  tier              "t1" (the 60) or "t2" (all 1,060 + folder + verify + SAM on 1,060)
  regression        True -> also assert the E0.2d / E0.4-short numbers (entry condition 3)
Stages (each a subprocess: live log, 60 s heartbeat, time limit):
  gen       generate candidate and ref (60, or 1,060 for the candidate at t2)
  fail      official evaluate_failure_rate, Qwen fp32 over both GPUs, ALL 1,060 labels, shared answer cache;
            candidate and ref
  confirm   flip confirmation (PLAN V1 §4.3.2c): every scene whose pass/fail differs between candidate and ref is
            re-scored on 2 imperceptibly jittered copies (+-1 LSB, seeds 1, 2) of both; flips held in >= 2 of 3 copies
            on both sides count. Genuine = the candidate's answer is wrong vs the label on a flipped feature that Qwen
            gets right on the real photo
  moon      Moondream guardrail on the 60 (candidate and ref), reported, never a veto
  sam       official SAM per image (60 at t1, 1,060 at t2 split over both GPUs); "% <= 0.10"; per-image vs ref
  realism   official evaluate_public_realism on the 60 (candidate)
  clip      official clip_visual_diversity: on the candidate's own failing set (official) and on the fixed 60
  verify    (t2) Scripts/make_submission.verify on the folder
  proxy     (CONFIG["proxy"], V1.6) third-VLM proxy instead of fail..moon: Qwen2.5-VL-7B in 4-bit (nf4, fp32 compute:
            fp16 overflowed on Qwen-3B, E0.2c) split over both GPUs, official failure stage on the 60 for every
            candidate and the ref, own answer cache; pilot gate = unparseable real-photo answers and s/answer
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

STARTER_KIT = ("https://github.com/isu-challenge/Starterkit-ICSE-2027.git", "2ea8759e82e623e998d00871e0382c9b3f25c4e6")
PINS = {"Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "facebook/sam-vit-base": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
        "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "Qwen/Qwen2.5-VL-7B-Instruct": "cc594898137f460bfe9f0759e9844b3ce807cfb5"}  # apache-2.0
PROXY_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
TMP = Path("/tmp/isu")
WORK = Path("/kaggle/working")
KIT = TMP / "starterkit"
SELF = TMP / "run.py"
GEN = WORK / "gen"
REP = WORK / "reports"
T0 = time.time()
CONFIG = {"candidate": "camera_v1", "ref": "identity", "tier": "t1", "regression": False}  # set by build.py
SOURCES = {}  # Scripts/<filename> -> source, filled by build.py (camera_model.py, translator.py, make_submission.py)
ASSETS = {}   # path relative to the repo root -> text (e.g. Processed Dataset/camera_v1/params.json), filled by build.py
GEN_REQS = ""  # requirements-generator.txt, filled by build.py; installed to TMP/genlibs, used only by the gen stage
EXPECT = {}   # regression expectations, filled by build.py
BUDGET = {"gen": (8 * 60, 45 * 60), "fail": (30 * 60, 120 * 60), "confirm": (10 * 60, 60 * 60),
          "moon": (25 * 60, 75 * 60), "sam": (12 * 60, 180 * 60), "realism": (4 * 60, 30 * 60),
          "clip": (2 * 60, 20 * 60), "verify": (2 * 60, 20 * 60), "proxy": (120 * 60, 300 * 60)}
RUNNING = {}
CANDS = CONFIG["candidate"] if isinstance(CONFIG["candidate"], list) else [CONFIG["candidate"]]


def cand():
    """The candidate this stage scores (multi-candidate runs pass it in ISU_CAND)."""
    return os.environ.get("ISU_CAND") or CANDS[0]


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def fmt(sec):
    sec = int(max(sec, 0))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m"


def sh(cmd):
    log(f"+ {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def find_data():
    for p in Path("/kaggle/input").rglob("scene_manifest.json"):
        return p.parent
    raise FileNotFoundError("dataset isu-challenge-base-v0 not attached")


def stems(data):
    allst = sorted(p.stem for p in (data / "labels").glob("*.json"))
    # scored set: real photos 00000-00029 only; 00030-00059 are withheld (Lev, 2026-10-22, starter-kit PR 9)
    return allst, [s for s in allst if int(s[-5:]) < 30 and (data / "real" / f"{s}_real.jpg").exists()]


def patch_pins(fp32_split=False, proxy4bit=False):
    import torch
    import transformers
    for cls in ("AutoProcessor", "Qwen2_5_VLForConditionalGeneration", "CLIPModel", "CLIPProcessor"):
        c = getattr(transformers, cls)
        orig = c.from_pretrained.__func__

        def make(orig, cls=cls):
            def fp(klass, name, *a, **kw):
                if isinstance(name, str) and name in PINS and "revision" not in kw:
                    kw["revision"] = PINS[name]
                if cls == "Qwen2_5_VLForConditionalGeneration" and fp32_split:
                    kw["torch_dtype"] = torch.float32
                    kw["device_map"] = "auto"
                    kw["max_memory"] = {i: "13GiB" for i in range(torch.cuda.device_count())}
                if cls == "Qwen2_5_VLForConditionalGeneration" and proxy4bit:
                    from transformers import BitsAndBytesConfig
                    kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
                    kw["torch_dtype"] = torch.float32
                    kw["device_map"] = "auto"
                    kw["max_memory"] = {i: "13GiB" for i in range(torch.cuda.device_count())}
                return orig(klass, name, *a, **kw)
            return classmethod(fp)
        setattr(c, "from_pretrained", make(orig))
    orig_pipe = transformers.pipeline

    def pipe(*a, **kw):
        if kw.get("model") in PINS and "revision" not in kw:
            kw["revision"] = PINS[kw["model"]]
        return orig_pipe(*a, **kw)
    transformers.pipeline = pipe


class CachedAnalyzer:
    """Kit analyzer behind a disk cache keyed by sha1(pixels) + sha1(vocabulary). Qwen/Moondream are deterministic per
    image + prompt (E0.3), so cached answers equal fresh ones."""

    def __init__(self, cache_path, factory):
        self.factory = factory
        self.cache_path = Path(cache_path)
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.inner = None
        self.hits = self.misses = 0

    def _model(self):
        if self.inner is None:
            self.inner = self.factory()
        return self.inner

    @staticmethod
    def key(image, vocabulary):
        import hashlib
        import numpy as np
        px = hashlib.sha1(np.asarray(image.convert("RGB")).tobytes()).hexdigest()
        vocab = hashlib.sha1(json.dumps({k: sorted(v) for k, v in sorted(vocabulary.items())}).encode()).hexdigest()
        return f"{px}:{vocab}"

    def classify_features(self, image, vocabulary):
        k = self.key(image, vocabulary)
        if k in self.cache:
            self.hits += 1
            pred, raw = self.cache[k]
            return dict(pred), dict(raw)
        self.misses += 1
        pred, raw = self._model().classify_features(image, vocabulary)
        self.cache[k] = [pred, raw]
        self.cache_path.write_text(json.dumps(self.cache))
        return pred, raw

    def __getattr__(self, name):
        return getattr(self._model(), name)


def seeded_cache(name):
    """Merge every attached cache of this name (V0.2d, V0.4, earlier template runs) into reports/<name>."""
    REP.mkdir(parents=True, exist_ok=True)
    merged = {}
    for seed in Path("/kaggle/input").rglob(name):
        merged.update(json.loads(seed.read_text()))
    out = REP / name
    if out.exists():
        merged.update(json.loads(out.read_text()))
    out.write_text(json.dumps(merged))
    return out, len(merged)


def folders(data, name, which, gen_dir=None):
    """Official layout for the 60 (or all) scenes with `name`'s images as generated/. Labels: always all 1,060."""
    allst, paired = stems(data)
    f = TMP / f"eval_{name}"
    if f.exists():
        shutil.rmtree(f)
    for n in ("simulated", "generated", "reference", "labels"):
        (f / n).mkdir(parents=True)
    for lp in (data / "labels").glob("*.json"):
        shutil.copy(lp, f / "labels" / f"{lp.stem}_label.json")
    for p in (data / "real").glob("*_real.jpg"):
        if int(p.name[-14:-9]) < 30:  # withheld 00030-00059 never enter a scoring folder
            shutil.copy(p, f / "reference" / p.name)
    src = gen_dir or (GEN / name / "generated")
    for s in (paired if which == "60" else allst):
        shutil.copy(data / "images" / f"{s}_sim.png", f / "simulated" / f"{s}_sim.png")
        shutil.copy(src / f"{s}.png", f / "generated" / f"{s}.png")
    return {n: f / n for n in ("simulated", "generated", "reference", "labels")}


# ---------------------------------------------------------------- stages
def st_gen(data):
    sys.path.insert(0, str(TMP / "Scripts"))
    from translator import TRANSLATORS
    from PIL import Image
    allst, paired = stems(data)
    for role, name in [("candidate", c) for c in CANDS] + [("ref", CONFIG["ref"])]:
        todo = allst if (CONFIG["tier"] == "t2" and role == "candidate") else paired
        out = GEN / name / "generated"
        out.mkdir(parents=True, exist_ok=True)
        tr = TRANSLATORS[name]()
        t0 = time.perf_counter()
        for i, s in enumerate(todo, 1):
            tr.translate(Image.open(data / "images" / f"{s}_sim.png").convert("RGB"), {"stem": s}).save(out / f"{s}.png")
            if i % 100 == 0 or i == len(todo):
                el = time.perf_counter() - t0
                log(f"gen {role}={name} {i}/{len(todo)} {el / i:.3f} s/img ETA ~{fmt(el / i * (len(todo) - i))}")
        total = time.perf_counter() - t0
        (GEN / name / "generation_times.json").write_text(json.dumps(
            {"total_seconds": total, "images": len(todo), "seconds_per_image": total / len(todo),
             "cli_seconds_per_scene": total / len(paired), "hardware": "kaggle cpu (1 process)"}, indent=1))
        log(f"gen DONE {role}={name}: {len(todo)} images, {total / len(todo):.3f} s/image")
        import repro_check
        r = repro_check.make(name, data, stems=[s for s in repro_check.STEMS if s in set(todo)] or todo[:20])
        # only scenes this run generated: v3c exists for the 60 paired scenes only (isu-v3c-t1 v1 crashed on 00060)
        REP.mkdir(parents=True, exist_ok=True)
        (REP / f"repro_{name}.json").write_text(json.dumps(r, indent=1))
        log(f"repro hashes {name}: {len(r['hashes'])} scenes, versions {r['versions']}")


def st_fail(data):
    patch_pins(fp32_split=True)
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import image_metrics_utils as U
    import track_a_metrics as M
    cache, n = seeded_cache("qwen32_cache.json")
    an = CachedAnalyzer(cache, U.Qwen25VLAnalyzer)
    log(f"fail: {n} cached Qwen answers")
    for role in ("candidate", "ref"):
        name = cand() if role == "candidate" else CONFIG["ref"]
        fr = M.evaluate_failure_rate(folders(data, name, "60"), an)
        (REP / f"fail60_{role}_{name}.json").write_text(json.dumps({"failure_raw": fr}, indent=1, default=str))
        bad = [r["image"] for r in fr["images"] if not r["real_prediction"] or not r["generated_prediction"]]
        log(f"fail {role}={name}: {fr['failures']}/{fr['executed']} prompt {len(fr['prompt'])} chars, unparseable {bad}")
    log(f"fail DONE cache hits {an.hits} misses {an.misses}")


def st_proxy(data):
    """V1.6: the third VLM on the 60, every candidate + the ref, one process (the model loads once)."""
    patch_pins(proxy4bit=True)
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import image_metrics_utils as U
    import track_a_metrics as M
    cache, n = seeded_cache("qwen7b4_cache.json")
    an = CachedAnalyzer(cache, lambda: U.Qwen25VLAnalyzer(model_name=PROXY_MODEL))
    log(f"proxy: {PROXY_MODEL}@{PINS[PROXY_MODEL][:8]} 4-bit, {n} cached answers")
    out = {"model": PROXY_MODEL, "revision": PINS[PROXY_MODEL], "runs": {}}
    for name in CANDS + [CONFIG["ref"]]:
        t0, m0 = time.time(), an.misses
        fr = M.evaluate_failure_rate(folders(data, name, "60"), an)
        (REP / f"proxy60_{name}.json").write_text(json.dumps({"failure_raw": fr}, indent=1, default=str))
        bad_real = [r["image"] for r in fr["images"] if not r["real_prediction"]]
        bad_gen = [r["image"] for r in fr["images"] if not r["generated_prediction"]]
        new = an.misses - m0
        out["runs"][name] = {"failures": fr["failures"], "executed": fr["executed"], "unparseable_real": bad_real,
                             "unparseable_generated": bad_gen, "new_answers": new,
                             "s_per_answer": (time.time() - t0) / max(new, 1),
                             "flags": {r["image"]: r["failure"] for r in fr["images"]}}
        log(f"proxy {name}: {fr['failures']}/{fr['executed']} unparseable real {len(bad_real)} gen {len(bad_gen)} "
            f"{out['runs'][name]['s_per_answer']:.1f} s/answer ({new} new)")
    first = out["runs"][CANDS[0]]
    out["pilot_pass"] = len(first["unparseable_real"]) <= 2
    (REP / "proxy_summary.json").write_text(json.dumps(out, indent=1))
    log(f"proxy DONE pilot {'PASS' if out['pilot_pass'] else 'FAIL'} (unparseable real {len(first['unparseable_real'])} <= 2)")


def st_confirm(data):
    patch_pins(fp32_split=True)
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import numpy as np
    import image_metrics_utils as U
    import track_a_metrics as M
    from PIL import Image
    cand_, ref = cand(), CONFIG["ref"]
    rc = {r["image"]: r for r in json.loads((REP / f"fail60_candidate_{cand_}.json").read_text())["failure_raw"]["images"]}
    rr = {r["image"]: r for r in json.loads((REP / f"fail60_ref_{ref}.json").read_text())["failure_raw"]["images"]}
    changed = [s for s in rc if rc[s]["failure"] != rr[s]["failure"]]
    log(f"confirm: {len(changed)} changed scenes {changed}")
    labels = M.load_labels(folders(data, cand_, "60")["labels"])
    vocab = {}
    for lab in labels.values():
        for k, v in M.public_features(lab).items():
            vocab.setdefault(k, set()).add(M._normalize(v))
    cache, _ = seeded_cache("qwen32_cache.json")
    an = CachedAnalyzer(cache, U.Qwen25VLAnalyzer)

    def fails(img, real_pred, keys):
        pred, _ = an.classify_features(img, vocab)
        return any(M._normalize(pred.get(k)) != M._normalize(real_pred.get(k)) for k in keys), pred

    def jitter(img, seed):
        a = np.asarray(img, dtype=np.int16)
        r = np.random.default_rng(seed).integers(-1, 2, a.shape)
        return Image.fromarray(np.clip(a + r, 0, 255).astype(np.uint8))

    rows = []
    for s in changed:
        keys = sorted(M.public_features(labels[s]))
        real = rc[s]["real_prediction"]
        votes = {}
        for role, name in (("candidate", cand_), ("ref", ref)):
            img = Image.open(GEN / name / "generated" / f"{s}.png").convert("RGB")
            v = [rc[s]["failure"] if role == "candidate" else rr[s]["failure"]]
            for seed in (1, 2):
                v.append(fails(jitter(img, seed), real, keys)[0])
            votes[role] = v
        c_fail = sum(votes["candidate"]) >= 2
        r_fail = sum(votes["ref"]) >= 2
        kind = "D+" if (c_fail and not r_fail) else "D-" if (r_fail and not c_fail) else "unconfirmed"
        truth = {k: M._normalize(v) for k, v in M.public_features(labels[s]).items()}
        flipped = [k for k, ok in rc[s]["feature_matches"].items() if not ok]
        genuine = [k for k in flipped if M._normalize(real.get(k)) == truth.get(k)
                   and M._normalize(rc[s]["generated_prediction"].get(k)) != truth.get(k)]
        rows.append({"stem": s, "kind": kind, "votes": votes, "flipped_features": flipped, "genuine_features": genuine})
        log(f"confirm {s}: {kind} votes {votes} genuine {genuine}")
    dp = [r for r in rows if r["kind"] == "D+"]
    dm = [r for r in rows if r["kind"] == "D-"]
    out = {"changed": len(changed), "D_plus": len(dp), "D_minus": len(dm), "net": len(dp) - len(dm),
           "D_plus_genuine": sum(bool(r["genuine_features"]) for r in dp), "rows": rows}
    (REP / f"flips_confirmed_{cand_}.json").write_text(json.dumps(out, indent=1))
    log(f"confirm DONE: D+ {len(dp)} D- {len(dm)} net {out['net']} genuine D+ {out['D_plus_genuine']}")


def st_moon(data):
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import image_metrics_utils as U
    import track_a_metrics as M
    # Moondream is NOT repeatable across Kaggle sessions (V0.4 full vs eval-regression: real-photo answers equal in only
    # 21/60), so its cache is never seeded from other runs: candidate and ref are compared within this run only.
    cache = REP / "moondream_cache_this_run.json"
    an = CachedAnalyzer(cache, lambda: U.MoondreamAnalyzer(revision="2025-06-21", device="cuda", seed=0))
    for role in ("candidate", "ref"):
        name = cand() if role == "candidate" else CONFIG["ref"]
        fr = M.evaluate_failure_rate(folders(data, name, "60"), an)
        (REP / f"moon60_{role}_{name}.json").write_text(json.dumps({"failure_raw": fr}, indent=1, default=str))
        log(f"moon {role}={name}: {fr['failures']}/{fr['executed']}")
    log(f"moon DONE cache hits {an.hits} misses {an.misses}")


def sam_worker(data, which, part, nparts):
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    import image_metrics_utils as U
    allst, paired = stems(data)
    todo = (paired if which == "60" else allst)[part::nparts]
    seg = U.TransformersSamSegmenter()
    res = {}
    for role in (("candidate", "ref") if which == "60" else ("candidate",)):
        name = cand() if role == "candidate" else CONFIG["ref"]
        f = TMP / f"sam_{name}_{part}"
        for n in ("s", "g"):
            (f / n).mkdir(parents=True, exist_ok=True)
        for s in todo:
            shutil.copy(data / "images" / f"{s}_sim.png", f / "s" / f"{s}_sim.png")
            shutil.copy(GEN / name / "generated" / f"{s}.png", f / "g" / f"{s}.png")
        r = U.evaluate_validity(f / "s", f / "g", seg, None)
        res[role] = {x["image"]: x["semantic"]["semantic_segmentation_score"] for x in r["images"]}
        shutil.rmtree(f, ignore_errors=True)
    REP.mkdir(exist_ok=True)
    (REP / f"sam_{which}_part{part}_{cand()}.json").write_text(json.dumps(res))


def st_sam(data):
    which = "1060" if CONFIG["tier"] == "t2" else "60"
    procs = [subprocess.Popen([sys.executable, str(SELF), "sam_worker", which, str(i), "2"],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONUNBUFFERED="1"),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in range(2)]

    def pump(i, p):
        for line in p.stdout:
            if "SAM simulated" in line and not line.rstrip().split(" - ")[0].endswith(("0", "5")):
                continue  # keep the log readable: every 5th pair
            print(f"  [sam{i}] {line.rstrip()}", flush=True)
    th = [threading.Thread(target=pump, args=(i, p)) for i, p in enumerate(procs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    codes = [p.wait() for p in procs]
    merged = {}
    for i in range(2):
        for role, d in json.loads((REP / f"sam_{which}_part{i}_{cand()}.json").read_text()).items():
            merged.setdefault(role, {}).update(d)
    out = {"which": which, "exit": codes}
    for role, d in merged.items():
        v = sorted(d.values())
        out[role] = {"mean": sum(v) / len(v), "p95": v[int(.95 * (len(v) - 1))], "max": v[-1],
                     "pct_le_0.10": sum(x <= 0.10 for x in v) / len(v), "scores": d}
    if "ref" in merged:
        worse = [s for s in merged["candidate"] if merged["candidate"][s] > merged["ref"][s] + 0.10]
        out["per_image_over_ref_plus_0.10"] = worse
    (REP / f"sam_{cand()}.json").write_text(json.dumps(out, indent=1))
    for role in merged:
        o = out[role]
        log(f"sam {role}: n={len(o['scores'])} mean {o['mean']:.3f} p95 {o['p95']:.3f} max {o['max']:.3f} "
            f"<=0.10 {o['pct_le_0.10']:.1%}")
    if "ref" in merged:
        log(f"sam DONE: images over ref+0.10: {len(out['per_image_over_ref_plus_0.10'])}")
    if any(codes):
        sys.exit(4)


def st_realism(data):
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    import track_a_metrics as M
    F = folders(data, cand(), "60")
    r = M.evaluate_public_realism(F)
    (REP / f"realism60_{cand()}.json").write_text(json.dumps(r, indent=1, default=str))
    g = dict(r["generated_vs_real"]["summary"], **r["generated_vs_real"]["distribution"])
    s = dict(r["simulated_vs_real"]["summary"], **r["simulated_vs_real"]["distribution"])
    wins = sum((g[k] > s[k]) if d == "higher" else (g[k] < s[k])
               for k, d in r["metric_directions"].items() if g.get(k) is not None and s.get(k) is not None)
    log(f"realism DONE: R_win {wins}/16 vs sim, FID {g['fid']:.1f} (sim {s['fid']:.1f}), KID {g['kid_mean']:.4f}")


def st_clip(data):
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    import track_a_metrics as M
    _, paired = stems(data)
    out = {}
    for role in ("candidate", "ref"):
        name = cand() if role == "candidate" else CONFIG["ref"]
        fr = json.loads((REP / f"fail60_{role}_{name}.json").read_text())["failure_raw"]
        failing = [r["image"] for r in fr["images"] if r["failure"]]
        d = GEN / name / "generated"
        out[role] = {"official_failing": M.clip_visual_diversity(d, failing),
                     "fixed_60": M.clip_visual_diversity(d, paired)}
        log(f"clip {role}={name}: official {out[role]['official_failing']['mean_cosine_distance']:.4f} "
            f"fixed60 {out[role]['fixed_60']['mean_cosine_distance']:.4f}")
    (REP / f"clip60_{cand()}.json").write_text(json.dumps(out, indent=1))


def st_verify(data):
    sys.path.insert(0, str(TMP / "Scripts"))
    import make_submission as MS
    MS.DATA = data
    sub = WORK / "submission"
    for n in ("simulated", "reference", "labels"):
        (sub / n).mkdir(parents=True, exist_ok=True)
    allst, _ = stems(data)
    for s in allst:
        shutil.copy(data / "images" / f"{s}_sim.png", sub / "simulated" / f"{s}_sim.png")
        shutil.copy(data / "labels" / f"{s}.json", sub / "labels" / f"{s}_label.json")
    for p in (data / "real").glob("*_real.jpg"):
        shutil.copy(p, sub / "reference" / p.name)
    shutil.copytree(GEN / cand() / "generated", sub / "generated", dirs_exist_ok=True)
    gt = json.loads((GEN / cand() / "generation_times.json").read_text())
    (sub / "generation_times.json").write_text(json.dumps({"total_seconds": gt["total_seconds"],
                                                            "hardware": gt["hardware"]}, indent=2))
    if not MS.verify(sub):
        sys.exit(3)


def regression_check():
    """Entry condition 3: the template must reproduce E0.2d and E0.4-short exactly."""
    problems = []
    for role in ("candidate", "ref"):
        name = cand() if role == "candidate" else CONFIG["ref"]
        exp = EXPECT.get(name)
        if not exp:
            continue
        fr = json.loads((REP / f"fail60_{role}_{name}.json").read_text())["failure_raw"]
        flags = {r["image"]: r["failure"] for r in fr["images"]}
        if fr["failures"] != exp["failures"]:
            problems.append(f"{name}: failures {fr['failures']} != {exp['failures']}")
        diff = [s for s, v in exp["flags"].items() if flags.get(s) != v]
        if diff:
            problems.append(f"{name}: per-scene flags differ in {diff}")
    sam = json.loads((REP / f"sam_{cand()}.json").read_text()) if (REP / f"sam_{cand()}.json").exists() else {}
    exp = EXPECT.get(cand(), {})
    if "sam_mean" in exp and sam.get("candidate") and abs(sam["candidate"]["mean"] - exp["sam_mean"]) > 0.002:
        problems.append(f"SAM mean {sam['candidate']['mean']:.4f} != {exp['sam_mean']}")
    (REP / "regression.json").write_text(json.dumps({"pass": not problems, "problems": problems}, indent=1))
    log(f"REGRESSION {'PASS' if not problems else 'FAIL'} {problems}")


# ---------------------------------------------------------------- driver
def heartbeat(stop):
    while not stop.wait(60):
        for label, st in list(RUNNING.items()):
            el = time.time() - st["t0"]
            exp, mx = BUDGET[label.split(":")[0]]
            log(f"alive | {label} | {fmt(el)} of ~{fmt(exp)} (limit {fmt(mx)}) | lines {st['n']} | last: {st['last'][:120]}")


def run_streamed(label, cand_name=None):
    exp, mx = BUDGET[label]
    if label == "sam" and CONFIG["tier"] == "t2":
        exp, mx = 100 * 60, 180 * 60
    env = dict(os.environ, PYTHONUNBUFFERED="1", STAGE_LIMIT=str(int(mx)))
    if cand_name:
        env["ISU_CAND"] = cand_name
    if label == "gen":  # pinned generator environment (PLAN V1 entry condition 6)
        env["PYTHONPATH"] = str(TMP / "genlibs") + os.pathsep + env.get("PYTHONPATH", "")
    log(f"start {label} (expected ~{fmt(exp)}, limit {fmt(mx)})")
    p = subprocess.Popen([sys.executable, str(SELF), label], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    key = f"{label}:{cand_name}" if cand_name else label
    st = RUNNING[key] = {"t0": time.time(), "last": "", "n": 0}
    timer = threading.Timer(mx, lambda: (log(f"WATCHDOG: {key} over limit {fmt(mx)}, killing"), p.kill()))
    timer.start()
    with open(WORK / f"log_{label}{'_' + cand_name if cand_name else ''}.txt", "w") as f:
        for line in p.stdout:
            f.write(line)
            f.flush()
            st["last"], st["n"] = line.rstrip(), st["n"] + 1
            print(f"  [{key}] {line.rstrip()}", flush=True)
    p.wait()
    timer.cancel()
    RUNNING.pop(key, None)
    log(f"{key} exit {p.returncode} after {fmt(time.time() - st['t0'])}")
    return p.returncode


STAGES = {"gen": st_gen, "fail": st_fail, "confirm": st_confirm, "moon": st_moon, "sam": st_sam,
          "realism": st_realism, "clip": st_clip, "verify": st_verify, "proxy": st_proxy}


def driver():
    WORK.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, SELF)
    (TMP / "Scripts").mkdir(parents=True, exist_ok=True)
    for name, src in SOURCES.items():  # Scripts/ under TMP, so translator.py's ROOT (= parents[1]) is TMP
        (TMP / "Scripts" / name).write_text(src, encoding="utf-8")
    for rel, text in ASSETS.items():
        (TMP / rel).parent.mkdir(parents=True, exist_ok=True)
        (TMP / rel).write_text(text, encoding="utf-8")
    log(f"STARTUP eval template {CONFIG} python {sys.version.split()[0]} pid {os.getpid()}")
    r = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True)
    log(f"STARTUP GPUs: {r.stdout.strip() or r.stderr.strip()}")
    data = find_data()
    os.environ["ISU_DATA"] = str(data)  # targeted.py reads depth from here and masks from ISU_MASKS
    mk = next(Path("/kaggle/input").rglob("sample_00000_mask.png"), None)
    if mk is not None:
        os.environ["ISU_MASKS"] = str(mk.parent)
    log(f"STARTUP masks {os.environ.get('ISU_MASKS')}")
    log(f"STARTUP data {data}: real {len(list((data / 'real').glob('*.jpg')))}, labels "
        f"{len(list((data / 'labels').glob('*.json')))}; caches "
        f"{[str(p) for p in Path('/kaggle/input').rglob('*_cache.json')]}")
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    log("setup: pip install + clone starter kit")
    sh('pip install -q "transformers>=4.57,<5" accelerate einops torch-fidelity torchmetrics scikit-image')
    if not KIT.exists():
        sh(f"git clone -q {STARTER_KIT[0]} {KIT} && git -C {KIT} checkout -q {STARTER_KIT[1]}")
    (TMP / "requirements-generator.txt").write_text(GEN_REQS)
    sh(f"pip install -q --no-deps --target {TMP / 'genlibs'} -r {TMP / 'requirements-generator.txt'}")
    if CONFIG.get("proxy"):
        sh('pip install -q "bitsandbytes==0.45.5"')
    log("setup done")
    order = ["gen", "fail", "confirm", "sam", "realism", "clip", "moon"] + (["verify"] if CONFIG["tier"] == "t2" else [])
    codes = {"gen": run_streamed("gen")}
    if codes["gen"] == 0 and CONFIG.get("proxy"):
        codes["proxy"] = run_streamed("proxy")
    elif codes["gen"] == 0:
        for c in CANDS:
            for st in order[1:]:
                codes[f"{st}:{c}"] = run_streamed(st, c)
                log(f"PROGRESS candidate {CANDS.index(c) + 1}/{len(CANDS)} {c}: {st} done")
    if CONFIG.get("regression"):
        regression_check()
    stop.set()
    (WORK / "summary.json").write_text(json.dumps({"config": CONFIG, "exit_codes": codes,
                                                    "wall_s": round(time.time() - T0, 1)}, indent=1))
    log(f"ALL DONE {codes}")


if __name__ == "__main__":
    log(f"process start argv={sys.argv[1:]}")
    if len(sys.argv) > 1:
        import faulthandler
        faulthandler.dump_traceback_later(max(60, int(os.environ.get("STAGE_LIMIT", "7200")) - 120), exit=False)
        sys.path.insert(0, str(TMP / "Scripts"))
        if sys.argv[1] == "sam_worker":
            sam_worker(find_data(), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        else:
            STAGES[sys.argv[1]](find_data())
    else:
        driver()
