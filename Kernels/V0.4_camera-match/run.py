"""V0.4 camera-match generator on Kaggle (PLAN V0): generate, then score with the official code.

MODE (set at build time): "short" = the 60 paired scenes (Tier 1); "full" = all 1,060 scenes, writes the submission
folder (generated/ + generation_times.json) and checks it.
Stages (each a subprocess with live log, 60 s heartbeat, time limit):
  gen      CPU: Scripts/camera_model.py (embedded) with params fitted on half A; timed -> generation_times.json
  fail60   GPU0+1: official evaluate_failure_rate, Qwen fp32, ALL 1,060 labels, answer cache seeded from V0.2d
  moon60   (full only) Moondream guardrail on the 60: untouched renders and our images, official prompt
  sam60    official evaluate_validity (SAM) simulated vs generated on the 60
  realism  official evaluate_public_realism on the 60
  verify   (full only) 1,060 PNGs, 960x540 RGB, stems match, generation_times.json present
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
        "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"}
TMP = Path("/tmp/isu")
WORK = Path("/kaggle/working")
KIT = TMP / "starterkit"
SELF = TMP / "run.py"
SUB = WORK / "submission"
T0 = time.time()
MODE = "short"  # set by build.py
CAMERA_SRC = ""  # filled by build.py
PARAMS = {}  # filled by build.py
BUDGET = {"gen": (6 * 60, 40 * 60), "fail60": (20 * 60, 90 * 60), "moon60": (25 * 60, 75 * 60), "sam60": (12 * 60, 45 * 60),
          "realism": (4 * 60, 30 * 60), "verify": (60, 15 * 60)}
RUNNING = {}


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
    paired = [s for s in allst if (data / "real" / f"{s}_real.jpg").exists()]
    return allst, paired


def patch_pins(fp32_split=False):
    """Pinned revisions for every model the kit loads; optionally Qwen in fp32 split over all GPUs."""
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
    """Kit Qwen analyzer behind a disk cache. Same outputs as the kit (Qwen is deterministic per image + prompt)."""

    def __init__(self, cache_path, factory=None):
        self.factory = factory
        self.cache_path = Path(cache_path)
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.inner = None
        self.hits = self.misses = 0

    def _model(self):
        if self.inner is None:
            import image_metrics_utils as U
            self.inner = self.factory() if self.factory else U.Qwen25VLAnalyzer()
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

    def __getattr__(self, name):  # revision / seed / DETERMINISTIC_SETTINGS for the kit's report
        return getattr(self._model(), name)


def gen(data):
    sys.path.insert(0, str(TMP))
    from camera_model import CameraModel
    from PIL import Image
    allst, paired = stems(data)
    todo = allst if MODE == "full" else paired
    out = SUB / "generated"
    out.mkdir(parents=True, exist_ok=True)
    cm = CameraModel(PARAMS)
    t0 = time.perf_counter()
    for i, s in enumerate(todo, 1):
        cm.translate(Image.open(data / "images" / f"{s}_sim.png"), seed=int(s[-5:])).save(out / f"{s}.png")
        if i % 50 == 0 or i == len(todo):
            el = time.perf_counter() - t0
            log(f"gen {i}/{len(todo)} {el / i:.3f} s/img ETA ~{fmt(el / i * (len(todo) - i))}")
    total = time.perf_counter() - t0  # load + translate + PNG write per scene
    (SUB / "generation_times.json").write_text(json.dumps(
        {"total_seconds": total, "scenes": len(todo), "seconds_per_scene": total / len(todo),
         "hardware": "kaggle cpu (single process)", "generator": "V0.4 camera-match", "params": "camera_v1"}, indent=1))
    log(f"gen DONE {len(todo)} images, {total / len(todo):.3f} s/scene")


def folders60(data):
    _, paired = stems(data)
    f = TMP / "eval60"
    if f.exists():
        shutil.rmtree(f)
    for n in ("simulated", "generated", "reference", "labels"):
        (f / n).mkdir(parents=True)
    for lp in (data / "labels").glob("*.json"):  # ALL labels: the official prompt is built from every label file
        shutil.copy(lp, f / "labels" / f"{lp.stem}_label.json")
    for s in paired:
        shutil.copy(data / "real" / f"{s}_real.jpg", f / "reference" / f"{s}_real.jpg")
        shutil.copy(data / "images" / f"{s}_sim.png", f / "simulated" / f"{s}_sim.png")
        shutil.copy(SUB / "generated" / f"{s}.png", f / "generated" / f"{s}.png")
    return {n: f / n for n in ("simulated", "generated", "reference", "labels")}


def fail60(data):
    patch_pins(fp32_split=True)
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import track_a_metrics as M
    F = folders60(data)
    (WORK / "reports").mkdir(exist_ok=True)
    cache = WORK / "reports" / "qwen32_cache.json"
    merged = {}
    for seed in Path("/kaggle/input").rglob("qwen32_cache.json"):
        merged.update(json.loads(seed.read_text()))
        log(f"cache seed {seed}")
    cache.write_text(json.dumps(merged))
    an = CachedAnalyzer(cache)
    log(f"fail60: {len(merged)} cached answers, {len(list(F['labels'].iterdir()))} labels")
    t = time.perf_counter()
    fr = M.evaluate_failure_rate(F, an)
    (WORK / "reports" / "report_fail60_qwen32.json").write_text(json.dumps({"failure_raw": fr}, indent=1, default=str))
    empty = [r["image"] for r in fr["images"] if not r["real_prediction"] or not r["generated_prediction"]]
    log(f"fail60 DONE: failure {fr['failures']}/{fr['executed']} = {fr['failure_rate']}, prompt {len(fr['prompt'])} chars, "
        f"cache hits {an.hits} misses {an.misses}, unparseable {len(empty)} {empty}, {time.perf_counter() - t:.0f}s")


def moon60(data):
    """Moondream guardrail (secondary VLM): official evaluate_failure_rate, all 1,060 labels, on the untouched
    renders (baseline with the official prompt) and on our images. Real-photo answers are computed once (cache)."""
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import image_metrics_utils as U
    import track_a_metrics as M
    an = CachedAnalyzer(WORK / "reports" / "moondream_cache.json",
                        lambda: U.MoondreamAnalyzer(revision="2025-06-21", device="cuda", seed=0))
    (WORK / "reports").mkdir(exist_ok=True)
    out = {}
    for tag in ("identity", "camera"):
        F = folders60(data)
        if tag == "identity":  # the untouched render as "generated"
            for p in F["simulated"].glob("*_sim.png"):
                shutil.copy(p, F["generated"] / p.name.replace("_sim.png", ".png"))
        fr = M.evaluate_failure_rate(F, an)
        (WORK / "reports" / f"report_moon60_{tag}.json").write_text(json.dumps({"failure_raw": fr}, indent=1, default=str))
        out[tag] = f"{fr['failures']}/{fr['executed']}"
        log(f"moon60 {tag}: failure {fr['failures']}/{fr['executed']} = {fr['failure_rate']}, prompt {len(fr['prompt'])} chars")
    log(f"moon60 DONE {out} (cache hits {an.hits} misses {an.misses})")


def sam60(data):
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    import image_metrics_utils as U
    F = folders60(data)
    r = U.evaluate_validity(F["simulated"], F["generated"], U.TransformersSamSegmenter(), TMP / "sam60")
    sc = {row["image"]: row["semantic"]["semantic_segmentation_score"] for row in r["images"]}
    (WORK / "reports").mkdir(exist_ok=True)
    (WORK / "reports" / "sam60.json").write_text(json.dumps({"scores": sc, "summary": r.get("summary")}, indent=1, default=str))
    v = sorted(sc.values())
    log(f"sam60 DONE: n={len(v)} mean={sum(v) / len(v):.3f} p95={v[int(.95 * (len(v) - 1))]:.3f} max={v[-1]:.3f} "
        f"(V0.3 ref: bright/gamma 0.05-0.08, warm_look 0.09, blur_r1 0.17)")


def realism(data):
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    import track_a_metrics as M
    F = folders60(data)
    r = M.evaluate_public_realism(F)
    (WORK / "reports").mkdir(exist_ok=True)
    (WORK / "reports" / "realism60.json").write_text(json.dumps(r, indent=1, default=str))
    g = dict(r["generated_vs_real"]["summary"], **r["generated_vs_real"]["distribution"])
    s = dict(r["simulated_vs_real"]["summary"], **r["simulated_vs_real"]["distribution"])
    wins = sum((g[k] > s[k]) if d == "higher" else (g[k] < s[k])
               for k, d in r["metric_directions"].items() if g.get(k) is not None and s.get(k) is not None)
    log(f"realism DONE: R_win {wins}/16, FID {g['fid']:.1f} (sim {s['fid']:.1f}), KID {g['kid_mean']:.4f} "
        f"(sim {s['kid_mean']:.4f})")


def verify(data):
    from PIL import Image
    allst, _ = stems(data)
    gdir = SUB / "generated"
    have = sorted(p.stem for p in gdir.glob("*.png"))
    bad = []
    for s in have:
        im = Image.open(gdir / f"{s}.png")
        if im.size != (960, 540) or im.mode != "RGB":
            bad.append(s)
    ok = have == allst and not bad and (SUB / "generation_times.json").exists()
    log(f"verify {'OK' if ok else 'FAILED'}: {len(have)}/{len(allst)} images, wrong size/mode {len(bad)}, "
        f"missing {sorted(set(allst) - set(have))[:10]}, extra {sorted(set(have) - set(allst))[:10]}")
    if not ok:
        sys.exit(3)


def heartbeat(stop):
    while not stop.wait(60):
        for label, st in list(RUNNING.items()):
            el = time.time() - st["t0"]
            exp, mx = BUDGET[label]
            log(f"alive | {label} | {fmt(el)} of ~{fmt(exp)} (limit {fmt(mx)}) | lines {st['n']} | last: {st['last'][:120]}")


def run_streamed(label, argv):
    exp, mx = BUDGET[label]
    env = dict(os.environ, PYTHONUNBUFFERED="1", STAGE_LIMIT=str(int(mx)))
    log(f"start {label} (expected ~{fmt(exp)}, limit {fmt(mx)})")
    p = subprocess.Popen([sys.executable, str(SELF)] + argv, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    st = RUNNING[label] = {"t0": time.time(), "last": "", "n": 0}
    timer = threading.Timer(mx, lambda: (log(f"WATCHDOG: {label} over limit {fmt(mx)}, killing"), p.kill()))
    timer.start()
    with open(WORK / f"log_{label}.txt", "w") as f:
        for line in p.stdout:
            f.write(line)
            f.flush()
            st["last"], st["n"] = line.rstrip(), st["n"] + 1
            print(f"  [{label}] {line.rstrip()}", flush=True)
    p.wait()
    timer.cancel()
    RUNNING.pop(label, None)
    log(f"{label} exit {p.returncode} after {fmt(time.time() - st['t0'])}")
    return p.returncode


def driver():
    WORK.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, SELF)
    (TMP / "camera_model.py").write_text(CAMERA_SRC)
    log(f"STARTUP V0.4 mode={MODE} python {sys.version.split()[0]} pid {os.getpid()}")
    r = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True)
    log(f"STARTUP GPUs: {r.stdout.strip() or r.stderr.strip()}")
    data = find_data()
    seeds = [str(p) for p in Path("/kaggle/input").rglob("qwen32_cache.json")]
    log(f"STARTUP data {data}: real {len(list((data / 'real').glob('*.jpg')))}, "
        f"labels {len(list((data / 'labels').glob('*.json')))}; cache seeds {seeds}")
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    log("setup: pip install + clone starter kit")
    sh('pip install -q "transformers>=4.57,<5" accelerate einops torch-fidelity torchmetrics scikit-image')
    if not KIT.exists():
        sh(f"git clone -q {STARTER_KIT[0]} {KIT} && git -C {KIT} checkout -q {STARTER_KIT[1]}")
    log("setup done")
    codes = {"gen": run_streamed("gen", ["gen"])}
    if codes["gen"] == 0:
        for st in ("fail60", "sam60", "realism") + (("moon60", "verify") if MODE == "full" else ()):
            codes[st] = run_streamed(st, [st])
    stop.set()
    (WORK / "summary.json").write_text(json.dumps({"mode": MODE, "exit_codes": codes,
                                                    "wall_s": round(time.time() - T0, 1)}, indent=1))
    log(f"ALL DONE {codes}")


if __name__ == "__main__":
    log(f"process start argv={sys.argv[1:]}")
    if len(sys.argv) > 1:
        import faulthandler  # print every thread's stack shortly before the watchdog kill
        faulthandler.dump_traceback_later(max(60, int(os.environ.get("STAGE_LIMIT", "7200")) - 120), exit=False)
        {"gen": gen, "fail60": fail60, "moon60": moon60, "sam60": sam60, "realism": realism, "verify": verify}[sys.argv[1]](find_data())
    else:
        driver()
