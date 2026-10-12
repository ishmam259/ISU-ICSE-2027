"""V0.2d: official failure stage with Qwen fp32 + a disk cache of Qwen answers, all 1,060 labels in labels/.

Why (E0.2c, E0.3): fp16 Qwen breaks on 17 real photos (fp32 fixes it); Qwen is deterministic for the same image and
prompt, so its answers can be cached; and the official prompt is built from ALL labels in the submission, so every
failure run must see all 1,060 label files (only the 60 paired scenes are executed).
CachedAnalyzer wraps the kit's Qwen25VLAnalyzer.classify_features with a cache keyed by sha1(pixels) + sha1(vocabulary);
the kit's evaluate_failure_rate runs unchanged. The model loads only when an image is not cached.
This run: identity baseline on the 60 scenes with the official prompt, and writes qwen32_cache.json for later runs.

(Earlier docstring of V0.2c follows.)
V0.2c: Qwen2.5-VL-3B in fp32 (split over both T4s) — fixes the fp16 "!!!!" overflow found in V0.0 (E0.0).

fp16 Qwen returned only "!!!!" on 17 of the 60 real photos, which the official evaluator counts as automatic failures.
This run:
  1. probe: load Qwen fp32 with device_map="auto" over GPU0+GPU1, answer one of the broken photos (sample_00003);
     stop if the answer is still unparseable;
  2. official failure stage (EvaluatorTrackA.evaluate_failures, unmodified) on the 60 paired scenes with the untouched
     renders as "generated" -> honest identity baseline in fp32;
  3. save Qwen's answers on the 60 real photos (they never change) -> qwen32_real_answers.json, the answer cache.
Live log: STARTUP lines, 60 s heartbeat with ETA, stage time limit with stack dump.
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
PINS = {"Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3"}
TMP = Path("/tmp/isu")
WORK = Path("/kaggle/working")
KIT = TMP / "starterkit"
SELF = TMP / "run.py"
T0 = time.time()
PROBE_STEM = "sample_00003"  # fp16 gave "!!!!" on this real photo
# expected / max seconds per stage (fp32 speed unknown; the probe prints the measured s/image)
BUDGET = {"probe": (5 * 60, 25 * 60), "fail60": (35 * 60, 2 * 3600)}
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


def patch_fp32():
    """Pinned revision, fp32, and split the model over all visible GPUs."""
    import torch
    import transformers
    for cls in ("AutoProcessor", "Qwen2_5_VLForConditionalGeneration"):
        c = getattr(transformers, cls)
        orig = c.from_pretrained.__func__

        def make(orig, cls=cls):
            def fp(klass, name, *a, **kw):
                if isinstance(name, str) and name in PINS and "revision" not in kw:
                    kw["revision"] = PINS[name]
                if cls == "Qwen2_5_VLForConditionalGeneration":
                    kw["torch_dtype"] = torch.float32
                    kw["device_map"] = "auto"
                    kw["max_memory"] = {i: "13GiB" for i in range(torch.cuda.device_count())}
                return orig(klass, name, *a, **kw)
            return classmethod(fp)
        setattr(c, "from_pretrained", make(orig))


def probe(data):
    patch_fp32()
    sys.path.insert(0, str(KIT / "track_a"))
    import image_metrics_utils as U
    from PIL import Image
    t = time.perf_counter()
    a = U.Qwen25VLAnalyzer()
    log(f"PROBE loaded fp32 in {time.perf_counter() - t:.0f}s; device map: {sorted(set(a.model.hf_device_map.values()))}")
    t = time.perf_counter()
    pred, raw = a.classify_features(Image.open(data / "real" / f"{PROBE_STEM}_real.jpg").convert("RGB"),
                                    {"driver_safety_belt": ["NO", "YES"], "suitcase": ["NO", "YES"]})
    sec = time.perf_counter() - t
    log(f"PROBE {PROBE_STEM} real photo: {sec:.1f}s, pred={pred}, raw={raw.get('answer', '')[:200]!r}")
    log(f"PROBE estimate for 60 scenes (real + render each): ~{fmt(sec * 120)}")
    (WORK / "probe.json").write_text(json.dumps({"seconds": sec, "pred": pred, "raw": raw.get("answer", "")[:400]}))
    if not pred:
        log("PROBE FAILED: fp32 answer still unparseable, stopping")
        sys.exit(2)


class CachedAnalyzer:
    """Kit Qwen analyzer behind a disk cache. Same outputs as the kit (Qwen is deterministic per image + prompt)."""

    def __init__(self, cache_path):
        self.cache_path = Path(cache_path)
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.inner = None
        self.hits = self.misses = 0

    def _model(self):
        if self.inner is None:
            import image_metrics_utils as U
            self.inner = U.Qwen25VLAnalyzer()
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


def fail60(data):
    patch_fp32()
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import track_a_metrics as M
    sub = TMP / "sub60"
    for n in ("simulated", "generated", "reference", "labels"):
        (sub / n).mkdir(parents=True, exist_ok=True)
    paired = sorted(p.name[:-9] for p in (data / "real").glob("*_real.jpg"))
    for lp in (data / "labels").glob("*.json"):  # ALL labels: the official prompt is built from every label file
        shutil.copy(lp, sub / "labels" / f"{lp.stem}_label.json")
    for s in paired:
        shutil.copy(data / "real" / f"{s}_real.jpg", sub / "reference" / f"{s}_real.jpg")
        shutil.copy(data / "images" / f"{s}_sim.png", sub / "simulated" / f"{s}_sim.png")
        shutil.copy(data / "images" / f"{s}_sim.png", sub / "generated" / f"{s}.png")
    log(f"fail60: {len(paired)} scenes executed, {len(list((sub / 'labels').iterdir()))} labels, qwen fp32 + cache")
    (WORK / "reports").mkdir(exist_ok=True)
    cache = WORK / "reports" / "qwen32_cache.json"
    seed = next(Path("/kaggle/input").rglob("qwen32_cache.json"), None)
    if seed is not None and not cache.exists():
        shutil.copy(seed, cache)
        log(f"seeded cache from {seed}")
    an = CachedAnalyzer(cache)
    t = time.perf_counter()
    fr = M.evaluate_failure_rate({n: sub / n for n in ("simulated", "generated", "reference", "labels")}, an)
    (WORK / "reports" / "report_qwen32_identity60_full_prompt.json").write_text(json.dumps({"failure_raw": fr}, indent=1, default=str))
    empty = [r["image"] for r in fr["images"] if not r["real_prediction"]]
    log(f"fail60 DONE: failure {fr['failures']}/{fr['executed']} = {fr['failure_rate']}, prompt {len(fr['prompt'])} chars, "
        f"cache hits {an.hits} misses {an.misses}, unparseable real {len(empty)} {empty}, {time.perf_counter() - t:.0f}s")


def heartbeat(stop):
    while not stop.wait(60):
        for label, st in list(RUNNING.items()):
            el = time.time() - st["t0"]
            exp, mx = BUDGET[label]
            log(f"alive | {label} | {fmt(el)} of ~{fmt(exp)} (ETA ~{fmt(exp - el)}, limit {fmt(mx)}) | "
                f"lines {st['n']} | last: {st['last'][:120]}")


def run_streamed(label, argv):
    exp, mx = BUDGET[label]
    env = dict(os.environ, PYTHONUNBUFFERED="1", STAGE_LIMIT=str(int(mx)))
    log(f"start {label} on GPU 0+1 (expected ~{fmt(exp)}, limit {fmt(mx)})")
    p = subprocess.Popen([sys.executable, str(SELF)] + argv, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    st = RUNNING[label] = {"t0": time.time(), "last": "", "n": 0}
    timer = threading.Timer(mx, lambda: (log(f"WATCHDOG: {label} over limit {fmt(mx)}, killing"), p.kill()))
    timer.start()
    with open(WORK / f"log_{label}.txt", "w") as f:
        for l in p.stdout:
            f.write(l)
            f.flush()
            st["last"], st["n"] = l.rstrip(), st["n"] + 1
            print(f"  [{label}] {l.rstrip()}", flush=True)
    p.wait()
    timer.cancel()
    RUNNING.pop(label, None)
    log(f"{label} exit {p.returncode} after {fmt(time.time() - st['t0'])}")
    return p.returncode


def driver():
    WORK.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, SELF)
    log(f"STARTUP python {sys.version.split()[0]} pid {os.getpid()}")
    r = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True)
    log(f"STARTUP GPUs: {r.stdout.strip() or r.stderr.strip()}")
    data = find_data()
    log(f"STARTUP data {data}: real photos {len(list((data / 'real').glob('*_real.jpg')))}")
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    log("setup: pip install + clone starter kit")
    sh('pip install -q "transformers>=4.57,<5" accelerate einops')
    if not KIT.exists():
        sh(f"git clone -q {STARTER_KIT[0]} {KIT} && git -C {KIT} checkout -q {STARTER_KIT[1]}")
    log("setup done")
    codes = {"probe": run_streamed("probe", ["probe"])}
    if codes["probe"] == 0:
        codes["fail60"] = run_streamed("fail60", ["fail60"])
    stop.set()
    (WORK / "summary.json").write_text(json.dumps({"exit_codes": codes, "wall_s": round(time.time() - T0, 1)}, indent=1))
    log(f"ALL DONE {codes}")


if __name__ == "__main__":
    log(f"process start argv={sys.argv[1:]}")
    if len(sys.argv) > 1:
        import faulthandler  # print every thread's stack shortly before the watchdog kill
        faulthandler.dump_traceback_later(max(60, int(os.environ.get("STAGE_LIMIT", "7200")) - 120), exit=False)
        {"probe": probe, "fail60": fail60}[sys.argv[1]](find_data())
    else:
        driver()
