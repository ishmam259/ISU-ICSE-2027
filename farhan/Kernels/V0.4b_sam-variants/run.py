"""V0.4b: which camera-model step drives the SAM score? (V0.4 short run: SAM mean 0.249 vs 0.05-0.09 for colour edits)

Five variants of the V0.4 camera model on the 60 paired scenes; for each: official SAM validity score (simulated vs
generated) and official realism (R_win, FID, KID). Variants split over the two T4s (one process per GPU).
Live log: STARTUP lines, 60 s heartbeat, per-variant progress, time limit per GPU stage.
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
PINS = {"facebook/sam-vit-base": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f"}
TMP = Path("/tmp/isu")
WORK = Path("/kaggle/working")
KIT = TMP / "starterkit"
SELF = TMP / "run.py"
T0 = time.time()
CAMERA_SRC = ""  # filled by build.py
PARAMS = {}  # filled by build.py
VARIANTS = {
    "full": {},
    "no_blur": {"blur": 0},
    "no_blur_noise": {"blur": 0, "noise": 0},
    "no_blur_noise_jpeg_hot": {"blur": 0, "noise": 0, "jpeg_quality": 100, "hot_pixels": 0},
    "colour_only": {"blur": 0, "noise": 0, "jpeg_quality": 100, "hot_pixels": 0, "bloom_strength": 0, "vignette": 0},
}
GPU0 = ["full", "no_blur", "no_blur_noise"]
GPU1 = ["no_blur_noise_jpeg_hot", "colour_only"]
BUDGET = {"gpu0": (3 * 14 * 60, 80 * 60), "gpu1": (2 * 14 * 60, 60 * 60)}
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


def patch_pins():
    import transformers
    orig = transformers.pipeline

    def pipe(*a, **kw):
        if kw.get("model") in PINS and "revision" not in kw:
            kw["revision"] = PINS[kw["model"]]
        return orig(*a, **kw)
    transformers.pipeline = pipe


def worker(names, data):
    patch_pins()
    sys.path.insert(0, str(TMP))
    sys.path.insert(0, str(KIT / "track_a"))
    import image_metrics_utils as U
    import track_a_metrics as M
    from camera_model import CameraModel
    from PIL import Image
    paired = sorted(p.name[:-9] for p in (data / "real").glob("*_real.jpg"))
    seg = U.TransformersSamSegmenter()
    t_all = time.perf_counter()
    for k, name in enumerate(names):
        if k:
            log(f"{k}/{len(names)} variants done, ETA ~{fmt((time.perf_counter() - t_all) / k * (len(names) - k))}")
        log(f"variant {k + 1}/{len(names)} = {name} {VARIANTS[name]}")
        t = time.perf_counter()
        f = TMP / f"v_{name}"
        for n in ("simulated", "generated", "reference"):
            (f / n).mkdir(parents=True, exist_ok=True)
        cm = CameraModel(dict(PARAMS, **VARIANTS[name]))
        for s in paired:
            shutil.copy(data / "images" / f"{s}_sim.png", f / "simulated" / f"{s}_sim.png")
            shutil.copy(data / "real" / f"{s}_real.jpg", f / "reference" / f"{s}_real.jpg")
            cm.translate(Image.open(data / "images" / f"{s}_sim.png"), seed=int(s[-5:])).save(f / "generated" / f"{s}.png")
        r = U.evaluate_validity(f / "simulated", f / "generated", seg, None)
        sc = sorted(x["semantic"]["semantic_segmentation_score"] for x in r["images"])
        rl = M.evaluate_public_realism({n: f / n for n in ("simulated", "generated", "reference")})
        g = dict(rl["generated_vs_real"]["summary"], **rl["generated_vs_real"]["distribution"])
        si = dict(rl["simulated_vs_real"]["summary"], **rl["simulated_vs_real"]["distribution"])
        wins = sum((g[m] > si[m]) if d == "higher" else (g[m] < si[m])
                   for m, d in rl["metric_directions"].items() if g.get(m) is not None and si.get(m) is not None)
        res = {"variant": name, "overrides": VARIANTS[name], "sam_mean": sum(sc) / len(sc),
               "sam_p95": sc[int(.95 * (len(sc) - 1))], "sam_max": sc[-1], "R_win": wins,
               "fid": g["fid"], "kid": g["kid_mean"], "fid_sim": si["fid"], "kid_sim": si["kid_mean"],
               "seconds": round(time.perf_counter() - t)}
        (WORK / "reports").mkdir(exist_ok=True)
        (WORK / "reports" / f"variant_{name}.json").write_text(json.dumps(res, indent=1))
        log(f"RESULT {name}: SAM mean {res['sam_mean']:.3f} p95 {res['sam_p95']:.3f} | R_win {wins}/16 "
            f"FID {g['fid']:.1f} (sim {si['fid']:.1f}) KID {g['kid_mean']:.4f} | {res['seconds']}s")
        shutil.rmtree(f, ignore_errors=True)


def heartbeat(stop):
    while not stop.wait(60):
        for label, st in list(RUNNING.items()):
            el = time.time() - st["t0"]
            exp, mx = BUDGET[label]
            log(f"alive | {label} | {fmt(el)} of ~{fmt(exp)} (limit {fmt(mx)}) | lines {st['n']} | last: {st['last'][:120]}")


def run_streamed(label, argv, gpu):
    exp, mx = BUDGET[label]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", STAGE_LIMIT=str(int(mx)))
    log(f"start {label} on GPU {gpu} (expected ~{fmt(exp)}, limit {fmt(mx)})")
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
    log(f"STARTUP V0.4b python {sys.version.split()[0]} pid {os.getpid()}")
    r = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True)
    log(f"STARTUP GPUs: {r.stdout.strip() or r.stderr.strip()}")
    data = find_data()
    log(f"STARTUP data {data}: real {len(list((data / 'real').glob('*.jpg')))}")
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    log("setup: pip install + clone starter kit")
    sh('pip install -q "transformers>=4.57,<5" torch-fidelity torchmetrics scikit-image')
    if not KIT.exists():
        sh(f"git clone -q {STARTER_KIT[0]} {KIT} && git -C {KIT} checkout -q {STARTER_KIT[1]}")
    log("setup done")
    codes = {}
    th = [threading.Thread(target=lambda: codes.__setitem__("gpu0", run_streamed("gpu0", ["w"] + GPU0, "0"))),
          threading.Thread(target=lambda: codes.__setitem__("gpu1", run_streamed("gpu1", ["w"] + GPU1, "1")))]
    for x in th:
        x.start()
    for x in th:
        x.join()
    stop.set()
    rows = [json.loads(p.read_text()) for p in sorted((WORK / "reports").glob("variant_*.json"))]
    for r_ in rows:
        log(f"SUMMARY {r_['variant']:24s} SAM {r_['sam_mean']:.3f}  R_win {r_['R_win']}/16  FID {r_['fid']:.1f}  KID {r_['kid']:.4f}")
    (WORK / "summary.json").write_text(json.dumps({"exit_codes": codes, "variants": rows,
                                                    "wall_s": round(time.time() - T0, 1)}, indent=1))
    log(f"ALL DONE {codes}")


if __name__ == "__main__":
    log(f"process start argv={sys.argv[1:]}")
    if len(sys.argv) > 1:
        import faulthandler
        faulthandler.dump_traceback_later(max(60, int(os.environ.get("STAGE_LIMIT", "7200")) - 120), exit=False)
        worker(sys.argv[2:], find_data())
    else:
        driver()
