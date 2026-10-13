"""V0.2 eval harness (Kaggle, 2x T4): run the OFFICIAL Track A evaluator, unmodified, on a submission folder.

What the harness adds around the official code (starter kit pinned at commit 2ea8759):
  * pinned model revisions (HF commit hashes) for Qwen, SAM, CLIP; Moondream already pinned by the kit;
  * Qwen dtype override: the kit loads torch_dtype="auto" (bf16), which a T4 lacks; we try the given order;
  * one VLM per GPU in parallel (Qwen on GPU1, Moondream on GPU0) via CUDA_VISIBLE_DEVICES;
  * per-stage wall-clock timer; evaluator outputs in /tmp (SAM visuals ~10 GB), only JSON copied to /kaggle/working.

Modes (one file because a Kaggle script kernel uploads one file):
  python run.py                    # driver: setup, build submission, launch both evaluators, collect
  python run.py eval --vlm qwen    # worker (launched by the driver)

Config via env or the CONFIG dict below: SCENES ("smoke5", "paired60", "all"), SOURCE ("identity").
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CONFIG = {
    "SCENES": os.environ.get("SCENES", "smoke5"),
    "SOURCE": os.environ.get("SOURCE", "identity"),
    "QWEN_DTYPES": os.environ.get("QWEN_DTYPES", "float16,float32,bfloat16").split(","),
    "VLMS": os.environ.get("VLMS", "qwen,moondream").split(","),
}
STARTER_KIT = ("https://github.com/isu-challenge/Starterkit-ICSE-2027.git", "2ea8759e82e623e998d00871e0382c9b3f25c4e6")
PINS = {
    "Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "facebook/sam-vit-base": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
    "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    # vikhyatk/moondream2 is loaded by the kit with revision="2025-06-21" (= 9a7d4024050840e001defacec2b00727e89149e6)
}
PROBE_TIMEOUT = int(os.environ.get("PROBE_TIMEOUT", "600"))  # model download + load + 1 image
SMOKE5 = ["sample_00001", "sample_00002", "sample_00005", "sample_00006", "sample_00007"]  # first 5 of half A
TMP = Path("/tmp/isu")
WORK = Path("/kaggle/working")
KIT = TMP / "starterkit"
SELF = TMP / "run.py"


T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def find_data():
    for p in Path("/kaggle/input").rglob("scene_manifest.json"):
        return p.parent
    raise FileNotFoundError("dataset isu-challenge-base-v0 not attached")


def setup():
    sh('pip install -q "transformers>=4.57,<5" torch-fidelity torchmetrics einops scikit-image')
    if not KIT.exists():
        sh(f"git clone -q {STARTER_KIT[0]} {KIT} && git -C {KIT} checkout -q {STARTER_KIT[1]}")


def stems_for(data, which):
    if which == "smoke5":
        return SMOKE5
    allst = sorted(p.stem for p in (data / "labels").glob("*.json"))
    if which == "paired60":
        return [s for s in allst if (data / "real" / f"{s}_real.jpg").exists()]
    return allst


def build_submission(data, stems, source):
    """Official layout: simulated/<stem>_sim.png, generated/<stem>.png, reference/ (all real photos), labels/."""
    sub = TMP / "submissions" / f"{source}_{CONFIG['SCENES']}"
    if sub.exists():
        shutil.rmtree(sub)
    for d in ("simulated", "generated", "reference", "labels"):
        (sub / d).mkdir(parents=True)
    for p in (data / "real").glob("*_real.jpg"):
        shutil.copy(p, sub / "reference" / p.name)
    t0 = time.perf_counter()
    for s in stems:
        shutil.copy(data / "images" / f"{s}_sim.png", sub / "simulated" / f"{s}_sim.png")
        shutil.copy(data / "labels" / f"{s}.json", sub / "labels" / f"{s}_label.json")
        if source == "identity":  # V0.0: generated = untouched render
            shutil.copy(data / "images" / f"{s}_sim.png", sub / "generated" / f"{s}.png")
        else:
            raise ValueError(source)
    total = time.perf_counter() - t0
    (sub / "generation_times.json").write_text(json.dumps({"total_seconds": total, "hardware": "kaggle-cpu-copy"}))
    return sub


# ---------------------------------------------------------------- worker (one VLM, one GPU)
def patch_for_pins_and_dtype(dtype_name):
    import torch
    import transformers

    def with_pin(fn):
        def wrapped(name, *a, **kw):
            if isinstance(name, str) and name in PINS and "revision" not in kw:
                kw["revision"] = PINS[name]
            return fn(name, *a, **kw)
        return wrapped

    for cls in ("AutoProcessor", "AutoModelForCausalLM", "CLIPModel", "CLIPProcessor",
                "Qwen2_5_VLForConditionalGeneration"):
        c = getattr(transformers, cls)
        orig = c.from_pretrained.__func__

        def make(orig, c=c, cls=cls):
            def fp(klass, name, *a, **kw):
                if isinstance(name, str) and name in PINS and "revision" not in kw:
                    kw["revision"] = PINS[name]
                if cls == "Qwen2_5_VLForConditionalGeneration" and kw.get("torch_dtype") == "auto":
                    kw["torch_dtype"] = getattr(torch, dtype_name)
                return orig(klass, name, *a, **kw)
            return classmethod(fp)
        setattr(c, "from_pretrained", make(orig))
    transformers.pipeline = with_pin(transformers.pipeline)


def timed(obj, name, timings):
    fn = getattr(obj, name)

    def wrapped(*a, **kw):
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            timings[name] = round(time.perf_counter() - t, 2)
    setattr(obj, name, staticmethod(wrapped) if isinstance(obj, type) else wrapped)


def worker(vlm, sub, dtype_name):
    patch_for_pins_and_dtype(dtype_name)
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import evaluator_cli as E

    timings = {}
    for n in ("evaluate_validity", "evaluate_realism", "evaluate_failures", "build_report", "evaluate_efficiency"):
        timed(E.EvaluatorTrackA, n, timings)
    timed(E, "clip_visual_diversity", timings)
    out = TMP / "out" / vlm / "report.json"
    t = time.perf_counter()
    report = E.ParticipantEvaluator(sub, out, vlm, "cuda").evaluate()
    timings["total"] = round(time.perf_counter() - t, 2)
    dest = WORK / "reports"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"report_{vlm}.json").write_text(json.dumps(report, indent=1, default=str))
    executed = report.get("failure_raw", {}).get("executed") or 0
    meta = {"vlm": vlm, "dtype": dtype_name if vlm == "qwen" else "kit default", "scenes": CONFIG["SCENES"],
            "n_generated": len(list((Path(sub) / "generated").glob("*.png"))), "executed_failure": executed,
            "stage_seconds": timings, "pins": PINS, "starter_kit": STARTER_KIT[1]}
    (dest / f"meta_{vlm}.json").write_text(json.dumps(meta, indent=1))
    print("WORKER DONE", json.dumps(meta), flush=True)


def qwen_dtype_probe(data):
    """Load Qwen in each dtype in order; keep the first that loads and returns parseable JSON on one real photo."""
    probe = {}
    for dt in CONFIG["QWEN_DTYPES"]:
        code = (
            "import sys,json,time;sys.path.insert(0,'%s');import run;run.patch_for_pins_and_dtype('%s');"
            "sys.path.insert(0,'%s');import image_metrics_utils as U;from PIL import Image;"
            "t=time.perf_counter();a=U.Qwen25VLAnalyzer();load=time.perf_counter()-t;"
            "im=Image.open('%s').convert('RGB');t=time.perf_counter();"
            "p,r=a.classify_features(im,{'driver_safety_belt':['NO','YES'],'suitcase':['NO','YES']});"
            "print('PROBE',json.dumps({'load_s':load,'infer_s':time.perf_counter()-t,'pred':p,'raw':r['answer'][:200]}))"
        ) % (SELF.parent, dt, KIT / "track_a", data / "real" / "sample_00001_real.jpg")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONUNBUFFERED="1")
        log(f"Qwen dtype probe: trying {dt} (limit {PROBE_TIMEOUT}s)")
        out_lines = []
        p = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        try:
            deadline = time.time() + PROBE_TIMEOUT
            for l in p.stdout:  # stream to the Kaggle log as it happens
                print("  [probe]", l.rstrip(), flush=True)
                out_lines.append(l)
                if time.time() > deadline:
                    raise subprocess.TimeoutExpired(dt, PROBE_TIMEOUT)
            p.wait(timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
            log(f"Qwen dtype probe: {dt} timed out")
        line = next((l for l in out_lines if l.startswith("PROBE")), None)
        ok = p.returncode == 0 and line is not None and json.loads(line[6:])["pred"] != {}
        probe[dt] = json.loads(line[6:]) if line else {"error": "".join(out_lines)[-800:]}
        probe[dt]["ok"] = ok
        print("QWEN PROBE", dt, json.dumps(probe[dt])[:500], flush=True)
        if ok:
            return dt, probe
    return None, probe


def driver():
    WORK.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, SELF)  # workers and the dtype probe import/run this copy
    t0 = time.perf_counter()
    log("setup: pip install + clone starter kit")
    setup()
    data = find_data()
    log(f"data at {data}")
    stems = stems_for(data, CONFIG["SCENES"])
    sub = build_submission(data, stems, CONFIG["SOURCE"])
    print(f"submission {sub}: {len(stems)} scenes", flush=True)
    dtype, probe = qwen_dtype_probe(data) if "qwen" in CONFIG["VLMS"] else ("n/a", {})
    (WORK / "reports").mkdir(exist_ok=True)
    (WORK / "reports" / "qwen_dtype_probe.json").write_text(json.dumps({"chosen": dtype, "probe": probe}, indent=1))
    procs = []
    for vlm, gpu in (("moondream", "0"), ("qwen", "1")):
        if vlm not in CONFIG["VLMS"] or (vlm == "qwen" and dtype is None):
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
        log(f"starting {vlm} evaluator on GPU {gpu}")
        p = subprocess.Popen([sys.executable, str(SELF), "eval", "--vlm", vlm, "--sub", str(sub),
                              "--dtype", dtype or "float16"], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        procs.append((vlm, p))
    import threading

    def pump(vlm, p):  # interleave both workers' output in the Kaggle log, prefixed, and keep a file copy
        with open(WORK / f"log_{vlm}.txt", "w") as f:
            for l in p.stdout:
                f.write(l)
                print(f"  [{vlm}] {l.rstrip()}", flush=True)
    threads = [threading.Thread(target=pump, args=(v, p)) for v, p in procs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for vlm, p in procs:
        p.wait()
        log(f"{vlm} exit {p.returncode}")
    summary = {"scenes": CONFIG["SCENES"], "n": len(stems), "qwen_dtype": dtype, "wall_s": round(time.perf_counter() - t0, 1),
               "exit_codes": {v: p.returncode for v, p in procs}}
    for vlm, _ in procs:
        f = WORK / "reports" / f"report_{vlm}.json"
        if f.exists():
            r = json.loads(f.read_text())
            fr = r.get("failure_raw", {})
            summary[vlm] = {"failure_rate": fr.get("failure_rate"), "failures": fr.get("failures"),
                            "executed": fr.get("executed"),
                            "stage_seconds": json.loads((WORK / "reports" / f"meta_{vlm}.json").read_text())["stage_seconds"]}
    (WORK / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--vlm", required=True)
        ap.add_argument("--sub", required=True)
        ap.add_argument("--dtype", default="float16")
        a = ap.parse_args()
        worker(a.vlm, a.sub, a.dtype)
    else:
        driver()
