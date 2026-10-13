"""V0.3 noise floors (PLAN V0): (a) VLM flips under imperceptible perturbations, (b) SAM validity ladder.

Inputs (attached): base dataset, masks_v1 dataset, and the V0.0 kernel output (sam_sim_cache_v1 = SAM partitions of
the untouched renders, so only edited images need SAM).
  (a) GPU1: official failure stage (Qwen) on the 60 paired scenes for 3 imperceptible perturbations
      (jpeg_q95, lsb_pm1, blur_r0.5). Compared offline with the V0.0 identity runs -> flip rate = noise floor delta.
  (b) GPU0 (+ GPU1 after a): official evaluate_validity (SAM, simulated vs edited) for the valid ladder and the
      deliberately invalid edits of Scripts/v03_edits.py, on 60 paired + 50 synth scenes. -> tau_SAM, AUC (gate G4).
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
PINS = {
    "Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "facebook/sam-vit-base": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
    "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
}
TMP = Path("/tmp/isu")
WORK = Path("/kaggle/working")
KIT = TMP / "starterkit"
SELF = TMP / "run.py"
T0 = time.time()
TINY = ["jpeg_q95", "lsb_pm1", "blur_r0.5"]
GPU0_EDITS = ["bright_0.8", "bright_0.9", "bright_1.1", "bright_1.2", "gamma_0.8", "gamma_1.25", "warm_look",
              "blur_r1", "blur_r2", "noise_s2", "noise_s4", "noise_s8", "jpeg_q70", "erase_phone"]
GPU1_EDITS = ["erase_can", "erase_suitcase", "belt_to_shirt", "shift_driver_8px"]


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sh(cmd):
    log(f"+ {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def find(name):
    for p in Path("/kaggle/input").rglob(name):
        return p
    raise FileNotFoundError(name)


def setup():
    sh('pip install -q "transformers>=4.57,<5" torch-fidelity torchmetrics einops scikit-image')
    if not KIT.exists():
        sh(f"git clone -q {STARTER_KIT[0]} {KIT} && git -C {KIT} checkout -q {STARTER_KIT[1]}")


def patch_pins(dtype_name="float16"):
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

        def make(orig, cls=cls):
            def fp(klass, name, *a, **kw):
                if isinstance(name, str) and name in PINS and "revision" not in kw:
                    kw["revision"] = PINS[name]
                if cls == "Qwen2_5_VLForConditionalGeneration" and kw.get("torch_dtype") == "auto":
                    kw["torch_dtype"] = getattr(torch, dtype_name)
                return orig(klass, name, *a, **kw)
            return classmethod(fp)
        setattr(c, "from_pretrained", make(orig))
    transformers.pipeline = with_pin(transformers.pipeline)


def scenes(data):
    paired = sorted(p.stem for p in (data / "labels").glob("*.json") if (data / "real" / f"{p.stem}_real.jpg").exists())
    synth = json.loads((WORK / "_synth50.json").read_text()) if (WORK / "_synth50.json").exists() else []
    return paired, synth


def make_edit_dir(data, masks, edit, stems):
    sys.path.insert(0, str(TMP))
    import numpy as np
    from PIL import Image
    import v03_edits as V
    kind, fn = V.EDITS[edit]
    d = TMP / "edits" / edit
    (d / "simulated").mkdir(parents=True, exist_ok=True)
    (d / "generated").mkdir(parents=True, exist_ok=True)
    used = []
    for s in stems:
        img = Image.open(data / "images" / f"{s}_sim.png").convert("RGB")
        mask = np.asarray(Image.open(masks / f"{s}_mask.png"))
        out = fn(img, mask)
        if out is None:
            continue
        shutil.copy(data / "images" / f"{s}_sim.png", d / "simulated" / f"{s}_sim.png")
        out.save(d / "generated" / f"{s}.png")
        used.append(s)
    return d, kind, used


def sam_ladder(edits, data, masks, stems):
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    import image_metrics_utils as U
    seg = U.TransformersSamSegmenter()
    # SAM the untouched renders once (identical pair -> one SAM pass per scene), then reuse for every edit
    prime = TMP / "sam_prime"
    for n in ("simulated", "generated"):
        (prime / n).mkdir(parents=True, exist_ok=True)
    for s in stems:
        for n, name in (("simulated", f"{s}_sim.png"), ("generated", f"{s}.png")):
            shutil.copy(data / "images" / f"{s}_sim.png", prime / n / name)
    t = time.perf_counter()
    log(f"SAM prime: partitions of {len(stems)} untouched renders (reused by every edit)")
    U.evaluate_validity(prime / "simulated", prime / "generated", seg, TMP / "sam_prime_out")
    cache = TMP / "sam_prime_out" / "simulated"
    log(f"SAM prime done {time.perf_counter() - t:.0f}s, {len(list(cache.glob('*_labels.npy')))} cached")
    res = {}
    t_all = time.perf_counter()
    for k, e in enumerate(edits):
        if k:
            log(f"SAM ladder: {k}/{len(edits)} edits done, ETA ~{fmt((time.perf_counter() - t_all) / k * (len(edits) - k))}")
        log(f"SAM ladder: edit {k + 1}/{len(edits)} = {e} on {len(stems)} scenes")
        t = time.perf_counter()
        d, kind, used = make_edit_dir(data, masks, e, stems)
        out = TMP / "sam_out" / e
        if cache is not None:  # pre-fill the simulated side so SAM only runs on the edited images
            (out / "simulated").mkdir(parents=True, exist_ok=True)
            for s in used:
                for suf in ("_segments.png", "_cache.json", "_labels.npy"):
                    f = cache / f"{s}_sim{suf}"
                    if not f.exists():
                        f = cache / f"{s}{suf}"
                    if f.exists():
                        shutil.copy(f, out / "simulated" / f.name)
        r = U.evaluate_validity(d / "simulated", d / "generated", seg, out)
        res[e] = {"kind": kind, "n": len(used),
                  "scores": {row["image"]: row["semantic"]["semantic_segmentation_score"] for row in r["images"]},
                  "matched_iou": {row["image"]: row["semantic"]["partition"].get("matched_iou") for row in r["images"]}}
        (WORK / "reports").mkdir(exist_ok=True)
        (WORK / "reports" / f"sam_{e}.json").write_text(json.dumps(res[e], indent=1))
        sc = list(res[e]["scores"].values())
        log(f"SAM {e} ({kind}): n={len(used)} mean={sum(sc) / max(len(sc), 1):.3f} max={max(sc) if sc else None} "
            f"{time.perf_counter() - t:.0f}s")
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(d, ignore_errors=True)
    return res


def tiny_qwen(data, paired):
    patch_pins()
    sys.path.insert(0, str(KIT / "track_a"))
    os.chdir(KIT / "track_a")
    import evaluator_cli as E
    t_all = time.perf_counter()
    for k, e in enumerate(TINY):
        if k:
            log(f"QWEN tiny: {k}/{len(TINY)} done, ETA ~{fmt((time.perf_counter() - t_all) / k * (len(TINY) - k))}")
        log(f"QWEN tiny: perturbation {k + 1}/{len(TINY)} = {e} on {len(paired)} scenes")
        t = time.perf_counter()
        sys.path.insert(0, str(TMP))
        import v03_edits as V
        from PIL import Image
        sub = TMP / "sub_tiny" / e
        for n in ("simulated", "generated", "reference", "labels"):
            (sub / n).mkdir(parents=True, exist_ok=True)
        for p in (data / "real").glob("*_real.jpg"):
            shutil.copy(p, sub / "reference" / p.name)
        for s in paired:
            img = Image.open(data / "images" / f"{s}_sim.png").convert("RGB")
            shutil.copy(data / "images" / f"{s}_sim.png", sub / "simulated" / f"{s}_sim.png")
            shutil.copy(data / "labels" / f"{s}.json", sub / "labels" / f"{s}_label.json")
            V.EDITS[e][1](img, None).save(sub / "generated" / f"{s}.png")
        folders = {n: sub / n for n in ("simulated", "generated", "reference", "labels")}
        fr = E.EvaluatorTrackA.evaluate_failures(folders, "qwen", "cuda")
        (WORK / "reports").mkdir(exist_ok=True)
        (WORK / "reports" / f"qwen_tiny_{e}.json").write_text(json.dumps({"failure_raw": fr}, indent=1, default=str))
        log(f"QWEN tiny {e}: failure {fr.get('failure_rate')} {time.perf_counter() - t:.0f}s")


# expected / max seconds per stage (SAM ~5.5 s per edited image x 110 scenes per edit; Qwen ~33 s/scene)
BUDGET = {"sam_gpu0": (15 * 11 * 60, 4 * 3600), "qwen_tiny": (3 * 35 * 60, 3.5 * 3600),
          "sam_gpu1": (5 * 11 * 60, 1.5 * 3600)}
RUNNING = {}  # label -> {"t0", "last", "n"}


def fmt(sec):
    sec = int(max(sec, 0))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m"


def heartbeat(stop):
    """Every 60 s: one line per running stage (elapsed, expected, lines seen, last line)."""
    while not stop.wait(60):
        for label, st in list(RUNNING.items()):
            el = time.time() - st["t0"]
            exp, mx = BUDGET.get(label, (3600, 7200))
            log(f"alive | {label} | {fmt(el)} of ~{fmt(exp)} (ETA ~{fmt(exp - el)}, limit {fmt(mx)}) | "
                f"lines {st['n']} | last: {st['last'][:120]}")


def run_streamed(label, argv, gpu):
    """Run one stage in a subprocess, stream its output live, kill it if it exceeds its time limit (watchdog)."""
    exp, mx = BUDGET.get(label, (3600, 7200))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", STAGE_LIMIT=str(int(mx)))
    log(f"start {label} on GPU {gpu} (expected ~{fmt(exp)}, limit {fmt(mx)})")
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
    with open(WORK / "stages_done.txt", "a") as f:
        f.write(f"{label} exit {p.returncode} {round(time.time() - st['t0'])}s\n")
    log(f"{label} exit {p.returncode} after {fmt(time.time() - st['t0'])}")
    return p.returncode


def startup_check():
    log(f"STARTUP python {sys.version.split()[0]} pid {os.getpid()}")
    r = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True)
    log(f"STARTUP GPUs: {r.stdout.strip() or r.stderr.strip()}")
    data = find("scene_manifest.json").parent
    masks = find("sample_00000_mask.png").parent
    log(f"STARTUP data {data} | masks {masks} ({len(list(masks.glob('*_mask.png')))})")
    log(f"STARTUP disk free {shutil.disk_usage('/kaggle/working').free / 1e9:.0f} GB")


def driver():
    WORK.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, SELF)
    (TMP / "v03_edits.py").write_text(V03_EDITS_SRC)
    (WORK / "_synth50.json").write_text(json.dumps(SYNTH50))
    startup_check()
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    log("setup: pip install + clone starter kit")
    setup()
    log("setup done")
    codes = {}

    def gpu0():
        codes["sam_gpu0"] = run_streamed("sam_gpu0", ["sam"] + GPU0_EDITS, "0")

    def gpu1():
        codes["qwen_tiny"] = run_streamed("qwen_tiny", ["tiny"], "1")
        codes["sam_gpu1"] = run_streamed("sam_gpu1", ["sam"] + GPU1_EDITS, "1")
    th = [threading.Thread(target=gpu0), threading.Thread(target=gpu1)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    stop.set()
    (WORK / "summary.json").write_text(json.dumps({"exit_codes": codes, "wall_s": round(time.time() - T0, 1)}, indent=1))
    log(f"ALL DONE {codes}")


SYNTH50 = ["sample_00060", "sample_00082", "sample_00097", "sample_00114", "sample_00131", "sample_00148", "sample_00151", "sample_00160", "sample_00174", "sample_00189", "sample_00192", "sample_00199", "sample_00213", "sample_00237", "sample_00239", "sample_00274", "sample_00353", "sample_00372", "sample_00399", "sample_00412", "sample_00426", "sample_00446", "sample_00490", "sample_00496", "sample_00507", "sample_00518", "sample_00548", "sample_00586", "sample_00595", "sample_00614", "sample_00637", "sample_00650", "sample_00664", "sample_00693", "sample_00728", "sample_00749", "sample_00766", "sample_00788", "sample_00800", "sample_00814", "sample_00835", "sample_00847", "sample_00860", "sample_00905", "sample_00908", "sample_00960", "sample_00979", "sample_01024", "sample_01028", "sample_01034"]
V03_EDITS_SRC = '"""V0.3 edit ladder (PLAN V0, V0.3): valid appearance edits vs deliberately invalid structural edits.\n\nValid edits change appearance only (a validity check must NOT flag them). Invalid edits change scene structure using\nthe decoded masks (masks_v1): a validity check SHOULD flag them. Used to calibrate tau_SAM and our own checks.\nAlso the "imperceptible" perturbations used to measure how often the VLM flips by chance.\n\n  python Scripts/v03_edits.py --stems sample_00001 sample_00023 --out <dir>   # local preview\nLibrary use: EDITS (name -> fn(img, mask) -> img or None when not applicable).\n"""\nimport argparse\nimport io\nfrom pathlib import Path\n\nimport numpy as np\nfrom PIL import Image, ImageFilter\n\ntry:\n    import cv2\nexcept ImportError:  # local preview without opencv: inpainting falls back to a blurred fill\n    cv2 = None\n\n# class ids (instance_seg_class_map.json)\nDRIVER, DRIVER_BELT, PHONE_CODRIVER, COLA_CAN, SUITCASE, DRIVER_PHONE, SEAT = 1, 5, 9, 11, 12, 15, 16\n\n\ndef arr(img):\n    return np.asarray(img.convert("RGB"), dtype=np.float32)\n\n\ndef to_img(a):\n    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))\n\n\ndef jpeg(img, q):\n    buf = io.BytesIO()\n    img.save(buf, "JPEG", quality=q)\n    buf.seek(0)\n    return Image.open(buf).convert("RGB")\n\n\ndef noise(img, sigma, seed=0):\n    rng = np.random.default_rng(seed)\n    return to_img(arr(img) + rng.normal(0, sigma, arr(img).shape))\n\n\ndef lsb(img, seed=0):  # +-1 grey level, imperceptible\n    rng = np.random.default_rng(seed)\n    return to_img(arr(img) + rng.integers(-1, 2, arr(img).shape))\n\n\ndef gamma(img, g):\n    return to_img(255 * (arr(img) / 255) ** g)\n\n\ndef warm_look(img):\n    """A plausible \'real camera\' colour look: warmer, more saturated, lifted blacks (not fitted to the real photos)."""\n    a = arr(img) / 255\n    grey = a.mean(-1, keepdims=True)\n    a = grey + 1.8 * (a - grey)                      # saturation x1.8\n    a = a * np.array([1.06, 1.02, 0.92])             # warmer\n    a = 0.05 + 0.95 * a                              # lifted blacks\n    return to_img(255 * np.clip(a, 0, 1))\n\n\ndef dilate(m, r):\n    if cv2 is not None:\n        return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0\n    from scipy.ndimage import binary_dilation\n    return binary_dilation(m, iterations=r)\n\n\ndef inpaint(img, m, r=4):\n    a = np.asarray(img.convert("RGB"))\n    m = dilate(m, r)\n    if cv2 is not None:\n        return Image.fromarray(cv2.inpaint(a, m.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA))\n    blur = np.asarray(img.filter(ImageFilter.GaussianBlur(25)))\n    out = a.copy()\n    out[m] = blur[m]\n    return Image.fromarray(out)\n\n\n# ---------------------------------------------------------------- invalid (structural) edits\ndef erase(cls_ids, min_px=150):\n    def fn(img, mask):\n        m = np.isin(mask, cls_ids)\n        return inpaint(img, m) if m.sum() >= min_px else None\n    return fn\n\n\ndef belt_to_shirt(img, mask, min_px=300):\n    """Paint the driver belt with the colour of the driver\'s body around it: the belt disappears (forbidden)."""\n    belt = mask == DRIVER_BELT\n    if belt.sum() < min_px:\n        return None\n    ring = dilate(belt, 6) & ~dilate(belt, 1) & (mask == DRIVER)\n    if ring.sum() < 50:\n        return None\n    a = arr(img)\n    a[belt] = np.median(a[ring], axis=0)\n    return to_img(a)\n\n\ndef shift_driver(img, mask, dx=8):\n    """Move the driver (with belt and phone) dx pixels right; the hole is inpainted (forbidden: moves a person)."""\n    m = np.isin(mask, [DRIVER, DRIVER_BELT, DRIVER_PHONE])\n    if m.sum() < 2000:\n        return None\n    a = np.asarray(img.convert("RGB"))\n    base = np.asarray(inpaint(img, m, r=2))\n    out = base.copy()\n    ys, xs = np.nonzero(m)\n    xs2 = np.clip(xs + dx, 0, a.shape[1] - 1)\n    out[ys, xs2] = a[ys, xs]\n    return Image.fromarray(out)\n\n\n# name -> (kind, fn(img, mask))\nEDITS = {\n    # valid ladder (appearance only)\n    "bright_0.8": ("valid", lambda im, m: to_img(arr(im) * 0.8)),\n    "bright_0.9": ("valid", lambda im, m: to_img(arr(im) * 0.9)),\n    "bright_1.1": ("valid", lambda im, m: to_img(arr(im) * 1.1)),\n    "bright_1.2": ("valid", lambda im, m: to_img(arr(im) * 1.2)),\n    "gamma_0.8": ("valid", lambda im, m: gamma(im, 0.8)),\n    "gamma_1.25": ("valid", lambda im, m: gamma(im, 1.25)),\n    "warm_look": ("valid", lambda im, m: warm_look(im)),\n    "blur_r1": ("valid", lambda im, m: im.filter(ImageFilter.GaussianBlur(1))),\n    "blur_r2": ("valid", lambda im, m: im.filter(ImageFilter.GaussianBlur(2))),\n    "noise_s2": ("valid", lambda im, m: noise(im, 2)),\n    "noise_s4": ("valid", lambda im, m: noise(im, 4)),\n    "noise_s8": ("valid", lambda im, m: noise(im, 8)),\n    "jpeg_q70": ("valid", lambda im, m: jpeg(im, 70)),\n    # invalid (structure changed)\n    "erase_phone": ("invalid", erase([DRIVER_PHONE, PHONE_CODRIVER])),\n    "erase_can": ("invalid", erase([COLA_CAN])),\n    "erase_suitcase": ("invalid", erase([SUITCASE], min_px=500)),\n    "belt_to_shirt": ("invalid", belt_to_shirt),\n    "shift_driver_8px": ("invalid", shift_driver),\n    # imperceptible perturbations (VLM noise floor; part a)\n    "jpeg_q95": ("tiny", lambda im, m: jpeg(im, 95)),\n    "lsb_pm1": ("tiny", lambda im, m: lsb(im)),\n    "blur_r0.5": ("tiny", lambda im, m: im.filter(ImageFilter.GaussianBlur(0.5))),\n}\n\n\nif __name__ == "__main__":\n    ap = argparse.ArgumentParser()\n    ap.add_argument("--stems", nargs="+", required=True)\n    ap.add_argument("--out", required=True)\n    a = ap.parse_args()\n    root = Path(__file__).resolve().parents[1]\n    data = root / "Raw Dataset Collection" / "V0" / "base"\n    masks = root / "Processed Dataset" / "masks_v1"\n    out = Path(a.out)\n    out.mkdir(parents=True, exist_ok=True)\n    for s in a.stems:\n        img = Image.open(data / "images" / f"{s}_sim.png").convert("RGB")\n        mask = np.asarray(Image.open(masks / f"{s}_mask.png"))\n        tiles = [("sim", img)]\n        for name, (kind, fn) in EDITS.items():\n            if kind == "invalid":\n                r = fn(img, mask)\n                tiles.append((name, r if r is not None else Image.new("RGB", img.size, (60, 0, 0))))\n        W, H = 480, 270\n        sheet = Image.new("RGB", (W * 3, H * 2))\n        for i, (n, t) in enumerate(tiles[:6]):\n            sheet.paste(t.resize((W, H)), ((i % 3) * W, (i // 3) * H))\n        sheet.save(out / f"{s}_invalid_edits.jpg", quality=88)\n        print(s, [n for n, _ in tiles])\n'

if __name__ == "__main__":
    log(f"process start argv={sys.argv[1:]}")
    if len(sys.argv) > 1 and sys.argv[1] in ("sam", "tiny"):
        import faulthandler  # print every thread's stack shortly before the watchdog kill
        faulthandler.dump_traceback_later(max(60, int(os.environ.get("STAGE_LIMIT", "7200")) - 120), exit=False)
        data = find("scene_manifest.json").parent
        if sys.argv[1] == "sam":
            masks = find("sample_00000_mask.png").parent
            paired, synth = scenes(data)
            sam_ladder(sys.argv[2:], data, masks, paired + synth)
        else:
            paired, _ = scenes(data)
            tiny_qwen(data, paired)
    else:
        driver()
