"""Our Track A translators in the starter kit's `Translator` interface: translate(image, auxiliary_data) -> image.

The kit's evaluator_cli.Translator is an ABC with one abstract method; we subclass it when the kit is importable and
fall back to an identical local ABC otherwise (evaluator_cli imports torch/transformers, which generation does not need).

  from translator import CameraMatchTranslator
  t = CameraMatchTranslator.from_params("Processed Dataset/camera_v1/params.json")
  out = t.translate(Image.open(".../sample_00001_sim.png"), {"stem": "sample_00001"})
"""
import json
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
from camera_model import CameraModel  # noqa: E402

try:  # the kit's own base class, when its heavy imports are available
    sys.path.insert(0, str(ROOT / "Competition Info & Starter Files" / "Starterkit-ICSE-2027" / "track_a"))
    from evaluator_cli import Translator  # type: ignore
except Exception:  # same contract as the kit's Translator
    class Translator(ABC):
        @abstractmethod
        def translate(self, image: Image.Image, auxiliary_data: Optional[dict] = None) -> Image.Image:
            """Transform an image while preserving semantic structure."""


class IdentityTranslator(Translator):
    """V0.0: returns the render unchanged."""

    def translate(self, image, auxiliary_data=None):
        return image.convert("RGB")


class CameraMatchTranslator(Translator):
    """V0.4: appearance-only camera model (Scripts/camera_model.py). Seeded per scene for reproducibility:
    the seed is the scene number taken from auxiliary_data["stem"] (e.g. sample_00042 -> 42), else 0."""

    def __init__(self, params):
        self.model = CameraModel(params)

    @classmethod
    def from_params(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def translate(self, image, auxiliary_data=None):
        stem = (auxiliary_data or {}).get("stem", "")
        seed = int(stem[-5:]) if stem[-5:].isdigit() else 0
        return self.model.translate(image, seed=seed)


CAMERA_V1 = ROOT / "Processed Dataset" / "camera_v1" / "params.json"  # refit on real photos 00000-00029 (2026-10-24)
# the earlier fit on splits_v1 half A (14 of its scenes are now withheld): reproduces every result before 2026-10-24
CAMERA_V1_HALFA = ROOT / "Processed Dataset" / "camera_v1" / "params_halfA_2026-10-12.json"
# camera_safe (PLAN V1 §0): no blur, noise, JPEG or hot pixels -> lowest SAM of the V0.4b variants (0.201, R_win 11/16)
SAFE = {"blur": 0, "noise": 0, "jpeg_quality": 100, "hot_pixels": 0}

class TargetedTranslator(Translator):
    """V1.0: targeted appearance edits (Scripts/targeted.py) on the render, then camera_v2, with per-scene fallback."""

    def __init__(self, edits, belt_min=0.9):
        import targeted
        self.edits = edits
        self.fn = targeted.make_translator(CameraMatchTranslator.from_params(CAMERA_V1), edits, belt_min=belt_min)

    def translate(self, image, auxiliary_data=None):
        return self.fn(image, auxiliary_data)


# V1.0 strength grid (chosen at T0 on validity + realism only, never on Qwen; PLAN V1 §4.3.2a)
V10 = {f"v10_{fam}_{s}": {fam: float(s)} for fam in ("shade", "glare", "fabric") for s in ("0.2", "0.4")}

class RelightTranslator(Translator):
    """V1.1: depth-based relighting at constant mean exposure (Scripts/relight.py), then camera_v2 (or a low-light
    camera), guards + fallback vs camera_v2 (targeted.make_translator)."""

    def __init__(self, params, camera_override=None):
        import relight
        import targeted
        targeted.FAMILIES["relight"] = lambda a, m, d, s, seed: relight.relight(a, m, d, **s)
        ref = CameraMatchTranslator.from_params(CAMERA_V1)
        cam = CameraMatchTranslator(dict(json.loads(CAMERA_V1.read_text()), **camera_override)) if camera_override else ref
        self.fn = targeted.make_translator(cam, {"relight": params}, ref_camera=ref)

    def translate(self, image, auxiliary_data=None):
        return self.fn(image, auxiliary_data)


# V1.1 grid (chosen at T0 on validity + realism only, never on Qwen). Low light: the camera exposes 25% darker
# (gain capped by max_gain) with doubled sensor noise; the relight underneath is the soft left-window setting.
V11 = {
    "v11_left_soft": ({"side": -1, "s": 0.3, "hard": 14, "temp": 0.5}, None),
    "v11_right_soft": ({"side": 1, "s": 0.3, "hard": 14, "temp": 0.5}, None),
    "v11_left_hard": ({"side": -1, "s": 0.5, "hard": 4, "temp": 1.0}, None),
    "v11_right_cool": ({"side": 1, "s": 0.5, "hard": 8, "temp": -1.0}, None),
    "v11_right_cool_0.35": ({"side": 1, "s": 0.35, "hard": 8, "temp": -1.0}, None),
}
_target = json.loads(CAMERA_V1.read_text())["target_mean"] if CAMERA_V1.exists() else None
V11["v11_lowlight"] = ({"side": -1, "s": 0.3, "hard": 14, "temp": 0.0},
                       {"target_mean": 0.75 * _target, "noise": 4.0} if _target else None)

class DiversityTranslator(Translator):
    """V1.2: the kept V1.0 + V1.1 settings with seeded per-scene variation of strength lam (PLAN V1 §4, V1.2).
    Each scene draws its own strengths, relight temperature and camera exposure target, within the half-A photos'
    spread (photo means 88-98 -> exposure target +-5 x lam); lam = 0 is the fixed combination. Guards + fallback vs
    camera_v2 as in V1.0/V1.1."""

    def __init__(self, base, lam):
        import numpy as np
        import relight
        import targeted
        targeted.FAMILIES["relight"] = lambda a, m, d, s, seed: relight.relight(a, m, d, **s)
        params = json.loads(CAMERA_V1.read_text())
        ref = CameraMatchTranslator(params)

        def draw(seed):
            return np.random.default_rng(10_000 + seed)                # same draw for edits and camera

        def edits(seed):
            u = draw(seed).uniform(-1, 1, 4)
            e = {k: v * (1 + 0.5 * lam * u[0 if k == "shade" else 1]) for k, v in base.items() if k != "relight"}
            if "relight" in base:
                r = dict(base["relight"])
                r["s"] *= 1 + 0.5 * lam * u[2]
                r["temp"] += lam * u[3]
                e["relight"] = r
            return e

        def camera(seed):
            u = draw(seed).uniform(-1, 1, 5)[4]
            return CameraMatchTranslator(dict(params, target_mean=params["target_mean"] + 5 * lam * u))

        self.fn = targeted.make_translator(camera if lam else ref, edits if lam else edits(0), ref_camera=ref)

    def translate(self, image, auxiliary_data=None):
        return self.fn(image, auxiliary_data)


def _gen_dir(name="v3c"):
    """Ishmam's generated images (<stem>.png) for generator `name` (v3c, v3cA_div, v3d_div, v3d_noise50, v3e_div, v3e_noise50; from 2026-10-24
    v3e_t015, v3e_t035 on scenes 0-29 only): env ISU_<NAME>, the repo's shared/<name>_seed0_<n>/, or an attached Kaggle
    dataset isu-<name>-seed0-<n> (lower case, '_' -> '-'), n = 30 for the 0-29 sets, else 60."""
    import os
    env = os.environ.get("ISU_" + name.upper())
    if env:
        return Path(env)
    n = 30 if name in SEED0_30 else 60
    local = ROOT.parent / "shared" / f"{name}_seed0_{n}"
    if local.exists():
        return local
    slug = f"isu-{name.lower().replace('_', '-')}-seed0-{n}"
    hits = [h for h in Path("/kaggle/input").rglob("sample_00000.png") if slug in str(h).lower()]         if Path("/kaggle/input").exists() else []        # other attached outputs hold sample_00000.png too
    if not hits:
        raise FileNotFoundError(f"{name} images not attached (dataset {slug}, or set ISU_{name.upper()})")
    return hits[0].parent


SEED0_30 = ("v3e_t015", "v3e_t035", "v3e_t015_e110", "v3e_t015_e110_v4", "f1cand_seed1")  # Ishmam's 0-29 refit sets (teacher 0.15 / 0.35; e110 = 0.15 + E1.10 shirts, 2026-10-25; _v4 and f1cand_seed1 = built on the scene_v4 renders, 2026-10-30)


class V3cTranslator(Translator):
    """Ishmam's Pipeline 2 student outputs, read from its generated images (not re-run here). name: v3c (TEAM_UPDATE
    task 3), v3cA_div, v3d_div (2026-10-14 tasks)."""

    def __init__(self, name="v3c"):
        self.dir = _gen_dir(name)

    def translate(self, image, auxiliary_data=None):
        return Image.open(self.dir / f"{auxiliary_data['stem']}.png").convert("RGB")


class StackTranslator(Translator):
    """TEAM_UPDATE task 4: V1.0/V1.1 edits applied on top of v3c's output (no camera after: v3c already has one).
    Guards (mask check, visibility floor, belt guard) are measured against v3c itself; failing scenes fall back to v3c."""

    def __init__(self, edits):
        import relight
        import targeted
        targeted.FAMILIES["relight"] = lambda a, m, d, s, seed: relight.relight(a, m, d, **s)
        self.base, self.edits, self.t = V3cTranslator(), edits, targeted

    def translate(self, image, auxiliary_data=None):
        stem = auxiliary_data["stem"]
        ref = self.base.translate(image, auxiliary_data)
        try:
            out, mask = self.t.apply(ref, stem, self.edits, int(stem[-5:]))
        except FileNotFoundError:
            self.t.TargetedState.fallbacks.append((stem, "no mask/depth"))
            return ref
        ok, why = self.t.guard(ref, out, mask)
        if not ok:
            self.t.TargetedState.fallbacks.append((stem, why))
            return ref
        return out


V3C_STACK = {"v3c_shade_0.4": {"shade": 0.4}, "v3c_glare_0.2": {"glare": 0.2}, "v3c_fabric_0.2": {"fabric": 0.2},
             "v3c_fabric_0.4": {"fabric": 0.4}, "v3c_fabric_0.6": {"fabric": 0.6},
             "v3c_relight_cool_0.35": {"relight": {"side": 1, "s": 0.35, "hard": 8, "temp": -1.0}}}


# V1.2 base = the kept V1.0 + V1.1 settings. PLACEHOLDER until E1.0 / E1.1 T1 are decided (§4.3): replace with the
# settings that pass, then run the lam sweep at T0 (Kernels/_tier0_cpu/build.py --clip).
V12_BASE = {"shade": 0.4, "fabric": 0.2, "relight": {"side": 1, "s": 0.35, "hard": 8, "temp": -1.0}}
V12 = {f"v12_lam_{lam}": lam for lam in (0, 0.25, 0.5, 1)}

TRANSLATORS = {
    "identity": lambda: IdentityTranslator(),
    "camera_v1": lambda: CameraMatchTranslator.from_params(CAMERA_V1),
    "camera_v2": lambda: CameraMatchTranslator.from_params(CAMERA_V1),  # = camera_v1 ("full"), chosen from V0.4b
    "camera_safe": lambda: CameraMatchTranslator(dict(json.loads(CAMERA_V1.read_text()), **SAFE)),
    "camera_v2_halfA": lambda: CameraMatchTranslator.from_params(CAMERA_V1_HALFA),  # regression test, old results
}
TRANSLATORS.update({k: (lambda e=e: TargetedTranslator(e)) for k, e in V10.items()})
# Clothing colour (Lev 2026-10-03). Belt floor: 0.9 = PLAN V1 guard; 0.6 = belt still clearly visible (decision pending)
# PARKED 2026-10-13 (E1.0-shirt-T0 invalid: colour-based shirt mask hits skin/face). Needs a real clothing mask.
TRANSLATORS.update({f"v10_shirt_{s}_belt{b}": (lambda s=s, b=b: TargetedTranslator({"shirt": s}, belt_min=b))
                    for s in (0.5, 0.8) for b in (0.9, 0.6)})
TRANSLATORS.update({k: (lambda p=p, c=c: RelightTranslator(p, c)) for k, (p, c) in V11.items()})
TRANSLATORS.update({k: (lambda lam=lam: DiversityTranslator(V12_BASE, lam)) for k, lam in V12.items()})
TRANSLATORS.update({n: (lambda n=n: V3cTranslator(n)) for n in ("v3c", "v3cA_div", "v3d_div", "v3d_noise50", "v3e_div", "v3e_noise50") + SEED0_30})
TRANSLATORS.update({k: (lambda e=e: StackTranslator(e)) for k, e in V3C_STACK.items()})
