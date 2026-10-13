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


CAMERA_V1 = ROOT / "Processed Dataset" / "camera_v1" / "params.json"
# camera_safe (PLAN V1 §0): no blur, noise, JPEG or hot pixels -> lowest SAM of the V0.4b variants (0.201, R_win 11/16)
SAFE = {"blur": 0, "noise": 0, "jpeg_quality": 100, "hot_pixels": 0}

class TargetedTranslator(Translator):
    """V1.0: targeted appearance edits (Scripts/targeted.py) on the render, then camera_v2, with per-scene fallback."""

    def __init__(self, edits):
        import targeted
        self.edits = edits
        self.fn = targeted.make_translator(CameraMatchTranslator.from_params(CAMERA_V1), edits)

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

TRANSLATORS = {
    "identity": lambda: IdentityTranslator(),
    "camera_v1": lambda: CameraMatchTranslator.from_params(CAMERA_V1),
    "camera_v2": lambda: CameraMatchTranslator.from_params(CAMERA_V1),  # = camera_v1 ("full"), chosen from V0.4b
    "camera_safe": lambda: CameraMatchTranslator(dict(json.loads(CAMERA_V1.read_text()), **SAFE)),
}
TRANSLATORS.update({k: (lambda e=e: TargetedTranslator(e)) for k, e in V10.items()})
TRANSLATORS.update({k: (lambda p=p, c=c: RelightTranslator(p, c)) for k, (p, c) in V11.items()})
