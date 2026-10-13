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

TRANSLATORS = {
    "identity": lambda: IdentityTranslator(),
    "camera_v1": lambda: CameraMatchTranslator.from_params(CAMERA_V1),
    "camera_v2": lambda: CameraMatchTranslator.from_params(CAMERA_V1),  # = camera_v1 ("full"), chosen from V0.4b
    "camera_safe": lambda: CameraMatchTranslator(dict(json.loads(CAMERA_V1.read_text()), **SAFE)),
}
