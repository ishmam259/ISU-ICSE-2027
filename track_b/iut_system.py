"""IUT_event_horizon Track B system: a multi-head ConvNeXt-T classifier plus InternVL3-2B for three driver questions.

- Classifier (`TrackBNet`): ImageNet ConvNeXt-T backbone, one linear head per feature (the label space in
  `b1_space.json`), input 512x288 RGB. Trained on the 4,000 extended synthetic scenes (renders and their v3e
  sim2real translations) and fine-tuned with the real photos 0-29 (30-59 are evaluation data, never used).
- VLM: InternVL3-2B answers driver_gender, driver_phone and driver_emotion from one short prompt on real photos (any
  image that isn't the 960x540 render size) and on garage renders (`garage_gate.json`, a logistic regression on the
  classifier's pooled features); the classifier answers everything else, and everything on the other renders. On the
  same images Qwen3-VL-4B then answers driver_emotion (2026-11-06).
  On real photos 0-29 (leave-one-driver-out for the classifier) this gives 96.8% feature
  accuracy and 60.0% scene exact match on the 23 scored TRACK_B_FEATURES, against 92.1% / 26.7% for the classifier alone.
- Every answer is restricted to the answer options in the evaluator's prompt (`set_prompt`); features the prompt
  doesn't ask about are not returned.

Weights are not in git: `trackb_b16_ft30_fp16.pt`, `b1_space.json` and `garage_gate.json` (see README.md, "Our system").

Usage:
    python run_iut.py --data-dir ../data --weights trackb_b16_ft30_fp16.pt --space b1_space.json         --garage-gate garage_gate.json --image-kind real
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from evaluator_cli import ISUSystem
from track_b_evaluator import normalize

INPUT_SIZE = (512, 288)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VLM_NAME = "OpenGVLab/InternVL3-2B-hf"
VLM_REVISION = "cb57a075cb75a2e6d1b668b128d48bb00ae321d2"  # the snapshot all results here were measured with
VLM_PROMPT = (
    "Look at the driver of this car (the person behind the steering wheel). Answer as strict JSON only: {"
    '"driver_gender": "MALE" or "FEMALE", '
    '"driver_phone": "YES" if the driver is holding or using a phone, else "NO", '
    '"driver_emotion": "HAPPY" if the driver is smiling, else "SERIOUS"}'
)
VLM_FEATURES = ("driver_gender", "driver_phone", "driver_emotion")
# driver_emotion on the VLM path comes from Qwen3-VL-4B (2026-11-06, session 49, real photos 0-29: 29/30 vs 26/30 for
# InternVL3-2B's answer; garage renders 30/30 both): HAPPY when logit(HAPPY) - logit(SERIOUS) > 0 at the first answer
# token. 2B + 4B peak at 12.7 GB on the GPU.
EMO_NAME = "Qwen/Qwen3-VL-4B-Instruct"
EMO_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
EMO_PROMPT = ("Is the driver (the person behind the steering wheel) smiling? Answer with one word: HAPPY if smiling, "
              "SERIOUS if not.")
RENDER_SIZE = (960, 540)  # the dataset's renders; the organisers' real photos are 1920x1080
# driver_safety_belt on the VLM path comes from belt-only ConvNeXt-Ts on a fixed driver-torso crop (2026-11-07, session 55):
# real photos 0-29 leave-one-driver-out 28/30 (seeds 28, 27, 28; mean of 3 seeds 28/30) vs 26/30 for the classifier;
# renders 0-29 and 510 held-out renders all right. Answer: YES when the mean logit of the seeds > 0.
BELT_TORSO = (0.40, 0.15, 1.0, 1.0)  # x0, y0, x1, y1 as fractions of the image
BELT_SIZE = (448, 352)


class TrackBNet(nn.Module):
    def __init__(self, space: dict[str, list[str]]):
        super().__init__()
        self.features = torchvision.models.convnext_tiny().features
        self.norm = nn.LayerNorm(768)
        self.heads = nn.ModuleList([nn.Linear(768, len(v)) for v in space.values()])

    def forward(self, x, with_features=False):
        f = self.norm(self.features(x).mean((2, 3)))  # backbone once, shared by every head
        outs = [h(f) for h in self.heads]
        return (outs, f) if with_features else outs


def _belt_net() -> nn.Module:
    m = torchvision.models.convnext_tiny()
    m.classifier[2] = nn.Linear(768, 1)
    return m


def _json_object(text: str) -> dict:
    try:
        out = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


class IUTSystem(ISUSystem):
    def __init__(self, weights: str | Path, space: str | Path, device: str = "cuda", use_vlm: bool = True,
                 garage_gate: str | Path | None = None, emotion_vlm: bool = True,
                 belt_weights: list[str | Path] | tuple = ()):
        self.device = device
        self.space = json.loads(Path(space).read_text())
        self.net = TrackBNet(self.space)
        state = torch.load(weights, map_location="cpu")
        self.net.load_state_dict({k: v.float() for k, v in state.items()})
        self.net.to(device).eval()
        self.gate = json.loads(Path(garage_gate).read_text()) if garage_gate else None  # None: every render is outdoor
        self.vocabulary: dict[str, set] | None = None
        self.belt_nets = []
        for path in belt_weights:
            m = _belt_net()
            m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
            self.belt_nets.append(m.to(device).eval())
        self.vlm = self.processor = self.emo_vlm = self.emo_processor = None
        if use_vlm:
            self.processor = AutoProcessor.from_pretrained(VLM_NAME, revision=VLM_REVISION)
            self.vlm = AutoModelForImageTextToText.from_pretrained(VLM_NAME, revision=VLM_REVISION, torch_dtype=torch.bfloat16,
                                                                    device_map=device).eval()
            if emotion_vlm:
                self.emo_processor = AutoProcessor.from_pretrained(EMO_NAME, revision=EMO_REVISION)
                self.emo_vlm = AutoModelForImageTextToText.from_pretrained(EMO_NAME, revision=EMO_REVISION,
                                                                           torch_dtype=torch.bfloat16, device_map=device).eval()
                tok = self.emo_processor.tokenizer
                self.emo_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("HAPPY", "SERIOUS")]

    def set_prompt(self, prompt: str) -> None:
        """The evaluator's prompt ends with the answer options as JSON: keep them to restrict our answers."""
        schema = prompt[prompt.index("Questions and answer_options:") + len("Questions and answer_options:"):]
        self.vocabulary = {k: {normalize(v) for v in vals} for k, vals in json.loads(schema).items()}

    @torch.inference_mode()
    def _classify(self, image: Image.Image) -> tuple[dict[str, str], bool]:
        """The classifier's answers, and whether the scene looks like a garage (the gate's probability >= threshold)."""
        rgb = np.asarray(image.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BILINEAR))
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float() / 255
        x = ((x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)).clamp(-3, 3)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            outs, f = self.net(x, with_features=True)
        garage = False
        if self.gate is not None:
            logit = float(f.float()[0].cpu().numpy() @ np.asarray(self.gate["coef"])) + self.gate["intercept"]
            garage = 1 / (1 + np.exp(-logit)) >= self.gate["threshold"]
        return {k: self.space[k][int(o.argmax(1))] for k, o in zip(self.space, outs)}, garage

    @torch.inference_mode()
    def _belt(self, image: Image.Image) -> str:
        w, h = image.size
        box = (int(BELT_TORSO[0] * w), int(BELT_TORSO[1] * h), int(BELT_TORSO[2] * w), int(BELT_TORSO[3] * h))
        rgb = np.asarray(image.convert("RGB").crop(box).resize(BELT_SIZE, Image.Resampling.BILINEAR))
        x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(self.device).float() / 255
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            logit = sum(float(m(x).float()) for m in self.belt_nets) / len(self.belt_nets)
        return "YES" if logit > 0 else "NO"

    @torch.inference_mode()
    def _ask_vlm(self, image: Image.Image) -> dict[str, str]:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": VLM_PROMPT}]}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        out = self.vlm.generate(**inputs, max_new_tokens=64, do_sample=False)
        answer = _json_object(self.processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        return {k: str(answer[k]) for k in VLM_FEATURES if k in answer}

    @torch.inference_mode()
    def _emotion(self, image: Image.Image) -> str:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": EMO_PROMPT}]}]
        inputs = self.emo_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                        return_dict=True, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        logits = self.emo_vlm(**inputs, logits_to_keep=1).logits[0, -1].float()
        return "HAPPY" if float(logits[self.emo_ids[0]] - logits[self.emo_ids[1]]) > 0 else "SERIOUS"

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if self.vocabulary is None:
            raise RuntimeError("Prompt not set. Call set_prompt() first.")
        pred, garage = self._classify(image)
        # The VLM helps on the garage scenes and hurts on the others (2026-10-31, driver_phone / driver_emotion right):
        # garage renders 0-29 VLM 29/30, 30/30 vs classifier 16/30, 26/30; real photos 0-29 VLM 29/30, 26/30; renders
        # 60-1029 (1,000 with 0-29) VLM 98.2%, 84.4% vs classifier 100%, 100%.
        if self.vlm is not None and (image.size != RENDER_SIZE or garage):
            for k, v in self._ask_vlm(image).items():
                if normalize(v) in self.vocabulary.get(k, ()):  # an answer outside the options keeps the classifier's
                    pred[k] = v
            if self.emo_vlm is not None and "driver_emotion" in self.vocabulary:
                try:
                    pred["driver_emotion"] = self._emotion(image)
                except Exception:  # noqa: BLE001 - e.g. out of memory: keep InternVL3-2B's answer
                    pass
            if self.belt_nets and "driver_safety_belt" in self.vocabulary:
                try:
                    pred["driver_safety_belt"] = self._belt(image)
                except Exception:  # noqa: BLE001 - keep the classifier's answer
                    pass
        return {k: v for k, v in pred.items() if k in self.vocabulary and normalize(v) in self.vocabulary[k]}

    def name(self) -> str:
        name = "IUT_event_horizon: ConvNeXt-T multi-head + " + (VLM_NAME if self.vlm is not None else "no VLM")
        name += " + " + EMO_NAME if self.emo_vlm is not None else ""
        return name + (f" + belt-crop ConvNeXt-T x{len(self.belt_nets)}" if self.belt_nets else "")
