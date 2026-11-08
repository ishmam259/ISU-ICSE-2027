"""IUT_event_horizon Track B system: multi-head ConvNeXt-T classifiers plus InternVL3-2B for three driver questions.

- Classifier (`TrackBNet`): ImageNet ConvNeXt-T backbone, one linear head per feature (the label space in
  `b1_space.json`), input 512x288 RGB. Trained on the 4,000 extended synthetic scenes (renders and their v3e
  sim2real translations) and fine-tuned with the real photos 0-29 (30-59 are evaluation data, never used).
  Since 2026-11-07 three of them (b17, seeds 0-2) with their softmax probabilities averaged: on real 0-29 with scene
  folds (6 x 5 photos held out) the three make 1 error on the classifier's features, one alone 3-4.
- VLM: InternVL3-2B answers driver_gender, driver_phone and driver_emotion from one short prompt on real photos (any
  image that isn't the 960x540 render size) and on garage renders (`garage_gate.json`, a logistic regression on the
  classifiers' pooled features, concatenated); the classifiers answer everything else, and everything on the other
  renders. On the same images Qwen3-VL-4B then answers driver_emotion (2026-11-06) and driver_phone (2026-11-07),
  from its first-token logits; InternVL3-2B's answer is kept for driver_gender.
  On real photos 0-29 (leave-one-driver-out for the classifier) this gives 96.8% feature
  accuracy and 60.0% scene exact match on the 23 scored TRACK_B_FEATURES, against 92.1% / 26.7% for the classifier alone.
- Every answer is restricted to the answer options in the evaluator's prompt (`set_prompt`); features the prompt
  doesn't ask about are not returned.

Weights are not in git: `trackb_b17_512_s{0,1,2}_ft30_fp16.pt`, `b1_space.json` and `garage_gate.json` (see
README.md, "Our system").

Usage:
    python run_iut.py --data-dir ../data --weights trackb_b17_512_s0_ft30_fp16.pt trackb_b17_512_s1_ft30_fp16.pt \
        trackb_b17_512_s2_ft30_fp16.pt --space b1_space.json --garage-gate garage_gate.json --image-kind real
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
# driver_phone on the VLM path from Qwen3-VL-4B too (2026-11-07): YES when logit(YES) - logit(NO) > PHONE_THRESHOLD.
# Real photos 0-29: phones in view score +3.9 to +17.5, phones held low and half hidden about -8 (scenes 02, 24), no
# phone -17.1 to -21.9; -13 sits in the middle of that gap (8.6 logits wide). Same 29/30 as InternVL3-2B's answer (only
# scene 01 wrong, the phone is below the frame) but with a wide margin instead of a fraction of a logit. Garage renders
# 0-29: phones >= +6.5, no phone <= -19.2. Again with this image's transformers 4.57.6 (identical processor output):
# real 02 -7.2, 24 -8.8, no phone <= -17.0; garage renders phones >= +6.2, no phone <= -19.4; real 0-29 476/478 and
# garage renders 478/478 features end to end, peak 12.8 GiB. InternVL3-2B's phone answer on garage render 22 flips with
# the torch build (YES on one, NO on another), the margin problem this replaces.
PHONE_PROMPT = ("Is the driver (the person behind the steering wheel) holding or using a mobile phone? Answer with one "
                "word: YES or NO.")
PHONE_THRESHOLD = -13.0
RENDER_SIZE = (960, 540)  # the dataset's renders; the organisers' real photos are 1920x1080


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


def _json_object(text: str) -> dict:
    try:
        out = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


class IUTSystem(ISUSystem):
    def __init__(self, weights: str | Path | list[str | Path], space: str | Path, device: str = "cuda",
                 use_vlm: bool = True, garage_gate: str | Path | None = None, emotion_vlm: bool = True):
        """`weights`: one classifier state dict, or a list of them (an ensemble: the heads' softmax probabilities are
        averaged, and the garage gate reads the members' pooled features concatenated in list order)."""
        self.device = device
        self.space = json.loads(Path(space).read_text())
        self.nets = []
        for w in weights if isinstance(weights, (list, tuple)) else [weights]:
            net = TrackBNet(self.space)
            net.load_state_dict({k: v.float() for k, v in torch.load(w, map_location="cpu").items()})
            self.nets.append(net.to(device).eval())
        self.gate = json.loads(Path(garage_gate).read_text()) if garage_gate else None  # None: every render is outdoor
        if self.gate is not None and len(self.gate["coef"]) != 768 * len(self.nets):
            raise ValueError(f"garage gate has {len(self.gate['coef'])} weights, "
                             f"the classifier(s) give {768 * len(self.nets)} features")
        self.vocabulary: dict[str, set] | None = None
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
                self.phone_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("YES", "NO")]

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
        probs, feats = None, []
        for net in self.nets:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                outs, f = net(x, with_features=True)
            p = [o.float().softmax(1) for o in outs]
            probs = p if probs is None else [a + b for a, b in zip(probs, p)]
            feats.append(f.float()[0].cpu().numpy())
        garage = False
        if self.gate is not None:
            logit = float(np.concatenate(feats) @ np.asarray(self.gate["coef"])) + self.gate["intercept"]
            garage = 1 / (1 + np.exp(-logit)) >= self.gate["threshold"]
        return {k: self.space[k][int(p.argmax(1))] for k, p in zip(self.space, probs)}, garage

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
    def _qwen_margin(self, image: Image.Image, prompt: str, ids: list[int]) -> float:
        """Qwen3-VL-4B: logit of the first answer word minus the second's, at the first answer token."""
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inputs = self.emo_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                        return_dict=True, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        logits = self.emo_vlm(**inputs, logits_to_keep=1).logits[0, -1].float()
        return float(logits[ids[0]] - logits[ids[1]])

    def _emotion(self, image: Image.Image) -> str:
        return "HAPPY" if self._qwen_margin(image, EMO_PROMPT, self.emo_ids) > 0 else "SERIOUS"

    def _phone(self, image: Image.Image) -> str:
        return "YES" if self._qwen_margin(image, PHONE_PROMPT, self.phone_ids) > PHONE_THRESHOLD else "NO"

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
            for k, ask in (("driver_emotion", self._emotion), ("driver_phone", self._phone)):
                if self.emo_vlm is not None and k in self.vocabulary:
                    try:
                        pred[k] = ask(image)
                    except Exception:  # noqa: BLE001 - e.g. out of memory: keep InternVL3-2B's answer
                        pass
        return {k: v for k, v in pred.items() if k in self.vocabulary and normalize(v) in self.vocabulary[k]}

    def name(self) -> str:
        n = len(self.nets)
        name = (f"IUT_event_horizon: {n}x " if n > 1 else "IUT_event_horizon: ") + "ConvNeXt-T multi-head + " + \
            (VLM_NAME if self.vlm is not None else "no VLM")
        return name + (" + " + EMO_NAME if self.emo_vlm is not None else "")
