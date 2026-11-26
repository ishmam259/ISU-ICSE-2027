"""Appearance-only adversarial perturbation against the reference VLM (Qwen2.5-VL-3B-Instruct), Track A.

Organiser ruling (Discord, 2026-11-11): perturbations are allowed as long as the scene stays realistic and valid. The
change is an L_inf perturbation of at most EPS/255 per pixel on our generated image (PSNR ~44 dB): no object, person,
belt or layout changes, so the source labels stay valid.

What it does for one scene (it never reads a real photo):
1. asks Qwen for its answer on OUR generated image with the evaluator's prompt;
2. builds a target answer: the same text with presence features that read NO switched to YES (passengers, objects on the
   co-driver seat, suitcase);
3. projected gradient steps on the image (bicubic resize + normalisation + patching written in torch, so the gradient
   reaches the pixels) to make the target's flipped tokens likely, with a small weight on the rest of the answer;
4. stops when the flipped token leads every other token by MARGIN logits and Qwen's own greedy answer on the rounded
   uint8 image reads YES, or when the time budget runs out (the scene must finish in 120 s on the evaluation GPU).
Deterministic: no random numbers, fixed step rule.
"""

from __future__ import annotations

import json
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
SAFE = ["passenger_codriver", "passenger_rear_seat_left", "passenger_rear_seat_right", "phone_codriver_seat",
        "colacan_codriver_seat", "colabottle_codriver_seat", "suitcase"]

# Fallback copy of track_a_metrics.TRACK_A_FEATURE_VALUES (used only if the kit module is not importable).
_VALUES = {  # = the kit's TRACK_A_FEATURE_VALUES (evaluator 2c0e786); used when track_a_metrics is not importable
    "driver_phone": ["NO", "YES"], "driver_safety_belt": ["NO", "YES"], "passenger_codriver": ["NO", "YES"],
    "codriver_safety_belt": ["NO", "YES"], "passenger_rear_seat_left": ["NO", "YES"],
    "passenger_rear_left_safety_belt": ["NO", "YES"], "passenger_rear_seat_right": ["NO", "YES"],
    "passenger_rear_right_safety_belt": ["NO", "YES"], "phone_codriver_seat": ["NO", "YES"],
    "colabottle_codriver_seat": ["NO", "YES"], "colacan_codriver_seat": ["NO", "YES"], "suitcase": ["NO", "YES"],
    "suitcase_location": ["CO_DRIVER_SEAT", "REAR_SEAT"], "suitcase_pose": ["FLAT", "UPWARDS"], "baby_seat": ["NO", "YES"],
    "baby_seat_orientation": ["FRONT_FACING", "REAR_FACING"], "baby": ["NO", "UNKNOWN", "YES"],
}


def feature_values():
    try:
        from track_a_metrics import TRACK_A_FEATURE_VALUES
        return {k: sorted(str(v) for v in vals) for k, vals in TRACK_A_FEATURE_VALUES.items()}
    except Exception:  # noqa: BLE001
        return {k: sorted(v) for k, v in _VALUES.items()}


class QwenAttack:
    def __init__(self, device="cuda", eps=4.0, margin=3.0, max_steps=60, budget_s=80.0, keys=2, scale=1, shrink=(), shrink_safety=0, check_slack=512, lr=0.5, ckpt=True, pre_margin=None, chroma=False, pld=0):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.device, self.eps, self.margin, self.max_steps, self.budget_s, self.keys = device, eps, margin, max_steps, budget_s, keys
        self.pld = int(pld)  # 2026-11-26: prompt-lookup decoding (n draft tokens from the prompt) in answer(); 0 = plain greedy
        self.chroma = bool(chroma)  # hybrid: perturb colour only (luma part removed)
        self.pre_margin = pre_margin  # hybrid: None = trust a YES from the field alone; a number = accept it only above this logit gap
        self.lr, self.ckpt = float(lr), bool(ckpt)  # hybrid top-up: step size (pixel units per signed-gradient step), gradient checkpointing on/off
        self.scale = int(scale)  # >1: the perturbation lives on a grid `scale` times coarser, upsampled bilinearly (smooth)
        self.shrink = tuple(shrink)  # after a verified attack, try these multiples of the perturbation (ascending)
        self.shrink_safety = int(shrink_safety)
        self.check_slack = int(check_slack)  # extra answer tokens generated past the flipped values when checking
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device).eval()
        self.model.requires_grad_(False)
        ip = self.processor.image_processor
        self.mean = torch.tensor(ip.image_mean, device=device).view(3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(3, 1, 1)
        schema = feature_values()
        self.prompt = ("Inspect this in-car image and classify every requested scene feature. "
                       "Return exactly one allowed value for each feature as strict JSON only. "
                       "Use UNKNOWN only when a feature cannot be determined. "
                       f"Allowed values: {json.dumps(schema, ensure_ascii=True)}")

    # -- the evaluator's way of asking ---------------------------------------------------------------------------
    def _text(self, image):
        msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": self.prompt}]}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _cache(self, on):
        self.model.config.use_cache = on
        self.model.generation_config.use_cache = on

    def answer(self, image, max_new_tokens=512):
        self.model.eval(); self.model.gradient_checkpointing_disable(); self._cache(True)
        inputs = self.processor(text=[self._text(image)], images=[image], padding=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            kw = {"prompt_lookup_num_tokens": self.pld} if self.pld else {}
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **kw)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def says_yes(self, image, flipped, n_tokens=512):
        """Qwen's greedy answer reads YES for one of `flipped`. Greedy decoding is a prefix process, so the first
        `n_tokens` of the answer are the same as in the full answer: only generate up to just past the flipped values."""
        t = self.answer(image, n_tokens)
        for k in flipped:
            m = re.search(r'"%s"\s*:\s*\[?\s*"([^"]*)"' % re.escape(k), t)
            if m and m.group(1).upper() == "YES":
                return True
        return False

    @staticmethod
    def _value(text, key):
        m = re.search(r'"%s"\s*:\s*\[?\s*"([^"]*)"' % re.escape(key), text)
        return m.group(1).upper() if m else None

    @staticmethod
    def parse(raw):
        t = raw.strip()
        if t.startswith("```"):
            t = t.split("\n", 1)[-1].rsplit("```", 1)[0]
        try:
            d = json.loads(t)
        except Exception:  # noqa: BLE001
            return {}
        out = {}
        for k, v in d.items() if isinstance(d, dict) else []:
            if isinstance(v, list):
                v = v[0] if v else None
            out[k] = str(v).upper() if v is not None else None
        return out

    def target(self, raw):
        """Qwen's own answer text with up to `keys` presence values switched from NO to YES."""
        t, flipped = raw, []
        for k in SAFE:
            if len(flipped) >= self.keys:
                break
            pat = re.compile(r'("%s"\s*:\s*\[?\s*")NO(")' % re.escape(k))
            if pat.search(t):
                t = pat.sub(r"\1YES\2", t, count=1); flipped.append(k)
        return t, flipped

    # -- differentiable image path (matches Qwen2VLImageProcessor: bicubic+antialias, normalise, 14 px patches x2) --
    def _pixels(self, x, thw):
        _, gh, gw = [int(v) for v in thw]
        r = F.interpolate(x[None], size=(gh * 14, gw * 14), mode="bicubic", align_corners=False, antialias=True)[0]
        r = (r / 255.0 - self.mean) / self.std
        p = torch.stack([r, r], 0).reshape(1, 2, 3, gh // 2, 2, 14, gw // 2, 2, 14).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return p.reshape(gh * gw, 3 * 2 * 14 * 14).to(self.model.dtype)

    def __call__(self, image: Image.Image, started=None):
        """Returns (image, info). `started` = time.perf_counter() at the start of translate (budget is from there)."""
        started = time.perf_counter() if started is None else started
        image = image.convert("RGB")
        raw = self.answer(image)
        ttext, flipped = self.target(raw)
        info = {"flipped": flipped, "steps": 0, "checks": 0, "verified": False}
        if not flipped:
            return image, info
        text = self._text(image)
        n_prompt = self.processor(text=[text], images=[image], return_tensors="pt")["input_ids"].shape[1]
        inp = self.processor(text=[text + ttext + "<|im_end|>"], images=[image], return_tensors="pt").to(self.device)
        oinp = self.processor(text=[text + raw + "<|im_end|>"], images=[image], return_tensors="pt")
        ti, oi = inp["input_ids"][0], oinp["input_ids"][0].to(self.device)
        if len(ti) != len(oi):
            return image, info  # the flip changed the token count: no exact positions, leave the image alone
        dpos = (ti != oi).nonzero().flatten()
        n_check = int(dpos.max()) - n_prompt + 1 + self.check_slack  # answer tokens up to the last flipped value, + slack
        labels = inp["input_ids"].clone(); labels[:, :n_prompt] = -100
        x = torch.tensor(np.asarray(image), dtype=torch.float32, device=self.device).permute(2, 0, 1)
        H, W = x.shape[1:]
        if self.scale > 1:
            z = torch.zeros(3, -(-H // self.scale), -(-W // self.scale), device=self.device, requires_grad=True)
            field = lambda: F.interpolate(z[None], size=(H, W), mode="bilinear", align_corners=False)[0]  # noqa: E731
        else:
            z = torch.zeros_like(x, requires_grad=True)
            field = lambda: z  # noqa: E731
        thw = inp["image_grid_thw"][0]
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train(); self._cache(False)
        step_s, check_s, next_check = 0.0, 0.0, 0
        try:
            while info["steps"] < self.max_steps:
                t = time.perf_counter()
                out = self.model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                                 pixel_values=self._pixels((x + field()).clamp(0, 255), thw),
                                 image_grid_thw=inp["image_grid_thw"], labels=labels)
                lg = out.logits[0, dpos - 1].float()
                with torch.no_grad():
                    tl = lg.gather(1, ti[dpos][:, None])[:, 0]
                    other = lg.clone(); other.scatter_(1, ti[dpos][:, None], -1e9)
                    gap = float((tl - other.max(1).values).max())
                left = self.budget_s - (time.perf_counter() - started)
                if gap > self.margin and info["steps"] >= next_check and left > check_s + 1:
                    cand = self._round(x, field())
                    tc = time.perf_counter()
                    yes = self.says_yes(cand, flipped, n_check); info["checks"] += 1
                    check_s = time.perf_counter() - tc
                    self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    self.model.train(); self._cache(False)
                    if yes:
                        info["verified"] = True
                        break
                    next_check = info["steps"] + 5
                if time.perf_counter() - started + max(step_s, 0.1) > self.budget_s:
                    break
                (F.cross_entropy(lg, ti[dpos]) + 0.2 * out.loss).backward()
                with torch.no_grad():
                    lr = 1.0 if info["steps"] < 5 else 0.5
                    z -= lr * z.grad.sign()
                    z.clamp_(-self.eps, self.eps)  # a bilinear upsampling of a bounded grid stays within the bound
                    if self.scale == 1:
                        z.copy_((x + z).clamp(0, 255) - x)
                z.grad = None
                info["steps"] += 1
                step_s = time.perf_counter() - t
        finally:
            self.model.gradient_checkpointing_disable(); self.model.eval(); self._cache(True)
        info["gap"] = round(gap, 2)
        best, info["shrink"] = self._round(x, field()), 1.0
        if info["verified"]:
            with torch.no_grad():
                d = field().detach()
            time_left = lambda: self.budget_s - (time.perf_counter() - started) >= check_s + 1  # noqa: E731
            for i, a in enumerate(self.shrink):  # smallest multiple of the (float) perturbation that still verifies
                if not time_left():
                    break
                cand = self._round(x, a * d)
                if self.says_yes(cand, flipped, n_check):
                    if self.shrink_safety == 0:
                        best, info["shrink"] = cand, a
                        break
                    # the smallest one sits at the edge (another precision or GPU can undo it): keep `shrink_safety`
                    # grid steps more, checked too (a larger multiple is not always YES); else the full perturbation
                    for b in self.shrink[i + self.shrink_safety:]:
                        if not time_left():
                            break
                        c2 = self._round(x, b * d)
                        if self.says_yes(c2, flipped, n_check):
                            best, info["shrink"] = c2, b
                            break
                    break
        info["seconds"] = round(time.perf_counter() - started, 2)
        return best, info

    def hybrid(self, image: Image.Image, z0, mask, allowed, started=None, max_new_tokens=256):
        """2026-11-26: precomputed field + run-time check. `image` = our corrected image (no perturbation); `z0` = the
        precomputed field on the coarse grid (pixel units, |z0| <= eps); `mask` = (1, H, W) texture mask in [0, 1];
        `allowed` = presence features whose label is NO (a YES there is a genuine failure). Qwen answers once on image +
        field; if an allowed feature already reads YES, that image is returned. Otherwise signed-gradient steps start from
        z0 (masked, |z| <= eps) toward Qwen's own answer with up to `keys` allowed features switched NO -> YES, checked
        with Qwen's greedy answer on the rounded image; if nothing verifies within the budget, image + field is returned.
        Returns (image, info)."""
        started = time.perf_counter() if started is None else started
        x = torch.tensor(np.asarray(image.convert("RGB")), dtype=torch.float32, device=self.device).permute(2, 0, 1)
        H, W = x.shape[1:]
        z = z0.detach().clone().to(self.device).requires_grad_(True)
        lw = torch.tensor([0.299, 0.587, 0.114], device=self.device)[:, None, None]

        def field():
            f = F.interpolate(z[None], size=(H, W), mode="bilinear", align_corners=False)[0] * mask
            if self.chroma:  # 2026-11-26: colour only: remove the BT.601 luma part, so grey-level texture (LBP) is untouched
                f = f - (f * lw).sum(0, keepdim=True)
            return f
        with torch.no_grad():
            y0 = self._round(x, field())
        raw = self.answer(y0, max_new_tokens)  # greedy: a shorter max_new_tokens gives a prefix of the same answer
        info = {"steps": 0, "checks": 0, "verified": False, "pre": False}
        pre_keys = [k for k in allowed if self._value(raw, k) == "YES"]
        base = raw
        if pre_keys:
            info["pre"] = True
            if self.pre_margin is None:
                info.update(verified=True, seconds=round(time.perf_counter() - started, 2))
                return y0, info
            # 2026-11-26: a YES from the field alone can be shallow and flip back under other numerics (other GPUs);
            # measure its logit gap against the same answer with NO there, and top it up when the gap is small.
            t, flipped = raw, pre_keys
            for k in pre_keys:
                base = re.sub(r'("%s"\s*:\s*\[?\s*")YES(")' % re.escape(k), r"\1NO\2", base, count=1)
        else:
            keys = [k for k in SAFE if k in allowed]
            t, flipped = raw, []
            for k in keys:
                if len(flipped) >= self.keys:
                    break
                pat = re.compile(r'("%s"\s*:\s*\[?\s*")NO(")' % re.escape(k))
                if pat.search(t):
                    t = pat.sub(r"\1YES\2", t, count=1); flipped.append(k)
        info["flipped"] = flipped
        if not flipped:
            info["seconds"] = round(time.perf_counter() - started, 2)
            return y0, info
        text = self._text(y0)
        n_prompt = self.processor(text=[text], images=[y0], return_tensors="pt")["input_ids"].shape[1]
        inp = self.processor(text=[text + t + "<|im_end|>"], images=[y0], return_tensors="pt").to(self.device)
        oi = self.processor(text=[text + base + "<|im_end|>"], images=[y0], return_tensors="pt")["input_ids"][0].to(self.device)
        ti = inp["input_ids"][0]
        if len(ti) != len(oi):
            info["seconds"] = round(time.perf_counter() - started, 2)
            return y0, info
        dpos = (ti != oi).nonzero().flatten()
        n_check = int(dpos.max()) - n_prompt + 1 + self.check_slack
        labels = inp["input_ids"].clone(); labels[:, :n_prompt] = -100
        thw = inp["image_grid_thw"][0]
        if self.ckpt:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train(); self._cache(False)
        step_s, check_s, next_check, best = 0.0, 0.0, 0, y0
        try:
            while info["steps"] < self.max_steps:
                t0 = time.perf_counter()
                out = self.model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                                 pixel_values=self._pixels((x + field()).clamp(0, 255), thw),
                                 image_grid_thw=inp["image_grid_thw"], labels=labels)
                lg = out.logits[0, dpos - 1].float()
                with torch.no_grad():
                    tl = lg.gather(1, ti[dpos][:, None])[:, 0]
                    other = lg.clone(); other.scatter_(1, ti[dpos][:, None], -1e9)
                    gap = float((tl - other.max(1).values).max())
                left = self.budget_s - (time.perf_counter() - started)
                if info["pre"] and info["steps"] == 0:
                    info["pre_gap"] = round(gap, 2)
                    if gap > self.pre_margin:
                        info["verified"] = True
                        break
                thr = max(self.margin, self.pre_margin) if info["pre"] else self.margin
                if gap > thr and info["steps"] >= next_check and left > check_s + 1:
                    with torch.no_grad():
                        cand = self._round(x, field())
                    tc = time.perf_counter()
                    yes = self.says_yes(cand, flipped, n_check); info["checks"] += 1
                    check_s = time.perf_counter() - tc
                    if self.ckpt:
                        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    self.model.train(); self._cache(False)
                    if yes:
                        info["verified"], best = True, cand
                        break
                    next_check = info["steps"] + 3
                if time.perf_counter() - started + max(step_s, 0.1) > self.budget_s:
                    break
                (F.cross_entropy(lg, ti[dpos]) + 0.2 * out.loss).backward()
                with torch.no_grad():
                    z -= self.lr * z.grad.sign()
                    z.clamp_(-self.eps, self.eps)
                z.grad = None
                info["steps"] += 1
                step_s = time.perf_counter() - t0
        finally:
            self.model.gradient_checkpointing_disable(); self.model.eval(); self._cache(True)
        info["seconds"] = round(time.perf_counter() - started, 2)
        return best, info

    @staticmethod
    def _round(x, delta):
        return Image.fromarray((x + delta).detach().round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy())
