"""Fit the precomputed (universal) appearance-only perturbation used by translator.py for the garage scenes.

    python fit_uap.py --generated <folder with the translator's outputs WITHOUT the perturbation, sample_XXXXX.png>
                      --out weights/uap_first30_eps<EPS>_s<SCALE>.npy [--eps 4] [--scale 8] [--iters 80] [--jnd 0]

Fitted on scenes 0-29 only (their real photos are never read: the target is Qwen's own answer on our image). For every
scene, Qwen2.5-VL-3B-Instruct (pinned revision, bf16) answers the evaluator's prompt on our image; the target is the same
answer with up to two presence features that read NO switched to YES (qwen_attack.QwenAttack.target). One perturbation
field on a grid SCALE times coarser than the image (upsampled bilinearly, so it is smooth), bounded by EPS/255 per pixel,
is fitted by signed-gradient steps on the summed cross-entropy of the flipped tokens over all scenes (learning rate 1.0
for the first 30% of the steps, 0.5 to 70%, then 0.25). Deterministic: no random numbers. With --jnd J (2026-11-25, kit 529da88: --eps 7 --iters 240 --jnd 3 on the corrected
outputs) the field is scaled per pixel by clamp(local luma std over 5x5 / J, 0, 1) of each image, exactly as in
translator.IUTTranslator.perturb, so the fit sees what the translator outputs.

Held-out check (2026-11-24, scenes 0-29 split 0-14 / 15-29, each half scored with the field fitted on the other half,
kit evaluator with Qwen): see track_a/submission/README.md.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_attack import QwenAttack  # noqa: E402

H, W = 540, 960


def jnd_mask(x, jnd):
    """(3, H, W) 0-255 -> (1, H, W) in [0, 1], as translator.IUTTranslator.perturb (all ones when jnd <= 0)."""
    if jnd <= 0:
        return torch.ones_like(x[:1])
    lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None, None]
    m1 = F.avg_pool2d(lum, 5, 1, 2, count_include_pad=False)
    m2 = F.avg_pool2d(lum * lum, 5, 1, 2, count_include_pad=False)
    return ((m2 - m1 * m1).clamp_min(0).sqrt() / jnd).clamp(0, 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generated", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--jnd", type=float, default=0.0, help="texture masking as translator.JND (0 = off)")
    ap.add_argument("--scenes", type=int, nargs=2, default=(0, 30), help="first and last+1 scene index (never 30-59)")
    a = ap.parse_args()
    assert a.scenes[1] <= 30, "scenes 30-59 are the withheld evaluation scenes"
    atk = QwenAttack("cuda", eps=a.eps, scale=a.scale)
    model, proc = atk.model, atk.processor
    scenes = []
    for i in range(*a.scenes):
        im = Image.open(a.generated / f"sample_{i:05d}.png").convert("RGB")
        raw = atk.answer(im)
        ttext, flipped = atk.target(raw)
        text = atk._text(im)
        n_prompt = proc(text=[text], images=[im], return_tensors="pt")["input_ids"].shape[1]
        inp = proc(text=[text + ttext + "<|im_end|>"], images=[im], return_tensors="pt").to("cuda")
        ti = inp["input_ids"][0]
        oi = proc(text=[text + raw + "<|im_end|>"], images=[im], return_tensors="pt")["input_ids"][0].to("cuda")
        if not flipped or len(ti) != len(oi):
            print(f"sample_{i:05d}: no target, skipped", flush=True)
            continue
        x = torch.tensor(np.asarray(im), dtype=torch.float32, device="cuda").permute(2, 0, 1)
        scenes.append((inp, ti, (ti != oi).nonzero().flatten(), x, jnd_mask(x, a.jnd)))
        assert n_prompt <= int((ti != oi).nonzero().min())
    print(f"{len(scenes)} scenes with a target", flush=True)
    z = torch.zeros(3, -(-H // a.scale), -(-W // a.scale), device="cuda", requires_grad=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train(); atk._cache(False)
    t0 = time.time()
    for it in range(a.iters):
        tot = 0.0
        for inp, ti, dpos, x, m in scenes:
            field = F.interpolate(z[None], size=(H, W), mode="bilinear", align_corners=False)[0]
            out = model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                        pixel_values=atk._pixels((x + field * m).clamp(0, 255), inp["image_grid_thw"][0]),
                        image_grid_thw=inp["image_grid_thw"])
            loss = F.cross_entropy(out.logits[0, dpos - 1].float(), ti[dpos])
            loss.backward(); tot += float(loss)
        with torch.no_grad():
            lr = 1.0 if it < a.iters * 0.3 else (0.5 if it < a.iters * 0.7 else 0.25)
            z -= lr * z.grad.sign()
            z.clamp_(-a.eps, a.eps)
        z.grad = None
        if (it + 1) % 10 == 0:
            print(f"iter {it + 1}: loss {tot / len(scenes):.3f} ({time.time() - t0:.0f} s)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, z.detach().cpu().numpy().astype(np.float32))
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
