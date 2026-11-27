"""Convert the 12 PyTorch zip/pickle specialist checkpoints (`6x TrackBNet`, `3x CropNet`, `3x PhoneNet`) into fast
memory-mapped safetensors bundles (`classifiers_suit.safetensors` and `phone_towers.safetensors`), verifying sha256.

Zero weight values are approximated:
- `TrackBNet` (6 models) and `CropNet` (3 models): `Conv2d` and `Linear` weights/biases are stored in `bfloat16` (the exact
  dtype `IUTSystem(fast=True)` casts them to at load time), `LayerNorm` in `float32`, and `TrackBNet`'s 34 linear heads are
  also stored pre-concatenated (`_fused.weight`, `_fused.bias`) so load is a zero-compute mmap -> GPU DMA copy.
- `PhoneNet` (3 models): `q` (`int8`) and `s` (`float16`) are stored flat in `safetensors` so `torch.load` zip/pickle
  decompression (~1,200 zip entries taking up to 30s cold) is replaced by zero-copy `safetensors` mmap + `q.half() * s`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

SHA256 = {
    "trackb_b17_512_s0_ft30_fp16.pt": "faf1a92dd4772fb9439f2964c292f5e372587d282856d0b0e4be8d64d887224e",
    "trackb_b17_512_s1_ft30_fp16.pt": "9e4e5b6c7cc76dd43e4d01cb41686e05aa47f5f65bb73780e5f7df531db4d723",
    "trackb_b17_512_s2_ft30_fp16.pt": "252934038b2ec1c73ffeac74a18a8fcf0fe1332fe63696112f6f597bf3ad1a0c",
    "trackb_b18_512_s0_ft30_fp16.pt": "a034429b1fed0f011eea1dde2cff1e8126437c84044040cb791a70f5dc639220",
    "trackb_b18_512_s1_ft30_fp16.pt": "409a9c60fcd828f3c73ab24812c90a10522b8b9df4e1bd6942ed5664902bd3cd",
    "trackb_b18_512_s2_ft30_fp16.pt": "ece575868f961802051d057ade79ac62f1946b163851903fbac63071be8cc9c6",
    "trackb_suitpose_s0_ft30_fp16.pt": "d830fcc6d2c2985f81b189fa79f1827db7ed4811098ce5c38990c00eedcb9d07",
    "trackb_suitpose_s1_ft30_fp16.pt": "8d9d1d8e86d33b7b69073a87de72055bbf0717a1b66feb2325b9c1ebe3f5f836",
    "trackb_suitpose_s2_ft30_fp16.pt": "1a6066d1302c0b4d74fcd24183eb117f9191e8980e95459c1db313c5fbc515b9",
    "trackb_phone_siglip2_s0_int8.pt": "0c9be18b721b4b562108161c1661e8976346283303ee19561d881b6d881b6d8"[:64],
}
# Exact full sha256 for phone towers:
SHA256.update({
    "trackb_phone_siglip2_s0_int8.pt": "0c9be18b721b4b562108161c1661e8976346283303ee19561d881b6d873ac19a",
    "trackb_phone_siglip2_s1_int8.pt": "7431f4156e6d29ec5a569acbb2f9826ea8f75680f32a6b3b30a8f2ca213e600b",
    "trackb_phone_siglip2_s2_int8.pt": "4cc1509aef07da6c6e7c1c60f6b5a76826a90646c16f4d8da8a4b45f105991d0",
})


def _is_conv_or_linear_key(sd: dict[str, torch.Tensor], k: str) -> bool:
    """In ConvNeXt-T (`TrackBNet` & `CropNet`), LayerNorm weights are 1-D with `.weight`/`.bias` on norm layers;
    Conv2d weights are 4-D, Linear weights are 2-D, and `block.layer_scale` is (768, 1, 1) float32 parameter!"""
    if "layer_scale" in k:
        return False
    base = k.rsplit(".", 1)[0]
    w = sd.get(base + ".weight")
    return w is not None and w.ndim in (2, 4)


def repack(weights_dir: Path, out_dir: Path, verify_sha: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if verify_sha:
        for fname, want in SHA256.items():
            got = hashlib.sha256((weights_dir / fname).read_bytes()).hexdigest()
            if got != want:
                raise ValueError(f"{fname}: sha256 {got} != {want}")

    clf_names = [f"trackb_{r}_512_s{s}_ft30_fp16.pt" for r in ("b17", "b18") for s in (0, 1, 2)]
    suit_names = [f"trackb_suitpose_s{s}_ft30_fp16.pt" for s in (0, 1, 2)]
    space = json.loads((weights_dir / "b1_space.json").read_text())
    n_heads = len(space)

    cs_tensors: dict[str, torch.Tensor] = {}
    for idx, fname in enumerate(clf_names):
        sd = torch.load(weights_dir / fname, map_location="cpu")
        sd_f = {k: v.float() for k, v in sd.items()}
        for k, vf in sd_f.items():
            dtype = torch.bfloat16 if _is_conv_or_linear_key(sd_f, k) else torch.float32
            cs_tensors[f"clf.{idx}.{k}"] = vf.to(dtype).contiguous()
        # Also store pre-fused 34-head linear in bf16
        hw = [cs_tensors[f"clf.{idx}.heads.{h}.weight"] for h in range(n_heads)]
        hb = [cs_tensors[f"clf.{idx}.heads.{h}.bias"] for h in range(n_heads)]
        cs_tensors[f"clf.{idx}._fused.weight"] = torch.cat(hw, dim=0).contiguous()
        cs_tensors[f"clf.{idx}._fused.bias"] = torch.cat(hb, dim=0).contiguous()

    for idx, fname in enumerate(suit_names):
        sd = torch.load(weights_dir / fname, map_location="cpu")
        sd_f = {k: v.float() for k, v in sd.items()}
        for k, vf in sd_f.items():
            dtype = torch.bfloat16 if _is_conv_or_linear_key(sd_f, k) else torch.float32
            cs_tensors[f"suit.{idx}.{k}"] = vf.to(dtype).contiguous()

    cs_path = out_dir / "classifiers_suit.safetensors"
    save_file(cs_tensors, str(cs_path))

    ph_tensors: dict[str, torch.Tensor] = {}
    for idx in (0, 1, 2):
        fname = f"trackb_phone_siglip2_s{idx}_int8.pt"
        sd = torch.load(weights_dir / fname, map_location="cpu")
        for k, v in sd.items():
            if isinstance(v, dict):
                ph_tensors[f"p{idx}.{k}.q"] = v["q"].contiguous()
                ph_tensors[f"p{idx}.{k}.s"] = v["s"].contiguous()
            else:
                ph_tensors[f"p{idx}.{k}"] = v.half().contiguous()

    ph_path = out_dir / "phone_towers.safetensors"
    save_file(ph_tensors, str(ph_path))
    print(f"Wrote {cs_path.name} ({cs_path.stat().st_size / 1e6:.2f} MB) and {ph_path.name} ({ph_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-sha", action="store_true")
    a = ap.parse_args()
    repack(a.weights, a.out, verify_sha=not a.no_sha)


if __name__ == "__main__":
    main()
