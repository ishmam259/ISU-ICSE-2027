"""Run while the Docker image is built (CPU, no GPU): repack a downloaded Qwen3-VL snapshot for iut_loader.py.

  python pack_vlm.py <snapshot dir> <out dir> <vocab_cut.json> <key> [16|12|8lm|8]

Modes:
- 16:  unpacked bf16 (with vocabulary & lm_head cut).
- 12:  exact 12-bit form of large bf16 tensors (bit-identical bf16, ~0.75x size).
- 8lm: exact 12-bit form on vision encoder (`visual`), norms, embeddings & `lm_head`; symmetric per-row int8 (`q8` + bf16 `scale`)
       on 2-D `language_model.layers.*` linear matrices >= 65,536 elements (~6.08 GB total for 4B+2B).
- 8:   symmetric per-row int8 (`q8` + bf16 `scale`) on all 2-D bf16 matrices >= 65,536 elements except embeddings & `lm_head`
       (~5.84 GB total for 4B+2B).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CHUNK = 256 << 20
SMALL = ("config.json", "chat_template.json", "generation_config.json", "merges.txt", "preprocessor_config.json",
         "tokenizer.json", "tokenizer_config.json", "vocab.json", "video_preprocessor_config.json")
EMBED = "model.language_model.embed_tokens.weight"
PACK_MIN = 1 << 16  # tensors with at least 65,536 elements are packed


def pack12(t: torch.Tensor) -> dict[str, torch.Tensor]:
    """Exact 12-bit form of a bf16 tensor: low byte + 4-bit code of high byte into top-15 table + exceptions."""
    raw = t.contiguous().view(torch.int16).flatten()
    lo = (raw & 0xFF).to(torch.uint8)
    hi = ((raw.to(torch.int32) >> 8) & 0xFF).to(torch.uint8)
    tab = torch.bincount(hi.to(torch.int64), minlength=256).argsort(descending=True, stable=True)[:15].to(torch.uint8)
    lut = torch.full((256,), 15, dtype=torch.uint8)
    lut[tab.to(torch.int64)] = torch.arange(15, dtype=torch.uint8)
    code = lut[hi.to(torch.int64)]
    exc = (code == 15).nonzero().flatten().to(torch.int32)
    if code.numel() % 2:
        code = torch.cat([code, torch.zeros(1, dtype=torch.uint8)])
    nib = code[0::2] | (code[1::2] << 4)
    return {".lo": lo, ".code": nib, ".tab": tab, ".ei": exc, ".eh": hi[exc.to(torch.int64)].clone(),
            ".shape": torch.tensor(list(t.shape), dtype=torch.int64)}


def pack8(t: torch.Tensor) -> dict[str, torch.Tensor]:
    """Symmetric per-output-channel int8 form of a 2-D bf16 weight matrix (same quantizer as C8 PhoneNet)."""
    vf = t.float()
    scale = (vf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
    q = torch.round(vf / scale.float()).clamp(-127, 127).to(torch.int8).contiguous()
    return {".q8": q, ".s8": scale.contiguous()}


def main(src: str, out: str, cut_json: str, key: str, bits: str = "16") -> None:
    src_p, out_p = Path(src), Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    cut = json.loads(Path(cut_json).read_text())[key]
    kept, answers = sorted(set(cut["kept_ids"])), sorted(set(cut["answer_ids"]))
    for name in SMALL:
        if (src_p / name).exists():
            shutil.copyfile(src_p / name, out_p / name)
    chunks, buf, size = [], {}, 0
    total_bytes = 0

    def flush():
        nonlocal buf, size, total_bytes
        if buf:
            cname = f"chunk_{len(chunks):03d}.safetensors"
            p = out_p / cname
            save_file(buf, str(p))
            total_bytes += p.stat().st_size
            chunks.append(cname)
        buf, size = {}, 0

    for f in sorted(src_p.glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as h:
            for name in h.keys():
                t = h.get_tensor(name)
                is_embed_or_head = False
                if name == EMBED:
                    if t.shape[0] <= max(kept + answers):
                        raise ValueError("token id outside the embedding")
                    buf["lm_head.weight"] = t[torch.tensor(answers)].clone().contiguous()
                    size += buf["lm_head.weight"].numel() * buf["lm_head.weight"].element_size()
                    t = t[torch.tensor(kept)].clone()
                    is_embed_or_head = True
                elif name == "lm_head.weight":
                    continue  # tied to embed_tokens; already written above

                use_p8 = (
                    not is_embed_or_head
                    and t.dtype == torch.bfloat16
                    and t.ndim == 2
                    and t.numel() >= PACK_MIN
                    and (bits == "8" or (bits == "8lm" and ".language_model.layers." in name))
                )
                use_p12 = (
                    not use_p8
                    and bits in ("12", "8lm")
                    and t.dtype == torch.bfloat16
                    and t.numel() >= PACK_MIN
                )

                if use_p8:
                    parts = pack8(t)
                    for suffix, part in parts.items():
                        buf[name + suffix] = part
                        size += part.numel() * part.element_size()
                elif use_p12:
                    parts = pack12(t)
                    if sum(v.numel() * v.element_size() for v in parts.values()) < 0.8 * t.numel() * 2:
                        for suffix, part in parts.items():
                            buf[name + suffix] = part
                            size += part.numel() * part.element_size()
                    else:
                        buf[name] = t.contiguous()
                        size += t.numel() * t.element_size()
                else:
                    buf[name] = t.contiguous()
                    size += t.numel() * t.element_size()
                if size >= CHUNK:
                    flush()
    flush()
    meta = {
        "kept_ids": kept,
        "answer_ids": answers,
        "answer_rows": {str(i): j for j, i in enumerate(answers)},
        "chunks": chunks,
        "bits": bits,
    }
    (out_p / "pack.json").write_text(json.dumps(meta))
    print(f"{key} (bits={bits}): {len(chunks)} chunks, {total_bytes / 1e9:.3f} GB, {len(kept)} kept ids, {len(answers)} answer ids")


if __name__ == "__main__":
    main(*sys.argv[1:6])
