"""Run while the Docker image is built (CPU, no GPU): repack a downloaded Qwen3-VL snapshot for iut_loader.py.

  python pack_vlm.py <snapshot dir> <out dir> <vocab_cut.json> <key> [16|12]

Writes <out dir>/chunk_NNN.safetensors (about 256 MB each, tensors unchanged and in checkpoint order), the small
config/processor files, and pack.json. The input embedding keeps only the rows of `kept_ids`; `lm_head.weight` holds
the embedding rows of `answer_ids` (the models tie the two, so these are the same numbers the full head would use).
"""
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
PACK12_MIN = 1 << 16  # bf16 tensors with at least this many elements are bit-packed (iut_loader.unpack12)


def pack12(t: torch.Tensor) -> dict[str, torch.Tensor]:
    """Exact 12-bit form of a bf16 tensor: the low byte, plus a 4-bit code of the high byte (sign and exponent) into
    the 15 most common high bytes of this tensor; code 15 = exception, its index and high byte listed."""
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


def main(src: str, out: str, cut_json: str, key: str, bits: str = "16") -> None:
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cut = json.loads(Path(cut_json).read_text())[key]
    kept, answers = sorted(set(cut["kept_ids"])), sorted(set(cut["answer_ids"]))
    for name in SMALL:
        if (src / name).exists():
            shutil.copyfile(src / name, out / name)
    chunks, buf, size = [], {}, 0

    def flush():
        nonlocal buf, size
        if buf:
            name = f"chunk_{len(chunks):03d}.safetensors"
            save_file(buf, str(out / name))
            chunks.append(name)
        buf, size = {}, 0

    for f in sorted(src.glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as h:
            for name in h.keys():
                t = h.get_tensor(name)
                if name == EMBED:
                    if t.shape[0] <= max(kept + answers):
                        raise ValueError("token id outside the embedding")
                    buf["lm_head.weight"] = t[torch.tensor(answers)].clone()
                    t = t[torch.tensor(kept)].clone()
                parts = pack12(t) if bits == "12" and t.dtype == torch.bfloat16 and t.numel() >= PACK12_MIN else None
                if parts is not None and sum(v.numel() * v.element_size() for v in parts.values()) < 0.8 * t.numel() * 2:
                    for suffix, part in parts.items():
                        buf[name + suffix] = part
                        size += part.numel() * part.element_size()
                else:  # small tensors, other dtypes, and any tensor the packing would not shrink: unchanged
                    buf[name] = t.contiguous()
                    size += t.numel() * t.element_size()
                if size >= CHUNK:
                    flush()
    flush()
    meta = {"kept_ids": kept, "answer_ids": answers, "answer_rows": {str(i): j for j, i in enumerate(answers)},
            "chunks": chunks, "bits": int(bits)}
    (out / "pack.json").write_text(json.dumps(meta))
    print(key, len(chunks), "chunks,", len(kept), "kept ids,", len(answers), "answer ids")


if __name__ == "__main__":
    main(*sys.argv[1:6])
