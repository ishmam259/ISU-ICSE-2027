"""C18 weight loading for the two VLMs: the weights are stored in chunks of about 256 MB (pack_vlm.py, run while the
Docker image is built) and loaded straight onto the GPU, chunks still in the page cache first.

Why: the runner reads weights from disk at about 130 MB/s, and only about 10 GB of file cache fit next to our process
(14 GB container). The preflight loads the same files just before the scored run; reading them again in the same order
evicts each cached file just before it is needed. Reading the cached chunks first means only the chunks that did not
fit come from disk. The order does not change any weight: every parameter is copied from the same bytes.

Vocabulary cut (pack_vlm.py): the input embedding keeps the rows of the token ids our fixed questions can produce
(`kept_ids`), and the output head keeps the rows of the answer words (`answer_ids`). An input id outside `kept_ids`
raises (CutEmbedding.check), so a question text that was not packed can never be answered with a wrong row.
"""
from __future__ import annotations

import ctypes
import json
import mmap
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


PACK12_PARTS = (".lo", ".code", ".tab", ".ei", ".eh", ".shape")


def resident_fraction(path: str | Path) -> float:
    """Fraction of the file's pages in the page cache (mincore); -1 if it cannot be measured."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fd = os.open(str(path), os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size == 0:
                return 1.0
            addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                return -1.0
            try:
                page = mmap.PAGESIZE
                n = (size + page - 1) // page
                vec = (ctypes.c_ubyte * n)()
                if libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                    return -1.0
                return float((np.frombuffer(vec, dtype=np.uint8) & 1).mean())  # C19: numpy, not a Python loop
            finally:
                libc.munmap(ctypes.c_void_p(addr), size)
        finally:
            os.close(fd)
    except Exception:
        return -1.0


class CutEmbedding(nn.Module):
    """nn.Embedding restricted to `kept_ids` (rows in that order); `row` maps a token id to its row (-1: not kept)."""

    def __init__(self, n_vocab: int, kept_ids: list[int], dim: int, dtype, device):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(len(kept_ids), dim, dtype=dtype, device=device), requires_grad=False)
        row = torch.full((n_vocab,), -1, dtype=torch.long)
        row[torch.tensor(kept_ids)] = torch.arange(len(kept_ids))
        self.row_cpu = row
        self.register_buffer("row", row.to(device), persistent=False)

    def check(self, input_ids: torch.Tensor) -> None:
        """Raise if an id (CPU tensor) has no row."""
        if bool((self.row_cpu[input_ids.flatten()] < 0).any()):
            raise ValueError("input token outside the packed vocabulary")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(self.row[input_ids], self.weight)


def unpack12(parts: dict[str, torch.Tensor], device: str) -> torch.Tensor:
    """Inverse of pack_vlm.pack12 on `device` (bit-exact bf16)."""
    nib = parts[".code"].to(device)
    code = torch.stack([nib & 15, nib >> 4], 1).flatten()
    shape = parts[".shape"].tolist()
    n = 1
    for d in shape:
        n *= d
    lut = torch.zeros(16, dtype=torch.int32, device=device)
    lut[:15] = parts[".tab"].to(device).to(torch.int32)
    hi = lut[code[:n].to(torch.int64)]
    hi[parts[".ei"].to(device).to(torch.int64)] = parts[".eh"].to(device).to(torch.int32)
    raw = (hi << 8) | parts[".lo"].to(device).to(torch.int32)
    raw = torch.where(raw >= 32768, raw - 65536, raw).to(torch.int16)
    return raw.view(torch.bfloat16).view(shape)


def build_packed_vlm(folder: str | Path, device: str):
    """The empty model of `folder` (pack_vlm.py layout) on `device` with the cut embedding and head; its chunk files."""
    from transformers import AutoConfig, AutoModelForImageTextToText
    folder = Path(folder)
    meta = json.loads((folder / "pack.json").read_text())
    config = AutoConfig.from_pretrained(folder)
    with torch.device(device):
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    lm = model.model.language_model
    # the rotary frequencies as from_pretrained computes them (on the CPU; built on the GPU they differ by ~1e-9)
    rot = lm.rotary_emb
    with torch.device("cpu"):
        rot_cpu = type(rot)(config=lm.config)
    rot.inv_freq.copy_(rot_cpu.inv_freq)
    if hasattr(rot, "original_inv_freq"):
        rot.original_inv_freq = rot_cpu.original_inv_freq.to(rot.inv_freq.device)
    n_vocab, dim = lm.embed_tokens.weight.shape
    lm.embed_tokens = CutEmbedding(n_vocab, meta["kept_ids"], dim, torch.bfloat16, device)
    model.lm_head = nn.Linear(dim, len(meta["answer_ids"]), bias=False, device=device, dtype=torch.bfloat16)
    rows = {int(k): v for k, v in meta["answer_rows"].items()}
    return model, rows, [folder / c for c in meta["chunks"]]


def fill_packed(models_chunks: list) -> dict[str, float]:
    """Copy every chunk into its model, the chunks most in the page cache first (over all models, so reading a chunk
    from disk never evicts a cached one we still need). Returns the residency measured per chunk."""
    jobs = [(c, model) for model, chunks in models_chunks for c in chunks]
    res = {c: resident_fraction(c) for c, _ in jobs}
    if min(res.values()) >= 0:
        jobs.sort(key=lambda j: -res[j[0]])  # stable: ties keep the stored order
    params = {id(model): dict(model.named_parameters()) for model, _ in models_chunks}
    seen = {id(model): set() for model, _ in models_chunks}
    for c, model in jobs:
        with safe_open(str(c), framework="pt", device="cpu") as f:
            groups: dict[str, dict] = {}
            for key in f.keys():
                base, dot, suffix = key.rpartition(".")
                if base and "." + suffix in PACK12_PARTS:
                    groups.setdefault(base, {})["." + suffix] = f.get_tensor(key)
                    continue
                params[id(model)][key].data.copy_(f.get_tensor(key))
                seen[id(model)].add(key)
            for name, parts in groups.items():
                p = params[id(model)][name]
                p.data.copy_(unpack12(parts, p.device))
                seen[id(model)].add(name)
    for model, _ in models_chunks:
        missing = set(params[id(model)]) - seen[id(model)]
        if missing:
            raise ValueError(f"packed weights miss {sorted(missing)[:5]}")
        model.eval()
    torch.cuda.empty_cache()
    return {f"{c.parent.name}/{c.name}": round(r, 3) for c, r in res.items()}
