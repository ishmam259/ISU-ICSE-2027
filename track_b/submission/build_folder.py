"""Assemble the Track B C33 submission folder (`safetensors` specialist bundle + `pack8`/`8lm` VLM Dockerfile)
without modifying `track_b/` or `Starterkit-ICSE-2027`, verifying sha256 of every source weight file.

Usage:
    python farhan/track_b_c33/submission/build_folder.py \
        --weights <folder with the 12 .pt files + json configs> \
        [--out farhan/track_b_c33/built/IUT_event_horizon_track_b_c33] \
        [--bits 8lm]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
C33_ROOT = HERE.parent
DEFAULT_EXTRA = C33_ROOT / "weights_extra"

sys.path.insert(0, str(C33_ROOT))
from repack_specialists import repack  # noqa: E402

JSON_SHA256 = {
    "siglip2_vision_config.json": "943579728da536148ea6744a4bca2f78611031cf73e58dc1b7b957ae03aa159b",
    "b1_space.json": "788a232ed91df794b79aa461e03cda0fcb2339057bc09acabab63bf1eb622b11",
    "garage_gate.json": "e69384ab40539c27ad76fe309a17963071886d4fd96717ae2daafa9d259410a4",
    "real_gate.json": "ed64b535375a313b1b0d29e09c216eafbc7fa4705e20b70ba0529ac072621a63",
    "real_gate_b17.json": "2c7dc6f5a1d2841e4c09e95847199a4264f4d434ce99c1a7d510587b301a6f22",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=C33_ROOT / "built" / "IUT_event_horizon_track_b_c33")
    ap.add_argument("--bits", choices=("8lm", "8", "12"), default="12")
    ap.add_argument("--no-4b", action="store_true", default=True, help="C34/C35 mode: pack Qwen3-VL-2B only (drops 4B)")
    ap.add_argument("--with-4b", dest="no_4b", action="store_false", help="Include Qwen3-VL-4B as well")
    ap.add_argument("--cascade-gate", type=Path, default=DEFAULT_EXTRA / "cascade_gate_b18_s0.json")
    a = ap.parse_args()

    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "weights").mkdir(parents=True)

    shutil.copy(HERE / "system.py", a.out / "system.py")
    shutil.copy(HERE / "pack_vlm.py", a.out / "pack_vlm.py")
    shutil.copy(HERE / "vocab_cut.json", a.out / "vocab_cut.json")
    if a.no_4b:
        df_text = (
            "FROM isu-challenge-base\n\n"
            "# C35 (C34 2B-only + C33 fast loader/safetensors/cascade): Qwen3-VL-2B at REAL_VLM_REVISION\n"
            "COPY pack_vlm.py vocab_cut.json /opt/iut/\n"
            "RUN hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir /tmp/q2b \\\n"
            f" && python /opt/iut/pack_vlm.py /tmp/q2b /opt/iut/qwen3vl2b /opt/iut/vocab_cut.json qwen3vl2b {a.bits} \\\n"
            " && rm -rf /tmp/q2b \\\n"
            " && chmod -R a+rX /opt/iut\n"
        )
    else:
        df_text = (
            "FROM isu-challenge-base\n\n"
            "# C35 fallback with Qwen3-VL-4B + Qwen3-VL-2B repacked into /opt/iut\n"
            "COPY pack_vlm.py vocab_cut.json /opt/iut/\n"
            "RUN hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir /tmp/q4b \\\n"
            f" && python /opt/iut/pack_vlm.py /tmp/q4b /opt/iut/qwen3vl4b /opt/iut/vocab_cut.json qwen3vl4b {a.bits} \\\n"
            " && rm -rf /tmp/q4b \\\n"
            " && hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir /tmp/q2b \\\n"
            f" && python /opt/iut/pack_vlm.py /tmp/q2b /opt/iut/qwen3vl2b /opt/iut/vocab_cut.json qwen3vl2b {a.bits} \\\n"
            " && rm -rf /tmp/q2b \\\n"
            " && chmod -R a+rX /opt/iut\n"
        )
    (a.out / "Dockerfile").write_text(df_text, encoding="utf-8")

    sys_code = (C33_ROOT / "iut_system.py").read_text(encoding="utf-8")
    if not a.no_4b:
        sys_code = sys_code.replace("NO_MAIN_VLM = True", "NO_MAIN_VLM = False", 1)
    (a.out / "iut_system.py").write_text(sys_code, encoding="utf-8")
    shutil.copy(C33_ROOT / "iut_loader.py", a.out / "iut_loader.py")

    # Verify JSON sha256s and copy
    for name, want in JSON_SHA256.items():
        got = sha256(a.weights / name)
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} != {want}")
        shutil.copy(a.weights / name, a.out / "weights" / name)
        print(f"{name} {got[:16]}")

    if a.cascade_gate.is_file():
        got = sha256(a.cascade_gate)
        if not got.startswith("3ee05c8bc96841f8"):
            raise SystemExit(f"cascade_gate_b18_s0.json: unexpected sha256 {got}")
        shutil.copy(a.cascade_gate, a.out / "weights" / "cascade_gate_b18_s0.json")
        print(f"cascade_gate_b18_s0.json {got[:16]}")

    # Repack the 12 .pt files into classifiers_suit.safetensors + phone_towers.safetensors (replaces the .pt files!)
    repack(a.weights, a.out / "weights", verify_sha=True)

    size = sum(p.stat().st_size for p in a.out.rglob("*") if p.is_file())
    print(f"{a.out}: {size / 1e6:.1f} MB (limit 2,000 MB)")


if __name__ == "__main__":
    main()
