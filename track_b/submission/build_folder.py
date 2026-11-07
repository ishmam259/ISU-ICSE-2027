"""Assemble the Track B submission folder from the repo and the weight files, and check the weight files' sha256.

    python track_b/submission/build_folder.py --weights <folder with the weight files> \
        [--out track_b/submissions/IUT_event_horizon]

The output folder (gitignored) is what gets built with Docker, tested with the starter kit's EvaluatorTrackB and
encrypted with tools/encrypt_submission.py."""
import argparse
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK_B = HERE.parent
WEIGHTS = {
    "trackb_b16_ft30_fp16.pt": "a5ee277d6af9df71c29449926bf4ceba75678a79442b2b1a51d6d0bcb6c5cc89",  # fine-tuned on real 0-29
    "b1_space.json": "788a232ed91df794b79aa461e03cda0fcb2339057bc09acabab63bf1eb622b11",
    "garage_gate.json": "6c1055917a59d732cbb558ba50ea43e4465e5694698621624e29384a05541356",  # 2026-10-31
    # belt-only ConvNeXt-Ts on the driver-torso crop, seeds 0-2, trained on all renders + real 0-29 (2026-11-07)
    "belt_crop_s0_fp16.pt": "4872282624259faef589858436bf9f5576d686b12438aff8ddaac8a8202c4ba0",
    "belt_crop_s1_fp16.pt": "ab1e24008197a8ed9d6feb5c972e020e0273dc9cafa3069f5660745f8919056f",
    "belt_crop_s2_fp16.pt": "3f55edf382b7854ed9cb519d85ff1f6b87678d6122ba1b6890a2442bb845feaa",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=TRACK_B / "submissions" / "IUT_event_horizon")
    a = ap.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "weights").mkdir(parents=True)
    for f in ("system.py", "Dockerfile"):
        shutil.copy(HERE / f, a.out / f)
    shutil.copy(TRACK_B / "iut_system.py", a.out / "iut_system.py")
    for name, want in WEIGHTS.items():
        got = sha256(a.weights / name)
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} != {want}")
        shutil.copy(a.weights / name, a.out / "weights" / name)
        print(f"{name} {got[:16]}")
    size = sum(p.stat().st_size for p in a.out.rglob("*") if p.is_file())
    print(f"{a.out}: {size / 1e6:.0f} MB (limit 2,000 MB)")


if __name__ == "__main__":
    main()
