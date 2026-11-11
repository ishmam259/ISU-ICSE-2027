"""Assemble the Track B submission folder from the repo and the weight files, and check the weight files' sha256.

    python track_b/submission/build_folder.py --weights <folder with the eleven weight files> \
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
    # b17 512x288, three seeds, each fine-tuned on real 0-29 (2026-11-07)
    "trackb_b17_512_s0_ft30_fp16.pt": "faf1a92dd4772fb9439f2964c292f5e372587d282856d0b0e4be8d64d887224e",
    "trackb_b17_512_s1_ft30_fp16.pt": "9e4e5b6c7cc76dd43e4d01cb41686e05aa47f5f65bb73780e5f7df531db4d723",
    "trackb_b17_512_s2_ft30_fp16.pt": "252934038b2ec1c73ffeac74a18a8fcf0fe1332fe63696112f6f597bf3ad1a0c",
    # b18 = the b17 recipe with random shifts (up to 4%) and zooms (up to 5%), three seeds (2026-11-08)
    "trackb_b18_512_s0_ft30_fp16.pt": "a034429b1fed0f011eea1dde2cff1e8126437c84044040cb791a70f5dc639220",
    "trackb_b18_512_s1_ft30_fp16.pt": "409a9c60fcd828f3c73ab24812c90a10522b8b9df4e1bd6942ed5664902bd3cd",
    "trackb_b18_512_s2_ft30_fp16.pt": "ece575868f961802051d057ade79ac62f1946b163851903fbac63071be8cc9c6",
    # suitcase-pose specialists on the rear-seat crop, three seeds, each fine-tuned on real 0-29 (2026-11-08)
    "trackb_suitpose_s0_ft30_fp16.pt": "d830fcc6d2c2985f81b189fa79f1827db7ed4811098ce5c38990c00eedcb9d07",
    "trackb_suitpose_s1_ft30_fp16.pt": "8d9d1d8e86d33b7b69073a87de72055bbf0717a1b66feb2325b9c1ebe3f5f836",
    "trackb_suitpose_s2_ft30_fp16.pt": "1a6066d1302c0b4d74fcd24183eb117f9191e8980e95459c1db313c5fbc515b9",
    # phone specialists: SigLIP2-so400m-512 vision tower fine-tuned with phone + emotion heads, three seeds, int8 (2026-11-08)
    "trackb_phone_siglip2_s0_int8.pt": "0c9be18b721b4b562108161c1661e8976346283303ee19561d881b6d873ac19a",
    "trackb_phone_siglip2_s1_int8.pt": "7431f4156e6d29ec5a569acbb2f9826ea8f75680f32a6b3b30a8f2ca213e600b",
    "trackb_phone_siglip2_s2_int8.pt": "4cc1509aef07da6c6e7c1c60f6b5a76826a90646c16f4d8da8a4b45f105991d0",
    "siglip2_vision_config.json": "943579728da536148ea6744a4bca2f78611031cf73e58dc1b7b957ae03aa159b",
    "b1_space.json": "788a232ed91df794b79aa461e03cda0fcb2339057bc09acabab63bf1eb622b11",
    "garage_gate.json": "e69384ab40539c27ad76fe309a17963071886d4fd96717ae2daafa9d259410a4",  # on the b17 three, 2026-11-07
    "real_gate.json": "ed64b535375a313b1b0d29e09c216eafbc7fa4705e20b70ba0529ac072621a63",  # real photo vs render on all six, 2026-11-09 (r101)
    "real_gate_b17.json": "2c7dc6f5a1d2841e4c09e95847199a4264f4d434ce99c1a7d510587b301a6f22",  # real photo vs render on the b17 three (C14 b18 skip), 2026-11-10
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
    for f in ("system.py", "Dockerfile", "pack_vlm.py", "vocab_cut.json"):  # C18: pack_vlm.py runs at Docker build
        shutil.copy(HERE / f, a.out / f)
    for f in ("iut_system.py", "iut_loader.py"):
        shutil.copy(TRACK_B / f, a.out / f)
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
