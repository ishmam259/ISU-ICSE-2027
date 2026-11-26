"""Assemble the Track A submission folder from the repo and the model files, and check the model files' sha256.

    python track_a/submission/build_folder.py --weights <folder with the three model files> \
        [--out track_a/submissions/IUT_event_horizon]

The output folder (gitignored) is what gets built with Docker, tested with the starter kit's translate_cli.py and
encrypted with tools/encrypt_submission.py."""
import argparse
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK_A = HERE.parent
WEIGHTS = {  # the candidate f1cand_seed1 (shared/f1cand_seed1_1000/README.md)
    "gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt": "48ca785ccfe7d588241869807a783515bef4d5a387da4b96325022f9f25640f0",
    # camera_model_first30.npz (sha256 707becc1...f7e3) saved again with blur_sigma 0
    "camera_model_first30_blur0.npz": "9ad9b9e51187a42ed3b54c6df077b5ec82b3fa85ee4bae51c95883b8829be254",
    "led_model_first30.npz": "ba7458ad63fed4a70d15384c8d027626bc489c6086f11822dde1e067469948eb",
    # colour curve fitted on scenes 0-29 only (strength 0.6), 2026-11-13
    "colour_curve_first30_a06.npz": "bdd81953aead2ca3d8407670ed94aa8997cb8e80d7a9ae7bff502d1b462d19cf",
    # brightness map (luminance only) + colour target per lighting setting, fitted on scenes 0-29 only (sigma 32), 2026-11-23
    "light_gain_first30_lum_s32.npz": "1c9d7279586b1e5f663d71631f4d921b5e75e42f23efb780905e44af2a291c2b",
    # luma correction toward the real photos for the garage scenes (scenes 0-29 only, 12-px cells), 2026-11-24
    "corr_luma_first30_k12.npy": "3c58c9734369b5d49cae40173593e0b68d8d85c42a90e58aaf44ceb0ae84bdf7",
    # precomputed appearance-only perturbation of the garage scenes (scenes 0-29 only, after the correction, eps 5, grid 8,
    # 160 sign steps), 2026-11-24 (f05710b: uap_first30_eps5_s8.npy, sha256 de653f5e...86c5, 80 steps without the
    # correction; 50b6c4a: uap_first30_eps4_s8.npy, sha256 92b50dd8...1633)
    # 2026-11-25: the same kind of field fitted with texture masking (translator.JND = 3), eps 7, 240 sign steps (a09e68a:
    # uap_first30corr_eps5_s8_i160.npy, sha256 a040b59e...8770, unmasked eps 5, 160 steps; 529da88:
    # uap_first30corr_j3_eps7_s8_i240.npy, sha256 c7218b27...b883, masked eps 7, 240 steps)
    # 2026-11-26: masked field at eps 5, 160 sign steps, topped up at run time by the Qwen check (translator.HYBRID)
    # 3e375d4: uap_first30corr_j3_eps5_s8_i160.npy, sha256 8516404b...6383, masked eps 5, 160 steps
    # 96612fb: uap_first30corr_j3_eps3_s8_i160.npy, sha256 184ca71b...f453, masked eps 3, 160 steps (no field since 2026-11-26 morning)
    # 2026-11-26 (kit 30cfbec): light gain and luma correction refitted on the clean-shirt outputs of scenes 0-29 only
    # (gain^0.82 damped, sigma 32; correction clipped to +-45, 12-px cells); the two older maps above stay in the folder unused
    "light_gain_first30_clean_g082_s32.npz": "990c9d0aff4b4ef2e2fe8d027dc5d8aaeabb16a585bc31941257bb50430eb0ed",
    "corr_luma_first30_clean_c45_k12.npy": "4d3a0a5d34c07e770d143b6ff238e6306847ddd2c3eaccd42e57122d975dea4c",
}
SIM2REAL = ["__init__.py", "attacks.py", "camera_model.py", "data.py", "pipeline2.py", "segmentation.py"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=TRACK_A / "submissions" / "IUT_event_horizon")
    a = ap.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "sim2real").mkdir(parents=True)
    (a.out / "weights").mkdir()
    for f in ("translator.py", "Dockerfile", "seg_decode_rt.py", "qwen_attack.py"):  # fit_uap.py only makes the field
        shutil.copy(HERE / f, a.out / f)
    shutil.copytree(HERE / "assets", a.out / "assets")
    for f in SIM2REAL:
        shutil.copy(TRACK_A / "sim2real" / f, a.out / "sim2real" / f)
    for name, want in WEIGHTS.items():
        got = sha256(a.weights / name)
        if want and got != want:
            raise SystemExit(f"{name}: sha256 {got} != {want}")
        shutil.copy(a.weights / name, a.out / "weights" / name)
        print(f"{name} {got[:16]}")
    size = sum(p.stat().st_size for p in a.out.rglob("*") if p.is_file())
    print(f"{a.out}: {size / 1e6:.0f} MB (limit 2,000 MB)")


if __name__ == "__main__":
    main()
