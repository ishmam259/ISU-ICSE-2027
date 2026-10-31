"""Dataset download and image loaders."""

from pathlib import Path

import numpy as np
from PIL import Image

REPO = "ISU-Test/isu-challenge-dataset"
N_PAIRED = 30  # sample_00000..00029: the published paired scenes; 30-59 are withheld and must not be used (PR 9)
SIZE = (960, 540)  # generated images must keep the synthetic resolution


def download(data_dir, all_channels=False):
    """Download synthetic images, labels and real images, plus control channels.

    By default the canny/instance_seg/depth channels are fetched only for the paired scenes;
    pass all_channels=True to fetch them for every scene.
    """
    from huggingface_hub import snapshot_download

    patterns = ["images/*", "labels/*", "real/*", "scene_manifest.json"]
    if all_channels:
        patterns += ["canny/*", "instance_seg/*", "depth/png/*"]
    else:
        patterns += [
            f"{folder}/sample_{i:05d}_{suffix}"
            for i in range(N_PAIRED)
            for folder, suffix in (
                ("canny", "canny.png"),
                ("instance_seg", "instance_seg.png"),
                ("depth/png", "depth.png"),
            )
        ]
    snapshot_download(REPO, repo_type="dataset", local_dir=data_dir, allow_patterns=patterns)


def paired_stems(data_dir):
    stems = (p.stem.removesuffix("_real") for p in (Path(data_dir) / "real").glob("*_real.jpg"))
    return sorted(s for s in stems if s not in WITHHELD)


# Withheld for the evaluation (starter-kit PR 9, EVALUATION_GUIDE.md): every file of these scenes, not just the real
# photo, must not be used for training, validation or tuning. Older dataset copies still contain them.
WITHHELD = {f"sample_{i:05d}" for i in range(30, 60)}


def all_stems(data_dir):
    """Every published scene (1,030): the withheld scenes are skipped even when an old copy has them."""
    stems = (p.stem.removesuffix("_sim") for p in (Path(data_dir) / "images").glob("*_sim.png"))
    return sorted(s for s in stems if s not in WITHHELD)


# Scene inputs held in memory, {str(file path): array exactly as read_png would return it}. The submission translator
# fills it one scene at a time instead of writing PNGs to /tmp (2026-10-31, 0.46 -> 0.27 s/scene on a laptop GPU); empty everywhere else.
MEMORY = {}


def read_png(path, mode=None):
    """np.asarray(Image.open(path)), converted to `mode` if given; from MEMORY when the file was put there."""
    a = MEMORY.get(str(path))
    if a is not None:
        return a
    img = Image.open(path)
    return np.asarray(img.convert(mode) if mode else img)


def load_sim(data_dir, stem):
    return read_png(Path(data_dir) / "images" / f"{stem}_sim.png", "RGB")


def load_real(data_dir, stem):
    """Real image resized to the synthetic resolution (the originals are 1920x1080)."""
    img = Image.open(Path(data_dir) / "real" / f"{stem}_real.jpg").convert("RGB")
    return np.asarray(img.resize(SIZE, Image.Resampling.LANCZOS))


# Fixed halves of the 60 paired scenes (farhan/Processed Dataset/splits_v1/paired_halves.json, seed 20261012).
# The only real photos we may fit or train on (Lev, 2026-10-22): sample_00000-00029. The other 30 and a hidden set are
# the final evaluation.
FIT_STEMS = [f"sample_{i:05d}" for i in range(30)]
# v3d/v3e up to 2026-10-22 fitted the camera model, LED model and discriminator on half A, which holds 14 of those
# held-back photos; kept to reproduce the old numbers only.
HALF_A = ["sample_00001", "sample_00002", "sample_00005", "sample_00006", "sample_00007", "sample_00010",
          "sample_00013", "sample_00014", "sample_00015", "sample_00016", "sample_00017", "sample_00018",
          "sample_00022", "sample_00024", "sample_00027", "sample_00028", "sample_00030", "sample_00031",
          "sample_00034", "sample_00037", "sample_00038", "sample_00040", "sample_00043", "sample_00049",
          "sample_00050", "sample_00051", "sample_00054", "sample_00055", "sample_00056", "sample_00057"]
HALF_B = [f"sample_{i:05d}" for i in range(60) if f"sample_{i:05d}" not in HALF_A]
# 2-fold cross-validation inside 0-29 (fine-tune plan F1): fit on one fold, measure realism on the other
FOLD_A = FIT_STEMS[:15]
FOLD_B = FIT_STEMS[15:]
FIT_SETS = {"first30": FIT_STEMS, "halfA": HALF_A, "foldA": FOLD_A, "foldB": FOLD_B}
