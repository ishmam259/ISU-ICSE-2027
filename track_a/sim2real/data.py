"""Dataset download and image loaders."""

from pathlib import Path

import numpy as np
from PIL import Image

REPO = "ISU-Test/isu-challenge-dataset"
N_PAIRED = 60  # only sample_00000..00059 have real counterparts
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
    return sorted(p.stem.removesuffix("_real") for p in (Path(data_dir) / "real").glob("*_real.jpg"))


def all_stems(data_dir):
    return sorted(p.stem.removesuffix("_sim") for p in (Path(data_dir) / "images").glob("*_sim.png"))


def load_sim(data_dir, stem):
    return np.asarray(Image.open(Path(data_dir) / "images" / f"{stem}_sim.png").convert("RGB"))


def load_real(data_dir, stem):
    """Real image resized to the synthetic resolution (the originals are 1920x1080)."""
    img = Image.open(Path(data_dir) / "real" / f"{stem}_real.jpg").convert("RGB")
    return np.asarray(img.resize(SIZE, Image.Resampling.LANCZOS))
