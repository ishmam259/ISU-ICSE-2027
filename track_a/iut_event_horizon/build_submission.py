"""Build the IUT_event_horizon Track A submission folder.

Run from the repository root or from track_a/:

    python track_a/iut_event_horizon/build_submission.py --data-dir data

Writes track_a/submissions/IUT_event_horizon/ with the four folders the
evaluator expects (simulated/, generated/, reference/, labels/) and
generated/generation_times.json. Only translate() calls are timed.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from translator import EventHorizonTranslator  # noqa: E402

TEAM_NAME = "IUT_event_horizon"
TRACK_A_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRACK_A_DIR.parent
REAL_SUFFIXES = {".jpg", ".jpeg"}


def find_label(labels_dir: Path, stem: str) -> Path | None:
    for name in (f"{stem}_label.json", f"{stem}.json"):
        if (labels_dir / name).exists():
            return labels_dir / name
    return None


def discover_scenes(data_dir: Path) -> list[tuple[str, Path, Path]]:
    scenes = []
    for sim_path in sorted((data_dir / "images").glob("*_sim.png")):
        stem = sim_path.stem[: -len("_sim")]
        label_path = find_label(data_dir / "labels", stem)
        if label_path is None:
            print(f"  skipping {stem}: no label file")
            continue
        scenes.append((stem, sim_path, label_path))
    return scenes


def discover_references(data_dir: Path) -> list[Path]:
    real_dir = data_dir / "real"
    root = real_dir if real_dir.is_dir() else data_dir
    by_stem: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in REAL_SUFFIXES:
            # The evaluator raises on duplicate stems, so keep the first one.
            by_stem.setdefault(reference_stem(path), path)
    return list(by_stem.values())


def reference_stem(path: Path) -> str:
    return path.stem[: -len("_real")] if path.stem.endswith("_real") else path.stem


def build(args: argparse.Namespace) -> Path:
    data_dir = Path(args.data_dir).resolve()
    submission = Path(args.output_root).resolve() / args.team_name
    scenes = discover_scenes(data_dir)
    references = discover_references(data_dir)
    if args.limit:
        scenes = scenes[: args.limit]
    if not scenes:
        raise SystemExit(f"No <stem>_sim.png scenes with labels found under {data_dir}")
    print(f"Found {len(scenes)} scenes and {len(references)} real reference images")

    if submission.exists() and args.clean:
        shutil.rmtree(submission)
    for name in ("simulated", "generated", "reference", "labels"):
        (submission / name).mkdir(parents=True, exist_ok=True)

    translator = EventHorizonTranslator(strength=args.strength, seed=args.seed)
    translator.fit(references)

    total_seconds = 0.0
    for index, (stem, sim_path, label_path) in enumerate(scenes, 1):
        source = Image.open(sim_path).convert("RGB")
        started = time.perf_counter()
        generated = translator.translate(source, stem=stem)
        total_seconds += time.perf_counter() - started
        if generated.size != source.size:
            raise RuntimeError(f"{stem}: output size {generated.size} != input {source.size}")
        generated.save(submission / "generated" / f"{stem}.png")
        shutil.copy(sim_path, submission / "simulated" / sim_path.name)
        shutil.copy(label_path, submission / "labels" / label_path.name)
        if index % 50 == 0 or index == len(scenes):
            print(f"  {index}/{len(scenes)} translated")

    # The dataset names real photos <stem>_real.jpg, but the evaluator pairs
    # reference/ with generated/ by exact stem, so strip the suffix.
    for path in references:
        shutil.copy(path, submission / "reference" / f"{reference_stem(path)}{path.suffix}")

    (submission / "generated" / "generation_times.json").write_text(json.dumps({
        "total_seconds": total_seconds,
        "scenes": len(scenes),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
    }, indent=2))

    # The evaluator only scores failures for stems that have a generated image,
    # a label, and a real reference image with the same stem.
    scored = {stem for stem, _, _ in scenes} & {reference_stem(path) for path in references}
    print(f"Wrote {submission}")
    print(f"Translation time: {total_seconds:.2f} s ({total_seconds / len(scenes):.4f} s/scene)")
    print(f"Scenes with a same-stem real reference (used for failure rate): {len(scored)}")
    if not scored:
        print("  WARNING: no stems overlap with reference/, so failure rate will be empty.")
    return submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    parser.add_argument("--output-root", default=str(TRACK_A_DIR / "submissions"))
    parser.add_argument("--team-name", default=TEAM_NAME)
    parser.add_argument("--limit", type=int, help="Translate only the first N scenes (smoke test).")
    parser.add_argument("--strength", type=float, default=0.6, help="Colour-transfer strength 0-1.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clean", action="store_true", help="Delete the existing submission first.")
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
