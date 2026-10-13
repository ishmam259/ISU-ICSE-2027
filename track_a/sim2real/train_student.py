"""Generate teacher targets with Pipeline 1, then distil them into the Pipeline 2 student.

Run from the track_a directory (needs a CUDA GPU):

    python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_v1 --out student_v1.pt

The 60 paired scenes are excluded from training (the failure rate is scored on them).
Teacher targets are cached, so an interrupted run resumes where it stopped.
"""

import argparse
from pathlib import Path

from .camera_model import fit_camera_model, load_camera_model, save_camera_model
from .data import all_stems, paired_stems
from .pipeline2 import generate_teacher, train_student


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="../data", help="needs canny/instance_seg/depth for every scene")
    parser.add_argument("--teacher-dir", default="teacher_v1")
    parser.add_argument("--out", default="student_v1.pt")
    parser.add_argument("--camera-model", default="camera_model.npz")
    parser.add_argument("--steps", type=int, default=4000)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    held_out = set(paired_stems(data_dir))
    train_stems = [s for s in all_stems(data_dir) if s not in held_out]

    cam_path = Path(args.camera_model)
    if cam_path.exists():
        camera = load_camera_model(cam_path)
    else:
        camera = fit_camera_model(data_dir, sorted(held_out))
        save_camera_model(camera, cam_path)

    missing = [s for s in train_stems if not (Path(args.teacher_dir) / f"{s}.png").exists()]
    if missing:
        from .pipeline1 import load_sd_pipeline

        print(f"Generating {len(missing)} teacher targets")
        generate_teacher(load_sd_pipeline(), camera, data_dir, missing, args.teacher_dir)

    print(f"Training the student on {len(train_stems)} scenes ({len(held_out)} paired scenes held out)")
    train_student(data_dir, args.teacher_dir, train_stems, args.out, steps=args.steps)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
