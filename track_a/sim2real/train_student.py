"""Generate teacher targets with Pipeline 1, distil them into the Pipeline 2 student, and
optionally fine-tune it into the v3c student (EPE-style GAN, the current main candidate).

Run from the track_a directory (needs a CUDA GPU):

    # 1) student v1: plain distillation
    python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_v1 --out student_v1.pt
    # 2) student v3c: fine-tune v1 against real photos sample_00000-00029
    python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_v1 --v3c-from student_v1.pt --out student_v3c.pt

The 60 paired scenes are excluded from distillation (the failure rate is scored on them). The v3c
discriminator only sees real photos 0-29, so compare methods on scenes 30-59.
Teacher targets are cached, so an interrupted run resumes where it stopped.
"""

import argparse
from pathlib import Path

from .camera_model import fit_camera_model, load_camera_model, save_camera_model
from .data import all_stems, paired_stems
from .pipeline2 import generate_teacher, train_student, train_student_v3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="../data", help="needs canny/instance_seg/depth for every scene")
    parser.add_argument("--teacher-dir", default="teacher_v1")
    parser.add_argument("--out", default="student_v1.pt")
    parser.add_argument("--camera-model", default="camera_model.npz")
    parser.add_argument("--steps", type=int, default=None, help="default: 4000 (v1) or 3000 (v3c)")
    parser.add_argument("--v3c-from", metavar="CHECKPOINT",
                        help="instead of distilling, fine-tune this student into v3c (EPE-style GAN)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    paired = paired_stems(data_dir)
    held_out = set(paired)
    train_stems = [s for s in all_stems(data_dir) if s not in held_out]

    cam_path = Path(args.camera_model)
    if cam_path.exists():
        camera = load_camera_model(cam_path)
    else:
        camera = fit_camera_model(data_dir, paired)
        save_camera_model(camera, cam_path)

    missing = [s for s in train_stems if not (Path(args.teacher_dir) / f"{s}.png").exists()]
    if missing:
        from .pipeline1 import load_sd_pipeline

        print(f"Generating {len(missing)} teacher targets")
        generate_teacher(load_sd_pipeline(), camera, data_dir, missing, args.teacher_dir)

    if args.v3c_from:
        print(f"Fine-tuning {args.v3c_from} into v3c on {len(train_stems)} scenes; real photos {paired[0]}..{paired[29]}")
        train_student_v3(data_dir, args.teacher_dir, train_stems, paired[:30], camera, args.v3c_from, args.out,
                         steps=args.steps or 3000)
    else:
        print(f"Training the student on {len(train_stems)} scenes ({len(held_out)} paired scenes held out)")
        train_student(data_dir, args.teacher_dir, train_stems, args.out, steps=args.steps or 4000)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
