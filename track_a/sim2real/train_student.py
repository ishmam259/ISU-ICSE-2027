"""Generate teacher targets with Pipeline 1, distil them into the Pipeline 2 student, and
fine-tune it with the EPE-style GAN: the v3d student recipe, fitted on real photos 0-29 (student_v3d_first30).

Run from the track_a directory (needs a CUDA GPU):

    # 1) plain distillation (teacher input: dark_shirt only)
    python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_v3d --out student_v1_v3d.pt
    # 2) GAN fine-tune against the real photos sample_00000-00029 -> student_v3d_first30
    python -m sim2real.train_student --data-dir ../data --teacher-dir teacher_v3d --v3c-from student_v1_v3d.pt --out student_v3d_first30.pt

The 60 paired scenes are excluded from distillation (the failure rate is scored on them). The camera
model and the discriminator see only real photos 0-29 (data.FIT_STEMS), the only ones the rules allow
(Lev, 2026-10-22); 30-59 are part of the final evaluation. `--fit-on halfA` reproduces v3d (fitted on
data.HALF_A, which holds 14 of those held-back photos).
Teacher targets are cached, so an interrupted run resumes where it stopped.
"""

import argparse
from pathlib import Path

from .camera_model import fit_camera_model, load_camera_model, save_camera_model
from .data import FIT_STEMS, HALF_A, all_stems, paired_stems
from .pipeline2 import generate_teacher, train_student, train_student_v3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="../data", help="needs canny/instance_seg/depth for every scene")
    parser.add_argument("--teacher-dir", default="teacher_v3d")
    parser.add_argument("--out", default="student_v1_v3d.pt")
    parser.add_argument("--camera-model", default=None, help="default camera_model_<fit-on>.npz, fitted if missing")
    parser.add_argument("--fit-on", choices=("first30", "halfA"), default="first30",
                        help="real photos for the camera model and discriminator (halfA = the old v3d setup)")
    parser.add_argument("--masks-v2", default=None,
                        help="folder of Farhan's masks_v2 <stem>_mask.png; use the decoded masks for the teacher input")
    parser.add_argument("--steps", type=int, default=None, help="default: 4000 (v1) or 3000 (v3c)")
    parser.add_argument("--teacher-strength", type=float, default=0.35,
                        help="Pipeline 1 denoise strength for new teacher targets (lower = closer to the render)")
    parser.add_argument("--seed", type=int, default=0, help="training seed (crops, init of the decoder)")
    parser.add_argument("--v3c-from", metavar="CHECKPOINT",
                        help="instead of distilling, fine-tune this student into v3c (EPE-style GAN)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.masks_v2:
        from .segmentation import use_masks_v2

        use_masks_v2(args.masks_v2)
    paired = paired_stems(data_dir)
    held_out = set(paired)
    train_stems = [s for s in all_stems(data_dir) if s not in held_out]

    real_stems = HALF_A if args.fit_on == "halfA" else FIT_STEMS
    cam_path = Path(args.camera_model or f"camera_model_{args.fit_on}.npz")
    if cam_path.exists():
        camera = load_camera_model(cam_path)
    else:
        camera = fit_camera_model(data_dir, real_stems)
        save_camera_model(camera, cam_path)

    missing = [s for s in train_stems if not (Path(args.teacher_dir) / f"{s}.png").exists()]
    if missing:
        from .pipeline1 import load_sd_pipeline

        print(f"Generating {len(missing)} teacher targets")
        generate_teacher(load_sd_pipeline(), camera, data_dir, missing, args.teacher_dir, strength=args.teacher_strength)

    if args.v3c_from:
        print(f"GAN fine-tune of {args.v3c_from} on {len(train_stems)} scenes; {len(real_stems)} real photos ({args.fit_on})")
        train_student_v3(data_dir, args.teacher_dir, train_stems, real_stems, camera, args.v3c_from, args.out,
                         steps=args.steps or 3000, seed=args.seed)
    else:
        print(f"Training the student on {len(train_stems)} scenes ({len(held_out)} paired scenes held out)")
        train_student(data_dir, args.teacher_dir, train_stems, args.out, steps=args.steps or 4000, seed=args.seed)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
