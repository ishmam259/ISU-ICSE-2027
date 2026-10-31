"""Build an official-layout Track A submission.

Examples (run from the track_a directory):

    python -m sim2real.make_submission --data-dir ../data --download
    python -m sim2real.make_submission --data-dir ../data --method stage0 --name stage0
    python -m sim2real.make_submission --data-dir ../data --method pipeline1 --attacks v1 --name p1_v1
    python -m sim2real.make_submission --data-dir ../data --method pipeline2 --student student_v1.pt --name p2_v1
    python -m sim2real.make_submission --data-dir ../data --method v3d --student student_v3d.pt --name v3d_div
    python -m sim2real.make_submission --data-dir ../data --method v3e --student student_v3d.pt --masks-v2 "../farhan/Processed Dataset/masks_v2" --scenes all --name v3e_div

Then score it with the starter-kit evaluator:

    python evaluator_cli.py evaluate --submission-path submissions/p1_v1 --failure-model qwen --device cuda
"""

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from .attacks import ATTACK_SETS, ATTACKS
from .camera_model import apply_camera, fit_camera_model, load_camera_model, save_camera_model
from .data import FIT_SETS, all_stems, download, load_sim, paired_stems


def build_submission(root, data_dir, stems, translate, hardware="gpu", overwrite=False):
    """Write simulated/, generated/, reference/, labels/ and generation_times.json.

    `translate(stem)` returns the generated RGB array. A complete submission (it already has
    generation_times.json) is reused unless overwrite=True.
    """
    root, data_dir = Path(root), Path(data_dir)
    if (root / "generation_times.json").exists() and not overwrite:
        return root
    for sub in ("simulated", "generated", "reference", "labels"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    real = set(paired_stems(data_dir))
    elapsed = 0.0
    for stem in stems:
        sim_path = data_dir / "images" / f"{stem}_sim.png"
        (root / "simulated" / sim_path.name).write_bytes(sim_path.read_bytes())
        if stem in real:
            (root / "reference" / f"{stem}.jpg").write_bytes((data_dir / "real" / f"{stem}_real.jpg").read_bytes())
        (root / "labels" / f"{stem}.json").write_bytes((data_dir / "labels" / f"{stem}.json").read_bytes())
        t0 = time.perf_counter()
        gen = translate(stem)
        elapsed += time.perf_counter() - t0
        Image.fromarray(gen).save(root / "generated" / f"{stem}.png")
    timing = json.dumps({"total_seconds": elapsed, "hardware": hardware})
    # The README says generated/, but the evaluator reads it from the submission root: write both
    (root / "generated" / "generation_times.json").write_text(timing)
    (root / "generation_times.json").write_text(timing)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--download", action="store_true", help="download the dataset first")
    parser.add_argument("--method", choices=("identity", "stage0", "pipeline1", "pipeline2", "v3d", "v3e"),
                        default="v3d")
    parser.add_argument("--student", default="student_v3d.pt", help="Pipeline 2 / v3d checkpoint (see train_student)")
    parser.add_argument("--v3c", action="store_true",
                        help="Pipeline 2 as used with the v3c student: restore protected regions and paint "
                             "LED specks (fitted on real photos sample_00000-00029)")
    parser.add_argument("--name", help="submission folder name (default: the method)")
    parser.add_argument("--out-dir", default="submissions")
    parser.add_argument("--scenes", choices=("paired", "all"), default="paired",
                        help="paired = the 60 scenes with real images (the ones the failure rate uses)")
    parser.add_argument("--attacks", default="none",  # Pipeline 2 has the v1 attacks built in
                        help=f"attack set ({', '.join(ATTACK_SETS)}) or comma-separated names from {ATTACKS}")
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-model", default=None,
                        help="fitted camera model, saved here if missing; default camera_model_<fit-on>.npz for "
                             "v3d/v3e, camera_model.npz otherwise (fitted on all 60 pairs)")
    parser.add_argument("--led-model", default=None,
                        help="v3d/v3e: fitted LED model, saved here if missing; default led_model_<fit-on>.npz. "
                             "Ship it: the real photos may not be read at inference")
    parser.add_argument("--fit-on", choices=tuple(FIT_SETS), default="first30",
                        help="v3d/v3e: real photos the camera and LED models are fitted on (first30 = sample_00000-"
                             "00029, the only ones the rules allow; halfA = the old v3d setup; foldA/foldB = 0-14/15-29, "
                             "for cross-validation)")
    parser.add_argument("--masks-v2", default=None,
                        help="folder of Farhan's masks_v2 <stem>_mask.png (farhan/Scripts/seg_decode.py); required for v3e")
    parser.add_argument("--grain", type=float, default=0.0, help="v3d/v3e: low-light sensor grain strength (0.5 = noise50)")
    parser.add_argument("--grain-shadow", default=None,
                        help="v3d/v3e: 'lo,hi' luminance ramp: grain only in the shadows (e.g. 40,110)")
    parser.add_argument("--shirt-e110", action="store_true",
                        help="v3e: Farhan's E1.10 shirt rule (black shirt on belt scenes, maroon dropped)")
    parser.add_argument("--light-gain", type=float, default=1.0,
                        help="v3d/v3e: scale the per-scene cabin light level (capped at 1.0); 1.2 = R1, 2026-10-31")
    parser.add_argument("--belt-guard", type=float, default=0.0,
                        help="v3e: remake a scene whose belt turns invisible at this light gain (1.6; 0 = off), 2026-10-31")
    parser.add_argument("--hardware", default="gpu", help="label written to generation_times.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.download:
        download(data_dir, all_channels=args.scenes == "all")
    stems = paired_stems(data_dir) if args.scenes == "paired" else all_stems(data_dir)
    attacks = ATTACK_SETS.get(args.attacks, [a for a in args.attacks.split(",") if a])

    camera = None
    if args.method != "identity":
        v3 = args.method in ("v3d", "v3e")
        fit_stems = FIT_SETS[args.fit_on]
        cam_path = Path(args.camera_model or (f"camera_model_{args.fit_on}.npz" if v3 else "camera_model.npz"))
        if cam_path.exists():
            camera = load_camera_model(cam_path)
        else:
            camera = fit_camera_model(data_dir, fit_stems if v3 else paired_stems(data_dir))
            save_camera_model(camera, cam_path)

    if args.method == "v3e" and not args.masks_v2:
        parser.error("--method v3e needs --masks-v2")
    if args.masks_v2:
        from .segmentation import use_masks_v2

        use_masks_v2(args.masks_v2)

    if args.method == "identity":
        translate = lambda stem: load_sim(data_dir, stem)  # noqa: E731
    elif args.method == "stage0":
        translate = lambda stem: apply_camera(load_sim(data_dir, stem), camera, args.seed)  # noqa: E731
    elif args.method == "pipeline2":
        from .pipeline2 import load_student, pipeline2

        net = load_student(args.student)
        led = None
        if args.v3c:
            from .camera_model import fit_led_model

            led = fit_led_model(data_dir, paired_stems(data_dir)[:30])
        translate = lambda stem: pipeline2(  # noqa: E731
            net, camera, data_dir, stem, seed=args.seed, led=led, protect=args.v3c
        )
    elif args.method in ("v3d", "v3e"):
        from .camera_model import fit_led_model, load_led_model, save_led_model
        from .pipeline2 import load_student, pipeline2_v3d

        net = load_student(args.student)
        led_path = Path(args.led_model or f"led_model_{args.fit_on}.npz")
        if led_path.exists():
            led = load_led_model(led_path)
        else:
            led = fit_led_model(data_dir, fit_stems)
            save_led_model(led, led_path)
        shadow = tuple(float(v) for v in args.grain_shadow.split(",")) if args.grain_shadow else None
        translate = lambda stem: pipeline2_v3d(  # noqa: E731
            net, camera, led, data_dir, stem, seed=args.seed, shirt=args.method, grain=args.grain, grain_shadow=shadow,
            e110=args.shirt_e110, light_gain=args.light_gain, belt_guard=args.belt_guard,
        )
    else:
        from .pipeline1 import load_sd_pipeline, pipeline1

        sd_pipe = load_sd_pipeline()
        translate = lambda stem: pipeline1(  # noqa: E731
            sd_pipe, camera, data_dir, stem, strength=args.strength, seed=args.seed, attacks=attacks
        )

    root = Path(args.out_dir) / (args.name or args.method)
    build_submission(root, data_dir, stems, translate, hardware=args.hardware, overwrite=args.overwrite)
    print(f"Submission written to {root}")


if __name__ == "__main__":
    main()
