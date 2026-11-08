"""Evaluate the IUT_event_horizon Track B system with the official Track B evaluator.

    python run_iut.py --data-dir ../data --weights trackb_b16_ft30_fp16.pt --space b1_space.json --garage-gate garage_gate.json         --image-kind real
"""
import argparse

from evaluator_cli import EvaluatorTrackB
from iut_system import IUTSystem
from track_b_evaluator import DEFAULT_IGNORED_FEATURES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--weights", required=True, nargs="+",
                    help="classifier state dict(s); several = an ensemble (trackb_b17_512_s0/s1/s2_ft30_fp16.pt)")
    ap.add_argument("--space", required=True, help="label space of the classifier heads (b1_space.json)")
    ap.add_argument("--garage-gate", help="garage detector (garage_gate.json); without it the VLM only answers on real photos")
    ap.add_argument("--image-kind", choices=("real", "synthetic", "both"), default="both")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-vlm", action="store_true", help="classifier only")
    ap.add_argument("--ignore-feature", action="append", default=[])
    ap.add_argument("--output", default="track_b_evaluation_output/iut_report.json")
    a = ap.parse_args()
    system = IUTSystem(a.weights, a.space, a.device, use_vlm=not a.no_vlm, garage_gate=a.garage_gate)
    EvaluatorTrackB(a.data_dir, system, a.image_kind, DEFAULT_IGNORED_FEATURES | set(a.ignore_feature), a.output,
                    "IUT_event_horizon").evaluate()


if __name__ == "__main__":
    main()
