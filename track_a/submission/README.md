# Track A submission (IUT_event_horizon)

Source of the official submission folder (starter kit `release-fixes`, "Official Submission" in `track_a/README.md`):
`translator.py` defines `create_translator(device)`, and the `Dockerfile` starts `FROM isu-challenge-base`.

| File | What |
|---|---|
| `translator.py` | Runs the candidate `v3e_t015_e110` (`sim2real.pipeline2.pipeline2_v3d`, `shirt="v3e"`, `e110=True`, seed 0) from `auxiliary_data`. It reads no real photos and downloads nothing. Masks: exact legend colours (masks_v3, the format since 17 Oct); an image with more than 0.1% unmatched pixels is old-format and goes to `seg_decode_rt.py`. Any exception in a scene returns the render unchanged, so one scene can't stop the evaluation. |
| `seg_decode_rt.py` | Copy of Farhan's masks_v2 decoder (`farhan/Scripts/seg_decode.py`) that takes the label and instance_seg image directly; only used for old-format PNGs |
| `assets/` | The decoder's colour table, fitted model and class map (copied from masks_v2 and the dataset) |
| `check_decoder.py` | Checks `seg_decode_rt.py` against masks_v2 (old-format PNGs): identical on scenes 0-29 of the old renders (2026-10-26) |
| `build_folder.py` | Assembles the folder (adds `sim2real/` and `weights/`, checks the weights' sha256) into `track_a/submissions/IUT_event_horizon/` (gitignored) |
| `Dockerfile` | Adds `opencv-python-headless` to the base image |

Build and test (from the repo root):

```bash
python track_a/submission/build_folder.py --weights <folder with student_v3d_s15.pt, camera_model_first30_blur0.npz, led_model_first30.npz>
python <starter kit>/track_a/translate_cli.py --translator-dir track_a/submissions/IUT_event_horizon --data-dir data \
    --output <out> --device cpu --limit 30
```

2026-10-27, on the re-rendered dataset (commit `e9a8eb3c`):
- the CPU run translated scenes 0-29 in 30.4 s;
- the output differs from `shared/v3e_t015_e110_v4_seed0_30/` by 0.44/255 on average (worst scene 0.51/255);
- the decoded masks are identical to masks_v3 on scenes 0-29 and 10 synthetic scenes;
- an old-format PNG gives exactly the masks_v2 decoder's output;
- a scene without a label returns the render instead of raising.

(2026-10-26, old renders: 48.9 s; 1.3/255 against `shared/v3e_t015_e110_seed0_30/`.)

Still to do:
- the Docker build;
- the `--network none --read-only` run of the kit's local test (Farhan's checklist,
  `farhan/Report/submission_checklist.md`);
- GPU timing including model loading;
- the copy check;
- the official evaluator on the Docker output.

Don't encrypt or submit; Ishmam does that.
