# Track A codebase: IUT_event_horizon test generator (final entry)

This folder holds the code of our final Track A entry for the ISU-Challenge (ICSE 2027).

| | |
|---|---|
| Official entry | kit commit `464414d` (pull request isu-challenge/Starterkit-ICSE-2027#19), evaluated 26 Nov 2026 |
| Official result (withheld scenes 30-59, NVIDIA L4, evaluator `2c0e786`) | 30/30 failing scenes, 87/285 failing features, KID 0.1205, FID 136.7, SAM matched IoU 0.697, CLIP diversity 0.094, feature diversity 0.234, 20.7 s per scene (model loading included) |

## Layout

| Path | What |
|---|---|
| `submission/translator.py` | The starter kit's `Translator` (`create_translator(device)`): runs stages S1-S6 from the render and its auxiliary channels. Reads no real photo and downloads nothing at run time. Any exception returns the render unchanged. |
| `submission/qwen_attack.py` | S6: the colour-only, texture-masked run-time perturbation, verified against Qwen2.5-VL-3B-Instruct. |
| `submission/seg_decode_rt.py`, `submission/assets/` | Decoder for old-format instance-segmentation PNGs (new-format masks are read by exact legend colour). |
| `submission/Dockerfile` | `FROM isu-challenge-base`; adds OpenCV and downloads Qwen2.5-VL-3B at a pinned revision at build time. |
| `submission/build_folder.py` | Assembles the official submission folder and checks the SHA-256 of every weight file. |
| `submission/recheck.py`, `submission/check_decoder.py` | Re-checks a built folder on a new data release; checks the mask decoder. |
| `submission/fit_uap.py` | Fits the precomputed perturbation field used by entries V4-V8 (not used by the final entry, `UAP = None`). |
| `sim2real/` | The generator library: camera model (S4), ControlNet teacher (Pipeline 1), student U-Net and its training (Pipeline 2, S2), appearance edits and belt guard (S1, S5), segmentation. See `sim2real/README.md`. |
| `weights/WEIGHTS.md` | The weight files the translator loads, with SHA-256. They are not in git (about 94 MB in all); ask Ishmam Tahmid. |
| `docs/DEVELOPMENT_LOG_track_a.md` | The team's log of every Track A version with held-out and official numbers. |

## Pipeline of the final entry

| Stage | File | Setting in `translator.py` |
|---|---|---|
| S1 label-aware light edits (per-scene cabin light, fall-off, colour temperature; no shirt repaint) | `sim2real/attacks.py` | `LIGHT_GAIN = 1.2`, `SHIRT_MODE = None` |
| S2 student U-Net (ResNet-34 encoder; render + Canny + depth in), distilled from a Stable Diffusion 1.5 + two ControlNets teacher at strength 0.15, then EPE-style GAN fine-tune on real photos 0-29 | `sim2real/pipeline2.py`, `sim2real/train_student.py` | `STUDENT = gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt` |
| S3 copy-back of belts, phones, bottle and can from the render | `sim2real/pipeline2.py` (`protect=True`) | |
| S4 camera model: colour curve or per-lighting-setting brightness map and colour target, detail restore, shadow toe, vignetting, noise, LED points, luma correction, JPEG | `sim2real/camera_model.py` | `SETTING_LIGHT`, `SETTING_DETAIL = (1.5, 0.85)`, `SHADOW_TOE = (12, 35)`, `CORR_STRENGTH = 0.22` |
| S5 belt guard: re-render at 1.6x light if the belt became invisible | `sim2real/attacks.py` (`belt_visibility`) | `BELT_GUARD = 1.6` |
| S6 run-time perturbation on every scene: colour only, texture mask (5x5 luma std / 3), 8x coarser grid, at most 5/255, signed-gradient steps of 0.5 grey level toward Qwen's own answer with up to two presence features switched NO to YES, accepted only above a logit margin of 1 and after a check on the rounded image, 45 s budget | `submission/qwen_attack.py` | `ATTACK_EPS = 5`, `JND = 3`, `ATTACK_CHROMA = True`, `ATTACK_MARGIN = 1.0`, `ATTACK_PRE_MARGIN = 1.0`, `ATTACK_BUDGET_S = 45`, `ATTACK_PLD = 10`, `UAP = None` |

## Build and test

You need Docker with the kit's `isu-challenge-base` image and an NVIDIA GPU with at least 24 GB.

1. Build the submission folder from this folder. `build_folder.py` reads `submission/` and `sim2real/` next to it.

```bash
python submission/build_folder.py --weights <folder with the files in weights/WEIGHTS.md> --out built/IUT_event_horizon
```

2. Translate and evaluate with the restrictions of the official evaluation. Run this from the root of the
[official starter kit](https://github.com/isu-challenge/Starterkit-ICSE-2027), following its `track_a/README.md`.
`TEAM` is the absolute path of the built folder and `DATA` is a dataset folder, for example
a local copy of the [dataset](https://huggingface.co/datasets/ISU-Test/isu-challenge-dataset). Run with `--limit 1` first: that is the preflight scene `sample_00000`.

```bash
docker build -t isu-challenge-base docker/            # once
docker build -t isu-track-a "$TEAM"
docker run --rm --gpus all --network none --read-only --tmpfs /tmp --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HUB_OFFLINE=1 -v "$PWD:/starterkit:ro" -v "$DATA:/data:ro" \
    -v "$TEAM:/submission:ro" -v "$TEAM:/out" \
    --workdir /submission --entrypoint python isu-track-a \
    /starterkit/track_a/translate_cli.py --translator-dir /submission --data-dir /data --output /out --limit 30
cd track_a && python evaluator_cli.py evaluate --submission-path "$TEAM" --data-dir "$DATA" --output report.json --failure-model qwen
```

On Windows Git Bash, prefix the `docker run` command with `MSYS_NO_PATHCONV=1`. The 30 scenes run locally are the
published scenes 0-29, which every fitted component used, so local numbers are in-sample. The official result above is
on the withheld scenes 30-59.

## Data rule

Every fitted component (student fine-tune, camera, LED, colour curve, brightness maps, luma correction) uses the real
photos `sample_00000`-`00029` only. Scenes 30-59 were never read.

## Not in this folder

- The weight files (see `weights/WEIGHTS.md`).
- The scripts that fitted the brightness and luma-correction maps on 26 Nov were run on Ishmam's GPU machine
  (not in this repository). The translator only reads the fitted maps.
