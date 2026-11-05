# 8 Efficiency

*Draft 3, 2026-10-31. Owner: Ishmam Tahmid. Measured on the submitted Track A generator (`f1cand_seed1`, cabin light
1.2x, section 4.8) unless stated. "Laptop GPU" is a 6 GB consumer laptop GPU; the organisers' leaderboard uses an
NVIDIA L4 (24 GB) and the final timing a `g6e.2xlarge` (NVIDIA L40S), so our absolute numbers are indicative only.*

## 8.1 How generation time is measured

The evaluation guide defines generation time as the **wall-clock time of the whole generate step (container start,
model loading, all scenes) divided by the number of scenes**, lower is better, and it is one of the four ranked
objectives (EVALUATION_GUIDE, "Generation time"). Three consequences shaped our design:

- **Fixed costs count.** Container start and model loading are paid once and divided by the scene count, which is the
  30 withheld scenes plus "additional unpublished images", at most 100 images in all (organisers, Discord,
  2026-10-31). With so few scenes the fixed part
  dominates, so a small model that loads in seconds matters as much as a fast forward pass.
- **Everything in the image runs on the clock.** A VLM, a diffusion model or a per-scene optimisation inside the
  translator would be timed; anything done once offline (training, camera fits) is not.
- **The timing file we write locally is not the official number.** The kit's `translate_cli.py` records only the time
  spent inside `translate()` in `generation_times.json`. Earlier kit versions divided `total_seconds` by the number of
  *scored* scenes (60), not the number generated, so a full 1,060-image folder reported 17.7x its real per-image time
  (FINAL_v3e_div: 189 s for 1,060 images, 0.18 s/image, reported as 3.15 s/scene). We kept our files honest (all
  images). The kit's local evaluator still computes `total_seconds` ÷ scored scenes; the ranked number is the
  organisers' own wall-clock measurement of the generate step.

## 8.2 Our numbers

| Setting | Scenes | Translate | Wall clock, all included | Per scene, all included |
|---|---|---|---|---|
| Build script on a cloud GPU (`make_submission`, 1.0x light) | 1,000 | 166 s | - | 0.17 s (translate only) |
| Docker, laptop GPU, official restrictions | 1 | 1.4 s | 9.7 s | 9.7 s |
| Docker, laptop GPU, official restrictions | 30 | 16.1 s | 29.8 s | **0.99 s** |
| Docker, laptop GPU, official restrictions | 1,000 | 547.6 s | 799 s | 0.80 s |
| Same, inputs passed in memory (8.3) | 1,000 | 216.5 s | 481 s | 0.48 s |
| Same, plus cached camera noise/vignette and faster lookups (8.3, submitted version) | 1,000 | 169.0 s | 430 s | **0.43 s** |
| In-process, laptop CPU only (no GPU) | 30 | 26.9 s | - | 0.90 s (translate only) |

"Official restrictions": the kit's local test command, `--network none --read-only --tmpfs /tmp --user 1000:1000
--memory 14g --cpus 4`, `HF_HUB_OFFLINE=1` (`track_a/submission/README.md`, 2026-10-31). The 1- and 30-scene runs and the CPU run are before the in-memory fix (8.3). The 1-scene run puts the fixed
cost (container start, Python imports, loading three model files of 98 MB) at about **8 s**; the rest scales with the
scene count. The 1.0x light build in Docker took 959 s for 1,000 scenes; the 1.2x run 799 s. We did not investigate the
difference; the light change itself is one multiplication per pixel.

**Limits.** Since 2026-11-03 the runner allows 15 minutes to load the model and then at most 2 minutes per
`translate()` call, timed from outside the container one scene at a time (before: 2 hours for the whole run); 14 GB of
RAM and 4 CPU cores; the hidden set has at most 100 images (organisers, 2026-10-31). We are far inside both limits. **At that size**, Docker on the laptop
GPU with the submitted version: 48-50 s in all for 100 scenes (two runs), **0.49 s/scene**, of which 16.4 s is
`translate()`, about 25 s the kit's own reading and writing of files, and about 8 s container start and model loading.
The fixed part is about 16%; Python imports and loading leave at most 2-3 s to gain, so we stopped there. Container memory stays flat at about 1.0 GB over 1,000 scenes: the
first full Docker run grew by 7.5 MB per scene (per-scene caches and scene files in `/tmp`, which is RAM in the
container) and stopped at scene 927 on an 8 GB machine, so the translator now frees both after every scene (4.5).

## 8.3 Where the time goes

Per-stage time inside `translate()` before the in-memory fix below, scenes 60-89 after one warm-up scene, synchronised
GPU timers:

| Stage | Laptop GPU (ms) | Laptop CPU (ms) |
|---|---|---|
| Student U-Net forward pass | 45 | 420 |
| Camera model (LUT, vignette, noise, JPEG round trip) | 72 | 81 |
| Protection mask | 41 | 39 |
| Class decoding from the instance_seg colours | 31 | 25 |
| Shirt edit | 28 | 26 |
| Cabin light | 24 | 27 |
| Class map lookup | 14 | 5 |
| LED specks | 6 | 7 |
| Other: writing the scene's inputs as PNG files to `/tmp` and reading them back | 242 | 268 |
| **Total** | **503** | **897** |

- **The network is a small part of the cost on a GPU** (45 of 503 ms). The ResNet-34 U-Net runs once at 960x544; on a
  CPU it becomes the largest stage (420 ms), which is why the CPU run is only 1.8x slower.
- **The largest single cost was file I/O.** The generator was written for the dataset's folder layout, so the
  translator wrote each scene's render, canny, depth, segmentation and decoded mask as PNGs into a scene folder in `/tmp`
  and the generator read them back. Measured on scenes 60-89: writing 108 ms (31 ms uncompressed), reading 70 ms
  whatever the compression, decoding the kit's own inputs 19 ms (unavoidable).
- **Fix: pass the arrays in memory.** The translator now puts each input array in `sim2real.data.MEMORY` under the path
  the generator would read, and the loaders take it from there (only the label is still written). In-process on the
  laptop GPU, scenes 0-29, 60-89, 500 and 1000: 0.461 → 0.268 s/scene (two runs each), output bit-identical on GPU and
  CPU. In Docker on all 1,000 scenes: translate 547.6 → 216.5 s, wall clock 799 → 481 s (0.48 s/scene), every image
  pixel-identical to the previous Docker run, memory flat at 0.95-0.97 GB. The rest of the wall clock (about 265 s) is
  the kit's own reading of the inputs and writing of the outputs, plus container start.
- **Then the stages themselves, all exact.** The camera model drew its sensor noise (fixed seed) and computed its
  vignette for every scene although both are the same for every image of a size; they are now computed once (62 -> 21
  ms per scene). The legend lookup uses `searchsorted` instead of `np.unique` and the protection mask `bincount`.
  In-process on the laptop GPU: 0.268 -> 0.193 s/scene, outputs bit-identical on 62 scenes (GPU and CPU). In Docker on
  all 1,000 scenes (with the belt guard of 4.8, which remakes 19 scenes): translate 169.0 s, wall clock 430 s
  (0.43 s/scene). The kit's own I/O and container start are now about 60% of the wall clock.

## 8.4 Design choices made for speed

| Choice | Effect | Source |
|---|---|---|
| Distil the diffusion teacher into a one-pass student (4.3) | about 10x faster than Pipeline 1 (SD 1.5 img2img with two ControlNets per image), and deterministic | sim2real README |
| No diffusion model, VLM or downloaded model at inference | only 98 MB of weights to load; fixed cost about 8 s | 8.2 |
| Attack settings chosen offline and baked in as seeded rules (section 5) | no VLM in the loop at inference | PLAN_FINETUNE F2, "Not doing" |
| Instruction-based editing rejected (4.6) | it would have cost 40-55 s per image | sim2real README |
| Camera blur off (4.1) | chosen for SAM, also one filter fewer | TEAM_UPDATE 2026-10-24 |

## 8.5 Track B latency

Track B reports latency (mean time of the predict step per image, container start and model loading included on the
leaderboard) but does not rank it. Our system is a ConvNeXt-T classifier plus InternVL3-2B for driver phone and
emotion on real photos and garage renders only (`track_b/README.md`, 2026-10-31).

| Setting (laptop GPU) | Images | Load | Per image |
|---|---|---|---|
| Classifier only (renders that are not garage scenes) | 1,000 | - | 0.016 s |
| Classifier + VLM (real photos) | 30 | - | 2.72 s |
| Docker, official restrictions, routed system | 1,030 | 27 s | 0.11 s (201 s in all) |

Routing the VLM to real photos and garage renders only is what keeps the mean low: the withheld Track B set is 500
synthetic images and 30 real photos. Note: the earlier "0.44 s/image" for the unrouted system was measured on a cloud
GPU, so it should not be compared with the laptop numbers above.
