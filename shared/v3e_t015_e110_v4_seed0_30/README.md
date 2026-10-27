# v3e_t015_e110_v4_seed0_30: the candidate rebuilt from the re-rendered scenes 0-29 (scene_v4)

**For your E1.13 rerun with masks_v3.** It's the same generator as `../v3e_t015_e110_seed0_30/`, built from the dataset as of
commit `e9a8eb3c` (27 Oct) instead of the old renders. Scenes 30-59 are withheld and are not here.

- 30 files `sample_000XX.png` (00000-00029), 960x540 RGB, the generator's direct output.
- **Dataset:** fresh download of `ISU-Test/isu-challenge-dataset` at `e9a8eb3c`, without depth EXRs and without any file of
  scenes 00030-00059. The 30 label files of 00030-00059 that the hub still has were deleted. Without them the prompt
  vocabulary is the same (checked). Against the old copy, for 0-29:
  - renders and instance_seg are all new;
  - labels and real photos are byte-identical.
  - Renders 60-1029 are byte-identical. 01030-01059 are gone. The old copy is out of the repo.
- **Masks:** masks_v3 decoded locally from the new instance_seg PNGs by exact legend colour (your `decode_new`; unmatched
  pixels would be background, there were none in 1,000 scenes). Passed to `--masks-v2` (same id layout).
- **Weights:** unchanged and **still fitted on the old renders**:
  - student `student_v3d_s15.pt` (sha256 `96ba09d6...`);
  - `camera_model_first30_blur0.npz` (`9ad9b9e5...`);
  - `led_model_first30.npz` (`ba7458ad...`).
  - No refit yet.
- **Code:** commit `9ba3cde`. Build command (run from `track_a/`):

  ```
  python -m sim2real.make_submission --data-dir ../data --method v3e --student student_v3d_s15.pt \
    --out-dir <out> --name t015_seed0_e110_v4 --scenes paired --fit-on first30 \
    --camera-model camera_model_first30_blur0.npz --led-model led_model_first30.npz --masks-v2 <masks_v3> \
    --shirt-e110 --overwrite
  ```

  The images differ from the old-render ones by 12.2/255 on average (8.8 to 18.8 per scene), in line with the render
  change you measured.
- **Official evaluator** (starter kit `release-fixes` `5bf384f`, Qwen2.5-VL-3B, scenes 0-29, generated vs real photo; one run
  each, so differences of 1-2 scenes are noise):

  | | Failure | Driver-belt flips | KID | FID | SAM IoU | SAM boundary F1 | CLIP diversity | Hamming |
  |---|---|---|---|---|---|---|---|---|
  | **these images (new renders)** | **25/30** | 8 | **0.101** | **123.4** | **0.664** | **0.768** | 0.092 | 0.301 |
  | old renders (`v3e_t015_e110_seed0_30`) | 24/30 | 9 | 0.108 | 128.6 | 0.597 | 0.724 | 0.096 | 0.283 |
  | new renders, untouched | 26/30 | 10 | 0.134 | 135.2 | 1.000 | 1.000 | 0.074 | 0.272 |

  - Realism and SAM improve on the new renders, with the same weights.
  - Failure is within noise of the old build.
  - The untouched new render fails about as often on Qwen-3B (26/30), as it did on the old renders (26/30 in the judge
    panel). The candidate's gain is realism and diversity at the same failure rate.
- **Changes against the old-render build:**
  - failing now but not before: 00018, 00023, 00029;
  - failing before but not now: 00009, 00027.
  - Belt flips now: 00002, 00003, 00011, 00014, 00016, 00020, 00023, 00024. 00000, 00006, 00025 and 00027 lost theirs; 00003, 00011
    and 00023 gained one.
- **Not done here:** our mask check with masks_v3 + validity_v3 thresholds (your E1.13), the copy check, the 1,060 build.
