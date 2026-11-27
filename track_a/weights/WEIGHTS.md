# Track A weight files (not in git)

Put these files in `submission/weights/` (or pass their folder to `build_folder.py --weights`). `build_folder.py` refuses a file whose SHA-256 differs. All of them were fitted on scenes 0-29 only.

| File | SHA-256 | Used by the final entry (464414d) |
|---|---|---|
| `gan_st6k_lrd4e-4_keep0.5_ema_first30_seed1.pt` | `48ca785ccfe7d588241869807a783515bef4d5a387da4b96325022f9f25640f0` | yes |
| `camera_model_first30_blur0.npz` | `9ad9b9e51187a42ed3b54c6df077b5ec82b3fa85ee4bae51c95883b8829be254` | yes |
| `led_model_first30.npz` | `ba7458ad63fed4a70d15384c8d027626bc489c6086f11822dde1e067469948eb` | yes |
| `colour_curve_first30_a06.npz` | `bdd81953aead2ca3d8407670ed94aa8997cb8e80d7a9ae7bff502d1b462d19cf` | yes |
| `light_gain_first30_lum_s32.npz` | `1c9d7279586b1e5f663d71631f4d921b5e75e42f23efb780905e44af2a291c2b` | no (older map, kept in the folder) |
| `corr_luma_first30_k12.npy` | `3c58c9734369b5d49cae40173593e0b68d8d85c42a90e58aaf44ceb0ae84bdf7` | no (older map, kept in the folder) |
| `light_gain_first30_clean_g082_s32.npz` | `990c9d0aff4b4ef2e2fe8d027dc5d8aaeabb16a585bc31941257bb50430eb0ed` | yes |
| `corr_luma_first30_clean_c45_k12.npy` | `4d3a0a5d34c07e770d143b6ff238e6306847ddd2c3eaccd42e57122d975dea4c` | yes |

Qwen2.5-VL-3B-Instruct (revision `66285546d2b821cf421d4f5eb2576359d3770cd3`) is downloaded by the `Dockerfile` at build time; nothing is downloaded at run time.
