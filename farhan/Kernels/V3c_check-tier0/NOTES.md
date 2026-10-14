# v3c cross-check (a): our mask check (TEAM_UPDATE task 3a)

Kaggle CPU kernel `farhantahsinkhan/isu-v3c-check-tier0`, 2026-10-14. Ishmam's v3c seed-0 images
(`shared/v3c_seed0_60/`) and camera_v2, each checked against the untouched render with `Scripts/validity_check.py`
on masks_v2 (per object: edge_corr ≥ τ_edge and contrast_keep ≥ τ_contrast; AUC 0.986 on V0.3's edit ladder).

| | Mask check vs render | ΔKID vs render (90% CI) |
|---|---|---|
| camera_v2 | 60/60 pass | −0.0228 [−0.0285, −0.0170] |
| **v3c** | **34/60 pass** | −0.0201 [−0.0283, −0.0115] |

Failing object per scene (worst object; full numbers in `mask_check_v3c.json`):

| Object | Scenes | Reading |
|---|---|---|
| driver_phone | 03, 05, 07, 08, 14, 16, 22, 45, 47, 54, 57 | edge_corr 0.18–0.43: the phone region no longer has the render's edges (smeared into hand/face?). **Needs a look by eye** |
| suitcase | 10, 19, 21, 28, 35, 43, 49 | contrast_keep 0.03–0.49: the rear suitcase goes dark and blends into the seat. **Risk: `suitcase` is a fixed feature** |
| driver_seatbelt | 30, 37, 48 | contrast 0.17–0.24: v3c paints white shirts black, so the belt is dark on dark. Belt still visible by eye in 30/37 |
| driver | 27, 53, 55, 58 | same shirt recolouring (allowed by Lev's ruling) |
| cola_can | 23 | contrast 0.08 |

**Interpretation (for Ishmam's decision):** shirt and belt cases are probably allowed (clothing colour may change; belts
still visible), but our check was calibrated on small edits, not on repainting clothes. The suitcase and phone cases are
a validity risk: if those objects become hard to see, some of v3c's failures could come from objects disappearing rather
than from VLM errors. The genuine-vs-anti split of v3c's failures (task 3d, `isu-v3c-t1`) will show how many
failures sit on suitcase/phone features.

Crops (render | v3c) of the failing object, one scene per row:

![crops](figures/v3c_fail_crops.jpg)

First 12 scored scenes, v3c and camera_v2:

![v3c](figures/v3c.jpg)

![camera_v2](figures/camera_v2.jpg)
