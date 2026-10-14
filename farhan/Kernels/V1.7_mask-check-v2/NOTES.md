# V1.7 mask check v2 (TEAM_UPDATE task 2, Lev's ruling)

Kaggle CPU kernel `farhantahsinkhan/isu-mask-check-v2` (COMPLETE; https://www.kaggle.com/code/farhantahsinkhan/isu-mask-check-v2),
output in `Processed Dataset/tier0_v1/kaggle_isu-mask-check-v2/` (per-scene per-object numbers for both rulings in the
JSONs). Each generator is checked against the untouched render, 60 paired scenes.

## Results (`summarize.py`)
| generator | old v1 rule | lev2026 | dKID vs render |
|---|---|---|---|
| camera_v2 | 60/60 | 60/60 | -0.0228 |
| v3c | 34/60 | **50/60** | -0.0201 |
| v3cA_div | 37/60 | 49/60 | -0.0227 |
| v3d_div | 46/60 | **60/60** | -0.0241 |

Failing objects under lev2026 (scenes):
| generator | driver | driver_seatbelt | suitcase | cola_can | others |
|---|---|---|---|---|---|
| camera_v2 | 0 | 0 | 0 | 0 | 0 |
| v3c | 2 (05, 58) | 0 | 7 (10, 19, 21, 28, 35, 43, 49) | 2 (23, 58) | 0 |
| v3cA_div | 2 (05, 58) | 0 | 9 (10, 19, 21, 22, 28, 35, 43, 44, 49) | 0 | 0 |
| v3d_div | 0 | 0 | 0 | 0 | 0 |

Under the old rule the worst objects were driver_phone 11/11/10 (false alarms, see below), suitcase 7/8/0, driver 4/3/2,
driver_seatbelt 3/1/2 (v3c / v3cA_div / v3d_div). v3c: 26 flagged scenes under the old rule, 10 under the new one (suitcase camouflage 7, driver 05/58, can 23/58; scene 58 counted once).
The belt never fails under the new rule (visible against its new surroundings in all 60, all generators).
Remaining flags to look at by eye: v3c/v3cA_div driver 00005 and 00058 (silhouette edge_corr below 0.59 vs the render),
cola_can 00023 in v3c. v3d_div is clean on every object. Caveat: the belt test cannot separate a clean paint-over from a
shirt recolour (see below), and driver_phone is not checked at all, so "60/60" means "no object lost structure that the
masks can see", not a phone guarantee.

## What changed (Scripts/validity_check.py, documented in its header)
`check(..., ruling="lev2026")` is the new default; `ruling="v1"` reproduces the old rule (calibrate uses v1, so
tau_edge 0.59 / tau_contrast 0.18 and AUC 0.986 are unchanged). Other objects keep the v1 rule.
- driver: edge_corr on a band around the silhouette only (dilate 6 minus erode 6), no contrast test.
- driver_seatbelt: visibility in the generated image with absolute thresholds: per 24-row band, >= 25% of the ring
  pixels (dilate 4 minus dilate 1) differ from the nearest belt pixel by >= 20 RGB; pass if >= 50% of bands visible,
  plus a loose edge_corr >= 0.3 net. Not relative to the render.
- driver_phone: skipped (see below).
- Scripts/tier0_v1.py: `--validity` now stores per-scene per-object results for both rulings (validity_objects,
  validity_v1_fail).

## Phone finding
Not an id-mapping bug: 15 = driver_phone in the legend, colour_table.json, validity_check and targeted.py, and the decoded
raw colour at exposure 2.0 matches. The organisers' instance_seg itself puts the phone label on a phone-at-the-ear
blob in every scene (bbox x 626-667, y 211-287 in 34 of 39 YES paired scenes). It is on the phone only when the render
also has the phone at the ear (00006, 00009); in lap/hand scenes (00008, 00047, 00054, ...) it lies on the neck/chin and
the real phone pixels are labelled `driver`. That is why the crops showed the neck and why 11 v3c scenes failed on
driver_phone (edge_corr on skin). Figure: figures/phone_mask_vs_render.jpg.

## Local sanity checks (7-8 scenes, not the full run)
- 00027/30/37/53 v3c driver/belt flags that were shirt recolours now pass; v3c 00008 (phone flag) passes.
- Belt visibility: untouched renders 0.75-0.93, v3c/v3d 0.63-1.0, renders darkened to 25% 0.38-0.85.
- Remaining weakness: a flat paint-over of the belt (V0.3 `belt_to_shirt`) is caught in only 1 of 7 scenes once edge
  contrast is no longer compared with the render; eyeball belts. Shifted driver/belt (8 px) is still caught.
- suitcase and cola_can keep the v1 rule (fixed features), so v3c camouflage flags stay.

## Results (Kaggle CPU `farhantahsinkhan/isu-mask-check-v2`, 2026-10-14; ref = untouched render)

| Generator | v1 rule | **lev2026 rule** | ΔKID vs render |
|---|---|---|---|
| camera_v2 | 60/60 | **60/60** | −0.0228 |
| v3c | 34/60 | **50/60** | −0.0201 |
| v3cA_div | 37/60 | **49/60** | −0.0227 |
| **v3d_div** | 46/60 | **60/60** | −0.0241 |

Remaining lev2026 failures (object: scenes):
- v3c: suitcase 00010, 00019, 00021, 00028, 00035, 00043, 00049; driver 00005, 00058; cola_can 00023, 00058
- v3cA_div: suitcase 00010, 00019, 00021, 00022, 00028, 00035, 00043, 00044, 00049; driver 00005, 00058
- v3d_div, camera_v2: none

v1-rule worst objects (for comparison): v3c phone 11, suitcase 7, driver 4, belt 3, can 1; v3cA_div phone 11, suitcase 8,
driver 3, belt 1; v3d_div phone 10, belt 2, driver 2 (all phone/belt/driver flags are the phone-mask artefact or
allowed shirt recolouring).

**Reading:** v3d_div passes on every scene: Ishmam's protected suitcase removed every suitcase failure. v3c/v3cA_div keep
7–9 suitcase failures (the suitcase camouflage, confirmed invalid). The remaining driver flags in 00005/00058 should be
looked at by eye. Caveat (see above): the lev2026 belt rule is loose (catches 1/7 flat belt paint-overs) and the phone
is skipped, so belts and phones need an eye check on any new generator.
