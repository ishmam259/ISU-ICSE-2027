# V1.7 mask check v2 (TEAM_UPDATE task 2, Lev's ruling)

STATUS 2026-10-14: code changed and tested on a handful of images; Kaggle CPU kernel `farhantahsinkhan/isu-mask-check-v2`
pushed (https://www.kaggle.com/code/farhantahsinkhan/isu-mask-check-v2), still RUNNING when this note was written.
Pass counts and the per-object fail table are NOT yet filled in. To finish:
  kaggle kernels output farhantahsinkhan/isu-mask-check-v2 -p "Processed Dataset/tier0_v1/kaggle_isu-mask-check-v2" -o
  .venv/Scripts/python Kernels/V1.7_mask-check-v2/summarize.py
(prints pass counts old v1 rule vs lev2026 per generator, and the per-object fail table). Old v3c baseline: 34/60 pass
(Processed Dataset/tier0_v1/kaggle_isu-v3c-check-tier0/tier0/v3c.json, 26 flags).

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
