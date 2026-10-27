# masks_v3: new-format instance segmentation (2026-10-27)

On Kaggle as private dataset `farhantahsinkhan/isu-masks-v3` (2026-10-27; files under `masks/`, same layout as `isu-masks-v2`).

`<stem>_mask.png`: uint8 class ids (instance_seg_class_map.json), 960x540, 1,030 scenes. Since 17 Oct the dataset's
instance_seg PNGs carry exact legend colours; scenes 00000-00029 were also re-rendered (scene_v4, dataset commits
6be3ace8, e9a8eb3c). Produced by `python Scripts/newseg_check.py build` from `Raw Dataset Collection/V1_newseg/instance_seg`
(downloaded 2026-10-27): exact colour match, every pixel of every scene matched a legend colour.

Compared with masks_v2 (`../newseg_check/`, sheets checked by eye): new is right where they disagree. Baby = the visible
baby (v2: the blanket); co-driver and rear belts labelled (v2 missed them, e.g. 00063, 00080); driver phone in the hand
(v2 and the old PNGs: fixed blob at the ear); suitcase found in scored scenes v2 missed (e.g. 00008). The blanket is now
background. Thresholds for this mask set: `../validity_v3/`.
