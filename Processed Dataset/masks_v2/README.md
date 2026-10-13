# masks_v2 — decoded instance masks, driver/baby-seat fix (2026-10-13)

`<stem>_mask.png`: uint8 class ids (instance_seg_class_map.json), 960×540, all 1,060 scenes. Produced by
`python Scripts/seg_decode.py decode` (Scripts/seg_decode.py at the commit that adds this README). Gitignored; on Kaggle
as dataset `isu-masks-v2`.

## What changed vs masks_v1
masks_v1 confused the **driver** with the **baby seat** (their colours are close after tone mapping): in scenes with a
baby seat the decoder snapped "driver" to the largest nearby colour plateau, often the baby seat, and a missing class
(usually the belt) then took the real driver. Two fixes in `seg_decode.py`:
1. `self_calibrate`: driver candidates are ranked by their **right-half pixels** (the driver always sits image-right).
2. `decode`: a colour plateau decoded as driver whose pixels are **centred on the left 42%** becomes the baby seat when
   the label has one.

Effect: **450/1,060 scenes changed** (the planner review had found 61 via the belt rule; most swaps had no belt and were
invisible to it), **14 of the 60 scored scenes**: 00009, 36, 37, 42, 45, 46, 48, 50, 51, 52, 53, 55, 56, 59. Scenes
without a baby seat are pixel-identical to v1.

## Checks (`sanity_report.json`)
- belt px ≤ 0.3 × driver px; labelled baby seat ≥ 3,000 px; driver centroid on the right half: **0 violations / 1,060**.
- Eyeballed: overlays of all 60 scored scenes (`scored_overlays_{0..3}.jpg`, red driver, yellow belt, blue baby seat,
  cyan baby, green phone, magenta suitcase) and v1-vs-v2 comparisons (`compare_v1_v2.jpg`). Driver correct in 60/60.

## Known limitations
- The outer edge of the red baby-seat shell is partly unlabelled in some scenes (e.g. 00009, 00013, 00045).
- The masks_v1 README said the cola bottle cannot be masked at exposure 2.0; 00000, 02, 23, 26 do carry 2.4–2.7k px of
  class 10 and look right. The co-driver seat region should still be protected as a whole.
