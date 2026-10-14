# V1.8 shirt-mask audit (TEAM_UPDATE third list, task 2)

Kaggle CPU kernel `nasreenakhter229/isu-v18-shirt-audit` (COMPLETE, 4 min), script `Scripts/shirt_audit.py`.
For all 1,060 renders: Ishmam's `attack_dark_shirt` (`track_a/sim2real/attacks.py`, default colour (28, 28, 32)), painted
region = pixels changed by more than 6 levels, compared with our masks_v2 driver (1) + driver belt (5), dilated 2 px.
- `out_px`: painted outside driver + belt
- `warm_px`: painted pixels that were warm in the render, (R − B) / mean > 0.07, i.e. skin (arms, neck, chin)
- `head_px`: painted pixels in the top 22% of the driver's bounding box (face, hair)

## Numbers (`output/shirt_audit/shirt_audit.json`)
| | value |
|---|---|
| scenes painted (light shirt found) | 157 / 1,060 (903 skipped: driver already dark) |
| scored 60 painted | 25 (00000, 03, 05, 07, 08, 12, 13, 14, 16, 22, 25, 27, 28, 30, 35, 36, 37, 38, 45, 47, 50, 53, 54, 55, 57) |
| painted px per scene, p50 / p95 / max | 12,331 / 31,881 / 33,508 |
| **outside the driver**, p50 / p95 / max | 73 / 195 / 276 px; 0 scenes over 500 px |
| **face / head** | **0 px in every scene** |
| **warm (skin) pixels**, p50 / p95 / max | 845 / 2,231 / 2,898 px; **105 of 157 scenes over 500 px**, 24 of the 25 scored |

## By eye (`figures/worst_scenes.jpg`, 12 worst; close-up `figures/close_00661_00707_00211.jpg`)
- **The face is never touched**, and spill outside the driver is only a thin edge (≤ 276 px). Ishmam's warmth test works for faces.
- **The lit near arm is painted dark in most worst scenes** (00661, 00707, 00992, 00485, 00961, 00231): it turns the
  t-shirt into a long sleeve. Clothing type may change (Lev), so a sleeve is allowed in principle, **but the edit is
  patchy**: a pale strip of skin stays along the arm's inner edge, the chin/neck line gets a dark rim, and a white patch of
  shirt stays below the belt. These read as artefacts, not as a garment.
- **Other spill:** in 00211, 00137, 00867, 00645 (bright, sunlit scenes) the thighs and jeans are painted too, and the shirt
  ends up blotchy (half white, half black).
- The belt itself is untouched and stays visible in all 12.

## Verdict
The shirt mask is **safe for faces and stays on the driver**, but it **paints skin on the arms and neck in 105/157
scenes** (24 of the 25 scored ones), with patchy edges in about half the worst cases. Not a validity problem under Lev's
ruling (clothing may change, nothing fixed moves), but a realism / manual-review risk now that the images are reviewed
by hand. Suggested fixes for Ishmam's generator: (1) either paint the whole arm as a sleeve on purpose (fill the arm
region up to the wrist) or exclude it fully, instead of thresholding per pixel; (2) cap the neck rim with the head box;
(3) stop below the belt-crossing at the waist so jeans are not darkened.

Caveat: this audits the attack on the render (the student's input / the teacher's input), not v3d's final output; the
student may smooth part of the patchiness. Check v3d_noise50's 25 painted scored scenes by eye before the manual review.
