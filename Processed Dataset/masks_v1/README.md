# masks_v1 — decoded instance masks (Track A)

Produced by `Scripts/seg_decode.py` (+ `seg_colour_table.py`, `seg_refit.py`) from
`Raw Dataset Collection/V0/base/instance_seg/`. Gitignored outputs (`*_mask.png`) can be regenerated:

```bash
cd Scripts && ../.venv/Scripts/python.exe seg_colour_table.py
cd .. && .venv/Scripts/python.exe -I Scripts/seg_decode.py decode
```

`<stem>_mask.png`: uint8 class id per pixel (ids = `instance_seg/instance_seg_class_map.json`: 0 background, 1 driver,
2–4 passengers, 5–8 seat belts, 9 phone_codriver, 10 cola_bottle, 11 cola_can, 12 suitcase, 13 baby_seat, 14 baby,
15 driver_phone, 16 seat, 17 car_interior, 18 exterior).

## Why a decoder is needed

The instance-seg PNGs are the legend colours rendered through Blender's colour management at the scene's
`exposure_compensation`, then anti-aliased: 900–4,700 distinct colours per image, none equal to the legend. The colour
of a class depends only on the exposure (identical between scenes with the same exposure).

## Method

1. **Colour table** (`colour_table.json`): at the three common exposures (1.1: 547 scenes, 2.0: 41, 0.0: 22) each
   class's colour is the plateau colour (≥ 25 px) whose presence across scenes best matches the label (F1). Other
   exposures: piecewise-linear interpolation (error on always-present classes: median 0.5, max 1.9 levels).
2. **Per image**: always-present classes snap to their largest nearby plateau; a labelled class not found takes the
   nearest unexplained plateau; each pixel gets the nearest class colour **among classes the label allows** (labels are
   an input of the starter-kit `translate()`, so this is legitimate). Driver belt vs cola bottle (same colour) split by
   image side.
3. Exact speed-up: classify each distinct colour once and map back (verified identical to per-pixel, 0/518,400 pixels
   differ on 3 scenes).

## Quality (see `decode_summary.json`)

- Label-constrained, object found when labelled, all 1,060 scenes: **95.8%** (4,468/4,666). **60 scored scenes: 168/172; the 4
  misses are exactly the 4 cola bottles.** Per class: driver belt, phones, baby seat, baby, cola can, co-driver, rear-left
  passenger and belts 100%; suitcase 530/533; rear-right passenger 499/508; cola bottle 79/133; rear-right belt 132/264.
- Without labels, presence agreement is ~91% because several classes become nearly the same colour after tone mapping
  (baby_seat ≈ car_interior, suitcase ≈ exterior, cola_bottle ≈ seat at exposure 2.0). Colour alone cannot separate
  them, so **always decode with labels**.
- Eyeballed overlays on 20 scenes (`overlay_check_*.jpg`): drivers, belts, baby seats, suitcases, rear passengers correct.

## Known limitations

- **cola_bottle at exposure 2.0** (the 60 scored scenes, 4 of which have a bottle): its colour equals the seat colour, so
  no mask. Protect the co-driver seat region instead and rely on SAM + eyeball checks (PLAN V0 §3.4).
- **rear_right_seatbelt**: found in about half the labelled scenes; usually hidden behind the passenger (few or no
  pixels). Not in the 60 scored scenes.
- Thin anti-aliased edges: count only pixels within 6 colour levels of the class colour when measuring areas.
