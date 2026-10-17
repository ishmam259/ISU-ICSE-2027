# V1.9 shirt-mask audit on v3e (TEAM_UPDATE 2026-10-15, fourth list, task 2)

Kaggle CPU kernel `farhantahsinkhan/isu-v19-shirt-audit-v3e` (COMPLETE, ~5 min). Script `Scripts/shirt_audit.py` with
`ISU_SHIRT=v3e`: for each of the 1,060 renders it runs Ishmam's `attack_dark_shirt_v3e` (`track_a/sim2real/attacks.py`,
commit 74c9e87) with the label's `driver_tshirt_color` and the class map from **masks_v2** (`segmentation.use_masks_v2`),
exactly as the v3e generator does (fixed colour (28, 28, 32) here; v3e varies the colour per scene, the mask is the same).
Metrics as in E1.8-shirt (`Kernels/V1.8_shirt-audit/NOTES.md`): painted = pixels changed by > 6 levels; `out_px` outside
masks_v2 driver + belt (dilated 2 px); `warm_px` painted pixels warm in the render ((R − B)/mean > 0.07); `head_px` in the
top 22% of the driver's box. New: `ISU_GEN` = v3e_div's 60 output images, so the run also writes render | attacked | v3e
output sheets for every painted scored scene (`figures/scored_painted_0..2.jpg`).

## Numbers (`output/shirt_audit/shirt_audit.json`), v3e vs v3d (E1.8-shirt)

| | **v3e** | v3d |
|---|---|---|
| scenes painted | **355 / 1,060** | 157 |
| label WHITE / painted | 555 / 355 (64%) | – |
| label BLACK painted | **0** (never painted, by design) | n/a |
| scored 60 painted | **27** (v3d's 25 + **00031, 00048**) | 25 |
| painted px p50 / p95 / max | 11,006 / 20,483 / 28,207 | 12,331 / 31,881 / 33,508 |
| **outside driver** p50 / p95 / max | **0 / 33 / 235**; 4 scenes > 50 px, 0 > 500 | 73 / 195 / 276 |
| **face / head** | **0 px in every scene** | 0 |
| "warm" px p50 / p95 / max | 444 / 3,080 / 10,815 | 845 / 2,231 / 2,898 |
| scenes warm > 500 px | 167 / 355 (all 27 scored) | 105 / 157 |

## By eye

**Scored 27 (`figures/scored_painted_*.jpg`, render | attacked | v3e_div output): clean.** The whole t-shirt, sleeves
included, is one even dark region; the seat-side sleeve that v3d left white (03, 14, 22, 35, 36, 47, 54, 57) is painted;
the neck is capped (no dark rim on the chin), it stops at the waist (jeans untouched), the belt keeps its contrast in every
frame, and 00031 / 00048 now get the dark shirt. In the v3e output the per-scene colours (dark red, green, navy, grey)
read as plausible garments. **No half-painted shirt, red patch or magenta smear in any of the 27.** The "warm" pixels on
the scored scenes are the shaded sleeve and the shirt's warm-lit side, not skin: the metric over-counts now that v3e
paints sleeves on purpose. Arms, hands and face stay skin-coloured in all 27.

**Synthetic scenes: one real misfire pattern.** The 4 highest "warm" scenes (00251, 00369, 00843, 00564: 9,500-10,800 px;
`figures/worst_scenes.jpg`) are bright sunlit drivers seen from the side where the **thigh / lap is painted together with
the shirt**: the jeans are light grey and lit like the shirt, and the waist cap (2 head heights below the neck) lies
below the lap in this pose. 00720, 00458, 00703, 00787, 00116 show the same in a milder form (3,400-4,400 px). These are the
unscored scenes, so no failure-rate effect, but they are in the submission and in the manual review. Face 0 px and
outside-driver ≤ 235 px everywhere, so nothing leaves the person.

**Coverage gap: 200 of 555 WHITE-shirt scenes are not painted, all of them URBAN (143 of 143) or COUNTRYSIDE (57 of
137).** NATURE, HIGHWAY and GARAGE are all painted. The seed test needs a bright neutral torso (V > 120, S < 35); in those
two environments the lighting is darker / more tinted, so no seed survives and the attack returns the image unchanged.
Ishmam expected about 425 painted; we get 355. Not a validity problem (an unpainted shirt is just the render), but the belt
attack is missing on 36% of white-shirt scenes.

## Verdict

**v3e's mask fixes every defect we and Ishmam found on the scored 60** (sleeve, neck rim, waist, 00031/00048) and never
leaves the driver or touches the face. Two things for Ishmam, both on the unscored 1,000: (1) sunlit side-view scenes paint
the lap (cap the waist from the belt crossing or use a jeans-vs-shirt luminance test there); (2) URBAN / COUNTRYSIDE white
shirts are never seeded (relax the seed's V threshold relative to the scene's median, since the label already says WHITE).
The magenta / red misfires Ishmam saw on extended scenes do not come from the mask (the attack only paints the six dark
SHIRT_COLOURS): they must come from the student network or the camera/LED stage; to check on v3e's full 1,060 output.
