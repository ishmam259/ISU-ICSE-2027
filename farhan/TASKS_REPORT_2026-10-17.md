# Report to Ishmam: fourth task list (TEAM_UPDATE "v3e is ready for your check", 2026-10-15)

Branch `farhan/migration`. Rows in [`EXPERIMENTS.md`](EXPERIMENTS.md): E1.9-mask, E1.9-v3e, E1.9-v3e-noise50, E1.9-shirt;
`NOTES.md` in each kernel folder. Same method as E1.8: Qwen2.5-VL-3B fp32, all 1,060 labels, 3-vote jitter confirmation,
keep rule net ≥ 3, D− ≤ 2, ≥ 2 genuine; mask check v2 (`ruling="lev2026"`). All runs on Farhan's main Kaggle account.

## Headline

1. **v3e_div ties v3d_div on every number** (Qwen-3B 53 vs 51, confirmed net +1; both 60/60 mask check; equal SAM,
   KID, CLIP). It has more anti failures (18 vs 12) and fewer genuine belt flips (7 vs 11). **Recommendation: v3e_div as
   the candidate anyway**, because the manual review decides a tie and v3e removes the shirt defects you found in v3d_div.
   v3d_div stays the fallback.
2. **Grain is out.** v3e_noise50: 51 vs 51, confirmed net **−1**, it loses three of v3d_div's four genuine belt gains, mask
   check 59/60 (the same 00020 belt). Only KID improves (0.109).
3. **Your v3e shirt mask is clean on all 27 scored painted scenes** (face 0 px, ≤ 235 px outside the driver). Two problems
   on the unscored 1,000: sunlit side views paint the lap, and **no white shirt in URBAN scenes is painted** (143/143;
   COUNTRYSIDE 57/137): 355 painted, not ~425.
4. Paper: decoder note (3.6.1), your wrong-pose arm finding (3.6.4, checked by eye), candidate selection with E1.8 and E1.9
   (3.8.2).

## Task 1: v3e_div, v3e_noise50, v3d_div

| | **v3e_div** | v3e_noise50 | v3d_div (ref) |
|---|---|---|---|
| mask check v2 | **60/60** | 59/60 (00020 belt) | 60/60 |
| Qwen-3B fp32 | 53/60 | 51/60 | 51/60 |
| confirmed D+ / D− / net vs v3d_div | 2 / 1 / **+1** | 2 / 3 / **−1** | – |
| genuine / anti-only failing | 35 / 18 | 34 / 17 | 39 / 12 |
| genuine belt flips (scenes) | 7 | 4 | 11 |
| FID / KID | 119.8 / 0.114 | 119.8 / **0.109** | 119.3 / 0.113 |
| CLIP fixed-60 | 0.100 | 0.101 | 0.101 |
| ΔKID vs render | −0.023 | −0.028 | −0.024 |

v3e_div changed scenes: **00000** D+ baby + belt (genuine); **00008** D+ (anti); **00030** D− (your genuine belt gain lost);
00049 unconfirmed. 00048, one of the two scenes v3e newly paints, fails only as anti.
v3e_noise50 changed scenes: **00058** D+ phone (genuine); 00008 D+ (anti); **00027, 00030, 00047** D− (all v3d_div belt gains).

Your note "fewer belt flips can mean fewer *anti* belt flips": the split says no, the loss is in **genuine** belt flips
(11 → 7). The whole-shirt mask does not help the belt attack on 3B; it helps validity and the manual review.

Moondream: v3d_div scored 32 in one session and 55 in the other, on the same images. It's not repeatable across
sessions, as the protocol says.

## Task 2: v3e shirt audit (all 1,060, masks_v2)

| | v3e | v3d (E1.8-shirt) |
|---|---|---|
| scenes painted | 355 (27 scored) | 157 (25 scored) |
| outside driver, max | 235 px (0 scenes > 500) | 276 px |
| face | 0 px everywhere | 0 px |
| BLACK-label shirt painted | 0 | n/a |

- **Scored 27, by eye** (`Kernels/V1.9_shirt-audit-v3e/figures/scored_painted_*.jpg`, render | attacked | v3e output): the
  whole shirt with sleeves, neck capped, stops at the waist, belt visible, 00031/00048 painted. No half-painted shirt, red
  or magenta patch.
- **Lap painted** in sunlit side views (00251, 00369, 00843, 00564; milder in 00720, 00458, 00703, 00787, 00116): light
  jeans lit like the shirt, and the waist cap lies below the lap in that pose.
- **Unpainted white shirts: 200 of 555, all URBAN (143 of 143) or COUNTRYSIDE (57 of 137).** The seed needs a bright
  neutral torso (V > 120, S < 35), which those lightings never give. Since the label already says WHITE, a seed threshold
  relative to the scene's median brightness would fix it.
- The magenta/red misfires you saw on extended scenes can't come from the mask (it paints only the six dark
  SHIRT_COLOURS), so they come from the student or the camera/LED stage.

## Tasks 3 and 4: paper (`Report/evaluation_protocol.md`)

- 3.6.1: note on decoding the instance PNGs (palette decoder: no driver in 772 of 1,000 synthetic scenes; the label-aware
  decoder is the method).
- 3.6.4: the whole arm in the auxiliary channels is in the phone-at-ear pose in many `driver_phone: YES` scenes. I
  confirmed it by eye on your outline sheets. Consequences for mask checks and canny/depth conditioning.
- 3.8.2 (new): candidate selection order (validity incl. eye review > confirmed genuine failures > SAM > realism; raw 3B
  counts never on their own), with the v3d_noise50 and v3e cases.

## Note on the runs

The first push of the three task-1 kernels stuck for 4 h with empty logs: I pushed them about 10 min after creating the
two v3e datasets, before Kaggle had finished processing them. Farhan cancelled them, and the re-push ran normally (T1
0.94 h and 1.00 h, mask check 11 min). From now on I wait for the dataset to report "ready" before pushing.

## Open for your next plan

1. Your call: v3e_div (our recommendation) or v3d_div as the candidate.
2. Two fixes to the v3e mask before the full 1,060 folder: a relative seed threshold (URBAN/COUNTRYSIDE), and a waist cap
   for sunlit side views.
3. Find where the magenta/red patches on extended scenes come from (the student or the camera/LED stage), by checking
   v3e's full 1,060 output.
4. The belt attack doesn't grow with v3e on 3B (genuine belt flips 11 → 7). If the belt stays our main transferable
   attack (7B, Llama), it may need a darker shirt colour on belt scenes, not a larger mask.
