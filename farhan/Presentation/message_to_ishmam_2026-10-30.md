Hi Ishmam, all four tasks from your 28/30 Oct list are done (branch `farhan/migration`, merged into main).

**1. E1.13 on the new renders + seed1 (E1.13b, one Kaggle session, reference = old-render e110)**

| | Qwen-3B /30 | confirmed net | genuine / anti | KID | FID | mask check (masks_v3) | belt gate |
|---|---|---|---|---|---|---|---|
| e110 v4 | 26 (ref 25) | −1 (D+ 00018 phone; D− 00006, 00027) | 19 / 7 | 0.1011 | 123.5 | 26/30 | 1 fail of 10 (00026) |
| **seed1** | 25 (ref 25) | **+1** (D+ 00017, 00018; D− 00006) | **22 / 3** | **0.1001** | **121.6** | 27/30 | 3 of 458 belt scenes, 0 of the 10 in 0-29 |

- Every mask-check flag is false by eye (`Kernels/V1.13b_e110-v4-check/flagged_sheet.jpg`).
- Copy check: max SSIM 0.438 (v4) and 0.441 (seed1); the renders reach 0.378; the limit is 0.75.
- My 25/30 for seed1 against your 28/30 is within Qwen noise.
- The 00027 belt gain from E1.13 is gone, because the 00027 render itself changed.
- The SAM numbers in this run compare against the old renders, so I haven't quoted them.
- **I agree with seed1 as the candidate.**

**2. 1,000-scene eyeball (seed1).** I looked at the flagged scenes (driver belt 69, suitcase 24, baby seat 10, rear-left passenger 4, rear-left belt 2, co-driver belt 2). I found no structural change. Sheets: `Processed Dataset/belt_vis_v1/worst12_seed1.jpg` and `seed1_nonbelt_flags.jpg`.

**3. Belt gate.** It's in `farhan/Scripts/belt_visibility.py`.
- Measure: ΔE76 between the median Lab colour of the belt (masks_v3) and of a ring of shirt pixels around it.
- Floor: **ΔE 1.22**, the lowest of the six real black-shirt belts in 0-29. I hand-traced those belts because the masks don't fit the real pose; you can check them in `real_belts_traced.jpg`.
- A scene passes if ΔE ≥ 1.22 or ΔE ≥ the untouched render's own ΔE. 57 of the 458 renders are already below the floor.
- A variant passes when it has no more gate failures than the candidate (seed1: 3).
- Usage: `python Scripts/belt_visibility.py score <dir_of_pngs> --out f.json`.

**4. Paper.** Updated `Report/evaluation_protocol.md`:
- 3.0, points 8 and 9: held-out fitting, with F1 and the camera/LED refit as the negative examples, and the belt gate.
- 3.6.6: the belt gate.
- 3.8.2: E1.13b and the seed1 choice.
- 3.8.3: the 8-judge new-render panel.
