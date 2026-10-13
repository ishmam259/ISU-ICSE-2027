# V1.0 shirt Tier-0 (E1.0-shirt-T0) — INVALID, parked

Kaggle kernel `farhantahsinkhan/isu-v1-0-shirt-tier0` (v2, CPU), 2026-10-13. Clothing-colour edit allowed by Lev's
ruling (2026-10-03): darken the driver's shirt next to the belt, belt untouched. Settings: strength 0.5 / 0.8 × belt
contrast floor 0.9 / 0.6. Tier-0 = fallback rate + paired-bootstrap ΔKID vs camera_v2 on the 60 paired scenes.

| Setting | Fallback | ΔKID vs camera_v2 (90% CI) |
|---|---|---|
| shirt 0.5, belt ≥ 0.9 | 10/60 (17%) | −0.0015 [−0.0023, −0.0006] |
| shirt 0.5, belt ≥ 0.6 | 5/60 (8%) | −0.0032 [−0.0049, −0.0016] |
| shirt 0.8, belt ≥ 0.9 | 9/60 (15%) | −0.0023 [−0.0039, −0.0008] |
| shirt 0.8, belt ≥ 0.6 | 8/60 (13%) | −0.0029 [−0.0050, −0.0012] |

**Verdict: invalid.** The numbers look good, but the images are wrong. There is no shirt mask, so the shirt was
guessed as driver pixels close in colour to the area next to the belt; that area also holds skin, arm and shadow.

- White shirt: dark blotches and streaks on the shirt and the arm, instead of a uniformly darker shirt.
- Dark shirt: the shirt barely changes, while the face and hair are darkened.

KID cannot see this. Retrying needs a real clothing mask (e.g. a clothes-segmentation model), not a colour guess.

## Close-up: camera_v2 (left) vs shirt 0.8, belt ≥ 0.6 (right)

![zoom](figures/zoom_camera_v2_vs_shirt_0.8.jpg)

## Contact sheets (first 12 scored scenes)

camera_v2 (reference):

![camera_v2](figures/camera_v2.jpg)

shirt 0.5, belt ≥ 0.6:

![shirt 0.5 belt 0.6](figures/v10_shirt_0.5_belt0.6.jpg)

shirt 0.8, belt ≥ 0.6:

![shirt 0.8 belt 0.6](figures/v10_shirt_0.8_belt0.6.jpg)

shirt 0.5, belt ≥ 0.9: [figures/v10_shirt_0.5_belt0.9.jpg](figures/v10_shirt_0.5_belt0.9.jpg) ·
shirt 0.8, belt ≥ 0.9: [figures/v10_shirt_0.8_belt0.9.jpg](figures/v10_shirt_0.8_belt0.9.jpg)
