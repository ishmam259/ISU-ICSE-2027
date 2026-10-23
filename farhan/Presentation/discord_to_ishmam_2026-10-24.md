# Discord messages to Ishmam (2026-10-24)

## Message 1: E1.10 shirt colour

Shirt-colour test (E1.10) is done. Belt flips on 40 synthetic white-shirt belt scenes (Qwen-3B fp32, 3-vote, vs label): render 5, v3e pick 8, black 12, green 12, charcoal 11, grey 10, olive 9, maroon 8, navy 7. Black never loses a scene to the pick (+4/−0). Maroon adds nothing and reads red by eye. Recommendation: use black (10,10,12) on belt scenes, drop maroon from SHIRT_COLOURS, keep the random colours elsewhere for diversity. It's 4 scenes out of 40, so it shows the direction, not proof. Of the 4 usable scored scenes only 00000 flips. Details: `farhan/Kernels/V1.10_shirt-colour-belt/NOTES.md`.

## Message 2: the three tasks (E1.11)

Done on my side, all on real photos 0–29 only:

1. **Withheld scenes moved out.** Scenes 30–59 are out of my local data (1,030 scenes left, nothing deleted) and out of both Kaggle datasets: new versions of `isu-challenge-base-v0` and `isu-masks-v2`. Older versions still contain them, so use the latest version. The prompt from 1,030 labels is identical to the one from 1,060.
2. **camera_v2 refit on 0–29.** Realism on those 30: R_win 14/16 (half-A fit: 10/16), KID 0.1164 (0.1168). The old fit is kept as `camera_v2_halfA` for reproducing earlier numbers.
3. **Mask-check thresholds recalibrated** (30 paired + 50 synthetic scenes): edge 0.59 → 0.62, contrast unchanged at 0.18; catches 87.6% of invalid edits with 1.9% false flags, AUC 0.985. Essentially unchanged.
4. **Regression on 0–29: PASS.** The eval template on the new 1,030-scene dataset reproduces the expected flags exactly (identity 26/30, camera_v2_halfA 26/30, SAM 0.2490; 20 min on Kaggle).

Logged as E1.11. Ready for your new candidate's T1 on 0–29 once you post the images.
