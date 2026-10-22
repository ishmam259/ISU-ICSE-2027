# V1.10_shirt-colour-belt (E1.10, fifth task list task 1)

Question (Ishmam, TEAM_UPDATE 2026-10-18): does one shirt colour give clearly more *genuine* belt flips than v3e's
per-scene random pick? Attack only (`attack_dark_shirt_v3e`, lap-fix commit 5624aa4, masks_v2), no generator.

**Scope changed from the task:** after the 2026-10-22 rule only real photos 00000-00029 may be used. Of their 10 belt
scenes only 4 have a white shirt (00000, 00003, 00025, 00027); the other 6 are already black and are not painted. Four
scenes cannot separate colours, so (Farhan, 2026-10-22) 40 synthetic white-shirt belt scenes (fixed sample, seed
20261022, from 231 that the attack paints) are added and scored against the **label**, as the final failure rate is.

Variants: render, pick, c0_charcoal (28,28,32), c1_navy (25,30,55), c2_grey (55,55,58), c3_maroon (60,22,26),
c4_olive (48,52,30), c5_green (22,44,32), black (10,10,12). Belt flip = belt answer differs from the reference (real-photo
answer for scored scenes, label for synthetic) in >= 2 of 3 copies (image + 2 jitters, +-1 LSB).

Build: `python Kernels/V1.10_shirt-colour-belt/build.py` → `push/`. Smoke: `ISU_SMOKE=1` (paint + sheets, no VLM),
local, 44/44 scenes painted. Local smoke sheets: `smoke/` (not in git).

By eye on the smoke torso sheet (scored 4): painting clean, belt in place; **maroon reads clearly red** on 00000 and
00027 (supports the red-patch suspicion); black hides the belt most; a thin light rim stays along the belt edge in 00000
for every colour.
