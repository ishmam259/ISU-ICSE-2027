# For Ishmam: paste this into your Claude Code (repo root of ISU-ICSE-2027)

```text
Farhan needs the images of our new Track A candidate to run his T1 check (Qwen-3B fp32, 3-vote flip confirmation,
genuine/anti split, mask check v2) on scenes 0-29. Please prepare them as follows. Do not touch anything under farhan/.

Rule: scenes sample_00030 to sample_00059 are withheld (starter-kit PR 9). Do not generate, copy or score them.
Only sample_00000 to sample_00029 go into the folders below.

1. Build the 30 scored images for two sets, seed 0, from the current track_a/sim2real code:
   a. the new candidate: student refit on real photos 0-29, teacher strength 0.15, camera blur off
      (the "new candidate" in TEAM_UPDATE 2026-10-23; 24/30, KID 0.108, SAM 0.593);
   b. the reference: the same refit with teacher strength 0.35 (27/30, SAM 0.530), so the T1 compares the two
      teachers on the same pipeline.
   If the second seed at 0.15 is already trained, add it as a third set.
2. Save each set as shared/<name>_seed0_30/sample_000XX.png (30 files, 960x540 RGB, the generator's direct output,
   named <stem>.png with no _sim suffix). Suggested names: v3e_t015_seed0_30 and v3e_t035_seed0_30.
3. In each folder add a short README.md with: the exact make_submission command, the git commit hash of the code,
   the student checkpoint file name and its sha256, the teacher strength, the training seed, the shirt colours used,
   and the official evaluator numbers you already have on 0-29 (failure, KID, FID, SAM IoU).
4. Check: each folder has exactly 30 PNGs, all stems below sample_00030, all 960x540.
5. Commit with a message like "Images for Farhan's T1 on 0-29: <names>" and push to main. Then add a short note
   to TEAM_UPDATE.md for Farhan saying the folders are ready and which one is the candidate.

Also worth deciding before the rebuild (Farhan's E1.10 result, farhan/Kernels/V1.10_shirt-colour-belt/NOTES.md):
black (10,10,12) on belt scenes gave the most belt flips (12/40 vs 8 for the per-scene pick) and maroon added
nothing. If you switch the belt-scene shirt to black or drop maroon, say so in the README of the set that uses it.
```
