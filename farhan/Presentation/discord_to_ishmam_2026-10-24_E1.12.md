# Discord message to Ishmam (2026-10-24, E1.12)

T1 on your 0–29 sets is done (E1.12). **Recommendation: keep v3e_t015.**

- **Qwen-3B fp32 is a tie:** v3e_t015 gets 24/30 and v3e_t035 gets 25/30. They differ on 3 scenes (00000, plus 00021 and 00022), and none of the 3 survives the 3-vote jitter check, so nothing is confirmed either way. Of v3e_t015's 24 failures, 19 are genuine and 5 are anti.
- **Validity decides it:** v3e_t015 passes mask check v2 on all 30 scenes. v3e_t035 fails 5: the suitcase in 00002, 00019 and 00028, the cola can in 00026, and the driver outline in 00000. 4 of t035's 25 failures are in those rejected scenes, so on valid scenes it's 24 vs 21.
- **Realism agrees:** KID is 0.108 vs 0.114 and CLIP is 0.0995 vs 0.0985, matching your numbers. Moondream (guardrail only) is 23 vs 27.
- **Caveats:**
  - t035 has the camera blur on.
  - E1.10 is not applied: black on belt scenes would touch 00003, 00025 and 00027.
  - It's one seed. The second seed at 0.15 would confirm it.
- **Repo:**
  - Notes: `farhan/Kernels/V1.12_v3e-t015-check/NOTES.md`.
  - E1.10 is now on main too (`farhan/Kernels/V1.10_shirt-colour-belt/`); it was only on my branch before.
  - Paper 3.8.2/3.8.3 updated for the new candidate.
- **Open:** the other-family judges haven't scored v3e_t015 yet. Worth running your 19-judge set on it?
