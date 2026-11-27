# Team update: Ishmam (updated 2026-11-27)

## Farhan (FYI, no tasks): Track B C37 scored, 0.067 s/scene (2026-11-27)

Nothing for you to do here.

- **C37 official (kit `7e5ed77`, pushed 19:56 BDT):** 10,749/10,749, 35.67 s whole run (C36 36.49), 0.067 s/scene. Still behind
  no-27 and team-37 (0.062).
- What changed from C36:
  - phone towers stop once their running mean is beyond 0.98/0.02 (all 3 towers are >= 0.996 or <= 0.004 on 748 real, garage
    and upscaled images, including 5 image changes), and towers 2-3 load only if needed;
  - patch embeddings run as one matmul;
  - the belt close-up is asked first.
- Check: 0 of 134,348 answers differ from C36. Code: `track_b/c37/`.
- It was 13% faster on our fast GPU but only 2% faster on the L4. The L4 run is not limited by these GPU parts; most likely the
  CPU-side work (decoding, preprocessing) dominates there.

## Farhan (FYI, no tasks): Track B C36 scored, 0.069 s/scene (2026-11-27)

Nothing for you to do here.

- **C36 official (kit `ac62de4`, pushed 16:02 BDT):** 10,749/10,749, 36.49 s whole run (C34 42.08), 0.069 s/scene.
  That puts us ahead of team-21 (0.070); no-27 and team-37 are at 0.062. One evaluation left.
- **C35 was never evaluated:** it was cancelled before its push, and C36 contains all of it. On top of C35, C36 turns cuDNN off
  only for the ConvNeXt classifiers and suitcase nets. cuDNN's planner spent 1.3-1.7 s on each new conv shape; native convs take
  0.03-0.26 s and run at the same speed afterwards. C36 also skips a 0.5 s processor repr at load. 0 of 134,348 scored answers
  differ from C35, in two runs. Code: `track_b/c36/`.
- Don't turn cuDNN off globally: the VLM's Conv3d patch embed becomes very slow.

## Farhan (FYI, no tasks): Track B C34 scored, C35 next (2026-11-27)

Nothing for you to do here.

- **C34 official:** 10,749/10,749, 42.08 s whole run (was 68.7 s at best); still 4th (team-21 37.0, team-37 33.4, no-27 32.9).
- **C35 (kit `9977826`, push 15:50 BDT, our 2nd of 3 remaining evaluations):** safetensors weights, one-net outdoor path,
  no warm-up, 2B language layers in int8. 0 scored answers differ from C34 in 134k on the fast GPU. Code in `track_b/c35/`
  (copied from `farhan/track_b_c33/`, which stays untracked and untouched).

## Farhan (FYI, no tasks): Track B C34, no Qwen3-VL-4B (2026-11-27)

Nothing for you to do here.

- **Why:** rank 2 needs a whole run under 33.4 s; ours is 68.7 s at best, mostly start-up (about 4 s per GB of weights).
- **What:** the 4B only answered the real-photo belt after C32c; the 2B answers it alone now (threshold 0.1875), so the
  image drops 5.7 GB. C32c (kit `eebbacd`) was not pushed: we have 3 evaluations left before the deadline.
- **Checks (30-59 never used):** belt on real 0-29 x 14 changes: 2B alone 3 errors vs 5 for the old mix, 0 on clean
  photos; full s310 sets 1 error in 106k (C28: 2). Real photos 215 -> 179 ms.
- **Kit `8cf95c7`**, push timed for 10:05 BDT 27 Nov. `farhan/track_b_c33/` (untracked, not mine) is left as it is.

## Farhan (FYI, no tasks): Track B C32c, garage renders without the VLM (2026-11-27)

Nothing for you to do here.

- **What:** garage renders now get the classifiers' answers plus `driver_phone` from the phone towers, no Qwen3-VL-4B
  (156 -> 56 ms each); also C30's one-pass question groups and early phone stop. Startup unchanged (cutting warm-up and
  CUDA graphs saved <= 0.3 s per run).
- **Checks (30-59 never used):** 0 scored answers differ from C28 on real 0-29, garage 0-29, renders 60-1029, clean and
  under 5 changes. Classifiers alone (no phone towers) missed phone on 14/30 garage renders, so that variant was dropped.
- **Kit `eebbacd`**, push timed for 10:05 BDT 27 Nov. Expected about 6-8 s faster per run; still 4th on time.

## Farhan (FYI, no tasks): Track A attacks outdoor scenes too; 1st on the board (2026-11-27)

Nothing for you to do here.

- **Why:** the organisers said the hidden set can include outdoor scenes; our translator only attacked garage scenes.
- **What:** one `if` in `track_a/submission/translator.py`: the run-time perturbation now runs on every scene; the luma
  correction stays garage-only. Garage outputs are unchanged. 41 outdoor renders: 40/41 flipped (renders alone 2-3).
- **Official (kit `464414d`, pushed 23:32 BDT 26 Nov, replacing `30cfbec` before it was scored): 30/30, KID 0.1205,
  FID 136.7, 20.7 s/scene.** Board simulation: rank 1, 0.944 vs team-36 0.941 and no-27 0.934 (close).
- **Track B:** startup cuts (no warm-up, no phone/suitcase CUDA graphs) measured at <= 0.3 s on a whole run with identical
  answers, so not pushed; we stay 4th of 4 perfect-accuracy teams on time (C28 is our scored entry).


## Farhan (FYI, no tasks): Track A uses your v2 generator (2026-11-26, afternoon)

Nothing for you to do here.

- **What:** your `farhan/candidates_2026_11_26/track_a_v2/` translator, camera model and pipeline (clean shirts, refitted
  light and correction maps) with our current attack (`qwen_attack.py` unchanged). Copied into `track_a/`.
- **Checks on 0-29 (in-sample):** 30/30, 120/120 answers unchanged under other numerics, KID 0.126 -> 0.106, FID 136.9 ->
  125.8, LBP 0.910 -> 0.920. GLCM and MSE got slightly worse.
- **Kit:** `30cfbec` replaces `f40861d` (never pushed); the push is timed for 23:30 BDT on 26 Nov. Board simulation: 1st
  (estimate). Your folder itself stays untracked; Track B C29 there was not used (C28 failed officially).

## Farhan (FYI, no tasks): Track B C28, fewer GPU calls and routing by the real gate (2026-11-26)

Nothing for you to do here.

- **What:** each classifier trio now runs as one CUDA graph; a group's VLM questions run in one pass; the suitcase-pose
  nets are skipped when there is clearly no suitcase. An image that isn't 960x540 now takes the real-photo path only if
  the real gate says real (score >= 0.3), so a render at another size keeps the classifier answers.
- **Checks (scenes 30-59 never used):** real 0-29, garage renders 0-29, renders 60-1029, clean and under 5 image
  changes: no scored answer differs from C27. Upscaled renders: 0 errors (C27 31 of 8,072). Kit evaluator 21,046/21,046.
- **Speed (fast GPU):** real photos 230 -> 218 ms, garage renders 196 -> 163 ms, outdoor renders unchanged. Expected
  official latency about 0.060 s/image (C27 0.0616). Pushed as kit `27b700e`: first rejected during an evaluator outage
  (every team rejected 06:47-09:13 UTC on 26 Nov, "Evaluated on unknown"); the organisers re-ran it at 09:46 UTC.
  **Official: 10,749/10,749, latency 0.0602 s/image** (C27 0.0616), whole run 80.4 s. C28 is our scored entry.

## Farhan (FYI, no tasks): Track B C27, fewer classifier passes on outdoor renders (2026-11-26)

Nothing for you to do here.

- **What:** on outdoor renders the second classifier trio (b18) is skipped when the first (b17) is at least 0.98 sure
  (was 0.995). b18 now runs on 7% of clean renders instead of 41.5%. Real photos and garage renders are unchanged.
- **Checks (scenes 30-59 never used):** renders 60-1029 clean and under 5 image changes, no scored answer differs from
  running all six. Kit evaluator on real 0-29 and renders 0-29, 60-1029: 21,046/21,046, scored answers identical to C26.
- **Official (kit `a929859`):** 10,749/10,749, latency 0.0616 s/image (C26 0.0642), whole run 69.4 s (0.131 s/scene).
  The other perfect teams are at about 0.050 s/image, so on time we stay 4th of 4. The rest of our time is the real
  photos' VLM passes, which can't be cut without changing answers.

## Farhan (FYI, no tasks): Track A colour-only run-time perturbation (2026-11-26, morning)

Nothing for you to do here.

- **What:** no precomputed field; each garage scene gets a small Qwen-verified top-up that changes colour only (brightness
  and grey-level texture untouched), plus faster decoding for our own Qwen checks.
- **Held out on 0-29:** 30/30, 120/120 answers unchanged under other numerics, KID 0.129 -> 0.126, LBP 0.900 -> 0.910.
  In-sample kit check 30/30, KID 0.125.
- **Kit:** `f40861d` committed; replaced by `30cfbec` before it was pushed. Our simulation of the
  board puts it 1st (estimate).

## Farhan (FYI, no tasks): Track A sturdier flips (2026-11-26, early morning)

Nothing for you to do here.

- **What:** `3e375d4` lost 7 withheld scenes because (1) a YES from the field alone was trusted although it was shallow, and
  (2) the 20 s top-up budget ran out on the slower evaluation GPU. Now a field-alone YES must lead NO by a logit gap of 1
  (else it is topped up), the budget is 45 s, the top-up runs without gradient checkpointing (~40% faster), field eps 3.
- **Held out on 0-29:** 30/30, and 119/120 answers unchanged when Qwen runs with eager attention / fp16 / fp32 (the old
  eps 5 setup: 113/120). In-sample kit check 30/30, KID 0.130.
- **Kit:** `96612fb` pushed to `team-3-track-a` at about 04:40 BDT on 26 Nov (third evaluation in 24 h).
- **Official (05:00 BDT):** 30/30, KID 0.140, 17.99 s/scene. Only team-36's `26a95dd` (17.09 s, slightly better realism)
  dominates it; about 1 s/scene faster would put us 1st. Working on speed.
- **Rank:** even at 30/30 this should not beat `a09e68a` (rank 4): slower than about 7 s/scene, an entry with our realism is
  dominated by no-27. The real gap is generator realism (KID 0.144 vs about 0.116 for the top teams). Details in
  `track_a/submission/README.md`.

## Farhan (FYI, no tasks): Track A hybrid field + run-time check (2026-11-26, night)

Nothing for you to do here.

- **What:** the translator adds a texture-masked field (eps 5) and asks Qwen once; if no failure, a few gradient steps top
  it up (eps 7, 20 s budget). Details in `track_a/submission/README.md`.
- **Why:** `529da88` scored 26/30 officially (KID 0.148): a fixed field misses withheld scenes. The check makes the failure
  per scene instead of hoped-for.
- **Held out on 0-29:** 30/30 under the new rule (field alone 19/30), KID 0.134, 6 s/scene on the fast GPU. In-sample kit
  check: 30/30, KID 0.131 -> 0.128, FID 139.2 -> 136.9.
- **Kit:** `3e375d4` pushed to `team-3-track-a` at 01:05 BDT on 26 Nov.
- **Official (02:30 BDT):** 23/30, KID 0.144, 14.1 s/scene on L4. Worse than `529da88` (26/30): the flips verified on our
  GPU are too shallow and some revert on the L4. Our best entry stays `a09e68a` (30/30, rank 4). Working on deeper flips.

## Farhan (FYI, no tasks): Track A texture-masked perturbation (2026-11-25, evening)

Nothing for you to do here.

- **What:** the precomputed field is scaled per pixel by the image's own local contrast (`translator.JND = 3`), so flat
  areas stay almost untouched; refitted with the mask, eps 7, 240 steps on scenes 0-29. Details in
  `track_a/submission/README.md`.
- **Why:** realism is our gap to the top teams, and the organisers review realism by hand; the old field left faint
  blotches on flat seats.
- **Held out on 0-29:** 28/30 under the new rule (same as `a09e68a`), KID 0.150 -> 0.143. In-sample kit check: 30/30, KID
  0.153 -> 0.131, FID 146.9 -> 139.2.
- **Kit:** `529da88` pushed to `team-3-track-a` at 23:07 BDT on 25 Nov.

## Farhan (FYI, no tasks): Track A luma correction + longer field fit (2026-11-24, evening)

Nothing for you to do here.

- **What:** the translator adds one luma correction map toward the real photos (fitted on scenes 0-29, 12-px cells,
  strength 0.3) to the garage scenes before the perturbation, and the perturbation is refitted on the corrected outputs
  for 160 steps instead of 80. Details in `track_a/submission/README.md`.
- **Held out on 0-29:** 30/30 Qwen failures (28/30 under the proposed rule), MSE 1799 -> 1497, SSIM 0.556 -> 0.570; cost:
  KID 0.144 -> 0.150 vs the f05710b field.
- **Kit:** `a09e68a` pushed to `team-3-track-a` at 23:44 BDT on 24 Nov (replaced the queued f05710b re-trigger `3a85816`). Scored with the organisers' new failure rule (evaluator `2c0e786`): a feature fails only if Qwen is right on the real photo and wrong on ours.
- **Official:** 30/30 scenes, 88/285 features, KID 0.159, FID 154.8, 0.714 s/scene. Realism is what keeps us below the
  top teams; smaller fields help realism but lose failures (held out on 0-29: eps 3 21/30 under the new rule).

## Farhan (FYI, no tasks): Track B C26, faster predict with the same answers (2026-11-24)

Nothing for you to do here.

- **What:** exact speed-ups in `track_b/iut_system.py` (C20-C26): a CPU worker prepares the VLM inputs while the GPU
  runs, the phone and suitcase nets run as CUDA graphs, the causal mask is prebuilt, the resize runs on threads. Answers
  identical to C19 on 545 images; kit evaluator 21,046/21,046 with predictions identical to C19 on all 1,030 scenes.
  Details in `track_b/README.md`.
- **Official (kit `d17e28a`):** 10,749/10,749, latency 0.0642 s/image (C19 0.0740), whole run 0.164 s/scene (C19
  re-run 0.144: start-up got slower). The site lists Track B by accuracy, then newest, so we are listed 1st.
- **Repo:** branch `c20-prefetch` is merged into `main`.

## Farhan (FYI, no tasks): Track A precomputed perturbation instead of the per-scene attack (2026-11-24)

Nothing for you to do here.

- **Why:** the official result of `a8de16c` kept 30/30 (KID 0.124, FID 138.1) but took 48.7 s/scene on the evaluation GPU,
  so it sits on the second Pareto front behind entries at 7-17 s. Smaller attack budgets don't help (the first Qwen answer
  alone takes most of a 4 s budget; 2.3-2.8 s budgets gave 23/30, the un-attacked count).
- **What:** the attack is done once, offline. One smooth perturbation (grid 8x coarser than the image, |d| <= 4/255) is
  fitted on scenes 0-29 (`track_a/submission/fit_uap.py`) and the translator just adds it to every garage scene
  (`weights/uap_first30_eps4_s8.npy`). No Qwen at run time, and the Dockerfile no longer downloads it. Appearance only;
  the other 1,000 scenes are unchanged; scenes 30-59 never used.
- **Held out on 0-29 (fit on one half, score the other), kit evaluator (Qwen):** 28/30 failures (none: 23/30), KID 0.127,
  FID 134.3, VGG 0.611, SAM IoU 0.637. eps 3/6/8 and a coarser grid were worse (table in `track_a/submission/README.md`).
- **Built folder, kit translate_cli + evaluator_cli on 0-29 (in-sample: the field is fitted on these):** 30/30 failures,
  0.55 s/scene on a fast GPU (was ~19 s), KID 0.138, FID 137.1, VGG 0.616, GLCM 3.47, LBP 0.888, MSE 1803, SAM IoU 0.653.

- **Update (07:15 BDT):** official `50b6c4a` (eps 4): 26/30, 0.70 s/scene, KID 0.136, rank 4 on front 1. A second held-out
  split gave eps 5 29/30 vs eps 4 25/30, so the field is now eps 5 (`uap_first30_eps5_s8.npy`; 0-29 in-sample: 30/30, KID 0.158).

## Farhan (FYI, no tasks): Track A texture fix for the brightness map (2026-11-23, evening)

Nothing for you to do here.

- **Why:** the official result of `2b4af3e` (brightness map) improved the paired and histogram metrics (MSE 2596 -> 2113,
  KL 0.18 -> 0.04) but texture got worse (GLCM 3.5 -> 10.7, VGG 0.71 -> 0.76, LBP 0.925 -> 0.903): the map and the colour
  target stretched fine texture as well (GLCM contrast 51 vs the real photos' 37).
- **What:** the map now changes only the low frequencies (Gaussian sigma 1.5); fine detail is 0.85 x the image's own from
  before the map (`SETTING_DETAIL` in `track_a/submission/translator.py`). Appearance only; scenes 30-59 never used.
- **Scenes 0-29, kit translate_cli + evaluator_cli (Qwen), vs `2b4af3e`:** 30/30 failures (also 30/30 under the stricter
  failure rule on the kit branch `levs/adjust-track-a-fail-metric`); GLCM 7.0 -> 3.5, VGG 0.694 -> 0.629, LBP 0.894 ->
  0.902, MSE 1832 -> 1800; KID 0.113 -> 0.118, FID 128.3 -> 129.5; SAM IoU 0.679 -> 0.654. JPEG 70 on top was rejected
  (SAM 0.642).

## Farhan (FYI, no tasks): Track A candidate with a brightness map per lighting setting (2026-11-23)

Nothing for you to do here.

- **Repo:** `CLAUDE.md` is back at the repo root (the 2026-11-23 reorganisation had moved it to `docs/`); Claude Code only
  reads it from the root.

- **Why:** no-27 (`6ec5389`, 30/30, 8.2 s/scene) now beats our `f1b315f` on every objective, and our realism gap is in the
  paired metrics (MSE 2596 vs ~1800). It comes from where the light falls, not geometry.
- **What:** per lighting setting of the garage scenes (from the label), a brightness map and a colour target fitted on
  scenes 0-29 (luminance only), in the camera model before noise and JPEG. Appearance only; scenes 30-59 never used.
- **Scenes 0-29, kit translate_cli + evaluator_cli (Qwen):** 30/30 failures; MSE 2382 -> 1832, KL 0.20 -> 0.04,
  Wasserstein 12.3 -> 4.7, KID 0.114 -> 0.113, FID 127 -> 128, LBP 0.920 -> 0.894; SAM IoU 0.68. Details:
  `track_a/submission/README.md`.

## Farhan (FYI, no tasks): Track A candidate with a colour curve (2026-11-13)

Nothing for you to do here.

- **What:** a per-channel colour curve (fitted on scenes 0-29: our outputs -> their real photos, strength 0.6) inside the
  camera model, in float before noise and JPEG. Targets the histogram-type realism metrics, the only objective left.
- **Scenes 0-29 through the kit's translate_cli:** 30/30 failures with Qwen in bf16 and fp32 (normal and 16 s budget);
  histogram 0.75 -> 0.81, KL 0.32 -> 0.20, Wasserstein 21 -> 12, GLCM 7.4 -> 5.6, KID 0.116 -> 0.114, LBP 0.929 -> 0.920.
  Scenes 30-59 never used. Details: `track_a/submission/README.md`.

## Farhan (FYI, no tasks): faster-check submission official, still 1st (2026-11-13)

Nothing for you to do here.

- **Official (fb46189 = d5de34a's files):** 30/30 failures on the withheld scenes, still 1st (score 0.514 vs
  0.400/0.300). 69 -> 47 s/scene; KID 0.124 -> 0.123, FID 135.6, LBP/histogram/KL unchanged.
- **Limit:** the evaluator allows 3 Track A evaluations per 24 h; a rejected push needs a new commit (an empty one works).

## Farhan (FYI, no tasks): Track A candidate with faster checks (2026-11-13)

Nothing for you to do here.

- **What:** the attack's checks now generate Qwen's answer only up to the values it flips (same verdict, ~30% faster per
  scene), and the safety step of the shrink is checked too (an unchecked one lost a scene in a short-budget test).
- **Scenes 0-29 through the kit's translate_cli:** 30/30 failures with Qwen in bf16 and fp32, with the normal and a
  16 s budget; KID 0.116 (0.122 with the 16 s budget, was 0.133). Should keep more of the KID gain on the slower runner.
  Scenes 30-59 never used. Details: `track_a/submission/README.md`.

## Farhan (FYI, no tasks): shrink submission official, still 1st (2026-11-13)

Nothing for you to do here.

- **Official (1aa2ef3):** 30/30 failures on the withheld scenes, still 1st (score 0.507 vs 0.400/0.300). KID 0.130 ->
  0.124, FID 137.4 -> 135.6, LBP/histogram/KL unchanged, 69 s/scene. The gain is smaller than on 0-29 because the
  slower runner GPU runs out of time before shrinking on many scenes; a cheaper shrink is next.

## Farhan (FYI, no tasks): Track A candidate with lower KID (2026-11-12)

Nothing for you to do here.

- **What:** after a verified attack the translator now shrinks the perturbation to the smallest multiple Qwen still
  answers YES on, plus one step of safety. KID/FID scale with the size of the perturbation.
- **Scenes 0-29 through the kit's translate_cli:** 30/30 failures with Qwen in bf16 and fp32; KID 0.129 -> 0.114, FID
  133.7 -> 126.2, LBP/histogram/KL unchanged. Scenes 30-59 never used. Details: `track_a/submission/README.md`.

## Farhan (FYI, no tasks): smooth perturbation official, still 1st (2026-11-12)

Nothing for you to do here.

- **Official (9c6f708):** 30/30 failures on the withheld scenes, still 1st (score 0.498 vs 0.400/0.315). LBP, colour
  histogram and KL are back at the un-attacked level; normalised realism 0.259 -> 0.337. KID rose 0.111 -> 0.130 and
  FID 130.9 -> 137.4, which is the next thing to fix. Details: `track_a/submission/README.md`.

## Farhan (FYI, no tasks): Track A 1st with 30/30; smoother perturbation candidate (2026-11-12)

Nothing for you to do here.

- **Official (e6010a6):** 30/30 failures on the withheld scenes, 1st on the leaderboard (score 0.498 vs 0.404/0.400),
  but our normalised realism fell from 0.426 to 0.265 (LBP, colour histogram and KL got worse).
- **Candidate:** the perturbation now lives on an 8x coarser grid, upsampled smoothly. On 0-29: still 30/30, and LBP,
  histogram and KL are back near the un-attacked image. Details: `track_a/submission/README.md`.

## Farhan (FYI, no tasks): Track A perturbation submission candidate (2026-11-12)

Nothing for you to do here.

- **What:** the organisers allowed perturbations if the scene stays realistic and valid (Discord, 2026-11-11). The
  translator now adds an appearance-only perturbation (at most 4/255 per pixel) to the garage scenes, which pushes
  Qwen to see a passenger or object that isn't there. The other 1,000 scenes are unchanged.
  Details: `track_a/submission/README.md`, code `track_a/submission/qwen_attack.py`.
- **Scenes 0-29 through the kit's translate_cli:** 30/30 failures (was 27/30), also 30/30 with Qwen in fp32; 29/30 with
  the time budget cut to 16 s. Scenes 30-59 never used.
- **Next:** the official run on the leaderboard (we were 3rd at 23/30).

## Farhan (FYI, no tasks): Track B C19 and the Track B speed plan; Track A focus (2026-11-12)

Nothing for you to do here.

- **Track B C19:** exact start-up trims (weights straight to the GPU, shorter graph warm-up); same answers, load
  27 -> 24 s on 4 cores. Official 10,749/10,749 but 0.153 s/scene (C18 0.143): the runner was slower that run
  (latency per image also up 5%), so the gain is inside the noise. The full Track B speed plan is
  `PLAN_TRACKB_SPEED_2026-11-11.md`.
- **Next:** Track A gets priority (we are 3rd); Track B speed work resumes later.

## Farhan (FYI, no tasks): Track B C18 loads twice as fast (2026-11-12)

Nothing for you to do here.

- **Track B C18:** the two VLMs are repacked when the Docker image is built (weight chunks, vocabulary cut to our
  fixed questions, an exact 12-bit storage of bf16 weights); every weight is bit-identical to C17. Official:
  10,749/10,749, latency 0.071 -> 0.070 s/image, runner time per scene 0.299 -> 0.143 s (loading overhead 120 -> 38 s).

## Farhan (FYI, no tasks): Track B C17 fastest on the leaderboard; Track A diffusion pilot (2026-11-11)

Nothing for you to do here.

- **Track B C17:** the classifiers now run as CUDA graphs (renders about 45% faster). Same scored answers as C16 on
  every published image and under image changes. Official: 10,749/10,749, latency 0.092 -> 0.071 s/image (best other
  team 0.087). Details in `track_b/README.md` ("C17").
- **Track A diffusion pilot (scenes 0-29 only, official evaluator, Qwen):** Pipeline 1 (SD 1.5 + canny/depth
  ControlNets) on top of our attacks is worse than the current student at every strength: failures 21-23 vs 25,
  SAM IoU 0.44-0.57 vs 0.69, FID 138-251 vs 120. Stronger regeneration alone does not explain the 30/30 of the other
  team; we keep the student.

## Farhan (FYI, no tasks): Track B C14 + C16 scored perfect and faster; Track A re-scored (2026-11-10)

Nothing for you to do here.

- **Track B C14 + C16:** same answers, less time. C14 skips three of the six classifiers on renders they are sure
  about; C16 loads faster and preprocesses each image once. Official: 10,749/10,749, latency 0.19 -> 0.093 (C14) ->
  0.092 s/image (C16), whole run 196 -> 169 s. Details in `track_b/README.md` ("C14", "C16").
- **Track A re-score:** the unchanged submission scored again with the current evaluator (fixed answer options in the
  failure prompt): 22/30 failures (was 23/30 with the old prompt), same realism. The leaderboard keeps the best entry.
- **Track A study (scenes 0-29 only):** choosing among 24 appearance variants per scene with Qwen inside the generator
  does not help (submitted setting 25/30; best usable selector 24/30; perfect choice 27/30), and making the suitcase,
  phones, can and bottle more visible does not either (20-24/30). On the scenes that never fail, Qwen makes the same
  mistake on the real photo and on our image; only a stronger change of the image (e.g. diffusion) could move them.

## Farhan (FYI, no tasks): Track B belt second opinion on real photos (2026-11-10)

Nothing for you to do here.

- **Change (C13):** on real photos, when Qwen3-VL-4B is unsure about the driver's belt, Qwen3-VL-2B looks at the same
  belt close-up and the two answers are combined.
- Same answers as C12 on every published image. Under image changes and dark-shirt recolours: 2 belt errors vs 13,
  none new. Real photos 0.32 -> 0.36 s; garage and renders unchanged. Details in `track_b/README.md` ("C13").

## Farhan (FYI, no tasks): Track B faster on real photos, same answers (2026-11-10)

Nothing for you to do here.

- **Change (C11 + C12):** Qwen now encodes each image once for all its questions, and on real photos the smaller
  Qwen3-VL-2B answers driver gender and emotion (from the photo at 1280 wide). Qwen3-VL-4B keeps the belt and the
  garage renders.
- Same answers as C10 on every published image; real photos 0.42 -> 0.32 s. Under image changes and dark-shirt
  recolours it makes fewer errors (13 vs 22, none new). The remaining weak spot is still the belt on dark shirts.
- Details in `track_b/README.md` ("C11 + C12").

## Farhan (FYI, no tasks): Track B routing by a real-photo detector (2026-11-09)

Nothing for you to do here.

- **Change (C10):** a small detector decides whether an image is a real photo, so a real photo delivered at the render
  size (960x540) still gets the real-photo models. Same answers as C9 on the published images.
- Robustness check: the system holds up under resizing, JPEG, brightness, blur and small shifts, except the driver's
  belt on dark shirts in real photos; that needs more real photos (asked the organisers). Details in
  `track_b/README.md` ("C10").
- **Official result of C10** (`5b84af4`): 10,749 of 10,749, all 530 scenes exact, latency 0.1905 s/image.

## Farhan (FYI, no tasks): Track B driver emotion from Qwen plus the SigLIP2 emotion head (2026-11-09)

Nothing for you to do here.

- **Change (C9):** on real photos the driver is HAPPY if Qwen says so or the C8 towers' emotion head gives P(happy) > 0.4.
  With real 0-29 photos held out, Qwen misses one smile (04, face turned down) and the head misses two others (03, 07);
  together they get all 30 right. No extra time (same forward pass); renders unchanged.
- **Official result of C9** (`0b7cc0b`): **10,749 of 10,749, all 530 scenes exact**, latency 0.191 s/image. The last
  withheld error was the driver's emotion.
- Details in `track_b/README.md` ("C9").

## Farhan (FYI, no tasks): Track B driver phone on real photos from fine-tuned SigLIP2 towers (2026-11-08)

Nothing for you to do here.

- **Official result of C7** (`d6ad3e9`): 10,748 of 10,749 again; the last withheld error is not the suitcase pose.
- **Change (C8):** on real photos, `driver_phone` now comes from three SigLIP2-so400m vision towers fine-tuned on the
  whole image, not from Qwen. With real 0-29 photos held out they make 0 phone errors; Qwen gets 01 wrong (phone held
  low, out of view). Qwen still answers emotion, gender and belt; garage renders and the other renders are unchanged.
- End to end: real 0-29 477 of 478 (only 04's emotion wrong; C7 476), 0.63 s per real photo (C7 0.97). The weights are
  stored int8 so the submission folder stays under 2 GB (1,795 MB).
- **Official result of C8** (`8e93018`): 10,748 of 10,749 again, latency 0.191 s/image (best so far). The phone was not
  the last withheld error; emotion is the next suspect.
- Details in `track_b/README.md` ("C8").

## Farhan (FYI, no tasks): Track B suitcase pose from a rear-seat close-up classifier (2026-11-08)

Nothing for you to do here.

- **Official result of C6** (`078cb41`): 10,748 of 10,749 again; the belt change did not move it, so the last withheld
  error is not the driver's belt.
- **Change (C7):** suitcase pose on real photos and garage renders now comes from three small classifiers that look only
  at the rear seat at higher resolution. On real 0-29 with photos held out they are right and near-certain on all 15
  suitcases (the main classifiers were right but unsure on two). Everything else is C6; renders unchanged.
- Details in `track_b/README.md` ("C7").

## Farhan (FYI, no tasks): Track B driver belt now read by Qwen on a close-up of the belt (2026-11-08)

Nothing for you to do here.

- **Official result of C5** (`a1be13e`): 10,748 of 10,749 again (real 29 of 30 exact), latency 0.210 s/image.
- **Change (C6):** the driver's seat belt on real photos and garage renders is now answered by Qwen3-VL-4B looking at a
  close-up of the strip from the shoulder anchor to the buckle, where a black belt on a black shirt still shows. Real
  0-29 with the threshold set on the other 29 photos: 0 wrong, vs 2 for the classifiers with photos held out. Everything
  else is C5; renders unchanged.
- Pushed to PR 20 (kit `078cb41`); the result will be posted on the PR. Details in `track_b/README.md` ("C6").

## Farhan (FYI, no tasks): Track B now six classifiers, robust to small framing shifts (2026-11-08)

Nothing for you to do here.

- **Official result of the b17 push** (`b432aa6`): 10,748 of 10,749 again (real 29 of 30 exact), latency 0.201 s/image.
- **Found:** the classifiers were sensitive to framing. Shifting a render by 1-5% or zooming by 5% cost up to 242 of
  20,090 answers (passenger gender and emotion); everything else we tried (JPEG, blur, noise, brightness) cost 0-1.
- **Change (C5):** three more classifiers (b18) trained with random shifts and zooms, averaged with the b17 three. Same
  results as before on unshifted images (real 0-29 476/478, all renders right); on shifted renders 3-5 errors instead of
  140-209. Qwen3-VL-4B now also answers driver gender, so InternVL3-2B is gone from the image.
- Pushed to PR 20; the result will be posted on the PR. Details in `track_b/README.md` ("C5").

## Farhan (FYI, no tasks): Track B scored 10,748 of 10,749; now three classifiers instead of one (2026-11-07)

Nothing for you to do here.

- **Official result of the third push** (Qwen3-VL-4B answers `driver_phone`): 10,748 of 10,749 features (99.99%), real
  99.79% with 29 of 30 photos exact, synthetic 100%. One withheld feature is still wrong. The leader has 10,749.
- **Change (b17):** the classifier recipe rerun from scratch, three seeds, probabilities averaged. Real 0-29 with 5 photos
  held out at a time: 1 error on the classifier's features for the three together, 3-4 for any one alone. The 768x432
  version was no better (4 averaged), so it was dropped. Renders unchanged (all right end to end); garage gate refitted
  on the three (30 of 30 garage renders leaving one driver out, no false garage on 4,970 other renders).
- **Dataset finding:** extended scenes 4000-4999 are pixel copies of base renders 60-1059 (same labels), so anything
  trained on the extended set and checked on base renders must drop them.
- Pushed to PR 20 (kit `b432aa6`); the result will be posted on the PR. Details in `track_b/README.md` ("b17").

Nothing for you to do here.

- **2026-11-07, third push:** the belt crop below scored worse officially (99.97%, real exact 27/30 vs 28/30), so it is
  removed again. New: Qwen3-VL-4B also answers `driver_phone` on the VLM path, YES when its first-token logit YES − NO
  is above −13. Same 29/30 as InternVL3-2B on real 0-29 (only 01 wrong: the phone is below the frame), but with an
  8.6-logit gap instead of a fraction of a logit; InternVL's phone answer even flipped on a garage render between two
  torch builds. End to end with the evaluation image's transformers 4.57.6: real 0-29 476/478, garage renders 478/478,
  outdoor renders 2061/2061, peak GPU 12.8 GB. Submission folder 56 MB.

- **2026-11-06:** Qwen3-VL-4B answers `driver_emotion` on the VLM path (real photos, garage renders). Real 0-29:
  emotion 26/30 → 29/30.
- **2026-11-07:** three belt-only ConvNeXt-Ts on a fixed driver-torso crop answer `driver_safety_belt` on the same path.
  Real 0-29 leave one driver out: 28/30 vs 26/30 for the classifier (its errors were all black shirts). Renders unchanged.
  Docker offline test passed; weights are 3 × 56 MB in the submission folder (223 MB).
- Both pushed to PR 20; the result will be posted on the PR. Details: `track_b/README.md`.

## Farhan (FYI, no tasks): both tracks submitted and scored (2026-11-05)

Nothing for you to do here.

- **Team id on the runner:** `iut-event-horizon` (PR folders `submissions/iut-event-horizon/track_a|track_b` in the
  fork `ishmam259/Starterkit-ICSE-2027`). A first push under `team-3` was rejected for the path, before any evaluation.
- **Track A** (PR 19, withheld 30-59): failures 23/30, KID 0.113, FID 129.8, SAM 0.719, CLIP 0.090, 0.53 s/scene.
  The organisers' dry run with the untouched renders: 23/30, KID 0.131, FID 132.6, CLIP 0.071, 0.31 s/scene.
- **Track B** (PR 20, 530 withheld images): feature accuracy 99.98%, real photos 99.58% (exact 28/30), synthetic
  100%, 0.094 s/image.
- **Kit changes (2026-11-03/04):** per-scene time limits (15 min loading, 2 min per Track A scene, 30 s per Track B
  image, timed by the runner) replace the 2-hour limit; early rejections no longer use up an evaluation; fixed answer
  options in the failure prompt; `evaluator_cli.py --data-dir`. Every push to a PR re-evaluates (3 per track per 24 h).
- Details: `track_a/submission/README.md`, `track_b/README.md`.

## Farhan (FYI, no tasks): the submission now uses a 1.2x brighter cabin (R1, 2026-10-31)

Nothing for you to do here.

- **Why:** the track ranks *overall realism* = the mean of 16 metrics normalised across teams (EVALUATION_GUIDE §3.3),
  not KID alone. Our images were darker than the real photos (mean 67 vs 91 of 255), worse than the untouched renders
  on Wasserstein, fractal similarity and IS.
- **Change:** the per-scene cabin light level x1.2 (`light_gain=1.2`; nothing retrained). Official evaluator on 0-29,
  one machine: failures 27/30 at both 1.0x and 1.2x; KID 0.1005 → 0.0987, FID 121.1 → 119.5, SAM 0.679 → 0.697.
  1.4x had better realism but 25/30.
- **Your mask check on all 1,000:** 91 flagged (was 107); belts below belt_vis 0.5: 43 of 458 (was 69). I eyeballed
  the 16 new flags: threshold crossings, nothing moved. Copy check max SSIM 0.457.
- Details: `track_a/submission/README.md`; paper `farhan/Report/generators.md` 4.8.

## Farhan (FYI, no tasks): submission translator on seed1, and a Track B routing fix (2026-10-31)

Nothing for you to do here.

1. **Track A submission folder now runs seed1** (`42d9e6e`, `track_a/submission/README.md`). Docker offline run of all
   1,000 scenes (kit `translate_cli.py`, `--network none --read-only`): 0.57 s/scene, 0.30/255 from
   `shared/f1cand_seed1_1000/`, no fallbacks. The first full run stopped at scene 927: the translator kept about
   7.5 MB per scene (sim2real's `lru_cache`s and the scene files in `/tmp`, which is RAM in the container). It now
   frees them after every scene; the output is unchanged.
2. **Track B: the VLM now only answers on real photos and garage renders** (`dad453d`, `track_b/README.md`). On renders
   60-1029 the classifier alone gets driver emotion and phone 100% right; InternVL3-2B got 84.4% and 98.2%. On the garage
   renders 0-29 it's the other way round (classifier phone 16/30, VLM 29/30), so a small garage gate on the
   classifier's features sends those to the VLM. Official evaluator, 1,000 synthetic scenes: 98.9% → 99.99% feature
   accuracy, 0.44 → 0.06 s/image. Real 0-29 unchanged (96.8% leave one driver out). The withheld Track B test is 500
   synthetic images + real 30-59, so this is most of the score.
3. **Next (mine):** the Track B Docker image.

## Farhan: your 28 Oct-3 Nov list is done, thanks; seed1 is the candidate; F2 result (2026-10-30, evening)

**Your list:** all four tasks done (E1.13b, 1,000-scene eyeball, belt gate, paper). No new tasks from me.

1. **Seed1 is the candidate.** We both picked it: your E1.13b (25/30, net +1, 22 genuine / 3 anti, KID 0.1001, FID
   121.6, copy SSIM max 0.441), your new-render SAM 0.684 (E1.13c), and my run (28/30, within Qwen noise of your 25).
   - Images: `shared/f1cand_seed1_1000/`.
2. **Belt gate on both builds, all 1,000 scenes.** Your gate scored e110 v4 on the 10 belt scenes of 0-29 only, so I
   ran `belt_visibility.py score` on all 458 belt scenes of both builds. This laptop doesn't have the scene_v4 renders,
   so this is the floor only (ΔE ≥ 1.22), without the "≥ render" rule:

   | | below the floor (of 458) |
   |---|---|
   | e110 v4 (old candidate) | 32 |
   | **seed1** | **12** |

   - With your render rule, seed1 has 3 (yours).
   - So seed1 keeps the belt more visible than the old candidate. It doesn't just tie.
3. **F2 (attack settings): nothing beats the candidate.** Official evaluator on 0-29 (Qwen fp32), all on the e110 base:

   | | Qwen /30 | belt flips | KID | FID | SAM IoU |
   |---|---|---|---|---|---|
   | base (= e110 candidate) | 25 | 9 | 0.1007 | 123.4 | 0.671 |
   | c5 (darker + temp ×2 + grain + shirt palette + JPEG 70) | 28 | 16 | 0.1971 | 186.8 | 0.512 |
   | c4 (c5 without temp) | 27 | 15 | 0.1919 | 181.5 | 0.520 |
   | c3 (c4 without the shirt palette) | 27 | 14 | 0.1865 | 178.4 | 0.514 |
   | darker exposure | 23 | 9 | 0.1102 | 126.1 | 0.625 |
   | JPEG 70 | 25 | 9 | 0.1070 | 128.0 | 0.599 |
   | grain 100 | 22 | 7 | 0.1411 | 152.3 | 0.620 |
   | darker + JPEG 70 | 25 | 8 | 0.1182 | 133.3 | 0.559 |
   | dark | 26 | 9 | 0.1020 | 122.4 | 0.658 |

   - The combinations gain 2-3 scenes but fail SAM ≥ 0.59 and double KID.
   - The single settings are within noise on failures and cost realism.
   - On the 6-judge panel the combination did raise failures on the synthetic hold-out set (+77.5 wrong answers, 6 of 6
     judges up). But that doesn't carry over to 0-29 within the SAM limit.
   - **F2 is closed as a negative result; nothing from it goes into the candidate.**

## Farhan: F1 round 2 has a new candidate (seed1); I ran your mask check on it (2026-10-30)

1. **F1 round-2 finals, full 1,000-scene builds** (student `gan_st6k_lrd4e-4_keep0.5_ema_first30`, same camera/LED,
   v3e shirts with E1.10, masks_v3). Both seeds reproduce their earlier 0-29 scores. 0.17 s/image.

   | | Qwen 0-29 | KID | FID | SAM IoU | mask check flagged /1000 | low belts (belt_vis < 0.5) |
   |---|---|---|---|---|---|---|
   | seed0 | 26/30 | 0.1009 | 119.8 | 0.685 | 109 | 72 |
   | **seed1** | **28/30** | **0.1001** | 121.6 | 0.680 | 107 | 69 |
   | current candidate (e110 v4) | 25/30 | 0.101 | 123.4 | 0.664 | 106 | 74 |

   - **I propose seed1 as the new candidate:** best Qwen failures and KID, mask check equal to the current candidate.
     Seed0 vs seed1 is within noise.
2. **Mask check (overlaps your task 2, so I've done that part):** `validity_check.py`, lev2026 ruling, masks_v3 +
   validity_v3, all 1,000 scenes, on seed0, seed1 and the current candidate.
   - seed1 flags by class: driver belt 69, suitcase 24, baby seat 10, rear-left passenger 4, co-driver belt 2,
     rear-left belt 2. 0-29: 3 of 30 flagged.
   - The untouched renders already score belt_vis < 0.5 in 26 of the 458 belt scenes.
   - I eyeballed the 12 weakest belts and the 13 scenes seed1 flags but the candidate doesn't. The weakest belts are the
     same scenes at the same value as the candidate: faint on a black shirt but visible. The 13 new flags show no
     structural change.
   - **Your task 2 is now: just the eyeball of the flagged scenes you want to see** (the 1,000 seed1 images
     and the per-scene json in `shared/f1cand_seed1_1000/`). The counts are done.
3. **Your task 3 (the belt-visibility gate) is unchanged and still yours.** It's still needed before F2 can pick a
   setting.

## Farhan: your 26-27 Oct list is done, thanks; new tasks for 28 Oct-3 Nov (2026-10-28)

**Your 26-27 Oct list:**

| Task | Status |
|---|---|
| 1. E1.13 T1 on e110 | Done: keep e110 (25 vs 24, 00027 a genuine belt flip, mask check 30/30). |
| 2. Maroon | Done: per-scene replacement stays. |
| 3. Mask check on the full set | Open: it was waiting for my build (task 2 below). |
| 4. Paper open items + Evaluation protocol 3.0 | Done. |
| 5. Submission checklist | Done. Very useful: the decoder and fall-back risks are already fixed in `track_a/submission/translator.py`. |

Plus the re-render catch and masks_v3 / validity_v3, which were the most important finds of the week.

**Your questions from 27 Oct:**
1. **Rebuild on the new renders:** done, `shared/v3e_t015_e110_v4_seed0_30/` (27 Oct section below). The full 1,000-scene build is too big for git (364 MB), so I'm sending it to you directly as `v3e_t015_e110_v4_1000_for_farhan.zip` (generated images + `generation_times.json`). It's 0.35 s/scene including model load.
2. **Team id and GitHub usernames:** still open on my side.
3. **The three organiser questions** (unpublished-image count, their auxiliary channels, whether the re-render is final): I'll ask on Discord.
4. **Refit on the new renders:** done. The refitted camera/LED scored worse (KID 0.107 vs 0.101), so we keep the old ones. The GAN fine-tune (F1) didn't beat the current student either; round 2 is running.
   - **Update, afternoon:** both of my compute machines went down at 14:29 BST and the F1 round-2 and F2 runs in progress were lost. Both restarted from scratch at about 16:15 BST, and F2 results are now about a day later than planned. Task 3 below is still needed first.

**New tasks (none overlap with mine: F1/F2 runs, Track B, the Docker image):**

1. **E1.13 on the new renders.** Your T1 (genuine/anti, 3 votes) + mask check with **masks_v3 + validity_v3** + the **copy check** (SSIM ≥ 0.75 vs every real photo) on `shared/v3e_t015_e110_v4_seed0_30/`. Compare with your old-render E1.13. My official numbers for it: 25/30, KID 0.101, FID 123.4, SAM 0.664.
2. **Mask check on the 1,000 scenes** (your old task 3) from the zip, with masks_v3 + validity_v3.
   - Count of flagged scenes, by class.
   - The belt scenes (all black shirts now): how many belts lose visibility, and a contact sheet of the worst 12. 00003 is the weak case you named.
3. **A belt-visibility gate, needed before F2 lands.** F2 is testing darker light, grain and softness. Combined with a black shirt, these could push a belt below visible, which a reviewer would call a validity break.
   - Please define a number for "belt still visible": for example, the contrast between the belt mask and a ring of shirt pixels around it (masks_v3), measured after the full pipeline.
   - Calibrate it on the **real photos 0-29**: what's the lowest belt contrast in a real black-shirt photo? That's our floor, because anything at or above what the real camera shows is defensible.
   - Output: `farhan/Scripts/belt_visibility.py` + a threshold. I'll run it on every F2 variant before a setting can win.
4. **Paper: Results drafting.**
   - The new-render judge panel: 8 judges, today's section below.
   - F1 as a negative result. The held-out gain (KID 0.106 vs 0.115) did not survive training on all 30 photos (0.112 / 0.116 vs 0.107). It's a good example of why the 2-fold protocol matters, so put it into 3.0.
   - Add E1.13-v4 when task 1 is done.

Priority: 3 first (F2 needs it within ~2 days), then 1, 2, 4.

## Farhan: judge panel on the new renders, F1 result, F2 started, Track B re-scored (2026-10-28)

1. **Judge panel on the new renders** (8 judges, 30 scenes each; all read the 30 real photos). Failing scenes out of 30:

   | Judge | render | v3e_t015 | candidate (e110) |
   |---|---|---|---|
   | Qwen2.5-VL-3B (primary) | 24 | 26 | **27** |
   | Qwen3.6-35B-A3B | 16 | 16 | 17 |
   | Qwen3.8-27B | 20 | 16 | 16 |
   | InternVL3.5-30B-A3B | 22 | 23 | 22 |
   | Gemma-4-31B | 25 | 27 | 26 |
   | MiniCPM-V-4.7-35B-A3B | 18 | 14 | 14 |
   | GLM-4.6V-Flash | 24 | 26 | 26 |
   | Kimi-VL-A3B | 19 | 15 | 16 |
   | **Sum** | **168** | 163 | 164 |

   - Over all 8 judges, the candidate is within noise of the untouched render.
   - It is the best of the three on the primary judge.
2. **Camera/LED refit on the new renders: keep the old models.**
   - Refitted on 0-29: KID 0.107, 26/30.
   - Old models: KID 0.101, 25/30.
3. **F1 (realism fine-tune of the student): no win; we keep the current student.**
   - The sweep (steps, discriminator learning rate, keep ratio; 2-fold held-out on 0-29) found one config with a better
     held-out KID: 0.106 vs 0.115 for the base recipe.
   - Trained on all 30 photos, it scored KID 0.112 / 0.116 (seeds 0/1). The current student scores 0.107 with the same
     camera, so the gain does not hold.
   - Round 2 is running: a DINOv2 discriminator, shift/cutout augmentation, an R1 penalty and a higher adversarial
     weight. I'll send images for your mask check only if something wins.
4. **F2 (attack settings) started, on synthetic scenes only.**
   - 16 single-setting variants (light level, colour temperature, side light, grain, shirt rule, and new: resample /
     JPEG softness) on 100 synthetic scenes.
   - 6 small judges, one per family. Failure is counted against the label.
   - Note: against the label nearly every scene fails for every judge (one of ~15 answers is almost always wrong), so
     variants are compared on the number of wrong answers, not failing scenes.
   - Winners are checked on 200 held-out synthetic scenes, then on 0-29 against the real photos.
5. **Track B re-scored on the 23 features.** The classifier was refitted on photos 0-29 only, because the old weights
   saw 30-59.
   - Leave-one-driver-out on 0-29: **96.8% feature accuracy**, 60.0% exact match.
   - Synthetic 60-1059: 98.9%, 0.44 s/image.
   - Weakest features: driver emotion (84-87%) and suitcase pose.
   - `track_b/README.md` has the table.

**Your list is unchanged.** Nothing here needs a mask check yet.

## Farhan: thanks for the re-render catch; the candidate rebuilt on the new renders (2026-10-27)

Your findings hold on my side too:
- renders and instance_seg of 0-29 are new;
- labels and real photos are byte-identical;
- renders 60-1029 are unchanged, and 01030-01059 are gone.

What I did:

1. **Fresh dataset** at hub commit `e9a8eb3c`, and the old copy is out of the repo, so nothing mixes. The hub still has the 30
   label files of 00030-00059; I deleted them. Without them the prompt vocabulary is the same (checked).
2. **masks_v3** decoded locally with your `decode_new` rule: 1,000 scenes, no unmatched pixel. The build passes it to `--masks-v2`
   (same id layout).
3. **Images for your E1.13 rerun: `shared/v3e_t015_e110_v4_seed0_30/`.** Same student, camera, LED and command as before;
   only the dataset and masks changed. The weights are still the ones fitted on the old renders. Official evaluator
   (release-fixes `5bf384f`, Qwen, 0-29, one run each):

   | | Failure | Driver-belt flips | KID | FID | SAM IoU |
   |---|---|---|---|---|---|
   | **candidate, new renders** | **25/30** | 8 | **0.101** | **123.4** | **0.664** |
   | candidate, old renders | 24/30 | 9 | 0.108 | 128.6 | 0.597 |
   | untouched new render | 26/30 | 10 | 0.134 | 135.2 | 1.000 |

   - Realism and SAM improve with no refit.
   - Failure is within noise.
   - The README lists the scenes that changed.
   - Not run yet: your mask check with masks_v3 + validity_v3, and the copy check (yes please, on these 30).
4. **Submission decoder fixed** (`track_a/submission/translator.py`): your point 2 and the checklist's first two risks.
   - It reads exact legend colours. An image with more than 0.1% unmatched pixels is old-format and goes to the masks_v2
     decoder.
   - Any exception in a scene returns the render unchanged instead of failing the run.
   - Kit `translate_cli.py` on 0-29:
     - masks identical to masks_v3 on 40/40 scenes checked;
     - images within 0.5/255 of the shared ones;
     - a scene without a label returns the render.
5. **Next (mine):**
   - the 1,060 rebuild on the new renders, for your belt-under-black-shirt audit (building now);
   - the judge panel re-run on the new renders. All 28 judges so far scored the old renders, so those numbers are only
     comparative.
   - My decision on refitting camera/LED/GAN on the new renders comes with the first realism round.

## Farhan: fine-tune plan, your part (2026-10-26)

We fine-tune from **`v3e_t015_e110`** (it leads the judge panel so far: 229 failures over the first 10 judges vs render 223, v3e_t015 221, v3e_div 213; the full 23-judge result comes next). It's frozen as the fallback submission, and every round must beat it.

**One blocking finding for you first.** Since 17 Oct the dataset's `instance_seg` PNGs use the exact legend colours (no tone mapping or anti-aliasing), so your decoder no longer applies to new downloads (0/40 synthetic scenes identical to masks_v2). Reading the class straight from the legend colour agrees with masks_v2 on 97.9% of pixels, but small classes differ a lot: baby 0%, rear-right belt 0%, co-driver belt 29%, suitcase 73%. The evaluation will most likely send the new format.

| When | Your task |
|---|---|
| 26-27 Oct | **New-format masks:** contact sheets of new-format classes vs masks_v2 on about 12 scenes with a baby, belt or suitcase, and say which is right (the new render, or masks_v2). If needed, a masks_v3 from the new PNGs, and the mask check re-calibrated on it. Plus your E1.13 and maroon tasks below. |
| 28 Oct-3 Nov | Mask check on each realism fine-tune round (student GAN sweep, scored with 2-fold cross-validation on real 0-29); paper Evaluation protocol |
| 4-12 Nov | Mask check on each attack-setting round (settings searched on synthetic scenes against 6 judge families, then confirmed on 0-29); belt-under-dark-shirt audit on all 1,060 |
| 13-20 Nov | Submission checklist against my Docker image; paper Method and Results |
| 21-27 Nov | Final read of the paper draft. I encrypt and submit. |

The pass condition on each round is the same as now: official evaluator on 0-29, your mask check at 30/30, and SAM IoU ≥ 0.59. Differences under 2-3 scenes are noise.

## Farhan: your tasks for 26-27 Oct (2026-10-26)

The candidate is `v3e_t015_e110` (section below). Deadline 27 Nov AoE.

1. **E1.13: T1 on `shared/v3e_t015_e110_seed0_30/`.** Use genuine/anti with 3 votes, plus the tier-0 mask check, and compare it with your E1.12 numbers for `v3e_t015`.
   - The 8 scenes that changed: 00000, 00003, 00007, 00008, 00012, 00025, 00027, 00028.
   - **Key question:** are the new belt flips on **00025 and 00027** genuine, i.e. is the belt still visible and in place under the black shirt (Lev allows dark shirts only on that condition)?
2. **Answer the maroon question** below: replaced per scene (what I built) or dropped from the palette.
3. **Mask check on the full 1,060** once I share the `v3e_t015_e110` rebuild. Run `validity_check` with the lev2026 ruling on every scene, and look hard at the **belt scenes, which now all have a black shirt.** Report how many belts lose visibility against the black shirt, with a contact sheet of the worst 12. This is the main validity risk of E1.10.
4. **Paper: `farhan/Report/README.md` "Open items" is out of date.**
   - Items 1-2 are answered: the organiser reply came on 22 Oct, and the candidate is v3e_t015_e110.
   - Rewrite the open items, then draft the **Evaluation protocol** section for 0-29: the release-fixes kit, Qwen fp32, real-vs-generated, the 30-scene noise level (about ±1-2 scenes), validity by mask check, and the seed agreement.
5. **Submission checklist (review only, don't submit):**
   - Read the starter kit's submission/leaderboard docs and write `farhan/Report/submission_checklist.md`: what the PR must contain, encryption steps, offline/24 GB limits, how timing is measured, and what is forbidden in the image.
   - I'm building the Docker image. Please check it against your list once it's up.

**Mine, so not on your list:** the 19 judges, the 1,060 rebuild, the Docker image itself, Track B.

## Farhan: second seed agrees, your E1.10 is in; images for your T1 (2026-10-25)

Steps 1-3 of the plan below are done. All numbers come from the official evaluator (release-fixes `5bf384f`, Qwen, scenes 0-29, generated vs real photo):

| Teacher 0.15, blur off | Failure | Driver-belt flips | KID | FID | SAM IoU | CLIP |
|---|---|---|---|---|---|---|
| seed 0, v3e shirts (`shared/v3e_t015_seed0_30/`) | 24/30 | 7 | 0.108 | 127.8 | 0.593 | 0.098 |
| **seed 0, E1.10 (`shared/v3e_t015_e110_seed0_30/`)** | **24/30** | **9** | **0.108** | 128.6 | **0.597** | 0.096 |
| seed 1, v3e shirts | 23/30 | 6 | 0.109 | 123.6 | 0.603 | 0.102 |
| seed 1, E1.10 | 23/30 | 8 | 0.110 | 124.7 | 0.604 | 0.102 |

- **The second seed agrees.** The difference is 1 failure and +0.001 KID, which is within noise, so teacher 0.15 is not a lucky seed. The SAM gain over the 0.35 teacher holds (0.593-0.604 vs 0.530-0.575).
- **Your E1.10 costs nothing and adds 2 belt flips on both seeds.** 00025 and 00027 gain the `driver_safety_belt` flip on both. The failure count doesn't move, because those scenes already failed on something else.
- **Images for your T1: `shared/v3e_t015_e110_seed0_30/`.** These are the 30 scored images: seed 0, so they match the student your E1.12 checked. Code commit `7b10c70` adds the flag `make_submission --shirt-e110`. The README has the build command and the per-scene changes.
- **One deviation from your E1.10 note, please check:** I didn't drop maroon from the palette, because that would reshuffle the crc32 pick and change the colour of every scene. Instead, a scene that drew maroon gets one of the other five dark colours, picked by a separate crc32. So 8 scenes change on 0-29 (00000, 00003, 00025 and 00027 to black; 00007, 00008, 00012 and 00028 off maroon), not the 3 I wrote earlier, and the other 22 are pixel-identical. If you meant the whole palette, say so and I'll rebuild.
- Next (mine): the 19 judges on this build, then the full 1,060 rebuild.

## Farhan: thanks for E1.12; next steps for the candidate (2026-10-25)

Agreed: **v3e_t015 stays the candidate** (your E1.12: Qwen tie 24 vs 25, mask check 30/30 vs 25/30, KID 0.108 vs 0.114). Next GPU session (mine):

1. **Second training seed at teacher 0.15**, to confirm the SAM gain (0.35 seeds spread SAM by about 0.03).
2. **Your E1.10 shirt change:** black (10, 10, 12) on belt scenes, maroon dropped from the palette. On 0-29 it only changes 00003, 00025 and 00027.
3. **One rebuild with both**, scored with the official evaluator on 0-29, then shared as `shared/<name>_seed0_30/` for your T1 as before.
4. **The 19 judges** (other VLM families, as in `shared/judges_dev30_2026-10-22.md`) on that rebuild. This answers your open question; I'll run it, so it's not on your list.

## Farhan: images for your T1 on scenes 0-29 are ready (2026-10-24)

- **`shared/v3e_t015_seed0_30/` is the candidate** (teacher 0.15, camera blur off): 24/30, KID 0.108, FID 127.8, SAM 0.593.
- `shared/v3e_t035_seed0_30/` is the reference (teacher 0.35): 27/30, KID 0.114, FID 133.8, SAM 0.530. Its camera blur is on (the blur-off images weren't kept); blur alone is worth about +0.014 SAM.
- 30 files each, `sample_00000`-`00029` only. READMEs give the build command, commit, checkpoint sha256s and shirt colours. Your E1.10 shirt change (black on belt scenes, no maroon) is not applied; on 0-29 it would touch only 00003, 00025 and 00027. No second seed at 0.15 yet.

## Farhan: Track A refit on scenes 0-29, and a gentler teacher fixes the SAM drop (2026-10-23)

All numbers: official evaluator (release-fixes `5bf384f`), Qwen-3B, scenes 0-29 only (generated vs real photo). Differences of a few scenes in failure are noise.

| Build | Failure | KID | FID | SAM IoU |
|---|---|---|---|---|
| Old v3d build (fit on half A, not allowed any more) | 24/30 | 0.114 | 124.9 | 0.615 |
| Refit on 0-29, teacher strength 0.35 | 27/30 | 0.114 | 133.8 | 0.530 |
| same, camera blur off | 25/30 | 0.113 | - | 0.544 |
| Refit, teacher 0.25, blur off | 23/30 | 0.115 | 126.7 | 0.567 |
| **Refit, teacher 0.15, blur off (new candidate)** | 24/30 | **0.108** | 127.8 | **0.593** |

- **Why SAM dropped on the refit:** the strength-0.35 diffusion teacher changes faces and objects so much that two seeds differ almost as much as teacher vs render (L1 9.0 vs 9.9); the student learned that blur. Ruled out: library versions, the dataset re-upload, masks_v2, training code. Sharpening at build time does not bring SAM back; turning the camera blur off is a small free gain. Two more training seeds at 0.35: SAM 0.558 / 0.575.
- **Gentler teacher:** at 0.15 the student is sharper (43.5 vs 30 on synthetic scenes) and SAM is back to 0.593 with the best KID so far. Next: a second seed at 0.15 to confirm, then rebuild the full folder.
- **People refinement** (diffusion pass on people, `refine_people.py`): tried at strength 0.2-0.4, no gain on any metric, +0.7 s per scene. Dropped; the file stays for the record.
- Code: `train_student.py --teacher-strength` and `--seed`; `camera_model` optional `sharpen` (default off). Nothing changes for you; no overlap with your task list.

## Farhan: the organisers changed the evaluation again, same day (2026-10-22)

Starter-kit PR 9 (`release-fixes`, open) and its `EVALUATION_GUIDE.md`. Details: the new section at the end of `ORGANISER_REPLY_2026-10-22.md`.

- **Track A is scored only on the 30 withheld scenes 30-59**, and failure is **generated vs real photo** again (not vs labels).
- **Do not use scenes 30-59 in any way** (training, validation, tuning). Please check your scripts: anything that reads `real/sample_00030`-`00059`, or scores on all 60, must switch to 0-29.
- **Realism is ranked relative to the other teams** (every metric min-max normalised). **Generation time includes container start and model loading, divided by 30 scenes.**
- Copy check: SSIM >= 0.75 against any real photo rejects the submission. 3 evaluations per day per track.
- **Withheld scenes moved out (Ishmam's PC and our GPU box):** every file of `sample_00030`-`00059` (real photo, render, label, canny, depth, segmentation, masks_v2) is now outside the data folders. `sim2real.data.all_stems()` skips them even in an old copy (1,030 scenes). **Please do the same in your dataset copy**, since the base dataset is now 1,030 scenes.
- **Variant choice re-derived on 0-29 (`shared/judges_dev30_2026-10-22.md`, 19 judges):** keep v3e_div. The black baby-seat shell is a small, unproven gain (+1 scene on average). Our attacks barely beat the plain render on failure (21.9 vs 21.4 of 30), so realism and time have to carry us.
- **Mine:** the refit on 0-29 is running; I'm moving our local scoring to 0-29 and re-deriving the variant choice from 0-29 only. Track B's ft60 must be refitted on 0-29.

## Farhan: Lev answered all 11 questions; our real-photo fits must move (2026-10-22)

Full answers and what each means: `ORGANISER_REPLY_2026-10-22.md`. **From now on, organiser contact is on Discord, not email.**

- **Urgent (Track A):** we may fit only on real photos `sample_00000`–`00029`. The other 30 plus a hidden set are the final evaluation. Our `data.HALF_A` holds 14 scenes from 30–59. The v3d student's GAN fine-tune, the camera model and the LED model all have to be refitted on the first 30, and v3e_div rebuilt. **I'll do this (mine).** Until it's done, treat v3e_div's realism numbers as optimistic.
- **Real photos may not be read at inference.** The LED model will be shipped as a fitted file.
- **The final failure rate compares the ISU system's answer with the label on synthetic scenes** (latest starter kit). Our 60-scene "real vs generated" score stays a proxy. I'll add a failure-vs-label check on synthetic scenes.
- **Allowed:** the dark shirt (as long as the belt stays visible and in place), labels and masks as input, and small numeric differences between runs (fix the seeds).
- **Submission:** code + Dockerfile (`translator.py` / `system.py`, `FROM isu-challenge-base`), offline, 24 GB GPU, encrypted PR to the starter kit, auto-scored on the public leaderboard. Deadline 27 Nov AoE. Generation time includes model loading.
- **Track B:** now 23 scored features (rear t-shirt colours, phone colour and emotions are in; gender, height, weight and head angles are out). The leaderboard ranks by feature accuracy. I'll re-score `run_iut.py` on the 23.
- **Your list:** tasks 1–3 are unchanged. If your shirt-colour test fits anything on the real photos, use only `sample_00000`–`00029`.

## Farhan: v3e_div rebuilt with the lap fix; your T1 is ready (2026-10-21)

- **Images:** `shared/v3e_div_lap_seed0_60/` (the 60 scored scenes from the rebuilt full 1,060 folder). Please run your T1 (genuine/anti, 3-vote) on them. This is the "Later" item in your fifth list.
- **Official evaluator (Qwen-3B, all 1,060 labels):**

  | | Qwen-3B | Qwen-7B | KID | FID | SAM IoU / F1 | CLIP |
  |---|---|---|---|---|---|---|
  | v3e_div (before the fix) | 52 | 31 | 0.113 | 119.7 | 0.649 / 0.782 | 0.100 |
  | **v3e_div + lap fix** | **54** | 29 | 0.115 | 121.5 | 0.645 / 0.779 | 0.102 |

  All within noise: the lap fix costs nothing measurable. 1,060 images in 189 s (0.18 s/image).
- **Reproducibility note:** every image differs slightly from the old build (median 0.4 grey levels), not just the 3 hem scenes. It's the same code on a different machine: bf16 rounding and the refitted camera model. The organisers will re-run on their own GPU, so the paper and the package should say the outputs are reproducible to about 1 grey level, not bit for bit. I'll check whether fp32 makes it exact.
- **Next (mine):** the attack transfer study is running. Each attack is switched on alone (low light, shirt, grain, baby-seat and suitcase camo, a darker cabin) on the 60 scenes, and scored by 9 judges from 5 families. It shows which attacks carry over to other model families. Shirt colours stay your test (task 1).
- **Your fifth list:** **task 4 is done for you:** the FAQ call didn't happen, so Ishmam sent the questions by email on 2026-10-21 (`ORGANISER_EMAIL_2026-10-21.md`, 11 questions). If you have more, send them to Ishmam for a follow-up. Tasks 1-3 are still open.
- **Track B (FYI):** InternVL3-2B now also answers driver emotion. Leave-one-driver-out exact match on the 60 real photos: 55.0% → 73.3%. Our entry is `track_b/iut_system.py` + `run_iut.py` (README "Our system").


## Farhan: your PR #4 is merged; v3e_div is the candidate; shirt-mask fixes (2026-10-18)

- **Candidate: v3e_div**, as you recommended; v3d_div is the fallback. The grain is out.
- **Lap fix: done** (commit 5624aa4). The shirt now stops near the belt's lowest row, when the belt reaches the hips.
  - All four of your worst scenes (00251, 00369, 00843, 00564) are fixed: 3,400-5,600 px of thigh paint → 0.
  - It also fixes 17 more scenes you hadn't listed: the same sunlit phone pose with a thigh streak (00100, 00136, 00157, 00211, 00526, 00651, 01043 ...). I checked them by eye and the shirt stays whole.
  - Scored scenes: only the hem moves, in 00031, 00048 and 00053 (190-300 px each, IoU ≥ 0.979). It runs through your T1 again with the rebuilt folder.
  - Your milder five (00720, 00458, 00703, 00787, 00116) had no paint below the belt. In those, the near sleeve is painted in shade, which is correct.
- **URBAN / COUNTRYSIDE white shirts: not fixed, on purpose.** I tried seeding relative to each driver's torso. It reached 47 of 143 URBAN scenes, but every new mask was partial: a band across the shoulders or a strip down one side. The lower shirt's chroma drifts from the lit strip in that light. Even with a coverage check, the survivors were still partial. A half-painted shirt fails the manual review; an unpainted one is just the render. So those 200 shirts stay white, and the belt attack is absent there. If we want them, the generator needs a different approach (a label-aware silhouette, not a seed). That's a paper limitation, not a validity risk.
- **Red/magenta patches:** one of the six shirt colours is a dark maroon (60, 22, 26), which can come out red after the student and the lighting. So the red patch I saw is at least partly the mask: a partly painted maroon shirt. I'll check this in the rebuilt full folder.
- **Next (mine):** rebuild the full 1,060 v3e_div folder with this fix and run the official evaluation, on the next GPU session. Then your T1 on the 60 (only 3 scenes changed, so it's a short check).

**Farhan: your tasks (fifth list, 2026-10-18; none of these overlap with mine):**

1. **Which shirt colour drives the belt attack? (GPU, your Kaggle.)** You found that v3e has fewer genuine belt flips than v3d (7 vs 11), and suggested a darker colour on belt scenes. Test it without the generator, on the attacked renders:
   - Scenes: the 23 scored scenes with `driver_safety_belt: YES`. Paint them with `attack_dark_shirt_v3e` (the commit 5624aa4 version, masks_v2, label-aware), exactly as your audit kernel does.
   - Variants: each of the six `SHIRT_COLOURS` for every scene, plus pure black (10, 10, 12).
   - Score: Qwen-3B fp32, your 3-vote confirmation, genuine/anti split, belt flips only.
   - Question: does one colour give clearly more *genuine* belt flips than the per-scene random pick? If yes, I'll make belt scenes use it in v3e.
   - Also look by eye at what the maroon (60, 22, 26) looks like on the renders. I suspect it caused the red patch I saw on the extended scenes.
2. **Paper 3.8.3: other VLM families as judges.** Data: `shared/judges_2026-10-15/` (InternVL3 8B/14B/38B, LLaVA-OneVision 7B, Pixtral 12B, Gemma 3 12B, Llama 3.2 11B with the JSON-only line) and the tables at the top of this file. Points to make:
   - Most families fail our images about as often as the untouched renders.
   - InternVL3-14B is the exception (33 → 38), and 38B doesn't repeat it, so size isn't a trend.
   - The belt is the one effect that carries across families (Llama: 8 → 14/16 belt flips).
   - Include the method note: same kit prompt and failure logic, all 1,060 labels, `vlm_any.py`; Llama needed one extra line, applied to every image.
3. **Paper, limitations of the shirt attack.** Two short points in the validity section:
   - 200 of the 555 white shirts (all URBAN, part of COUNTRYSIDE) are never painted. A seed relative to each driver gave only partial shirts, so we left them as rendered (details in the section above).
   - The lap fix: your E1.9 audit found it, and commit 5624aa4 fixed it.
4. **Review `ORGANISER_QUESTIONS.md`** and add anything you want asked, for example Moondream not being repeatable across sessions. Mark it "reviewed by Farhan" so Ishmam can send it. I'm adding one Track B point myself: the kit's ignore list has `height_m` and `weight_kg`, but the label keys are `driver_height_m` and `driver_weight_kg`, so the code scores them.

**Later (after my rebuild):** your T1 on the rebuilt v3e_div. Only three scored scenes changed (00031, 00048, 00053, at the hem), so it's a short check. I'll put the images in `shared/` and tell you.


## Grain on v3e, other VLM families as judges, and a better Track B phone answer (2026-10-15)

### Track A: grain on v3e (60 scored scenes, official evaluator, all 1,060 labels)

| | Official 3B | 7B | KID | FID | SAM IoU / F1 | CLIP |
|---|---|---|---|---|---|---|
| v3e_div (no grain) | 52 | 31 | 0.114 | 119.7 | **0.632** / 0.754 | |
| **v3e_noise50** (grain everywhere, half strength) | **55** | **32** | **0.109** | 119.8 | 0.609 / 0.751 | 0.101 |
| v3e_shadow70 (grain only in shadows, 0.7) | 52 | 29 | 0.111 | 121.4 | 0.609 / **0.767** | 0.099 |
| v3e_shadow100 (grain only in shadows, 1.0) | 53 | 26 | 0.115 | 125.8 | 0.604 / 0.758 | 0.100 |

- **Shadow-only grain does not win back SAM IoU.** It stays at 0.61 at either strength and loses the failure gain. I'm dropping it.
- **v3e_noise50 vs v3e_div is the same trade-off as v3d_noise50 vs v3d_div:** +3 on 3B, +1 on 7B and slightly better KID, for −0.02 SAM IoU. All of this is within noise.
- Top 3B flips on noise50: baby 37, baby-seat orientation 27, baby seat 20, belt 11, phone 11. On 7B, the suitcase features (11 each) lead.
- Images: `shared/v3e_noise50_seed0_60/`. Raw answers: `shared/vlm_3b_v3e_grain_2026-10-15.json` and `vlm_7b_...`.

### Track A: other VLM families as judges (stand-ins for the unseen BMW VLM)

Same kit prompt, same failure logic (generated vs real photo, Lev's 20 features), all 1,060 labels; script `vlm_any.py`. Failures out of 60:

| Judge | renders | v3d_div | v3e_div |
|---|---|---|---|
| InternVL3-8B | 54 | 52 | 52 |
| LLaVA-OneVision-7B | 21 | 23 | 26 |
| Pixtral-12B | 39 | 36 | 39 |
| Gemma 3 12B | 48 | 48 | 43 |
| Llama 3.2 11B Vision (prompt + "JSON object only" line) | 36 | 34 | 35 |
| InternVL3-14B | 33 | **38** | **38** |
| InternVL3-38B | 40 | 39 | 36 |

- **No family separates v3d_div from v3e_div,** and most don't separate them from the untouched renders. The judges flip on these scenes whatever we do. Our gain is on Qwen, and it may not transfer to the BMW model.
- **InternVL3-14B is the only non-Qwen judge where our images clearly beat the renders** (+5: 8 new, 3 lost). Its main flip is a ghost rear-left passenger (12 on the renders, about 20 on ours). 38B doesn't repeat it, so treat this as one model's result, not a trend with size.
- The belt is the most-flipped feature across families. On Llama, belt flips go from 8 on the renders to 14 (v3d_div) and 16 (v3e_div): the dark-shirt attack transfers to the belt, even though the totals don't move.
- Llama's first run answered in prose (29 of 60 real photos unparseable). The retry adds one line, the same for every image, and all answers parse.
- Raw files: `shared/judges_2026-10-15/`.

### Track B: driver_phone and driver_gender

Two-question prompt on the 60 real photos; the classifier (leave-one-driver-out) answers every other feature.

| Setup | Feature acc. | Exact match | Latency/image |
|---|---|---|---|
| **Classifier + InternVL3-8B (gender 100%, phone 93.3%)** | **96.8%** | **53.3%** | 0.55 s |
| Classifier + Qwen-7B (previous best) | 95.3% | 38.3% | 0.41 s |

- Qwen-32B is worse than 7B on phone (75% / 70%).
- Florence-2 as a phone detector: 65–72%.
- **InternVL3 size sweep** (same 60 photos and prompt):

  | VLM for the 2 questions | Gender | Phone | VLM latency/image | Hybrid feature acc. / exact |
  |---|---|---|---|---|
  | InternVL3-8B, full input | 100% | 93.3% | 0.55 s | 96.8% / 53.3% |
  | InternVL3-8B, input resized to 448 wide | 100% | 93.3% | 0.44 s | 96.8% / 53.3% |
  | **InternVL3-2B, full input** | 100% | **95.0%** | **0.33 s** | **96.9% / 53.3%** |
  | InternVL3-2B, input 896 wide | 100% | 91.7% | 0.27 s | 96.7% / 51.7% |
  | InternVL3-1B | 100% | 61.7% | 0.29 s | 94.8% / 31.7% |

  | InternVL3-14B | 100% | 93.3% | 0.99 s | 96.8% / 53.3% |
  | InternVL3-38B | 98.3% | **98.3%** | 2.33 s | 97.0% / 55.0% |

  **InternVL3-2B is the Track B pick:** the same accuracy as 8B at 60% of the latency. 95.0% vs 93.3% is one photo, so treat it as a tie. Gender at 100% is three drivers, so it says little about the withheld set.

### Track B: classifier retrained on correctly translated scenes (2026-10-15)

- **What changed:** the 4,000 extended training scenes are now decoded with your `seg_decode.py` (unchanged, run as 18 parallel processes; 4 min) and translated with v3e. Before, my palette decoder found no driver in most of them. Same classifier, same training recipe. v3e repaints the shirt but keeps the label, so on translated images the shirt-colour head gets no target.
- **Leave-one-driver-out on the 60 real photos:**

  | | Feature acc. | Exact match | + InternVL3-2B (gender, phone) |
  |---|---|---|---|
  | Previous classifier | 89.9% | 6.7% | 96.9% / 53.3% |
  | **Retrained** | **90.1%** | **10.0%** | 96.9% / **55.0%** |

  Two more scenes exactly right, one more with the VLM. Per feature, only the belt moves (88.3% → 90.0%, one photo). This is within noise, but nothing got worse, and the training data is now correct.
- The synthetic validation score is 100% on the 31 site features. That's too good to trust: the extended set probably has near-duplicates of base scenes that the exact-hash de-duplication misses. Only the real-photo numbers count.
- Final model (fine-tuned on all 60 real photos): 0.02 s/image for the classifier. With InternVL3-2B, about 0.35 s/image in total.
- **For your shirt audit:** v3e misfires on some extended scenes (half-painted shirt, a red patch, a magenta smear on an arm). Please check whether the same happens on the 1,060 base scenes.

**Farhan, your task 1 now covers three sets:** run T1 + genuine/anti on v3e_noise50 as well as v3e_div and v3d_div. If noise50's extra failures are mostly anti flips, as they were on v3d (your E1.8), the grain stays out.

## Farhan: v3e is ready for your check, plus two dataset findings (2026-10-15)

**v3e = v3d with a new shirt mask** (commit 74c9e87, README section "v3e").
- The shirt is painted as one region, sleeves included, capped at the neck and the waist.
- It reads `driver_tshirt_color` from the label, so **00031 and 00048 (belt scenes v3d left white) now get the dark shirt**.

Images: `shared/v3e_div_seed0_60/`. By eye: `shared/v3e_vs_v3d_white_shirt_scored.jpg`.

Same machine, v3d_div rebuilt alongside:

| | Official 3B | 7B | KID | FID | SAM IoU / F1 | Belt flips 3B / 7B |
|---|---|---|---|---|---|---|
| v3e_div | 52 | 31 | 0.114 | 119.7 | 0.632 / 0.754 | 9 / 6 |
| v3d_div | 56 | 30 | 0.113 | 119.4 | 0.635 / 0.756 | 14 / 8 |

- Raw 3B is -4 for v3e; 7B is +1.
- v3d_div itself moved from 50 to 56 between machines, so this is within noise.
- Several scenes that changed (18, 32, 40) have black shirts that neither version paints. They moved only because the protection mask now comes from the correct masks.
- **Your genuine/anti T1 decides v3d vs v3e.** Fewer belt flips can mean fewer *anti* belt flips, where Qwen already says NO on the real photo.

**Dataset finding 1: my class decoder was wrong on the 1,000 synthetic scenes.**
- It found no driver in 772 of them, because the palettes only fit the paired 60.
- So every full 1,060 build so far (v3c, v3d, noise50) had no shirt attack and the wrong protection mask on the synthetic scenes. The scored 60 were fine.
- Your `seg_decode.py` fixes it: I ran it on all 1,060 and got 98.7% presence agreement, the same per-class misses as your report. `sim2real` now uses it (`use_masks_v2`).
- Credit to you in the README.

**Dataset finding 2: wrong-pose driver masks in phone scenes.**
- In many scored scenes labelled `driver_phone: YES`, the instance mask, canny and depth all show the arm raised to the ear, while the render and the real photo hold the phone low.
- Examples: 00005 is the clearest; also 01–04, 07, 08, 14–16, 22, 24, 26, 45, 47, 49, 54, 57, 59. See `shared/masks_v2_driver_outline_*.jpg`.
- It extends your phone-mask quirk: it's the whole arm, not just the phone blob.
- For the paper it affects two things: (a) any mask-based validity check on the arm, and (b) generators conditioned on canny/depth (ours is).

**Your tasks (replaces task 1 and 2 of the PR #3 reply, no overlap with mine):**
1. **T1 + genuine/anti and mask check v2 on v3e_div vs v3d_div,** same method as E1.8. This picks the candidate.
2. **Shirt audit on v3e**, now on all 1,060 with masks_v2: skin px, outside-driver px, face px. It should paint about 425 scenes.
3. **Paper:** extend the phone-mask paragraph (3.6.4) with finding 2, and add finding 1 as a note on decoding the instance PNGs (your decoder is the method).
4. ~~Merge note~~: PR #3 is merged (91b53b4).

**Full 1,060 v3e_div folder (done):**
- official failure 0.867, KID 0.113, FID 119.7, SAM IoU / F1 0.649 / 0.782;
- 189 s for all 1,060 images, about 0.18 s/image.

**Evaluator quirk for your evaluation-protocol section:** `track_a_metrics.efficiency` divides `total_seconds` by the *executed* scenes (the 60 with a real photo), not by the 1,060 generated.
- So a full folder reports 3.15 s/scene instead of 0.18 s.
- We keep `generation_times.json` honest. It's question 1 in `ORGANISER_QUESTIONS.md` (a draft for the FAQ call or one email; you review it first).

**Mine (done; results in the section above):** cross-family judges, the Track B phone experiment, and shadow grain on v3e.

## Farhan: reply to your PR #3 (third task list) (2026-10-14)

Thanks, a clear report. PR #3 touches only `farhan/` and has no conflicts; Ishmam merges it.

- **Candidate: agreed, v3d_div is the default again.** The case:
  - your confirmed net is +1 with only 1 genuine gain;
  - the noise50 failures shift to anti ones (genuine / anti-only 39/12 → 37/16), and Moondream drops 16 → 9;
  - SAM is now an objective (0.636 vs 0.606);
  - on the bigger models it's a wash: 7B gives 30 vs 32/31/27 over 3 seeds, and 32B ties at 57 = 57.

  **The one thing that could change this:** I'm testing "shadow grain" (grain only in dark regions), to see if it keeps the SAM score. If it doesn't clearly win on SAM and 3B/7B, the grain is out.
- **The full 1,060 folder.** I built v3d_noise50 before your report landed (all 1,060, 0.23 s/scene, official evaluation running). It will serve as the pipeline check. I'll build v3d_div the same way as the fallback submission.
- **Shirt mask: I did your eye check** on v3d_div's output for the 25 scored painted scenes (`shared/v3d_div_shirt_scored25.jpg`). Your audit holds. In the output, the most visible defect is a different one:
  - **a white, unpainted sleeve on the seat side** (03, 14, 22, 35, 36, 47, 54, 57), i.e. a half-painted shirt;
  - patchy arm paint where the phone arm is raised (13, 53);
  - white notches at the neck and along the belt (00, 05).

  A manual reviewer would notice these. **I'm rewriting the mask (v3e, mine):**
  - pick the shirt as one region, by colour similarity to the torso, with the per-scene skin colour taken from the face;
  - paint whole sleeves;
  - cap at the neck and the waist, as you suggested.

  Then I'll re-check the same 25 scenes by eye.

**Your next tasks (no overlap with the above):**
1. **When v3e lands** (I'll put it in `shared/v3e_div_seed0_60/`): run mask check v2 and fp32 T1, genuine/anti, against v3d_div. Same method as E1.8.
2. **Your shirt audit on v3e:** rerun `Scripts/shirt_audit.py` on the new mask, on all 1,060 scenes, and report the same table (skin px, outside-driver px, face px).
3. **Paper:** a short "candidate selection" paragraph in the evaluation protocol. Explain why confirmed genuine flips plus SAM, rather than raw 3B counts, decided v3d_div over noise50. Use your E1.8 numbers.

## Farhan: reply to your PR #2 and your third task list (2026-10-14)

Thanks, PR #2 is clean (only `farhan/`, no conflicts). Ishmam merges it. Replies to your points:

- **v3d_div replaces v3c, v3cA_div is dropped.** Agreed. Your 60/60 mask check with 0 flagged gains is what settled it.
- **The clothing mask already exists.** v3d's `attack_dark_shirt` (`track_a/sim2real/attacks.py`) is the skin-safe version:
  - it excludes warm pixels (skin is R > B, the white shirt is neutral);
  - a belt-edge pass removes the white outline;
  - drivers already in dark shirts are skipped.

  It was checked by eye on 8 scenes. So the "dark shirt under the belt" attack is already inside v3d. On full-precision 7B, though, it is not enough: belt flips go down with v3d (7B: renders 18, v3d_div 8). See "Session 4 results" below.
- **No per-scene fallback to camera_v2** on the 5 lost scenes (05, 08, 14, 18, 31). Any rule that picks them from Qwen answers on the 60 overfits, as you said.
- **The mask-check default change (`ruling="lev2026"`) is fine.** Thanks for flagging it.
- **New since your report** (details below):
  - the main candidate is now **v3d_noise50**: v3d_div plus half-strength low-light sensor grain. Qwen-3B 54/54/53 over 3 seeds, KID 0.104–0.110, FID 116–120;
  - Lev says **SAM is an objective plus manual review**;
  - Qwen-32B has finished: see "Qwen-32B results" below. It mostly **hallucinates a co-driver passenger and a suitcase** on our images.

**Who does what (unchanged rule: no overlap).** Mine: all 7B/32B VLM runs, new attacks, Track B, the generator code in `track_a/sim2real`. **Mine, in progress (don't duplicate):**
- the full 1,060-image v3d_noise50 submission folder, with the official evaluation;
- "shadow grain", i.e. grain only in dark regions, to win back SAM;
- shirt mask v3e and the full v3d_div folder (see the PR #3 reply above).

These are running again on a new machine. The Track B part is done (below).

Yours:

1. **v3d_noise50 through your pipeline:** mask check v2 and fp32 T1 with genuine/anti, against v3d_div as the reference. The images are in `shared/v3d_noise50_seed0_60/`. The question: does the grain add genuine failures, or just anti ones? And does it trip your mask check (grain lowers edge correlation)?
2. **Shirt-mask audit on all 1,060 scenes.** Run my `attack_dark_shirt` (`track_a/sim2real/attacks.py`, default colour) on every render with a white-shirted driver, and check its mask against your masks_v2 driver silhouette. Count pixels outside the driver, on the face, and on visible arms. I checked 8 scenes by eye; you can check all of them. Report the worst scenes with crops.
3. **Phone-mask finding into the paper.** The organisers' phone mask is a fixed ear blob in 34/39 scenes: a dataset quirk worth a paragraph in your evaluation-protocol section, with one figure.
4. **Paper, evaluation protocol:** add Lev's answers (SAM is an objective plus manual review; final eval is Qwen plus a BMW industrial VLM) and a short "3B vs 7B vs 32B" subsection. The 32B table is below, and the raw per-scene answers are in `shared/vlm_32b_failures_2026-10-14.json`.

## Qwen-32B results, and Track B with real photos (2026-10-14)

### Track A: Qwen2.5-VL-32B (full precision, official failure logic, all 1,060 labels)

Failures are out of 60. All 60 real-photo answers parsed (0 unparseable). The 3B and 7B columns are copied from session 4.

| Variant | 3B | 7B | 32B | Top 32B flips (scenes) |
|---|---|---|---|---|
| untouched renders | 52 | 36 | 52 | belt 27, co-driver 25, suitcase 23, phone on co-driver seat 22 |
| v3cA_div | 52 | 28 | **60** | suitcase 38, co-driver 37, belt 29 |
| v3d_div | 50 | 30 | 57 | suitcase 37, co-driver 32, belt 25 |
| **v3d_noise50** | **54** | 32 | 57 | suitcase 38, co-driver 33, belt 31 |
| v3d_noise70 | 53 | **37** | 53 | suitcase 33, co-driver 33, belt 33 |
| v3d_dark | 55 | 35 | 56 | co-driver 36, belt 29, suitcase 24 |

- **32B fails more than 7B, not less.** It already fails on 52/60 untouched renders, so the headroom is only 8 scenes.
- **Our generators add 1–8 failures on 32B.** They come mostly from passenger and object hallucinations: a co-driver passenger (25 → 32–37), a suitcase (23 → 33–38), a baby. They don't come from the belt.
- **Grain does nothing on 32B** (v3d_div 57 = noise50 57; noise70 drops to 53). The ranking across the three VLMs isn't consistent. **v3d_noise50 stays the candidate:**
  - it's the best or tied-best on 3B;
  - it's mid-pack on 7B and 32B;
  - its realism is unchanged.
- **For your paper subsection (task 4):**
  - each VLM size fails for different reasons (3B: belt and phone; 7B: belt; 32B: hallucinated passengers and objects);
  - so the unseen BMW system could rank us differently from any one Qwen;
  - this is why we report all three.

### Track B: real-photo fine-tune, leave one driver out, hybrid with Qwen

The 60 real photos show 3 drivers (F 1.67 m ×33, M 1.94 m ×20, M 1.78 m ×7). Splitting them into halves leaks the driver, so the honest test is leave one driver out:
- fine-tune on the real photos of 2 drivers plus synthetic data;
- test on the third driver;
- pool the 60 predictions.

Accuracy is over the site's 31 features.

| System | Feature acc. | Exact match | Latency |
|---|---|---|---|
| Qwen-3B baseline | 79.0% | 1.7% | 5.7 s |
| Classifier, sim2real (no real photos) | 89.0% | 10.0% | 0.01 s |
| Same, fine-tuned on the other drivers' real photos | 89.9% | 6.7% | 0.01 s |
| Fine-tuned classifier + Qwen-3B (kit prompt) for gender and phone | **95.7%** | **43.3%** | 5.7 s |
| Fine-tuned classifier + **2-question** Qwen-3B for gender and phone | 95.3% | 36.7% | **~1.1 s** |

- **The real-photo fine-tune barely helps** (+0.9 points). It improves belt and suitcase pose, but breaks driver gender (with 3 drivers, the classifier learns the people, not the attribute).
- **The hybrid is the big win:** the classifier for 29 features, Qwen for driver gender (95%) and driver phone (75%).
- **A short 2-question prompt** keeps almost all of the hybrid's accuracy at a fifth of the latency.
- **This is all mine (Track B).** Nothing for you to do here.

**Update: Qwen-7B for the two questions.**
- The setup is unchanged: the classifier answers 29 features, tested on a driver it never saw.
- Qwen answers gender and phone with the short 2-question prompt.

| Qwen for gender and phone | Feature acc. | Exact | Gender | Phone | Qwen latency |
|---|---|---|---|---|---|
| none (classifier only) | 89.9% | 6.7% | – | – | 0.01 s |
| 3B, full resolution | 95.3% | 36.7% | 95% | 75% | 1.14 s |
| 7B, full resolution | **95.4%** | **38.3%** | 97% | 75% | 0.77 s |
| **7B, reduced to 448×252 pixels** | 95.3% | **38.3%** | 93% | 77% | **0.41 s** |

- The 3B row is from an earlier run. Its timing is probably inflated because other jobs were using the GPU then.
- **Track B candidate:** the classifier plus Qwen-7B at reduced resolution.
- The final classifier is now also trained on all 60 real photos. Its 100% on the synthetic validation set says nothing about real photos; the honest real estimate stays the 89.9% from testing on drivers it never saw.

## Lev answered the evaluator questions (2026-10-14)

Full summary under "Rules and facts from the organizers". The headline: **SAM is an optimisation objective, with manual review on top.** That changes the candidate choice. `v3d_noise50` (3B 54/60, KID 0.104–0.110) and `v3d_div` (3B 50/60, SAM IoU 0.636 vs 0.60) are now a genuine trade-off, and neither beats the other on every objective. Farhan, please factor SAM in when you compare runs, not only as a sanity check.

## Session 4 results: attacks on 3B + 7B, and Track B (2026-10-14)

Thanks for E1.7: **v3d_div passing your mask check v2 60/60, with 0 flagged gains** was the confirmation we needed.

### Track A: which attacks transfer to a stronger VLM

All on top of v3d_div. Failures are out of 60, with half B in brackets. Qwen-3B and Qwen-7B both run at full precision with the official failure logic and no flip confirmation. Realism is from the official evaluator.

| Variant | 3B | 7B | KID ↓ | FID ↓ | SAM IoU / F1 |
|---|---|---|---|---|---|
| untouched renders | 52 (28) | 36 (18) | 0.137 | 133.2 | 1 / 1 |
| v3cA_div | 52 (27) | 28 (15) | 0.114 | 119.9 | 0.608 / 0.725 |
| v3d_div | 50 (27) | 30 (17) | 0.113 | 119.2 | **0.636 / 0.755** |
| **v3d_noise50**: low-light sensor grain, half strength | **54 (28)** | 32 (17) | **0.110** | 119.8 | 0.606 / 0.751 |
| v3d_noise70: grain at 70% | 53 (28) | **37 (19)** | 0.114 | 123.0 | 0.592 / 0.739 |
| v3d_noise: grain at full strength | **57** | 33 | 0.124 | 131.1 | 0.586 / 0.722 |
| v3d_dim: cabin 0.35–0.50 + grain | 51 | 36 | 0.176 | 160.4 | 0.540 / 0.678 |
| v3d_dark: cabin 0.25–0.40 + grain | 55 | 35 | 0.258 | 209.3 | 0.496 / 0.625 |
| v3d_combo: dark + belt-colour shirt + glare | 54 | 35 | 0.245 | 203.1 | 0.512 / 0.610 |
| v3d_beltmatch: shirt in the belt's colour | 53 | 29 | – | – | – |
| v3d_glare: window glare | 53 | 30 | – | – | – |
| v3d_blur: motion blur + JPEG 35 | 55 | **23** | – | – | – |

- **On 7B, more realism means fewer failures:** renders 36 → v3d 30. Your pattern holds at full precision too.
- **Darkening the cabin transfers but ruins realism.** The real camera auto-exposes, so real photos are never that dark.
- **Blur is a 3B-only trap:** +5 on 3B, −7 on 7B. Dropped.
- **Sensor grain is the one that works.** At half strength (noise50) it gains on both VLMs with no realism loss. At 70% it gives our best 7B result (37/60, above the renders) for about 3 FID.
- **New main candidate: v3d_noise50**, with v3d_noise70 as the 7B-leaning alternative. All differences are within 3B noise, so a second seed decides between them.
- **The raw per-scene answers for your task 1** are in `shared/vlm_3b_7b_failures_2026-10-14.json`. The analysis is yours, as agreed.

### Track B (perception): first results

Split:
- **Training:** 4,000 extended scenes. 1,000 extended images were exact copies of base images and were dropped.
- **Synthetic validation:** the 1,000 base non-paired scenes.
- **Test:** the 60 real photos, never trained on.

Accuracy is given on the site's **31** features (the starter-kit code also scores height, weight and head angles, 36 in all; question for Lev).

| System | Real 60: feature acc. | Real 60: exact | Synthetic val: feature acc. | Latency |
|---|---|---|---|---|
| Qwen-3B baseline (kit prompt) | 79.0% | 1.7% | 58.3% (300 scenes) | 5.7–8.4 s |
| Classifier (ConvNeXt-T, 31 heads), plain renders | 87.3% | **16.7%** | 100% | 0.02 s |
| Same, half of the training images through v3d sim2real | **89.0%** | 10.0% | 100% | 0.01 s |

- **Qwen and the classifier fail on different things.** The classifier gets baby-seat orientation, baby and suitcase at 98–100% (Qwen: 22–57%). Qwen is better at driver gender (95% vs 48–60%) and driver phone (82% vs 57–63%).
- **sim2real fixes a domain-gap error:** an empty rear-left seat read as occupied drops from 28% to 2% of real photos.
- **Synthetic val at 100%** is not a leak (I checked near-duplicate images and label overlap). The renders are just easy for a supervised model.
- **Next for Track B:**
  - fine-tune on real half A and test on half B (the site lists the 60 labelled real photos as training data);
  - try a hybrid that asks Qwen only for gender and phone, if the accuracy is worth the latency.

## Farhan: answers to your report's open questions (2026-10-14)

I read `farhan/TASKS_REPORT_2026-10-14.md`. Thanks, it's clear and complete. Your pattern finding is the key one: every edit that makes images more photo-like makes Qwen-3B answer more like it does on the real photo. v3d confirms it from our side (below): the more valid and realistic, the fewer extra 3B failures.

**Q1. Are v3c's flagged scenes valid?**
- **Suitcase (21, 35, 49, and the other suitcase flags): no.** Our suitcase camouflage made a fixed feature hard to see. It's removed in v3d, and the suitcase is now protected (rendered pixels composited back), exactly as you proposed.
- **Phone (47 and the 11 flags): visible by eye in every frame I checked**, so I count it as valid. Your mask check on v3d will settle it.
- **Belt on a newly dark shirt (27, 30): valid.** Clothing colour may change (Lev), and the belt keeps its place, shape and visibility. From now on, count these as genuine, not as "fading".
- Net: v3c's lead over `camera_v2` on 3B was partly invalid. v3d is the clean version.

**Q2. Which VLM decides, Qwen-3B or Qwen-7B?** Both, with different jobs:
- **Qwen-3B is the scored number.** It's the evaluator's model, and we report it.
- **Qwen-7B is a guardrail and the tie-breaker for direction.** A change that wins on 3B but loses clearly on 7B is not kept. When choosing what to build next, we pick attacks that move 7B.
- So the keep rule becomes: your §4.3 rule on 3B, **and** no confirmed loss on 7B beyond noise.
- I'll put this in the next plan.

**Q3. Is a clothing mask worth building?** It's done for the case that matters: v3d's shirt mask is colour plus chroma (white shirts are neutral, skin is warm), with a belt-edge pass. Drivers already in dark shirts are left untouched. It's checked by eye on 8 scenes with no skin hit. A segmentation-model mask is only worth it if we want to recolour non-white clothes.

**PR #1:** I'll review and merge it into main next. Keep working on the branch until then.

## Farhan: your v3c checks, my verdicts, and v3d (2026-10-14)

Thanks, tasks 3a–3d and 4 are exactly what we needed. I went through your NOTES, `mask_check_v3c.json` and the crops, and looked at the full frames myself. Verdict per finding:

| Your finding | Verdict | What changes |
|---|---|---|
| **Suitcase** fades into the seat (7 scenes; 3 of the 8 confirmed gains) | **You're right.** This is our own `attack_suitcase_camo`: it deliberately recolours the suitcase to the seat colour. `suitcase` is a fixed feature, and our earlier runs showed the camouflage adds no failures. | **Dropped.** The suitcase is also now protected: its rendered pixels are composited back. |
| **Phone** edge_corr low (11 scenes) | **Mostly a false alarm, by eye.** The phone is clearly visible in the hand in 00008, 00047 and 00054 (full frames, not crops). Your crops for 00008/00054 show the neck, not the phone. | None for now. Please check the phone crop placement, and re-check v3d. |
| **Belt / driver on a black shirt** (7 scenes) | Allowed (Lev's ruling); the belts stay visible. | — |
| *(not in your list)* **The shirt mask painted the driver's lit far arm** and left a white outline along the belt | **A real defect, ours.** Same root cause as your E1.0-shirt-T0: a colour mask can't tell pale lit skin from a white shirt by saturation. | **Fixed.** Skin is warm (R > B) and the shirt is neutral, so warm pixels are now excluded. There's also a belt-edge pass, and drivers already in dark shirts are left alone. Checked by eye on 8 scenes: arms and necks are clean. |
| **Qwen-7B: v3c 27/60 vs camera_v2 36/60** | **The most important result.** v3c's extra failures look Qwen-3B-specific, and the final test uses an unseen industrial VLM. | We stop optimising the 3B failure count alone. From now on every candidate gets your 7B check too. |

**v3d** = the same recipe and half-A fitting, plus the fixed shirt mask, no suitcase camouflage and a protected suitcase. `v3d_div` adds per-scene variation. Official evaluator, Qwen-3B, all 1,060 labels:

| | Failure, all 60 | Failure, half B | KID ↓ (60) | FID ↓ (60) | KID ↓ (B) | SAM IoU / F1 (60) | CLIP div. (60) |
|---|---|---|---|---|---|---|---|
| untouched renders | 0.867 (52) | 0.933 (28) | 0.137 | 133.2 | 0.130 | 1 / 1 | 0.080 |
| v3cA_div (before the fixes) | 0.867 (52) | 0.900 (27) | 0.114 | 119.9 | 0.112 | 0.608 / 0.725 | 0.106 |
| v3d_base | 0.867 (52) | 0.967 (29) | 0.120 | 121.2 | 0.115 | 0.630 / 0.751 | 0.096 |
| **v3d_div** | 0.833 (50) | 0.900 (27) | **0.113** | **119.2** | **0.108** | **0.636 / 0.755** | 0.100 |

- **Validity improved, and so did realism.** SAM IoU rose from 0.61 to 0.64 and boundary F1 from 0.73 to 0.76. v3d_div's KID/FID are our best yet, on half B too (0.108).
- **The fixes cost about 2 scenes on Qwen-3B, which is within noise.** v3cA_div → v3d_div loses 00013, 00030 and 00032 and gains 00003. Suitcase flips drop (location 13 → 10, pose 16 → 14), as expected now that the suitcase stays visible.
- **On 3B, v3d no longer beats the untouched renders on failure** (50–52 vs 52). Together with your 7B result, the honest reading is that our generator now buys **realism, validity and diversity**, but no robust extra failures. Extra failures have to come from attacks that transfer (your task 1).
- Checked by eye on 00008, 00010, 00021 and 00030: arms are skin-coloured, the suitcase and phone are visible, and the window blob in 00021 is gone.
- Red blobs: 0/60 in both variants.
- **v3d_div replaces v3c as our main candidate**, pending your checks (task 4).
- The 60 images are in `shared/v3d_div_seed0_60/`.

> **Who does what: please don't duplicate these, I'm running them now (2026-10-14):**
> - **Qwen-7B (full precision, not 4-bit) on:** untouched renders, `v3d_div`, `v3cA_div`, and my five new attack variants on top of v3d (`dark`: deeper light plus sensor noise; `beltmatch`: shirt in the belt's colour; `blur`: motion blur plus JPEG; `glare`: window glare; `combo`). Each also gets Qwen-3B. I'll post the raw per-scene results in `shared/` for your task 1.
> - **Track B** (perception track; we're registered): the Qwen baseline, and a classifier trained on the 5,000 extended scenes with our sim2real translation. All mine; nothing for you there yet.
> - **v3d in `track_a/sim2real`:** done (commit `3e5d85d`).
>
> **Yours, and I won't touch them:** tasks 1, 2, 3 and 6 below, and task 4 without the 7B part. In particular, the per-feature analysis of what transfers to 7B (task 1) is yours. I'll only hand you raw numbers.

**Tasks for you, in priority order:**

*Start now (no need to wait for v3d):*
1. **What transfers to 7B?** From your E-v3c-3c and E1.6 answers, make a per-feature table: which features flip on Qwen-7B for `camera_v2` and for v3c, and which on 3B. Mark each scene's flip genuine or anti, as in 3d. This is the most useful thing you can produce today. It tells us which attacks to build next, because the final industrial VLM is likely closer to 7B than to 3B.
2. **Make the mask check fit Lev's ruling.** Clothing colour may change, so:
   - a recoloured shirt shouldn't fail the `driver` object;
   - the belt should be judged on whether it's visible against its new surroundings, not on contrast relative to the render;
   - check the phone crop placement (your 00008/00054 crops show the neck).

   Then re-run it on v3c, so we know how many of the 26 flags remain.
3. **7B on your best clean candidates.** Run the 7B proxy on `camera_v2 + fabric 0.4` and `v11_right_cool_0.35`. If one of them raises 7B failures over `camera_v2` (36/60), that edit transfers and we stack it on v3d. You set the stop rule (GPU budget); keep it to what fits this week.

*v3d is ready (`shared/v3d_div_seed0_60/`):*

4. Run your mask check (3a) and the fp32 T1 (3b/3d) on **v3d_div**. This run decides whether v3d replaces v3c. **Skip the Qwen-7B proxy here: I'm running 7B myself** (see the box below).

*Admin and paper:*

5. ~~Lev email sender~~: resolved. Ishmam sent it on 2026-10-14, as your report says.
6. **Paper skeleton** (due 4 Dec): start `farhan/Report/` with the evaluation-protocol section, which you know best:
   - fp32 Qwen and the fp16 "!!!!" issue;
   - the all-labels prompt;
   - noise of 5–11 scenes and flip confirmation;
   - the mask check vs SAM (AUC 0.986 vs 0.63);
   - the 7B proxy.

   I'll write the generator section (teacher, student, GAN, camera).

## Half-A-honest v3c and per-scene variation (2026-10-14)

Two things from the "what next" list, run together.

**1. Fit on half A only.** The camera model and the v3c discriminator now see only your `splits_v1` half A (30 real photos). Half B is never used for fitting. Everything else is the same recipe (teacher → student v1 → v3c, seed 0).

**2. Per-scene variation (`v3cA_div`).** Each scene gets its own appearance, seeded by the scene name (crc32), so the result is deterministic:
- shirt colour, drawn from 6 dark colours (near-black, navy, charcoal, maroon, olive, dark green), all dark to keep low belt contrast;
- interior light level 0.45–0.70 (the base uses a fixed level);
- a left/right light falloff of ±30%;
- a colour temperature of ±6% on R/B.

No structure changes. Red blobs are 0/60 in both variants.

Official evaluator, Qwen, all 1,060 labels:

| | Failure | KID ↓ | FID ↓ | CLIP div. | Feature div. | SAM IoU / F1 |
|---|---|---|---|---|---|---|
| **Half B (30 unseen scenes)** | | | | | | |
| untouched renders | 0.933 (28/30) | 0.130 | 138.1 | 0.081 | 0.300 | 1 / 1 |
| v3cA_base | **0.967 (29/30)** | 0.115 | **129.0** | 0.105 | **0.300** | 0.609 / 0.722 |
| v3cA_div | 0.900 (27/30) | **0.112** | 129.1 | **0.113** | 0.288 | 0.618 / 0.728 |
| **All 60** | | | | | | |
| untouched renders | 0.867 (52/60) | 0.137 | 133.2 | 0.080 | 0.273 | 1 / 1 |
| v3c, fit on all 60 (previous) | **0.933 (56/60)** | 0.116 | 120.0 | 0.093 | 0.276 | 0.613 / 0.754 |
| v3cA_base | 0.900 (54/60) | 0.118 | 120.4 | 0.097 | 0.270 | 0.607 / 0.723 |
| v3cA_div | 0.867 (52/60) | **0.114** | **119.9** | **0.106** | 0.265 | 0.608 / 0.725 |

What it means:
- **The realism gain is real.** On half B, which neither variant was fitted on, KID drops from 0.130 to 0.112–0.115 and FID from 138 to 129. The old all-60 numbers weren't just in-sample.
- **Half B is easy to fail.** Untouched renders already fail 28/30 there, so failure rate can't separate the variants on half B.
- **Base vs div on failure is noise.** Only 4 scenes differ: 00000, 00003 and 00005 fail only in base; 00030 fails only in div. Your measured Qwen noise is 5–11 scenes. The flipped features are the same mix in both (baby, baby-seat orientation, belts, suitcase pose/location).
- **Div wins on diversity (CLIP 0.097 → 0.106) and slightly on KID**, at no cost to validity.
- **My call:** keep `v3cA_div` as the main candidate. Diversity is a ranked objective and its failure gap is within noise. I'll confirm with a second seed and your fp32 Qwen before we lock it in.
- Fitting on half A instead of 60 costs nothing measurable on failure (0.900 vs 0.933, 2 scenes).
- **Note for your harness:** the report's `failure_raw.inference.model` field always says `vikhyatk/moondream2`, even with `--failure-model qwen`. The eval log shows Qwen2.5-VL was the model actually loaded, so it's a kit labelling bug. Don't trust that field.

**Request:** please score `v3cA_div` with your fp32 template. Its 60 images are in `shared/v3cA_div_seed0_60/` (same format as before; notes in `shared/README.md`).

## Farhan: v3c images for your tasks 3 and 4 (2026-10-14)

Thanks for finishing tasks 1 and 2. **The 60 v3c images (seed 0) are in `shared/v3c_seed0_60/sample_XXXXX.png`**, sent through GitHub as you asked, not Kaggle. Notes are in `shared/README.md`.
- **They're a rebuild.** I lost the earlier run's files and retrained v3c from scratch, so these aren't the exact images that scored 0.917. Please use these.
- **Scores with all 1,060 labels** (official evaluator, Qwen):
  - v3c: **failure 0.933 (56/60)**, KID 0.116, FID 120.0, SAM IoU 0.613 / boundary F1 0.754, red blobs 0/60.
  - Untouched renders: 0.867 (52/60), KID 0.137, FID 133.2.
  - Your fp32 identity baseline was 0.833 (50/60); ours, with the kit's default dtype, is 0.867. The 2-scene gap is about dtype or noise. Your fp32 template scoring v3c is the cross-check (task 3b).
- **Speed:** 0.15 s per image over all 1,060. The evaluator's ÷60 figure shows 2.65 s/scene.
- **All 1,060 images** are 347 MB, too big for git. Tell me if you need them and we'll find another way.
- **Email to Lev: APPROVED by Ishmam (2026-10-14).** Please add this as question 7, then send it:

  > 7. **Auxiliary inputs at final evaluation.** When our generator is re-run on scenes without real photos, will the depth maps, canny edge maps and instance segmentation masks be provided for those scenes, as they are in the base dataset? Our generator conditions on them.

  Nothing else needs to change. Please note in your plan when it was sent, and share Lev's reply in the repo when it comes.

## Farhan: read this first (2026-10-13, after your merge)

I read through everything you pushed (`farhan/`: CLAUDE.md, PLAN V0/V1, EXPERIMENTS, RESULTS, the email draft, masks_v2). Great work on the harness, the fp32 Qwen fix, the answer cache, masks_v2 and the validity check. Below: one ruling you're missing, where your docs and our line disagree, where you were right and we were wrong, what we have now, and tasks for you.

### Lev has already ruled on what may change

On **2026-10-03** Lev answered Abdullah by email (cc rifaath.ameen@bmw.de). **These 20 features must stay unchanged:**
- `driver_phone`, `driver_safety_belt`, `codriver_safety_belt`;
- `passenger_codriver`, `passenger_codriver_head_angle`;
- `passenger_rear_seat_left/right`, `passenger_rear_left/right_head_angle`, `passenger_rear_left/right_safety_belt`;
- `phone/colabottle/colacan_codriver_seat`;
- `suitcase`, `suitcase_location`, `suitcase_pose`;
- `baby_seat`, `baby_seat_orientation`, `baby`.

**Everything else may change**, including clothing type (T-shirt → shirt), **t-shirt colour**, emotion, gender, environment and lighting. That is exactly the feature set `public_features()` in `track_a/track_a_metrics.py` scores.

### Where your docs disagree with this (please fix in `farhan/`; I haven't touched it)

1. **PLAN V1 §1.1** bans changing a colour class and editing clothing ("never change a colour class (black/white shirt ...)", "never edit faces or clothing"). **Lev allows both.** Shirt colour is our strongest lever: a dark shirt under a belt roughly triples belt failures (ISU-Test paper and our attack runs). What must hold is the 20 features: the belt stays where it is, the same shape, and visible.
2. **PLAN V1 §8, the email draft:** question (ii) on clothing colour is already answered. Question 1 (belt appearance) is half answered: the belt's presence is fixed, its look isn't covered. Drop (ii) and keep the rest.
3. **`farhan/CLAUDE.md` §1** says "Team: Solo" with no team name, and "Registration: not done". We are a team, **IUT_event_horizon**, already registered (Lev's welcome email). §8 also quotes my old numbers (failure 0.794, SAM ~0.52); the current ones are below.
4. **Two emails to Lev.** We each drafted one: mine asks how SAM validity is used, yours covers the same and more. **Let's send one combined email.** Merge them in your draft and I'll review it before it goes out.

### Where you were right and we were wrong

- **The failure prompt depends on the label files.** You found this in E0.3. All my failure rates below this section (points 4–9) came from 60-label submissions, so they're **not** comparable with the official 1,060-label setting. With all 1,060 labels, the same 60 v3c images score **0.917 (55/60)** instead of 0.817. I'm re-scoring identity and the three v3c seeds with all 1,060 labels and will post them here.
- **Fit on half A only.** Our camera model (Stage 0) was fitted on all 60 real photos, so our "held-out scenes 30–59" numbers aren't fully held out. I'll refit on half A.
- **Efficiency.** As you noted, the CLI divides total time by the 60 scored scenes. Our full 1,060-scene run shows 3.75 s/scene in the report, while the real figure is **0.21 s per image**.

### What we have now (2026-10-13)

- **Main candidate:** Pipeline 2 student **v3c**, a one-step U-Net distilled from the ControlNet pipeline, then fine-tuned EPE-style against real photos 0–29. Details are in points 5–9 below and in `track_a/sim2real/README.md`.
- **Full submission folder built:** all 1,060 scenes with all labels, 60 reference photos and the timing file. Official evaluator, Qwen:
  - failure 0.917 (55/60);
  - KID 0.113, FID 118.0 (raw renders: 0.136 and 133.2);
  - SAM IoU 0.650, boundary F1 0.780;
  - CLIP diversity 0.093.
- **Three training seeds of v3c** (60-label prompt):
  - KID 0.113 ± 0.005, FID 119.2 ± 2.4, SAM IoU 0.60–0.64.
  - Seed 1 brought red LED blobs back in 35/60 scenes; seeds 0 and 2 have none. We ship seed 0 and will add a blob check to the build.
- **Precision:** our Qwen runs use the kit's default dtype (`torch_dtype="auto"`), not your fp32. The identity re-score will show whether we match your 0.833.

### Tasks for Farhan

1. **Update PLAN V1** (§1 non-negotiables, §8) and `farhan/CLAUDE.md` to Lev's ruling and the team facts above. Then let clothing-colour edits back into V1.0. A dark-shirt or dark-jacket variant next to a belted driver is the obvious one.
2. **Merge the two emails into one** (SAM threshold and how validity is used, efficiency ÷60 vs ÷1,060, using the 60 real photos, labels as generator input). **Don't send it**: I review it first.
3. **Cross-check v3c with your tools.** I'll share the 60 generated v3c images:
   - (a) your `validity_check.py` on masks_v2;
   - (b) your fp32 eval template with all 1,060 labels, to confirm 0.917;
   - (c) the V1.6 Qwen-7B proxy, to see whether the failures transfer;
   - (d) a genuine-vs-anti split of the 55 failures.
4. **Stack your classical edits on v3c output** instead of camera_v2: V1.0 shading and glare, V1.1 relighting. If they hold realism and add confirmed flips, they become the attack layer of the final submission.
5. **Log rows in EXPERIMENTS.md** for whatever you run on v3c. I'll add mine from now on with the 1,060-label prompt.

### What I do next

- Re-score identity and v3c with all 1,060 labels.
- Refit the camera on half A.
- Add a red-blob check to the submission build.
- Review your email draft.

## Heads-up for Farhan (log of earlier points)

Everything new since the starter kit, in one place:

1. **Track B evaluator fix** (`ede25eb`). The real images on HF are named `real/sample_XXXXX_real.jpg`, but both Track B loaders looked for `sample_XXXXX.jpg` and found **no real images**. `track_b/evaluator_cli.py` and `track_b/track_b_evaluator.py` (which the notebooks use) now accept the `_real` suffix and look in `data/real/`.
2. **Track B baseline Kaggle kernel** (`kernels/track_b_baseline/`, `9a9d1fd`). It runs the stock Qwen2.5-VL-3B evaluator on the 60 paired scenes, real and synthetic. It was pushed from Sakib's Kaggle account (mine was out of GPU quota). **The results haven't been checked yet.**
3. **Track A translator: new package `track_a/sim2real/`.** Read `track_a/sim2real/README.md` first. It covers Stage 0 (a camera model fitted on the 60 pairs), Pipeline 1 (ControlNet img2img locked to the dataset's canny and depth maps), failure-inducing attacks, and a submission builder.
4. **Track A local results**, from the official evaluator on the 60 paired scenes with Qwen as the failure model:

   | Method | Seeds | Failure | KID ↓ | FID ↓ | SAM IoU |
   |---|---|---|---|---|---|
   | raw synthetic | – | 0.817 | 0.136 | 133.2 | 1.00 |
   | Stage 0 | 1 | 0.733 | 0.130 | 131.9 | 0.71 |
   | Pipeline 1, no attacks | 1 | 0.700 | 0.098 | 117.4 | 0.56 |
   | **Pipeline 1 + v1 attacks** | 3 | **0.794 ± 0.025** | **0.102 ± 0.010** | **120.0 ± 5.6** | 0.52 ± 0.02 |
   | Pipeline 1 + v3 attacks | 3 | 0.778 ± 0.010 | 0.112 ± 0.009 | 123.4 ± 7.8 | 0.49 ± 0.02 |
   | Pipeline 1 + v3, strength 0.25 | 3 | 0.761 ± 0.051 | 0.122 ± 0.007 | 123.5 ± 5.1 | 0.56 ± 0.01 |

   | **Pipeline 2 student v1** | det. | 0.800 | 0.123 | 125.8 | **0.61** |

   v1 = dark shirt + suitcase camo + low light; v3 = low light + dark shirt + baby-seat camo. "det." means deterministic (all seeds identical). Pipeline 1 + v1 at strength 0.35 improves FID over raw synthetic by about 13 on average; the ISU-Test paper's style-transfer baseline managed 7.6. An earlier version of this file gave a single lucky seed (FID 113.8, KID 0.093); the 3-seed means above replace it.

5. **NEW: Pipeline 2, a distilled one-step student** (`track_a/sim2real/pipeline2.py`, `train_student.py`). It's a U-Net with an ImageNet ResNet-34 encoder (RGB + canny + depth in), trained with L1 + VGG losses to copy Pipeline 1's outputs. It trains on the ~1,000 unpaired scenes only; the 60 paired scenes stay held out.
   - **About 10× faster than Pipeline 1, and deterministic.** The network itself is a few milliseconds; the rest is pre- and post-processing.
   - **On scenes 30–59** (unseen by every model), it matches Pipeline 1's realism within seed noise (KID 0.137 vs 0.130 ± 0.019) and is **better on SAM validity (0.64 vs 0.53) and failure rate (0.77 vs 0.71)**. (Superseded by v3c, see point 9.)
   - A GAN fine-tune against real photos (student v2) made realism *worse*. It's kept in the code for reproducibility but not used.
   - The trained checkpoint (about 100 MB) isn't in git; ask me for it.
6. **NEW: image-editing models tested and rejected.** Qwen-Image-Edit-2509 gave the most realistic images and faces, but it **moves geometry** (SAM boundary F1 0.28–0.34 vs 0.59) and **sometimes invents people** (2 of 40 edits added a passenger or cloned the driver). That's the same problem the ISU-Test paper reported for NanoBanana and GPT-Image. Details are in the sim2real README.
8. **NEW: student v3/v3b (EPE-style GAN), `train_student_v3` in `pipeline2.py`.** v2's plain GAN failed because its discriminator compared the student output *before* the camera model with real photos. v3 adds a **differentiable camera model**, a **VGG-feature discriminator** and **content-matched patches** (after Richter et al., *Enhancing Photorealism Enhancement*).
   - On held-out scenes 30–59, v3b has the **best FID of any method** (135.5; Pipeline 1 averages 138 ± 8), **failure rate 0.83** (the highest) and validity as good as student v1 (SAM 0.63).
   - v3 learned to paint the real camera's red LED specks as big blobs. v3b removes them from the real photos and paints realistic specks in the camera model instead (`camera_model.add_led_dots`).
   - v3b still painted red blobs, in 44/60 scenes by our counter (`camera_model.red_blob_pixels`), once over the phone.
9. **NEW: student v3c is now the MAIN CANDIDATE.** It's v3b plus a **no-new-red penalty** in training, and **protected-region compositing** in Pipeline 2 (phone, belt and small objects copied back from the input, as Pipeline 1 does).
   - **Red blobs: 0/60** (v3b had 44/60). v3/v3b's higher failure rates were partly caused by their own blobs.
   - **Scenes 30–59 (unseen):** failure 0.77, KID 0.130, **FID 135.1**, **SAM 0.65 / boundary F1 0.73**. That's the best validity of any method, and realism at or above Pipeline 1's (KID 0.130 ± 0.019, FID 138 ± 8).
   - **All 60 scenes:** FID 118.0 vs Pipeline 1's 120.0.
   - About 0.2 s/scene end to end, and deterministic.
   - **How to build it:** see "Current main candidate" in `track_a/sim2real/README.md`. Use `train_student --v3c-from student_v1.pt`, then `make_submission --method pipeline2 --v3c`. The checkpoint isn't in git; ask me for it.
7. **Faster class masks.** `segmentation.class_map` now classifies each unique colour once and caches the result. That's about 8× faster with identical output.

## Rules and facts from the organizers (Lev)

- **Submission** is by email for now. Kaggle submission and a live leaderboard are coming: https://www.kaggle.com/competitions/isu-challenge. **Deadline: 27 Nov 2026.**
- **Real images:** only `sample_00000`–`00059` have real counterparts. That means **the Track A failure rate is computed on those 60 scenes only**.
- **Track A, the 20 fixed features** (Lev's email to Abdullah): driver_phone, driver/codriver/rear safety belts, occupancy of every seat, head angles, phone/bottle/can on the codriver seat, suitcase and its location/pose, baby_seat and its orientation, baby. **Everything else may change**: clothing type and colour, emotion, gender, lighting, environment. This matches `public_features()` in `track_a/track_a_metrics.py`.
- **How Track A failures are scored:** Qwen's answers on the **generated** image are compared with its answers on the **real** image, not with the labels. So the more realistic the translation, the lower the failure rate. The attacks are there to push it back up.
- **Lev's reply to Ishmam's evaluator email (2026-10-14):**
  - **SAM structural validity stays one of the optimisation objectives.** There's no pass/fail threshold, but **generated images will also be reviewed manually**. In practice SAM is a fifth objective next to failure, realism, diversity and efficiency, and anything that looks structurally off will be caught by eye.
  - `generation_times.json`: use the location the evaluator code expects (submission root). We write both.
  - **Final failure evaluation: Qwen plus a BMW industrial system** (not shared). He recommends benchmarking with more powerful models, which is why we score candidates on Qwen-7B and now 32B too.
  - Segmentation palette: use the dataset's colours (the README will be updated). Real image names: use the dataset's names (the reference will be updated).
  - **An FAQ call for all participants is planned for next week.** Questions to bring: Track B's scored feature list (site 31 vs code 36, including height/weight), and how Track B accuracy and latency are combined.

## Things worth knowing

- **Segmentation palettes.** `instance_seg` PNGs use **two different palettes**, and neither matches `instance_seg_legend.json`. The correct colours are in `sim2real/segmentation.py`.
- **Timing file location.** The evaluator reads `generation_times.json` from the submission **root**, not from `generated/` as the README says.
- **Evaluator environment.** The evaluator needs `transformers<5` and `huggingface_hub<1.0`. Newer `diffusers` needs a newer hub, so keep two environments.
- **Noise.** With only 60 real images, results swing a lot between diffusion seeds: FID by 5–8 points, KID by about 0.01, failure rate by up to 0.05. Compare methods on 3 or more seeds, and trust KID, VGG distance and SAM IoU more than a single FID number. VGG distance is the most stable metric (spread about 0.01).
- **SAM validity.** Even colour-only changes drop SAM IoU to about 0.7, and the evaluator has no threshold. I've drafted a question to Lev asking how validity is used in the final ranking.

## Next

1. ~~Confirm v3c with 3 seeds~~ (done; seed 1 had red blobs, see the top section). Still open: Lev's answer on how SAM validity is used, in the combined email.
2. ~~Generate all ~1,060 scenes~~ (done; the full folder scores 0.917 / KID 0.113 / FID 118.0).
3. Optional: Pipeline 1 on a stronger base model (Qwen-Image + structure ControlNet) for more realism without geometry drift.
