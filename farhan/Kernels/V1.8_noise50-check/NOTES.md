# V1.8_noise50-check

Kaggle kernel `farhantahsinkhan/isu-v3d-noise50-t1`, collected 2026-10-14 by Scripts/collect_t1.py.
Config: `{'candidate': 'v3d_noise50', 'ref': 'v3d_div', 'tier': 't1', 'regression': False}`; exit codes `{'gen': 0, 'fail:v3d_noise50': 0, 'confirm:v3d_noise50': 0, 'sam:v3d_noise50': 0, 'realism:v3d_noise50': 0, 'clip:v3d_noise50': 0, 'moon:v3d_noise50': 0}`; wall 0.93 h.

| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3d_noise50 | 53 (51) | 2 / 1 / +1 | 1 | 9 (16) | 0.392 (0.363) | 119.8 | 0.1103 | 13/16 | 0.1010 (0.1009) | 0% | -0.0268 | drop: net +1 < 3, genuine D+ 1 < 2 |
|  ↳ flips: sample_00008 D+ ['baby']; sample_00027 D- []; sample_00049 unconfirmed ['baby', 'baby_seat', 'baby_seat_orientation']; sample_00058 D+ ['driver_phone'] |||||||||||||
|  ↳ failing scenes: genuine 37, anti 16, other 0 (task 3d) |||||||||||||

## What was run (TEAM_UPDATE third task list, task 1)

Two Kaggle runs on Ishmam's shared `shared/v3d_noise50_seed0_60/` images (v3d_div + half-strength low-light sensor grain, seed 0), both against **v3d_div** as the reference:

| Run | Kernel | Hardware | Wall | What |
|---|---|---|---|---|
| Mask check v2 | `farhantahsinkhan/isu-v18-noise50-mask` (Tier-0 template, `--ref identity`) | Kaggle CPU | 504 s | `validity_check.py ruling="lev2026"` on v3d_noise50 and v3d_div vs the render, ΔKID vs render with CI, CLIP fixed-60 |
| T1 | `farhantahsinkhan/isu-v3d-noise50-t1` (eval template, `--tier t1 --ref v3d_div`) | Kaggle 2× T4 | 0.93 h | Qwen2.5-VL-3B **fp32**, all 1,060 labels; 3-vote jitter confirmation of every changed scene; genuine/anti split; SAM, realism, CLIP, Moondream guardrail |

Same method as E1.7-v3d (keep rule: net ≥ 3, D− ≤ 2, ≥ 2 genuine gains). Output (gitignored images) in `output/`; reports in `output/reports/`; per-scene genuine/anti in `genuine_split_v3d_noise50.json`.

## 1. Mask check v2 (Lev's ruling)

| | v3d_noise50 | v3d_div |
|---|---|---|
| lev2026 rule pass | **59/60** | 60/60 |
| old v1 rule pass (for reference) | 46/60 | 46/60 |
| fallbacks | 0 | 0 |
| ΔKID vs render (CI90) | **−0.0268** [−0.0354, −0.0164] | −0.0241 [−0.0334, −0.0127] |
| CLIP fixed-60 (render 0.0826) | 0.1010 | 0.1009 |

The one fail: **sample_00020, driver seat belt**: edge correlation 0.927 (shape intact) but `belt_vis` 0.40 < 0.50, i.e. the grain lowers the belt's contrast against its surroundings. Crop `figures/belt_00020_render_v3d_noise50.jpg` (render | v3d_noise50): the driver already wears a black shirt in the render, so the belt is black on black; after the grain it is faint but still traceable by eye along its whole length. **Borderline, not a clear structural change.** Ishmam's question "does grain trip the mask check (it lowers edge correlation)?": edge correlation is fine everywhere; the grain only costs belt contrast, and only where it was already low.

## 2. Qwen-3B fp32 (T1), vs v3d_div in the same session

| | v3d_noise50 | v3d_div (ref, same session) |
|---|---|---|
| Qwen-3B failures | **53/60** | 51/60 |
| scenes whose pass/fail changed | 4 | – |
| confirmed D+ / D− / net | 2 / 1 / **+1** | – |
| genuine confirmed D+ | **1** | – |

Jitter votes per changed scene (3 jittered copies each; candidate / ref fails):

| Scene | Kind | Votes cand / ref | Features | Reading |
|---|---|---|---|---|
| 00008 | D+ | 2/3 vs 1/3 | baby | **anti** (the VLM says the label's baby is wrong on the real photo too); 00008 is also a phone scene with the fixed-ear phone mask |
| 00058 | D+ | 3/3 vs 0/3 | driver_phone | **genuine**: the only real gain |
| 00027 | D− | 0/3 vs 3/3 | (belt) | grain **removes** one of v3d_div's genuine belt gains (00027 was a confirmed belt D+ for v3d_div in E1.7-v3d) |
| 00049 | unconfirmed | 3/3 vs 2/3 | baby, baby_seat, orientation | ref also fails on 2 of 3 jitters → noise |

Keep rule: net +1 < 3 and genuine 1 < 2 → **drop**.

## 3. Genuine vs anti (Ishmam's main question)

A failing scene is *genuine* if at least one flipped feature moves away from the VLM's real-photo answer **and** away from the label ("the VLM gets it wrong"), *anti* if every flip moves the answer *toward* the label (the VLM was wrong on the real photo and our image "fixes" it).

| Failing scenes | v3d_noise50 | v3d_div (E1.7-v3d) |
|---|---|---|
| genuine | **37** | 39 |
| anti only | **16** | 12 |
| total | 53 | 51 |

Anti-only scenes, v3d_noise50: 03, 07, 08, 09, 10, 12, 15, 35, 38, 42, 46, 48, 50, 51, 54, 55. New vs v3d_div: **03, 08, 35, 42, 48**; no longer anti-only: 13 (now genuine via phone).

Genuine flips by feature (count of scenes):

| Feature | v3d_noise50 | v3d_div |
|---|---|---|
| baby_seat | 13 | 12 |
| driver_safety_belt | **8** | 11 |
| baby_seat_orientation | 8 | 8 |
| baby | 7 | 9 |
| driver_phone | **5** | 1 |
| suitcase_location | **2** | 7 |
| suitcase_pose | **2** | 6 |

Anti flips: baby 29 vs 26, the rest equal or lower.

**Answer: the grain adds anti failures, not genuine ones.** The +2 on Qwen-3B is 4 more anti-only scenes and 2 fewer genuine ones. Within the genuine ones, the grain trades **belt and suitcase** genuine flips (−3 belt, −9 suitcase feature-flips) for **phone** (+4). Belt via dark shirt is the one attack that transferred to 7B (E1.7-transfer), so losing belt flips is the wrong direction.

## 4. Other objectives (same session)

| | v3d_noise50 | v3d_div | note |
|---|---|---|---|
| FID (60) | 119.8 | 119.3 (E1.7-v3d) | equal within noise |
| KID (60) | **0.1103** | 0.1133 | grain helps realism slightly, as Ishmam found |
| R_win | 13/16 | – | |
| CLIP official / fixed-60 | 0.0984 / 0.1010 | 0.0992 / 0.1009 | unchanged |
| SAM (official mean, our template) | 0.392 | 0.363 | Ishmam's SAM IoU (his pipeline) goes the other way: v3d_div 0.636 vs noise50 0.606. Different metric; see his note that SAM is now an optimised objective |
| **Moondream (guardrail)** | **9/60** | **16/60** | a 7-scene drop in the same session (Moondream is repeatable within a session). Not a veto (Moondream is guardrail only), but a warning: the grain loses failures on the second VLM too |
| s/img (template replay) | 0.20 | 0.05 | timing of the image copy in our template, not of Ishmam's generator |

## Verdict

**Drop v3d_noise50 as the main candidate on our evidence; keep v3d_div.**
- On Qwen-3B the gain is +2 raw / +1 confirmed, inside the ~10-scene noise band, and it is made of anti failures.
- It loses genuine belt and suitcase flips, the attacks that transfer to the stronger VLM.
- Moondream drops 16 → 9 in the same session.
- In its favour: KID 0.110 vs 0.113 and 59/60 mask pass (one borderline belt).
Ishmam's own runs (3B: 54/54/53 over 3 seeds; 32B: equal to v3d_div at 57) favour noise50 slightly; the two views differ only by amounts inside the noise. Suggest: decide on SAM IoU + 7B, with v3d_div as the default if they tie.
