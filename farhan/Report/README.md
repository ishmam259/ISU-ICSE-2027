# Report: solution paper skeleton (ISU-Challenge, ICSE 2027, Track A)

Team **IUT_event_horizon** (Ishmam Tahmid, Farhan Tahsin Khan). Submission deadline 27 Nov 2026, **solution paper due 4 Dec 2026**.
Started 2026-10-14 (TEAM_UPDATE task 6). Section files live in this folder; numbers always carry their experiment id
(`EXPERIMENTS.md`) so every claim can be traced to a kernel `NOTES.md`.

Status legend: **draft** = full text, needs a read-through; **skeleton** = headings and bullet facts only; **empty** = not started.

## Outline

| # | Section | Owner | File | Status | Notes |
|---|---|---|---|---|---|
| 0 | Abstract | Ishmam + Farhan | `abstract.md` (not yet created) | empty | Write last, after the final candidate and its numbers are fixed |
| 1 | Introduction | Ishmam | [`introduction.md`](introduction.md) | **draft** | In-cabin VLM testing and the reality gap, the four-way trade-off with validity, approach, what we found (realism up, failures at the renders' level, the belt transfers), contributions, outline (2026-10-31). Related work to add (Baresi et al. ICSE 2025, Riccio and Tonella ICSE 2023) |
| 2 | Task and data | Farhan | `task_and_data.md` (not yet created) | skeleton | Source: `farhan/CLAUDE.md` §1-§2 (60 scored scenes are a special subset: garage, no passengers, 3 drivers; sim vs real photometrics) |
| 3 | Evaluation protocol | Farhan | [`evaluation_protocol.md`](evaluation_protocol.md) | **draft** | Protocol in force on scenes 0-29 and the scene_v4 re-render (3.0) added 2026-10-27. Official metrics, fp32 Qwen, all-labels prompt, noise and flip confirmation, validity (mask check vs SAM), realism testing, Qwen-7B proxy, reproducibility. Lev answers (3.1.1), mask check v2 + phone-mask quirk (3.6.3–3.6.4), 3B/7B/32B and the sensor-grain confirmed-vs-raw case (3.8.1) added 2026-10-14; decoder note (3.6.1), wrong-pose arm masks (3.6.4), candidate selection incl. v3e (3.8.2) added 2026-10-17. Shirt-attack limitations (3.6.5) and other model families as judges (3.8.3) added 2026-10-22. Open TODOs inside |
| 4 | Generators | Ishmam | [`generators.md`](generators.md) | **draft** | Camera model, teacher (Pipeline 1), student (Pipeline 2), EPE-style fine-tune incl. F1 (2026-10-31), run-time inputs, rejected routes, version history, pins (HF revisions), licences and sha256 (checked 2026-10-31) |
| 5 | Attacks | Ishmam (with Farhan's negative results) | [`attacks.md`](attacks.md) | **draft** | Where the VLMs fail (per-feature flips), dark shirt + E1.10 black on belt scenes, per-scene light, tried and not used (camouflage, E1.0, E1.1, E-v3c-4, F2 judge-panel search, wider variation), what the attacks add up to (2026-10-31) |
| 6 | Results | Farhan (tables), Ishmam (generator rows) | `results.md` (not yet created) | skeleton | One table per objective on the 60 scenes, same protocol for every row; final selection per PLAN V2. Must report 3B and 7B side by side |
| 7 | Validity | Farhan | `validity.md` (not yet created) | skeleton | Mask check (masks_v2) vs SAM, per-object findings on v3c, v3d re-check, eyeball review; depends on the v2 of the check (Lev's ruling) |
| 8 | Efficiency | Ishmam | [`efficiency.md`](efficiency.md) | **draft** | How time is measured, Docker timings (1 / 30 / 1,000 scenes, all included), per-stage profile (file I/O is the largest cost), design choices, Track B latency (2026-10-31) |
| 9 | Limitations | Both | `limitations.md` (not yet created) | skeleton | n = 60 scored scenes, Qwen brittleness, unseen industrial VLM, SAM threshold unknown, single seed |
| 10 | Reproducibility | Farhan | section 3.9 of [`evaluation_protocol.md`](evaluation_protocol.md), extended in `reproducibility.md` (not yet created) | skeleton | Pinned revisions, seeds, repro hashes, caches, Kaggle kernels; add generator pins from Ishmam |
| 11 | References | Both | end of each file, merged into `references.bib` (not yet created) | skeleton | Unverified entries are marked TODO in `evaluation_protocol.md` |

## Conventions for the paper

- Numbers: every number has an experiment id (E0.2d, E1.0-ref, E-v3c-3b, ...). If a number is an estimate, say so.
- Failure rate is always the **fp32 Qwen2.5-VL-3B, all-1,060-label prompt** number unless stated; Moondream numbers appear only with the
  caveat that they are not repeatable across sessions.
- "Valid" means passes the structure check **and** the Lev-ruling fixed features (20) are unchanged. Do not call an image valid on SAM alone.
- Table of the 20 fixed features: `farhan/CLAUDE.md` §1a. Lev's ruling arrived by email on 2026-10-03.
- Use the same protocol numbers (60 scored scenes, halves A and B, `splits_v1` md5 `78dc4081d7b0e77586babccda994949a`) in all sections.

## Open items that gate the paper

*Rewritten 2026-10-30.* Closed: the organiser answers (reply of 2026-10-22, `../../ORGANISER_REPLY_2026-10-22.md`),
mask check version 2 (3.6.3), the 3B/7B/32B transfer (3.8.1), the re-render (the candidate was rebuilt on scene_v4 and
re-scored, E1.13b, 3.8.2), masks_v3 in the mask check (3.6.2; the 1,000-scene seed1 check and eyeball done 2026-10-30),
SAM on the new renders (E1.13c), the belt visibility gate (3.6.6), and the 8-judge new-render panel (3.8.3). Proposed candidate (Ishmam and Farhan, pending final call): `f1cand_seed1` (E1.13b).

1. **F2 (darker light, grain, softness)** must pass the belt gate (3.6.6) before it can change the candidate.
2. **Fine-tune rounds (28 Oct-12 Nov)** decide the final generator and attack settings; the Results section waits for them.
3. **Judge panel** (Ishmam, 19-23 judges on `v3e_t015_e110`) for 3.8.3 and Limitations.
4. **Efficiency** on the final Docker image (load time included, divided by the number of scenes; L40S/24 GB at the
   organisers'), for section 8.
5. **Paper format and page limit** (ICSE 2027 competition track call) before the full draft (13-20 Nov).
