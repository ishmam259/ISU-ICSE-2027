# splits_v1 — pinned validation splits (Track A)

Produced by `python Scripts/make_splits.py` (deterministic, seed 20261012). **Never change silently** (CLAUDE.md §6).

| File | md5 | Content |
|---|---|---|
| `paired_halves.json` | `78dc4081d7b0e77586babccda994949a` | The 60 real-photo scenes (00000–00059) split 30/30 into A and B |
| `synth100.json` | `ce13f68917cdbb5bcd071ba7543e3831` | 100 synthetic-core scenes (00060–01059), stratified by env × occupancy (0, 1, 2+ passengers) |

**Halves.** Stratified by driver identity (3) × lighting setting (4). Among 20,000 random stratified splits, the kept one
has the smallest worst-case A/B difference (2 scenes) over: driver belt, belted driver in a black shirt, suitcase,
suitcase pose, baby seat, orientation, baby, driver phone, any co-driver-seat object, exposure 2.0. `sample_00023` and
`sample_00026` (identical labels) are both in B.

| Half | belt | suitcase | baby seat | baby | driver phone | exposure 2.0 |
|---|---|---|---|---|---|---|
| A | 11 | 13 | 22 | 12 | 20 | 18 |
| B | 12 | 14 | 23 | 11 | 19 | 20 |

**Use** (PLAN V0 §3.1): fit anything that uses real photos on A, decide on B, report on all 60. Swap once at V4.0.
