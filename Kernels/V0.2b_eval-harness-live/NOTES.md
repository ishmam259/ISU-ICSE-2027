# V0.2b — eval harness smoke (5 scenes, untouched renders)

Kaggle `farhantahsinkhan/isu-v0-2b-eval-harness-live`, 2x T4, 2026-10-12. Official evaluator at starter kit `2ea8759`,
models pinned (see run.py `PINS`). Scenes: first 5 of half A (00001, 00002, 00005, 00006, 00007). Generated = sim (identity).

## Result
- Works end to end; both workers exit 0; wall clock 376 s.
- **Qwen dtype: float16 works on T4** (load 48 s, 8.6 s for a 2-question probe). bf16 not needed.
- Failure rate on untouched renders: **Qwen 5/5 (1.0)**, Moondream 3/5 (0.6). Smoke only, n=5: not a baseline (V0.0).
- Stage times (5 scenes, one VLM per GPU): SAM 36 s (7.2 s/scene), realism 27 s, failures Qwen 166 s (~33 s/scene,
  two images each), Moondream 93 s (~19 s/scene), CLIP 1–9 s.
  → est. V0.0: SAM for 1,060 ≈ 2.1 h; Qwen failure on 60 ≈ 33 min; Moondream on 60 ≈ 19 min.

## Debugging (per-scene, Qwen: real-photo answer / render answer / label)
- 00001 baby_seat NO / YES / YES; 00005 baby_seat NO / YES / YES, suitcase YES / NO / NO;
  00002 belt NO / YES / YES, phone NO / YES / YES, baby NO / UNKNOWN / null.
- **Qwen is mostly right on the render and wrong on the real photo.** The failures come from the real-photo side, which
  we cannot change. Implication to test in V0.0: making our images *more like the real photos* may make Qwen answer the
  same way as on the real photo and so **lower** the failure rate; failure and realism may pull against each other.
- 00007: Qwen's real-photo answer was unparsable (no JSON) → every feature counts as flipped → automatic failure.
  Parse errors inflate failure; count them separately (track_a_summary.py does).
- `baby` with null label is scored as UNKNOWN; Qwen answers NO on the real photo and UNKNOWN on the render → a flip
  that is pure answer-format noise.

## Logging
Live stage logs work (run.py `log()`, workers streamed with [qwen]/[moondream] prefixes).
