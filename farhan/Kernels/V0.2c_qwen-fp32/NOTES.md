# V0.2c Qwen fp32 — notes (E0.2c)

Kaggle `isu-v0-2c-qwen-fp32` on account nasreenakhter229 (v1 failed: base dataset private; v2 silent >5 min, cancelled;
v3 ran). Model split over both T4s (`device_map="auto"`), load 51 s, ~15 s per image, 60 scenes in 36 min.

- Probe on sample_00003 (fp16 gave "!!!!"): clean JSON. Full run: **0/60 unparseable** real photos (fp16: 17/60).
- Failure 46/60 = 0.767 with the 60-label prompt. On the 43 scenes fp16 handled: real answers identical 43/43,
  render answers 39/43, pass/fail differs in 1 → fp32 changes nothing except fixing the broken 17 (14 of them fail).
- `reports/qwen32_real_answers.json` holds the real-photo answers, but for the **60-label prompt**; the cache must be
  rebuilt with the official 1,060-label prompt before use.
