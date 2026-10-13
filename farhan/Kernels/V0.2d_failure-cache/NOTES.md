# V0.2d failure harness with answer cache — notes (E0.2d)

Kaggle `isu-v0-2d-failure-cache` (nasreenakhter229), 50 min. Probe OK (fp32, clean JSON on sample_00003).
Official prompt (all 1,060 labels, 967 chars), Qwen fp32 over 2xT4: **failure 50/60 = 0.833**, 0 unparseable,
cache 120 answers (60 real + 60 render). ~46 s/scene when nothing is cached. This is the official-style Qwen baseline F0.
Against the V0.0 fp16 full run on the 43 scenes fp16 handled: real answers identical in 41, pass/fail differs in 1.
