# Paper 19: results of experiments A, B and D (30 December 2026)

The paper has not been edited yet.

**Set-up.** Final submitted version (kit commit 464414d, weights checked by sha256). Scenes 0-29 for A and B; scenes 30-59 were not used. Greedy answers, the kit's prompt with its fixed answer options.
**Failure (official rule since 24 November):** a feature is right on the real photo and wrong on our image. The old rule (any answer differs from the photo's) is in brackets.

## A. Do the failures carry over to other VLMs?

| VLM | Untouched render | Translator only | Final version |
|---|---|---|---|
| Qwen2.5-VL 3B (targeted) | 10 (23) | 12 (23) | 30 (30) |
| Qwen2.5-VL 7B | 8 (16) | 8 (15) | 8 (15) |
| Qwen2.5-VL 32B | 27 (29) | 24 (28) | 26 (29) |
| Qwen3-VL 8B | 4 (19) | 6 (16) | 6 (18) |
| Qwen3-VL 30B-A3B | 10 (19) | 13 (19) | 11 (16) |
| InternVL3 8B | 17 (30) | 19 (27) | 19 (27) |
| InternVL3 14B | 9 (18) | 12 (19) | 10 (18) |
| InternVL3.5 8B | 7 (16) | 10 (18) | 10 (18) |
| LLaVA-OneVision 7B | 7 (14) | 6 (12) | 9 (13) |
| Molmo2 8B | 12 (23) | 18 (26) | 18 (27) |
| MiniCPM-V 4.5 | 11 (26) | 12 (25) | 13 (25) |
| Kimi-VL A3B | 11 (16) | 11 (15) | 11 (14) |
| Pixtral 12B | 8 (22) | 10 (19) | 11 (19) |
| Llama 3.2 Vision 11B | 12 (21) | 14 (26) | 13 (19) |
| Gemma 3 12B | 10 (25) | 13 (26) | 14 (25) |
| Gemma 4 E4B | 18 (28) | 20 (28) | 19 (28) |
| Gemma 4 12B | 6 (18) | 7 (16) | 10 (20) |
| Gemma 4 26B-A4B | 8 (20) | 9 (17) | 11 (18) |
| Gemma 4 31B | 7 (24) | 11 (23) | 11 (24) |
| **18 other VLMs, of 540** | **192** (384) | **223** (375) | **230** (373) |

Counts are scenes of 30.

- The colour change (S6) raises failures on Qwen2.5-VL 3B from 12 to 30 of 30. On the 18 other VLMs together it goes from 223 to 230 of 540: +1.3 points, 95% interval -1.3 to +3.7 (resampling scenes), so no clear effect.
- The mistakes S6 aims for are equally common without it on the 18 VLMs: 222 of 1,080 target answers before, 224 after.
- The translator alone fails somewhat more often than the untouched render (223 against 192 of 540). This was not tested for significance.
- Llama was asked with one extra line, "Respond with the JSON object only, no other text.", because it otherwise often answered in prose.

## B. JPEG and resizing (Qwen2.5-VL 3B, scenes failing of 30, official rule)

| Change to the image | Final version | Translator only | Untouched render |
|---|---|---|---|
| None | 30 | 12 | 10 |
| JPEG quality 95 | 28 | 11 | 12 |
| JPEG quality 85 | 22 | 11 | 9 |
| JPEG quality 70 | 10 | 11 | 8 |
| Resized to 75% and back | 30 | 9 | 10 |
| Resized to 50% and back | 21 | 12 | 8 |

**Size of the colour change** (130 scenes, saved images): largest 7 / 4 / 9 of 255 for R / G / B, equal to the stated bound; mean 0.65 / 0.33 / 0.80; PSNR against the image before S6: median 47.2 dB, lowest 44.4 dB.

## D. Mask-based validity check (edge 0.5, contrast 0.6)

- Final version without S6, all 1,000 public scenes: **41 flagged** (31 October build: 74). Baby seat 12, suitcase 12, co-driver belt 7, driver belt 5, rear left belt 4, rear left passenger 1. All flags are lost contrast or belt visibility, none is lost edges.
- With S6, 130 scenes (0-29 and 100 random): 7 flagged, the same 7 scenes as without S6.
- All 41 were looked at as small images: nothing missing or moved; rear belts were too small to judge.
- S6 was confirmed on 126 of 130 scenes; 4 reached the 45 s limit on a slower GPU than the official one.

## Suggested wording for the paper

> The colour perturbation is specific to the reference VLM. On Qwen2.5-VL-3B it raises the number of failing scenes from 12 to 30 of 30, but across 18 other VLMs the number stays about the same (223 and 230 of 540). The resulting failures should therefore be read as failures of the reference VLM, not as evidence of weaknesses shared by other models.

> The effect survives resizing to 75% (30 of 30) and JPEG quality 95 (28 of 30), weakens at quality 85 (22) and at 50% resizing (21), and disappears at quality 70 (10 of 30, against 11 without the perturbation).

> Our mask-based check flags 41 of 1,000 translated scenes. Adding the perturbation did not change the flagged scenes on the 130 scenes we checked.

## Limits

- 30 scenes from one car set-up; one greedy answer per image.
- S6 was not run on all 1,000 scenes.
- The October panel used the old rule and an older version, so its counts are not directly comparable.
