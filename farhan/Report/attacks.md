# 5 Attacks

*Draft 1, 2026-10-31. Owner: Ishmam Tahmid, with Farhan Tahsin Khan's negative results (E1.0, E1.1, E-v3c-4, E1.10).
Code: `track_a/sim2real/attacks.py`. Numbers carry their source as in section 4. Failures are Qwen2.5-VL-3B (fp32,
kit `release-fixes` `5bf384f`), generated image against the real photo, scenes 0-29, unless stated; single-run
differences of a few scenes are noise (3.5).*

An attack is an edit that makes a VLM answer a scene question wrongly while every label stays true. The rules allow
"textures and materials; illumination and environmental conditions; passenger appearance and clothing" and, by Lev's
ruling of 2026-10-03, any change except to the 20 fixed features (`farhan/CLAUDE.md` §1a): clothing type and colour,
emotion, environment and lighting may all change. Every attack below therefore changes appearance only, and the
generator copies the label-critical regions (belt, phone, bottle, can, suitcase, baby seat, baby) back from the input
after the student (4.3), so no attack can move or erase them.

All attacks are fixed, seeded rules inside the generator. Nothing queries a VLM at inference: that would cost
efficiency, the translator never sees the real photo it is compared against, and a setting tuned on one model's
answers need not transfer to the unseen industrial VLM of the final evaluation.

## 5.1 Where the VLMs fail

The organisers' ISU-Test paper lists the reference VLMs' weak spots on real in-car photos: baby-seat orientation (up to
45% wrong), the suitcase (23.5%, often occluded), and a black belt over a black shirt. On our submitted images the
features that flip between real photo and generated image are the same ones (27 failing scenes of 30, session 44):

| Feature | Scenes where it flips (of 30) |
|---|---|
| `baby` | 14 |
| `driver_safety_belt` | 11 |
| `driver_phone` | 11 |
| `baby_seat` | 9 |
| `baby_seat_orientation` | 7 |
| `suitcase`, `suitcase_pose` | 6 each |
| `suitcase_location` | 5 |
| presence of a co-driver or rear passenger, objects on the co-driver seat | 2 each |

A large part of this is not ours to claim: the untouched render already fails 26 of the 30 scenes, with 10 belt flips
(TEAM_UPDATE 2026-10-27), because a 3B model reads a clean render and a real photo differently whatever we do. Our
attacks aim at the features where the real photo is hard and the render easy: the belt (contrast), the baby and
baby seat (low light, occlusion by the blanket), and the suitcase (low light in the back).

## 5.2 Attacks in the submitted generator

### Dark shirt, black on belt scenes

The driver's light t-shirt is recoloured to a dark colour, keeping its shading, so the dark belt across it loses
contrast; this is the case the ISU-Test paper and our own contact sheets (section 2: in 00039 the real belt is nearly
invisible) single out.

- **Mask** (`shirt_mask_v3e`, v3e, 2026-10-15). A colour test on single pixels (v3d) left the shaded sleeve white and
  darkened faces and hair (Farhan's colour-guessed mask was invalid for the same reason, E1.0-shirt-T0). v3e seeds on
  the bright neutral torso, grows by chroma (Lab a*, b*) towards the seed and away from the face's skin colour, keeps
  whole sleeves, stops at the neck and the waist, and never takes a belt pixel. A shirt the label calls BLACK is never
  painted. With masks_v2/v3 it paints 425 of the 1,060 scenes (v3d: 157, because its palette decoder found no driver in
  772 synthetic scenes).
- **Colour** (E1.10, Farhan, 2026-10-24). On 40 synthetic white-shirt belt scenes judged against the label, belt flips
  were 5 for the render, 8 for v3e's per-scene dark colour, 12 for black and 12 for green; black never lost a scene to
  the per-scene pick (+4/-0). The differences are 4 scenes of 40 (McNemar p about 0.13), so this is a direction, not a
  proof. Since then a belt scene gets black (10, 10, 12); other scenes keep one of five dark colours (maroon dropped: it
  added nothing and read red by eye). On the real photos E1.10 added one confirmed genuine belt failure (00027) at no
  cost in realism (E1.13); after the re-render that scene changed and the gain was lost (E1.13b).
- **Transfer.** It is the one attack that is not specific to Qwen. It is the only flip that carries over genuinely from Qwen-3B to
  Qwen-7B (E1.7-transfer), and belt flips rose on four of seven other judge families over the 60 scenes, most clearly on Llama 3.2 11B (8 to 16; 3.8.3).
- **Validity.** A belt under a dark shirt must stay visible. Farhan's belt check (3.6.6) and the belt guard (4.8) watch
  this: of 458 belt scenes, the only ones below the threshold are drivers who already wear black in the render.

### Per-scene light

The cabin is dimmed by a per-scene level, with a left/right falloff and a colour temperature, all seeded by the scene
name (`scene_variation`, `varied_light`): level 0.45-0.70 x 1.2 (R1, 4.8), falloff ±30%, temperature ±6%. Low light is
what the real cabin looks like next to the renders, and it is our largest realism lever: in the Pipeline 1 ablation
VGG distance fell from about 0.65 to 0.52 with it, consistently across seeds (2026-10-13). As an attack it does little
on its own. Farhan's targeted relighting and shading (E1.0, E1.1) showed the general pattern: **light that looks more
real makes Qwen more right** (shade 0.4: KID 0.105, best of its round, but 47 vs 50 failures; right-side cool light:
best FID we had, 116.9, but 48 vs 50). Our variation keeps the failure count of the renders while moving realism a long
way (KID 0.134 to 0.0987), and it gives the visual diversity of the set (CLIP 0.098 on 0-29, session 46).

### Kept for realism or validity, not as attacks

The LED specks (4.1) copy a real-camera artefact, and the belt guard (4.8) remakes 19 of 1,000 scenes brighter to keep
a borderline belt visible. Neither aims at a failure.

## 5.3 Tried and not used

| Attack | Result | Source |
|---|---|---|
| Suitcase camouflage (seat colour) and blending | No effect on failures (3 of 27 suitcase scenes both ways); made a fixed feature blend into the seat. Dropped in v3d, the suitcase is protected | sim2real README, 2026-10-13 |
| Baby-seat camouflage (seat colour) | Raised baby-seat feature failures from 26 to 35 of 45 scenes in the Pipeline 1 ablation, the only single attack with a clear effect; not carried into v3d, which protects the baby seat region as label-critical | sim2real README, 2026-10-13 |
| Baby-seat recolouring on the submitted generator (seat colour, dark grey, navy; the seat stays visible, shading kept) | More baby and baby-seat flips (baby 14 to 16-19 of 30) but the same or fewer failing scenes (27, 26, 25 vs 27: those scenes already fail on other features), KID 0.0987 to 0.113-0.116, FID 119.5 to 126-128, CLIP diversity 0.097 to 0.086-0.090. Every real photo has the same red seat, so another colour moves the images away from the real distribution | session 47, 2026-10-31 |
| Targeted shading, glare, fabric texture on the camera-model baseline | Shading and glare lost failures (best: shade 0.4, net -3 confirmed); fabric 0.4 gained 3 genuine baby/baby-seat flips (net +2, one short of the bar) | E1.0 |
| Window relighting | Better realism, fewer failures (43 and 48 vs 50) | E1.1 |
| The above stacked on v3c | No edit added failures; fabric 0.4's baby-seat gains did not carry over | E-v3c-4 |
| Colour-guessed shirt mask | Invalid: darkened skin, face and hair | E1.0-shirt-T0 |
| **Judge-panel search (F2)** | See below | sessions 35, 40, 41 |
| Wider per-scene variation (temperature x1.6, level 0.40-0.80, ten shirt colours) | CLIP 0.098 to 0.102 at 28/30, but worse on 10 of 15 other realism metrics | session 46, 4.6 |

**F2, attack settings chosen by a judge panel** (2026-10-28/29). To avoid tuning on the scored photos, sixteen single
settings (darker or brighter light, colour temperature off or doubled, side light off or doubled, sensor grain at two
strengths, shirt rule variants, down-and-up resampling at two factors, JPEG quality 70) were built on 100 synthetic
scenes and judged against their labels by six small VLMs, one per family (Qwen2.5-VL-3B, InternVL3.5-8B, Gemma-4-E4B,
Molmo2-8B, MiniCPM-V-4.5, LLaVA-OneVision-7B). Nearly every synthetic scene fails against its label for every judge,
so variants were compared on the number of wrong answers. Five settings won (darker light, doubled temperature, full
grain, a shirt palette, JPEG 70); their combination added 77.5 wrong answers per 200 held-out synthetic scenes, with
all six judges up. On scenes 0-29 against the real photos (official evaluator):

| | Qwen /30 | Belt flips | KID | FID | SAM IoU |
|---|---|---|---|---|---|
| base (the then candidate) | 25 | 9 | 0.1007 | 123.4 | 0.671 |
| all five settings | 28 | 16 | 0.1971 | 186.8 | 0.512 |
| without the temperature | 27 | 15 | 0.1919 | 181.5 | 0.520 |
| without temperature and shirt palette | 27 | 14 | 0.1865 | 178.4 | 0.514 |
| darker light | 23 | 9 | 0.1102 | 126.1 | 0.625 |
| dark light (milder) | 26 | 9 | 0.1020 | 122.4 | 0.658 |
| grain | 22 | 7 | 0.1411 | 152.3 | 0.620 |
| JPEG 70 | 25 | 9 | 0.1070 | 128.0 | 0.599 |

The combinations do add failures and nearly double the belt flips, but they double KID and fall below our SAM floor of
0.59 (protocol, section 3): the image degrades rather than becoming a harder real photo. The single settings are within noise on
failures and cost realism. F2 closed as a negative result (TEAM_UPDATE 2026-10-30).

**Not tried on purpose.** A gradient attack on one VLM (invisible noise that does not transfer to the unseen industrial
model and risks the realism and manual reviews), a VLM in the loop at inference (efficiency; the translator cannot see
the real photo), and anything using scenes 30-59.

## 5.4 What the attacks add up to

Measured honestly, our attacks do not raise the failure rate much above what the untouched renders already get on
Qwen-3B (27 vs 26 of 30), and over eight judge families the candidate of 2026-10-27 failed 164 scene-judgements against
168 for the renders (3.8.3). What they do is keep the failure rate while the generator removes most of the sim-to-real
gap: the edits that made images more realistic without them (shading, relighting) lost failures, and the edits that
added failures without care for realism (F2's combinations) broke realism and structure. Within that trade-off the dark
shirt on belt scenes is the one attack that transfers across model families, and baby-seat camouflage, the strongest single effect we
measured on the diffusion pipeline, adds baby and baby-seat flips on the submitted generator but no failing scenes,
at a clear cost in realism (session 47).

## References

- ISU-Test: the organisers' paper (arXiv 2607.02300), VLM error rates on real in-car photos.
- Richter, AlHaija, Koltun, *Enhancing Photorealism Enhancement*, TPAMI 45(2):1700-1715, 2023 (section 4.4).
