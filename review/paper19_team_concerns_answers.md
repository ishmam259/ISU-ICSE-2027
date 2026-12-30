# Paper 19 (Track A): answers to the 11 team concerns

Prepared 29 December 2026 in reply to ISU_concerns.pdf. Updated 30 December with the results of experiments A, B and D (paper19_experiments_ABD.md). Nothing in the paper has been changed. "Edit N" refers to paper19_proposed_edits.md.

## Summary

| Concern | Result of the check | What is left |
|---|---|---|
| 1. Final system on other VLMs | Now tested: the failures caused by S6 do not carry over to 18 other VLMs | Use the result (edit 11) |
| 2. JPEG and resizing | Now tested: they survive JPEG 95 and 75% resizing, and are gone at JPEG 70 | Use the result (edit 12) |
| 3. 15 versions, 9 shown | All 15 confirmed on the official leaderboard | Nothing |
| 4. 17 questions, 380, 285 | All confirmed | Nothing |
| 5. Noise and split | Numbers confirmed; two details to add | Team decision on scenes 30-59 |
| 6. Training details | Settled from the training logs: **VGG-16, not DINOv2** | Nothing |
| 7. Formula and pseudocode | Correct, with four details to add | Space in the paper |
| 8. Validity check | All numbers confirmed; the final version has 41 flagged scenes instead of 74 | Use the result (edit 6) |
| 9. Weights and code | Licence condition found | Team decision |
| 10. Two ASE papers | Authors and venues confirmed; both claims supported | Nothing |
| 11. Author order | Differences listed | Team decision |

**Two new problems found during the check:** the Llama belt numbers in Sec. IV come from all 60 scenes, including the withheld ones (concern 1), and the paper and the records disagree on who ran the 19-VLM tests (concern 11).

## 1. The final system on other VLMs

**New result (experiment A, 30 December):** we tested the final system on scenes 0-29 with 19 VLMs, under the stricter rule.

| Failing scenes | Untouched render | Translator only | Final version |
|---|---|---|---|
| Qwen2.5-VL 3B (the VLM S6 targets) | 10 of 30 | 12 of 30 | 30 of 30 |
| 18 other VLMs together | 192 of 540 | 223 of 540 | 230 of 540 |

S6 adds 1.3 percentage points on the other VLMs (95% interval -1.3 to +3.7), so it has no clear effect there. The paper should say this openly (edit 11).

**About the older study in the submitted paper:**

- **Confirmed:** the 19-VLM study used a build called v3e_div, first made on 14-15 October. 22 October is the date on which the results were re-scored on scenes 0-29 only, not the date of the build.
- **What that build was:** it had no S6, but it did have earlier changes meant to cause failures, such as dark shirts. Its fine-tuning also used 14 of the photos that were withheld later.
- **A later test exists:** on 28 October, eight VLMs were scored on scenes 0-29 with a newer build. This was still before the final fine-tuning and S6. In total, 164 of 240 cases failed, against 168 for the renders. The largest increase was on the reference VLM (27 scenes against 24); on the other seven, changes ranged from -4 to +2.
- **New problem:** Sec. IV says that dark shirts raised Llama's belt errors "from 8 to 14-16". These counts are out of all 60 scenes, including 30-59. On scenes 0-29, Llama failed less often with our images (13 scenes) than with the renders (20). I suggest removing the sentence.

## 2. Do the failures survive JPEG or resizing?

**New result (experiment B, 30 December):** failing scenes of 30, Qwen2.5-VL 3B, stricter rule.

| Change to the image | Final version | Translator only |
|---|---|---|
| None | 30 | 12 |
| JPEG quality 95 | 28 | 11 |
| JPEG quality 85 | 22 | 11 |
| JPEG quality 70 | 10 | 11 |
| Resized to 75% and back | 30 | 9 |
| Resized to 50% and back | 21 | 12 |

The failures survive light changes, weaken at JPEG 85 and 50% resizing, and at JPEG 70 the effect of S6 is gone.

## 3. Fifteen versions claimed, nine shown

The official leaderboard lists all 15 commits, including the ones missing from the log. The six omitted versions are:

| Commit | Evaluated (2026) | Failing scenes | KID | FID | s/scene |
|---|---|---|---|---|---|
| b50d6ae | 10 Nov | 22 | 0.113 | 129.8 | 0.46 |
| 9c6f708 | 12 Nov | 30 | 0.130 | 137.4 | 42.0 |
| 1aa2ef3 | 12 Nov | 30 | 0.124 | 135.6 | 69.2 |
| f1b315f | 13 Nov | 30 | 0.137 | 145.0 | 48.8 |
| 2b4af3e | 23 Nov | 30 | 0.135 | 147.0 | 47.8 |
| a8de16c | 23 Nov | 30 | 0.124 | 138.1 | 48.7 |

- **a8de16c:** the exact KID is 0.12448, so 0.124 is correct. My earlier 0.125 was a rounding mistake.
- **V1 (cb491d3):** confirmed on the leaderboard: 23 failing scenes, KID 0.113, evaluated on 5 November.
- **Use the proposed wording:** "the main versions among the 15 we submitted", with the caption "Six intermediate versions are omitted; all of them except the first made all 30 scenes fail."

## 4. 17 questions per scene, 380 and 285

- **17:** confirmed in the organisers' scoring code and in our copy of the list.
- **380:** confirmed from the official results. For all ten versions scored under the old rule, the feature failure rate is a whole number divided by 380, and no other total between 200 and 600 fits all ten.
- **285:** reported directly by the official results under the stricter rule.
- **Twenty features:** you are right, and this settles my open question. The organisers' ruling of 3 October lists the 17 scored features and three head angles.

## 5. VLM noise and the split of the 30 photos

- **Noise numbers confirmed (Farhan's test E0.3, 13 October):**

| Change to the image | Scenes with a changed answer (of 43) | Scenes whose pass/fail changed (of 43) |
|---|---|---|
| JPEG quality 95 | 17 | 11 |
| Noise of one grey level | 19 | 8 |
| Blur, radius 0.5 | 23 | 5 |

- **Images used:** untouched renders, as you wrote. My edit 5 said "generated scenes", which was wrong; I have corrected it.
- **Calculation:** scaled to 30 scenes, the standard deviation is 1.9 to 2.8 scenes, so two standard deviations are 3.7 to 5.5 scenes. "About five" is therefore reasonable, if changes are independent and equally likely in both directions.
- **To know before we answer:** Farhan's own notes use a stricter limit of about ten scenes. The 43 scenes are those of the original 60 that the VLM could answer in the number format used, so they include some of scenes 30-59.
- **Split:** confirmed. The fine-tuning comparison used halves 0-14 and 15-29; the final model used all 30 photos.
- **Decision for the team:** state openly that early designs were compared on scenes 30-59 before 22 October (edit 7). I recommend this, because our public README already says so.

## 6. Training details of the U-Net and the GAN

**The conflict is settled: the submitted model used VGG-16.** I found the original training files. The weight file saved with that training log has the same SHA-256 checksum as the submitted one (48ca785c...). The configuration saved with that run says VGG, and the run script gave DINOv2 models a different file name.

- **Held-out KID:** VGG-16 0.106, DINOv2 0.115, both together 0.109.
- **Why the comments were confusing:** "round 2" was a set of trials that included DINOv2. None beat the VGG-16 settings, so the final model was trained in round 2 with the round-1 settings plus weight averaging.

| Setting | Distillation | GAN fine-tuning |
|---|---|---|
| Steps | 4,000 | 6,000 |
| Optimiser | AdamW, weight decay 1e-4, one-cycle schedule | Adam, betas 0.5 and 0.999 |
| Learning rate | 2e-4 | 5e-5 (student), 4e-4 (discriminator) |
| Batch | 12 random crops, 512 x 512 | 12 matched patches, 256 x 256 |
| Loss | L1 + 0.5 x perceptual | L1 + 0.5 x perceptual + 0.02 x adversarial (hinge) + 10 x red penalty |
| Data | 970 renders, teacher strength 0.15 | the same 970 renders and 30 real photos; 9,700 matched pairs, the better half |
| Weight averaging | none | EMA, decay 0.999 |
| Seed | 0 | 1, chosen from two |

- **Source of each value:** the logs confirm the step counts, 970 renders, 30 photos and 9,700 pairs. The saved configuration confirms the discriminator type and learning rate, the kept half and the adversarial weight. The run script sets the EMA decay. The other values are code defaults that the script did not change.

## 7. Formula and pseudocode for the perturbation

Your description matches the code. Add these four details:

1. **The limit of 5 applies before the brightness part is removed.** The final change can therefore reach 7/255 in red, 4/255 in green and 9/255 in blue (edit 1). On 130 scenes, the largest changes were exactly these.
2. **The first check can end the search.** If the VLM already answers YES to a feature labelled NO, with a margin above 1, the translated image is returned unchanged. If the margin is 1 or less, the steps start from that answer.
3. **The margin belongs to the best target.** It is the score of the target token minus the highest score of any other token, and it must exceed 1 for at least one of the chosen features.
4. **If nothing is accepted, the translated image is returned without any perturbation.**

Edit 16 contains the full formula and pseudocode. To save space, keep the formula in the paper and put the pseudocode in the repository.

## 8. Details of the mask-based validity check

All numbers match Farhan's calibration log:

- 79 renders x 13 harmless edits = 1,027 images.
- 215 harmful edits: driver shifted 79, phone erased 58, suitcase erased 39, belt painted over 31, can erased 8.
- AUC 0.986. It catches 93.5% of the harmful edits and flags 1.9% of the harmless ones, but only 54.8% of the painted-over belts.
- The limits (0.5 for edges, 0.6 for contrast) were chosen on the same images, so the result is optimistic.
- The AUC uses the edge score only, not the contrast score.
- The count of 74 of 1,000 is from the 31 October build without S6.

**New result (experiment D, 30 December):** the final version without S6 has 41 flagged scenes of 1,000. On 130 scenes, the same 7 are flagged with and without S6. S6 was not run on all 1,000 scenes.

## 9. Publish the weights and the missing code

- **I recommend publishing all three:** weights, validity check and 19-VLM code.
- **Licence condition:** the student was trained on images from Realistic Vision 5.1, which has the CreativeML OpenRAIL-M licence. As I read it, that licence also covers models trained on its outputs, so our weights should carry the same use restrictions. Please read it before we publish.
- **Other parts:** ResNet-34 and VGG-16 come from torchvision (BSD-3-Clause). VGG-16 and the diffusion models are not in the submission folder.
- **Before publishing the 19-VLM results:** include scenes 0-29 only.
- **Still needed:** the team's decision, because the repository is public.

## 10. Recent reality-gap studies

Both papers are confirmed on arXiv. I read both abstracts, both discussion sections and the conclusion of the 2026 paper, not the complete papers.

- **ASE 2025:** S. C. Lambertenghi, M. Flores Valdez and A. Stocco, "A Multi-Modality Evaluation of the Reality Gap in Autonomous Driving Systems", 40th IEEE/ACM ASE, arXiv:2509.22379. It compares software-in-the-loop, vehicle-in-the-loop, mixed-reality and real-world tests on a small-scale vehicle.
- **ASE 2026:** S. C. Lambertenghi, M. Weil and A. Stocco, "Real-World Perturbation Testing of Autonomous Driving Systems", 41st IEEE/ACM ASE, arXiv:2607.04953. It tests 72 camera and LiDAR perturbations offline, with hardware in the loop and on a full-scale vehicle.

**Both of your sentences are supported.** The 2026 paper reports that results on recorded data do not consistently carry over to a physical vehicle. Suggested text for Sec. VI: "Perturbation results on recorded data do not consistently transfer to a physical vehicle [ASE 2026]. Our perturbation is applied to a digital image, and we have not tested whether a camera would reproduce it."

I found no page numbers for either paper.

## 11. Author order

| Place | Authors |
|---|---|
| Paper 19 (PDF) | A K M Ishmam Tahmid, Mahmudul Hasan Sakib, Farhan Tahsin Khan, Rafsan Kabir Taaseen |
| Paper 58 (PDF) | A K M Ishmam Tahmid, Mahmudul Hasan Sakib, Farhan Tahsin Khan |
| GitHub README | Ishmam Tahmid, Farhan Tahsin Khan, Mahmudul Hasan, Abdullah al Azmi |

- **I cannot see HotCRP or Review C.** Please compare the order there yourselves, and send me Review C if it asks for anything else.
- **Role for Rafsan:** I found no record of it, so the team must supply it.
- **New problem:** Sec. V and the README credit Farhan with the 19-VLM tests. The team notes and commits show Ishmam running them, and Farhan writing them up. Please agree on the wording.
- **"The authors checked every number":** I agree with you. Keep it only if the authors check the revised paper.
- **Numbering:** the document refers to "points 2, 8, 10, 11 and 13", but it has only 11 points. That sentence seems to use another numbering.

## Decisions needed

1. **Experiments:** A, B and D are done. Is experiment C (S6 without the translator) wanted? It is optional.
2. **Scenes 30-59:** state their early use openly, in the same words in both papers?
3. **Repository:** publish the weights, the validity check and the 19-VLM code?
4. **Authors:** the final order for both papers, Rafsan's role, and who is credited with the 19-VLM tests.
