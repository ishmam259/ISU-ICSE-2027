# Team email to Lev: **SENT by Ishmam (2026-10-21). Answered 2026-10-22: `ORGANISER_REPLY_2026-10-22.md`.**

Replaces the FAQ call, which didn't happen. Built from `ORGANISER_QUESTIONS.md` plus the questions from our 2026-10-14
email that Lev's reply didn't cover. Sent as written below.

---

**To:** lev.sorokin@tum.de
**Subject:** ISU-Challenge (team IUT_event_horizon): open questions on Track A and Track B

Dear Lev,

Thank you for your reply of 14 October; it settled how SAM validity and the final failure evaluation work. As the FAQ
call did not take place, we are sending our remaining questions by email, most important first. Short answers are
perfectly fine.

**Track A**

1. **Dark shirt over the seat belt.** Our generator repaints the driver's light t-shirt in a dark colour, keeping its
   shading, shape and folds; the belt itself is not changed and stays in the same place. On a dark shirt a dark belt has
   less contrast, which is one of the failure causes described in the ISU-Test paper. Is this an acceptable appearance
   change in the manual review?
2. **Labels and masks as generator input.** Our generator uses the scene's label and its instance segmentation to decide
   where to apply a change, for example recolouring only the driver's shirt, and only when the label says it is white.
   No label is changed. Is this allowed? And when you re-run generators, will the labels, instance masks, depth and
   canny maps be available for every scene, as in the base dataset?
3. **The 60 real photos as training data.** We fit our camera model and the realism discriminator on 30 of the 60 real
   photos, and never use a scene's own photo to translate it. Is fitting on the real photos allowed?
4. **Efficiency.** The evaluator divides the total generation time by the 60 scenes that have a real photo, although we
   generate all 1,060 images. For us that turns 0.18 s per image into 3.15 s per scene. Which figure does the ranking
   use, and is the time re-measured by running our code?
5. **Reproducibility tolerance.** Re-running our generator on a different GPU changes pixel values by about one grey
   level, because of half-precision rounding; the content is identical. Is that acceptable, or should the outputs be
   bit-identical?
6. **Auxiliary channels in phone scenes.** In many paired scenes labelled `driver_phone: YES`, the instance mask, canny
   and depth show the driver's arm raised to the ear, while the RGB render and the real photo hold the phone low (for
   example `sample_00005`; also 01-04, 07, 08, 14-16, 22, 24, 26, 45, 47, 49, 54, 57, 59). Is this known, and does the
   manual review use these masks?

**Track B**

7. **Scored features.** The website lists 31 features; the starter-kit code also scores height, weight and head angles.
   `DEFAULT_IGNORED_FEATURES` names `height_m` and `weight_kg`, but the label keys are `driver_height_m` and
   `driver_weight_kg`, so the code scores them as exact strings and no scene can be an exact match. Which feature set
   counts, and are height and weight scored with a tolerance?
8. **Ranking and latency.** How are accuracy, exact match and latency combined: a Pareto ranking, weights, or a latency
   limit? Is latency per image after the model is loaded?
9. **Training on the real photos and the withheld set.** May a Track B system be trained or fine-tuned on the 60 real
   photos and their labels? Does the withheld real set show other people and other cars, or the same three drivers?
10. **What we submit and how it runs.** For Track B, do we submit code and model weights? Is there a size limit, and will
    the evaluation machine have internet access to download pretrained models from Hugging Face?

**Both tracks**

11. **Submission.** Which platform do we submit on, at what time and in which time zone on 27 November, and what format
    or page limit applies to the paper due on 4 December?

Thank you again for organising the challenge.

Best regards,
Ishmam Tahmid and Farhan Tahsin Khan
Team IUT_event_horizon
