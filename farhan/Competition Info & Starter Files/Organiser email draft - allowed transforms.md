# Combined team email (Farhan + Ishmam). **APPROVED by Ishmam 2026-10-14** (question 7 added at his request). NOT SENT YET: Farhan sends it.

Merged 2026-10-13 from Farhan's draft and Ishmam's SAM-validity question (TEAM_UPDATE.md). Dropped: the clothing-colour
question (answered by Lev on 2026-10-03: clothing type and colour may change). Question order = urgency.

---

**To:** lev.sorokin@tum.de
**Subject:** ISU-Challenge Track A (team IUT_event_horizon): validity, efficiency and allowed transforms

Dear Lev,

Thank you for your answer of 3 October on the 20 features that must stay unchanged; we now treat everything else
(clothing, colour, emotion, lighting, environment) as free to change. While building our Track A submission we have a few
remaining questions, most urgent first.

1. **How is validity used at final evaluation?** The example validator compares SAM segmentations of the simulated and
   generated image. In our measurements even pure colour/exposure changes, with no object moved, lower the SAM agreement
   a lot (IoU about 0.65–0.7; the validator's score is about 0.20 for colour-only matching), while some genuinely
   invalid edits (an erased phone) barely change it. Is there a SAM threshold (the example uses 0.1)? Is an image below
   it excluded from scoring, counted as a non-failure, or does it invalidate the whole submission? Is there also a
   manual check?
2. **Efficiency.** The evaluator divides the total generation time by the 60 scenes that have a real photo, although we
   generate all 1,060 images. Will the final ranking use seconds per generated image (÷1,060) or the evaluator's ÷60
   figure? And is the time re-measured by running our code, or taken from `generation_times.json`?
3. **Seat-belt appearance.** The belt's presence is fixed. May its look change (colour, texture or contrast, for example
   a dark belt over a dark shirt, as discussed in the ISU-Test paper), as long as it stays in exactly the same place
   and shape and remains visible to a human? Is there a minimum visibility you expect?
4. **Local lighting and interior textures.** May we darken or shadow parts of the cabin (for example the rear seats), add
   glare or reflections on objects such as the phone or cola can, or change seat and interior textures ("interior look
   and feel"), as long as no annotated object is moved or removed and each stays recognisable?
5. **Labels as generator input.** The starter notebook's `translate(simulated_image, stem, label, **kwargs)` receives the
   scene label. May the generator use the label and the instance segmentation to choose *which* appearance change to
   apply (for example a darker shirt only when a belt is present)?
6. **The 60 real photos.** May they be used as target-domain training data (colour statistics, style transfer,
   fine-tuning an image model)? May a generator use a scene's *own* real photo when translating that scene? We assume
   the final evaluation re-runs our generator on scenes without real photos, so we currently do not.
7. **Auxiliary inputs at final evaluation.** When our generator is re-run on scenes without real photos, will the depth
   maps, canny edge maps and instance segmentation masks be provided for those scenes, as they are in the base dataset?
   Our generator conditions on them.

Thank you very much for organising the challenge.

Best regards,
Ishmam Tahmid and Farhan Tahsin Khan
Team IUT_event_horizon
