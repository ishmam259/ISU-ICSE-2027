# DRAFT — not sent. Farhan sends it himself.

**To:** lev.sorokin@tum.de
**Subject:** ISU-Challenge Track A — clarification on allowed appearance transforms

Dear Lev,

I am preparing a Track A submission for the ISU-Challenge and would like to confirm where the line is between an
allowed appearance change and a change that invalidates the ground truth. The README allows changes to "textures and
materials; illumination and environmental conditions; passenger appearance and clothing", and forbids adding,
removing, moving or reshaping annotated objects and people.

1. **Seat-belt appearance.** Is it allowed to change the colour, texture or contrast of a seat belt (for example a dark
   belt over a dark shirt, as discussed in the ISU-Test paper), provided the belt stays in exactly the same position,
   with the same shape and outline, and remains visible to a human? Is there a minimum visibility you expect?
2. **Local lighting.** Is it allowed to darken or shadow parts of the cabin (for example the rear seats), or add glare
   or reflections on objects such as the phone or the cola can, as long as no object is moved or removed and each one
   remains recognisable to a human?
3. **Using labels as input.** The starter notebook's `translate(simulated_image, stem, label, **kwargs)` receives the
   scene label. May the generator use the label and the instance segmentation to choose *which* appearance change to
   apply (for example, applying a belt-colour change only when a belt is present)?
4. **Validity threshold.** How is validity decided at final evaluation: is there a SAM agreement threshold (the example
   validator uses 0.1), and is an invalid image excluded from scoring, or does it invalidate the whole submission?
5. **Real reference photos.** May the 60 real photos be used as target-domain data (for example colour statistics,
   style transfer, or fine-tuning an image model), and may a generator use a scene's *own* real photo when translating
   that scene? We assume the final evaluation re-runs our generator on withheld scenes without real photos.

Thank you very much for organising the challenge.

Best regards,
Farhan Tahsin Khan
<affiliation>
