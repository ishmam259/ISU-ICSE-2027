# Open questions for the organisers (draft, not sent)

The FAQ call didn't happen. These questions, plus the unanswered ones from the 2026-10-14 email, went out in the email `ORGANISER_EMAIL_2026-10-21.md` (sent by Ishmam on 2026-10-21).

## Track A

1. **Efficiency denominator.**
   - `track_a_metrics.efficiency` divides `total_seconds` by the number of *executed* scenes: the 60 with a real photo.
   - A full 1,060-image submission therefore reports about 17.7× its real time per image. Ours: 189 s for 1,060 images is 0.18 s/image, but the report says 3.15 s/scene.
   - **Question:** is the final efficiency objective per generated image (÷1,060) or per scored scene (÷60)? Should `total_seconds` cover all 1,060 (what we do) or only the 60?
2. **Auxiliary channels that don't match the render.**
   - In many paired scenes labelled `driver_phone: YES`, the instance mask, canny and depth show the driver's arm raised to the ear. The RGB render and the real photo hold the phone low. Clearest example: `sample_00005`; others are 01–04, 07, 08, 14–16, 22, 24, 26, 45, 47, 49, 54, 57, 59.
   - **Question:** is this known? Do the official validity checks (SAM or manual review) use these masks? A generator conditioned on canny/depth inherits the wrong arm.
3. **Instance-seg colours.**
   - The PNG colours are the legend tone-mapped (AgX) at each scene's exposure, so `instance_seg_legend.json` never matches them verbatim.
   - **Question:** could an untoned class-id mask be released, or is decoding them part of the task?

## Track B

4. **Scored features.**
   - The site lists 31 features. The starter-kit code also scores height, weight and head angles, 36 in all.
   - **Question:** which set counts, and how are numeric features (height in m, weight in kg) scored: exact match or tolerance?
   - Related: `DEFAULT_IGNORED_FEATURES` in `track_b_evaluator.py` lists `height_m` and `weight_kg`, but the label keys are `driver_height_m` and `driver_weight_kg`. So the code scores them, and with exact matching on a continuous value no scene can be an exact match. Is that intended, or should the ignore list name the label keys?
5. **Ranking.**
   - **Question:** how are accuracy and latency combined (Pareto, weights, or a latency cap), and is latency measured per image including model load?

## Answered 2026-10-31 (Discord, track-a-forum, Rifaath)

- **How many hidden images, and the 2-hour limit:** at most 100 images. The 2-hour limit can change; it is a safety
  cap for the evaluation runner and there will be ample time. Replaced on 2026-11-03 by per-scene limits
  (15 min loading, 2 min per Track A scene, 30 s per Track B image).
- **Do the hidden scenes have the same channels** (label, canny, depth, instance segmentation in the exact-legend-colour
  format)? Yes.
- **Is the 26/27 Oct re-render of scenes 00000-00029 final?** No: "those will be updated soon". Everything measured or
  fitted on 0-29 (official evaluator, mask check, camera/LED models, fine-tune) has to be re-checked when it lands.

## Already answered (2026-10-14, Lev)

- SAM is an optimisation objective plus manual review, with no fixed threshold.
- The final failure evaluation uses Qwen plus an unseen BMW industrial VLM.
- Use the file names and palette as the evaluation code expects.
