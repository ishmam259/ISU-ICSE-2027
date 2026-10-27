# Status speech: ISU-Challenge Track A (about 10 minutes)

As of 2026-10-18 · Speaker: Farhan Tahsin Khan · About 1,400 words at a normal pace. Pause briefly at each `---`.

---

## 1. Opening (45 s)

Good morning, everyone. Over the next ten minutes I'll explain what our team is working on, why it matters, how we are judged, what we've built so far, what the results say, and where the real risks are.

We are team IUT_event_horizon: Ishmam Tahmid, our team leader, and me, Farhan. We're competing in the ISU-Challenge, the competition track of the ICSE 2027 software engineering conference. Industry is involved, including BMW, so the problem is a real one.

---

## 2. The problem behind the competition (1 min 30 s)

Modern cars are starting to use AI to watch the cabin. Is the driver wearing a seat belt? Holding a phone? Is there a child seat, and is a baby in it? Is a suitcase on a seat? These answers feed safety features, so mistakes matter.

The AI doing this is a vision-language model, a VLM. You show it a picture and ask questions in plain language, and it answers.

The big question for car makers is how to test such a system. Collecting real photos of every lighting, every outfit and every passenger is slow and expensive. Simulation is cheap: you can render thousands of car interiors in a 3D program. But a model tested only on clean renders may still fail on real, messy photos.

So the challenge asks: can you take simulated images and turn them into realistic test images that make these models fail? Every failure we find is a weak spot exposed before it reaches a real car.

---

## 3. What we are given and what we must deliver (1 min 15 s)

There are two tracks. Track B builds the answering model. We entered **Track A, test generation**: we build the images that try to break it.

The organisers give us 1,060 car-interior images rendered in Blender. Each comes with labels for 42 features, such as belt, phone, passengers and baby seat, plus segmentation masks, edge maps and depth maps. For 60 of these scenes, the organisers built the scene in a real car and photographed it. Those 60 real photos are the heart of the scoring.

We must deliver one realistic image per rendered image, at the same size and from the same viewpoint, plus how long each took, plus code anyone can rerun. The submission is due on the 27th of November; the paper on the 4th of December.

---

## 4. The one rule that matters most (1 min)

There is one strict rule: **we may change appearance, never content.**

Allowed: lighting, textures, materials, clothing, shirt colour, the environment outside the window.

Not allowed: adding, removing, moving or reshaping anything. We can't fade out a seat belt, hide a phone or move a passenger. The organiser confirmed to us by email exactly which 20 features must stay true.

This matters because the easy way to fool an AI is to cheat: just erase the belt and the AI says "no belt". That isn't a model failure, it's a wrong test. So every image we make has to be honest.

---

## 5. How we are scored (1 min 30 s)

Scoring has a gate and four goals.

The gate is **validity**. A segmentation model splits the original and our image into regions, and they must line up. If the structure changed, the image doesn't count.

Then the four goals:

- **Failure rate:** on the 60 scenes with real photos, the AI answers the questions on the real photo and on our image. Any different answer counts as a failure, which is good for us.
- **Realism:** statistical measures, such as FID and KID, of how close our images look to the real photos.
- **Diversity:** how varied our failures are, both in which features fail and in how the images look.
- **Efficiency:** seconds per image. A slow, heavy pipeline is penalised.

Teams are ranked on all four together: you do well if nobody beats you on every goal at once. So we can't win by maximising one and ignoring the rest. And the final round adds an industrial AI judge that **nobody has seen**.

---

## 6. What we learned from the data (1 min)

We started by studying the data before building anything. Three findings shaped the rest of the work.

First, the 60 scored scenes are special. All are in a garage, there are no passengers, and only three real people sat as drivers.

Second, the real camera brightens images automatically, while many renders are much darker. Real photos are also about 2.7 times more colourful and warmer.

Third, and most useful: **a black seat belt on a black shirt is almost invisible in real photos.** Shirt colour is allowed to change, so this became one of our honest attacks.

---

## 7. What we built (1 min 30 s)

First, our own measuring tools. The official validity check barely separates good edits from broken ones. On a test we built, it scored 0.63, where 0.5 is a coin flip. So we built a stricter check using the masks, which scored 0.99. Now we can trust that our failures are real.

Second, the baseline. The untouched renders already fool the main judge, Qwen, on 50 of 60 scenes. That is the bar to beat, and it's a high one.

Third, two families of generators. I worked on classical image processing: a camera model that matches colour, exposure and lens, plus targeted edits to shading, lighting and fabric. These gave our most realistic images, with the best FID of 116.9 against 133 for the renders, but they didn't fool the AI more often.

Ishmam built a fast learned pipeline. A small "student" network turns renders into photo-like images and adds attacks such as darkening the shirt under the belt. Its latest version, v3e, fools the judge on **53 of 60 scenes**, passes our strict check on all 60, and takes about a fifth of a second per image.

---

## 8. The honest picture: risks (1 min 15 s)

Now the uncomfortable part.

We tested seven other AI families as stand-ins for the unseen final judge, including InternVL, LLaVA, Pixtral, Gemma and Llama. **Most of them are fooled about as often by the plain renders as by our images.** So our gain may be specific to Qwen, and the final judge may behave more like the others.

There are good signs too. The seat-belt attack does transfer: on Llama, belt mistakes doubled, from 8 to 16. And on one model, InternVL3-14B, our images clearly beat the renders.

The judge is also noisy. Changes invisible to a person can flip five to ten scenes, so we don't trust differences of one or two scenes. We'd rather report "no change" than claim a win we can't prove.

---

## 9. Next steps (45 s)

From here:

1. Choose the final pipeline, with v3e as the current lead.
2. Generate and validate all 1,060 images, not just the 60.
3. Strengthen attacks that transfer across judges, like the belt attack.
4. Confirm submission details with the organisers.
5. Write the paper as we go, since reproducibility is scored too.

---

## 10. Close (30 s)

To sum up: the task is to fool in-car AI honestly, changing how the scene looks and never what is in it. We have the tools to check ourselves and a validated candidate that beats the baseline on our main judge. The challenge now is making it hold up against a judge we can't see.

Submission is on the 27th of November, the paper on the 4th of December. Thank you, and I'm happy to take questions.
