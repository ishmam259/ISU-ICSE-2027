# Discord message to Ishmam (2026-10-27)

**1. Urgent: the organisers re-rendered scenes 0–29.**
- HF dataset commits:
  - `6be3ace8` (26 Oct): "Withhold paired scenes 30-59; re-render paired scenes 0-29 with scene_v4".
  - `e9a8eb3c` (27 Oct): "Paired scenes: phone pose as in the real photo".
- For scenes 0–29, the renders, canny, depth and instance_seg are all new; the renders change by 12–24/255 on average.
- Labels and real photos are unchanged. Synthetic renders (60+) are unchanged.
- So every 0–29 number we have (E1.12, E1.13, your evaluator runs, the judge panel) is on the **old** renders. The withheld scenes will be in the new version. The candidate needs a rebuild from the new renders and a re-score, and probably a refit of anything fitted on render↔real pairs (camera/LED model, GAN). Please pull a fresh copy of the dataset.

**2. New-format masks: the new ones are right.** Contact sheets: `farhan/Processed Dataset/newseg_check/sheet_scored.jpg` and `sheet_synthetic.jpg`.
- The new PNGs decode by exact colour match: every pixel of all 1,030 scenes matches a legend colour.
- Where they disagree with masks_v2, the new ones are correct:
  - **baby:** v2 called the blanket "baby"; the new mask marks the actual baby.
  - **co-driver / rear belts:** v2 missed them (e.g. 00063, 00080); the new mask has them.
  - **driver phone:** in the hand, where v2 had a fixed blob at the ear.
  - **suitcase:** v2 missed it in some scored scenes (e.g. 00008).
- I built **masks_v3** from them (`Scripts/newseg_check.py build`) and recalibrated the mask check on the new renders + masks_v3 (`Processed Dataset/validity_v3/`): edge 0.50, contrast 0.60; it catches 93.5% of invalid edits (was 87.6%) with 1.9% false flags, AUC 0.986.
- Use masks_v3 for anything built from the new renders. Keep masks_v2 only for images built from the old ones.

**3. E1.13 (v3e_t015_e110 vs v3e_t015): keep e110.**
- Qwen-3B fp32: 25/30 vs 24/30. The one difference is confirmed: **00027 gains a genuine belt flip** (3/3 votes). No losses. Failing scenes: genuine 21, anti 4.
- Mask check v2: 30/30. KID 0.1084 vs 0.1079, CLIP 0.0986 vs 0.0995, SAM 0.400 vs 0.403, Moondream 24 vs 24, so it costs nothing.
- 00025 doesn't flip on Qwen in my run (it did in yours), which is within noise.
- This is all on the old renders, so I'll repeat it once you rebuild on the new ones.
- **Belts in 00025 / 00027, by eye:** the belt is still in place on the black shirt (same path, edges kept), just low contrast. That's what Lev allows, and it looks like the real photos with black shirts. The worst case is 00003, where it's barely visible. Close-up: `farhan/Kernels/V1.13_v3e-e110-check/belt_closeup.jpg`.

**4. Maroon:** keep your version (each scene that drew maroon gets another dark colour; the palette is otherwise unchanged). It achieves what E1.10 meant (no maroon) without reshuffling every scene's colour, so no rebuild for that.

**5. Paper:**
- `Report/README.md` open items rewritten; the re-render is now item 1.
- Evaluation protocol for scenes 0–29 drafted as section 3.0 of `Report/evaluation_protocol.md`.
