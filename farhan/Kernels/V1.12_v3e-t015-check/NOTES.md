# V1.12_v3e-t015-check

T1 of Ishmam's 0-29 refit candidate **v3e_t015** (teacher strength 0.15, camera blur off) against the reference
**v3e_t035** (teacher strength 0.35) on the real photos `sample_00000`-`00029` only (2026-10-22 rule). Same method as
E1.9: Qwen2.5-VL-3B fp32, 3-vote jitter confirmation, genuine/anti split, mask check v2 (lev2026).

| Run | Kernel | Hardware |
|---|---|---|
| T1 | `farhantahsinkhan/isu-v3e-t015-t1` v1 | 2x T4 |
| Mask check v2 + CLIP | `farhantahsinkhan/isu-v112-t015-mask` v1 | CPU |

Images: `shared/v3e_t015_seed0_30/`, `shared/v3e_t035_seed0_30/` (main bc9cd6d), uploaded as private datasets
`farhantahsinkhan/isu-v3e-t015-seed0-30` and `isu-v3e-t035-seed0-30`. These are the exact files the official
evaluator scored (Ishmam: t015 24/30, KID 0.108, SAM 0.593; t035 27/30, KID 0.114, SAM 0.530).

## Caveats (read before comparing the two sets)

1. **The two sets differ in more than the teacher strength.** The 0.35 reference has the **camera blur on**; the
   candidate has it off. The 0.35 blur-off images were not kept and cannot be rebuilt on the GPU that scored them
   (a local rebuild differs by about 1.2/255 per pixel). Ishmam measured blur-off alone at **+0.014 SAM** (0.530 to
   0.544) and 27 to 25/30 failures, so most of the SAM gap (0.063) comes from the teacher, but part of any
   failure-rate difference may come from the blur.
2. **Farhan's E1.10 shirt change is not applied** to either set (black on belt scenes, maroon dropped). Both use the
   v3e per-scene colours; shirts labelled BLACK stay unpainted. On 0-29 the change would only touch the belt scenes
   **00003** (olive), **00025** and **00027** (maroon); the other 7 of the 11 belt scenes already have a BLACK shirt.
   So this T1 does not test E1.10, and its belt results on those three scenes would likely move with it.
3. Only seed 0; there is no second training seed at 0.15 yet.

## Results

Pending (kernels pushed 2026-10-24).
