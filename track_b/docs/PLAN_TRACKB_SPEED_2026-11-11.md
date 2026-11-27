# Plan, 11 Nov 2026: Track B seconds per scene

Goal: lower the leaderboard "s / scene" for Track B and keep 10,749/10,749. Scenes 30–59 are never used. Every kit
push needs Ishmam's yes, one push at a time.

## 1. What the number is

- "s / scene" = the whole prediction step (start, model loading, 530 images) ÷ 530. It is not the latency in the rules
  (mean `predict()` time after loading), where we already lead.
- The leaderboard orders Track B by accuracy, ties by the newer entry. s / scene does not change our rank today.

| Team | Accuracy | Latency (s/image) | Predict total | Whole step | s / scene | Outside predict |
|---|---|---|---|---|---|---|
| Us, C17 | 10,749 | 0.0712 | 37.8 s | 158.3 s | **0.299** | **120.5 s** |
| no-27 | 10,749 | 0.0869 | 46.1 s | 56.7 s | 0.107 | 10.7 s |
| team-21 (not perfect) | 10,694–10,718 | 0.060 | 31.9 s | 40.8 s | 0.077 | 8.9 s |

**76% of our number is loading.** To pass no-27 we need the whole step under 56.7 s: with predict at 37.8 s that
leaves 19 s for everything else.

## 2. Where the 120 s goes (measured from the public run logs)

The step times of all 14 of our official runs are in the GitHub Actions logs. Set against what each candidate loaded:

| Weights read at load | Runs | Preflight step | Time outside predict |
|---|---|---|---|
| 4.3 GB (first entry) | 1 | 10 s | 15 s |
| 9.2–9.4 GB (Qwen3-VL-4B + classifiers) | 3 | 41–45 s | 14, 34, 39 s |
| 10.7 GB (+ three SigLIP2 towers) | 3 | 95–100 s | 93, 98, 99 s |
| 13.2 GB (4B + InternVL3-2B, early) | 4 | 100–107 s | 34, 37, 97, 106 s |
| 14.9 GB (4B + 2B + towers, C14–C17) | 3 | 76–139 s | 147, 120, 120 s |

- On the cloud GPU the same C17 load takes 15 s (imports 4.4, `create_system` 6.1, `set_prompt` 4.6) with a fast
  disk. So on the runner about 25 s is CPU work (its 4 cores are about 1.7× slower) and about 95 s is reading weights
  from disk at roughly 130–160 MB/s.
- There is a step near 10 GB: every run at or under 9.4 GB loaded in 14–39 s, every run at 10.7 GB or more (bar two
  lucky ones) took 93 s or more. Reading: the runner has about 16 GB of RAM; the preflight step reads the same files
  just before the scored step, and if they all fit in the file cache the scored step reads them from memory. Above
  that the cache is pushed out and everything is read from disk again. This is an inference from 14 runs, not
  something the organisers state.
- no-27 and team-21 load in 7–11 s, so they use no large model.

**So the lever is bytes on disk.** Each GB costs 6–8 s when cold, and getting under about 9 GB probably makes the
load warm.

Current bytes: Qwen3-VL-4B 8.9 GB, Qwen3-VL-2B 4.3 GB, three SigLIP2 towers 1.3 GB (already int8), six classifiers
and three suitcase nets 0.5 GB.

## 3. Steps

Estimates below are from the table above; they are estimates until a run confirms them.

### Update 11 Nov, 18:45 BDT: int8 rejected, Step 1 replaced by exact steps

- **Int8 per row failed the gate** (s135): 10 answers differ, one of them on a clean real photo (sample 24, belt
  YES → NO), mean margin change 0.4–0.9, 48 margins moved over half their gap. Not used.
- **Why the line sits near 10 GB:** the kit says the container gets 14 GB of RAM, and the runner looks like a 16 GB
  machine (4 cores, one L4). Weight files read in the preflight stay in the file cache for the scored step, but only
  about 10 GB fit next to our process. We read the files in the same order both times, so at the end of the preflight
  only the last ~10 GB are cached. The scored step then starts at the first file, and each read evicts the next
  cached file before we reach it, so everything comes from disk (about 125–160 MB/s, the default throughput of a gp3
  disk).
- **New Step 1a, exact:** store the weights in chunks of about 256 MB and load chunks that are still in the file cache
  first (`mincore`). Only the bytes that did not fit (about 15 − 10 = 5 GB) come from disk: about 35 s instead of
  95 s. The models are built empty on the GPU and filled from the chunks; gate = every parameter and buffer
  bit-identical to `from_pretrained`. If the residency check fails, it falls back to the normal order.
- **New Step 1b, exact:** cut the vocabulary rows (input embedding to the tokens our fixed questions can produce,
  output head to the answer tokens). The questions are fixed text in `iut_system.py`, so the token set is known;
  an id outside it raises before the GPU call. Saves 1.4 GB in bf16.
- **New Step 1c, exact:** bit-pack bf16 as the low byte plus a 4-bit code for the high byte (sign and exponent, 15
  most common values per tensor, exceptions listed), unpacked on the GPU. About 0.8 of the size. Measured first.
- With 1a–1c: about 10.5 GB stored, nearly all read from the cache → estimated 30 s outside predict (0.13 s/scene);
  with Step 2's CPU trim, about 20 s (0.11). No answer can change.
- Group-wise int8 (scales per 32–64 weights) is only tested if the exact steps fall short.

### Results, 11 Nov evening (C18 draft)

- s136/s137: models built empty on the GPU and filled from the chunks: every parameter and buffer bit-identical to
  C17 (after computing the rotary frequencies on the CPU). The fixed questions use 69 token ids; vocabulary cut:
  all 901 margins bit-identical.
- s137, C18 vs C17: **0 answers differ** on real 0–29, garage 0–29, renders 60–1029 and both image-change suites;
  same scores (478/478, 478/478, 20,090/20,090, 5,256/5,258, 2,868/2,868).
- s138, exact 12-bit packing: 4B 6.09 GB, 2B 2.74 GB (from 13.1 GB in total), 63 s to pack on 4 cores, every weight
  bit-identical after unpacking, 0 of 60 answers differ. Total read at load ≈ 10.6 GB.
- Page-cache detection (`mincore`) cannot be tested on the cloud GPU (sandboxed filesystem, always reports cached);
  on a real kernel (laptop Docker) it is exact. A capped-container model showed no order effect without host
  memory pressure; the host-pressure model crashed Docker Desktop and must be rerun with smaller files.
- To do before a push: classifiers before or after the VLMs by residency (both orders tested against C17), clean
  interleaved timing on 4 cores (the s137 per-image times ran next to other jobs), offline Docker build and test with
  the official limits, then ask for the push. The official log will show the cached fraction (one stderr line).

### C18 candidate ready, 12 Nov (local kit commit 8b338d8 on branch c18-kit, not pushed)

- s139 (4 cores, interleaved with C17 image by image, both load orders): **0 answers differ** on real 0–29, garage
  0–29, renders 60–1029, real 0–29 × 11 image changes and garage × 6; same scores; per-image times equal (real
  0.345 vs 0.349 s, renders 0.0117 vs 0.0118 s). Every parameter and buffer bit-identical to C17's.
- Load on 4 cores with a warm cache: create_system 7.7 vs 8.5 s, set_prompt 1.6 vs 5.6 s.
- Stored VLM bytes 13.1 → 8.8 GB; the folder (1.71 GB) and its 17 weight files are unchanged.
- Not tested: the Docker build itself (download, pack at build time). A failed build does not count as an evaluation.
- After the push, read the step times and the stderr line "iut: 31 VLM weight chunks, N% in the page cache" in the
  run log: they tell whether the cache theory holds.

### C18 official result, 12 Nov 00:40 BDT (pushed 00:12 BDT with Ishmam's yes; PR 20, run 43075680665)

| | correct | latency mean | latency total | predict step | s/scene | overhead |
|---|---|---|---|---|---|---|
| C17 | 10,749 | 0.0712 | 37.8 s | 158.3 s | 0.299 | 120.5 s |
| **C18** | **10,749** | **0.0704** | 37.3 s | **75.8 s** | **0.143** | **38.5 s** |

- Overhead 120.5 → 38.5 s (−82 s); s/scene halved. All answers right (real 30/30 and synthetic 500/500 exact).
- Build step 13 min 49 s (download + pack at build time) worked first time. Runner reports hardware "NVIDIA L4".
- The public log shows only step names, not our stderr, so the cached-fraction line cannot be read: the cache theory
  stays unproven, but the loading change works either way.
- Next: Step 2 (trim the CPU part of loading) is now a larger share of the remaining 38.5 s.

### C19 candidate (Step 2), 12 Nov night (local kit commit becd7fe on branch c19-kit, not pushed)

- Wall-clock split of C18's load on 4 cores, warm cache (s142): evaluator imports 7.5 s (not ours: the kit's own
  modules import transformers, sklearn, dynamo), create_system 11.5 s, set_prompt 7 s. Largest pieces: graph capture
  3.6, fill_packed 3.5 (12-bit unpack 2.9), warm-up 3.3 (suitcase nets 1.8), torch.load + load_state_dict 3.4,
  processors 1.7–2.2.
- Tried and dropped: blocking the sklearn import (already imported by the evaluator), processors in a thread (GIL:
  building the classifiers slowed 0.3 → 8 s).
- Kept (all exact): classifier/tower state dicts read straight to the GPU, gc frozen during graph capture, one warm-up
  pass before each capture instead of three, numpy page-cache count.
- s144: every parameter and buffer bit-identical, the six graphs' outputs bit-identical (20/20 inputs), 0 answers
  differ on real 0–29, garage 0–29, renders 60–1029 and real × 11 changes; per-image times equal. Load 27.1 → 23.7 s
  (4 alternating pairs, every pair faster). Expected on the runner: about 0.143 → 0.135 s/scene (estimate).
- What is left is mostly not ours (evaluator imports) or moves cost rather than removing it (warm-up). Larger gains
  need fewer bytes or fewer models: Step 3 (drop the 2B) or Step 4 (heads instead of the VLMs on real photos).

### C19 official result, 12 Nov 06:5x BDT (pushed 06:24 with Ishmam's yes; run 43127291025)

| | correct | latency mean | latency total | predict step | s/scene | overhead |
|---|---|---|---|---|---|---|
| C18 | 10,749 | 0.0704 | 37.3 s | 75.8 s | 0.143 | 38.5 s |
| C19 | 10,749 | 0.0740 | 39.2 s | 81.2 s | **0.153** | 42.0 s |

- Perfect again, but slower on every line, including per-image latency, which C19 did not touch (+5%). So this
  runner was slower than C18's: run-to-run noise is about ±0.01 s/scene, larger than C19's expected gain (~0.008).
- C19 is now the live entry. Whether the leaderboard keeps the best or the latest run is not known; if the latest,
  re-pushing C18 (identical answers) would show 0.143 again (needs Ishmam's yes, one evaluation).

### Step 1 (original, rejected). Store the two VLMs smaller, same models

- Store the large weight matrices as int8 per row and rebuild bf16 on the GPU at load, as the SigLIP2 towers already
  do (their outputs moved by 0.0004). 13.2 GB → about 6.7 GB; total 14.9 → about 8.5 GB.
- Cut the token-embedding rows we never use (our prompts use a few hundred of 151,936 tokens; the output side needs
  only the two answer tokens per question). Exact, no answer can change. About 0.7 GB more at int8.
- Entropy-code the int8 files (zstd) if the measured saving is over 10%; decoding costs CPU, so only if it pays.
- The Dockerfile downloads the pinned revisions, converts them and deletes the originals in the same layer
  (deterministic, CPU only; the build is 15 of the 30 minutes allowed today).
- Sizes measured (s135, both VLMs together; input and output embeddings are tied, 0.78 + 0.62 GB in bf16):

  | Storage | VLM bytes | Total with towers and classifiers | Answers |
  |---|---|---|---|
  | bf16 as today | 13.1 GB | 14.9 GB | – |
  | bf16, entropy-coded (lossless) | 8.8 GB | 10.6 GB | identical by construction |
  | same + unused vocabulary rows cut | about 7.9 GB | about 9.7 GB | identical by construction |
  | int8 per row | 6.6 GB | 8.4 GB | test running |
  | int8 + vocabulary cut | about 5.9 GB | about 7.7 GB | test running |
  | int8 + vocabulary cut + entropy-coded | about 5.1 GB | about 6.9 GB | test running |

  Entropy-coded sizes are the order-0 limit; a real coder lands a little above. The lossless route alone stops near
  the 10 GB step, so int8 is what gets clearly under it.
- **Test running now (s135):** every VLM margin and every answer on real 0–29 × 12 image changes and garage renders
  0–29 × 7, bf16 against int8, int6 and int5 storage. Result goes here before anything is built.
- Gate: no scored answer different from C17 on real 0–29, garage 0–29, renders 60–1029 and the image-change suite;
  no margin moved by more than half its distance to its threshold; the offline Docker test with 4 cores and 14 GB.
- Expected: total about 7.5–8.5 GB. Warm: 15–40 s outside predict → **0.10–0.15 s/scene**. Cold: about 75 s → 0.21.

### Step 2. Trim the CPU part of loading (exact, small)

- Load the two VLMs and the towers in parallel threads while the classifiers' CUDA graphs are captured.
- Import only what is used (no `torchvision`/`scipy` side imports), load each processor once from a trimmed local
  folder, warm-up with the smallest inputs that still touch every path.
- Expected: 25 s → about 15 s on the runner. Same answers by construction; checked with the same suite.

### Step 3. Decide on the Qwen3-VL-2B (your call)

- The 2B (4.3 GB) gives the real-photo emotion and gender answers and the second opinion on close seat-belt calls. C10,
  without it, also scored 10,749/10,749; the 2B was added for robustness (errors under image changes 13 → 2).
- Dropping it saves about 2.2 GB at int8 and about 0.05 s per real photo, and gives up that robustness for the final
  run's unseen images. My recommendation: keep it unless Step 1 lands just above the 9 GB line.

### Step 4. Replace the VLMs on real photos with small heads (largest gain, largest risk)

- A SigLIP2 tower already answers the real-photo phone question where small ConvNeXt crops had failed. Add seat-belt
  (on the belt close-up) and emotion heads to the same three towers, trained on real 0–29 with scene folds and on
  renders 60–1029 passed through our Track A translators (labels known), with the VLM margins as soft targets.
- If the heads match the VLMs, the VLMs are needed only on garage renders. Loading drops to under 2 GB and a real
  photo from about 0.75 s to about 0.2 s on the runner: whole step about 40–45 s → **about 0.08 s/scene**, ahead of
  no-27 and level with team-21.
- Risk: only 30 real photos to validate on, and earlier small belt models failed. Gate: 30/30 held-out on all three
  seeds for both features with a clear probability gap, and no more errors than C17 under the image changes. If the
  gate fails, this step is dropped and Step 1 is the result.
- Garage renders (none expected in the withheld 500, not known): keep one int8 VLM for them, or train the same heads
  on garage renders 0–29; decided after the fold results.

### Step 5. Predict time (after the load is fixed)

- Of the 37.8 s, about 13 s is the 500 renders and about 23 s the 30 real photos (estimate: cloud times × 2.1).
- Real path: ask the 2B at a smaller size only if margins hold (960 wide was rejected before; not retried), skip the
  second trio of classifiers on real photos when the first is sure. Each only with identical answers.

## 4. Order and pushes

1. Step 1 test result (today) → build C18 = Step 1 + Step 2 → full answer comparison → Docker test → ask for a push.
2. Read the official step times from the run log: preflight and whole step tell us whether the load was warm.
3. Step 4 study on the cloud GPU in parallel; it becomes C19 only if its gate passes.
4. If any official run is not 10,749/10,749, re-push C17 the same day (three evaluations per day).

## 5. Not doing

- Loading the VLMs lazily or in a background thread: the first real photo would wait for the load and can hit the
  30 s per-image limit.
- 4-bit VLM weights or a different, smaller VLM: answers change, and a 2B-only belt was already rejected.
- Anything that uses scenes 30–59, including tuning by repeated official pushes.
