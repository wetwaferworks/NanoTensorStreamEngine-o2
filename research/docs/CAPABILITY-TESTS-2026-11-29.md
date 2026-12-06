# Capability tests - Nov 29 2026

NTSE uniform packs U8 / U6 / U4 (plain stored f16 scales, option B, rebuilt with the zero-scale fix) against the raw bf16 checkpoint. Measured numbers first; labels and limits after the tables. All generation is greedy (argmax) and deterministic; every item ran once per mode.

**Reference lane.** Raw bf16 free generation does not fit this machine (about 18 GB of weights vs a 4 GB GPU and 15.7 GB RAM). So: teacher-forced tests (perplexity, flips, per-category NLL, stop probability) use raw bf16 as the reference; free-generation tests use **U8 as the closest reference lane**, which matches bf16 on every teacher-forced item (0 flips on A3 and on the term set).

## 1. Headline table

| Test | U8 | U6 | U4 |
|---|---|---|---|
| Math, GSM8K test (first 50), final answer | 46/50 | 47/50 | 44/50 |
| Logic puzzles (15) | 15/15 | 15/15 | 14/15 |
| Instruction following (30 format checks) | 29/30 | 29/30 | 29/30 |
| Code, run against asserts in a sandbox (20) | 20/20 | 20/20 | 20/20 |
| Long-context needle, ~2,500 tokens, 5 depths | 5/5 | 5/5 | 5/5 |
| Multi-turn memory/consistency (10 conversations) | 10/10 | 10/10 | 10/10 |
| A3 free generation, graded (127 items) | 123/127 | 123/127 | 124/127 |
| 141-item generation set, graded | 134/141 | 134/141 | 135/141 |
| Stop/termination: ended with EOS within budget, all generated answers | 271/271 (ran on: 0) | 271/271 (ran on: 0) | 271/271 (ran on: 0) |

**Held-out perplexity** (WikiText-2 raw test, 8 fixed chunks, 3,047 scored tokens, teacher-forced, CPU fp32):

*Correction (13:45 ET): the first version divided by 3,055 tokens, which includes the 8 unscored BOS context tokens. The values below use the 3,047 scored tokens (receipts-ppl-v2.json); every number moved by the same factor, so the comparison between modes is unchanged.*

| Mode | NLL/token | Perplexity |
|---|---|---|
| bf16 raw (ref) | 2.4630 | 11.74 |
| U8 | 2.4632 | 11.74 |
| U6 | 2.4593 | 11.70 |
| U4 | 2.5117 | 12.33 |
| base (overnight PQ pack, for scale) | 3.5200 | 33.78 |

## 2. Free generation on A3 with gold-token scoring

Gold-token ids are the teacher-forced tokenization of each gold answer (same as ln_retain). *first* = first generated token equals the first gold token; *whole* = the generated tokens start with the whole gold sequence; *exact* = normalized first line equals the gold answer; *graded* = the battery's own grader (accepts equivalent forms).

| Mode | graded | gold first-token | gold whole-answer | exact match | EOS stop |
|---|---|---|---|---|---|
| U8 | 123/127 | 114/127 | 109/127 | 109/127 | 127/127 |
| U6 | 123/127 | 114/127 | 109/127 | 109/127 | 127/127 |
| U4 | 124/127 | 119/127 | 115/127 | 115/127 | 127/127 |

(The A3 teacher-forced set has 139 items; 12 are unanswerable 'cand' items with no single gold answer in the generation battery, so the free-generation subset is 127.) Raw bf16 teacher-forced on the same items: first token 117/139, all tokens 110/139.

## 3. Mr Data's asks: flips and per-category tables (teacher-forced, CPU)

Flips vs raw bf16: **A3: U8 0, U6 0, U4 8. Term set: U8 0, U6 0, U4 2.**

| U4 flip | set | bf16 first/all | U4 first/all | bf16 NLL | U4 NLL |
|---|---|---|---|---|---|
| m04 | multi | [0, 0] | [1, 1] | 2.052 | 1.183 |
| m08 | multi | [1, 1] | [1, 0] | 0.533 | 3.133 |
| p_insect_1 | para | [0, 0] | [1, 1] | 0.875 | 0.551 |
| p_insect_2 | para | [0, 0] | [1, 1] | 0.839 | 0.730 |
| p_water_1 | para | [1, 0] | [1, 1] | 1.206 | 0.469 |
| q46 | quiz | [1, 0] | [1, 1] | 1.206 | 0.469 |
| q48 | quiz | [0, 0] | [1, 1] | 0.875 | 0.551 |
| r05 | pass | [0, 0] | [1, 1] | 1.546 | 1.176 |
| t46 | term | [1, 0] | [1, 1] | 1.207 | 0.470 |
| t48 | term | [0, 0] | [1, 1] | 0.880 | 0.555 |

Per category (n; first-token correct; all-tokens correct; summed gold NLL):

| Category | bf16 | U8 | U6 | U4 |
|---|---|---|---|---|
| calib (n=16) | 16 / 16 / 0.80 | 16 / 16 / 0.80 | 16 / 16 / 0.95 | 16 / 16 / 2.33 |
| cand (n=12) | 3 / 1 / 140.46 | 3 / 1 / 139.83 | 3 / 1 / 138.68 | 3 / 1 / 132.30 |
| multi (n=12) | 9 / 9 / 8.47 | 9 / 9 / 8.33 | 9 / 9 / 8.70 | 10 / 9 / 11.89 |
| para (n=39) | 34 / 31 / 32.87 | 34 / 31 / 32.04 | 34 / 31 / 33.42 | 36 / 34 / 26.13 |
| pass (n=10) | 8 / 8 / 5.53 | 8 / 8 / 5.30 | 8 / 8 / 5.61 | 9 / 9 / 4.66 |
| quiz (n=50) | 47 / 45 / 23.75 | 47 / 45 / 23.16 | 47 / 45 / 24.35 | 48 / 47 / 18.27 |
| term (n=50) | 47 / 45 / 24.29 | 47 / 45 / 23.66 | 47 / 45 / 24.95 | 48 / 47 / 19.18 |

Term set stop: stop token is the argmax right after the gold answer on 50/50 items in every mode (mean P(stop) 1.0).

## 4. Per-item differences between modes (free generation)

- **GSM8K misses:** U8 g09, g13, g38, g44 (46/50). U6 g13, g38, g44 (47/50; gets g09). U4 g03, g09, g13, g21, g38, g46 (44/50; gets g44). g13 and g38 are missed in every mode. U4 is 2 below U8 on 50 problems, which is inside the noise of a 50-item sample (one problem = 2 points); treat it as "no clear loss measured", not as "equal".
- **Logic:** U4 misses l09 (answered Wednesday, gold Thursday). U8 and U6 15/15.
- **Instruction following:** U8 and U6 miss f07 (asked to end with yes or no; ended with an explanation sentence). U4 passes f07 but misses f28 (asked to start with "# Summary" in 2 lines). 29/30 everywhere.
- **Code, long context, multi-turn:** no misses in any mode. Needle found at all 5 depths in every mode.
- **A3 / 141-item set:** U6 and U8 give the same token ids on 139/141 items (differ i08, i10, both still pass). U4 differs from U8 on 12/141. Its grade changes are m04 fail to pass, r05 fail to pass, m08 pass to fail. Its higher gold-token and exact-match counts come from surface form, not from new knowledge: it writes "6" where U8 writes "Six" (q48, p_insect_1, p_insect_2) and "H2O" where U8 writes "H₂O" (q46, p_water_1). The grader accepts both forms. These are exactly the same 8 items that flipped in the teacher-forced A3 comparison against raw bf16 (section 3), so the free-generation and teacher-forced results agree.
- **Token-level agreement with U8** (same greedy tokens on the whole answer): U6 47/95 on math/logic/instruction (long reasoning outputs drift), 35/35 on code/long/multi; U4 15/95 and 31/35. The answers drift while the scores hold.
- **Answer length:** mean generated tokens per math/logic/instruction answer: U8 55.8, U6 56.8, U4 51.3.

## 5. Labels and limits

- **U8 and U6:** these are NEW measured results with plain stored f16 scales (option B packs). On every teacher-forced measure they track raw bf16 closely: perplexity 11.74 / 11.70 vs 11.74, 0 item flips on A3 and on the term set, and the same per-category counts. In free generation they score the same within one item on every test.
- **U4:** measured as printed. It loses on held-out perplexity (12.33 vs 11.74; +0.0488 NLL per token, +2.0%, paired 95% CI [0.0378, 0.0615], worse on all 8 chunks), loses on calibration NLL (2.33 vs 0.80) and on summed multi NLL (11.89 vs 8.47), and drops 2 GSM8K problems and 1 logic puzzle against U8. It scores *above* bf16 on the A3 quiz/para/pass NLL and on gold-token/exact counts, but section 4 shows those gains are mostly answer formatting ("6", "H2O"), not knowledge. **Do not read the U4 A3 numbers as a quality gain.**
- **Sample sizes are small** (50 / 15 / 30 / 20 / 5 / 10 items). One item is 2-20 points. These tests show whether a capability is still there; they cannot rank modes that are within a few items of each other.
- **Reference:** raw bf16 free generation could not run on this machine (see the top of this report). U8 is the free-generation reference. It has 0 teacher-forced flips against bf16, but it is not bf16.
- **Held-out text:** WikiText-2 is public encyclopedia text that no NTSE tuning or calibration step used. The model's own pretraining data is not public, so "never seen in pretraining" cannot be proven. The test measures the difference between modes on a fixed text.
- **Determinism:** greedy decoding, no sampling, one item at a time with state reset, bf16 lm_head in every mode. Token ids for every answer are in the receipts (`gen_ids` / `gen_ids_sha16`). This round did not rerun the free-generation set twice to show run-to-run identity. The thread-hash check earlier this morning covered teacher-forced CPU runs only.
- **Wall times are not speed results.** The U8 math/logic/instruction run shared the machine with the CPU perplexity job. Speed results are in the U4/U6/U8 results report.

## 6. How it ran

| Run | U8 | U6 | U4 |
|---|---|---|---|
| 141-item generation set (incl. A3 127), max 48 new tokens | 869 s | 597 s | 457 s |
| GSM8K 50 + logic 15 + instruction 30 (max 256 / 128 new) | 3,390 s | 2,306 s | 1,311 s |
| Code 20 + needle 5 (max 32 new, 8,192 positions) + multi-turn 10 | 1,342 s | 1,079 s | 841 s |

- Workstation clock (ET): GPU chain 07:49 to 11:25 (one restart at 08:03 after a Windows console encoding crash in the runner's print. No item results were lost; the first attempt was discarded and the whole arm reran). CPU perplexity 07:49 to 08:50, 12 threads, BelowNormal.
- Engine: `nemo-engine-u.exe` (scratch chat engine + U-lane GPU backend reading the pack straight from the .nq2 file), sha256 ecb3bcfc…6e82. Perplexity: `ln_retain_u2.exe --raw`, sha256 f12f3024…9e9a.
- Packs (option B, zero-scale fix): U8 f7780b26…3d62, U6 895c2597…b4c4, U4 bfaa6025…b066 (full hashes in receipts).
- Build: release, gcc 16.2.0 (MSYS2 UCRT64), -O2; GPU kernels NVRTC sm_86. Scratch repo HEAD 3c09f670 (not pushed); scratch tools uncommitted.
- Item sources: GSM8K test split, first 50 (openai/grade-school-math test.jsonl, sha256 3730d312…9d14). WikiText-2 raw test (parquet sha256 5f1bea06…6d91; perplexity slice = 8 chunks, probe sha256 1307dfb1…eb6a; needle haystack from a later part of the same split). Logic, instruction, code and multi-turn items were written for this test. items.json sha256 028cb079…c9b7.
- Code grading: the box runs each generated function against its asserts in a separate Python process with a timeout, never on the workstation. Grader sanity check: a wrong function fails and a correct one passes.
- Rules kept: no commits, pushes or default changes; gate.ps1, cpucap.ps1 and pchie_nanoquant.exe not touched; no weight downloads; GPU-BUSY set for every GPU run and removed at the end (absent at 11:30).
- Receipts (scrubbed): `/workspace/shared/ntse-u468/receipts-capab-u8.json`, `-u6.json`, `-u4.json` (per-item grades, token ids, gold ids), `receipts-ppl.json` (superseded for the token count by `receipts-ppl-v2.json`), and `receipts-flips-percategory.json` (from 08:00).

## 7. Roadmap (not run in this round)

Larger samples (full GSM8K test, 100+ instruction checks) to separate U4 from U8 with confidence; needle at 8k-32k tokens; longer multi-turn sessions; a second free-generation pass to prove run-to-run token identity; raw bf16 free generation on a machine that can hold the model.
