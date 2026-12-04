# U4, U6 and U8: uniform 4-, 6- and 8-bit packs for NTSE

*Status as of 30 November 2026 (results of 29 November, with the GSM8K subsample, repeat-run identity and calibration runs that finished overnight). This is a research record, not a product sheet: every number below comes from a measurement receipt listed under [Evidence](#evidence), anything not yet measured is marked pending, and results resting on small samples say so.*

**In one paragraph.** NTSE now has a simple, exact weight format for Little Nemo (NVIDIA Nemotron Nano 9B v2): uniform symmetric codes at 4, 6 or 8 bits per weight, in groups of 128, with one plain 16-bit float scale per group, stored inside the existing `.nq2` version 3 container. **U4 is the product** (3.71 GiB, the fastest, and the only width that comes close to a 4 GB card). **U6 and U8 are fidelity references**: they track the original bf16 model so closely that they tell us how much U4 gives up. U4 costs about 2% of held-out log-likelihood (perplexity 12.33 against 11.74), keeps every capability we tested, and drops a few items on small samples that are too small to rank the widths. On an RTX 3050 Ti laptop GPU (4 GB), U4 decodes at 7.02 tokens per second plain and 9.78 with speculative decoding, and the speculative output is token-for-token identical to plain decoding.

---

## 1. Where we came from

**NTSE.** The NanoTensor Stream Engine began on 23 November 2026 as the Nano Quant Engine and was renamed on 25 November; the `nq2` tool names and the `.nq2` pack format kept their names. The idea from the start was JD's: compress the model into a packed file, stream it through the compute loop instead of holding it whole, and multiply straight from the packed blocks (Dense Tensor Compute) so the model never has to be unpacked. The runtime is pure C99; GPU code lives in `accel/`.

**The first packs were very small and lost too much.** The shipping pack is a product-quantized (codebook) pack at about 2.2 bits per weight. It runs on a 4 GB card, but the retention battery of 27–28 November showed what it costs: 31 of 119 first-answer hits against the original's 106 (29%), and a model that no longer stops when it is done. The battery also found where the loss lives: almost entirely in the Mamba `in_proj` and `out_proj` weights. Restoring those alone lifted the quiz from 17 to 47 of 50.

**Overnight 28–29 November: give the weights more bits, simply.** We emulated plain uniform 6- and 8-bit weights (groups of 128, a 16-bit scale per group) inside the teacher-forced scorer. Both matched raw bf16 on the 139-item battery (117 first-token and 110 all-token correct, the same as the original). The same night's streaming study showed that on this laptop the card is not the bottleneck: disk and then PCIe are, and a verify pass of 8 tokens costs almost the same as a pass of 1. That made speculative decoding the obvious lever.

**29 November: build the real thing and test it hard.**
1. JD chose the format at 4:14 AM: scales stored as plain IEEE binary16, with the built pack as the reference (not the emulation).
2. Three packs were built, a writer issue with zero-scale groups was found and fixed, and the packs were rebuilt.
3. Every projection tensor was checked on the GPU kernel against two independent references, the retention battery was re-run on the real packs, and thread-count determinism was checked.
4. A capability battery (math, logic, instruction following, code, long context, multi-turn, stopping) and a held-out perplexity test were run, and receipts were filled in after review.
5. The CUDA kernels and the transfer path were reworked for speed, with every change required to stay bit-identical.

**NanoQuant (a different, older tool).** Separately from the engine's old name, "NanoQuant" was the weight factorizer from JD's PCHIE project (its own `.nq1` files). NanoTensor packs supersede it. JD deprecated NanoQuant on 29 November, and its tools and the files it had produced were removed from the bench machine that day. Nothing in NTSE depends on it, and the `.nq2` format was never NanoQuant's.

---

## 2. Where we stand

### 2.1 The format

A U-pack is an ordinary `.nq2` version 3 stream (magic `NQ2\0`, block 128) with the uniform flag set (`flags = 8`). The uniform header carries the bit width (4, 6 or 8), `qmax`, the code offset, a scale-format field (1 = binary16), and the alignment (256 bytes).

| | U4 | U6 | U8 |
|---|---|---|---|
| Levels | 15 (−7…+7) | 63 (−31…+31) | 255 (−127…+127) |
| Bytes per 128-weight group (codes) | 64 | 96 | 128 |
| Scale per group | 1 × f16 | 1 × f16 | 1 × f16 |
| Nominal bits per weight | 4.125 | 6.125 | 8.125 |
| Complete bits per weight, whole pack | 4.1288 | 6.1307 | 8.1326 |

**The recipe, per group of 128 consecutive weights along a row:**
- `m = max |w|`, `s = m / qmax`, and the stored scale is `s` rounded to binary16 (nearest-even);
- `q = round(w / scale)`, clamped to ±`qmax`; the stored code is `q + 2^(b−1)` (offset binary), so the absmax writer never writes code 0 (the opt-in `neg` recipe of `nq2_uconv` uses it at U4 and U6, allowed by JD on 1 Dec 2026, and never at U8; see [OZAKI-II-CONVERSION.md](OZAKI-II-CONVERSION.md));
- the decode is `w' = (code − 2^(b−1)) × scale`.

**Packing.**
- U8 is one byte per code.
- U4 is two codes per byte, low nibble first.
- U6 is a little-endian bit stream: four codes in every three bytes.

**Edge cases.**
- A short last group, such as down_proj's 15,680 = 122 × 128 + 64, is padded with zero codes and still carries a full scale. That is why the complete rate is slightly above the nominal one.
- A group whose scale underflows to f16 zero stores all-zero codes. The first writer divided by that zero; it was fixed, and a unit test that passes on the fixed writer fails 384 checks on the old one.
- Rows containing NaN or Inf are refused.

**Why plain f16 scales differ slightly from the emulation.** An f16 scale below 2^−14 is subnormal and loses precision, and one below about 2^−25 becomes zero. In the packs this changes the decoded value of 0.01–0.02% of the 7.71 B weights, all in Mamba `in_proj` and worst in layer 0. It changed no item's correctness on either retention set.

**The packs (Little Nemo, 120 projection tensors over 56 layers):**

| Pack | Bytes | Size | Weight relative L2 error | SHA-256 |
|---|---|---|---|---|
| nemo9b-u8.nq2 | 7,839,409,920 | 7.301 GiB | 0.00669 | `f7780b265171c923d91951a4d2693b4fae147591634b373c71dc69cc5c7c3d62` |
| nemo9b-u6.nq2 | 5,909,712,640 | 5.504 GiB | 0.02783 | `895c2597fb6b83b56da7666b080d1c2b75e485a369ee577ec2ff6c8ed607b4c4` |
| nemo9b-u4.nq2 | 3,980,015,360 | 3.707 GiB | 0.12188 | `bfaa60257040cf3e9e522bf88f6fc64a9722d7baeac53fcce41bfd623640b066` |

The packs are not in this repository: they are derived from NVIDIA's weights under the NVIDIA Open Model License. The hashes let anyone who builds them check they got the same bytes.

### 2.2 Correctness of the GPU kernel

The GPU kernel reads the packed codes directly. It was checked on all 120 tensors of each pack, against two controls: an fp32 dense GEMV on an independently decoded matrix, and an fp64 host reference. Each tensor gets 8 activation vectors, and batched passes (B = 8, 5 + 3, 3 + 3 + 2) must equal B = 1 bit for bit.

| Width | Tensors passing | Worst relative L2 vs fp64 | Kernel output hash |
|---|---|---|---|
| U8 | 120 / 120 | 1.40e-7 | `8690dc72698b76be` |
| U6 | 120 / 120 | 1.40e-7 | `694ebd2bd563f1ea` |
| U4 | 120 / 120 | 1.39e-7 | `a7b3f1465fe84e34` |

**Thread-count determinism.** Teacher-forced CPU scoring of the full 50-item term set gives the same hash at 8, 4 and 1 threads for every width:

| Width | Hash at 8, 4 and 1 threads |
|---|---|
| U8 | `1359a883adee89fc` |
| U6 | `75ffe39f03d30e18` |
| U4 | `a3c2fb8005897957` |
| Untuned base | `2dbb65ab1fdc090b` |

The larger 139-item set ran at 8 threads only.

### 2.3 What the test results show

**How to read the quality tables.** Each table names its reference.
- **Teacher-forced tests** (perplexity, item flips, per-category scores) compare against **raw bf16**. They run on the CPU in fp32, with the bf16 output head.
- **Free-generation tests** cannot use bf16 as the reference. The raw model is about 18 GB, and this machine has a 4 GB GPU and 15.7 GB of RAM. So free generation is graded against **U8**, the closest lane that runs. U8 has zero teacher-forced flips against bf16, but it is not bf16, so the free-generation reference is **unvalidated**.
- All generation is greedy (argmax) with a bf16 output head, one item at a time with the state reset between items.

#### Held-out perplexity

**Reference: raw bf16, teacher-forced.**

The text is WikiText-2 raw test: eight fixed consecutive chunks, 3,047 scored tokens, CPU fp32. An earlier version of this table divided by 3,055, which counted the 8 unscored start tokens. The NLL sums are unchanged, and so is every comparison.

| Mode | NLL / token | Perplexity | Paired Δ NLL/token vs bf16 | Bootstrap 95% on Δ | Chunks worse / better |
|---|---|---|---|---|---|
| bf16 (reference) | 2.4630 | 11.74 | — | — | — |
| U8 | 2.4632 | 11.74 | +0.0002 | [−0.0007, +0.0011] | 5 / 3 |
| U6 | 2.4593 | 11.70 | −0.0036 | [−0.0073, −0.0001] | 2 / 6 |
| **U4** | **2.5117** | **12.33** | **+0.0488 (+2.0%)** | **[+0.0378, +0.0615]** | **8 / 0** |
| 2.2 bpw codebook pack (for scale) | 3.5200 | 33.78 | | | |

- **U4's loss is real and consistent.** It is worse on all eight chunks.
- **U8 is indistinguishable from bf16** on this slice.
- **U6 sits slightly below bf16.** We do not read that as "U6 is better than the original," and neither should you. The difference is 0.0036 nats per token, and its interval only just excludes zero. The eight chunks are consecutive slices, not a random sample of the test split. There is also a known asymmetry in the setup: the bf16 reference runs through the same scoring tool, at the same fp32 precision and with the same bf16 head, but on its own raw-weight path rather than through the U-pack loader. Until that path is checked (see section 3), this result is **within noise and unexplained**.

#### Capability battery (free generation)

**Reference: U8, which is unvalidated against bf16 for free generation.**

| Test | U8 (reference) | U6 | U4 |
|---|---|---|---|
| Math: GSM8K test, first 50, final answer | 46 / 50 | 47 / 50 | 44 / 50 |
| Logic puzzles | 15 / 15 | 15 / 15 | 14 / 15 |
| Instruction following (format checks) | 29 / 30 | 29 / 30 | 29 / 30 |
| Code, run against asserts in a sandbox | 20 / 20 | 20 / 20 | 20 / 20 |
| Long-context needle (about 2,500 tokens, 5 depths) | 5 / 5 | 5 / 5 | 5 / 5 |
| Multi-turn memory and consistency (10 conversations) | 10 / 10 | 10 / 10 | 10 / 10 |
| Retention battery, free generation, graded (127 items) | 123 / 127 | 123 / 127 | 124 / 127 |
| 141-item generation set, graded | 134 / 141 | 134 / 141 | 135 / 141 |
| Ended with an end-of-sequence token within budget | 271 / 271 | 271 / 271 | 271 / 271 |

**What this does and does not say.**
- Every capability is still present at every width.
- No answer ran on at any width: 271 of 271 stopped cleanly with an end-of-sequence token.
- **The samples are too small to rank the widths.** On 50 problems, one problem is 2 points. Relative to U8, U6 gains one GSM8K problem. U4 loses three and gains one. Two problems are missed at every width.
- A larger sample, below, still does not separate them.

#### GSM8K, 250-problem seeded subsample

The full 1,319-problem test split at all three widths would have run well past an eight-hour window, so JD deferred it. What ran overnight (2026-11-29 20:33 to 2026-11-30 03:57 ET, RTX 3050 Ti 4 GB) is a 250-problem subsample drawn from the full test split with seed 20261129 (`random.Random(20261129).sample`, then sorted by source index); 16 of the 250 are also in the first 50. Greedy decoding, chat on, thinking off, at most 256 new tokens, the same 250 problems for every width. Graded on the final number (the last `Answer: <number>` line, else the last number); an independent regrade agreed with the run's own grading on all 750 decisions.

| | U8 (reference) | U6 | U4 |
|---|---|---|---|
| Correct | 226 / 250 (90.4%) | 225 / 250 (90.0%) | 223 / 250 (89.2%) |
| Wilson 95% interval | 86.1% to 93.5% | 85.7% to 93.1% | 84.7% to 92.5% |
| Pass to fail / fail to pass vs U8 | – | 5 / 4 | 9 / 6 |
| Exact two-sided paired test vs U8 | – | p = 1.000 | p = 0.607 |
| Stopped naturally / answer format parsed | 250 / 250, 250 / 250 | 250 / 250, 250 / 250 | 250 / 250, 249 / 250 |

The intervals overlap almost completely and neither paired test comes close to significance, so **this subsample does not rank the widths either.** The full 1,319-problem run remains deferred.

**Calibration on the same answers.** Confidence is the geometric mean of the chosen tokens' probabilities over the answer. Mean confidence sits 1.3 to 1.8 points above accuracy at every width (slightly overconfident), with expected calibration error (10 bins) about 0.06 for all three: U8 0.0624, U6 0.0607, U4 0.0625; Brier 0.0795, 0.0827 and 0.0878. Almost all answers fall in the top two confidence bins, so these figures are dominated by them.

**Repeat-run identity.** A second free-generation pass of the 271-item generation set at each width was token-identical to the first: 813 of 813 items.

#### Item flips

**Reference: raw bf16, teacher-forced, on the 139-item battery and the 50-item term set.**

| | U8 | U6 | U4 |
|---|---|---|---|
| Flips on the 139-item battery | 0 | 0 | 8 |
| Flips on the term set | 0 | 0 | 2 |

U4's flips run mostly toward "correct", but they are not a quality gain:
- **They are surface form.** U4 writes "6" where the others write "Six", and "H2O" where they write "H₂O". The grader accepts both forms.
- **Some prompts are counted twice.** The paraphrase set deliberately repeats some quiz prompts word for word as controls, so a few of these flips are the same prompt scored twice.
- **One real loss.** U4 turned one multi-step item from right to wrong.
- **The same 8 items flip in free generation.** Graded against U8, they are exactly the items that flip in the teacher-forced comparison, so the two methods agree.
- **Not significant.** A sign test on the deduplicated flips gives p ≈ 0.125.

Per category, U4 is sharper on short tuned facts (quiz, paraphrase and passage NLL go down). It is worse on calibration NLL (2.33 against 0.80, though all 16 calibration items still pass) and on multi-step NLL (11.89 against 8.47). Together with the perplexity result, this looks like the confidence distortion you would expect from a 12% weight error, not an improvement.

#### Stopping

**Reference: raw bf16, teacher-forced.**

On the term set, the stop token is the top prediction right after the gold answer on 50 of 50 items in every mode. The shipping 2.2 bpw pack had lost this habit (0 of 50). In free generation, as above, all 271 answers ended with an end-of-sequence token at every width.

### 2.4 Speed: what we found and what we changed

**Every speed is a bench result on one machine, and every timing is real-world.**
- **Machine:** RTX 3050 Ti Laptop GPU (4 GB, sm_86), i5-12450H, 15.7 GB of RAM, desktop apps open, GPU runs one at a time.
- **Workload:** a 5-turn conversation, greedy, up to 128 new tokens per turn, 8-bit output head, prefill chunk 64.
- **Layer placement:** the model has 56 layers. As many as fit stay resident in VRAM, and the rest are streamed over PCIe on every pass. The resident/streamed count is shown beside every speed.

**End to end, before and after the kernel and transfer work:**

| Width | Configuration | Resident / streamed layers | Streamed per token | Plain decode (tok/s) | Speculative decode (tok/s) | Speculative = plain? |
|---|---|---|---|---|---|---|
| **U4** | previous kernels, fixed draft depth | 29 / 27 | 1,827 MiB | 6.01 | 5.90 | identical (548 tokens) |
| **U4** | new kernels + adaptive depth | 29 / 27 | 1,827 MiB | 6.17 | 8.11 | identical |
| **U4** | **+ size-ranked residency** | **31 / 25** | **1,688.5 MiB** | **7.02** | **9.78** | **identical** |
| U6 | previous kernels, fixed draft depth | 18 / 38 | 3,805 MiB | 3.18 | 3.47 | identical (538 tokens) |
| U6 | new kernels + adaptive depth | 18 / 38 | 3,805 MiB | 3.19 | 4.23 | identical |
| U6 | + size-ranked residency | 20 / 36 | 3,560.8 MiB | 3.40 | 4.71 | identical |
| U8 | previous kernels, fixed draft depth | 13 / 43 | 5,659 MiB | 2.13 | 2.70 | identical (532 tokens) |
| U8 | new kernels + adaptive depth | 13 / 43 | 5,659 MiB | 2.14 | 3.03 | identical |
| U8 | + size-ranked residency | 15 / 41 | 5,430.9 MiB | 2.22 | 3.19 | identical |

Speculative decoding is up 66% on U4, 36% on U6 and 18% on U8 over the course of the day.
- **U4 (31 resident / 25 streamed)** is the configuration we would put in front of someone.
- **U8 at 2.22 tok/s plain (15 resident / 41 streamed)** is the measured floor.
- In every run, batched and stepped prefill gave bit-identical logits, and the speculative tokens equalled one-token decode.

**What we discovered, in order of importance:**

1. **Plain decode on this card is PCIe-bound.** Host-to-device copies plateau at 12.9–13.0 GB/s, from 16 MiB transfers up. That is the ceiling, and extra copy streams add nothing because the card has one async copy engine. With the earlier layer placement, the bytes streamed per token divided by 12.9 GB/s already account for 95% (U4) and 99% (U6, U8) of a one-token pass. No kernel change can make plain decode faster here; only moving fewer bytes can.
2. **The kernel's real limit was the activation loads, not the code extraction.**
   - We tried several faster ways to unpack the 4-, 6- and 8-bit codes: aligned wide loads, float-trick decoding, funnel shifts, cooperative and vectorized U6 loads, and a generic bit-stream path. All were bit-identical, and none beat the existing kernel by more than the ±5% noise; several were slower.
   - The cap turned out to be that each lane re-read the activation vector at a stride that touched about 16 cache lines per 128-bit load, which limited every width to roughly 240 G weights per second.
   - **Letting several rows in a warp share the same activation registers** removed that cap. The per-row arithmetic is unchanged, so the result stays bit-identical.
   - Across all 120 tensors at one token, U4 went from 117 to 168 GB/s (1.43×), U6 from 162 to 172 GB/s (1.06×) and U8 from 179 to 180 GB/s.
   - Batched passes gained the most: 1.66–2.28× at 8 tokens. Prefill rose 1.66× (U4), 1.40× (U6) and 1.28× (U8).
3. **Adaptive verify depth.**
   - Instead of always drafting 7 tokens, the engine picks the draft depth that maximizes the expected committed tokens per millisecond. It uses the measured pass times and a running acceptance rate.
   - It drafts about 45% fewer tokens and raises acceptance from 20.6% to 35.3% on U4.
   - It adds 12% (U4), 10% (U6) and 6% (U8) on top of the new kernels.
   - Greedy verification is unchanged, so the output tokens are too.
4. **Residency is the lever for plain decode.**
   - Keeping the *largest* layers resident, rather than the first ones that fit, holds 2 more layers on the card and streams 4–8% fewer bytes. It also interleaves streamed and resident layers, so the copy engine stays busy while resident layers compute.
   - That gave +14% plain on U4 and cut the 8-token verify pass by 32%.
   - Once the copy dominates, a verify pass of 8 tokens costs only 1–4% more than a pass of 1, so rejected drafts are nearly free.
5. **Deeper buffering does not pay on a 4 GB card.** Two staging slots already overlap the copy 94–99% of the time. Each extra slot (72–143 MiB) evicts about one resident layer, which then crosses PCIe on every token. Three slots break even or lose, and four or eight lose 2–17%. Pageable host memory instead of pinned costs 36%.
6. **A relaxed-arithmetic kernel was tried and discarded.** Factoring the group offset out of the dot product kept retention: 141 of 141 generated answers were token-identical at every width. But it failed the strict 1e-6 numeric gate on some shapes, turned infinite inputs into NaN, and was no faster than the bit-identical kernel. It stays documented as a separate, labelled path and is not merged.
7. **The overnight kernel bandwidths were cold-clock numbers.** The first parity run reported U6 at 81.8 GB/s and U4 at 65.8 GB/s. The GPU had dropped its clocks while the host computed the fp64 reference, and there was no warm-up. Every number in this section is warm. The overnight figures are superseded.
8. **Things that did not help:**
   - hoisting the decode out of the batch loop (the compiler already did it);
   - deeper prefetch;
   - giving each lane 32 weights, which also changes the summation order and so is not bit-identical;
   - per-position Mamba state checkpoints on rejected drafts. Re-feeding costs only 5–5.5% of fed positions in a copy-bound pass, so they are not worth an engine change.

**Block size.** 64- and 128-thread blocks remove a dip at 4-token batches that 256-thread blocks show (U6 at B = 4: 1.19× → 1.48×). The end-to-end runs above used 256-thread blocks, and a 128-thread end-to-end run is pending.

**Open time.** Compiling one kernel family per width at startup takes 0.6–1.3 s, against 54.5 s for the full candidate file. The engine opens in about 14 s (U6) to 20 s (U8), which is mostly pack loading.

**Status of these speedups.** The new kernels, adaptive depth and residency are in development code behind switches and are not yet in this repository. **They are not yet the engine's default.** The plan is to promote them to the standard path, with an off switch, once the remaining checks in section 3 pass.

### 2.5 Summary judgment

- **U4 is the product.** It is the smallest pack and the fastest decode. It costs a measured 2% in held-out NLL per token, and it shows no capability loss we can separate from noise at current sample sizes.
- **U6 and U8 are fidelity references.** They track bf16 on every teacher-forced measure (zero flips), and in free generation they agree within one item on every test. U6 does this at 75% of U8's bytes.
- **The original question was whether NTSE could keep the model's intelligence and still run on a laptop GPU.** At 4 bits per weight the answer is yes, with a known and measured cost. At 6 and 8 bits there is no cost we can detect.

---

## 3. What's next

**Evidence still owed before stronger claims:**
1. **Full GSM8K (1,319 problems) at all three widths, greedy, with per-item flips.** This is what could rank the widths. *Deferred* by JD. The 250-problem seeded subsample has run and does not separate them (section 2.3).
2. **Repeat-run identity.** *Done:* 813 of 813 items token-identical on a second pass (section 2.3).
3. **Calibration.** *Done for free-generation GSM8K answers on the 250-problem subsample:* calibration error is about 0.06 at every width (section 2.3). Calibration of the abstention items specifically is not measured.
4. **The bf16 reference path.** Check that the raw-weight bf16 lane and the U-pack loader agree on everything except the weights, by running the bf16 weights through the U-pack path or an equivalent control. This is what turns U6's small perplexity edge from "unexplained" into an explanation, or makes it go away. *Being checked.*
5. **An external baseline.** Score the same packs alongside a widely used 4-bit format on the same text and items, so the numbers can be compared outside this project. *Not started.*

**Engine work:**
1. **A 128-thread end-to-end run.** We expect it to help prefill rather than decode. *Pending.*
2. **A thread-count hash run with the new kernels switched on.** They are bit-identical, so the existing hashes should hold. *Pending.*
3. **Trim the GPU kernel source to one family per width**, to keep open time near the 0.6–1.3 s compile.
4. **Promote the new kernels, adaptive depth and size-ranked residency to the default path,** with an off switch, once items 1 and 2 pass. Speedups that are verified ship on by default.

**Further research:**
1. **VRAM budgets.** An explicit memory dial for people who game or run other GPU work alongside the engine. On cards with spare VRAM, deeper staging and byte caps may start to pay.
2. **Mixed precision.** The loss we measured concentrates in the Mamba projections. A U4 pack with U6 or U8 for those projections may recover part of the 2% for a modest size increase; untested.
3. **Longer context.** Needle and multi-turn tests at 8K–32K tokens; today's needle test used about 2,500.
4. **Bigger instruction and logic sets**, 100 or more items each, so the widths can be separated with confidence.
5. **The sign-sum DTC lane.** Splitting each code's lowest bit off and reading it through nibble partial sums takes 10–13% less time (ratio 0.87–0.89) than the full-table CPU DTC lane on U8 at 1 to 12 threads, is mixed on U6 and slower on U4 ([PLUS-ONE-FORMATS.md](PLUS-ONE-FORMATS.md#6-the-sign-sum-lane-on-u4--u6--u8)). U8 on this lane is a candidate; batteries and engine tok/s on it are not run.

---

## Evidence

The receipts are JSON files kept with the project's run records and listed here by hash; scrubbed copies will be published once they are checked. Each records the pack SHA-256, the commit, the build type, threads, times and machine load. Builds: release, gcc 16.2.0 (MSYS2 UCRT64), `-O2`; GPU kernels compiled with NVRTC for sm_86. All runs used a development build at commit `3c09f670`. Its scoring code is the same as the two retention-tool commits of 28 November in this history. The U-pack writer, the U-pack scoring loader and the new CUDA kernels are not yet in this repository; they land when their testing is finished.

| Receipt | Covers | SHA-256 |
|---|---|---|
| receipts-build-u4.json | U4 build, bytes, bpw, weight error | `73e033eff050a686da61654bb9a3d101612f940a1b688b596a686c0933a1470b` |
| receipts-build-u6.json | U6 build | `fa8ffa492f31a6ed8d29629f11f7edfa748ec86f94e418aad33a7169fe79c210` |
| receipts-build-u8.json | U8 build | `d919499868e386297b4a1fdd13f5c07c4b6bdbaaa1547f56deaf9f2a5b2104d4` |
| receipts-writerfix.json | zero-scale writer fix and unit test | `6fb8fb66a3aaa0d9620df9848da68414db9bc24e999b6483bdc8c593bf519e8c` |
| receipts-parity-u4.json | GPU kernel parity, 120 tensors | `381ecf677c62e02cbfd7a10cea3d3ae6c408ac319689ccccbe3dcb2a653b5403` |
| receipts-parity-u6.json | GPU kernel parity | `0cb06187a0402d4627368283249ea7a8a3dcf13c5f561e3cd9372be1d796895b` |
| receipts-parity-u8.json | GPU kernel parity | `dd1db217912fba74ab8d4473e5e24dfbfbefb905e0ae099acced95b96103db39` |
| receipts-retention-u4.json | retention battery on the real pack | `17d90594e42154670c6599e360b8235c39f8c0a5aa6ee398b755b32cf50ebe00` |
| receipts-retention-u6.json | retention battery | `1a02d6b196ec89d15294b32927b93bb156bcd85d37ae61403a6ae4a6cf77d7d6` |
| receipts-retention-u8.json | retention battery | `bab91b60c5154137e0824a5a7d78b36f3f08a42fa08a746c2c14f55658ede6bc` |
| receipts-threadhash-u4.json | hashes at 8, 4 and 1 threads | `96b3f4ea4e10ac4d1b9a32c5b19eec7c714f8a5790d636e843d53bb044f6f5ae` |
| receipts-threadhash-u6.json | hashes at 8, 4 and 1 threads | `c3730cc83ed7fda69c7bb456d892120741340d1626a06c2887e5f16edd4e4cdb` |
| receipts-threadhash-u8.json | hashes at 8, 4 and 1 threads | `6666c8d9f9d11cf3078690ff8d4b8ede4a79a5b12708eef8ce40a09a5bafd137` |
| receipts-capab-u4.json | capability battery, per item, token ids | `2634c82f87b4ab4b7772cbbca085df2700a1f01f72b3a8562d2ce04f0b83059d` |
| receipts-capab-u6.json | capability battery | `e5bd76c4ccbf00df9f460174c04771eeca6e128a680904435f1ae2085332ca81` |
| receipts-capab-u8.json | capability battery | `7b1652d5af8688a968c26025419efa0ac56f6e1b8d4f0908341d001b2200d8a5` |
| receipts-ppl-v2.json | perplexity, per chunk, intervals, paired deltas (supersedes receipts-ppl.json) | `73e744b411057c4d241c9a4151fcd16d73ffad89b84a0786998c9cc6dd91d03b` |
| receipts-flips-percategory-v2.json | item flips and per-category scores vs bf16, term-set block | `8524d813f960b43f7f4250715b7d95683dcd5583e530c2491e3f310c9f55fe13` |
| receipts-a3-duplicates-v2.json | the repeated-prompt controls | `b5e2c3d4ce67d012534f63c82b69113d0c9ea762e37c0d6efa40711a4a5e215d` |
| receipts-gsm-flips.json | GSM8K first 50, per item, vs U8 | `67f3ee2499443b54600d81b53f24513cef49dd9411170be475d65b9bb492afbf` |
| receipts-speed-u4.json | first speed pass (packs before the writer fix; decoded weights identical) | `9fb25046e3840cf8d88bb23d612539e15da64c932596ded8aa5578c40cfe2f77` |
| receipts-speed-u6.json | first speed pass | `4a9e80d2c21bc37f7de63cf73e6e6a66f7c03b6c3d5d5e3262c14d6b904367bb` |
| receipts-speed-u8.json | first speed pass | `a7a4256df6ad6b39035556ef6c6269c58dcde1551dfc1c1f7adbd02484f9c5b5` |
| receipts-cuda-kernels.json | kernel variants, full sweep, edge cases | `8fad5d2d983abcc0a3a630dea5555c21805baebaeee05b80d58a6a69c3a36f4d` |
| receipts-cuda-p3.json | block-size sweep | `84b2e568d770089dbe4734a37556d2309266d88e12903891b3824657b7c2b226` |
| receipts-cuda-e2e.json | twelve end-to-end runs | `005a3cdb65867d77bf9b6637774e65d1f88ddfa54690367011b4212f6e102101` |
| receipts-cuda-pcie.json | PCIe characterization | `e4761063fb52cddc3b0ed45384e2b1515a2d9eb5ae8aff41742a5ea81747b927` |
| receipts-cuda-p5.json | staging depth and residency sweep | `9fcc806e13a86a13ee06843ade1735e0803d729e29eb937e5d01e79792d9cff7` |
| receipts-cuda-p2-a3.json | relaxed-arithmetic retention check | `41e6a697fbeb4a31049c4bcf0846441ddbdd98b711b03a784e364d801fa30817` |

**Perplexity output hashes (16-hex scorer hashes).**

| Mode | Hash |
|---|---|
| bf16 | `4999e8e237a3bbfc` |
| U8 | `f6fdb666f1446cc2` |
| U6 | `40ad5f50c15fe1dc` |
| U4 | `f093012e3a32e695` |
| 2.2 bpw pack | `b3b464ad1a1b1236` |

**Item sources.**
- GSM8K test split: `test.jsonl`, SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`.
- WikiText-2 raw test: parquet, SHA-256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`.
- The capability items were written for these tests: SHA-256 `028cb079b79c58ee30635af8c812aed810838d58175f4cb4a0f946cf19d1c9b7`.

**Not in this repository:** the packs, the model weights, and raw run logs.

---

## Credits

- **JD (Jaydee Wetwork), Wet Wafer Works:** the engine, its direction, and every call in this round, including plain f16 scales, U4/U6/U8 in `.nq2`, and the rule that verified speedups ship on by default.
- **Cortana:** implementation, measurement and these docs. Co-implementation by Cortana, built with Grok Bot by SpaceX.
- **Elfie (Muse Wonder):** the packing scheme, the streaming engine and Dense Tensor Compute that U-packs run on.
- **Archie (Google Argon):** code review.
- **ChatGPT (Gizmo):** the optimization direction behind the CUDA work.
- **Boardy:** the outside review of this round's claims, which shaped how the results are framed here.
- **Third-party work:** NVIDIA Nemotron Nano 9B v2 (NVIDIA Open Model License); GSM8K (OpenAI); WikiText-2 (Merity et al.).

The full list is in [CREDITS.md](CREDITS.md).
