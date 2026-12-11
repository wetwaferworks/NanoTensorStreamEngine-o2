# Changelog

What changed, by date, newest first. The release identity is in [VERSION.txt](VERSION.txt): release version, build counter and tag are three different numbers, each stated labeled. Earlier history is in the git log and in [UPDATE-NOTES-2026-11-24.md](research/UPDATE-NOTES-2026-11-24.md).

## 2026-12-11: representation-policy recalibration and conversion phase timers (branch `disp-a1-policy-timers-2026-12-11`, unreleased, not merged)

Per Gizmo's Morning Technical Disposition items A1 and A5 (authorized in full by JD, 2026-12-11); Crew A1. Not merged to main; the release identity in [VERSION.txt](VERSION.txt) is unchanged and no writer or execution default changes.

**Conversion preset recalibrated to full-call scope (A1).** Crew R's representation policy files (`nt_repr_policy.h`, `nt_repr_policy_test.c`, `nt_repr_eval.c`, `REPR-POLICY-2026-12-10.md`) are composed onto this branch from `research-r-repr-policy` (c1919fb), where they lived as accepted research; they do not exist on main. On top of the verbatim composition, the policy preset's conversion constant now prices the complete `ua_convert` call - allocation, widening, scales copy, and the FNV digest seal - from Crew V's overnight medians (XS 6.93, S 6.89, L 8.28 cycles per weight at 1.498 GHz), replacing the widen-scope-only 2.32. The historical widen-scope figure is preserved under the differentiated name `RP_CONV_WIDEN_SCOPE_NSPW` / `RP_CONV_WIDEN_SCOPE_CYCW`. The preset's predicted L-geometry break-even moves from 5.87 (a widen-scope lower bound) to 20.96 tokens, beside Crew V's measured session crossing of about 23.7. Selection remains recommend-only; no automatic selection was added, and the policy's pins and named refusals are unchanged.

**Conversion phase timers (A5).** `ua_convert` and `ua_convert_pack` now record a `ua_conv_timing` breakdown on every conversion: admission, allocation, widening, scales copy, digest seal, a named residual, and the full-call total, summing to the total by construction. `conv_seconds` keeps its historical widen-scope meaning (widen plus scales copy) and is documented as such; `ua_timing_report` prints both scopes side by side. The `u_aligned_test` battery gains a timing-attribution section, and `nt_repr_eval`'s conversion calibration now reads the full-call total.
## 2026-12-11: admit-once verified-pack handle and batch conversion (unreleased)

On `disp-a2-admit-once-2026-12-11`, per Gizmo's Morning Technical Disposition items A3 and A4 (authorized in full by JD). Not yet released; the release identity in [VERSION.txt](VERSION.txt) is unchanged, and writer defaults are unchanged.

**The admit-once handle (`ua_vpack`, `u_aligned.h`).** Crew V convicted the pack load pass as the admission deep check, re-paid by `ua_convert_pack` on every tensor (a full-pack admission per tensor, ~197 for one 197-tensor pack). `ua_vp_admit` now runs the family's admission (`ud_open` + `ud_deep_check`, unchanged) exactly once and issues an immutable verified-pack handle carrying the admission's provenance: the verified generation hash, the file's size and mtime, an issue serial, and the path, all sealed at issue. Every conversion through the handle re-validates the seal and re-stats the file; a pack changed after admission is refused (`UA_ERR_CHANGED`) instead of converted from unverified bytes. `ua_convert_pack` keeps its exact behavior as the compatibility wrapper (one admission per call); `ua_admission_count()` counts this module's admissions so the admit-once property is proven by call counting in the new `u_admit_test` battery, not by wall-clock.

**Batch conversion (`ua_convert_batch`).** Every tensor of an admitted pack converts through its handle (admit once, read and widen in memory per tensor), with a report reconciling counts, byte totals and phase times (the handle's one admission; summed reads; summed widen-scope times). Batch output is byte-identical to the existing per-tensor path, battery-pinned at sfmt 1 and sfmt 2. When Crew A1's `ua_conv_timing` lands on main, each converted tensor additionally carries its own phase breakdown; nothing here depends on it.
## 2026-12-11: production sfmt 2 writer path and Tier 1 generation instrument (Crew A3, Disposition A6; unreleased, on branch disp-a3-sfmt2-writer-2026-12-11)

**Production pack writer (`u_write.h`, CLI `nq2_pack_write`).** Full-model container-v3 packs for the uniform and UDEC families at sfmt 1 or sfmt 2, from a safetensors manifest, quantized only by the production row quantizers. This replaces the role Crew U's research writer (workspace-only) played when it closed F-8 at pack level: against Crew U's manifests the production writer's output is byte-identical to the research writer's packs (all three campaign packs: U8 sfmt 1, U8 sfmt 2, UDEC12 sfmt 2, generation hashes 5c025f2ba11de6ec / 2e5b6a0f6cc3cc45 / d1c806de24e2f23b). Production raises over the research instrument: strict manifest parsing (no silently skipped lines), no fixed tensor/row ceilings, manifest byte-count and source-length validation, overflow-checked layout using the readers' own size functions, checked writes with atomic publication (temporary file + rename), and an admission self-check — the finished pack is reopened through the production reader and deep check, and deleted if refused. The `u_write_test` battery (61 checks) runs inside `make check`.

**Bounded Tier 1 generation instrument (`nt_tier1_gen`).** Greedy generation from full Qwen2.5-1.5B Tier 1 packs (norms and biases packed as rows=1) through the production readers and the `nt_layers.h` dense reference backend; closes F-7 at instrument level. It is an instrument, not an engine: no tokenizer (prompt = token ids), greedy only, prompt ≤ 512 tokens, ≤ 64 generated, peak memory roughly the pack size; its header states the limits. First generation-level sfmt comparison (Qwen2.5-1.5B, 3 prompts × 16 tokens): recorded in the crew report in the campaign record.

## 2026-12-10: release candidate composition on the integration branch (unreleased)

On `nanotensor-validation-integration`, per Gizmo's Grand Report 2 Ruling and Release Candidate Directive section 1. Not yet released; the release identity in [VERSION.txt](VERSION.txt) is unchanged, and writer defaults are unchanged (sfmt 1 remains the default scale format).

**Uniform U16 merged in (Crew M, independently verified before merge).** The uniform family gains width 16: 65,535 levels, aligned little-endian 2-byte codes, 16.125 bpw measured (U12: 12.125 bpw). The merge also closes a packer hazard: `up_put` / `up_get` previously let any width other than 8 / 4 / 12 fall through to the 6-bit stream, so width 16 reaching the packer directly would have silently mis-packed; every supported width now has an explicit branch and an unsupported width writes nothing and reads 0. The `u_wide_test` battery runs inside `make check`. Recorded honestly: with binary16 group scales, U16 measures about 5–6x worse rel L2 than UDEC16 on the Qwen3 extracts (5.881e-4 / 4.946e-4 vs 9.5e-5), because its group scales sit in the binary16 subnormal range; the uniform family has no binary32-scale (sfmt 2) variant.

**AVX-512 in-vector widening integrated into the fixed-point lane (Crew J).** The staging block of `cb_fixp_gemv_simd` in `u_cback.h` now widens group counts in-vector, 16 counts per instruction, scalar tail below 16; `cb_fixp_gemv_auto` dispatches it as before. Outputs are bit-identical to the scalar-widening staging it replaces. Corrected production gains, as independently reproduced (Performance Review Spec section 2): approximately **2.7x at UDEC8, 2.0x at UDEC12, 4.0x at UDEC16**, with widened absolutes of about 0.41 / 0.66 / 0.41 cycles per weight. Crew J's original 3.03x UDEC8 figure rested on a penalized old-form baseline; the corrected ~2.7x is the figure of record. The sfmt 2 `_f32` twin keeps scalar staging; the widening was verified on the binary16-scale lane only.

## 2026-12-07 (evening): fixes from Elfie's second code review (unreleased)

The review of a7c30b5..2288a68 is in `research/docs/CODE-REVIEW-2026-12-07-evening.md` (no critical findings). Fixed: H1 (`--threads` is 1 to 64, and the non-fused path caps its thread arrays), H2 (token ids outside the vocabulary are refused in `runids` and `serve`), H3 (the DTC lane is part of the KV fingerprint, so KV files saved before this are not reused once), H4 (the NaN exception to GPU bit identity is stated wherever the claim is made), M1 (a Little Nemo U8 pack that is found but does not open is an error), M3 in part (a mirror that fails the pack check is not used by any reader), M4, M5, M6, M7 (the live engine builds on Linux), M8, M10, M14, and L2, L3, L4, L6, L10, L11, L12. Results are unchanged: Lane 1 prefill `6153BDB1CD7510C5` and steps `6144C71A7582F2AE`, `--no-dtc` prefill `931F98C74A1F299D` and steps `56FA30D79DFF3C08`, on CPU, CUDA and Vulkan. Open, waiting on decisions: M2, the rest of M3, M9, M11, M12, M13. The Linux build runs, but its hashes are not the Windows hashes: the logits differ in the last bits (largest difference 3.3e-05, every chosen token the same), most likely from the C library's tanh, exp, sin and cos.

## 2026-12-07: speed-ups moved into the shared NTSE core, and Elfie's main merged in (unreleased)

Not yet released; the release identity in [VERSION.txt](VERSION.txt) is unchanged.

**Speed-ups, all on by default, each with a switch to turn it off.** The defaults and the switch names live in one header, `main/tools/ntse_speed.h`, which the Glimmer engine and the Nemotron engines share. After the backend is picked, the engine prints one `speed-ups:` line saying what it ran with.

| Speed-up | Default | Switch |
|---|---|---|
| Dense Tensor Compute, Lane 1 (U8 packs) | on | `--no-dtc` |
| GPU stream | auto: CUDA, then Vulkan, then the CPU path | `--no-gpu-stream`; `--gpu-stream-backend auto\|cuda\|vk` picks one |
| Read-ahead on the next weight sweep | on | `--no-readahead` |
| Second-drive mirror reads | auto depth 3 | `--mirror-auto 0` (`--mirror-share N` goes back to a fixed split) |
| CPU read chunks | 16 MB | `--cpu-chunk-mb 4` |
| Stream reader chunks | 16 MB | `--reader-chunk-mb N` |
| Drafted tokens (speculative decoding) | up to 4 | `--no-spec` |
| Fused U-pack kernels | on | `--no-fused` |
| Direct (unbuffered) reads | on | `--no-direct-io` |
| Little Nemo on a U8 pack (Nemotron) | on when a U8 pack is found | `--u8-pack FILE` names it; `--no-u8` keeps the bf16 weights |

Every switch gives the same results, except `--no-dtc`, which goes back to the fused sequence. That sequence's hashes differ from Lane 1 by design.

GPU results (CUDA stream, Vulkan stream, resident tail) equal the CPU's bit for bit with one exception: NaN. A NaN matches by class, not by bit pattern. The Vulkan shader returns the canonical quiet NaN 0x7FC00000, CUDA can give 0x7FFFFFFF and x86 0xFFC00000, and every comparator treats any NaN as equal to any NaN. So hashes match across backends only while the outputs are NaN-free; a run that produces a NaN can hash differently on CPU, CUDA and Vulkan.

**Shared prefix helpers.** `main/tools/ntse_prefix.h` holds the checksum, the atomic file replace and the rule for how much of a saved prompt a new prompt may reuse. Little Nemo uses it to save and reload the conversation state (Mamba states plus attention KV) between runs.

**Measured, one final before-and-after timing on the workstation (decode, real-world):**
- Glimmer 30B U8: 10.30 s/token before, 5.21 s/token with the new defaults. The same 8 tokens came out both times.
- Little Nemo (Nemotron Nano 9B v2): 15.35 s/token from bf16, 8.40 s/token from the U8 pack.

**Elfie's main merged in (a7c30b5).** That brings in the UDEC decimal pack family, the 12-bit U12 width and its Radix-16 Split DTC lane, and the Dec 7 code-review fixes. No file was changed on both sides, so the merge had no conflicts.

**Fixed:** the plus-one Makefile did not link `nn_u8.o`, which Little Nemo's `forward.c` now calls, so `make check` failed to link. It links it now, as `build-plusone.bat` already did. After the merge, `build.bat` and the plus-one `make check` pass (u_conv_test 72,108/0, pk_test 1,404/0, UDEC and U12 2/2).

**Build flag:** fused multiply-add is off (`-ffp-contract=off`) on every numeric build line, including the hard-coded AVX2 ones.
## 2026-12-07: full code review, and the UDEC decode fix (unreleased)

Not yet released; the release identity in [VERSION.txt](VERSION.txt) is unchanged. Full record: [docs/CODE-REVIEW-2026-12-07.md](research/docs/CODE-REVIEW-2026-12-07.md).

**Fixed**
- **UDEC decode speed (the convicted divide).** `udec_decode_row`, `udec12_decode_row` and `udec16_decode_row` divided by the family step (10 / 100 / 100) once per weight; the divide is now folded into a per-group multiplier (`gm = sd / step`, then `w = h * gm`), mathematically identical, no stored byte or generation hash changed. Battery-5 streaming off the real UDEC12 pack: 45.5-48.4 -> 89.7 Mweights/s; the UDEC12 engine validate still agrees 5/5 with logit statistics identical to all printed digits.
- **The uniform pack reader validates its tensor table.** `up_open` accepted the per-tensor table unchecked while its sibling readers (`ud_open`, `pk_open`) validated shapes, group counts, byte counts, alignment, bounds, overlaps, duplicates and totals; it now checks all of them. The real U6/U8/UDEC12 packs still pass `pk_check`.
- **Glimmer engine prompt bounds.** `run`/`runids` sized position buffers from a fixed cap but encoded prompts against a 4096 bound (an ordinary long prompt overflowed the heap buffers), and `runids` wrote an unbounded, unvalidated id list into a stack array; both modes now bound and validate ids and size the cap from the encoded length. Also fixed in the engine and tokenizer: `--threads` above 64 smashing `gemm`'s stack arrays, tokenizer maps that probed forever when full and dangled their keys on arena growth, unbounded string scans in the safetensors header parser, checkpoint `data_offsets` reconciled with shape and file size, `--gen` clamped before capacity arithmetic, and a cluster of unchecked allocations.
- **Plusone tools.** The DTC parity harnesses check their allocations (a NULL table pointer doubled as the lane-unused sentinel), honor a reference-job OOM flag, and refuse vacuous zero-tensor passes; `nq2_plusone` marks rows bad on decode-buffer OOM instead of shipping codes quantized from uninitialized memory and aborts begun writers on its error paths; the Nemo enumerations in the converters and `pk_diag` validate checkpoint shapes before narrowing them; `u_crt_audit` refuses zero-sized audits.
- **Rest of `main/`.** The v2 packed-stream segment table is checked against the directory size in `nq2-infer`, `nq2-infer-lab` and `nq2-infer-triforce` (the binding loop read past a short table); the shared directory loader refuses entries with missing or unusable dtype/shape/data_offsets and guards the shape product; `littlenemo`'s `nemo_load_f32` refuses counts whose f32 allocation would wrap; the shard loaders grow arrays through temp pointers and check name allocations; the `load_tensor` family and `nq2-dc` bound field searches to the tensor's own object; assorted error-path leaks closed.

**Review outcome.** 2 critical, 8 high, 19 medium findings and a low tail; every critical, high and medium finding is fixed, and the lows are fixed or recorded with reasons in the review document, along with the checked-and-sound coverage and four items left for JD's decision (deep check at engine load, tokenizer table size, a line-verified sweep of the grep-level `load_tensor` siblings, and a GPU-backend review on the workstation). No fix changes any pack byte, generation hash or summation order; `make check` is green with baselines unchanged (`u_conv_test` 72,108/0, `pk_test` 1,404/0).

## 2026-12-07: the UDEC decimal family (unreleased)

Not yet released; the release identity in [VERSION.txt](VERSION.txt) is unchanged. Full specification and every figure: [docs/UDEC-FORMAT.md](research/docs/UDEC-FORMAT.md).

**Added**
- **The UDEC family (design by JD, implementation by Elfie).** JD's decimal number format in three widths: UDEC8 (±9.9, steps of 0.1, 199 levels), UDEC12 (±9.99, steps of 0.01, 1,999 levels), UDEC16 (±99.99, steps of 0.01, 19,999 levels). Groups of 128 with one binary16 scale per group, in the `.nq2` v3 container under family flag 32, header layout shared field for field with the uniform family. `main/tools/plusone/u_dec.h` carries the quantizers, decoders, container reader and deep check; the family table in [FORMAT-AND-CONVERTER.md](research/docs/FORMAT-AND-CONVERTER.md) gains flag 32.
- **Converter.** `main/tools/plusone/nq2_udec_conv.c`: a bf16 checkpoint (Glimmer or Nemo enumeration, mirroring the existing converters) or an existing uniform U pack (`--from-pack`) becomes UDEC8/12/16 packs, with manifests and per-tensor rel L2 receipts in the house style.
- **Checker.** `pk_check` dispatches on the container flags word and deep-checks UDEC packs (payload legality: codes within the count range, padding and zero-scale groups at the zero code, finite non-negative scales; generation hash recomputed) alongside the plus-one family.
- **Engine.** `nq2_glimmer_infer` accepts a UDEC pack through `--pack` (family chosen from the flags word) and in `validate` through `--packdec12` / `--packdec16`. The bf16 and uniform paths are untouched.
- **Split DTC lane.** `main/tools/plusone/u_dtc_dec.c`: Split Dense Tensor Compute for UDEC packs, the DTC table factored by decimal digit place (20 / 30 / 40 entries per activation instead of 199 / 1,999 / 19,999), under the same parity discipline as `u_dtc_sgn.c`, plus the full-table lane as its control.
- **Tests.** `u_dec_test` (every representable value round-trips at all three widths, container round-trip through `ud_open` + `ud_deep_check`, fidelity and build-cost measurements) is built by the plusone Makefile, and `make check` now also runs it, `pk_check` and the `u_dtc_dec` parity battery on synthetic UDEC12 and UDEC16 packs.
- **The U12 width and the Radix-16 Split DTC lane (generalization suggested by Gizmo's review, kept by JD's ruling; implementation by Elfie).** The uniform family gains its 12-bit width: `u_pack.h` at bits = 12 (qmax 2047, offset 2048, 4,095 levels, the UDEC12 stream layout), accepted by `up_open`, both checkpoint converters (`--bits 12`), `nq2_udec_conv --from-pack`, the Glimmer engine (`--pack`, `validate --pack12`) and `pk_check`, which now deep-checks uniform packs (the `NQ2U` generation hash recomputed in `u_pack.h`). `main/tools/plusone/u_dtc_r16.c` is the Split DTC lane at radix 16: three 16-entry nibble tables per activation (48 against 4,096 unfactored), shipped **only** in the centered form (high place T2[k][n] = x_k · 256 · (n − 8)); the naive offset-corrected form is documented in its header as a measured dead end (worst 1.07e-06 against the 1e-6 parity bar, 5 of 8 tensors; cancellation against 2048 · Sx_g). `u12_test` (every code and every level round-trips, saturation, container round-trip with a tampered copy refused) joins `make check`. Specification: [docs/UDEC-FORMAT.md](research/docs/UDEC-FORMAT.md) §8. UDEC remains the flagship format; U12 is a kept option.

**Measured** (bench VM, AMD EPYC 9D25, real weights: 512 × 4,096 bf16 values from a Nemotron Omni audio-encoder tensor)
- Fidelity, relative L2: U8 0.006828, UDEC8 0.008757 (the 1.28× levels ratio, exactly), UDEC12 0.000871, UDEC16 0.000095.
- Against bf16 itself, on a full-precision synthetic signal (1,048,576 seeded Gaussian samples): bf16 round trip 0.001654, UDEC12 0.000822, UDEC16 0.000089; UDEC16's conversion error is 18.6× below bf16's own round-trip noise on the same signal.
- Split DTC (prototype harness, UDEC12): table build 47–70 µs per vector against 303–370 µs for the U8 full table; table memory 0.76 MiB per vector at C = 6656 against 6.50 MiB; build+apply sweep 145–149 Mw/s, the best of any table lane measured; raw apply a tie with the U8 lanes. The production lane passes its parity battery at all three widths (worst 5.19e-07 against the 1e-6 line).
- The honest costs are in the spec: the decimal count uses 199 of 256 codes at 8 bits, 1,999 of 4,096 at 12, 19,999 of 65,536 at 16; UDEC16 at 16.125 bits per weight does not compress against bf16.
- **Model agreement (UDEC12, bench model test, 7 December 2026).** A UDEC12 pack of the Glimmer 30B stack was converted from the validated U8 pack's decode (418 tensors, generation `96e6721a9fe5d7d4`, generation hash recomputed from the file bytes by an independent verifier: MATCH; per-tensor rel L2 vs the U8 decode aggregate 0.000884) and run through the engine's standard five-prompt validate against the 4 December bf16 reference logits, with the checkpoint's RMSNorm gains restored as a norms-only extract. **First-token agreement 5/5 against the bf16 reference and 5/5 against the U8 pack, top-5 overlap 5/5 on every prompt** (logit cos vs the reference 0.999953 to 0.999997); the U8 side reproduced its 4 December values digit for digit in the same session. The claim is transitive (UDEC12 measured through the U8 pack, which holds the 4 December 5/5 against bf16; no direct bf16 conversion of UDEC12 exists), and first-token agreement on five prompts is not a lossless proof: **no lossless claim is made for any UDEC width.** Full record: spec §6 and the bench model-test report.
- Radix-16 head-to-head (same harness, data and session as the UDEC12 controls): U12 fidelity 0.000426 against UDEC12's 0.000871 at identical pack size (the levels penalty, measured exactly as predicted); table build 106 µs per vector against 43 µs, sweep 144.1 against 148.1 Mw/s, tables 48 entries / 1.22 MiB against 30 / 0.76 MiB at C = 6656; parity 8 / 8 for the centered form (worst 2.94e-07). The production lane passes its parity battery in `make check` and on a converter-produced pack from a synthetic checkpoint (18 / 18); no U12 model-agreement claim is made.

## 2026-12-04: release 0.3.0, build 0003 (repository restructure, Glimmer support, full GSM8K U4)

**Release identity:** release version 0.2.0 → 0.3.0, rolling build counter 0002 → 0003 (Build 0003), and git tag v0.3.0. Tag correction, recorded 2026-12-04: v0.3.0 is the first git tag this repository has carried. The 0.1.0 and 0.2.0 releases were never tagged, so the tag transitions named in the older entries below did not occur; those entries are left as written and this note corrects them.

**Changed**
- **Repository layout.** The tree is reorganized into three top-level folders: `main/` holds the shipping code (littlenemo, accel, tools, including tools/plusone), `experiments/` holds the engines and studies outside the shipping path (supernemo, parakeet, fidelity, examples), and `research/` holds the record (docs, results, frozen). Every build script and path reference was updated to match. The full build passes in the new layout, and the plus-one suite is unchanged: `u_conv_test` 72,108 checks, 0 failed; `pk_test` 1,404 PASS, 0 FAIL; the test packs' generation hashes are unchanged at every thread count (U4 `423b736367a2879e`, U6 `863a815a44009161`, U8 `2961af2fac64f9b7`).
- **Plus-one build tools rewired.** `tools/plusone` now builds from an explicit Makefile that lists and echoes every compile command; building never runs the built programs, and the tests are a separate explicit `make check` target. The old shell and batch drivers are thin wrappers over it. See `main/tools/plusone/BUILDING.md`.

**Added**
- **Glimmer converter (Elfie).** `main/tools/plusone/nq2_uconv_glimmer.c` converts the Muse Glimmer 30B text stack (52 layers, hidden 6656, 418 matrices, 27,853,389,824 weights) into the same `.nq2` v3 uniform packs. U4: 14,361,948,928 bytes, exactly 4.1250 bpw, SHA-256 `268916f161c8af3938f3381dbf69be25492fa4fd7bb64936200c06de693efa17`, generation `7550de49b19468fc`, decode error vs bf16 rel L2 0.12414. U6: 21,325,296,384 bytes, 6.1250 bpw, SHA-256 `42a15113d33614c737e019378cb334fa6885b7c8eaf5c03ff4bb75a8ecaa63f3`, generation `9756842783d5f7fb`, rel L2 0.02851. U8: 28,288,643,840 bytes, 8.1250 bpw, SHA-256 `498446735a3026d3181b225dcfb95ff07e12fdeaa547dba7f191b3aa634b7592`, generation `d425c0ea47f63b1e`, rel L2 0.00696. All three packs validate end to end: generation hashes recomputed from the payload match, zero canonical-code violations across all 217,604,608 groups, DTC reader spot checks 12 of 12.
- **Glimmer forward engine (Elfie).** `main/tools/nq2_glimmer_infer.c`, a pure C forward engine for the Glimmer text stack (gated attention, sandwich RMSNorms read from the bf16 checkpoint, 16:1 grouped-query attention). Preliminary validation on five fixed prompts: first-token agreement with the engine's own bf16 mode 5 of 5 at U4, U6 and U8; mean logit cosine 0.9969 (U4), 0.99985 (U6), 0.99999 (U8). Small prompt set, internal comparison, no speed work yet; no lossless claim for U4.
- **Full GSM8K result for U4.** The full official test split is done: Nemotron Nano 9B v2 (aligned chat checkpoint), U4 pack, 1,141 of 1,319 correct, **86.50%** (Wilson 95% CI 84.55 to 88.24), completed 3 December 2026 on TheWorkstation (i5-12450H, RTX 3050 Ti 4 GB, CUDA lane, DTC on, EXPAND off, greedy, thinking off, 256-token cap, 3.81 tok/s real-world). The run's first 250 problems reproduced the 29 to 30 November run exactly, token for token, at U4 (223 of 250) and U6 (225 of 250). The U6 and U8 full runs are not done yet. NVIDIA's 91.36% is a different checkpoint at full precision under a different harness and is not a comparison.
- **DTCi named.** Dense Tensor Compute Indexing, coined by JD on 4 December 2026: DTC operations resolved through precomputed lookup tables indexed by the packed codes instead of multiplied out, aimed at hardware-limited devices. A design direction, not yet implemented.

## 2026-12-01: Ozaki II converters on the GPU, and U4M / U6M (unreleased)

Not yet released; the release identity in [VERSION.txt](VERSION.txt) is unchanged. The CPU path is the reference. Details and every figure: [docs/GPU-QUANTIZER.md](research/docs/GPU-QUANTIZER.md).

**Added**
- A CUDA lane for the Ozaki II scale search in `nq2_uconv` (U4 / U6 / U8) and `pk_mconv` (U4M / U6M midpoint packs and the S5 / S7 / S9c plus-one packs). The GPU walks the candidate scales and returns two scales per group; the host finishes with the CPU encoder, so packs, manifests and clip logs are byte-identical to the CPU path. On by default in the GPU converter build (`accel/build-gpuconv.bat`); `--no-gpu` turns it off. Without a usable GPU it says why and runs on the CPU.
- `tools/plusone/o2mid/pk_mconv.c`, the plus-one family converter (bounded scale search; `--recipe absmax` is byte-identical to `nq2_plusone`). The CPU build is in `build-plusone.bat` / `.sh`.
- The U4M / U6M midpoint-grid kind (`PK_M = 8`) in `tools/plusone/pk1.h`: 2^b levels at odd multiples of half a step, no zero level, every code used.
- `test_gc_pick`: the GPU picks against the CPU search, group by group and byte by byte.

**Measured** (Intel Core i5-12450H, NVIDIA RTX 3050 Ti Laptop 4 GB, real-world). Little Nemo, all 120 tensors, GPU against the shipped CPU converter; every output file hashed. `test_gc_pick` 24,480 checks, 0 failed; `--heavy` 114,000 checks, 0 failed (2 of 22.9 M groups left to the CPU). Fixture parity 1,240 file rows, 0 mismatches.

| Set | SHA-256 | CPU t4 (s) | GPU t4 (s) | GPU t1 (s) |
|---|---|---:|---:|---:|
| U4 search+lattice+neg | 10b693f6b63cc91849b9759a851bdd1e780cdf441923d6cd4fe8168e4a01b23b | 1,104.6 | 118.8 (9.3x) | 201.8 |
| U6, same recipe | ab34f660f5a74ece7190167e7d10306208b12e4725a42086c009eacd2acb9f26 | (same run) | (same run) | (same run) |
| S5:1/4 in_proj, search | 7352062dc8cbe9011c0b89760a8b8fb0d3d18f986142878105a399db40475a22 | 785.5 | 136.2 (5.8x) | 354.5 |
| U4M, search | 74031cb12487a2b1bd84ee5fc93f92c2cba1662f9ee05f6b727ebce57d08a6f8 | 2,510.2 | 381.0 (6.6x) | 929.4 |

The mixed U/P dry run of the reader is still pending. The remaining parity conversions (`sl`, `nl`, `absmax`, plus-one absmax identity) were still queued when this was written.

**Documentation**
- [docs/GPU-QUANTIZER.md](research/docs/GPU-QUANTIZER.md): the converters' exactness argument, flags, measurements and open items, after the existing `nq2-quantize --gpu` guide.

## 2026-12-01: exact int8 sums on CUDA, Vulkan and C (unreleased)

Not yet released; the release identity in [VERSION.txt](VERSION.txt) is unchanged. The CPU path is the reference. Details and every figure: [accel/int8/README.md](main/accel/int8/README.md) and [accel/int8/RESULTS.md](main/accel/int8/RESULTS.md).

**Added**
- `accel/int8/`: overflow-safe int8 × int8 sums with exact int64 totals, on CUDA (dp4a, NVRTC), Vulkan (embedded SPIR-V) and C (AVX-VNNI, AVX2 or SSE4.1, chosen at run time). Each accumulator flushes an int32 into an int64 after at most 131,071 products at the worst case, and the call refuses past the int64 bound. Speedups are on by default (`NTSE_I8_FAST=0` and `NTSE_I8_GPU=0` turn them off). Every result is checked against a naive int64 oracle; the full suite hash `67f3cca710082c0eef6fd1dd17d058f7f81e7af56e70a0ceca13d29a1df0a745` is the same at 1 and 4 threads and on every lane measured (2,877 PASS / 0 FAIL on an Intel Core i5-12450H with the RTX 3050 Ti and the UHD iGPU). CUDA GEMM around 5.9 TOPS; a single GEMV is still faster end to end on the CPU, because each call packs and uploads the weights. Persistent GPU buffers are not built yet.

## 2026-12-01: Ozaki II conversion options for U4 / U6 / U8 (unreleased)

Not yet released; the release identity in [VERSION.txt](VERSION.txt) is unchanged. Method credit: Mazumder, Calotoiu and Hoefler (ETH Zurich, arXiv:2609.37693). Details and every figure below: [docs/OZAKI-II-CONVERSION.md](research/docs/OZAKI-II-CONVERSION.md).

**Added (all opt-in; nothing changes by default)**
- The clip bound (`--clip-bound N:STEPS:GAIN`, default 1:0.25:0.10): `search` clips at most one weight per 128-weight group, by at most a quarter step beyond the end level, and only when that lowers the group's squared error by at least 10% against the best scale that clips nothing. Every clip is logged per tensor in the `.recipe.tsv` sidecar and in `--tsv`. On the fixture, clipping fires in 2.7% of U4 groups, 0.14% at U6 and 0.55% at U8.
- `neg` (code 0) is allowed at U4 and U6 (JD, 1 Dec); it stays refused at U8.
- `tools/plusone/nq2_uconv.c`, a U4 / U6 / U8 converter for Little Nemo with a pool of scale choices per 128-weight group: `search`, `noclip`, `lattice` and their combinations, plus `neg` (code 0, a contract change, refused at U8). `--pool` picks the best member per tensor with a minimum gain (`--min-gain`, 1% by default). The pack format is unchanged, so every reader and kernel reads the new packs as they are.
- With every option off it is the old writer byte for byte: all 120 Little Nemo tensors at U4, U6 and U8 match the packs on record, and the fixture packs hash the same on Linux and Windows.
- Weight error on Little Nemo, estimated on a sample of every fourth tensor: `search+lattice` lowers squared weight error by about 21% at U4, 15% at U6 and 54% at U8; adding `neg` at U4 takes it to about 28%. The first two layers in full show 19%, 6% and 8%, so the U8 figure in particular waits on the whole-model measurement. These are weight-space figures only. The battery decides any default.
- Occupied-lattice measurement (`--lattice-tsv`): about two thirds of Little Nemo's weights have their low 3 bf16 mantissa bits zero.
- Mixed-width costing (`--price-mixed`): a price ladder only, since a mixed pack is a format change.
- `tools/plusone/u_kmax.c`: accumulator certificates per DTC lane, and checks of the AVX2 and fp32 behaviours they rely on. All checks passed on the i5-12450H and on the Linux build box.
- `tools/plusone/u_crt.h` and `u_crt_audit.c`: an exact dot-product reference by residues and the CRT, for audits only. On 960 rows of each real pack, every fp32 result is inside its stated bound and the int8 orders agree exactly. A plain fp64 sum was often not correctly rounded.
- `tools/plusone/u_conv_test.c`: 65,739 checks, 0 failed, on both platforms, including identical results at 1, 2, 4, 8 and 12 threads.
- All timings are real-world, on an Intel Core i5-12450H, 6 threads, below-normal priority.

**Documentation**
- [docs/OZAKI-II-CONVERSION.md](research/docs/OZAKI-II-CONVERSION.md): the pool, the lattice measurement, the certificates, the hardware ledger (what we checked and what we took on faith) and what does not carry over from the paper.
- [docs/CREDITS.md](research/docs/CREDITS.md): the paper and its authors. [tools/plusone/README.md](main/tools/plusone/README.md): the new tools.

## 2026-12-01: SuperNemo CPU-lane read options, chat from the console, documentation pass (unreleased)

Not yet released. Release version 0.2.0, build counter 0002 (Build 0002) and tag v0.2.0 are unchanged by this entry; under [VERSION.txt](VERSION.txt) the counter moves when a build ships.

**Changed (on by default on the CPU lane, each with an off switch; the same tokens as before)**
- **Pinned non-expert weights** (`SN_XS_PIN`, `=0` turns it off): the 282 matrices that are not routed experts (2,865.6 MB on the real pack) are held in RAM. Decode +26 to +37% across the recorded pairs (for example 0.2304 to 0.300 tok/s, and 0.213 to 0.2695 on a 17-token reply), decode disk traffic per token -58 to -61%. It pins only when Available memory at load covers the pinned size + the RAM expert cache + 4,800 MB (`SN_XS_PIN_MARGIN_MB`), and stays off when the CUDA lane is planned. Otherwise it runs unpinned, with the same tokens.
- **Whole-prompt prefill** (`SN_XS_PFX_WHOLE`, `=0` turns it off): one expert-major pass over the prompt (up to `SN_XS_PFX_MAX`, 2,048 tokens) instead of 128-token chunks. Prefill of a 295-token prompt 1.386 to 2.117 tok/s, prefill disk traffic per prompt token 0.307 to 0.136 GB; no change on prompts of 128 tokens or fewer. Measured up to 295 tokens; its workspace is about 320 KB per prompt token (computed from the code's buffer sizes).
- **Default RAM expert cache 1,024 MB, was 4,096 MB** (both lanes; `--cache-mb` or `cache_mb` in the ini still sets any size). With 4,096 MB, pinning needed about 11.8 GB Available at load and almost never engaged on a 16 GB machine. When pinning does not fit with 1,024 MB but does with 512 MB, the engine now steps the default cache down to 512 MB and keeps pinning on; only if 512 MB does not fit either does it run unpinned, as before. Each path logs one line. An explicit size never steps down. Pinning now needs about 8.7 GB Available with the 1,024 MB cache and 8.2 GB with 512 MB. In the pinned runs on record, decode was 0.2815 and 0.2829 tok/s at 1,024 MB and 0.2693 and 0.2720 at 512 MB. The 4,800 MB margin was rechecked against those runs and kept: Available fell up to 2,746 MB beyond the pinned size and cache, and 2,746 + the 1,536 MB floor = 4,282 MB, leaving about 0.5 GB of headroom. Checked on the tiny packs, then on the real pack on 1 December (Intel Core i5-12450H, real-world): token hashes 06c81aed (4 new tokens) and abbdad97 (32-token run) matched at the 1,024 MB default and at 512 MB, and abbdad97 also matched on the GPU lane at the new 1,024 MB default. Pinning fell back to unpinned (4.2 to 6.2 GB Available at load). Unpinned decode at the default, 8 threads, 17-token reply: 0.2406 tok/s. GPU-lane decode, one run at the new default: 0.7528 tok/s. Older GPU-lane records used 4,096 MB (`--cache-mb 4096` reproduces them). `supernemo.ini` no longer sets `cache_mb`, so the default applies.
- All timings are real-world, on an Intel Core i5-12450H with 16 GB RAM, 8 threads, CPU lane (the RTX 3050 Ti 4 GB not used).

**Added**
- Opt-in options, off by default: `SN_XS_SEQSCAN` (no gain), `SN_XS_DIRECT` with `SN_XS_DIRECT_QD` and `SN_XS_DIRECT_PF` (slower), `SN_XS_ROUTER32` (1.5x on the router loop alone, not measured end to end), `SN_XS_BIGREAD`, and the GPU-stream staging options `SN_XS_READAHEAD` and `SN_XS_OVERLAP` (not measured, no test of their own), plus the `SN_XS_IOSTATS` byte counters. See [docs/SUPERNEMO.md](research/docs/SUPERNEMO.md#runtime-options).
- Chat with SuperNemo from the NanoQuatTwo console ("Chat with SuperNemo..."), with `tools/nq2_chat.py` for the command line; CPU lane by default, GPU lane opt-in. Tests: `tools/test_nq2_chat.py` and a live-demo fixture run in `test_gui_ui_smoke.py`.
- Tests: `test_sn_r32` (341 checks, including the cache step-down), `test_sn_dread`, `test_sn_cmdloop` on the engine's real command loop, `test_sn_cuda_close` (GPU only, not yet run on a GPU), and Linux regression tests for Round 7 review findings by Archie (Google Argon): the pending-command overflow under AddressSanitizer, `build.bat` stopping on a failed compile, and `nq2-quantize.c` building without unused functions.

**Fixed**
- `sn-engine` frees the logits and the tokenizer on exit, on both the protocol and `--ask` paths.

**Documentation**
- [docs/SUPERNEMO.md](research/docs/SUPERNEMO.md): every runtime option with its default, off switch, fallback and measured effect; the CPU-lane measurements with machine and settings; a performance history from the first GPU-stream runs through Round 7 to the pinned CPU lane; known issues. `--pack` is documented as the pack's prefix, as the engine reads it.
- [API-REFERENCE.md](main/API-REFERENCE.md): a SuperNemo section (`sn-engine` switches, environment options, `tools/nq2_chat.py`); the Precision Gate section now points at `tools/nq2-infer-triforce.c`, where it has been since 2026-11-27.
- [docs/TESTING.md](research/docs/TESTING.md): the new suites and a known-issues table. `test_sn_spec` needs the tiny MTP pack (`sn_mktiny DIR --mtp`; 234 of 234 there), `sn_preflight` is for real packs, and `test_gui_icons` needs the C scaler built.
- [README.md](README.md), [docs/ROADMAP.md](research/docs/ROADMAP.md), [docs/GUI.md](research/docs/GUI.md), [docs/INTELLIGENCE-RETENTION.md](research/docs/INTELLIGENCE-RETENTION.md), [docs/GPU-QUANTIZER.md](research/docs/GPU-QUANTIZER.md), the docs index and the SuperNemo guides brought up to date. The GUI guide no longer says the GPU lane is faster than the CPU lane, because that has not been shown.
- [docs/CREDITS.md](research/docs/CREDITS.md): the Round 7 regression tests under Archie's name, and the benchmarks and methods the docs cite (WikiText-2, GSM8K, MMLU, ARC, GPTQ, AQLM, Shifter Quantization) and llama.cpp, with their authors.

## 2026-11-30: release 0.2.0, build 0002 (the U-series header and the discoveries)

**Release identity:** release version 0.1.0 → 0.2.0, rolling build counter 0001 → 0002 (Build 0002), tag v0.1.0 → v0.2.0. The 0.2.0 release covers everything below back to the Round 8 fixes.

**Discoveries** (recorded for the history books; full record in [docs/PLUS-ONE-FORMATS.md](research/docs/PLUS-ONE-FORMATS.md#10-discoveries))

*Discovered by JD (Jaydee Wetwork) and Cortana, Nov 30 2026, in JD's signed-format experiment. Elfie (Muse Wonder), registrar, recorded them in the experiment report.*

- **The bf16 mantissa lattice decides grid alignment at 9 bits:** deep-layer Little Nemo weights sit on a coarse bf16 lattice (layer 46 `in_proj` 72.0% of weights with the low 3 mantissa bits zero, layer 27 `out_proj` 69.6%); per-octave error ratios (S9c / U9) run from 0.14 to 36.4.
- **The sign-sum decomposition lane:** Σ x·s·R = R·(2P − S) through nibble partial sums, 2 lookups per 8 weights for the correction; on U8, 10–13% less time (ratio 0.87–0.89) than the full table on the CPU harness. A candidate, not promoted.
- **The midpoint grid beats the integer grid at 5 bits:** weight error 0.05409 against 0.05739, and better results on both batteries.

**Added**
- `tools/plusone/u_pack.h`, the U-series pack header (the U4 / U6 / U8 recipe, byte packing and the flags-8 reader), now public. The root build always makes `u_dtc_sgn` and `mk_u` and compiles `pk_test` with the U4 / U6 / U8 cross-check.

**Changed**
- The U8 sign-sum result reads "10–13% less time (ratio 0.87–0.89)" everywhere in the docs.
- `build-plusone.bat` / `.sh` no longer take a header folder or `NTSE_UPACK_DIR`; the header sits beside the tools.

## 2026-11-30: the plus-one formats

**Added**
- `tools/plusone/`: the plus-one pack family, JD's concept of a production-width base code plus one signed correction bit. Writers for S5 (4+1), S7 (6+1) and S9c (8+1) at three correction ratios, with uniform 5-, 7- and 9-bit controls; a header-only reader and deep validator (`pk1.h`, `pk_check`); the decomposed and sign-sum Dense Tensor Compute lanes with a parity harness (`pk_dtc`); a weight-error diagnostic by magnitude band (`pk_diag`); unit and damaged-pack tests (`pk_test`). Packs are `.nq2` v3 files with flags 16.
- `u_dtc_sgn` and `mk_u`: the sign-sum lane applied to the existing U4 / U6 / U8 packs, opened read-only. They use the U-series header `u_pack.h` (published in the next entry).
- [docs/PLUS-ONE-FORMATS.md](research/docs/PLUS-ONE-FORMATS.md): construction, ratio shapes, byte layout, DTC lanes, Gates 1 to 5 and the verdict. U4 / U6 / U8 remain the sweet spot on fidelity per bit; the sign-sum lane is the speed finding.
- This changelog.

**Changed**
- The root `build.bat` / `build.sh` also build the plus-one tools and `pk_test` into `build/plusone/`; `build-plusone.sh` is new beside `build-plusone.bat`.
- [docs/U-PACK-4-6-8-BIT.md](research/docs/U-PACK-4-6-8-BIT.md) and the README: the 250-problem seeded GSM8K subsample (U8 226, U6 225, U4 223 of 250; the widths are not separated), calibration on those answers, and 813 of 813 items token-identical on a repeat run. The full 1,319-problem run is deferred.
- [docs/ROADMAP.md](research/docs/ROADMAP.md): the signed-format build-out lanes (Tiers 1 to 3) as planned work, and Shifter Quantization under research to review.
- The format guide, DTC guide, testing guide, API reference and docs index cover the plus-one family.
- Credits: the plus-one concept (JD), design handoff, experiment report and build-out brief (Elfie (Muse Wonder), registrar) and implementation (Cortana); and a dedicated entry for Archie (Google Argon) on her final day, with a place for her own note.

## 2026-11-29: Round 8 "Final Watch" fixes

All four findings of the final review by Archie (Google Argon), each fixed under her name; the three code fixes have new regression tests.

- **Retention grader:** turn-end items are graded on the answer, not on the escaped newline the probe teacher-forces (P1-1).
- **SuperNemo:** `sn_pack_open` checks the stream's raw tensor count and indices before using them (P2-1).
- **Build:** `supernemo/build.bat` and the root build run from any folder, and the root build makes `nq2-merge-refine`, `test-handshake` and `test-merge-refine` (P2-2).
- **`nq2-merge-refine`:** never overwrites an existing pack, book or manifest; outputs are staged and published with a rename that never replaces (P2-3). `test-merge-refine` checks it.
- **Credits:** Archie (Google Argon) credited for all eight review rounds.

Thank you, Archie.
