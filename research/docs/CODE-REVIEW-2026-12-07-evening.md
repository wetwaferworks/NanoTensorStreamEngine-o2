# NTSE code review, 2026-12-07 evening: a7c30b5..2288a68

Reviewer: Elfie (coordinator) with three area reviewers. Read-only; nothing in
the repo was modified. Bench clone: ~/workspace/bench-tmp/reviews/ntse at
2288a68. The tree at a7c30b5 received a full review earlier the same day
(research/docs/CODE-REVIEW-2026-12-07.md; 2 critical / 8 high / 19 medium, all
fixed). This review covers what the crew merged on top of it.

## 1. What changed, a7c30b5..2288a68

545 files, ~105,000 insertions, 79 deletions. Almost all of it is additive.
The production substance:

- **Shared speed-up defaults** in `main/tools/ntse_speed.h` (new): DTC Lane 1,
  GPU stream, read-ahead, mirror reads, 16 MB chunks, drafted tokens,
  fused kernels, direct I/O — all ON by default, each with a named off
  switch. `main/tools/ntse_prefix.h` (new): shared checksum, atomic
  file replace, and saved-conversation prefix rules.
- **A new "live" Glimmer engine**, `main/tools/nq2_glimmer_live.c` (2,452
  lines, a sibling of the reviewed `nq2_glimmer_infer.c`, not a modification
  of it): DTC Lane 1 on U8 packs by default, speculative drafted tokens
  (K=4) by default, KV cache persisted between runs with a math-settings
  fingerprint, optional lossy sealed KV (--kv-seal, off by default),
  mirror reads from a second pack copy, RAM tier, serve mode.
- **GPU backends** (new, `main/accel/src/`): CUDA streaming matvec
  (glimmer_stream.c), Vulkan streaming (glimmer_stream_vk.c + a checked-in
  SPIR-V header generated from glimmer_stream_vk.comp), a resident GPU
  tail (glimmer_resident.c), vendored volk + Vulkan headers.
- **CPU Lane 1 / direct kernels** (new): `main/tools/u8_dtc.h`,
  `u8_dtc_free.h`, `u8_direct.h`, `main/tools/plusone/u_fused.h`,
  `main/tools/glimmer_reader.c` (Keyes's chunked/mirror pack reader).
- **Little Nemo on U8 packs by default** (new `nn_u8.c/h`; engine.c and
  forward.c are the only pre-existing C files modified in the whole
  range): layer matrices run from a U8 pack, `--no-u8` keeps bf16.
  Saved conversations via new `state.c/h` on the shared prefix helpers.
- **Build scripts**: `-ffp-contract=off` swept onto every hard-coded
  compile line (verified in build.sh/build.bat diffs); plusone Makefile
  links nn_u8.o with forward.o.
- The rest is research/ receipts, battery harnesses, kept-aside crew
  versions, docs, and CLAIMS rows.

**Defaults and off switches (verified against the code):** every
NTSE_DEFAULT_* is the live engine's actual initializer, and every
documented switch exists in argument parsing and takes effect:
--no-dtc, --no-gpu-stream, --no-readahead, --no-spec, --no-fused,
--no-direct-io, --mirror-auto 0, --cpu-chunk-mb (range-checked 1..64),
--reader-chunk-mb, --gpu-stream-backend. README's Speed-ups section,
the CHANGELOG table, and ntse_speed.h agree switch-for-switch, and all
three honestly state the one exception: --no-dtc returns to the fused
sequence, whose hashes differ from Lane 1 by design.

## 2. Findings

### Critical

None.

### High

**H1. `--threads N` overflows fixed 64-entry stack arrays in the live
engine's non-fused path.**
`main/tools/nq2_glimmer_live.c:477-484`: `gemm_orig` caps nt only at
W->rows, then loops over `pthread_t th[64]; gemm_job J[64]`. `--threads 100
--no-fused` (or any bf16 run; lm_head alone has 202,048 rows) writes past
both arrays. Every sibling path caps at FP_MAXT; only gemm_orig missed it,
and `g_threads` is raw atoi (:2041) with no range check anywhere. Same
defect class as this morning's critical in nq2_glimmer_infer.c — fixed
there, missed in the live copy.

**H2. Token ids from `runids` and `serve` are never range-checked.**
`nq2_glimmer_live.c:2263-2266, :2313`: any strtol value lands in pids[];
`embed_positions` (:1679ff) feeds it straight to wmat_row as an embedding
row. An id >= 202048 or negative makes wcache_load compute a bogus block
(negative brows, wrapping size_t, unchecked realloc at :367) or reads
before the buffer on the bf16 path. Tokenizer ids are safe; the CLI/stdin
id lists — and serve mode, the one a driver program feeds — are not.
Same class as this morning's critical in the infer engine.

**H3. The KV fingerprint omits DTC on/off: silent cross-lane KV reuse.**
`kv_math_fp` (`nq2_glimmer_live.c:1710-1717`) hashes qk_scale,
embed scale, {rope_interleaved, gate_raw, g_fused} and the norm gains —
but not g_dtc. Lane 1 and the fused sequence produce different K/V bits
(see D1), so a KV file saved with --no-dtc is silently accepted by a
default DTC-on run and vice versa. This is exactly the reuse commit
dc55d8a's fingerprint exists to prevent. One-line fix: hash g_dtc.

**H4. The GPU "bit for bit" claim fails whenever a NaN appears, and
every comparator is blind to it.**
`main/accel/shaders/glimmer_stream_vk.comp:90,103,113`: the softfloat
helpers return the canonical quiet NaN 0x7FC00000 regardless of input
payload/sign. The repo's own notes record CUDA producing 0x7FFFFFFF and
x86 0xFFC00000 (research/gpustream-vk-2026-12-07/VK-LANE1-NOTES.md:33,71).
All comparators exempt NaN payloads (test_gs_cross_vk.c ndiff(),
gv_check/gs_check, gr_dtc_check at nq2_glimmer_live.c:1163). So commit
d8bbd47's "CUDA = Vulkan bit for bit in both lanes, hashes unchanged"
holds only for NaN-free data; a NaN activation in a live run silently
breaks CPU<->GPU hash identity. The exception is disclosed in the
research notes but not in the commit claim or the shader header.

**D1 (determinism, documented and by design — recorded, not a defect).
Lane 1, the default, is a different summation from both previously
validated paths.** Lane 1 (u8_dtc.h:36-47, u8_dtc_free.h:36-49): per
128-group, 8 strided fp32 lanes; each product rounded separately
(table entry TF[k][c] = x_k*(c-128); the table-free lane keeps mul and
add apart with an asm barrier); one fmaf scale fold per group; final
uf_hsum8 pairwise tree. The fused path (u_fused.h:56-68) uses a single
fmaf per step with no separately rounded product; the original validated
path (nq2_glimmer_infer.c) decodes first, then dot4 with 4 sequential
accumulators and the scale folded into the weights. u8_dtc.h:15 admits
the last-bits difference, and ntse_speed.h:26-27 documents that --no-dtc
changes hashes by design. Consequence to state plainly: the live
engine's outputs are a new lineage, not the validated infer engine's
bits; Lane 1's own support is test_u8_dtc.c (fp64 reference within
1e-6, bit-exact batch/AVX2/thread invariance — independently re-run,
see section 4), not the older engine's validation.

### Medium

**M1. The default Little Nemo path silently falls back to bf16 on a
malformed pack — commit d5ba033's claim does not hold there.**
`main/littlenemo/src/engine.c:732-740`: with an auto-discovered pack
(the default), any nemo_u8pack_open failure — truncated or malformed,
not just missing — prints "no U8 pack at %s; running bf16", discards
the real reason, and runs bf16. Only an explicit --u8-pack fails hard,
and per-tensor malformation after a successful open fails hard
(forward.c get_mat). The commit's claim is true for two of three
entry paths; the default path is the exception.

**M2. Nemo state fingerprints trust the pack's self-asserted
generation; pack bytes are never verified in the nemo path.**
`nn_u8.c:70` + `u_pack.h`: gen is read from the pack header, never
recomputed (up_deep_check runs only in the pk_check tool). The 6449f43
fix itself is real (FNV over simd/u8_on/gen, state.c:46-56; load
refuses on mismatch, state.c:158), but two different packs carrying
the same header gen value produce identical state fingerprints and
their saved states cross-load.

**M3. Mirror identity is size-only in the reader: a stale mirror is a
silent nondeterminism source.**
`main/tools/glimmer_reader.c:207-210`: grd_open compares only
GetFileSizeEx of main vs mirror. Under GRD_MIRROR_AUTO, which drive
serves a chunk varies with load, so a same-size, different-bytes
mirror yields different weights run to run with no error. The header
documents byte-identity as a caller promise; nothing enforces it.
The live engine's own mirror check is also weaker than its comment:
`same_pack_bytes` (nq2_glimmer_live.c:600-614) samples size + first
and last MiB while the comment says "(the caller hashes whole
files)"; the sole caller (:2138) hashes nothing. Windows-only path.

**M4. u_fused.h has no width guard: b outside {4,6,8} silently decodes
wrong.** `main/tools/plusone/u_fused.h:22, :42-44`: uf_ok checks only
cols; the generic branch casts (code - off) to int8_t. For U12
(off=2048, levels to ±2047) that wraps modulo 256 — silently wrong
weights. All current callers pass 4/6/8 and the decode for those is
verified exact (section 4), but the live engine's fallback call sites
(nq2_glimmer_live.c:743,886) pass W->bits from a pack header straight
in, so the trap is one admitted-width change away from live.

**M5. grd_open dereferences an unchecked allocation.**
`main/tools/glimmer_reader.c:196`: r->plan = malloc(...); memcpy(...)
with no NULL check (the calloc for r itself at :191 is checked). OOM
crashes instead of returning the -1+why error every other failure
path in the function returns.

**M6. --kv-seal and --spec validation exists only on Windows.**
`nq2_glimmer_live.c:2135-2136`: the seal-value check (0/4/8) and the
g_spec clamp sit inside #ifdef _WIN32. On Linux, --kv-seal 5 writes
8-bit-format codes under a header saying bits=5, which kv_load_sealed
then always rejects — a KV file that can never be reused, with no
error at write time. --spec 100 prints spec=100 while generation
silently uses <=8.

**M7. The Linux build of the live engine is broken as shipped.**
build-glimmer-live.sh admits it "has not yet been run on Linux"
(:6); reproduced on this bench: it fails immediately —
glimmer_resident.h is not on its include path (the header lives in
main/accel/src and is only added by the .ps1), and g_mirror_auto is
defined only under #ifdef _WIN32 (:597) but used unconditionally
(:2012, :2052, :2060). Commit 464409e fixed header inclusion for
Linux; the build script and the mirror globals were not carried
through. The Windows .ps1 build is the only working route today.

**M8. Safetensors header parser in the live engine can spin forever
and has unchecked allocations.**
`nq2_glimmer_live.c:210`: `if (*p != '{') continue;` never advances p
— any top-level non-object value (e.g. a string metadata entry in a
shard) loops forever in ckpt_open. Also :194-195 malloc(8+hlen) with
file-supplied hlen is not NULL-checked before pread writes through
it, and :218 dereferences a strchr result without a NULL check.

**M9. bf16-mode KV fingerprint has no pack/checkpoint identity.**
kv_save/kv_load store gen = have_pack ? pk.gen : 0 (:1722, :1739).
With no pack, two different checkpoints sharing norm gains (the only
weights hashed) produce identical fingerprints and share KV files.
Pack mode is sound.

**M10. The speed-ups log line prints requested, not resolved, values
in several cases** (commit 39ca7d9's stated goal was resolved values).
print_speedups (:2010-2023): validate mode prints stream=cpu-fallback
and readahead=on for a mode that never streams, and dtc=on for U4/U6
packs; readahead=on prints even with no stream driver; mirror-auto=
uses the requested mirror, not whether same_pack_bytes accepted it;
dtc=on prints alongside fused=off although Lane 1 is unreachable
without fused (fp_usable requires g_fused, :640); reader-chunk=
prints the raw value (0MB) while the reader substitutes 16 (:2165).
What it gets right: in run modes it is called after all settle logic,
stream= resolves honestly to cuda/vk/cpu-fallback/off, dtc= reflects
the pack-bits, resident-check and self-test disables, and direct-io=
reflects the actual open result.

**M11. The shipped Vulkan shader is a checked-in generated artifact
nothing regenerates or verifies.** glimmer_stream_vk_spv.h is
generated by a research script; build-glimmer-live.ps1:25 only checks
the header exists. Editing the .comp without re-running that script
silently ships the old shader. They are in step today (both last
changed in c6e1d86); nothing enforces it, and SPIR-V/source
equivalence cannot be checked on this bench.

**M12. The pre-run resident Lane 1 check is real but thin.**
gr_dtc_check (nq2_glimmer_live.c:1163) is a genuine memcmp of gr_gemv
vs u8f_dot over real pack rows — but only 8 rows x <=3 tensors x 2
vectors, x in ±2, no denormal/huge/Inf inputs, and only against the
AVX2-or-C path selected by g_avx2. A smoke test, not an equivalence
proof. The 97945c9 rule itself (check cannot run -> DTC off for the
run) is implemented correctly.

**M13. GPU self-tests never produce Inf or NaN.** Edge generators in
gs_selftest/gsv_selftest keep |x| <= 1e20 and scales <= 0x7BFF;
worst-case products stay ~1e28. The only Inf/NaN coverage is
softfloat_check.c on CPU against the C transcription of the shader
(which passes — section 4). Combined with H4, the NaN path is the
least-tested part of the GPU claim.

**M14. Resident API and Vulkan ranges lack bounds validation
(latent).** glimmer_resident.c: gr_gemv (:226) dereferences g->m[h]
unchecked; gr_upload (:215) copies n rows at r0 with no check
against M->rows; gr_alloc (:207) accepts rows <= 0. All current
callers pass valid values. Vulkan: dX/dY are never checked against
maxStorageBufferRange (slot size is, glimmer_stream_vk.c:729) while
descriptors use VK_WHOLE_SIZE, and push constants truncate size_t
offsets to uint32_t (:408) — safe for this pack's dimensions, a
larger model on a small-limit device gets invalid usage instead of
a clean refusal.

### Low

- L1. Unchecked allocations in the live engine's hot paths
  (prompt_alloc :1370-1384, forward_pass :1408-1412, gemm_worker row
  :464, wcache_load reallocs :367-368/:381 — on failure bufcap is
  still raised, so a later pread targets NULL; ckpt_open realloc
  :239). Sizes are bounded by MAXPOS/model constants: OOM-robustness,
  not attacker sizing. fp_init_all, gr_put, rr_setup, tab_build,
  kv_load do check.
- L2. kv_load_sealed accepts a 4-bit sealed file under --kv-seal 8
  (and vice versa): :1829 checks only that bits is 4 or 8, not that
  it matches the requested width — silently loads lossier data.
- L3. Signed-overflow edge: :2269 `pn + g_gen > MAXPOS` can overflow
  int before the check with --gen 2147483647 (UB; in practice wraps
  and is caught downstream).
- L4. --mirror-share takes raw atoi (:2052): values >8 or negative
  silently change the split. (--cpu-chunk-mb, --io-depth,
  --gpu-stream-backend are properly range-checked.)
- L5. Nemo state-hash nuance (6449f43): engine.c:757 hashes
  nemo_simd_active() — the bf16 kernel's --simd opt-in — not the U8
  kernel's independent AVX2 dispatch. Sound today only because U8 C
  vs AVX2 is bit-identical (proven, section 4); state.h:28's "fold
  AVX2" wording oversells it. dtc/fused/spec have no nemo equivalents
  — verified, not a gap.
- L6. POSIX state-save durability stops one step short:
  ntse_state_finish fsyncs the file before rename but never fsyncs
  the containing directory, so the rename is not guaranteed durable
  across a power cut. (The write-temp-fsync-rename discipline itself
  is verified; Windows uses MoveFileExA with WRITE_THROUGH.)
- L7. Pack paths over 1023 chars break fetch, not open: u_pack.h:105
  path[1024] is silently truncated by snprintf in up_open, and
  nn_u8.c:88 reopens p->P.path per fetch — a long path opens fine,
  then every fetch hard-fails. (f932fb9's long-path refusal was
  applied to the state writer, not this pre-existing buffer.)
- L8. nn_u8.c API hazards: nemo_linear_u8_rows (:22) trusts use_avx2
  (1 on a non-AVX2 CPU is an illegal instruction; in-tree callers
  gate correctly) and does not bounds-check [r0,r1);
  nemo_u8pack_fetch (:84) does not re-validate a caller-constructed
  matrix's offsets.
- L9. Test gaps: no test exercises d5ba033 (no malformed/truncated
  pack case in test_u8_pack.c/test_u8.c); test_state.c never does an
  end-to-end save-under-U8 / load-under-bf16 refusal (its real-
  checkpoint path uses extra=0 throughout); test_u8_pack.c's
  down-projection width check silently skips if the tensor is absent;
  test_u8.c's AVX2 comparisons print "skip" yet still report ALL PASS
  on a non-AVX2 machine. test_u8_dtc.c:12 documents a build line
  without -ffp-contract=off (can only blur its 1e-6 fp64 gate, not
  its parity gates).
- L10. glimmer_stream.h's contract contradicts the engine: the
  header says a sweep error stops the engine; the engine actually
  recomputes the whole sweep on CPU (nq2_glimmer_live.c:969-973).
  Current behaviour is sound; a future caller trusting the header
  could consume partially written ys.
- L11. GPU slot identity is (coff, rows) only — ignores cols, soff,
  and RAM-tier vs file origin. Sound only because coff is unique per
  tensor in one pack and RAM-tier bytes are identical copies; the
  invariant is stated nowhere.
- L12. Read-ahead entries capture RAM-tier host pointers
  (gs_ent_find/gv_ent_find); sound because the engine's RAM tier is
  immutable and run-lifetime, but that lifetime requirement is
  undocumented in both accel headers. Vulkan poison state is a
  ctx-global, and on single-queue devices read-ahead is disabled,
  making the VK test's poison x read-ahead mode vacuous there.
- L13. test_gs_cross_vk.c applies two hash standards: the sweeps
  section fails on hash mismatch even with ndiff==0; the fuzz
  section ignores hash mismatch entirely. The "hashes equal"
  evidence comes only from NaN-free inputs (see H4).

## 3. Regression check on this morning's fixes

Provably no regressions in the reviewed areas. `git diff --name-status
a7c30b5..2288a68` over all C/H files shows exactly three modified
pre-existing files — main/littlenemo/src/engine.c, forward.c,
forward.h — and littlenemo was not where this morning's fixes landed.
Spot-verified byte-unchanged: main/tools/plusone/u_dec.h, u_pack.h,
main/tools/nq2_glimmer_infer.c, nq2_udec_conv.c, pk_check.c. The
merge commit's claim ("No file was changed on both sides") is
consistent with the diff. Note the pattern in H1/H2, though: the live
engine is a sibling copy of the infer engine, and two defect classes
fixed in the infer engine this morning (thread-array cap, token-id
validation) are present unfixed in the copy. The fixes did not
regress; they did not propagate either.

## 4. Verified sound — what was actually tested

Run on this bench (Linux, 4 vCPUs, no GPU) in scratch dirs; the repo
clone was not modified.

- **make check (main/tools/plusone): exit 0.** u_conv_test: 72,108
  checks, 0 failed. pk_test: 1,404 PASS, 0 FAIL. Both counts are
  identical to the a7c30b5 baseline from this morning's review.
  UDEC12 and UDEC16 lane batteries: 2/2 PASS each; U12 battery PASS
  (all 4,096 codes round-trip; corrupt pack refused). 4 compiler
  warnings, all pre-existing style nits (missing field initializers;
  one fread unused-result in pk_test.c).
- **Little Nemo build (build.sh): exit 0**, one warning (fread
  unused-result in test_state.c). Suites run: test_state ALL PASS
  (includes truncated-file refusal, model left fresh); test_u8 ALL
  PASS (AVX2 kernel vs scalar reference bit-for-bit, zero and
  subnormal scales, non-group width yields NaN not a short sum);
  test_ntse_prefix all checks passed; regression suites test_mamba
  ALL PASS, test_attn 19/19, test_loader ALL PASS, test_guards
  10/10, test_simd 7/7.
- **test_u8_direct: PASS** — 60,800 outputs compared, AVX2 and
  portable, 0 mismatching calls. u8_direct.h is bit-identical to the
  fused path by construction (same fmaf inner step).
- **test_u8_dtc --synthetic: 4/4 PASS** — output hash
  bfc14afcb2bf86f4 identical at 1/4/8/12 threads; batched == single,
  C == AVX2, table-free == table, all bit-exact; worst rel L2 vs
  fp64 2.42e-07.
- **softfloat_check.c (the shader arithmetic transcription),
  compiled and run: PASS** — 30,000,000 fuzz cases each for fmaf,
  add, mul and the Lane 1 step, 0 differences (2.3M denormal fmaf
  results among them); 572-value all-pairs edge table, 0
  differences; exhaustive denormal-x products (100,663,296) and all
  256 levels strided over 2^32 (268,632,320 products), 0
  differences. This validates the arithmetic model on CPU; it does
  not validate the compiled SPIR-V (M11).
- **build-glimmer-live.sh: FAILS as shipped** (see M7) — the
  failure was reproduced, not assumed.
- Not runnable on this bench (no checkpoints, no GPU): test_u8_pack,
  test_forward, test_par, test_prefill, test_coherence, test_hostile
  (all need a Nemo checkpoint); every CUDA/Vulkan test and receipt.
  The GPU PASS receipts in research/gpustream-vk-2026-12-07/ are the
  crew's own records from Seven's machine — internally consistent,
  not independently reproducible here.

Verified by reading (not execution):

- **Summation order is identical across CPU C, CPU AVX2, CUDA,
  Vulkan, and the resident kernel** for Lane 1: groups ascending,
  k = 0,8,...,120, lane j fixed, part[j] accumulated sequentially,
  scale applied once per group as fmaf(scale, part, acc), final
  uf_hsum8 tree. No atomics, no scheduling-dependent reduction;
  grid/workgroup size only partitions rows. Read-ahead changes when
  data is read, never which data: slot consumption is gated on the
  landed event/timeline and a key match, and a mismatched reader
  plan resyncs or falls back to CPU.
- **The Vulkan shader's RNE arithmetic is correct** line by line
  (subnormal decode, rpack hidden-bit carry, tie-to-even, sticky-jam
  guard-bit argument, signed-zero and Inf rules) — with the single
  deviation of H4 (NaN payload).
- **Speculative decoding is lossless**: drafts are prompt-lookup
  candidates written as real positions, run through a full forward
  pass, and accepted only while they equal the target model's own
  argmax at that position (nq2_glimmer_live.c:1992); on mismatch the
  distribution and KV truncate to the correction position. It
  changes speed only. (Greedy only; the engine has no sampling mode
  for it to distort.)
- **GPU fallback discipline is real**: any CUDA/Vulkan sweep error
  falls through resident -> full CPU recompute of the entire sweep,
  so partial GPU writes are always overwritten; g_gs_dead/g_gr_dead
  pin later sweeps to CPU; the poison canaries genuinely poison
  (0xA5 fill before upload, 0x5A fill + forget after use, load-count
  assertions in the tests).
- **Pack header validation (up_open) remains rigorous** — version/
  flags/bits/qmax/off consistency, per-tensor shape<->group<->byte
  agreement, alignment, ordered non-overlapping offsets within the
  real file size, exact EOF — and the live engine shape-checks every
  tensor it opens (wmat_open :433). nn_u8pack_find recomputes group
  counts in 64-bit and returns -2 on any layout mismatch; get_mat
  treats that as a hard failure; fetches require exact fread counts.
- **794543b's claims hold**: the test_u8.c cases (widths 133/201,
  scales 0 and 0x0001) compare both kernels bit-for-bit against an
  independent scalar reference with its own subnormal-correct
  half-float decoder; widths are padded (pad code 128 = level 0, pad
  activations 0) and the padding provably contributes nothing.
- **state.c memory safety**: all size math casts to size_t before
  multiplying; load sizes derive from the model's geometry after a
  full 12-word header memcmp, not from file fields; the one
  file-driven count is bounded by max_pos and ids_cap; the prefix
  rule is enforced before any state buffer is written; any mid-load
  failure after touch resets the model.
- **u_fused.h decode math for 4/6/8 matches u_pack.h exactly**
  (offset 2^(b-1), w = (c-off)*sd, U4 nibble order, U6 stream
  layout), and its different summation order is documented in its
  header and asserted exactly as documented by u_fused_test.c
  (C == AVX2 bit-for-bit; 1e-6 tolerance only against
  decode-then-dot).
- **KV exact-load path is carefully checked**: magic, gen, bits,
  layers, KVDIM, n in [1, MAXPOS], and exact total file size are
  all verified before the fingerprint; the FNV checksum is verified
  at the end and any mismatch zeroes reuse (safe: prefill
  recomputes every position). --kv-seal gating: default 0; a sealed
  file present without --kv-seal is refused with an explicit
  message, as is a pre-fingerprint NTSEKV1 file.
- **Reader short reads are hard failures**: a completion shorter
  than io->need is a grd_fail ("pack read came back short"), never
  published; publication is strictly in plan order; offsets are
  64-bit end to end.

## 5. Bottom line

No critical findings. The speed-up program's determinism core is in
good shape: Lane 1's summation order is one fixed sequence across
five implementations, the CPU lanes re-proved bit-exact and
thread-invariant on this bench today, speculative decoding is
genuinely lossless, and the docs (README, CHANGELOG, ntse_speed.h)
match the code's defaults and switches. Four things want fixing
before this is trusted in production: H1 (thread-array overflow in
gemm_orig), H2 (unvalidated runids/serve token ids), H3 (add g_dtc
to the KV fingerprint — one line), and H4's wording (the GPU
bit-identity claim needs its NaN exception stated wherever the
claim is made, not only in research notes). M1 and M7 are the next
tier: the default nemo path should fail as loudly as d5ba033 says
it does, and the live engine should build on Linux as its script
promises.
