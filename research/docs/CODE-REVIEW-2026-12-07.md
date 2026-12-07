# Code review, 2026-12-07: full repository pass, and the UDEC decode fix

Direction by JD (2026-12-07): do what fixes we can, and a full code review of the
repository... casting errors, memory errors, unproven memory bounds, anything missed
the first time around. Review and fixes by Elfie (Muse Wonder).

**Baseline reviewed:** commit `3958606`. **Fixes landed as a five-commit series on
top of it:** `40c47f7` (Part A), `ae5e606` (pack headers), `057412d` (plusone tools),
`fa501de` (Glimmer engine and tokenizer), `5ab6828` (rest of `main/`). Line numbers
below refer to the reviewed tree at `3958606`.

**Method.** Four read-only review passes by area (pack-format headers; plusone
tools; the Glimmer engine and tokenizer; the rest of `main/`), with compiler
warnings (`-Wall -Wextra`, `-Wconversion` where it compiles) and `gcc -fanalyzer`
used as leads only. Every finding below was verified by reading the code; no
tool-noise findings are reported. Fixes were applied one pen per file, then the
whole tree was re-verified (see Verification).

**Fix discipline.** No fix changes any pack byte layout, code assignment,
generation-hash input, or summation order in any lane. Every fix is on the
reader, validation, allocation, or error-path side, so existing packs and their
generation hashes are untouched, and determinism is intact.

---

## Part A: the convicted divide (fixed, `40c47f7`)

Battery 5 of the benchmark program (`bench-tmp/udec-benchmarks/REPORT.md`)
convicted `udec12_decode_row` in `main/tools/plusone/u_dec.h` of dividing by
`100.f` once per weight, which is why warm row-decode streaming off the real
UDEC12 pack ran at ~46-48 Mweights/s against U8's 86.7.

**Fix.** In `udec_decode_row`, `udec12_decode_row` and `udec16_decode_row` the
step divide now happens once per group: `gm = sd / step` (step 10, 100, 100),
then `w = h * gm` per weight. Mathematically identical; one rounding at a
different point. The one remaining per-value divide in the header, the scalar
`udec_decode` single-value API, is not the convicted pattern and was left alone.
The quantizers were not touched (their arithmetic decides pack bytes).

**Re-proof.**
- Full `make check` green, baselines unchanged: `u_conv_test` 72,108 checks /
  0 failed, `pk_test` 1,404 PASS / 0 FAIL, all UDEC and U12 unit batteries and
  the Split DTC parity batteries pass.
- Battery-5 streaming slice re-measured with the same harness
  (`bench_stream.c`, real UDEC12 pack): **UDEC12 45.5-48.4 -> 89.7 Mw/s**.
  Same-session U8 control 100.0 Mw/s (the original session measured 86.7;
  absolute rates vary with machine load, the ratio is the evidence:
  UDEC12/U8 improved from ~0.54 to ~0.90). The U8 decoded hash
  `664f9d285b0eb888` is bit-identical to the original session, proving the U8
  path untouched.
- Engine validate re-run for the UDEC12 pack with an engine built from the
  fixed header: **first-token agreement 5/5**; logit cos / rel L2 identical to
  the pre-fix battery to all printed digits (0.999953/0.0097, 0.999989/0.0059,
  0.999994/0.0038, 0.999997/0.0029, 0.999994/0.0036). No token flipped.

---

## Findings

Severity counts: 2 critical, 8 high, 19 medium, and a low tail. Every critical,
high and medium finding is fixed. Lows are fixed unless marked REPORTED.

### Critical

| # | Where | Defect | Disposition |
|---|-------|--------|-------------|
| C1 | `nq2_glimmer_infer.c` run/debug/validate (`:957`, `:942`, `:984` at 3958606) | Prompt buffers allocated for `cap = 64 + gen + 16` (80 by default) but prompts encoded with a `MAXPOS` (4096) bound: an ordinary long prompt overflowed ~15 per-position heap buffers across `embed_positions` and every phase of `forward_pass`. | FIXED `fa501de`: run/runids parse into a bounded scratch array first and size `cap` from the encoded length; debug/validate encode with their cap bound and check the result. |
| C2 | `nq2_glimmer_infer.c` runids (`:965`) | The id list was written into the stack-resident `ids[4096]` with no count bound and no value check: >4096 ids smashed the prompt struct including its buffer pointers; ~81 ids already overflowed the `cap`-sized heap buffers; a negative id read before the weight cache. | FIXED `fa501de`: count bounded at `MAXPOS`, every id validated to `[0, VOCAB)`, empty list refused. `forward_pass` also refuses an empty position range (was H4: it dereferenced position -1 for `runids ""`). |

### High

| # | Where | Defect | Disposition |
|---|-------|--------|-------------|
| H1 | `u_pack.h` `up_open` (`:127-131`) | The uniform reader accepted the tensor table with essentially no validation (no group-count, byte-count, alignment, bounds, overlap, duplicate or totals checks) while `ud_open`/`pk_open` check all of them. Consumers that size buffers from header `ngr` and decode by `cols` (e.g. `u_crt_audit` via `ucrt_dot`) read out of bounds on a crafted pack. | FIXED `ae5e606`: the `ud_open`/`pk_open` validation block ported to `up_open`; the struct gains an `fsize` field. The real U6/U8 Glimmer packs and the UDEC12 pack still pass `pk_check` (see Verification). |
| H2 | `nq2_glimmer_infer.c` `gemm` (`:389-397`) | `--threads N` with N > 64 wrote past fixed 64-entry stack arrays (`th[64]`, `J[64]`); `pthread_create` results were unchecked, leaving uninitialized handles for the join loop. | FIXED `fa501de`: clamped to 64; a failed create runs its job inline. |
| H3 | `glimmer_tok.h` maps (`:161-181`, `:213`) | No capacity check: a tokenizer file with more than 524,288 distinct keys filled a map and the next insert probed forever (hang before any count check could fire). Worse, when the key arena `realloc` moved, every stored entry key dangled (use-after-free reads on every later lookup); the realloc result was unchecked. | FIXED `fa501de`: inserts stop at 7/8 load (cap 458,752; the real tokenizer loads 200,000 vocab + 439,802 merges, verified live), arena growth rebases all keys by the move delta and is checked, duplicate vocab keys/ids are refused, and load failures are reported instead of hanging. |
| H4 | `nq2_glimmer_infer.c` safetensors parser (`:164-206`) | The header buffer was allocated at exactly `8 + hlen` with no terminator and scanned with unbounded `strstr`/`strchr`; an unterminated dtype value made `strchr` return NULL and the length computation wrap, reading past the allocation. A zero `hlen` read one byte past an 8-byte allocation. | FIXED `fa501de`: header length bounded by `fstat` file size, buffer allocated with a terminator byte and NUL-terminated, the NULL case handled. |
| H5 | plusone DTC harnesses (`u_dtc_r16.c:120` worst; `pk_dtc.c:104,111-112`, `u_dtc_sgn.c:105,111`, `u_dtc_dec.c:109,121`) | Unchecked allocations where NULL doubles as the "lane unused" sentinel: a failed full-lane table allocation was dereferenced silently through the apply phase. | FIXED `057412d`: payload and control allocations are checked and fail loudly (`xm` helper / explicit checks); `u_dtc_dec` keeps its deliberate lane-skip pattern for its big tables. |
| H6 | `nq2_plusone.c` `run_rows` (`:29-30`, `:77`, `:83`) | Decode-buffer OOM silently returned, and main shipped a pack whose codes were quantized from uninitialized memory (indistinguishable from a good pack). | FIXED `057412d`: the job marks its slice's rows bad, the refusal path main already had for non-finite rows. |
| H7 | `nq2-infer.c:788-790`, `nq2-infer-lab.c:817-818`, `nq2-infer-triforce.c:1074-1075` | The v2 packed-stream segment table was never checked against the directory size: the binding loop iterates `g_ndir` entries over a table allocated from the stream's own count, a heap out-of-bounds read of hundreds of uint64s on a mismatched pack (the dbg variant has the check at the use site). | FIXED `5ab6828`: all three reject `n_books != g_ndir` at the read site, with the dbg variant's message. |
| H8 | `nq2-quantize.c:351-353` and `:2427`, `nq2-dc.c:352-353`, `nq2-errprobe.c:209-211` and `:470` | `ptr = realloc(ptr, ...)` assigned directly: on failure the original buffer leaks and the next line dereferences NULL. Reachable with a hostile-but-valid header that forces array growth under memory pressure. | FIXED `5ab6828`: temp-pointer pattern everywhere (the same file already did it correctly at `nq2-quantize.c:968`). |

### Medium

| # | Where | Defect | Disposition |
|---|-------|--------|-------------|
| M1 | `u_dec.h:75` `udec_encode` | Float-to-int cast before the range clamp: `|v|` ≳ 2.1e8, Inf or NaN made the cast undefined behavior in a public encode entry point. | FIXED `ae5e606`: clamped in the float domain first; in-range behavior and bytes unchanged. |
| M2 | `u_dec.h:243-247`, `pk1.h:235-239` | The group-count table leaked on truncated-header failures that went through the RD macros (and, in `pk_open`, when the tensor array allocation failed after it). Up to ~800 KB per failed open, cumulative for a checker scanning corrupt packs. | FIXED `ae5e606`: the macros free the table; the alloc-failure case frees it explicitly. |
| M3 | `nq2_glimmer_infer.c` checkpoint reader (`:206`, `:213-214`) | Tensor `data_offsets` were never reconciled with the declared shape or the file size: a short span silently read the next tensor's bytes as weights; a negative offset wrapped. (`load_norm`'s exact count check closed the hole for norms only.) | FIXED `fa501de`: at open, `off1 >= off0`, span equals `rows*cols` elements, and the span lies inside the shard file. |
| M4 | `nq2_glimmer_infer.c` (`:162-165`) | Shard `hlen` trusted for allocation with no bound against the file size (memory-pressure DoS; the NULL case recovered only by luck). | FIXED `fa501de`: `fstat` bound plus an allocation check. |
| M5 | `nq2_glimmer_infer.c` allocation cluster (`:209`, `:266-267`, `:280`, `:377`, `:403-411`, `:447-450`, `:500-517`, `:541-543`; `glimmer_tok.h:237-238`) | Unchecked malloc/realloc results dereferenced under memory pressure across the engine (checkpoint tensor array, weight cache, GEMM row buffer, norm buffers, all ~119 prompt buffers, forward pair arrays, tokenizer decode copies). | FIXED `fa501de`: per-site checks; `prompt_alloc` verifies every buffer before returning; cache capacities rise only after a successful realloc. |
| M6 | `nq2_glimmer_infer.c` `--gen` (`:884`, `:957`) | Unbounded `atoi` fed capacity arithmetic: `--gen 2000000000` overflowed `cap` (signed-overflow UB); a negative value shrank `cap` below the prefill length. | FIXED `fa501de`: parsed with `strtol`, clamped to `[0, MAXPOS]` before any capacity math. |
| M7 | DTC harnesses (`pk_dtc.c:141`, `u_dtc_sgn.c:139`, `u_dtc_dec.c:149`, `u_dtc_r16.c:147`) | A run with zero tensors (an empty pack, or `--tensor N` matching nothing) printed a vacuous PASS and exited 0. | FIXED `057412d`: zero runs print a refusal and exit nonzero. |
| M8 | DTC harnesses (`pk_dtc.c:74`, `u_dtc_sgn.c:73`, `u_dtc_dec.c:69`, `u_dtc_r16.c:82`) | The reference job's scratch allocation failure returned silently, and the verdict was computed from unwritten reference outputs. | FIXED `057412d`: the job records an OOM flag on the shared context; main checks it before any verdict. |
| M9 | `nq2_plusone.c:63`, `nq2_uconv.c:160`, `nq2_udec_conv.c:208` and `:220`, `pk_diag.c:10` | Nemo-side enumerations narrowed checkpoint shapes into int/uint32 fields with no ndim, zero, divisibility or range validation: division by zero, silent truncation, wrong row counts. (The Glimmer enumerations already validate and were the model.) | FIXED `057412d`: ndim ≥ 1, last dim in range, exact divisibility, quotient in range, checked before the casts in all five places. |
| M10 | `nq2_plusone.c:69,73,78` | Early returns after writers were begun left them un-aborted, stranding `.tmp` packs the next run would refuse to overwrite. | FIXED `057412d`: the post-begin error returns route through `pk_writer_abort` for every begun writer. |
| M11 | `nq2_uconv.c:216`, `:339` | Two unchecked callocs dereferenced unconditionally (lattice stats buffer, price-ladder array). | FIXED `057412d`. |
| M12 | `u_dtc_sgn.c:101`, `u_dtc_r16.c:111` | Payload buffers unchecked before `fread` (a failed allocation became a NULL write). | FIXED `057412d` (with H5). |
| M13 | `u_crt_audit.c:91-92,107,122-124` | Unvalidated `--rows 0`, `--vectors 0` or `--max-tensors 0` produced a vacuous "AUDIT: PASS". | FIXED `057412d`: values below 1 are refused at parse. |
| M14 | `nq2-quantize.c:355-356`, `nq2-dc.c:356-357`, `nq2-errprobe.c:213-214`, `nq2-streamtest.c:105-106` | `malloc` for tensor names immediately followed by `strcpy`, unchecked: a failed allocation is a NULL write in the loader. | FIXED `5ab6828`. |
| M15 | `nq2-dc.c:288-290`; `nq2-additive.c`, `nq2-correct.c`, `nq2-fused.c` `load_tensor` | Field searches ran to the end of the whole header buffer instead of the tensor's own object: a missing field silently borrowed the next tensor's value. In `nq2-dc` (an oracle tool) a crafted header could pass the span check with mismatched shape/offset pairs. | FIXED `5ab6828` for `nq2-dc` and the three line-verified `load_tensor` files: searches are bounded to the object's own brace-matched end. Sibling files sharing the lineage at grep level only are listed under Open items. |
| M16 | infer-family directory loader (`nq2-infer.c:347-350` and siblings) | Shape dims narrowed to int unchecked and the count product unguarded: a dim like 3,000,000,000 with a zero sibling produced a negative model geometry; `strtoull` also accepted a leading `-` and wrapped. | FIXED `5ab6828` in all four files (the loader block is shared): signs refused, dims bounded to the int fields, product overflow-guarded. |
| M17 | infer-family directory loader (`nq2-infer.c:308-382` and siblings) | A tensor entry missing `dtype`, `shape` or `data_offsets` was appended with defaults (dtype BF16, count 0, offset at the shard's header-length prefix) instead of refused. | FIXED `5ab6828` in all four files: found-flags tracked, incomplete entries rejected. |
| M18 | `littlenemo/src/loader.c` `nemo_load_f32` (`:245`) | Allocation size could wrap for non-f32 element sizes: the index guard proves `count * esz` fits (esz can be 2), then `count * 4` wrapped to a small allocation the conversion loop overflows. Reachable only with a sparse file of apparent size ~2^63, but the bound was unproven in exactly the flagged spot. | FIXED `5ab6828`: refuses `count > SIZE_MAX / sizeof(float)`. |
| M19 | `nq2-additive.c:191-192,241,243` and twins in `nq2-correct.c`, `nq2-fused.c`; `nq2-streamtest.c:121` | Error-path leaks in the `load_tensor` family (header buffer on short read; whichever of raw/out succeeded on OOM; both on short data read). Short-lived CLI tools, low impact, but the pattern is copied across files. | FIXED `5ab6828`. |

### Low (fixed unless noted)

- `pk1.h:367,369`: `pk_writer_end` freed `cfnv`/`sfnv` without NULLing them; a defensive `pk_writer_abort` after a successful end double-freed. FIXED `ae5e606` (end and abort now NULL all three).
- `u_conv.h:175-177`: `uc_from_pick` trusted CUDA-lane scale halves without the finiteness bound the CPU search enforces; a NaN-pattern half reached a float-to-int conversion (UB). FIXED `ae5e606`: a half of 0 or above `0x7bff` leaves that side at the caller's baseline.
- `u_dec.h:83`: `udec_add_t` could overflow int before its clamp for extreme `dt`. FIXED `ae5e606` (widened).
- `pk1.h:319`: `pk_writer_begin` dereferenced a NULL tensor name. FIXED `ae5e606`.
- `u_pack.h:147`, `u_dec.h:281`, `pk1.h:273`: 32-bit `size_t` truncation of validated 64-bit byte counts in the `*_read_tensor` helpers. FIXED `ae5e606` (refuse counts that do not survive the cast; no-op on 64-bit).
- `pk_thr.h:23`: partition math `N * t / nt` could overflow int64 for absurd `n`. FIXED `ae5e606` (same partition, overflow-free form).
- `nq2_glimmer_infer.c:157-159,174`: shard fd opened before the limit check (leaked on the "too many shards" return); header buffer leaked on the name-parse failure return. FIXED `fa501de`.
- `glimmer_tok.h:208-211`: unchecked `ftell` failure made the read size `(size_t)-1`. FIXED `fa501de`.
- `glimmer_tok.h:140-145`: malformed UTF-8 at the end of a vocab key read 1-2 bytes past a stack buffer. FIXED `fa501de` (continuation bytes checked present, in order, before consumption).
- `glimmer_tok.h:233-239`: duplicate vocab ids silently overwrote decode copies. FIXED `fa501de` (with H3).
- `littlenemo/src/nemo.c:67-69`: `obj_u64s` dereferenced one element past the object end after its whitespace skip (its `loader.c` twin has the check). FIXED `5ab6828`.
- `littlenemo/src/attn.c:28-30`: attention cache size product unvalidated. FIXED `5ab6828`, mirroring the mamba sibling's guard style.
- `nq2-merge-refine.c:69,92`: no upper bound on `nseg` (nemo_gpu caps at 4096); the alloc-failure return leaked the manifest FILE and the successful arrays. FIXED `5ab6828`.
- `accel/nemo_gpu.c` pack_open: the manifest-name early return leaked the segment array. FIXED `5ab6828` for that return; a single-fail-label refactor of the whole function is REPORTED (process-init hygiene, callers' teardown contract not fully verified).
- Test helpers: `pk_mk.c` and `mk_u.c` unchecked allocations and file opens, `mk_u.c`'s unvalidated bits argument (a `1u << b` shift for b ≥ 32 was UB), `pk_test.c`'s `copyf` unchecked malloc/fread. FIXED `057412d`.
- REPORTED, not fixed: remaining unchecked allocations in test programs (`u_dec_test.c`, `u12_test.c`, `u_conv_test.c`, `u_io_test.c` fixture writers); `pk_diag.c`'s NaN-share cosmetic print; `u_kmax.c:64`; `nq2_uconv_glimmer.c`'s exit-path leak (the surrounding allocation checks were verified present; the residual is process-lifetime hygiene); `model_load`/`validate` teardown leaks and `littlenemo` engine startup leaks (process exits on those paths); the signed header casts at `nq2_glimmer_infer.c:196,324,341` (verified not exploitable: the wrapped values cannot equal the expected dimensions, so `wmat_open` rejects them; M3's span check now also guards the checkpoint side); `littlenemo/src/mamba.c:74`'s theoretical int overflow (public-API misuse only; the engine passes constants).

### Known-context item, verified benign

The `-Wformat-truncation` warning at `nq2_glimmer_infer.c:174` (and its siblings
at `:158`, `:163`, `:165`): `snprintf` into the 512-byte `why` buffer bounds the
write and always NUL-terminates; `why` is used only as a `%s` diagnostic. Worst
case is a truncated error message. Not a defect. The `-Wmisleading-indentation`
warnings at `:454-460` are likewise sound logic in fragile style.

---

## Checked and found sound (coverage summary)

- `ud_open` / `pk_open` header validation (the model `up_open` now follows):
  count caps cross-checked against file size, name rules, group-table agreement,
  exact byte-count formulas, overflow-safe offset ordering, totals, exact EOF.
- The f16 conversions, quantizer float-to-int discipline (clamp in the float
  domain first, or ratios bounded by construction), and every bit-stream
  packing bound in the three header families, including the 12-bit stream's
  conditional third byte.
- `pk_fmt_init`/`pk_fmt_parse` parameter whitelisting; `u_crt.h`'s CRT bounds;
  `u_conv.h`'s search core; `pk_thr.h`'s thread clamping and inline fallback.
- The DTC lanes' index math (group counts and byte counts re-derived from the
  shape at every consumer), converter output discipline (never overwrite,
  `.tmp` + rename, abort removes the temp), and the Glimmer enumeration's
  shape validation in `nq2_udec_conv`/`nq2_uconv_glimmer`.
- The engine's `wmat_open` shape gating, `wcache_load` full-length pread
  checks, attention/KV bounds under the callers' invariants, softmax,
  tokenizer BPE/split bounds, `load_norm`'s exact count check,
  `pack_peek_flags`, and `validate`'s global swap discipline.
- `littlenemo/src/loader.c` (the strongest parser in the tree), `json.c`,
  `tokenizer.c`, `forward.c`, `pool.c`, and the engine's splitter/chat logic.
- `nq2-run.c` and `nq2-audit.c` pack geometry validation; `nq2-infer.c`'s
  packed paths other than H7; `nq2-quantize.c`'s span validation;
  `accel/src/accel_core.c` geometry caps; `nemo_gpu.c`'s pack_open checks
  other than the noted leak.

**Not covered:** the CUDA/Vulkan/OpenCL backends and kernel-string headers
(no toolchain or device on this bench; grep-level only), `main/accel` beyond
`pack_open`/`up_pq2` and spot checks, littlenemo tests/expand/gui, all Python
and shell scripts, and `nq2-infer.c`'s compute loops beyond geometry
derivation. The grep-level `load_tensor` siblings (`nq2-dc-adv.c`,
`nq2-entries.c`, `nq2-framed.c`, `nq2-hadamard.c`, `nq2-pq.c`, `nq2-rpq.c`,
`nq2-tensorstat.c`) share M15's lineage but were not line-verified.

---

## Verification

- `make check` (plusone) green after every fix batch and at the end:
  `u_conv_test` 72,108/0 and `pk_test` 1,404/0 baselines unchanged; UDEC8/12/16
  and U12 unit batteries pass; Split DTC parity (UDEC12, UDEC16, U12) and the
  plus-one DTC batteries pass with their pre-fix output hashes.
- Real packs through the hardened readers: `pk_check` OK on all three Glimmer
  packs: U8 (generation `d425c0ea47f63b1e`, 418 tensors, 28,288,643,840 bytes),
  U6 (generation `9756842783d5f7fb`, 418 tensors, 21,325,296,384 bytes), and
  UDEC12 (generation `96e6721a9fe5d7d4`, 418 tensors, 42,215,338,752 bytes).
- Engine rebuilt from the fixed sources: tokenizer load verified live
  (200,000 vocab, 439,802 merges, encode/decode round trip correct); the
  UDEC12 validate re-run against the fully fixed engine gives **first-token
  agreement 5/5** with logit cos / rel L2 identical to the pre-fix battery to
  all printed digits (0.999953/0.0097, 0.999989/0.0059, 0.999994/0.0038,
  0.999997/0.0029, 0.999994/0.0036), 418/418 tensors from the pack.
- Every edited file outside the plusone suite passes a syntax compile
  (`cc -fsyntax-only`) in its include context; the engine builds with no new
  warnings beyond the pre-existing benign classes named above.

## Open items for JD's decision

1. **Deep check at engine load.** The engine opens packs with `up_open` /
   `ud_open` but never runs the deep check, so the generation hash and scale
   finiteness are unverified at inference time: a pack with NaN/Inf f16
   scales loads and quietly produces NaN logits. Running it costs a full
   payload read at load. Policy call, not a defect fix.
2. **Tokenizer table size.** The maps are fixed at 2^19 slots with the new
   7/8 insert cap (458,752). The current tokenizer uses 439,802 merges, so
   headroom is ~19k entries; a larger future tokenizer now refuses cleanly
   instead of hanging. Growing or resizing tables is a design change.
3. **Grep-level `load_tensor` siblings** (listed under Not covered): a
   line-verified fix sweep, in the same pattern as M15, is recommended
   before any of them is trusted as an oracle.
4. **GPU backends** (CUDA/Vulkan/OpenCL) were out of reach of this bench.
   A review pass on the workstation, where they compile and run, is the
   natural follow-up.
