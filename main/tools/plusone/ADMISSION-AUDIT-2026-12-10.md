# The pack admission contract — standing architectural contract

**Status: STANDING CONTRACT.** This document began as Crew G's
admission-boundary audit and standing inventory of 2026-12-10 (Part I,
kept intact and dated below). Crew L (admission boundary permanence)
promoted it to the maintained architectural contract on 2026-12-10
under the Second Integration and Release Hardening Directive, section 4
(Gizmo; authorized in full by JD the same day). Part II, appended after
the audit record, states the boundary rule normatively, records the
post-audit sweep and its one new finding, and gives the audit procedure
every future pack consumer and quantization entry point must pass
before it ships. When this document and the code disagree, treat the
code as wrong until proven otherwise: fix the code, or amend this
contract in the same commit that changes the boundary, with the reason
recorded.

The permanent regression suite for this contract is
`nt_admission_test.c` in this directory, wired into `make check` by the
plusone Makefile (Crew L). It re-runs every hostile demonstration in
Part I as a named case with a valid-control twin, plus the token,
ordering, and container-gate proofs of Part II.

---

# Part I — Admission boundary audit, standing inventory (Crew G, 2026-12-10)

Scope: the three .nq2 v3 pack families in this directory (uniform flags 8 in u_pack.h,
UDEC flags 32 in u_dec.h, plus-one flags 16 in pk1.h) and every production consumer of
them under main/. The older NanoQuatTwo format (main/tools/nq2-infer.c, nq2-run.c) and
safetensors checkpoint loading (littlenemo/src/loader.c) are outside this boundary;
checkpoint data reaches the quantizers only through the writer tools listed below.
Test batteries are not call sites. This document is the standing record required by
section 2 of the Integration and Verification Directive: every unchecked production
interface, its preconditions, and the call sites that rely on it.

## The boundary

* Checked layer (Crew A): u_dec_checked.h: ud_quant_row_checked, udec_encode_checked,
  ud_decode_row_checked, ud_validate_payload, ud_payload_token, ud_admit_pack,
  ud_admission_intact.
* Container gate (Crew D): nt_pack_verify.h: nt_pack_admit (families 8 and 32),
  nt_pack_verify_strict.
* The plus-one family (16) is not covered by nt_pack_admit; its admission composition
  is pk_open + pk_deep_check, as pk_check.c performs it.
* The family open calls (ud_open, up_open, pk_open) validate header and tables only.
  They are NOT admission. Any payload use requires the family's deep check
  (ud_deep_check, up_deep_check, pk_deep_check), which validates code ranges, scale
  finiteness, and the generation hash over the payload.

## Unchecked interfaces and their preconditions

"Documented in-source" means the precondition already stands in the family header.
"Documented here" means this audit is its first written statement; the interface is
retained unchecked on the strength of the relying call sites listed.

### u_dec.h (UDEC family)
* udec_quant_row, udec12_quant_row, udec16_quant_row, ud_quant_row.
  Precondition: all n inputs finite; width one of 8, 12, 16 where taken.
  Documented in-source (Crew A note in u_dec.h). Relying call sites: the writer
  tools, each gating rows with ud_row_ok first (nq2_udec_conv.c); the checked
  wrapper ud_quant_row_checked for untrusted data.
* udec_decode_row, udec12_decode_row, udec16_decode_row, ud_decode_row.
  Precondition: codes and scales come from an admitted payload (the family's deep
  check passed on the pack they were read from) or from a trusted writer in the
  same process; scales finite. Documented here. Relying call sites: u_dtc_dec.c,
  nq2_glimmer_infer.c, nq2_glimmer_live.c, pk_mixstat.c (all admitted at load
  since this audit), and the test batteries.
* ud_open. Header and table validation only; not admission (see above).
* udec12_put (overwrite-safe) and udec12_put_or (OR contract: destination group
  bytes zeroed first). Both documented in-source.

### u_pack.h (uniform family)
* up_quant_row. Precondition: caller refuses non-finite rows first (up_row_ok).
  Documented in-source. Relying call sites: nq2_uconv.c, nq2_uconv_glimmer.c,
  both gating with up_row_ok.
* up_decode_row. Precondition: as the UDEC decode rows (admitted payload or
  trusted in-process writer). Documented here. Relying call sites:
  nq2_glimmer_infer.c, nq2_glimmer_live.c, pk_mixstat.c, nq2_udec_conv.c
  (--from-pack), littlenemo consumers through nn_u8.c (all admitted at load
  since this audit).
* up_open. Header and table validation only; pair with up_deep_check.
* up_put. OR contract (destination zeroed first), documented in-source.

### pk1.h (plus-one family)
* pk_quant_row. Precondition: the caller refuses non-finite rows (pk_row_ok).
  Documented in-source. Relying call sites: nq2_plusone.c, o2mid/pk_mconv.c,
  pk_lane3.c, pk_diag.c (all gating with pk_row_ok since this audit).
* pk_decode_row. Precondition: as above (admitted payload or trusted writer).
  Documented here. Relying call sites: pk_dtc.c, pk_mixstat.c (admitted at
  load since this audit).
* pk_open. Header and table validation only; pair with pk_deep_check.

## Production call-site classifications

ADMITTED: the boundary is enforced at the site. EXPOSED (fixed): untrusted data
reached an unchecked entry point without admission; demonstrated by a hostile-input
probe through the production path and fixed in this audit by adding the family's
deep check (or the family's row gate) at the site. INTERNAL-SAFE: a trusted
internal producer establishes the precondition; the establishing call is named.

### Pack consumption
* pk_check.c: ADMITTED. It is the gate: open + deep check for all three families.
* u_dtc_dec.c: EXPOSED (fixed). ud_open only; the Split DTC lanes index tables by
  raw code (NC = 2*hmax+1 entries), so code 255 in a UDEC8 pack read 224 bytes past
  the 199-entry sign table (AddressSanitizer heap-buffer-overflow at
  u_dtc_dec.c:65); UDEC12 code 4095 likewise. Fixed: ud_deep_check after ud_open.
* pk_dtc.c: EXPOSED (fixed). pk_open only; an f16 Inf scale was consumed and the
  lanes reported PASS on corrupted outputs. Fixed: pk_deep_check after pk_open.
* u_dtc_sgn.c: EXPOSED (fixed). up_open only; an f16 NaN scale likewise.
  Fixed: up_deep_check after up_open.
* u_dtc_r16.c: EXPOSED (fixed). up_open only; an f16 Inf scale likewise.
  Fixed: up_deep_check after up_open.
* pk_mixstat.c: EXPOSED (fixed). up_open / pk_open only, raw payload reads; an
  Inf scale produced an inf error statistic and exit 0. Fixed: the family's deep
  check after each open.
* nq2_udec_conv.c --from-pack: EXPOSED (fixed). up_open only; a pack whose
  generation hash proves it changed after writing was converted into a fresh
  UDEC pack. Fixed: up_deep_check after up_open. (Its checkpoint write side was
  already guarded by ud_row_ok.)
* littlenemo/src/nn_u8.c, nemo_u8pack_open: EXPOSED (fixed). up_open plus its own
  bounds re-validation, no deep check; a NaN-scale pack opened and the engine dot
  produced NaN outputs. Fixed: up_deep_check after the bits check. Establishing
  call for all engine consumers (nemo_u8pack_fetch, nemo_linear_u8_rows).
* tools/nq2_glimmer_infer.c, model_load: EXPOSED (fixed). ud_open / up_open only;
  a pack holding code 255 (UDEC8) loaded identically to a valid pack.
  Fixed: ud_deep_check / up_deep_check after the opens.
* tools/nq2_glimmer_live.c, model_load: EXPOSED (fixed). up_open only; a
  NaN-scale pack loaded identically to a valid pack. Fixed: up_deep_check after
  up_open. The accel GPU stream path consumes the pack this function opens, so
  this one fix point covers it.
* o2mid/pk_mconv.c --verify-against: INTERNAL-SAFE. pk_open + pk_read_tensor +
  memcmp only; payload bytes are compared, never decoded or computed from, so a
  mutated pack can only change the verdict to "differ".
* u_dtc_exp.c: INTERNAL-SAFE. Self-described experimental harness; generates its
  own data in-process, takes no pack input.

### Quantization (external float data in)
* nq2_plusone.c: guarded by pk_row_ok per row, refuses the run. ADMITTED-equivalent.
* nq2_udec_conv.c (checkpoint side): guarded by ud_row_ok. ADMITTED-equivalent.
* nq2_uconv.c, nq2_uconv_glimmer.c: guarded by up_row_ok. ADMITTED-equivalent.
* o2mid/pk_mconv.c, pk_lane3.c: guarded by pk_row_ok. ADMITTED-equivalent.
* pk_diag.c: EXPOSED (fixed). Called pk_quant_row with no pk_row_ok gate on
  checkpoint data; a bf16 NaN in the tensor reached the (int) cast inside
  pk_quant_row (clang UBSan: pk1.h:181, nan outside the range of int) and an
  out-of-bounds bin index downstream (GCC UBSan: pk_diag.c:22). Fixed: pk_row_ok
  refusal per row, mirroring every sibling writer.
* mk_u.c, pk_mk.c: INTERNAL-SAFE. Synthetic data from an internal PRNG, finite by
  construction; self-described test helpers. (Noted, outside this audit's remit:
  mk_u's hand-laid header does not pass up_open; it is a smoke fixture, not a
  writer of admitted packs.)

### Examined, no production call site yet
* nt_layers.h, nt_policy.h, u_cback.h: users so far are tests and benches only.
* tools/glimmer_reader.c: raw byte-range I/O for the GPU stream; moves bytes for
  ranges computed from an already-opened pack, not a format consumer.
* accel/: no pack opening anywhere; consumes live's opened (now admitted) pack.

## Cost note
Admission at load is one full payload pass (the deep check). That is the boundary's
documented design (ud_admit_pack is open + deep check). The engine and inference
loads (nn_u8.c, nq2_glimmer_infer.c, nq2_glimmer_live.c) now pay it once per pack
open; every other fixed site is a batch tool where the pass is negligible.

---

# Part II — The standing contract (Crew L, 2026-12-10)

## II.1 The rule, normatively

1. **Admission before use.** No production code path may decode,
   execute, convert, measure, or otherwise consume the payload of a
   pack file it has not first admitted through the family admission
   procedure of Part I: the family `*_open` followed by the family
   deep check, or `ud_admit_pack`, or `nt_pack_admit` where it covers
   the family. Header parsing alone admits nothing.
2. **Finite inputs only.** No quantization entry point may accept a
   non-finite weight. Every row that enters a quantizer from external
   data passes the family's row gate (`ud_row_ok`, `up_row_ok`,
   `pk_row_ok`) or the checked interface (`ud_quant_row_checked`,
   `udec_encode_checked`), and a refusal leaves no partial output
   behind.
3. **Validation precedes minting.** No transformation may produce a
   new trusted pack from input it has not validated: pack-to-pack
   conversion admits the source pack first; checkpoint-to-pack
   conversion refuses non-finite checkpoint weights before any output
   file is written. A refused run leaves no output artifact.
4. **Admission is point-in-time.** A consumer that holds a pack across
   any interval in which the file or the payload buffers could change
   must re-verify before relying on the payload:
   `ud_admission_intact` for an admitted file, `ud_payload_token_intact`
   for an in-memory payload. A check performed once does not cover a
   payload mutated afterwards.
5. **Every new consumer passes the audit of II.4 before it ships**,
   and the hostile-input battery gains a case and a valid-control twin
   for it in the same commit.

## II.2 Inventory deltas since the audit

Part I's inventory stands. The Crew L sweep re-ran its method over the
composed tree (Crew H's execution policy and Crew I's sfmt 2 format
code landed after the audit) and records these additions:

* **`nt_exec.h` (Crew H, new): precondition added to Part I's
  inventory.** The backend-policy layer opens no files and admits
  nothing itself; its kernels (`ntx_gemv_udec` and family) consume
  caller-supplied in-memory codes and scales. Precondition: the caller
  read them from an admitted pack. Its only pack-touching user in
  this tree is `nt_exec_test`, a battery, which follows the
  caller-admits pattern (`ud_open` + `ud_read_tensor` on a
  caller-supplied path, skipped when absent). No production call site
  yet; when one appears it is audited under II.4 like any other.
* **`ud_read_tensor_f32` (Crew I):** the sfmt 2 tensor reader carries
  the same precondition as the other `*_read_tensor` calls (admitted
  pack, unmutated since). In this tree its only users are the format
  battery and `u_dec.h` itself; no production lane consumes sfmt 2
  payloads here yet.
* **`nq2_uconv.c --verify-against`: INTERNAL-SAFE (newly itemized).**
  `up_find` plus byte comparison only; payload bytes are compared,
  never decoded or computed from.
* **`nq2-merge-refine.c`: out of scope (newly itemized).** It defines
  its own static reader for the older PQ format family that Part I
  scoped out, and verifies the base pack's generation digest before
  publishing. If those formats re-enter production, they enter
  through II.4 first.

## II.3 The sweep's one new EXPOSED site, fixed

* **`u_crt_audit.c`: EXPOSED (fixed by Crew L).** The audit inventory
  predates this tool's payload use: it opened its target pack with
  `up_open` and no deep check. Demonstration (Crew L): the U8 fixture
  with one payload code byte flipped (file offset 266, XOR 0x01) was
  refused by `pk_check` ("generation hash mismatch: header
  4909c4fbf173fe32, content 7fc95fb74f33e90b") while the pre-fix tool
  reported `AUDIT: PASS`, exit 0 — an audit tool certifying a mutated
  pack. Its per-row representability gate did refuse non-finite
  scales, so the unguarded class was provenance, not values. Fixed
  with the Part I pattern (a load-time deep-check addition, inside
  this directive's remit): `up_deep_check` after `up_open`, with the
  tensor table freed on the refusal path and at normal exit. The
  battery's L1 cases pin all three behaviours (mutated pack refused
  by hash, NaN-scale pack refused at load, valid pack
  `AUDIT: PASS`), and the fixed tool is ASan+UBSan clean on valid
  and hostile runs.

Everything else the sweep reached was already classified in Part I or
itemized in II.2; no other EXPOSED site was found. Crew K's sfmt 2
lane wiring was not present in this tree at sweep time; when it lands
it is a new consumer under II.4 like any other.

## II.4 The audit procedure for a future consumer or entry point

A crew adding or changing any production consumer of pack payloads, or
any quantization entry point, executes this checklist mechanically and
records the result in the commit message:

1. **Find the opens.** Grep the tree for `ud_open`, `up_open`,
   `pk_open`, `nemo_u8pack_open`, `nemo_glim4pack_open`, and every
   `*_read_tensor` / `ud_read_tensor_f32` call. Every hit is in scope,
   including ones that "only" read geometry.
2. **Name the admission.** For each hit, name the admission call that
   precedes the first payload use on every path, including error
   paths. If none exists, the site is EXPOSED; fix it (the Part I
   pattern) or escalate before anything else ships.
3. **Name the finite check.** For each quantization entry point (every
   caller of a `*_quant_row*` or `*_encode*` function), name the row
   gate or checked wrapper that guards its external inputs.
4. **Name the ordering.** For each site that writes a pack or a
   manifest, name the validation that completes before the first
   output write, and confirm a refused run leaves no artifact.
5. **Probe it.** Build the tool; run it against (a) a pack with an
   out-of-range code for its family and width, (b) a pack with a NaN
   scale, (c) a pack with one payload byte flipped inside the legal
   range (only the generation hash can catch it), and (d) for a
   quantization entry point, a checkpoint with a NaN weight. Refusal
   with a named reason, before any output, is required in every case;
   run the valid control and confirm unchanged acceptance.
6. **Pin it in the battery.** Add the hostile cases and their
   valid-control twins to `nt_admission_test.c`, confirm `make check`
   is green from a clean build (this Makefile's rules do not depend on
   headers; incremental builds are not evidence), and confirm the
   generation hashes are unchanged.
7. **Record it.** Add the site to this contract (Part I's inventory
   form, or a dated delta in Part II) in the same commit.

## II.5 Seams (documented, not redesigned)

* **sfmt 2 in-memory payloads.** `ud_validate_payload` is
  binary16-typed (Crew I's documented seam): handed an sfmt 2 payload
  it refuses on byte counts — the safe direction, but a refusal, not
  a validation. The contract's rule: in-memory sfmt 2 payloads are
  validated with `ud_check_tensor_sfmt`, never with
  `ud_validate_payload`. The file-facing boundary covers sfmt 2
  fully: `ud_admit_pack` / `ud_deep_check` validate binary32 scales
  with the same legality rules (finite, non-negative including the
  negative-zero rule, code range, padding and zero-scale rules), and
  the battery pins sfmt 2 admission, mutation invalidation, and
  minting order alongside sfmt 1.
* **Container gate coverage** (restated from Part I): `nt_pack_admit`
  covers families 8 and 32; the plus-one family's admission is the
  composition `pk_open` + `pk_deep_check`, as `pk_check` performs it.
  The battery pins that composition at `pk_check`.
* **Header padding.** The generation hash covers header fields and
  payload, not the zero padding between them, by design (writers zero
  it; readers ignore it). `nt_pack_verify_strict` is the audit-grade
  tripwire for a nonzero padding byte; it is not the admission gate,
  and a padding mutation must not change admission. The battery pins
  both directions.
* **Crew E's contract suites** still report 16 by-design failures at
  the unchecked layer (carried from the second integration): the
  contracts live in the checked layer, where the battery's probes
  verify them. The suites are evidence about the layer boundary, not
  about the boundary's strength.

## II.6 Permanence evidence (Crew L, 2026-12-10)

* `nt_admission_test`: 77 checks, 0 failures — run standalone, inside
  `make check` from a clean build, and under ASan+UBSan. It covers
  D1–D6 and D8–D11 as consumer cases with valid controls and D7 as
  the from-pack ordering proofs, the sfmt 2 variants (mutated payload,
  non-finite binary32 scale, invalid shape at open), the admission
  and token invalidation proofs (file and in-memory; code and scale
  mutations; sfmt 1 and sfmt 2), the checked-quantization refusals
  (NaN and Inf refused by name, no partial output, checked output
  byte-identical to the fast path on valid input), the container gate
  and strict padding tripwire, and eight minting-order proofs (seven
  minting paths, the from-pack path in both scale formats), each
  asserting no output artifact survives a refused run.
* Full `make check` from a clean build on the Crew L branch: exit 0,
  every battery green, generation hashes unchanged (UDEC12
  `30f45b3c45807509`, UDEC16 `5bdff4f9d8653be0`, U12
  `0490f8e5e2729955`).
* The fixed `u_crt_audit` is ASan+UBSan clean on valid and hostile
  inputs.

## Crew M delta (2026-12-10): uniform U16 added; U12 verified

Recorded under the standing contract's audit procedure (Part II, II.4; the delta is stated in its form).

* New quantization entry point: the uniform family at width 16 (U16, 65535
  levels, qmax 32767, aligned little-endian 2-byte codes, 16.125 bpw).
  up_quant_row's precondition is unchanged (caller refuses non-finite rows
  first, up_row_ok); the relying call sites are the same writers, extended:
  nq2_uconv.c and nq2_uconv_glimmer.c now accept --bits 16 (their shared
  validator uc_check in u_conv.h likewise), and mk_u.c accepts 16 for smoke
  fixtures. nq2_udec_conv.c --from-pack consumes U16 packs through up_open +
  up_deep_check, as it does every uniform width.
* Hazard closed in the same commit: up_put / up_get previously dispatched
  widths 8 / 4 / 12 explicitly and let every other width fall through to the
  6-bit stream, so width 16 reaching the packer directly would have silently
  mis-packed (up_open's width set was the only guard). Every supported width
  now has an explicit branch; an unsupported width writes nothing and reads
  0. up_open's width set is {4, 6, 8, 12, 16}; hand-laid headers claiming
  bits 10 or 24 are refused ("inconsistent uniform header"), as is a bits-16
  header with a wrong qmax — all pinned in u_wide_test.c.
* Admission: nt_pack_admit / nt_pack_verify_strict (family 8) cover U16
  through up_open + up_deep_check with no gate change; the battery proves
  admit + strict on synthetic U12 and U16 packs and refusal of payload-
  flipped copies at both widths. pk_check accepts both (it names the U16
  pack "U16" in its OK line).
* Battery cases in the same commit, per clause 5: u_wide_test.c, wired into
  make check (stream, quantizer, requantization convergence, near-zero,
  container + admission, invalid widths, code-0 refusal, storage accounting,
  and the Qwen3 fidelity cross-check when the fidelity crew's extracts are
  passed). U12's cases join U16's there; u12_test.c already covered U12's
  stream and quantizer.
* Fidelity note for the record: U16 with binary16 group scales measures
  ~5-6x WORSE rel L2 than UDEC16 on the Qwen3 extracts (5.9e-4 / 4.9e-4 vs
  9.5e-5), not 3.28x better as the levels ratio naively predicts: its scales
  (groupmax / 32767) sit in the binary16 subnormal range at ordinary weight
  magnitudes (mean |sd/s - 1| ~ 0.5%), and in the ~50% of groups where the
  stored scale rounds down, the group maximum clamps at qmax and carries
  that error alone. The format is bit-faithful to the family recipe,
  weakness included; see u_wide_test.c section 6 and Crew M's report.
## II.7 Crew O delta (2026-12-10): the aligned representation

Under the Release Candidate Directive section 2, `u_aligned.h` adds a
new representation of UDEC payloads (the lossless aligned-count
widening) and three new consumers, classified under II.4 in the same
commit that ships them:

* **`ua_convert_pack` (u_aligned.h): ADMITTED.** A pack consumer: it
  performs the family admission (`ud_open` + `ud_deep_check`, the
  Part I pattern) before reading any payload, and converts only the
  admitted tensor. A refused pack converts nothing; the output object
  is left zeroed, so no partial aligned artifact exists (II.1.1,
  II.1.3's ordering in in-memory form).
* **`ua_convert` (u_aligned.h): INTERNAL-SAFE.** The in-memory
  converter the pack form is built on; its establishing precondition
  is the caller-admits pattern of `nt_exec.h` (II.2): the payload
  comes from an admitted pack or a trusted in-process writer. It
  validates geometry, width, and scale format before touching the
  payload and refuses an unsupported width or scale format by name.
* **`ua_gemv`, `ua_gemv_repr`, and the `ua_fixp_gemv_*` lanes
  (u_aligned.h): INTERNAL-SAFE.** They open no files and consume only
  the converted representation produced by the admitted converter.
  Every execution validates the object's structure (magic, declared
  buffer lengths against the geometry, width and sfmt tags) and
  refuses a truncated or inconsistent descriptor by name, writing
  nothing. The representation's lifetime rule is II.1.4 applied to a
  derived object: the converter seals the object with an FNV-1a
  digest at conversion, the buffers are immutable thereafter, and a
  holder re-verifies with `ua_intact()` after any interval in which
  they could have changed.

The hostile cases and their valid-control twins for these consumers
are pinned in `u_aligned_test.c`, wired into `make check` in the same
commit: a payload byte flip (refused at admission on the generation
hash), a NaN binary32 scale, an out-of-range code with the generation
recomputed, an unsupported sfmt field (each with the output object
verified zeroed), a truncated aligned descriptor refused at use with
the output sentinel untouched, digest-seal mutation detection on both
buffers, and representation-selection refusals (a nonexistent
representation; an aligned object presented against a different
tensor's width, format, or geometry). The cases live in the
representation's own battery rather than `nt_admission_test.c`
because they exercise the converted object's descriptor and seal,
which the pack-level suite has no fixture for; the pack-level
refusals duplicate this contract's hostile classes against the new
consumer, per II.4 step 5.

## II.8 Crew Q delta (2026-12-10): uniform binary32 scales (sfmt 2)

Under Gizmo's Post-Integration Performance and Platform Expansion
Directive section 1, the uniform family gains a second scale format,
sfmt 2 (binary32 group scales, `u_pack.h`), specified and implemented
from Crew P's research variant (branch research-p-uscale). The new
entry points are classified under II.4 in the same commit that ships
them:

* **Admission: no gate change.** `nt_pack_admit` /
  `nt_pack_verify_strict` (family 8) cover sfmt 2 through the existing
  pair `up_open` + `up_deep_check`: `up_open` dispatches on the sfmt
  slot (1 and 2 accepted, any other value refused by name) and
  requires each tensor's scale byte count to match the declared
  format, so a header/payload format mismatch is refused on byte
  counts, never reinterpreted; `up_deep_check` validates the payload
  through `up_check_tensor_sfmt`, which carries the sfmt 1 legality
  rules across formats (finite; non-negative by the sign bit, so
  negative zero counts as negative; zero-scale groups all zero code;
  padding zero code; code 0 refused), and hashes the raw scale
  payload, so a flipped scale byte fails on the generation hash.
  sfmt 2 packs are therefore admitted at sfmt 1 rigor with no change
  to either gate.
* **`up_quant_row_f32` (u_pack.h): unchecked interface, the family's
  documented precondition.** Caller refuses non-finite rows first
  (`up_row_ok`), exactly as `up_quant_row`. Relying call sites:
  `mk_u.c` (synthetic finite data it generates itself) and the
  battery. The recipe converters (`nq2_uconv.c`,
  `nq2_uconv_glimmer.c`) do NOT gain an sfmt option in this pass:
  their scale search (u_conv.h) is defined over the binary16 lattice
  (only scales binary16 holds exactly are candidates), so a storage
  flag there would change quantization semantics, not storage; the
  plain-recipe row quantizer is the sfmt 2 minting route.
* **`up_decode_row_f32` (u_pack.h): unchecked interface.**
  Precondition as the family's decode rows: codes and scales come
  from an admitted payload or a trusted writer in the same process;
  scales finite.
* **`up_read_tensor_raw` / `up_read_tensor_f32` (u_pack.h):
  readers over an `up_open`-validated pack handle**, the same
  standing as `up_read_tensor` (payload legality is the deep check's,
  enforced by the gates above). The binary16 typed read
  `up_read_tensor` now refuses an sfmt 2 pack (-1) rather than
  reinterpret its payload; `up_read_tensor_f32` serves either format,
  widening sfmt 1 scales exactly through `up_h2f`.
* **`uf_fixp_gemv`, `uf_fixp_gemv_f32` and their raw forms
  (u_ufixp.h): INTERNAL-SAFE.** The uniform fixed-point lane (Crew
  N's design, production form here): it opens no files and consumes
  only payloads its caller admitted, under the decode rows'
  precondition. The checked entries enforce the lane's own safety
  envelope themselves (exact `__int128` predicate; refusal writes
  nothing), and the scale enters only at the per-group fold, so the
  binary32 entry fed an sfmt 1 pack's widened scales is bit-identical
  to the binary16 entry on the same codes (battery-pinned).
* **`mk_u.c`: writer, opt-in.** Gains an optional SFMT argument
  (default 1; the default output is byte-identical to before). With
  SFMT 2 it mints through `up_quant_row_f32`.

Battery cases in the same commit, per clause 5: `u_uscale_test.c`,
wired into `make check` (container discipline at both widths:
admission + strict on sfmt 2 packs, round-trip memcmp, binary16-
reader refusal, header/payload mismatch and sfmt 3 refusals by name,
flipped scale byte on the generation hash, the writers' non-finite
gate, measured storage; matched fidelity against Crew P's published
figures; requantization convergence; the scale classes; fixed-point
compatibility at both widths and formats). The sfmt 1 generations in
that battery are Crew M's recorded values, pinning that the
production format did not move.

## II.9 Crew A2 delta (2026-12-11): the admit-once verified-pack handle

Under Gizmo's Morning Technical Disposition items A3 and A4,
`u_aligned.h` gains the admit-once verified-pack handle (`ua_vpack`)
and batch conversion. The new entry points are classified under II.4
in the same commit that ships them:

* **`ua_vp_admit` (u_aligned.h): ADMITTED - it is the admission.**
  It runs the family's gate unchanged (`ud_open` + `ud_deep_check`,
  the Part I pattern), exactly once, and issues the handle only after
  both succeed; the file's size and mtime are recorded before the
  open and after the deep check and must agree at both reads. A
  refused pack yields no handle (the output struct is left zeroed).
  No admission check is weakened: the deep check still runs, once.
* **`ua_vp_convert` / `ua_convert_batch` (u_aligned.h):
  INTERNAL-SAFE under the handle precondition.** The handle is the
  admission evidence: its provenance (generation hash, file size,
  mtime, issue serial, path) is sealed at issue, and every call
  re-validates the seal, cross-checks the embedded descriptor
  against it, and re-stats the file - a pack file changed after
  admission is refused (UA_ERR_CHANGED) rather than converted from
  unverified bytes (II.1.4's point-in-time rule, made mechanical).
  Payloads are read through the admitted descriptor
  (`ud_read_tensor_raw`) and widened in memory (`ua_convert`): the
  admit-once / widen-in-memory split. No call re-runs admission;
  `ua_admission_count()` counts this module's admissions so the
  property is provable by call counting.
* **`ua_convert_pack` (u_aligned.h): ADMITTED, unchanged in
  behavior.** It is now the compatibility wrapper over the handle
  (admit, convert one tensor, close) and pays one admission per
  call, as it always has; multi-tensor callers hold a handle.

Battery cases in the same commit, per clause 5: `u_admit_test.c`,
wired into `make check` (admit-once by call counting; batch output
byte-identical to the handle, legacy and in-memory paths at sfmt 1
and sfmt 2; seal, forgery and freshness refusals with valid-control
twins; modification after verification refused UA_ERR_CHANGED;
batch accounting reconciled).
