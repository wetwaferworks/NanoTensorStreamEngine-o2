# Admission boundary audit, standing inventory (Crew G, 2026-12-10)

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
