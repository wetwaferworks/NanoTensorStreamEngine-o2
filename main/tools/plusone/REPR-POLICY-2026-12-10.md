# Representation Policy — Specification (Crew R, research)

**Authority:** Post-Integration Performance and Platform Expansion
Directive (Gizmo, 2026-12-10), §2. Authorized in full by JD,
2026-12-10. **Status: research prototype.** This policy *recommends*;
it does not select for production. Persistent alignment remains
explicitly selectable until the graduation criteria in §7 of this
document are met. Shipping behavior is unchanged: `nt_exec`'s AUTO has
no representation dimension, and `ua_gemv_repr` takes the caller's
explicit `UA_REPR_*` argument on every call.

Implementation: `nt_repr_policy.h` (beside `nt_exec.h` /
`u_aligned.h`). Battery: `nt_repr_policy_test.c`. Evaluation:
`nt_repr_eval.c`.

## 1. The choices

Three independent runtime representations of one UDEC tensor:

| Choice | Execution form | Conversion | Extra residency |
|---|---|---|---|
| `RP_PACKED` | packed store via the dispatched production lane (`cb_fixp_gemv_auto`) | none | none |
| `RP_TRANSIENT` | packed store via the scalar transient-tile form (`cb_fixp_gemv`: per-group 256 B stack tile) | none | 256 B × threads |
| `RP_ALIGNED` | Crew O's persistent widening (`ua_convert` → `ua_fixp_gemv_auto`) | one-time, per weight | aligned object (see §3) |

The three differ in encoding and cost only. ALIGNED's outputs are
bit-identical to the packed lane's (Crew O's memcmp proof); TRANSIENT
is the packed lane's own scalar form. No choice changes arithmetic,
fidelity, or determinism class.

## 2. Inputs

Per tensor, all explicit (the policy reads nothing from the
environment):

- Identity/geometry: `bits` ∈ {8, 12, 16}, `sfmt` ∈ {1, 2},
  `rows`, `cols`.
- Session shape: `expected_tokens` T (decode sweeps),
  `prefill_passes` P (batched sweeps).
- Memory: `memory_ceiling` (bytes; `UINT64_MAX` = unconstrained),
  `reserved_headroom` (bytes the caller reserves for activation
  buffers, KV-cache growth over the session, and runtime reserve —
  computed by the caller, printed with every decision, never
  estimated silently by the policy), `pack_remains_resident`
  (1 = cache semantics: the admitted pack stays and the aligned
  object is additional; 0 = the pack is dropped after conversion),
  `nthreads` (transient-tile auxiliary accounting).
- Calibration: `rp_costs` — measured cycles/weight for each form,
  decode and batched, plus the one-time conversion rate. Supplied by
  the caller from measurement on the target bench class; the header
  carries presets from Crew N's and Crew O's 2026-12-10 figures, and
  `nt_repr_eval.c` re-measures them (see §6).
- Mode: `RP_MODE_RECOMMEND`, or `RP_MODE_PINNED` with `pinned_repr`.

## 3. Accounting

Groups of 128. Packed codes: 128 / 192 / 256 B per group at
UDEC8/12/16. Aligned counts: 256 B per group at every width — growth
+100% / +33.3% / +0% by width. Scales are stored in both forms at the
source's bytes (2 B/group sfmt 1, 4 B/group sfmt 2). The policy
computes all byte figures from geometry; the battery cross-checks
them against a real `ua_convert` object's recorded accounting at
both scale formats.

Feasibility of a form is its residency sum against the ceiling:

- PACKED: `pack + headroom`
- TRANSIENT: `pack + threads × 256 B + headroom`
- ALIGNED: `(pack if resident) + aligned + headroom` — this sum is
  also the conversion-time peak, since the converter allocates the
  aligned object while reading the resident pack; conversion needs
  no third allocation term.

Session cost (cycles), for W weights:

- PACKED: `W × (T × c_packed_dec + P × c_packed_batch)`
- TRANSIENT: `W × (T × c_tile_dec + P × c_tile_batch)`
- ALIGNED: `W × (c_conv + T × c_aligned_dec + P × c_aligned_batch)`

**Access-pattern stance.** The general case is a dense transformer:
decode touches every weight tensor once per token, so per-tensor
reuse equals the token count, and prefill is one batched pass per
prompt. Skewed access is a special case (MoE experts, adapters),
evaluated separately and labeled; the policy is per-tensor, so a
skewed workload is handled by running the policy per tensor with
that tensor's own reuse count — not by baking skew into the model.

## 4. Decision procedure

1. **Validate.** Bad geometry/session/calibration → `RP_ERR_ARG`;
   width or sfmt the aligned converter refuses → `RP_ERR_FORMAT`,
   named, with no substitution.
2. **Pin first, absolutely** (Crew H's discipline). A pinned form
   that exists and fits is honored even when the economics disagree;
   the plan still prints what recommendation mode would have chosen.
   A pin that does not exist → `RP_ERR_PIN_UNAVAILABLE`. A pin that
   cannot fit the stated ceiling → `RP_ERR_PIN_MEMORY`, with the
   residency figures in the reason. A pin is never silently replaced.
3. **Recommend** the feasible form of minimum session cost. Exact
   ties (relative 1e-9) break toward the non-converting form of
   lower residency (PACKED, then TRANSIENT, then ALIGNED):
   conversion is never recommended on a tie.
4. **No feasible form** in recommendation mode → `RP_ERR_MEMORY`
   (even PACKED exceeds the ceiling): the ceiling or the headroom
   must move; nothing is substituted.

Every plan prints its deciding quantities: all three session costs,
the break-even T*, the residency sums against the ceiling, and the
session shape assumed. A decision a caller cannot re-derive from
the plan's printed numbers is a defect in the policy.

**Break-even.** Against alternative form f, ALIGNED catches up at
`T*_f = (c_conv + P × (c_aligned_batch − c_f_batch)) / (c_f_dec − c_aligned_dec)`
tokens. The plan's T* is the largest T*_f over the feasible
non-converting forms — ALIGNED must catch *every* alternative, so
the binding crossing governs. At T exactly T* the costs tie and the
tie-break recommends the non-converting form; ALIGNED is recommended
strictly above T*. T* is `never` when ALIGNED's decode rate beats no
alternative's and it is not already ahead at T = 0.

## 5. Refusal taxonomy

| Code | Meaning |
|---|---|
| `RP_OK` | a plan was produced |
| `RP_ERR_ARG` | null or inconsistent inputs (geometry, session shape, calibration, mode) |
| `RP_ERR_FORMAT` | width ∉ {8,12,16} or sfmt ∉ {1,2} — refused by name |
| `RP_ERR_PIN_MEMORY` | the pinned form's residency exceeds the stated ceiling |
| `RP_ERR_PIN_UNAVAILABLE` | the pinned representation value does not exist |
| `RP_ERR_MEMORY` | recommendation mode: no form fits the stated ceiling |

(The first four are the design draft's taxonomy; `RP_ERR_MEMORY` is
this crew's extension, for the recommend-mode case the draft's
taxonomy did not cover — a ceiling under which not even the packed
store and the caller's own headroom fit.)

## 6. Measured constants and the re-derived break-even

Crew N's break-even for persistent widening (≈16 tokens at the
67.1M-weight decode geometry) was computed against Crew N's
*research* converter at 4.67 ns/w. Crew O's *production* converter
measures 1.30–1.81 ns/w. Re-deriving with the production converter
(mid 1.55 ns/w = 2.32 cyc/w at 1.498 GHz) against Crew N's lane
rates gives, at the L geometry, T* = max(2.32/(0.714−0.319),
2.32/(0.740−0.319)) = **5.87 tokens** — the battery pins this figure
and the recommendation flip across it (PACKED at T = 5, ALIGNED at
T = 6). `nt_repr_eval.c` re-measures every constant on the bench it
runs on; the evaluation section of Crew R's report records both
calibrations and the grid run under the fresh one.

**Second calibration (Crew R's bench, EPYC 9D64 VM, TSC 1.198 GHz,
sibling crews active).** The aligned decode rate reproduced almost
exactly (0.298 / 0.310 / 0.310 cyc/w at XS/S/L, against presets
0.293 / 0.308 / 0.319), but this bench's packed lane is faster than
Crew N's (0.49–0.53 decode) and its converter slower at the largest
geometry (3.65 ns/w at L, against 1.65 / 2.09 at XS/S and Crew O's
1.30–1.81 range) — so the locally calibrated break-evens move:
**T\* ≈ 5.5 (XS), ≈ 9.9 (S), ≈ 19.1 (L), ≈ 21.3 (the field pack's
UDEC8 down-projection, where the transient tile is the binding
alternative)**. A second eval run under heavier contention inflated
all rates together and moved individual cells, but the regimes
structure and the policy's oracle agreement were unchanged. The
lesson is the policy's reason to exist: break-even is a function of
local calibration, not a constant of the format — quote it only
with the bench and calibration that produced it.

## 7. Graduation criteria (when automatic selection becomes arguable)

Automatic selection — a policy choice executing without the caller's
explicit per-call representation argument — is justified only when
ALL of the following hold:

1. **Model-level confirmation.** The §3 joint performance session's
   end-to-end measurements (complete inference, real model) confirm
   the kernel-level cost model's predictions within a stated
   tolerance at model scale. Kernel-level agreement alone, however
   total, does not graduate the policy.
2. **Oracle agreement on realistic workloads.** The policy's
   agreement with the measured oracle on the dense-transformer grid
   is total, or every disagreement is bounded in regret and priced
   in the open. (Crew R's grid is the first such measurement, under
   kernel-level constants; criterion 1 is what makes it binding.)
3. **Memory behavior against real KV growth.** Ceiling/headroom
   behavior validated on a live model whose KV cache actually grows
   against the converted residency — not against synthetic headroom
   figures like this study's stated model (32 MiB + 4 KiB/token).
4. **Refusal behavior in production dress.** The named refusals
   (pin-memory, format, no-fitting-form) exercised at the engine's
   real call sites, with the caller's fallback for each refusal
   defined and tested — a policy that can refuse must have its
   refusals handled, not merely named.

Until then: the policy recommends, prints its evidence, and the
caller selects explicitly through `ua_gemv_repr`. That is the
directive's stance and this prototype's.

## 8. What this research does not claim

- No production behavior changes. Nothing on main is modified by
  this branch beyond additive research files and their Makefile
  wiring.
- The constants are bench-class measurements, not universal truths;
  the VM bench's frequency is TSC-calibrated but not governor-
  controlled, and sibling crews share the bench (contention is
  recorded with the evaluation).
- Prefill is modeled as independent batched GEMV sweeps (this
  engine's per-token reality), not a weight-stationary GEMM.

## 9. Addendum (2026-12-11, Crew A1): composition and the A1 recalibration

This module's files (`nt_repr_policy.h`, `nt_repr_policy_test.c`,
`nt_repr_eval.c`, this note) were composed onto branch
`disp-a1-policy-timers-2026-12-11` from `research-r-repr-policy`
(c1919fb) verbatim, because they do not exist on main; the only
changes on top of the verbatim composition are the recalibration
below, the evaluation harness's conversion-scope fix, and the
Makefile wiring. Nothing here is merged to main; promotion is JD's
word, as before.

**The recalibration (Morning Technical Disposition A1).** Section 6's
5.87-token figure was correct arithmetic for the quantity it priced -
and the quantity was the wrong scope. Crew V (overnight campaign,
2026-12-11) wall-clocked the complete `ua_convert` call and found
4.5-5.5 ns/w against the converter's internal widen+copy clock of
1.21-1.32 ns/w: the shipped preset priced widening only, and
therefore underestimated session break-evens by 56-82%. The preset's
`c_conv` is now the full call, per geometry class, from Crew V's
medians (30 repetitions, two allocator patterns, EPYC 9D25 VM class,
at TSC 1.498 GHz): **XS 6.93 cyc/w (4.63 ns/w), S 6.89 (4.60),
L 8.28 (5.53)**. The historical widen-scope figure is preserved in
the header under the differentiated name `RP_CONV_WIDEN_SCOPE_NSPW` /
`RP_CONV_WIDEN_SCOPE_CYCW` (1.55 ns/w = 2.32 cyc/w), and the policy
battery pins both the preserved figure and the new preset.

**Predicted break-evens after recalibration** (preset arithmetic,
P = 0, binding alternative): XS 34.48, S 13.07, **L 20.96** - beside
Crew V's directly measured session crossings (XS ~26.5, S ~24.5,
L ~23.7). At L the recalibrated preset now sits within ~12% of the
measured crossing (was -75%). The residual XS/S distance is NOT a
conversion-scope residue: the preset's lane constants are Crew N's
native-build figures, while Crew V's crossings were measured against
Crew V's re-measured lanes (with those lanes and the full-call
conversion, the same procedure predicted 29.7 / 26.0 / 17.9-24.6 -
errors +12% / +6% / -24%..+4%). Refreshing the preset's lane
constants from Crew V's table is a separate calibration decision,
not taken by Crew A1; `nt_repr_eval` re-measures the lanes on
whatever bench it runs on in any case.

**The scope distinction is now mechanical (Disposition A5).**
`ua_convert` and `ua_convert_pack` record a `ua_conv_timing` phase
breakdown (admission, allocation, widening, scales copy, digest
seal, named residual, full-call total) on every conversion, and the
evaluation harness's conversion calibration reads
`timing.total_seconds`. No future figure needs to take a scope on
trust: the object itself carries both.
