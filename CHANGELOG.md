# Changelog

What changed, by date, newest first. The release identity is in [VERSION.txt](VERSION.txt): release version, build counter and tag are three different numbers, each stated labeled. Earlier history is in the git log and in [UPDATE-NOTES-2026-11-24.md](UPDATE-NOTES-2026-11-24.md).

## 2026-11-30: release 0.2.0, build 0002 (the U-series header and the discoveries)

**Release identity:** release version 0.1.0 → 0.2.0, rolling build counter 0001 → 0002 (Build 0002), tag v0.1.0 → v0.2.0. The 0.2.0 release covers everything below back to the Round 8 fixes.

**Discoveries** (recorded for the history books; full record in [docs/PLUS-ONE-FORMATS.md](docs/PLUS-ONE-FORMATS.md#10-discoveries))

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
- [docs/PLUS-ONE-FORMATS.md](docs/PLUS-ONE-FORMATS.md): construction, ratio shapes, byte layout, DTC lanes, Gates 1 to 5 and the verdict. U4 / U6 / U8 remain the sweet spot on fidelity per bit; the sign-sum lane is the speed finding.
- This changelog.

**Changed**
- The root `build.bat` / `build.sh` also build the plus-one tools and `pk_test` into `build/plusone/`; `build-plusone.sh` is new beside `build-plusone.bat`.
- [docs/U-PACK-4-6-8-BIT.md](docs/U-PACK-4-6-8-BIT.md) and the README: the 250-problem seeded GSM8K subsample (U8 226, U6 225, U4 223 of 250; the widths are not separated), calibration on those answers, and 813 of 813 items token-identical on a repeat run. The full 1,319-problem run is deferred.
- [docs/ROADMAP.md](docs/ROADMAP.md): the signed-format build-out lanes (Tiers 1 to 3) as planned work, and Shifter Quantization under research to review.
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