# Changelog

What changed, by date, newest first. Release version 0.1.0, build counter 0001 and tag v0.1.0 are unchanged by these entries (see [VERSION.txt](VERSION.txt)). Earlier history is in the git log and in [UPDATE-NOTES-2026-11-24.md](UPDATE-NOTES-2026-11-24.md).

## 2026-11-30: the plus-one formats

**Added**
- `tools/plusone/`: the plus-one pack family, JD's concept of a production-width base code plus one signed correction bit. Writers for S5 (4+1), S7 (6+1) and S9c (8+1) at three correction ratios, with uniform 5-, 7- and 9-bit controls; a header-only reader and deep validator (`pk1.h`, `pk_check`); the decomposed and sign-sum Dense Tensor Compute lanes with a parity harness (`pk_dtc`); a weight-error diagnostic by magnitude band (`pk_diag`); unit and damaged-pack tests (`pk_test`). Packs are `.nq2` v3 files with flags 16.
- `u_dtc_sgn` and `mk_u`: the sign-sum lane applied to the existing U4 / U6 / U8 packs, opened read-only. They need the U-series header `u_pack.h`, which is not in the repository yet.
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