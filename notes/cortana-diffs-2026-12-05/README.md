# Cortana's versions kept aside (December 5, 2026)

When this copy was made from GitHub main (d48f61e), Elfie's files were kept as
the promoted versions everywhere the two sides differed. Nothing of hers was
changed. Our work from the November 27 weekly copy is kept here, so it can be
reviewed later and nothing is lost.

## our-versions/ and diffs/

Our copy of each of the 24 files that exist on both sides and differ. The
paths match the repository layout. Each `.diff` shows Elfie's file
(`elfie/`) changed into ours (`ours/`), with line endings ignored.

Points to look at first:

- `main/tools/plusone/pk1.h`: ours carries the sign-plane kind PK_Z (U4p,
  U6p, U8p and S9z) and PK_I (S9i). Elfie's has PK_M (U4M and U6M) and has
  neither of ours. `pk_dtc.c` and `pk_test.c` differ for the same reason.
- `main/tools/plusone/nq2_uconv.c`: our working copy with the Glimmer
  architecture tables. It is not ported, because `nq2_uconv_glimmer.c` owns
  Glimmer. On the 416 tensors both tools pack, the output is byte for byte
  the same.
- `experiments/supernemo/src/sn_model.c` and `main/tools/nq2-infer-lab.c`:
  large differences that were never committed on our side.

## kept-aside/

Pure additions from our side that were not added to the tree:

- `sign-plane-pk_uplane/`: needs PK_Z from our `pk1.h`, so it does not
  build against Elfie's header.
- `midpoint-lane-d-mid/`: the lane D copy of the pack tools (U4M and U6M).
  Elfie's `pk1.h` already has this work (since December 1), so the folder
  is superseded. Kept for reference.
- `lane-c-cuda-sign-sum/`: the CUDA sign-sum U8 lane. It builds only
  against working sources that were never in git. Those sources are copied
  into `needed-sources/` so they are not lost.
- `throughput-cpubench/`: a CPU benchmark from the throughput reports,
  together with the copy of `u_pack.h` it was built against at the time.
- `glimmer-table-not-ported/`: our Glimmer conversion note and the table
  diff for `nq2_uconv.c`.

## windows-build-of-glimmer-engine/

How Elfie's Glimmer engine was built on Windows for the December 5 smoke test,
including a three-line fix for offsets past 2 GiB. Her file is unchanged.

## Left only in the old weekly copy

These were not copied, and they are still in the old weekly copy:

- the source snapshots and archives inside the reports (`review-fixes/work`,
  `backup-pre-*`, `pkg`, `deploy-pkg` and the zips and tgzs);
- two old `sn-engine` binaries;
- the `*.log` run logs, which Elfie's `.gitignore` leaves out.