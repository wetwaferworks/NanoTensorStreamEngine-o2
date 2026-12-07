# DTC validation battery (Seven, 2026-12-06 ET)

Validates Cortana's Lane 1 (u8_dtc.h, `--dtc`; the exact sequence is research/speedup-2026-12-06/DTC-LANE1-SEQUENCE.md, engine commit b7b3662)
against Elfie's brief. Scripts only; nothing here edits engine source. Written and syntax-checked on 2026-12-06; **not run** (Mr Data holds the machine:
correctness to 11:45 PM ET, timing from midnight ET).

## Safety

Every script is a DRY RUN unless `-Go` is given, and `-Go` is refused without `-DataConfirmedFree` (pass it only after Mr Data says the machine is free).
Real runs: BelowNormal priority, a GPU-BUSY-seven-dtcbattery.txt marker in D:\scratch while running (waits up to 20 min for anyone else's marker or an
engine process, then skips), yields if Minecraft/javaw runs, aborts below 1.5 GB free RAM. Packs are opened read-only. Output goes to
D:\scratch\dtc-battery-seven-2026-12-07\ (runs, a copy of the engine exe, results.csv), outside the repo.

## Run

    cd research\dtc-battery-seven-2026-12-07
    .\run-all.ps1                                  # dry run, prints plan + estimates
    .\run-all.ps1 -Go -DataConfirmedFree           # everything; summary table at the end (results.csv)
    .\run-all.ps1 -Items 7,1 -Go -DataConfirmedFree   # run inside a PowerShell session; "powershell -File ... -Items 7,1" mangles the list

## Items

| # | Script | What it checks | Reuses | Est. runtime (ESTIMATE, not measured) |
|---|---|---|---|---|
| 1 | 01-lanes-per-tensor.ps1 | each lane within 1e-6 rel L2 of fp64, agrees with u_dtc_sgn; stride sample of 39/418 tensors per width, `-Full` for all | build\plusone\u_dtc_sgn.exe (Elfie), test_u8_dtc.exe (Cortana) | 30-80 min; -Full 2-4 h per width |
| 2 | 02-first-token-5of5.ps1 | `validate` 5/5 at U4/U6/U8, --no-dtc and --dtc, cos within 1e-5; child-pack suites | `validate` mode with --ref/--dump-ref (nq2_glimmer_infer, nq2_glimmer_live); PCHIE test_feed_pack, test_u8_seat_guard | 35-70 min (bf16 reference once: 10-25) |
| 3 | 03-batch-invariance.ps1 | kernel synthetic; --spec vs --no-spec; one prefill vs 30+9 prefill via --kv | test_u8_dtc --synthetic, engine --spec/--kv | 10-15 min |
| 4 | 04-thread-invariance.ps1 | prefill+steps hash identical at 1/4/8/12 threads (--gen 4) | engine runids, --dump-logits/--dump-steps | 12-18 min |
| 5 | 05-speed.ps1 | prefill s/pos, decode s/token, --no-dtc vs --dtc, cold and warm; U8 first, `-Widths 8,6,4` for the rest | engine timing lines | 10 min U8; ~30 min all widths |
| 6 | 06-gpu-vs-cpu.ps1 | GPU --gpu-stream vs CPU, --dump-steps bit compare; canary; self-test; 6b Lane 1 PENDING | compare-dumps.ps1, test_glimmer_stream.exe (mine) | 6-16 min |
| 7 | 07-regress-no-dtc.ps1 | `--no-dtc` reproduces the CPU anchors in expected-hashes.ps1 (post-change slot; pre-change 0D8200663606D3F8 / E496442B417193DD are recorded there and are not the score target after `-ffp-contract=off`) | expected-hashes.ps1; origin run runs-2026-12-06\bitid | 4-6 min (pre-change anchor run measured 115 s) |

Not found: the "child-pack probes" as a named harness (item 2 uses the closest suites and says so); the `dtci-lab/` folder is not in this tree (the sources of truth used
were u_pack.h, u_dtc_sgn.c and the u_fused/u8_direct/u8_dtc headers).

## Findings and design notes

- SUMMATION-ORDER.md: which order each path uses; k_u8dot is per-group-then-scale and equals --no-dtc, not Lane 1.
- GPU-LANE1-DESIGN.md: what a GPU Lane 1 kernel needs (one line, no table).

## Still needed from Cortana's DTC commit

1. Which flag state is the default (does the engine default to --dtc or --no-dtc after b7b3662?). The scripts always pass the flag explicitly.
2. Whether Lane 1 will also cover U6/U4 in the engine (today u8t_ok needs bits == 8, so item 2 at U6/U4 repeats --no-dtc).
3. A refusal or warning for `--gpu-stream --dtc` until a GPU Lane 1 kernel exists (gemm_multi_next takes the GPU branch first).
4. The final built exe path (the scripts copy build\glimmer-live\nq2_glimmer_live.exe by hash at start) and test_u8_dtc.exe rebuilt from the landed header (`-Rebuild` in item 1 does it out of tree).
5. Confirmation of the anchor run's arguments (item 7b can re-derive anchors with `-BaselineExe` from an older build). After the `-ffp-contract=off` CPU rebuild, put the new hashes in expected-hashes.ps1 (post-change slots); do not guess them. See PROBES-AND-ANCHOR.md section 5.
