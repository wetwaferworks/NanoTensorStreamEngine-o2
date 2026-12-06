# NTSE review fixes: Archie round 7 and Elfie's 27 Nov review

Roadmap item 3. Monday 30 November 2026, first written about 7:50 PM ET and updated about 8:10 PM ET with Cortana's four design calls.
Scratch tree D:\scratch\ntse-o2-2026-11-27, branch scratch/ntse-2026-11-27, head 3f82e87 after this work. Local commits only, nothing pushed.

## What was found, and what was not

- **Archie's round 7 findings document was not found.** I searched /workspace/cache, the whole scratch tree and the git logs. The only sources are the round 7 entry in docs/CREDITS.md (five items) and the five fix commits from 27 Nov, each marked "Found in Archie's round 7 review". This report uses those five items.
- **Elfie's items** come from her 27 Nov review of head 91098e8 (Cortana confirmed this is the right source). They were taken from the commit messages staged on 27 Nov (/workspace/elfie/out/m1-m8). Her review text itself is not on the box or in the scratch tree.
- All 13 items were already fixed on 27 Nov (pre-fix tree f303ff2 for Archie and 4acf85b for Elfie). The work tonight was to reproduce each one on the pre-fix tree, confirm the fix at head, and add a regression test where none could fail before the fix.

## Results

| # | Finding | Valid? | Fix commit (scratch) | Regression test | Before fix | At head |
|---|---|---|---|---|---|---|
| A1 | sn_engine: adopting pending_cmd leaks the old line and keeps its stale capacity, so the next getline overflows the heap | Valid, reproduced: ASan heap-buffer-overflow in getline at sn_engine.c:484 | ff2b47a | test_sn_engine_pending.sh (383bb11, tightened in 36d0241) and test_sn_cmdloop.c on the real loop (edfe143) | FAIL | PASS |
| A2 | supernemo/build.bat: a literal `r`n glued "echo built" onto the last gcc line, so a failed test_sn_cache link did not exit 1 | Valid (the literal is present at f303ff2) | 48f88af | supernemo/tests/test_sn_build_bat.sh (new, a221e7e) | FAIL (3 of 3 checks) | PASS |
| A3 | sn_cuda: full-path NVRTC load without LOAD_WITH_ALTERED_SEARCH_PATH; sn_cuda_close did not release the context or unload the libraries | Valid by code reading (the pre-fix code has neither) | ea97586 | test_sn_cuda_close (GPU only, 3f82e87) | Not run (GPU) | SKIP exit 0 without a GPU |
| A4 | sn_pack_open accepts a bad kind, a wrong block size, or a missing trailing end line | Valid, reproduced | acf0098 | supernemo/tests/test_sn_pack_manifest.c (existing) | 6 PASS / 3 FAIL | 19 PASS / 0 FAIL (head test); 9/0 (27 Nov test) |
| A5 | nq2-quantize.c: unused walk_blocks trips -Wunused-function | Valid, reproduced (error at line 475) | 3715040 | tools/test-quantize-warnings.sh (new, 722bb17) | FAIL | PASS |
| E1 | littlenemo --serve bound every interface with no authentication | Valid, reproduced: it bound 0.0.0.0 | 5b188b5 | littlenemo/tests/test_serve_bind.sh (existing) | FAIL | ALL PASS |
| E2 | parakeet: hostile model, tokenizer or WAV overruns buffers | Valid, reproduced: UBSan division by zero at audio.c:62 on a hostile WAV | 9f49681 | parakeet/tests/test_units.c (existing) | FAIL (WAV/spm/shape subset) | 51 PASS / 0 FAIL, plus subset 21/0 |
| E3 | accel nemo_gpu_selftest: third synthetic tensor written past a two-slot array; calibration cache not keyed on the kernels | Valid by code reading | 6eb55b6 | accel/tests/test_nemo_selftest_slots.c (existing, host only) | Cannot build: the test needs synth_slot, which was added by the fix | 10 PASS / 0 FAIL |
| E4 | streamtest truncation test failed cold without the Sigma fixtures | Valid per the commit; the SKIP is confirmed | ce427fc | tools/test-streamtest-truncation.sh (the test itself) | Not run | SKIP, rc 0, without fixtures |
| E5 | Em dashes left in accel/README.md and littlenemo/gui/ICONS.md | Valid | 19a914b | None (docs) | n/a | 0 em dashes in both |
| E6 | Frozen Triforce debug engine overwritten by the zero-mutex rewrite | Valid | 04dad59 | None (evidence file) | n/a | frozen .c.txt SHA-256 f09b813d... matches MANIFEST-SHA256.txt |
| E7 | DTC predict thresholds presented as defaults | Valid | 2129998 | None (docs) | n/a | ACCEL-CUDA.md says "uncalibrated heuristic" at lines 84, 98, 99 |
| E8 | Docs unclear on which Precision Gate boundary fix is live | Valid | 44754a5 | None (docs) | n/a | Present in the docs |

Every fix was already in place, so the first three commits tonight add tests only. Each fails on the pre-fix tree and passes at head. The three later commits carry out Cortana's design calls (below).

## Builds and conditions

- Box (Linux x86_64, Debian gcc 14.2.0), CPU only, `nice -n 19`, pinned to 2 cores. Sanitizer test builds use `-O1 -g -fsanitize=address,undefined`. These are debug test builds, not Release.
- Sources: the public clone of wetwaferworks/NanoTensorStreamEngine-o2, read-only. Every file under test (sn_engine.c, sn_pack.c, sn_cuda.c, build.bat, nq2-quantize.c, test_sn_cmdloop.c, test_sn_pack_manifest.c) has the same blob as scratch head 9f913c6. Pre-fix trees are f303ff2 and 4acf85b.
- Tiny pack from sn_mktiny plus nq2-quantize (the README recipe), built on the box. No packs, models or D:\models were touched.
- TheWorkstation: before the 7:23 PM ET steering I ran reads plus a few small compiles there (BelowNormal, cores 8-9). Those were the walk_blocks and build.bat checks and the manifest test, which skipped. After 7:23 it was used only for git: blob checks, and all six commits at Idle priority, applied as patches to a temporary index. Each file's blob matches the box tree that was tested. The commits went through a temporary index, so nobody else's staged or worktree changes were touched. No Git Credential Manager, no push, no new branch or worktree.
- Thread hash identity: see the design-call section. The refactor and the exit cleanup leave the hash identical at 1, 4 and 8 threads.

## Held (needs TheWorkstation and/or the GPU)

- test_sn_cuda_close on a GPU, and E3's GPU self-test: both are queued for Master Chief in CHIEF-HANDOFF-GPU-2026-11-30.md, to be delivered after his throughput runs.
- Running build.bat and the Windows test binaries on TheWorkstation: held while the machine is busy (compile-checked with mingw on the box).
- test_sn_engine_pending.ps1 on Windows has no sanitizer. On Windows, test_sn_cmdloop's allocation-size check is the one that can fail without one.

## Cortana's design calls (30 Nov), now implemented

| Call | What changed | Commit | Test | Before | After |
|---|---|---|---|---|---|
| 1. test_sn_cmdloop links the real loop | The loop moved into sn_cmd_loop (new supernemo/src/sn_engine.h). main calls it with engine_cmd, which holds the same dispatch. `-DSN_ENGINE_NO_MAIN` lets the test link sn_engine.c. | edfe143 | supernemo/tests/test_sn_cmdloop.c (now drives sn_cmd_loop and checks each line against its allocation size) | The same refactor applied to f303ff2 FAILS. With ASan: heap-buffer-overflow in getline inside sn_cmd_loop. Without a sanitizer: glibc "malloc(): corrupted top size", exit 134. | 4 PASS / 0 FAIL with ASan and UBSan, and 4/0 without a sanitizer |
| 3. sn-engine exit leaks | main frees e.logits and calls nemo_tokenizer_free. The --ask path now takes the same cleanup instead of returning early. The leak filter is gone from test_sn_engine_pending.sh, which now fails on any ASan, LSan or UBSan report and builds with address,undefined. | 36d0241 | supernemo/tests/test_sn_engine_pending.sh | At edfe143 (before this fix) it FAILS on LeakSanitizer: the 2,048-byte logits allocation in main. At f303ff2 it FAILS on the heap-buffer-overflow at sn_engine.c:484. | ALL PASS; the protocol exit and the --ask exit are both ASan- and LSan-clean |
| 2. CUDA close check, GPU only | New supernemo/tests/test_sn_cuda_close.c plus a build.bat line. It opens and closes the lane three times and checks that the primary context is inactive and NVRTC is unloaded. The driver staying resident is a NOTE, not a failure. No stub library. | 3f82e87 | test_sn_cuda_close | Not run (no GPU) | Box with no GPU: `SKIP no CUDA lane on this machine: no NVIDIA driver (nvcuda) found`, exit 0. The GPU run is queued for Master Chief (CHIEF-HANDOFF-GPU-2026-11-30.md). |
| 4. Tokenizer fixture | supernemo/tests/fixture_bytes_tokenizer.json (4.4 KB) stays in the repo, unchanged | 383bb11 | n/a | n/a | n/a |

**Thread hash identity (box, 8 cores, gcc 14.2.0 -O2, tiny pack, CPU).** The refactor and the exit cleanup change main's control flow, so I ran the check before (the three-test tree) and after (36d0241, both changes) at 1, 4 and 8 threads. Each run was two PROMPT turns plus a RESET, and the hash covers the TOK, THINK, DONE and ERROR lines. All six runs give hash `912a1877341e29c8` (17 lines). The HW line reports threads=1/4/8. A run with threads=8 holds 9 OS threads, and threads=1 holds 1. These runs were pinned to 4 box cores (cores 4-7), not 2.

**Windows build check (compile only, not run):** the box's mingw-w64 cross-compiler builds sn-engine.exe, the new test_sn_cmdloop.exe and test_sn_cuda_close.exe with no warnings in the changed files. That toolchain is not MSYS2 UCRT, so build.bat itself has not been run on TheWorkstation; that was held because it is busy. test_sn_build_bat.sh passes on the new build.bat.

**Final-tree reruns (box, ASan+UBSan):** test_sn_cmdloop 4/0, test_sn_engine_pending ALL PASS, test_sn_cuda_close SKIP exit 0, test_sn_pack_manifest 19/0, test_sn_build_bat ALL PASS, test-quantize-warnings ALL PASS.

## New commits (local, scratch/ntse-2026-11-27, oldest first)

- 383bb11 tests: drive the real sn-engine loop under ASan for the pending-command overflow
- a221e7e tests: check that supernemo/build.bat stops on a failed compile
- 722bb17 tools: test that nq2-quantize builds without unused functions
- edfe143 supernemo: move the command loop into sn_cmd_loop so its test links the real loop
- 36d0241 supernemo: free the logits and the tokenizer when sn-engine exits
- 3f82e87 supernemo: GPU-only test that sn_cuda_close releases the context and unloads NVRTC

Someone else's commit, 28666f7 (throughput), landed between 722bb17 and edfe143. Mine sit on top of it.

Each commit credits Archie's round 7 review. None was needed for Elfie's items, because her fixes already carry their own tests. Her items are credited to her in this report and in the 27 Nov commits.

Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX.
