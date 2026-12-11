# Claims

One pen per source file. Before editing a file in this tree, add a line here with
who holds it, since when, and why; remove the line when the work is merged.

| File | Held by | Since | For |
|------|---------|-------|-----|
| main/tools/nq2_glimmer_live.c | Cortana | 2026-12-06 6:58 PM ET (the edits began earlier the same evening, before this file existed) | Tensor Pets speed-ups: GPU-resident weights, mirror reads, drafted tokens, sealed KV file, serve mode, RAM tier, token streaming |
| main/accel/src/glimmer_resident.c, main/accel/src/glimmer_resident.h | Cortana | 2026-12-06 | the GPU-resident U8 lane (new files) |
| main/accel/tests/test_glimmer_resident.c | Cortana | 2026-12-06 | its bit-identity test (new file) |
| research/speedup-2026-12-06/ | Cortana | 2026-12-06 | scripts, probes and measurements for the speed-ups |
| main/tools/u8_direct.h, main/tools/test_u8_direct.c | Cortana | 2026-12-06 9:00 PM ET | the DTC indexing lane: U8 dot product read straight from the packed codes, and its bit-identity test (new files) |
| main/accel/src/glimmer_stream.c, main/accel/src/glimmer_stream.h | Seven | 2026-12-06 9:24 PM ET | --gpu-stream: streaming GPU matvecs (new files; approved by Cortana 9:20 PM ET) |
| main/accel/tests/test_glimmer_stream.c | Seven | 2026-12-06 9:24 PM ET | its self-test, fuzz and canary tests (new file) |
| research/gpustream-2026-12-07/ | Seven | 2026-12-06 9:24 PM ET | build script, dump comparer and results for --gpu-stream |

| main/accel/src/glimmer_stream_vk.c, main/accel/src/glimmer_stream_vk.h | Seven | 2026-12-06 9:59 PM ET | --gpu-stream-vk: Vulkan streaming matvecs, all GPUs (new files; JD's go 9:39 PM ET) |
| main/accel/shaders/ | Seven | 2026-12-06 9:59 PM ET | GLSL compute shaders for --gpu-stream-vk and the generated SPIR-V C arrays (new folder) |
| main/accel/tests/test_glimmer_stream_vk.c | Seven | 2026-12-06 9:59 PM ET | its self-test, fuzz, denormal and canary tests (new file) |
| research/gpustream-vk-2026-12-07/ | Seven | 2026-12-06 9:59 PM ET | build script and results for --gpu-stream-vk |
| main/tools/u8_dtc.h, main/tools/test_u8_dtc.c | Cortana | 2026-12-06 10:05 PM ET | Dense Tensor Compute Lane 1 (full table) for U8 pack rows, and its gate harness (new files) |
| research/dtc-battery-seven-2026-12-07/ | Seven | 2026-12-06 10:09 PM ET | DTC validation battery: PowerShell drivers, summation-order note and GPU Lane 1 design note (new folder, scripts only, no engine source) |
| main/accel/src/glimmer_stream.c, main/accel/src/glimmer_stream.h, main/accel/tests/test_glimmer_stream.c, research/gpustream-2026-12-07/build-gs.ps1 | Seven | 2026-12-06 10:15 PM ET | --gpu-stream: swap the interim reader for Keyes's grd_open/grd_next/grd_release (46a2cae), behind NQ2_GREADER |
| main/accel/src/glimmer_stream.c, main/accel/src/glimmer_stream.h, main/accel/tests/test_glimmer_stream.c, research/dtc-battery-seven-2026-12-07/GPU-LANE1-NOTES.md | Seven | 2026-12-06 11:08 PM ET | --gpu-stream DTC Lane 1 kernel variant (k_u8dot_h_t / k_u8dot_hv_t) behind gs_set_dtc(int), Lane 1 tests, hook notes for Cortana (no edits to nq2_glimmer_live.c or glimmer_resident.c) |
| main/accel/third_party/ | Cortana | 2026-12-07 1:35 AM ET | vendored volk 1.4.350 (MIT) and Vulkan-Headers 1.4.350.0 (Apache-2.0) with their licence files, for the Vulkan stream driver (new folder; JD's toolchain decision 1:30 AM ET) |
| research/speedup-2026-12-06/build-live.ps1 | Cortana | 2026-12-07 1:35 AM ET | engine build script: Vulkan driver, volk and header include paths |

| main/tools/glimmer_reader.c, main/tools/glimmer_reader.h, main/tools/test_glimmer_reader.c, research/keyes-drive-ab-2026-12-07/ | Keyes | 2026-12-07 1:45 AM ET | reader: non-Windows stubs, grd_seek, close contract (Seven's notes); drive A/B tests and results (no engine file touched) |
| main/tools/u8_dtc_free.h | Cortana | 2026-12-07 1:50 AM ET | DTC Lane 1 without a table (the CPU Lane 1 path), and its checks in test_u8_dtc.c (new file) |
| main/accel/build-accel.bat, main/accel/build-accel.sh, main/accel/build-gpuquant.bat, main/accel/build-nemo-gpu.ps1, main/accel/int8/build-int8.bat, main/accel/int8/build-int8.sh, main/tools/plusone/build-lanes-d26.bat, main/littlenemo/src/nn_u8.c, main/littlenemo/src/nn_u8.h, main/littlenemo/tests/test_u8.c | Cortana | 2026-12-07 9:55 AM ET | -ffp-contract=off added to these build scripts (no change to generated code on baseline flags); Little Nemo U8 kernel on the shared Lane 1 and its test (new files) |
| main/tools/ntse_speed.h | Cortana | 2026-12-07 9:35 AM ET | one place for the speed-up defaults, their off switches and the startup summary line, shared by the Glimmer and Nemotron engines (new file) |
| main/tools/ntse_prefix.h, main/tools/test_ntse_prefix.c | Cortana | 2026-12-07 9:35 AM ET | shared prefix-reuse helpers (checksum, atomic file replace, how much of a saved prompt a new prompt may reuse) and their test (new files) |
| main/littlenemo/src/state.c, main/littlenemo/src/state.h, main/littlenemo/tests/test_state.c, main/littlenemo/build.bat, main/littlenemo/build.sh | Cortana | 2026-12-07 9:35 AM ET | Little Nemo: save and reload the conversation state (Mamba states plus attention KV) between runs, on the shared prefix helpers; build lines for it and -ffp-contract=off |
| main/tools/build-glimmer-live.ps1, main/tools/build-glimmer-live.sh, build.bat, build.sh | Cortana | 2026-12-07 9:35 AM ET | official build of the live Glimmer engine (it was only built from research scripts), and -ffp-contract=off on the root numeric tools |
| research/speedup-port-2026-12-07/ | Cortana | 2026-12-07 9:35 AM ET | port map notes and scripts for moving every speed-up into the shared NTSE core |
| main/littlenemo/src/forward.c, main/littlenemo/src/forward.h, main/littlenemo/src/engine.c, main/littlenemo/src/nn_u8.c, main/littlenemo/src/nn_u8.h, main/littlenemo/tests/test_u8_pack.c, main/littlenemo/build.bat, main/littlenemo/build.sh, main/accel/build-accel.bat, main/accel/build-accel.sh, main/accel/build-gpuconv.bat, main/tools/plusone/build-lanes-d26.bat, main/tools/plusone/build-plusone.bat, research/docs/tsan/run-tsan.sh | Cortana | 2026-12-07 10:05 AM ET | Little Nemo runs its layer matrices from a U8 pack on the Glimmer engine's Lane 1 kernel by default (--no-u8 and --u8-pack in the engine); a pack reader in nn_u8; every build that links forward.o now links nn_u8.o; a real-checkpoint test against bf16 |
| main/tools/plusone/u_aligned.h, main/tools/plusone/u_admit_test.c (new), main/tools/plusone/Makefile, main/tools/plusone/ADMISSION-AUDIT-2026-12-10.md, CHANGELOG.md | Crew A2 (Elfie) | 2026-12-11 | Disposition items A3/A4: admit-once verified-pack handle and batch conversion on branch disp-a2-admit-once-2026-12-11 |
| main/tools/plusone/u_write.h, main/tools/plusone/nq2_pack_write.c, main/tools/plusone/u_write_test.c, main/tools/plusone/nt_tier1_gen.c | Crew A3 (Elfie) | 2026-12-11 | Disposition A6: production sfmt 2 writer path (new files) and the bounded Tier 1 generation instrument (new file) |
| main/tools/plusone/Makefile, CHANGELOG.md | Crew A3 (Elfie) | 2026-12-11 | Disposition A6: build/check wiring for the new writer and instrument, changelog entry |
