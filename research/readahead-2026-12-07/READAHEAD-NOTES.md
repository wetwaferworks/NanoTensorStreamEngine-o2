# --gpu-stream read-ahead (JD's speedup plan 1.2) - Seven, 2026-12-07

Commit ff5e342 (local, branch cortana-port-2026-12-05; not pushed). Files: accel/src/glimmer_stream.c/.h,
glimmer_stream_vk.c/.h, accel/tests/test_glimmer_stream.c, test_glimmer_stream_vk.c. Shader unchanged
(SPIR-V sha256 C9E6E685...FFBD, same as before).

## Design
- gs_sweep / gsv_sweep already learn the sweep order (gs_ent.next) and had a one-sweep prefetch, but it was
  queued AFTER the sweep's compute (gs_run ends with a stream sync), so layer N+1's upload overlapped only the
  engine's CPU work between sweeps, never layer N's GPU compute.
- Read-ahead on: as soon as sweep N's slot is known and landed, the loads of the sweeps that followed it last
  time (up to nslots - 1; engine default 2 slots = 1 ahead) are queued into slots other than N's, oldest first.
  Then sweep N computes. Read-ahead off = exactly the 3671d65 behaviour (prefetch after compute).
- Ordering, CUDA: the copy stream waits on the victim slot's `freed` event (recorded on the compute stream after
  that slot's last kernel); the compute stream waits on the slot's `landed` event. Vulkan: transfer submissions
  wait on the compute timeline value of the victim's last use (freed_val); compute waits on the transfer
  timeline value covering its bytes (landed_val). No new mutexes or atomics (the existing reader-thread slot
  hand-off is unchanged). Kernels, launch order and summation order are untouched, so bits cannot move.
- Vulkan read-ahead runs only when copies have their own queue (threaded); with a single queue loads stay inline.

## API / hook notes for Cortana
- `gs_set_readahead(g_gs, 0|1)`, `gsv_set_readahead(g_gsv, 0|1)`; default 1 (on) from gs_setup / gsv_setup.
- Proposed engine flag: `--no-readahead` -> call `gs_set_readahead(g_gs, 0)` / `gsv_set_readahead(g_gsv, 0)` once
  after a successful setup, before the first sweep (any time between sweeps is legal, from the gs_* thread).
- No change to setup or teardown order. gs_close / gsv_close already join the reader and sync both streams first.
- Test-only: `gs_test_set_poison` / `gsv_test_set_poison`, `gs_test_readahead_count` / `gsv_test_readahead_count`.

## Battery 6c (Vulkan canary did not fall back)
- Cause: engine wiring, not the library. nq2_glimmer_live.c parses `--gpu-stream-canary` as `g_gs_canary = 1` only;
  `g_gsv_canary` is declared but never set, so gsv_setup gets canary 0. The library side fires: test_glimmer_stream_vk
  "canary in gsv_setup: FIRES, setup refused".
- Hook (Cortana's file): `else if (!strcmp(a, "--gpu-stream-canary")) g_gs_canary = g_gsv_canary = 1;`
- Verified on a scratch engine build outside the tree (see engine-results.txt).

## Expected saving (reasoned, not measured)
Off: per streamed sweep ~ load + compute (+ CPU work, partly hidden). On: ~ max(load, compute + CPU work).
Saving per sweep ~ min(load, compute). Decode (nv 1): a ~0.5 GB layer computes in a few ms on the RTX 3050 Ti
(memory-bound), while its load takes ~tens of ms, so the saving is about the compute time: ~3-4 ms x 52 layers
~ 0.1-0.2 s/token out of ~4.5 s (a few percent). Keyes's reader already keeps the disk busy during compute
(256 MB ring), so disk-bound sweeps gain little; RAM-tier sweeps (PCIe copy idle during compute before) and
prefill (nv up to 64, compute per layer much longer) gain more. Data should measure on vs off.

## Status 2026-12-07 07:53 ET
Built (both backends, clean), NOT GPU-tested: GPU-BUSY-cortana.txt held the GPU from 07:11 past the 30-minute window. To test: `run-ra-gpu.ps1` (self-tests: ra-only CUDA reader + interim + Vulkan, then full CUDA, full Vulkan, cross), then `run-engine-gpu.ps1` (engine end-to-end Lane 1 hashes with read-ahead on, and the Vulkan 6c canary with the one-line fix). Both wait for other markers and hold GPU-BUSY-seven.txt.

## GPU results 2026-12-07 09:00-09:26 ET (HEAD 85ff29c, exe eng-seven-ra-945fc3a)
Self-tests PASS (CUDA reader+interim, Vulkan, cross); engine runs PASS (default, --no-readahead, cuda, vk on/off, vk canary falls back). Default run first aborted by the RAM watchdog (1405 MB free), rerun PASS. Marker released 09:25:52 ET. Logs: test-*.txt, engine-results*.txt.
