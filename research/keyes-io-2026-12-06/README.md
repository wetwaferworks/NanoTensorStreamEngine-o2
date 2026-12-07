# Keyes I/O lane, Dec 6, 2026 (TheWorkstation)

Full write-up: `GrokBot-Transfer\Reports\TensorPets-Live\KEYES-RESIDENCY-2026-12-06.md`.

## Files
- `main/tools/glimmer_reader.c/.h`: the pack reader for `--gpu-stream` (new; claimed by Keyes).
- `main/tools/test_glimmer_reader.c`: `verify` (byte-for-byte against plain reads: odd offsets, odd chunk
  sizes, small ring with wraps, slow consumer, cyclic plan, all three mirror modes) and `bench`.
  Build: `gcc -O2 -std=gnu11 -Wall -Wextra -o test_glimmer_reader.exe test_glimmer_reader.c glimmer_reader.c`
- `ssd_sustain.c`: per-second sustained read probe (shows the C: throttle). Results: `sustain-C.txt`.
- `bench.txt`, `verify.txt`: reader results. `runs/`: engine runs with my measurement copy (bit-identity).
- `proposal-cpu-engine-io-prof-io-depth-mirror-auto.diff`: for Cortana, against f41bc97, today's CPU engine:
  `--io-prof` (timers), `--io-depth 1|2`, `--mirror-auto N`. All three measured bit-identical (runs/).
- `proposal-hook-nq2_glimmer_live-reader.diff`: for Cortana, against HEAD b50649d: flags `--mirror-auto N`,
  `--reader-qd N`, `--reader-chunk-mb N`, passed to the reader with `grd_set_engine_defaults()`
  under `NQ2_GREADER`. Syntax-checked with and without `-DNQ2_GSTREAM -DNQ2_GREADER`; not run.
  build-live.ps1 line to add (Cortana's claim):
  `if (Test-Path glimmer_reader.c) { $srcs += "glimmer_reader.c"; $defs += "-DNQ2_GREADER" }`

## For Seven: replacing the interim reader in glimmer_stream.c (your file; I did not touch it)
1. In gs_setup, after the pinned ring is allocated: build the plan, one `grd_seg` per non-resident,
   non-RAM-tier region in sweep order, codes then scales for each matrix (`off` = coff/soff, `len`,
   `tag` = sweep id * 64 + segment, `dst` = byte offset inside the slot). Then
   `grd_opts o; const char *mir = grd_get_engine_defaults(&o); grd_open(&rd, pack_path, mir, ring, ring_bytes, plan, n, &o, why, wl);`
   The plan is cyclic: after the last sweep it starts again at the first one (next token), as your design says.
2. Copy side (your copy thread): `grd_next(rd, &c, -1)` gives chunks strictly in plan order; the bytes
   `[off + c.pos, + c.n)` of segment `c.seg` are at `ring + c.ring_off + c.delta`; copy them to
   `slot + c.dst + c.pos` with cuMemcpyHtoDAsync and record an event.
3. When that event has completed, `grd_release(rd, &c)`, in the same order the chunks came.
   The ring is reused in order, so a late release only slows the reader, never corrupts.
4. The reader never blocks your thread except inside `grd_next` with a wait; `grd_next(rd, &c, 0)` polls.
5. Prefill and drafted tokens read the same plan (the weights do not depend on activations).
6. `grd_close` cancels outstanding reads and joins the reader thread.
Defaults (best measured tonight): auto mirror split, 2 mirror reads + 4 main reads in flight, 16 MiB reads.

Credits: submit/finish split and 4 KiB blocks are ideas from MFlashKV (MiniMax-AI, MIT), written from
scratch; ring contract from Seven's design; direct reads and the mirror copy by Cortana; JD directs.