# SuperNemo Memory Find — Notes and Proposals

**Date:** Nov 30 2026, written about 9:00 PM ET (America/New_York)

**Credit:** Find: Mr Data (Training & Evaluation); confirmation runs, guard retune and proposals MC-1 to MC-7: Master Chief; challenge, proposals and test order: Cortana; direction: Cortana; executive direction: JD.

Internal only. The Data name in the credit line is for internal use only.

These notes state the memory find, the evidence, and the proposed fixes as hypotheses to be tested. Master Chief's and Cortana's ideas are filed in their own sections. We will see which proposals hold up.

---

## The find

### What we observed

SuperNemo's CPU-lane pack reads, issued as ordinary buffered reads, shrink Windows Available memory by about 2 GB or more beyond the engine's own resident set. That drop is what trips the RAM guard, not the engine's working set itself.

The engine stays small. In my chain-b runs the peak working set was 1.6 to 2.4 GB. In Chief's confirmation runs, at cache 1536 and at 4096, the working set held at about 0.5 to 0.6 GB through most of a roughly 38 s fill, then jumped. Available still fell by about 2 GB more than the engine's resident set, and both of those runs hit the 0.75 GB floor (705 MB and 226 MB).

The prefill of a 35-token prompt reads about 29 GB of pack data. Those reads are serial and small, about 85 to 104 KB each, one at a time, and deliver only 0.56 GB/s at 8 threads. The same disk on this machine does 1.99 GB/s sequential and 2.3 GB/s with parallel 2 MB reads. Chief measured Pages Input of 120k to 265k per second during the fill and identified it as pack I/O, not swap, so a Pages-Input cap gives false aborts. He retuned the guard to Pages Output above 500/s sustained.

Idle Available on this machine is only about 5 GB of 16 GB. The cause is not yet known. A read-only check is in Cortana's plan (her item 2) and was already running in another lane when these notes were opened.

### Mechanism: first hypothesis, then a correction

My first account was that the buffered pack reads fill the Windows standby cache, and that this is what shrinks Available.

**Master Chief (MC-1) and Cortana (her challenge) independently corrected that framing, and they agree.** Windows Available already counts the standby list, so standby pages should not, by themselves, reduce Available. A fall of about 2 GB below the engine's resident set is more likely the active system cache working set — Memory\Cache Bytes / System Cache Resident Bytes, from cache-manager mapped views created by buffered ReadFile — which does count against Available until it is trimmed, or the modified page list. After trim, those pages become standby and Available should recover.

Until the counters in MC-1 and Cortana's challenge are logged, the list name is not settled. Whichever counter grows about 2 GB beyond the engine's resident set is the cause. A guard that merely treats standby as reclaimable will not fix the drop alone.

### Evidence

Every timing below is **TheWorkstation i5-12450H** (4 P-cores with HT + 4 E-cores, 12 logical CPUs), 16 GB RAM, D: = Crucial P3 2 TB NVMe. The resident set is given next to every speed. Later tests must be labelled the same way.

**SuperNemo CPU lane, chain-b, 8:11 to 8:21 PM ET.** CPU only, no CUDA. `supernemo\sn-engine.exe`, sha256 prefix `dbe3ef837c72d28b`, rebuilt 7:56 PM ET by Chief's r30 build, `-O2 -ffp-contract=off`, source last changed in `36d0241`. Expert cache 1536 MB set in local commit `efcf023`; guards and chains in `28666f7`. All commits local, nothing pushed. Release build. Round 7 planets prompt, max-new 32, MTP draft 3 unless noted, `SN_PROF=1`, BelowNormal. **Result: all 5 jobs failed (ABORTED by the 1.5 GB Available-RAM guard)** during prefill or the first decode token. No STATS line and no SN_PROF report, because both print only on a clean exit. Partial token-stream hash `9a50e7e2b2f54c5b` (first token "Merc" only) was identical at 1, 4 and 8 threads and with speculation off. A full token-stream hash is still pending.

| Run | Threads | Wall before abort | Peak working set | Lowest Available | Bytes read | Avg read size | Effective read rate | Tokens out | Partial hash |
|---|---|---|---|---|---|---|---|---|---|
| sn-cpu-t8 | 8 | 51.1 s | 1,888 MB | 997 MB | 28.77 GB | 104 KB | 563 MB/s | "Merc" | 9a50e7e2b2f54c5b |
| sn-cpu-t4 | 4 | 71.8 s | 1,829 MB | 1,469 MB | 28.50 GB | 104 KB | 397 MB/s | "Merc" | 9a50e7e2b2f54c5b |
| sn-cpu-t8-nospec | 8 | 50.3 s | 1,615 MB | 925 MB | 25.56 GB | 85 KB | 508 MB/s | "Merc" | 9a50e7e2b2f54c5b |
| sn-cpu-t8-b (repeat) | 8 | 50.1 s | 1,903 MB | 1,108 MB | 28.82 GB | 104 KB | 575 MB/s | "Merc" | 9a50e7e2b2f54c5b |
| sn-cpu-t1 | 1 | 257.7 s | 2,408 MB | 1,493 MB | 31.59 GB | 90 KB | 123 MB/s | "Merc" | 9a50e7e2b2f54c5b |

**Chief's confirmation, reported 8:37 PM ET.** Cache 1536 and 4096. Working set about 0.5 to 0.6 GB for most of the ~38 s fill, then a jump. Available dropped about 2 GB more than engine RSS. Both runs hit the 0.75 GB floor: 705 MB and 226 MB. Pages Input 120k to 265k/s was pack I/O, not swap. Idle Available was about 5.2 GB at handoff, and only about 5 GB of 16 GB when the machine is idle.

**Disk and RAM ceilings, `u_cpubench`, chain-a and chain-c.** Bench `u_cpubench.exe`, gcc 16.2.0 `-O2 -static -mavx2 -mfma`, scratch commit `a196483`. CPU, Release, BelowNormal. The first sequential 4-thread disk attempt FAILED on an offset bug; the rerun at offset 24 GiB PASSED. All other disk and RAM rows below passed.

- RAM streaming read, 2 GiB buffer, best of 5: 18.13 / 30.53 / 33.40 GB/s at 1 / 4 / 8 threads, peak working set 2,052 MB.
- Disk, unbuffered sequential 8 MiB: 1,830 MB/s at 1 thread (8:20 PM ET), 1,992 MB/s at 4 threads (rerun); peak working set 12 to 36 MB. An earlier 1-thread figure at 7:31 PM ET was 1,687 MB/s.
- Disk, unbuffered random 2 MiB reads (about an expert's size), 34 GB read: 1,167 / 2,281 / 2,174 MB/s at 1 / 4 / 8 threads; peak working set 6 to 20 MB.

**Prefill volume.** About 29 GB read for a 35-token prompt, roughly 0.8 GB per prompt token. Across 35 tokens the 22-of-512 picks per layer touch most experts, so prefill reads close to the whole expert pool.

**Round 7 profile, for context.** This was the **GPU stream lane, not the CPU lane.** `build\gpustream\bin-x9\sn-engine.exe`, `--gpu-mb 3000`, CUDA, 8 threads, BelowNormal, MTP draft 3, early fetch mode 4, expert cache 4096 MB, same planets prompt, max-new 32 (17 tokens returned), median **0.183 tok/s** over 6 runs (EEF off 0.189), fid-quant load. Script `build\gpustream\round7e.ps1`, log `data\gpustream-2026-11-27\round7\round7e.log`. The resident set next to that median was not recorded in the sources used for these notes. SN_PROF from run x9e-off-1, 4,445 ms per decode pass: routed experts 2,118 ms (47.6%), of which CPU fill of pinned staging was 65 s of the 93 s decode; router 663 ms (14.9%), a 512 × 4096 fp32 gate that should take about 10 ms; Mamba scan 539 ms (12.1%).

**Hit rates.** Measured cache hit rates in the chain-b sources are 18 to 38%. Chief cites about 44% RAM hits in MC-6. That figure should be re-measured at the same `cache_mb` after the read-path change (Cortana 3.4).

---

## Proposed fixes (Mr Data)

Each item is a hypothesis. A test that does not move the named metric, or that breaks the token hash, refutes it as a default-on change. Overlaps with Master Chief and Cortana are marked on the item.

### 1. Unbuffered `FILE_FLAG_NO_BUFFERING` parallel 2 MB reads

**Status:** being built now behind its own flag, default off (`SN_XS_DIRECT` / `SN_XS_PREAD` in this week's scratch).

**Hypothesis:** issuing sector-aligned unbuffered reads of about 2 MB, several in flight, will (a) raise the effective read rate from 0.56 GB/s toward the measured 2.0 to 2.3 GB/s device rate, and (b) stop the cache-manager growth that shrinks Available, because the data never enters the system file cache.

**Overlap:** MC-4 (unbuffered aligned reads straight into the pinned staging buffer) and Cortana 3.4 (sector-aligned `VirtualAlloc`, check the real sector size, overlapped reads at queue depth 4 to 8 rather than one thread per read, per-slot atomics, zero mutexes; the freed RAM goes to the engine's own cache, then re-measure the 44% hit rate).

**Test:** flags off versus on. Tokens and hashes identical at 1, 4 and 8 threads. Then tok/s, bytes read per token and per prefill, fill ms and GB/s, and the memory counters from MC-1 / Cortana 1, against the 4-new-token flags-off baseline (1024 MB cache, 8 threads, twice). Cold runs compared to cold runs. Resident set beside every speed. TheWorkstation i5-12450H, CPU, Release, commit and build recorded.

**Confirm:** hash-identical; read rate clearly above the 0.56 GB/s baseline; Available no longer falls about 2 GB beyond engine RSS, with Cache Bytes / System Cache Resident Bytes (or whichever MC-1 names) flat; a verified tok/s gain.

**Refute:** hash mismatch; no rate gain; or Available still falls by the same margin with the same counter growth.

### 2. File access hints (`SEQUENTIAL_SCAN` or `RANDOM_ACCESS`)

**Hypothesis:** telling the cache manager the access pattern (`FILE_FLAG_SEQUENTIAL_SCAN` or `FILE_FLAG_RANDOM_ACCESS`) on the existing buffered path will either reduce cache growth or improve prefetch enough to matter, without going unbuffered.

**Overlap:** Cortana 3.3, the one-line A/B of `FILE_FLAG_SEQUENTIAL_SCAN` on the buffered path. That is the first code change in her order.

**Test:** one-line A/B, flag default off, hash-identical at 1, 4 and 8 threads, same memory counters and tok/s against the flags-off baseline, cold versus cold.

**Confirm:** hash-identical, and either a clear tok/s or bytes-per-token gain, or a clear drop in the cache-resident counter, without a hash change.

**Refute:** no movement in those metrics, or a hash mismatch.

### 3. Memory-mapped reads with explicit unmap or `OfferVirtualMemory`

**Hypothesis:** mapping the pack and unmapping or offering pages after use will keep the resident set and Available under control while still feeding the engine.

**Overlap:** Cortana 3.7. She expects mapped reads with unmap to lose to unbuffered, and places them last, only if needed.

**Test:** only after unbuffered reads are measured. Hash-identical at 1, 4 and 8 threads; tok/s, bytes read, and memory counters versus the unbuffered flag and versus flags-off.

**Confirm:** hash-identical, and better Available or tok/s than unbuffered (or than flags-off, if unbuffered failed).

**Refute:** worse than unbuffered on rate or memory, a hash mismatch, or a working-set spike. Today's first-touch mmap of the U packs ran at 233 to 442 MB/s, 4 to 7 times slower than large explicit reads (U4 first touch 17.1 s at 233 MB/s, peak working set 3,800 MB; warm re-touch 2.3 to 8.7 GB/s).

### 4. Group each layer's expert reads into larger contiguous reads, and order the prefetch to match

**Hypothesis:** at read time, coalescing adjacent extents and issuing one large read per contiguous run, with prefetch ordered the same way, will cut the read-call count and raise fill GB/s without a pack format change.

**Overlap:** MC-5 (re-lay out the pack so each expert is contiguous and 2 MB-aligned, in routing order) and Cortana 3.6 (coalesce adjacent extents at read time first; a pack re-layout is a format change, so propose it only with numbers).

**Test:** read-time coalesce first, its own flag, default off. Reads per token, fill GB/s, bytes read, hash-identical at 1, 4 and 8 threads. Only if those numbers justify it, propose a pack re-layout and re-test the same metrics.

**Confirm:** fewer reads per token and higher fill GB/s, hash-identical.

**Refute:** no change in reads per token or fill GB/s, or a hash mismatch.

### 5. Cut the prefill's 29 GB by batching tokens through each layer, so every expert is read once per batch

**Hypothesis:** the 29 GB prefill is the result of reading experts per token, so the same expert is fetched many times across the prompt. Gathering the routes of every prompt token in a layer, reading each needed expert once, and running all of its tokens, will cap prefill bytes at or below the pack size.

**Overlap:** Cortana 3.1, which she calls the biggest lever. She applies the same rule to the MTP verify pass.

**Test:** bytes read per prefill (primary), then tok/s. The prefill byte count can never exceed the pack size if the hypothesis holds. Hash-identical at 1, 4 and 8 threads, cold versus cold.

**Confirm:** prefill bytes fall well below about 29 GB and do not exceed the pack size; tokens and hashes match the unbatched path.

**Refute:** prefill bytes stay near 29 GB, or a hash mismatch.

### 6. Guard policy: do not treat pack I/O as paging; use the counters the cause test names

**Hypothesis, corrected.** My first wording was "treat standby memory as reclaimable." That is not sufficient, and is partly misplaced, because standby already counts as Available (MC-1 and Cortana's challenge). The live policy is Chief's retune and Cortana's approved guard: trip on sustained hard page faults per second, with Pages Output above 500/s as Chief's retune, Available below 0.75 GB as the hard floor only while JD is off the machine (the 1.5 GB floor returns if JD is back on), and commit charge against its limit as a second signal. The hypothesis is that this guard will let a run finish when the drop is cache-manager growth or pack I/O rather than swap, without paging the machine.

**Overlap:** MC-1 (the cause test that tells the guard which counter matters) and Cortana's challenge (a standby-reclaimable guard alone will not fix it; keep the approved guard).

**Test:** after the MC-1 / Cortana 1 logs, confirm the guard trips only when Pages Output / hard faults are sustained or Available is under the floor, and does not trip on Pages Input from pack reads or on standby growth. The 4-new-token baseline must be able to finish when JD is off the machine and the floor is 0.75 GB.

**Confirm:** false aborts from pack I/O stop; the run still dies if the machine starts writing pages out or Available breaks the floor; JD's session is not paged.

**Refute:** still aborts on pack I/O alone, or fails to abort when Pages Output / hard faults show real paging.

### 7. The router's cost

**Hypothesis:** the router's 0.66 s per token in Round 7 (about 15% of a 4.4 s decode pass) is far above the about 10 ms a 512 × 4096 fp32 gate in RAM should take. The time is therefore pool or wake-up overhead, disk reads of router weights, or dequantizing every token, not the math itself. Pinning or caching the router in fp32/bf16 should bring it near 10 ms if the cause is I/O or dequant.

**Overlap:** Cortana 3.2 (pin every non-expert weight in RAM: router, attention, Mamba, shared experts and embeddings; check whether the 0.66 s is disk reads or dequantizing every token).

**Test:** SN_PROF router time with non-expert weights pinned and resident, versus not; bytes read for the router per token; hash-identical at 1, 4 and 8 threads. TheWorkstation i5-12450H, resident set reported, CPU or CUDA named. (Round 7's 0.66 s was on the GPU stream lane with CPU-side routing.)

**Confirm:** router time falls toward about 10 ms with tokens unchanged.

**Refute:** router time stays near 0.66 s after the weights are resident, in which case the leftover is thread-pool or wake-up cost and needs a different fix.

---

## Master Chief's ideas

Credit: Master Chief.

- **MC-1.** Test the standby theory first. Windows Available already counts the standby list. Buffered `ReadFile` lands first in the system cache working set (Memory\Cache Bytes), which does count against Available until it's trimmed. Test: log Cache Bytes, Standby Cache Normal/Reserve/Core, Modified Page List Bytes and Pool Nonpaged Bytes every second. Whichever grows about 2 GB beyond the engine's resident set is the cause.
- **MC-2.** WDDM shared GPU memory. With `--gpu-mb 3000` on the 4 GB card plus about 400 MB of desktop use, the driver may back VRAM overflow with system RAM. Test: log GPU Process Memory Shared Usage and Dedicated Usage, then rerun at `--gpu-mb 2500` and compare.
- **MC-3.** Pinned host staging. `cudaHostAlloc` or `cudaHostRegister` pages may not show in the resident set. Test: count the pinned bytes, and compare Committed Bytes against Available.
- **MC-4.** Unbuffered aligned reads straight into the pinned staging buffer. This skips the RAM-cache copy and targets the 75% CPU-fill share. Test: fill ms and GB/s, hash-identical.
- **MC-5.** Re-lay out the pack. Store each expert contiguous and 2 MB-aligned, in routing order, so a miss is one large read. Test: reads per token and fill GB/s, with an identical hash.
- **MC-6.** Frequency-aware cache. Keep an LFU hot set per layer instead of pure LRU; RAM hits are about 44%. Test: hit rate and tok/s at the same `cache_mb`.
- **MC-7.** Predictive prefetch. Run layer L+1's router early on layer L's hidden state, or use a history table. Test: prefetch precision, wasted reads, and decode tok/s, with matching tokens.

**Chief's test order:** MC-1, MC-2 and MC-3 first (measurement only), then unbuffered reads plus MC-4, then MC-5, MC-6 and MC-7.

---

## Cortana's ideas

Credit: Cortana.

**1. Challenge.** Standby pages already count inside Available. A fall of about 2 GB below the resident set is more likely the active system cache working set (cache manager mapped views from buffered `ReadFile`) or the modified list. A guard that treats standby as reclaimable won't fix it alone. Keep the approved guard: sustained hard faults per second, a 0.75 GB floor only while JD is off the machine, and commit charge against its limit as a second signal. Test, read-only: log Available Bytes, Standby Cache Normal/Reserve/Core, Modified Page List Bytes, System Cache Resident Bytes, Pages Input/sec and Committed Bytes every second. Use RAMMap only if it's already installed.

**2.** A read-only idle check of the roughly 11 GB held at idle: processes by working set and private bytes, Pool Nonpaged and Paged, and Hyper-V/WSL VMMem. Report only.

**3. Additions**

- **3.1** Expert-major prefill, the biggest lever. Per layer, gather the routes of every prompt token, read each needed expert once, and run all of its tokens. Metric: bytes read per prefill; it can never exceed the pack size. The same applies to the MTP verify pass.
- **3.2** Pin every non-expert weight in RAM: router, attention, Mamba, shared experts and embeddings. Check whether the router's 0.66 s is disk reads or dequantizing every token. A cached fp32/bf16 router should bring it near about 10 ms.
- **3.3** `FILE_FLAG_SEQUENTIAL_SCAN` on the buffered path, as a one-line A/B test.
- **3.4** Unbuffered details: sector-aligned `VirtualAlloc` buffers (check the real sector size), overlapped reads at queue depth 4 to 8 rather than one thread per read, per-slot atomics with zero mutexes. The freed RAM goes to the engine's own cache; re-measure the 44% hit rate.
- **3.5** Temporal-locality prefetch: read the previous token's layer L+1 experts during layer L, on top of `SN_XS_OVERLAP`. Count useful versus wasted bytes.
- **3.6** Coalesce adjacent extents at read time first. A pack re-layout is a format change, so propose it only with numbers.
- **3.7** Memory-mapped reads with unmap go last; she expects them to lose to unbuffered.
- **3.8** Windows Defender: check the exclusions read-only. Changing them is JD's call.

**4. Measurement.** Primary metrics: bytes read per token and per prefill, then tok/s, real-world on TheWorkstation. Compare cold runs to cold runs. Every flag must be hash-identical at 1, 4 and 8 threads.

**5. Cortana's order.** 1.3 and 2 first, then 3.3, then 3.4, then 3.2, then 3.1, then 3.5 and 3.6, and 3.7 only if needed. One flag at a time, default off, BelowNormal, scratch only, no pushes, no GSM.

---

## Test plan (order per Cortana, who directs the roadmap)

Where they meet: Chief's MC-1 and Cortana's challenge agree, and both independently corrected the standby framing. The order below is Cortana's. Chief's measurement-only items and my items are mapped onto it, not run ahead of it. One flag at a time, default off, BelowNormal, scratch only, no pushes, no GSM. U8 jobs stay parked until the read-path work is done. Never page the machine if JD is back on it; if he is, the 1.5 GB Available floor returns. Primary metrics: bytes read per token and per prefill, then tok/s, real-world on TheWorkstation i5-12450H, with the resident set beside every speed. Cold runs compared to cold runs. Every flag hash-identical at 1, 4 and 8 threads. Commit, build type, CPU or CUDA, thread count, hash, and failures listed with each result.

Cortana's "1.3 and 2 first" is read here as the read-only counter log under her challenge (the third bullet of item 1) and her item 2 (the idle check). The already-approved 4-new-token flags-off baseline from her earlier 1.3 (1024 MB cache, 8 threads twice, plus a 1-thread hash check) belongs in that same first measurement window, with those counters running, because every later flag is scored against it.

1. **Measurement first (Cortana 1.3 and 2; MC-1; flags-off baseline; Data item 6 uses the result).**
   - Read-only, every second: Available Bytes, Cache Bytes, System Cache Resident Bytes, Standby Cache Normal/Reserve/Core, Modified Page List Bytes, Pool Nonpaged Bytes, Pages Input/sec, Pages Output/sec or hard faults/sec, and Committed Bytes. Use RAMMap only if it is already installed. Whichever counter grows about 2 GB beyond the engine's resident set is the cause (MC-1, Cortana 1).
   - Read-only idle check of the roughly 11 GB held at idle: processes by working set and private bytes, Pool Nonpaged and Paged, and Hyper-V/WSL VMMem. Report only (Cortana 2).
   - Flags-off baseline: 4 new tokens, 1024 MB cache, 8 threads twice, and the full token hash at 1 and 8 threads. Report decode and prefill tok/s as real-world on TheWorkstation, plus bytes read per token and per prefill, with the resident set beside each speed.
   - Read-only Defender exclusions check (Cortana 3.8) may be done in this window. Changing exclusions is JD's call.
   - **MC-2 and MC-3** are measurement-only and were first in Chief's order after MC-1. They apply to the GPU stream lane (`--gpu-mb 3000`, pinned host staging) and do not block the CPU-lane counter log, idle check, or baseline. Log them when a GPU-lane run is scheduled: GPU Process Memory Shared Usage and Dedicated Usage, then a compare at `--gpu-mb 2500` (MC-2); count pinned bytes and compare Committed Bytes against Available (MC-3).
2. **Then Cortana 3.3 (Data item 2):** `FILE_FLAG_SEQUENTIAL_SCAN` on the buffered path, one-line A/B, default off.
3. **Then Cortana 3.4 (Data item 1, MC-4):** unbuffered sector-aligned parallel reads, overlapped at queue depth 4 to 8, per-slot atomics, zero mutexes. Prefer straight into the pinned staging buffer where that applies (MC-4). Freed RAM goes to the engine's own cache. Re-measure the 44% hit rate. Default off until it is a verified gain.
4. **Then Cortana 3.2 (Data item 7):** pin every non-expert weight in RAM and time the router. Decide whether the 0.66 s is disk, dequant, or pool overhead.
5. **Then Cortana 3.1 (Data item 5):** expert-major prefill, and the same treatment for the MTP verify pass. Primary metric: bytes read per prefill, which can never exceed the pack size.
6. **Then Cortana 3.5 and 3.6 (Data item 4; MC-7 related; MC-5 only with numbers).** Temporal-locality prefetch on top of `SN_XS_OVERLAP`, counting useful versus wasted bytes (3.5, and a concrete form of MC-7). Coalesce adjacent extents at read time first (3.6, Data item 4). A pack re-layout (MC-5) is a format change and is proposed only if those numbers justify it.
7. **Cortana 3.7 only if needed (Data item 3):** memory-mapped reads with explicit unmap or `OfferVirtualMemory`. She expects them to lose to unbuffered.
8. **MC-6, frequency-aware cache,** is not in Cortana's numbered order. Propose it after 3.4's hit-rate re-measure, still as its own flag, default off, scored on hit rate and tok/s at the same `cache_mb`.

---

## Measurement standards

List all of the following wherever a result is cited: hash, thread count, CPU or CUDA, commit, build type, and failures as well as passes. Results must be hash-identical across thread counts (1, 4 and 8) before a flag may go on by default. Label every timing **TheWorkstation i5-12450H**, and give the resident set beside every speed number. Primary metrics are bytes read per token and per prefill, then tok/s, real-world on this machine. Compare cold runs to cold runs.

## Open items at the time of writing

- The 4-new-token flags-off baseline, the full token hash, and SN_PROF on a clean CPU-lane exit are still pending.
- The unbuffered read flag is being built and measured in this week's scratch; no default-on decision yet.
- U8 at 4 and 1 threads, U8 B=64 prefill, and the U8 reference decoder remain parked (they need about 9 GB available).
- The cause of the roughly 11 GB held at idle is not yet reported.
- No GSM runs. No pushes.
