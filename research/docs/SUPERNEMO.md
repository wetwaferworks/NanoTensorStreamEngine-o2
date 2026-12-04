# SuperNemo: a 120B-parameter model on a 4 GB card

Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX.

SuperNemo is NVIDIA's Nemotron 3.5 Super VL (120B-A12B): a hybrid Mamba, attention and mixture-of-experts model with a vision tower. Each of its MoE layers holds 512 small expert networks and each token uses 22 of them, so one token touches about 880 experts. The engine in `supernemo/` is pure C99 with zero mutexes, reads the packed model from disk, and speaks the same chat protocol as Little Nemo. This page is the plain-language overview. The detailed guides are [supernemo/README.md](../../experiments/supernemo/README.md) and [supernemo/GPU-EXPERT-STREAM.md](../../experiments/supernemo/GPU-EXPERT-STREAM.md); how much intelligence survives is in [INTELLIGENCE-RETENTION.md](INTELLIGENCE-RETENTION.md).

## The pieces

| piece | what it does | default |
|---|---|---|
| Dense Tensor Compute (DTC) | multiplies straight from the compressed blocks, so a weight matrix is never rebuilt in memory | on |
| Expert cache | keeps recently used experts in RAM (1,024 MB budget by default, stepping down to 512 MB when that is what lets pinning fit; see [Runtime options](#runtime-options)), in pinned memory laid out like a card slot so one copy sends an expert to the card; an optional VRAM tier mirrors the hottest. Which experts stay is decided on the main thread from token counts, so the cache never changes an answer | on |
| GPU expert stream | missing experts go to the card in their compressed form (about 1.9 MB each), are expanded and computed there, and their slots are reused by the next token | on when `--gpu-mb` is above 0 |
| MTP speculative decoding | the checkpoint's own multi-token head drafts 3 tokens, and the main pass checks them in one go; output is identical to plain greedy decoding. In the one run that measured it, 12 of 15 drafts (about 80 percent) were accepted; that rests on only 5 cycles, so read it as a rough figure | on (`--no-spec` turns it off) |
| Early expert fetch (EEF) | while the card works on one layer, the next layer's router is run early and its likely experts are sent ahead | on, mode 4 |
| Pinned non-expert weights (CPU lane) | the 282 matrices that are not routed experts (2,865.6 MB on the real pack) stay in RAM instead of being read from the pack every token. Skipped automatically when Available memory at load is below their size + the RAM expert cache + a 4,800 MB margin, and when the CUDA lane holds them | on (`SN_XS_PIN=0` turns it off) |
| Whole-prompt prefill (CPU lane) | the whole prompt (up to 2,048 tokens per pass) goes through each layer in one expert-major pass, so each routed expert is read once per layer instead of once per 128-token chunk | on (`SN_XS_PFX_WHOLE=0` turns it off) |

JD's rule: a speed feature that is verified to give identical results is on by default, and each one has an off switch. The full list of options, with their fallbacks and measurements, is under [Runtime options](#runtime-options).

## Early expert fetch modes

`SN_XS_PFMODE` picks how early fetch works. In the default mode the early router guess is right about 87 percent of the time (258 wrong of 2,043 early sends), and a wrong guess costs a copy, never a wrong answer.

| mode | what it does |
|---|---|
| 1 | guesses are read from the pack on the main thread and not kept (the first version) |
| 2 | the same reads, but the guesses are kept in the RAM cache |
| 3 | only guesses already in the RAM cache are sent early; the disk is never read for a guess |
| 4 (default) | mode 3, plus the other guesses are read from the pack on a helper thread while the main thread computes, and become cache entries at the next planning step |

The first version made decoding slower than no early fetch at all, because it read from the disk on the main thread and starved the cache. Mode 4 fixes the cache (5,600 hits against 4,812 with early fetch off) and overlaps the reads.

## Two lanes, two hashes

Without `--gpu-mb` the engine runs on the CPU lane, the reference path the card is checked against. On the card SuperNemo runs in two lanes, and the numbers for one do not describe the other.

| lane | how to run it | decode speed | against the CPU |
|---|---|---|---|
| stream-only | `--gpu-mb 0`: routed experts go through the card, dense tensors stay on the CPU | about 0.025 to 0.035 tok/s | **identical**: whole-model hash `b0c32d2989f86f69` on the CPU and on this lane |
| dense 3000 MB | `--gpu-mb 3000`: dense tensors resident on the card, plus the expert stream | about 0.1 to 0.3 tok/s | **different**: hash `5dacc350426a9506`, because the card's dense kernels differ from the CPU's by float noise |

The 0.1 to 0.3 tok/s figures and the 5 of 5 quiz come from the dense lane. The bit-identical result comes from the stream-only lane. Neither lane has been compared with the raw checkpoint.

## Speed, real-world (dense lane, `--gpu-mb 3000`)

Round 7 (2026-11-28), on an Intel Core i5-12450H with an RTX 3050 Ti 4 GB and 16 GB RAM: median decode speed over 17 generated tokens, MTP on, `--gpu-mb 3000`, 8 threads at below-normal priority, same prompt for every run. Other jobs were using the CPU and the card, and one configuration moved by up to 60 percent from load alone (0.150 to 0.251 tok/s for early fetch off), so read the ratios.

| early fetch | runs | median decode tok/s | RAM cache hits | pack reads | early sends (wrong) |
|---|---|---|---|---|---|
| off | 6 | 0.189 | 4,812 | 17,975 | 0 |
| **mode 4 (default)** | 6 | 0.183 | 5,600 | 18,249 | 2,043 (258) |
| mode 3 | 4 | 0.171 | 4,812 | 17,975 | 2,021 (239) |
| mode 2 | 2 | 0.161 | 5,544 | 19,209 | 5,148 (1,372) |
| mode 1 | 2 | 0.165 | 3,817 | 20,145 | 5,148 (1,372) |

Honest reading: modes 1 to 3 are clearly slower, and mode 4 ties with early fetch off within the noise (0.183 against 0.189 median); it does not beat it by a margin on this disk-bound machine. It stays on by default, as JD decided, while profiling looks for the next gain. Draft lengths of 1, 2 and 3 tokens all landed inside the noise, so the default stays 3.

About 0.1 to 0.3 tokens per second is what the dense lane gives on this card, and JD agreed that is realistic; the stream-only lane is slower, about 0.025 to 0.035. The 10 and 30 tokens per second goals are for Little Nemo.

## Same answers, checked

| check | result |
|---|---|
| whole-model logits hash on the real pack, stream-only lane (no dense GPU lane): CPU 12 threads, GPU stream 12 threads, stream 4 threads, CPU 4 threads | all `b0c32d2989f86f69`, identical to the CPU |
| dense 3000 MB lane, with and without the stream | `5dacc350426a9506` with and without the stream; this differs from the CPU hash by design (its own float kernels, known and unchanged) |
| tiny test packs, all four early fetch modes, 3-slot and 5-slot runs that force eviction | identical hashes across 1, 4 and 8 threads (116 and 166 checks, 0 failed) |
| quiz subset: square root, capital of Australia, helium symbol, 1776, largest planet | 5 of 5 on the final build, run on the dense lane (so not under the CPU-identical hash) |
| CPU-lane read options on the real pack (pinning, whole-prompt prefill, the sequential-scan hint, unbuffered reads and their prefill windows; margin and fallback paths) | every run's tokens identical to the default path for the same prompt and length (token SHA-256), 0 mismatches |
| the same options on the tiny packs (`test_sn_r32` at 1, 4 and 8 lanes, and `test_sn_dread`) | every logits hash equal to the default path (251 checks and 119,283,247 checks, 0 failed; `test_sn_r32` has 341 checks since the cache step-down cases were added, 0 failed) |
| the expert cache default (1,024 MB, stepping down to 512 MB) on the tiny pack, through `sn-engine` | the same tokens with the cache at 1,024 MB, stepped down to 512 MB, unpinned at 1,024 MB, and set explicitly to 1,024 and 4,096 MB, each at 1, 4 and 8 threads |

The hash comparison shows that the speed features do not change the model's output in the stream-only lane; the dense lane has its own float noise and a different hash. It compares the pack with itself on another path; it does not compare against the raw checkpoint.

## Run it

```
supernemo\build.bat
sn-engine.exe --pack <pack-dir>\nemotron-3.5-super-vl --config <checkpoint>\config.json --tokenizer <checkpoint>\tokenizer.json ^
    --threads 8 --below-normal --ask "your question"
```

`--pack` takes the pack's prefix: the path of the `.nq2` file without its extension. The shapes file defaults to `<prefix>.shapes.tsv` (`--shapes` overrides it). Without `--gpu-mb` the engine runs on the CPU lane, where pinning and whole-prompt prefill are on by default. Add `--gpu-mb 3000` for the dense GPU lane, or `--gpu-mb 0 --gpu-experts` for the stream-only lane.

Without `--ask` it speaks chat protocol v3 on stdin and stdout. Useful switches: `--no-spec`, `--no-prefetch`, `--no-pinned-cache`, `--no-gpu-experts`, `--cache-mb N`, `--draft-len K`. Every switch and environment option is listed under [Runtime options](#runtime-options).

## Chat in the GUI

The NTSE chat window talks to `sn-engine` over protocol v3 and streams its tokens as they arrive; see [GUI.md](GUI.md#chatting-with-supernemo) for how to start it (the NanoQuatTwo console's **Chat with SuperNemo...** button, or `python tools/nq2_chat.py`). The chat runs on the CPU lane by default, so it gets the CPU-lane read options below.

One real exchange, measured on 2026-11-30 on an Intel Core i5-12450H machine (12 threads, 16 GB RAM, Windows; RTX 3050 Ti not used; CPU lane, 8 threads, below-normal, RAM expert cache 4096 MB, MTP on; other jobs were running on the machine, so read the numbers as real-world, not best case). This was measured before pinning and whole-prompt prefill became the default. Prompt: "Name the three primary colors of light, separated by commas." Reply: `red, green, blue` (5 tokens).

| path | threads | prefill (29 prompt tokens) | decode | wall |
|---|---|---|---|---|
| `sn-engine --ask` | 8 | 44.5 s (0.65 tok/s) | 5 tokens at 0.168 tok/s (5.96 s per token) | 76.5 s |
| `sn-engine --ask` | 4 | 53.3 s (0.54 tok/s) | 5 tokens at 0.122 tok/s (8.17 s per token) | 96.0 s |
| through the chat window | 8 | 43.5 s to the first token | 5 tokens at 0.143 tok/s (6.98 s per token) | 79.9 s from send to done |

The tokens (`red`, `,`, ` green`, `,`, ` blue`) are identical in all three runs, and the engine's speculation and cache counters match between the 4- and 8-thread runs. This is one prompt and five tokens, so the speeds carry the usual load noise; the lane tables in this guide are the better guide.

## Runtime options

Every option below is meant to be exact: it changes where bytes come from or how work is ordered, never the arithmetic. `test_sn_r32` (pinning, whole-prompt prefill, unbuffered reads and their prefill windows, the fp32 router) and `test_sn_dread` (unbuffered reads, the sequential-scan hint) check that on the tiny packs, and every option measured on the real pack gave the same tokens there (token SHA-256). `SN_XS_BIGREAD`, `SN_XS_READAHEAD` and `SN_XS_OVERLAP` have no test of their own yet. Following JD's rule, an option that is verified to give identical results and is measured to be faster is on by default with an off switch; everything else is opt-in.

Command-line switches are in the [engine guide](../../experiments/supernemo/README.md#speed-features-dtc-hot-expert-cache-gpu-expert-stream-speculative-decoding) and the [GPU expert stream guide](../../experiments/supernemo/GPU-EXPERT-STREAM.md#switches). The environment options are these. An option set to `1` means the variable's value is exactly `1`.

### On by default (CPU lane)

| option | default | to turn it off | what it does | when it falls back | measured effect (real-world, see below) |
|---|---|---|---|---|---|
| `SN_XS_PIN` | `1` on the CPU lane; off when the CUDA lane is planned (`--gpu-mb` above 0 or `--gpu-experts`), since the card already holds these tensors | `SN_XS_PIN=0` | Loads the 282 matrices that are not routed experts (lm_head and the layers' Mamba, attention, latent and shared-expert projections; 2,865.6 MB on the real pack, as the engine counts MB) into RAM once at load, so decode stops re-reading them from the pack every token. `SN_XS_PIN=2` also pins the embedding table. `SN_XS_PIN=1` or `2` forces pinning on the GPU lane too. | At load the engine adds up the exact bytes it would pin and reads the machine's Available memory. It pins if Available is at least the pinned size + the RAM expert cache (`--cache-mb`, default 1,024 MB) + a margin (`SN_XS_PIN_MARGIN_MB`, default 4,800 MB). If that does not fit and the cache is at its default, it tries a 512 MB cache instead and, if that fits, pins and runs with the smaller cache. Otherwise it runs unpinned with the 1,024 MB cache, reading the same bytes from disk. Each of the three paths logs one line. An explicit `--cache-mb` (or `cache_mb` in the ini) is used as given, with no step-down. The check also applies to an explicit `SN_XS_PIN=1` or `2`. | Decode +26 to +37% across the recorded pairs, decode disk traffic per token -58 to -61%; costs 2,865.6 MB of RAM |
| `--cache-mb` (RAM expert cache) | 1,024 MB on both lanes (was 4,096 MB until 1 December) | `--cache-mb 0` turns the cache off; any other value sets the size | Keeps recently used routed experts in RAM so they are not read from the pack again. | On the CPU lane, when pinning does not fit with 1,024 MB but does with 512 MB, the default steps down to 512 MB and pinning stays on (one log line). An explicit `--cache-mb` or ini `cache_mb` is used as given. | Pinned decode 0.2815 / 0.2829 tok/s at 1,024 MB against 0.2693 / 0.2720 at 512 MB; expert cache hit rate 12.2% against 6.6% |
| `SN_XS_PFX_WHOLE` | `1` on the CPU lane; off when the CUDA lane is planned (not measured there) | `SN_XS_PFX_WHOLE=0` | Prefills the whole prompt in one expert-major pass per layer, up to `SN_XS_PFX_MAX` tokens (default 2,048), instead of 128-token chunks, so each routed expert is read once per layer for the whole prompt rather than once per chunk. Longer prompts run in passes of `SN_XS_PFX_MAX` tokens. `SN_XS_PFX_WHOLE=1` turns it on for the GPU lane. | It needs no fallback: prompts of 128 tokens or fewer already fit in one chunk, so for them the result and the cost are the same as before. | Prefill of a 295-token prompt +53 to +55%, prefill disk traffic per prompt token -56% |

**Why the expert cache defaults to 1,024 MB with a step to 512 MB.** Until 1 December the default was 4,096 MB, and with it pinning needed about 11,762 MB Available at load (2,865.6 + 4,096 + 4,800), so on a 16 GB machine it almost never engaged. The smaller cache costs little: in the pinned runs on record, decode was 0.2815 and 0.2829 tok/s with a 1,024 MB cache and 0.2693 and 0.2720 tok/s with 512 MB (same prompt and reply, identical tokens), and unpinned decode was about the same at 512 and 1,024 MB (0.189 to 0.191 against 0.1884 tok/s). A 4,096 MB cache was not measured side by side on the CPU lane.

**Why the margin stays at 4,800 MB.** It was checked against the five pinned runs on record with the margin set to 0 (caches of 512 and 1,024 MB, 4 and 32 new tokens). In those runs Available fell between 2,235 and 2,746 MB further than the pinned size and the cache account for: engine buffers plus the system file cache that buffered pack reads fill. Available dipped to between 1,078 and 2,075 MB. Keeping the 1.5 GB floor free for the rest of the machine therefore needs a margin of at least 2,746 + 1,536 = 4,282 MB. 4,800 MB leaves about 0.5 GB of headroom on top, which covers whole-prompt prefill's workspace up to prompts of about 1,600 tokens (the recorded runs used a 35-token prompt). The overshoot did not grow with the cache size, so one margin serves both caches. With it, pinning needs about 8,690 MB Available at load with the 1,024 MB cache (2,865.6 + 1,024 + 4,800) and about 8,178 MB with the 512 MB cache. **On the 16 GB test machine, which had 7.2 to 8.2 GB Available when idle, pinning with the 1,024 MB cache needs a quieter machine than any idle reading on record; the step to 512 MB pins when about 8.2 GB is free, at the top of that range; below that the engine runs unpinned.** The pinned measurements below were taken before the memory check existed, or with the margin set to 0. A fallback gives the same output as before pinning existed, at unpinned speed. `SN_XS_PIN_MARGIN_MB=N` sets a smaller margin on purpose, for unattended runs: with `1536`, pinning needs only about 4.9 GB Available at cache 512, but in runs with that margin Available dipped to about 1.0 GB. `0` leaves no margin at all (the pinned size and the cache must still fit). `SN_XS_PIN_AVAIL_MB` replaces the measured Available with a number and is for tests only.

Whole-prompt prefill allocates its workspace for the whole pass: about 320 KB per prompt token on this model, computed from the buffer sizes in the code (about 41 MB for a 128-token chunk, about 94 MB at 295 tokens, about 650 MB at the 2,048-token cap). At 295 tokens the measured peak working set rose from 2,110 to 2,126 MB. **Prompts longer than 295 tokens have not been measured**, for speed or for memory; `SN_XS_PFX_MAX` lowers the cap if memory is short.

### Opt-in (off by default)

| option | what it does | lane | why it is off |
|---|---|---|---|
| `SN_XS_SEQSCAN=1` | opens the pack files with the Windows sequential-scan hint (`FILE_FLAG_SEQUENTIAL_SCAN`) and nothing else; no effect on other systems | any, Windows only | **no gain**: decode 0.1754 against 0.176 tok/s |
| `SN_XS_DIRECT=1` | unbuffered pack reads (Windows `FILE_FLAG_NO_BUFFERING` with overlapped I/O, Linux `O_DIRECT`): each read is widened to whole sectors, split into 2 MiB chunks, and up to `SN_XS_DIRECT_QD` chunks (default 8, 1 to 16) are in flight at once from the calling thread, with no helper threads and no locks. The file cache does not grow | any | **slower**: decode 0.130 against 0.188 tok/s, prefill 0.37 against 0.826 |
| `SN_XS_DIRECT_PF=1` | with `SN_XS_DIRECT`, each lane reads its packed rows for dense prefill in windows of up to 2 MiB in one batch of overlapped reads | any | helps only `SN_XS_DIRECT`: its prefill 0.37 to 0.714 tok/s, still below the default 0.826 |
| `SN_XS_ROUTER32=1` | widens each router gate to fp32 once at load and scores four experts per pass; the scores are bit-identical | any | **not measured end to end**: a micro-benchmark of the router loop alone ran about 1.5x faster |
| `SN_XS_BIGREAD=1` | opens the pack files for large sequential reads: a 2 MiB stdio buffer on every system, plus the sequential-scan hint on Windows | any | **not measured on its own** |
| `SN_XS_READAHEAD=1` | on the GPU expert stream, reads the next expert for a lane ahead of time | GPU stream | **not measured** |
| `SN_XS_OVERLAP=1` | on the GPU expert stream, issues the staging reads as one wave so pack reads overlap the card's compute | GPU stream | **not measured** |
| `SN_XS_IOSTATS=1` | after each turn, prints an `IO` line with the bytes read from the pack and from pinned RAM, read calls, and disk bytes per prompt token and per generated token, split at the end of prefill | any | a diagnostic; it only counts |

### Other environment options

| option | what it does |
|---|---|
| `SN_XS_PFMODE=1..4` | how early expert fetch works on the GPU stream (default 4; see [Early expert fetch modes](#early-expert-fetch-modes)) |
| `SN_XS_PREFETCH=0`, `SN_XS_PINNED=0`, `SN_XS_SLOTCAP=0` | turn off the three GPU-stream speed-ups for tests (the same as `--no-prefetch`, `--no-pinned-cache` and `--no-slot-cap`) |
| `SN_XS_MAX_SLOTS=N` | caps the GPU stream's expert slots, so tests can force eviction |
| `SN_XS_POLICY=hot` | keeps the most used experts in their card slots instead of the least recently used rule; more slot hits, no clear speed change, so not the default |
| `SN_PROF=1` | prints `PROF` lines on stderr after each turn: time per kind of work, router predictability, stream stages, MTP drafts. It only measures |
| `SN_NVRTC=PATH` | the NVRTC library to load (otherwise it is found under `CUDA_PATH`) |
| `NEMO_CALIB_FILE=PATH` | the hardware calibration file the stream sizes itself from (default `%LOCALAPPDATA%\NemoChat\nemo-calib.txt`) |

## CPU-lane read options, real-world

Machine: Intel Core i5-12450H (12 logical CPUs; every run on 8 threads), 16 GB RAM, RTX 3050 Ti 4 GB present but not used (CPU lane: no `--gpu-mb`, `--no-gpu-experts`), Windows, below-normal priority, release build (MSYS2 gcc 16.2.0, `-O2`), a fresh process per run, 2026-11-30 and 2026-12-01. Other work ran on the machine at times, so every timing is real-world. Prompts: a 35-token prompt and a 295-token prompt; with `--max-new 32` the model ends its reply after 17 tokens. Disk bytes come from the engine's own counters (`SN_XS_IOSTATS`), in GB of 10^9 bytes. Every run below produced exactly the same tokens as the default path for the same prompt and length (token SHA-256 compared).

| option | what was measured | without | with |
|---|---|---|---|
| `SN_XS_PIN` (on) | decode, 35-token prompt, 16 new tokens, expert cache 512 MB | 0.2304 tok/s | 0.2999 / 0.3013 tok/s (two runs) |
| | decode, 17-token reply, expert cache 512 MB | 0.2130 tok/s | 0.2695 tok/s |
| | decode, 35-token prompt, 4 new tokens, expert cache 1024 MB | 0.1884 tok/s | 0.2579 tok/s |
| | decode, 35-token prompt, 16 new tokens, expert cache 1024 MB | 0.2403 tok/s | 0.3166 tok/s |
| | decode disk per generated token | 2.89 to 3.93 GB | 1.12 to 1.60 GB |
| | peak working set (cache 512 / 1024 MB) | 1,575 / 2,094 MB | 4,443 / 4,968 MB |
| `SN_XS_PFX_WHOLE` (on) | prefill, 295-token prompt, expert cache 1024 MB | 1.386 / 1.371 tok/s | 2.117 / 2.130 tok/s |
| | prefill disk per prompt token | 0.307 GB | 0.136 GB |
| | prefill, 35-token prompt (already one chunk) | 0.826 tok/s | 0.818 tok/s |
| both | 295-token prompt, 16 new tokens, cache 1024 MB: prefill / decode | 1.371 / 0.1528 tok/s | 2.165 / 0.1954 tok/s |
| `SN_XS_SEQSCAN` (opt-in) | decode, the Round 7 prompt, 4 new tokens, cache 1024 MB | 0.176 tok/s | 0.1754 tok/s |
| `SN_XS_DIRECT` (opt-in) | decode / prefill, 35-token prompt, 4 new tokens, cache 1024 MB | 0.1884 / 0.826 tok/s | 0.1303 / 0.37 tok/s |
| `SN_XS_DIRECT_PF` with `SN_XS_DIRECT` (opt-in) | prefill, 35-token prompt, 4 new tokens | 0.37 tok/s (DIRECT alone) | 0.714 tok/s |

The memory check, on the same machine with the 35-token prompt, 4 new tokens and cache 512 MB, all four runs giving identical tokens:

| run | what the engine decided | decode tok/s | disk per generated token |
|---|---|---|---|
| default | fell back: Available 7,681 MB was below 2,865.6 + 512 + 4,800 MB | 0.1890 | 3.93 GB |
| `SN_XS_PIN_AVAIL_MB=1` (forced fallback) | fell back | 0.1908 | 3.93 GB |
| `SN_XS_PIN=0` | off | 0.1911 | 3.93 GB |
| `SN_XS_PIN_MARGIN_MB=0` | pinned (Available 7,834 MB) | 0.2486 | 1.60 GB |

The fallback costs nothing: an unpinned run is as fast as before pinning existed. With the margin at 0 and `--max-new 32` (a 17-token reply), pinned decode was 0.2693 and 0.2720 tok/s at cache 512 MB and 0.2815 and 0.2829 tok/s at cache 1024 MB, all with identical tokens.

## Performance history

How SuperNemo's decode speed moved on this machine (Intel Core i5-12450H, 16 GB RAM, RTX 3050 Ti 4 GB), all real-world. The lanes use different parts of the machine, different prompts and different background load, so compare rows within a lane; across lanes, read the order of magnitude only.

| date | lane and settings | decode tok/s | record |
|---|---|---|---|
| 2026-11-27 | dense GPU lane (`--gpu-mb 3000`), before and after the GPU expert stream, 12 threads, single runs | 0.092 to 0.154 before, 0.104 to 0.253 after | [GPU-EXPERT-STREAM.md](../../experiments/supernemo/GPU-EXPERT-STREAM.md#speed-and-memory-on-this-machine) |
| 2026-11-27 | stream-only lane (`--gpu-mb 0`): 1,684 slots, then capped at 300 | 0.030, then 0.054 to 0.060 | [GPU-EXPERT-STREAM.md](../../experiments/supernemo/GPU-EXPERT-STREAM.md) |
| 2026-11-28, Round 7 | dense GPU lane, MTP on, early fetch mode 4, 8 threads, 17-token reply | median 0.183 (early fetch off: 0.189); single runs of these two settings 0.150 to 0.352 | [round 7 receipts](../../main/littlenemo/tests/quiz/receipts/2026-11-27/supernemo/GPUSTREAM-ROUND7.md) |
| 2026-11-30 | CPU lane before the read options, 8 threads, short prompt, 4 new tokens, cache 1024 MB | 0.176 to 0.188 | [table above](#cpu-lane-read-options-real-world) |
| 2026-12-01 | CPU lane unpinned (default fallback or `SN_XS_PIN=0`), same prompt, cache 512 MB | 0.189 to 0.191 | [table above](#cpu-lane-read-options-real-world) |
| 2026-12-01 | CPU lane, 17-token reply, cache 512 MB | 0.213 unpinned, 0.2695 pinned; 0.269 and 0.272 pinned in a later pair (margin 0) | [table above](#cpu-lane-read-options-real-world) |
| 2026-12-01 | CPU lane pinned (margin 0), 17-token reply, cache 1024 MB | 0.2815 and 0.2829 | [table above](#cpu-lane-read-options-real-world) |

In round numbers: the Round 7 baseline was about 0.18 to 0.19 tok/s (dense GPU lane median), the CPU lane before pinning measured about the same, 0.18 to 0.21, and with pinning the CPU lane reaches 0.27 to 0.28 tok/s on the 17-token reply. The pinned CPU-lane runs and the Round 7 GPU-lane runs were not made in one session, so this does not show that the CPU lane is faster than the GPU lane.

The GPU lane has not been re-measured with these changes in a published record. A newer GPU-lane run (expert cache 1024 MB, read options off) exists, but its receipts are not in this repository and how much of its change against Round 7 comes from the engine and how much from machine load has not been worked out yet, so no number from it is quoted here. That attribution is pending.

## Known issues

- **GPU tests pending.** `test_sn_xstream`, `test_sn_cuda` and the new `test_sn_cuda_close` have not been run since these changes, and pinning and whole-prompt prefill have not been measured on the GPU lanes (both stay off there unless set to 1).
- **Long prompts.** Whole-prompt prefill is measured up to 295 tokens only.
- **Pinning needs a quiet machine on 16 GB.** With the default 1,024 MB expert cache it needs about 8.7 GB Available at load, and after the step down to 512 MB about 8.2 GB. The test machine had 7.2 to 8.2 GB when idle, so pinning engages only at the top of that range and otherwise the engine runs unpinned. For unattended runs, a smaller `SN_XS_PIN_MARGIN_MB` gets the gain more often (see [Runtime options](#on-by-default-cpu-lane)).
- **Pinning still needs a quiet 16 GB machine.** A real-pack check of the 1,024 MB default (1 December, Intel Core i5-12450H, real-world, while the machine was also being used for light browsing) confirmed the same tokens as before: 06c81aed at 4 new tokens (1, 4 and 8 threads at 1,024 MB; 4 and 8 threads at 512 MB) and abbdad97 on the 32-token run (8 threads at 1,024 and at 512 MB, and on the GPU lane at the new 1,024 MB default). Pinning fell back to unpinned on every CPU run (4.2 to 6.2 GB Available at load, below the 8.2 GB it needs even at 512 MB). Unpinned decode at the default 1,024 MB cache, 8 threads, 17-token reply: 0.2406 tok/s. The GPU lane at the new default, one run: 0.7528 tok/s decode. The 32-token run was not repeated at 1 and 4 threads.
- **The GPU lanes also start with 1,024 MB now.** Round 7 and earlier GPU-stream records used a 4,096 MB cache; pass `--cache-mb 4096` to reproduce them. One real-pack run at the new default (`--gpu-mb 3000`, 8 threads, 17-token reply) measured 0.7528 tok/s decode; it has not been compared side by side with 4,096 MB.
- **Untested options.** `SN_XS_BIGREAD`, `SN_XS_READAHEAD` and `SN_XS_OVERLAP` are off by default and have no test of their own.
- **Test packs.** `test_sn_spec` needs the tiny pack with an MTP head (`sn_mktiny DIR --mtp`); on the plain tiny pack 8 of its 234 checks fail because there is no head to draft with. `sn_preflight` checks the real model's geometry, so it reports `LANGUAGE PATH NOT WHOLE` on any tiny pack. Neither is an issue in the engine. Details: [TESTING.md](TESTING.md#known-issues-and-test-notes).

## Limits

- Under 0.4 tokens per second on this machine, on every lane. This is a correctness and residency demonstration, not a fast chat.
- The disk is the bottleneck: reading experts from the pack is the slowest step. Pinning removes the non-expert reads; the routed experts are still read from the pack.
- Images work; video and audio are not built.
- Intelligence against the raw checkpoint is pending (the raw model is far larger than this machine).
