# SuperNemo: a 120B-parameter model on a 4 GB card

Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX.

SuperNemo is NVIDIA's Nemotron 3.5 Super VL (120B-A12B): a hybrid Mamba, attention and mixture-of-experts model with a vision tower. Each of its MoE layers holds 512 small expert networks and each token uses 22 of them, so one token touches about 880 experts. The engine in `supernemo/` is pure C99 with zero mutexes, reads the packed model from disk, and speaks the same chat protocol as Little Nemo. This page is the plain-language overview. The detailed guides are [supernemo/README.md](../supernemo/README.md) and [supernemo/GPU-EXPERT-STREAM.md](../supernemo/GPU-EXPERT-STREAM.md); how much intelligence survives is in [INTELLIGENCE-RETENTION.md](INTELLIGENCE-RETENTION.md).

## The pieces

| piece | what it does | default |
|---|---|---|
| Dense Tensor Compute (DTC) | multiplies straight from the compressed blocks, so a weight matrix is never rebuilt in memory | on |
| Expert cache | keeps recently used experts in RAM (4096 MB budget), in pinned memory laid out like a card slot so one copy sends an expert to the card; an optional VRAM tier mirrors the hottest. Which experts stay is decided on the main thread from token counts, so the cache never changes an answer | on |
| GPU expert stream | missing experts go to the card in their compressed form (about 1.9 MB each), are expanded and computed there, and their slots are reused by the next token | on when `--gpu-mb` is above 0 |
| MTP speculative decoding | the checkpoint's own multi-token head drafts 3 tokens, and the main pass checks them in one go; output is identical to plain greedy decoding. In the one run that measured it, 12 of 15 drafts (about 80 percent) were accepted; that rests on only 5 cycles, so read it as a rough figure | on (`--no-spec` turns it off) |
| Early expert fetch (EEF) | while the card works on one layer, the next layer's router is run early and its likely experts are sent ahead | on, mode 4 |
| Pinned non-expert weights (CPU lane) | the 282 matrices that are not routed experts (2.87 GB) stay in RAM instead of being read from the pack every token. Skipped automatically when Available memory at load is below their size + the RAM expert cache + a 4,800 MB margin, and when the CUDA lane holds them | on (`SN_XS_PIN=0` turns it off) |
| Whole-prompt prefill (CPU lane) | the whole prompt (up to 2,048 tokens) goes through each layer in one expert-major pass, so each routed expert is read once per layer instead of once per 128-token chunk | on (`SN_XS_PFX_WHOLE=0` turns it off) |

JD's rule: a speed feature that is verified to give identical results is on by default, and each one has an off switch.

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

SuperNemo runs in two lanes on this card, and the numbers for one do not describe the other.

| lane | how to run it | decode speed | against the CPU |
|---|---|---|---|
| stream-only | `--gpu-mb 0`: routed experts go through the card, dense tensors stay on the CPU | about 0.025 to 0.035 tok/s | **identical**: whole-model hash `b0c32d2989f86f69` on the CPU and on this lane |
| dense 3000 MB | `--gpu-mb 3000`: dense tensors resident on the card, plus the expert stream | about 0.1 to 0.3 tok/s | **different**: hash `5dacc350426a9506`, because the card's dense kernels differ from the CPU's by float noise |

The 0.1 to 0.3 tok/s figures and the 5 of 5 quiz come from the dense lane. The bit-identical result comes from the stream-only lane. Neither lane has been compared with the raw checkpoint.

## Speed, real-world (dense lane, `--gpu-mb 3000`)

Median decode speed over 17 generated tokens, MTP on, `--gpu-mb 3000`, 8 threads at below-normal priority, same prompt for every run. Other jobs were using the CPU and the card, and one configuration moved by up to 60 percent from load alone (0.150 to 0.251 tok/s for early fetch off), so read the ratios.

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

The hash comparison shows that the speed features do not change the model's output in the stream-only lane; the dense lane has its own float noise and a different hash. It compares the pack with itself on another path; it does not compare against the raw checkpoint.

## Run it

```
supernemo\build.bat
sn-engine.exe --pack <pack-dir> --config <checkpoint>\config.json --tokenizer <checkpoint>\tokenizer.json ^
    --gpu-mb 3000 --below-normal --ask "your question"
```

Without `--ask` it speaks chat protocol v3 on stdin and stdout. Useful switches: `--no-spec`, `--no-prefetch`, `--no-pinned-cache`, `--no-gpu-experts`, `--cache-mb N`, `--draft-len K`.

## Chat in the GUI

The NTSE chat window talks to `sn-engine` over protocol v3 and streams its tokens as they arrive; see [GUI.md](GUI.md#chatting-with-supernemo) for how to start it (the NanoQuatTwo console's **Chat with SuperNemo...** button, or `python tools/nq2_chat.py`).

One real exchange, measured on 2026-11-30 on an Intel Core i5-12450H machine (12 threads, 16 GB RAM, Windows; RTX 3050 Ti not used; CPU lane, 8 threads, below-normal, RAM expert cache 4096 MB, MTP on; other jobs were running on the machine, so read the numbers as real-world, not best case). Prompt: "Name the three primary colors of light, separated by commas." Reply: `red, green, blue` (5 tokens).

| path | threads | prefill (29 prompt tokens) | decode | wall |
|---|---|---|---|---|
| `sn-engine --ask` | 8 | 44.5 s (0.65 tok/s) | 5 tokens at 0.168 tok/s (5.96 s per token) | 76.5 s |
| `sn-engine --ask` | 4 | 53.3 s (0.54 tok/s) | 5 tokens at 0.122 tok/s (8.17 s per token) | 96.0 s |
| through the chat window | 8 | 43.5 s to the first token | 5 tokens at 0.143 tok/s (6.98 s per token) | 79.9 s from send to done |

The tokens (`red`, `,`, ` green`, `,`, ` blue`) are identical in all three runs, and the engine's speculation and cache counters match between the 4- and 8-thread runs. This is one prompt and five tokens, so the speeds carry the usual load noise; the stream-only and dense lane figures above are the better guide.

## CPU-lane read options, real-world

The CPU lane reads every routed expert it needs from the pack, so on a 16 GB machine its speed is mostly disk traffic. Two options cut that traffic and are on by default; the others are kept as opt-in switches because they did not help. Every run below produced the same tokens as the default path (token SHA-256 compared). Machine: Intel Core i5-12450H, 16 GB RAM, NVMe disk, CPU lane at 8 threads, below-normal priority, a fresh process per run.

| option | what was measured | without | with |
|---|---|---|---|
| `SN_XS_PIN` (on) | decode, 35-token prompt, 16 new tokens, expert cache 512 MB | 0.2304 tok/s | 0.2999 / 0.3013 tok/s |
| | decode, 17-token reply, expert cache 512 MB | 0.2130 tok/s | 0.2695 tok/s |
| | decode disk per token | 2.96 to 3.93 GB | 1.19 to 1.60 GB |
| `SN_XS_PFX_WHOLE` (on) | prefill, 295-token prompt, expert cache 1024 MB | 1.386 / 1.371 tok/s | 2.117 / 2.130 tok/s |
| | prefill disk per prompt token | 0.307 GB | 0.136 GB |
| | prefill, 35-token prompt (already one chunk) | 0.826 tok/s | 0.818 tok/s |
| both | 295-token prompt, 16 new tokens: prefill / decode | 1.371 / 0.153 tok/s | 2.165 / 0.195 tok/s |
| `SN_XS_SEQSCAN` (opt-in) | decode, 4 new tokens, cache 1024 MB | 0.176 tok/s | 0.175 tok/s |
| `SN_XS_DIRECT` (opt-in) | decode / prefill, 4 new tokens, cache 1024 MB | 0.188 / 0.826 tok/s | 0.130 / 0.37 tok/s |
| `SN_XS_DIRECT_PF` with `SN_XS_DIRECT` (opt-in) | prefill, 35-token prompt | 0.37 tok/s (DIRECT alone) | 0.714 tok/s |

Costs and limits:
- Pinning holds 2.87 GB of RAM; peak working set is the pinned size plus the expert cache plus about 1.1 GB. Buffered pack reads also take up to about 2.2 GB of system file cache, which is why the memory check keeps a 4,800 MB margin. On this machine that means pinning needs about 8.2 GB Available at load with a 512 MB expert cache; with other programs open it usually falls back to unpinned, which is the same speed as before. `SN_XS_PIN_MARGIN_MB` sets a smaller margin for unattended runs (0 removes the check); with the margin at 0 and 4 new tokens, decode was 0.2486 tok/s against 0.189 to 0.191 unpinned.
- Whole-prompt prefill needs a workspace of about 320 KB per prompt token on this model (about 94 MB at 295 tokens, about 650 MB at the 2,048-token cap). Prompts longer than 295 tokens have not been measured; `SN_XS_PFX_MAX` lowers the cap.
- Both options are measured on the CPU lane only. With the CUDA lane planned (`--gpu-mb` above 0 or `--gpu-experts`) both stay off unless set to 1.
- Other switches, all off by default and all output-identical: `SN_XS_BIGREAD` (large stdio buffers), `SN_XS_ROUTER32` (fp32 router gate; 1.5x on the router loop alone, not measured end to end), `SN_XS_READAHEAD` and `SN_XS_OVERLAP` (staging options, not measured), and `SN_XS_IOSTATS` (prints disk and pinned bytes and read calls, split at the end of prefill).

## Limits

- Under 0.4 tokens per second on a 4 GB card. This is a correctness and residency demonstration, not a fast chat.
- The disk is the bottleneck: reading experts from the pack is the slowest step.
- Images work; video and audio are not built.
- Intelligence against the raw checkpoint is pending (the raw model is far larger than this machine).
