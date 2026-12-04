# SuperNemo engine (Nemotron 3.5 Super VL 120B-A12B on NTSE)

Pure C99, zero mutexes (the Little Nemo pool), reads the NQ2 pack written by `nq2-quantize` (per-tensor books, PQ d4).
Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. See `PLAN.md` for the geometry, status and
honest notes on speed and quality.

## Build and test

    build.bat                       (MinGW-w64 gcc; no CUDA toolkit needed to build)

    test_sn_moe.exe                                          MoE math fixtures
    test_sn_model.exe  PREFIX SHAPES CONFIG                  stack vs dense reference, lanes, reset, batched prefill (tiny pack)
    test_sn_pqk.exe    PREFIX SHAPES                         packed matrix kernels: direct, DTC, row splits, file vs RAM source
    test_sn_spec.exe   PREFIX SHAPES CONFIG                  DTC bounds, fused steps, rollback, MTP speculation (tiny MTP pack)
    test_sn_cache.exe  PREFIX SHAPES CONFIG                  the expert cache never changes the logits hash
    test_sn_r32.exe    PREFIX SHAPES CONFIG                  read options (pinning, whole-prompt prefill, unbuffered reads, fp32 router)
    test_sn_dread.exe  [DIR | --pack PREFIX SHAPES [N] | --file PATH [N]]  the unbuffered reader and the sequential-scan hint;
                                                             DIR is a writable folder for its fake pack; --pack and --file read only
    test_sn_cmdloop.exe                                      the engine's real command loop (Round 7 review regression)
    test_sn_pack_manifest.exe [PREFIX]                       hostile manifests are refused, valid optional lines accepted (tiny pack)
    test_sn_vision.exe PREFIX SHAPES CONFIG                  RADIO + mlp1 vs independent double reference (tiny vision pack)
    test_sn_image.exe  [PNG]                                 target-grid rule, resize invariants, decode
    test_sn_cuda.exe   PREFIX SHAPES [budget_mb]             GPU kernels vs the CPU kernel on every tensor they can take
    test_sn_xstream.exe PREFIX SHAPES [CONFIG]               GPU expert stream: on-card expansion, slots, model hashes vs CPU
    test_sn_cuda_close.exe [budget_mb]                       GPU only: closing the CUDA lane releases the context and NVRTC
    sn_preflight.exe   PREFIX SHAPES CONFIG                  does a real pack carry every tensor the engine needs, with the right sizes
    sn_packcheck.exe   ...                                   pack vs source shards (reconstruction error, fused matvec)

The tiny packs come from `sn_mktiny.exe DIR` (language; add `--mtp` for the MTP head `test_sn_spec` needs) and `sn_mkvis.exe DIR` (vision), then `nq2-quantize` with
`--books per-tensor --norm rms --pq 4 --raw-names embeddings.weight,lm_head,gate.weight,pos_embed,mlp1.,embedder,cls_token --raw-small 4096`.

## Run

    sn-engine.exe --pack <pack-dir>\nemotron-3.5-super-vl ^
        --config <checkpoint-dir>\config.json ^
        --tokenizer <checkpoint-dir>\tokenizer.json ^
        [--shapes TSV] [--threads N] [--max-pos 4096] [--max-new 256] [--think] [--below-normal]
        [--gpu-mb 3000] [--max-patches 1024] [--no-vision] [--ask "one-shot question"]

Without `--ask` it speaks NTSE chat protocol v3 on stdin/stdout (`supernemo.ini` has the GUI line; the NanoQuatTwo console's "Chat with SuperNemo..." button and `tools/nq2_chat.py` build it from a pack, see `docs/GUI.md`). `--ask` prints the reply
and the measured speed and exits.

* Prompts are prefilled layer by layer. On the CPU lane the whole prompt (up to 2,048 tokens per pass) goes through each layer
  in one expert-major pass, so each routed expert is read once per layer; with `SN_XS_PFX_WHOLE=0`, or with the CUDA lane
  planned, prompts go in batches of 128 tokens. Each weight matrix is expanded once per pass or batch.
* On the CPU lane the non-expert matrices are pinned in RAM at load when there is room (`SN_XS_PIN`, see the table below).
* Decode uses the fused PQ kernels straight from the pack (no matrix is rebuilt), routed experts split across the lanes.
* `--gpu-mb` keeps lm_head and the dense mixers / latent / shared projections resident in VRAM in packed form (NVRTC from
  `CUDA_PATH` is needed at run time). With it, routed experts stream through the card: they are sent compressed, expanded
  and computed there, and their slots are reused for the next token; the slot count comes from the hardware calibration.
  `--no-gpu-experts` keeps them on the CPU lanes. Three speed-ups ride on the stream, all on by default: the next MoE layer's
  likely experts are sent early (`--no-prefetch`), the RAM expert cache sits in pinned memory so the card copies straight
  from it (`--no-pinned-cache`), and with `--gpu-mb 0` the slot pool is capped at 300 (`--no-slot-cap`).
  Plain-language write-up: `GPU-EXPERT-STREAM.md`.
* Images: PNG, JPEG, BMP, GIF via MEDIA. The checkpoint's dynamic-resolution rule picks the tile; `--max-patches` caps the
  size this machine will chew on (default 1024 patches = 256 image tokens). Video and audio are not built.

## Speed features (DTC, hot-expert cache, GPU expert stream, speculative decoding)

All of them are exact or deterministic, pure C and lock-free, and each has an off switch. JD's rule: anything that adds speed
and is verified hash-identical is on by default.

| Feature | Flag | Ini key (`[supernemo-tuning]`) | Default |
|---|---|---|---|
| Dense Tensor Compute straight on the packed PQ blocks (CPU, and GPU for tall tensors and cached experts) | `--no-dtc`, `--dtc-force` | `dtc = off/auto/force` | auto |
| Hot-expert cache: RAM tier (resident packed experts) and VRAM tier (mirror of the hottest) | `--cache-mb N`, `--gpu-cache-mb N` | `cache_mb`, `gpu_cache_mb` | 1024 / 0 (the default 1024 steps down to 512 when that is what lets pinning fit; a size you set is used as given) |
| GPU expert stream: compressed experts sent to the card, expanded and computed there, slots reused per token | `--gpu-experts`, `--no-gpu-experts` | `gpu_experts` | on when `--gpu-mb` > 0 |
| Stream: send the next MoE layer's likely experts early (its router run one layer ahead) | `--no-prefetch` | `expert_prefetch` | on |
| Stream: how early fetch works (1 old, 2 keep guesses in the cache, 3 cached guesses only, 4 background reads) | env `SN_XS_PFMODE` | - | 4 |
| Stream: RAM expert cache in pinned memory, copied straight to the card | `--no-pinned-cache` | `pinned_cache` | on |
| Stream only (`--gpu-mb 0`): cap the slot pool at 300 so the card is not paged | `--no-slot-cap` | `stream_slot_cap` | on |
| CPU lane: pin the 282 non-expert matrices (2,865.6 MB on the real pack) in RAM; skipped when Available at load < pin + `--cache-mb` + `SN_XS_PIN_MARGIN_MB` (4800) even after the default cache steps down to 512 MB, and when the CUDA lane is planned. `=2` also pins the embedding table | env `SN_XS_PIN` (`=0` off) | - | on |
| CPU lane: whole-prompt expert-major prefill, up to `SN_XS_PFX_MAX` (2048) tokens per pass instead of 128 | env `SN_XS_PFX_WHOLE` (`=0` off) | - | on |
| Opt-in read paths, no gain or not measured: large stdio buffers, the sequential-scan hint, unbuffered overlapped reads (queue depth `SN_XS_DIRECT_QD`, 8) and their windowed prefill reads, the fp32 router gate | env `SN_XS_BIGREAD`, `SN_XS_SEQSCAN`, `SN_XS_DIRECT`, `SN_XS_DIRECT_PF`, `SN_XS_ROUTER32` | - | off |
| Opt-in GPU-stream staging, not measured: read the next expert ahead, overlap pack reads with card compute | env `SN_XS_READAHEAD`, `SN_XS_OVERLAP` | - | off |
| Engine byte counters (an `IO` line after each turn) | env `SN_XS_IOSTATS` | - | off |
| Speculative decoding with the checkpoint's MTP head (greedy, verify in one fused pass) | `--spec`, `--no-spec`, `--draft-len K` (1..7) | `spec`, `draft_len` | on, 3 |

`--ini FILE` reads the `[supernemo-tuning]` section; command-line flags win. The cache budgets are separate from `--gpu-mb`
(dense tensors); on the 4 GB card `--gpu-mb 3000` leaves roughly 0.8 GB, so keep `--gpu-cache-mb` at or below about 600.

Every environment option, with its default, fallback and measured effect, is in [docs/SUPERNEMO.md](../../research/docs/SUPERNEMO.md#runtime-options), and the measurements in [CPU-lane read options, real-world](../../research/docs/SUPERNEMO.md#cpu-lane-read-options-real-world). `test_sn_r32` and `test_sn_dread` check that pinning, whole-prompt prefill, the unbuffered reads, the sequential-scan hint and the fp32 router leave the output bit-identical; `SN_XS_BIGREAD`, `SN_XS_READAHEAD` and `SN_XS_OVERLAP` have no test of their own yet.

What is guaranteed (tests: `test_sn_pqk`, `test_sn_spec`, `test_sn_cache`, `test_sn_cuda`):
- DTC equals the direct kernels to float noise (about 1e-6 relative; bounds 3e-2 per layer, 5e-2 on logits, argmax must match).
  The GPU DTC kernels are bit-identical to the CPU DTC, and every DTC result is bit-identical across lane counts, row splits and
  file versus resident sources.
- The cache never changes a result: the logits hash is identical with it off, roomy, evicting, single-lane and with the VRAM tier.
  Admission and eviction are decided on the main thread from token counts between pool jobs, so the state is deterministic.
- Speculative decoding is token-identical to plain greedy by construction (exact verification, rollback of Mamba/KV state).
  It only pays when the draft acceptance rate is high enough: verifying k+1 tokens reads the union of their experts. On the
  real pack 12 of 15 drafts (about 80%, from only 5 cycles) were accepted and decode got 15 to 33% faster, so it is on by default since 2026-11-27 (JD's
  go); `--no-spec` turns it off. A pack without an MTP head simply runs without it.
