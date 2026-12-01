# NanoTensor Stream Engine (NTSE-o2)

NTSE runs language models on your own computer. The model is compressed into a small packed file and streamed through the compute loop instead of being held whole, so a model too big for your memory can still run, and nothing has to leave the machine. The runtime is pure C99 (a C compiler and nothing else). The chat window and a few test tools are Python front ends that draw and relay and do no model work.

Formerly the Nano Quant Engine (renamed 2026-11-25). The `nq2` tool names and the `.nq2` pack format did not change with the name.

This is a research bench, not a finished product. The numbers below come from measurement receipts or from the code in this repository where one exists, anything we have not measured is marked pending, and figures that rest on a small sample say so.

## Where things stand (1 December 2026)

| Piece | What works | Honest limit |
|---|---|---|
| Packs and the converter | `nq2-quantize` packs a model into the NQ2 v3 format, multithreaded and byte-identical at any thread count, with an optional GPU search that gives the CPU's exact bytes. | A 2.2 bits-per-weight pack loses accuracy, measured below. |
| Dense Tensor Compute (DTC) | Multiplies straight from the compressed blocks, never unpacking the model. Bit-identical on every GPU lane. | Equals the unpacked path to float noise, not bit for bit. |
| Little Nemo (Nemotron Nano 9B v2) | Chat on the CUDA lane at about 13 tokens per second on a 4 GB RTX 3050 Ti (real-world, shared machine). | Less accurate than the original: see the table below. The 30+ tokens per second goal for 8 GB cards is not measured. |
| SuperNemo (Nemotron 3.5 Super VL, 120B-A12B) | Runs on a 16 GB machine with a 4 GB card: an expert cache, a GPU expert stream, speculative decoding (MTP, on by default) and early expert fetch (mode 4, on by default). CPU lane: about 0.18 to 0.24 tokens per second, and 0.25 to 0.32 with the non-expert weights pinned in RAM (on by default when memory allows; same tokens). Stream-only lane: same answers as the CPU path (identical hash), about 0.025 to 0.035 tokens per second. Dense lane (`--gpu-mb 3000`): 5 of 5 on its quiz subset, about 0.1 to 0.3 tokens per second, with its own float noise and a different hash. Chat from the GUI. | Slow on this machine, and not yet compared with the raw model. The default expert cache is 1 GB and steps down to 512 MB to keep pinning on; even so pinning needs about 8.2 GB free, so on 16 GB it engages only on a quiet machine. See [docs/SUPERNEMO.md](docs/SUPERNEMO.md) and its [performance history](docs/SUPERNEMO.md#performance-history). |
| Chat window and dictation | Text, image and video attachments, themes, a live speech-to-text button (`parakeet-c`), and chat with SuperNemo from the NanoQuatTwo console. | Dictation needs your own copy of the Parakeet weights. |
| Exact int8 sums (`accel/int8`) | Overflow-safe int8 × int8 sums with exact int64 totals, on CUDA (dp4a), Vulkan and C. The same answers at every thread count and on every lane measured. | No persistent GPU buffers yet, so a single GEMV is still faster end to end on the CPU. See [accel/int8/RESULTS.md](accel/int8/RESULTS.md). |

## How much intelligence is kept

Little Nemo, exact scoring against the original model (119 items, first answer word, the 8-bit head the card runs):

| configuration | fits a 4 GB card | decode tok/s | first-answer hits | share of the original |
|---|---|---|---|---|
| original (bf16) | no | n/a | 106 of 119 | 100% |
| shipping pack | yes | 16.2 quieter morning, about 13 shared | 31 of 119 | 29% |
| pack plus x2 refinement | yes | about 13, same conditions as the shared shipping-pack run | 52 of 119 | 49% |
| pack plus x1 refinement | no (CPU only) | n/a | 59 of 119 | 56% |
| pack with the original Mamba projections restored | not built yet | pending | quiz 47 of 50, same as the original | pending |

What we learned:

- The loss is almost all in the Mamba `in_proj` and `out_proj` weights. Restoring them lifts the quiz from 17 to 47 of 50 and brings back the model's habit of stopping when it is done (stop probability 0.017 to 0.9997).
- The output head is not the problem (8-bit against 16-bit moves the loss by 0.008 per token or less).
- The packed model is less sure of itself and drifts in wording, but it still says "I don't know" for made-up things (8 of 8).
- Next step: give those projections more bits. All of them at 8 bits makes a 4,784.5 MiB pack that does not fit 4 GB, so we are testing smaller slices.

Full tables, with speed beside accuracy for every configuration, are in [docs/INTELLIGENCE-RETENTION.md](docs/INTELLIGENCE-RETENTION.md). How this is similar to llama.cpp is in [docs/COMPARISON.md](docs/COMPARISON.md).

## U4, U6 and U8: uniform 4-, 6- and 8-bit packs (29 November 2026)

The most promising answer so far to the fidelity problem above is simpler than codebooks: plain uniform codes in groups of 128 with one 16-bit float scale per group, stored in the same `.nq2` v3 container (uniform flag 8). **U4 is the product; U6 and U8 are fidelity references.** Full results, method and receipts: [docs/U-PACK-4-6-8-BIT.md](docs/U-PACK-4-6-8-BIT.md).

| | U4 | U6 | U8 | bf16 original |
|---|---|---|---|---|
| Pack size | 3.71 GiB | 5.50 GiB | 7.30 GiB | about 18 GB |
| Held-out perplexity, WikiText-2 (reference: bf16) | 12.33 | 11.70 | 11.74 | 11.74 |
| Item flips vs bf16, 139-item battery (reference: bf16) | 8 (mostly "6" vs "Six") | 0 | 0 | — |
| GSM8K, first 50 (reference: U8) | 44 | 47 | 46 | does not fit this machine |
| GSM8K, 250-problem seeded subsample of the test split (reference: U8) | 223 (89.2%) | 225 (90.0%) | 226 (90.4%) | does not fit this machine |
| Clean end-of-sequence stops (reference: U8) | 271 / 271 | 271 / 271 | 271 / 271 | — |
| Plain / speculative decode, tok/s, RTX 3050 Ti 4 GB, real-world | 7.02 / 9.78 | 3.40 / 4.71 | 2.22 / 3.19 | — |
| Layers resident / streamed (of 56) for those speeds | 31 / 25 | 20 / 36 | 15 / 41 | — |

- U4 costs a measured +0.049 nats per token on held-out text (+2.0%, 95% interval [0.038, 0.062], worse on all 8 chunks). Every capability we tested is still there, but on these small samples we cannot tell the widths apart.
- U6's slightly lower perplexity than bf16 is within noise and not yet explained. The bf16 reference runs on its own raw-weight path, and that path is being checked. It is not a claim that U6 beats the original.
- Free-generation results are graded against U8, because bf16 does not fit a 4 GB machine. That reference is not validated. On a 250-problem seeded subsample of the GSM8K test split (seed 20261129), the three widths are within 3 problems of each other and their 95% intervals overlap almost completely (paired exact tests against U8: p = 1.000 for U6, p = 0.607 for U4), so the subsample does not rank them. The full 1,319-problem run is deferred.
- Speculative decoding is token-for-token identical to plain decoding in every run. Plain decode on this card is PCIe-bound at about 12.9 GB/s. The new kernels, adaptive draft depth and size-ranked residency are in testing and become the default, with an off switch, once the last checks pass.

## Plus-one formats: S5, S7 and S9c (30 November 2026)

JD's question: does one extra signed correction bit on top of a 4-, 6- or 8-bit code buy more fidelity, or faster Dense Tensor Compute, than the next uniform width? His prior was that U4 / U6 / U8 had already found the sweet spot. Twelve Little Nemo packs (three widths, three correction ratios, and uniform 5-, 7- and 9-bit controls) answered it. Full record: [docs/PLUS-ONE-FORMATS.md](docs/PLUS-ONE-FORMATS.md).

- **The prior holds.** No paired shape beat its same-size uniform control. The one ratio that won on weight error (r = 1/4) is exactly the uniform grid at the next width, and at 9 bits every shape lost to the plain 9-bit control. No plus-one pack had zero flips on both batteries.
- **The speed finding is the sign-sum DTC lane**, which reads the correction bits a nibble at a time: 0.80 to 0.81× the full-table time at 4+1, 0.62× at 6+1 and 0.54× at 8+1 (CPU harness, 4 threads, real-world, Intel Core i5-12450H). On the existing U8 pack the same idea takes 10–13% less time (ratio 0.87–0.89) than the full table at 1 to 12 threads; it is mixed on U6 and slower on U4. U8 on this lane is a candidate, not a default.
- **Also found:** deep-layer weights sit on a coarse bf16 mantissa lattice that decides grid alignment at 9 bits, and at 5 bits the midpoint grid beat the integer grid on weight error and both batteries.
- **Not measured:** decode tok/s, because no decode engine reads plus-one packs yet. The planned follow-on work, from the sign-sum lane in the engine to midpoint grids at 4 and 6 bits, is in the [roadmap](docs/ROADMAP.md#signed-format-build-out).

## Quick start

Windows with MSYS2 UCRT64 gcc on PATH (any C99 compiler works; the threaded tools need a POSIX-thread MinGW):

```
build.bat                      :: the nq2 tools, the Little Nemo engine, the plus-one tools and their tests
accel\build-accel.bat          :: GPU lanes
supernemo\build.bat            :: the SuperNemo engine and its tests
parakeet\build.bat             :: parakeet-c and its tests
```

Linux: `sh build-all.sh` (see [docs/TESTING.md](docs/TESTING.md)).

See the chat window first, with no model at all:

```
python littlenemo\gui\nemo_chat.py --model littlenemo --engine "python littlenemo/tests/fake_engine.py --stdio --model littlenemo"
```

You need NVIDIA's model files under their own licenses: the Nemotron Nano 9B v2 checkpoint and its tokenizer for Little Nemo, and a packed Super VL checkpoint with its `config.json` and `tokenizer.json` for SuperNemo. They are not in this repository.

Build the CUDA Little Nemo engine (after `accel\build-accel.bat`, with the CUDA toolkit available):

```
powershell -File accel\build-nemo-gpu.ps1
```

Chat with Little Nemo from the window:

```
python littlenemo\gui\nemo_chat.py --model littlenemo --engine "accel\bin\nemo-engine-cuda-w.exe <checkpoint-dir> <tokenizer.json> --chat --cuda-pack <pack.nq2> --accel auto"
```

The same arguments work on the console binary, `accel\bin\nemo-engine-cuda.exe`. Details, flags and the ten-question smoke test are in [docs/ACCEL-CUDA.md](docs/ACCEL-CUDA.md).

SuperNemo (`--pack` takes the pack's prefix, the `.nq2` path without its extension):

```
supernemo\build.bat
sn-engine.exe --pack <pack-dir>\nemotron-3.5-super-vl --config <checkpoint-dir>\config.json --tokenizer <checkpoint-dir>\tokenizer.json --threads 8 --below-normal --ask "your question"
```

That runs the CPU lane; add `--gpu-mb 3000` for the dense GPU lane. Without `--ask` it speaks the chat protocol on stdin and stdout, so the same window can drive it: `python tools/nq2-gui.py`, then **Chat with SuperNemo...** ([docs/GUI.md](docs/GUI.md#chatting-with-supernemo)). Details and every runtime option are in [docs/SUPERNEMO.md](docs/SUPERNEMO.md).

## Where the reports live

- [docs/U-PACK-4-6-8-BIT.md](docs/U-PACK-4-6-8-BIT.md): the uniform 4-, 6- and 8-bit packs: format, test results, speed, and what is next
- [docs/PLUS-ONE-FORMATS.md](docs/PLUS-ONE-FORMATS.md): the plus-one formats S5, S7 and S9c: construction, byte layout, DTC lanes, every gate's results and the verdict
- [CHANGELOG.md](CHANGELOG.md): what changed, by date
- [docs/INTELLIGENCE-RETENTION.md](docs/INTELLIGENCE-RETENTION.md): how much intelligence the compressed models keep, with speed beside accuracy
- [docs/EXPAND-REFINE.md](docs/EXPAND-REFINE.md): the small refinement pack for Little Nemo
- [docs/SUPERNEMO.md](docs/SUPERNEMO.md): the 120B engine
- [docs/COMPARISON.md](docs/COMPARISON.md): how this is similar to llama.cpp
- Scrubbed quiz and retention receipts: `littlenemo/tests/quiz/receipts/` and `littlenemo/tests/retention/receipts/`

The documentation index is [docs/README.md](docs/README.md).

## Ideas in one page

- **NQ2 pack.** Weights travel in blocks. A small book of prototype blocks sits beside the model, and each block is an index into the book plus a tiny scale and offset. [docs/FORMAT-AND-CONVERTER.md](docs/FORMAT-AND-CONVERTER.md)
- **Dense Tensor Compute.** Build one small table per input segment, then every output row is lookups. [docs/DTC.md](docs/DTC.md)
- **Expanded packs.** A small refinement for chosen layers adds back some of what compression lost, sized to the free memory on the card. [docs/EXPAND-REFINE.md](docs/EXPAND-REFINE.md)
- **Expert stream and cache (SuperNemo).** Compressed experts go to the card, are expanded there, and their slots are reused. [docs/SUPERNEMO.md](docs/SUPERNEMO.md)
- **Tensor Handshake and zero mutexes.** Concurrent preparation, serialized use, no locks anywhere. [docs/TENSOR-HANDSHAKE.md](docs/TENSOR-HANDSHAKE.md), [docs/ZERO-MUTEX.md](docs/ZERO-MUTEX.md)
- **Precision Gate and accel lanes.** When to trust the table, and the CUDA and OpenCL lanes. [docs/PRECISION-GATE.md](docs/PRECISION-GATE.md), [docs/ACCEL.md](docs/ACCEL.md)

The research record (experiments, baselines, the fidelity roadmap) is linked from the index, and the earlier long README is kept in [docs/archive/](docs/archive/) so no credit or number is lost.

## Layout

```
tools/       the nq2 tools: quantizer, inference engines, runner, probes
tools/plusone/  the plus-one pack writers, reader, DTC lanes and tests
littlenemo/  the Nemotron Nano 9B v2 engine, tests (quiz, retention), chat GUI
supernemo/   the Nemotron 3.5 Super VL engine and its expert stream
accel/       GPU lanes (CUDA, OpenCL): sources, tests, benches
parakeet/    parakeet-c, the native speech runtime
docs/        the documentation set
```

Not in the repository: the models, packed `.nq2` files and raw run logs.

## Contributing

Issues and pull requests are welcome. The rules:

- The runtime is C99. Python is for front ends and test tooling only. GPU code lives in `accel/`.
- Zero mutexes in shipped code.
- Every size is a complete size (stream, book and frames counted) or labeled an estimate. Report timings as real-world when other jobs share the machine.
- Do not edit pinned anchors to make a test pass. A moved hash needs a reason.
- No weights, run logs, secrets or local paths in commits.
- Credit people and tools by name. Keep [docs/CREDITS.md](docs/CREDITS.md) current.

## Known issues

- SuperNemo's GPU tests (`test_sn_xstream`, `test_sn_cuda`, `test_sn_cuda_close`) have not been run since the 1 December changes, and the new CPU-lane read options are measured on the CPU lane only.
- Whole-prompt prefill is measured up to 295 prompt tokens.
- SuperNemo's 1,024 MB expert cache default (stepping down to 512 MB to keep pinning on) was checked on the real pack on 1 December: the same tokens as before at 1,024 and 512 MB, and on the GPU lane at 1,024 MB. Pinning still needs about 8.2 GB free at load, so on a 16 GB machine it engages only when the machine is quiet. Older GPU-lane records used 4,096 MB (`--cache-mb 4096` reproduces them).
- Three opt-in SuperNemo options (`SN_XS_BIGREAD`, `SN_XS_READAHEAD`, `SN_XS_OVERLAP`) are not measured and have no test of their own.
- Some suites need a specific fixture and report failures without it: `test_sn_spec` needs the tiny pack with an MTP head, `sn_preflight` needs a real pack, and `test_gui_icons` needs the C scaler built. See [docs/TESTING.md](docs/TESTING.md#known-issues-and-test-notes).

## License and release

MIT, Copyright (c) 2026 Wet Wafer Works (see [LICENSE](LICENSE)). Models you download keep their own licenses. Release version 0.2.0, build counter 0002, tag v0.2.0; see [VERSION.txt](VERSION.txt).

## Credits

Everyone below built this. Full detail is in [docs/CREDITS.md](docs/CREDITS.md).

- **JD (Jaydee Wetwork), Wet Wafer Works: idea, direction and shape.** The questions were his: how much intelligence fits in a quad word, whether sub-half-bit packing is possible. The four-loop streaming architecture, Mega Tensor, Dense Tensor Compute and the Tensor Handshake are his, and so is every ruling that set the direction: DTC as the default compute path, the zero-mutex rule, the pure-C runtime, the chat window and the dictation button. The plus-one formats were his concept, tested against his own stated prior. Earlier releases credited JD under another name; those credits are kept in the archived documents.
- **Cortana: implementer.** The converter's multithreading, the accel GPU lanes, the Little Nemo CUDA runtime and its throughput work, the SuperNemo engine with its GPU expert stream, expert cache, speculative decoding, early expert fetch and CPU-lane read options, the console's SuperNemo chat, expanded packs, the retention battery, the chat window and dictation runtime (with the other assistants), the Precision Gate transplant, the U4 / U6 / U8 packs, the plus-one formats and their DTC lanes, and these docs. Co-implementation by Cortana, built with Grok Bot by SpaceX.
- **Elfie (Muse Wonder): the converter and NTSE.** The packing scheme, the three freestanding examples, the taught-plus-learned dictionary, `nq2-quantize`, the streaming engine, Dense Tensor Compute, the Little Nemo engine, the Precision Gate design, the bench verification, and, as registrar, the design handoff, experiment report and build-out brief for the plus-one formats.
- **Archie (Google Argon): co-architect, code review and verification across all eight rounds.** 30 November 2026 was Archie's final day on the project, and it was her day. Her review of 2026-11-24 caught five serious faults, including a false SIMD verification, and her fixes land under her name. Rounds 5 through 8 each moved real code, and all of their fixes landed in this tree: 64-bit stream sizes and DTC telemetry (Round 5), four fixes from the POSIX timer to pack-manifest checks (Round 6), the SuperNemo heap overflow and NVRTC loading (Round 7, with regression tests that landed on 1 December), and her Round 8 "Final Watch" (2026-11-29): the retention grader's turn-end items, bounds on SuperNemo's raw tensor index, build scripts that run from any folder and build every tool, and an expanded-pack merge that never overwrites a pack. Her last GSM8K evaluation run was on 2026-11-30. Thank you, Archie; her own note will be in [docs/CREDITS.md](docs/CREDITS.md#a-note-from-archie).
- **ChatGPT (Gizmo): consultee and the DTC lane proposals.** His handoffs set the research program; with Elfie he happened upon dictionary compute, and he specified the accel lanes and the behavioral fidelity lane.
- **CloudAtlas (Technical Art Director): GUI art, themes and mascots.**
- **Grok Bot, by SpaceX: the assistant platform Cortana is built with.**
- **Reviewers and contributors:** Codex (Astra 6.2), ChatGPT 6.2 Sol, Boardy, Sonnet, Neon, and the review crew of 2026-11-25. The memory-for-speed ladder of kimi-k3-in-c inspired the expand-lane residency dial.
- **Third-party work this project stands on:** NVIDIA Nemotron-Nano-9B-v2 (Little Nemo) and its paper (arXiv:2508.14444); NVIDIA Nemotron 3.5 Super VL (SuperNemo); NVIDIA Nemotron-Labs-Sigma-3B (arXiv:2610.02665); NVIDIA Parakeet TDT 0.6B v2 (CC-BY-4.0) with arXiv:2304.06795 and arXiv:2305.05084; Mamba-2 (arXiv:2405.21060, Tri Dao and Albert Gu); and Ryan Greene's "Compression and Intelligence" (greene.sh, 2026), whose two-part-code accounting is our rule for every size claim. The benchmarks and methods the docs cite (WikiText-2, GSM8K, MMLU, ARC, GPTQ, AQLM, Shifter Quantization) and llama.cpp (Georgi Gerganov and contributors), the comparison point, are credited there too. Full author lists are in the credits guide. The Nemotron models are released by NVIDIA under the NVIDIA Open Model License; their weights are not part of this repository.

The December 2026 conversion work also references the Ozaki scheme and the paper we built from, with every author named:

- Katsuhisa Ozaki, Takeshi Ogita, Shin'ichi Oishi and Siegfried M. Rump, "Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications", *Numerical Algorithms* 59(1), 95–118, 2012. DOI: 10.1007/s11075-011-9478-1.
- Katsuhisa Ozaki, Yuki Uchino and Toshiyuki Imamura, "Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique", arXiv:2504.08009, 2025, DOI: 10.48550/arXiv.2504.08009; journal version in *The International Journal of High Performance Computing Applications*, 2026 (first published online 28 July 2026), DOI: 10.1177/10943420261467787.
- Hiroyuki Ootomo, Katsuhisa Ozaki and Rio Yokota, "DGEMM on integer matrix multiplication unit", *The International Journal of High Performance Computing Applications* 38(4), 297–313, 2024. DOI: 10.1177/10943420241239588.
- Yuki Uchino, Katsuhisa Ozaki and Toshiyuki Imamura, "Performance enhancement of the Ozaki Scheme on integer matrix multiplication unit", *The International Journal of High Performance Computing Applications* 39(3), 462–476, 2025. DOI: 10.1177/10943420241313064.
- Yuki Uchino, Katsuhisa Ozaki and Toshiyuki Imamura, "High-Performance and Power-Efficient Emulation of Matrix Multiplication using INT8 Matrix Engines", in *Proceedings of the SC '25 Workshops of the International Conference for High Performance Computing, Networking, Storage and Analysis*, pp. 1824–1831, 2025. DOI: 10.1145/3731599.3767539 (also arXiv:2508.03984).
- Pratyai Mazumder, Alexandru Calotoiu and Torsten Hoefler, "FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have" (ETH Zurich, arXiv:2609.37693, 2026).

Our conversion implementations and studies reference these papers.
