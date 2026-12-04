# Documentation index

Start with the [project README](../../README.md): the credits, an honest status table, a quick start and a one-page architecture. This folder holds one guide per feature. Flags come from the code, and measured numbers point to a receipt or a table in the tree where one exists; where something is not proven, or rests on a small sample, the guide says so.

## Guides

| Guide | Covers |
|---|---|
| [U-PACK-4-6-8-BIT.md](U-PACK-4-6-8-BIT.md) | the uniform U4 / U6 / U8 packs: the format, where they came from, every test result with its reference named, the CUDA speed work, and what is next |
| [OZAKI-II-CONVERSION.md](OZAKI-II-CONVERSION.md) | the Ozaki II conversion options for U4 / U6 / U8 (scale search, lattice fit, best in pool), the accumulator certificates, the exact CRT audit and the hardware ledger; credit Mazumder, Calotoiu and Hoefler |
| [PLUS-ONE-FORMATS.md](PLUS-ONE-FORMATS.md) | the plus-one formats S5 / S7 / S9c: construction, the three ratio shapes, byte layout and container, the decomposed and sign-sum DTC lanes, Gates 1 to 5 with the verdict, and the sign-sum lane on U4 / U6 / U8 |
| [INTELLIGENCE-RETENTION.md](INTELLIGENCE-RETENTION.md) | how much intelligence the compressed models keep, with speed beside accuracy for every configuration, and every table behind it |
| [COMPARISON.md](COMPARISON.md) | how NTSE is similar to llama.cpp, and what is different |
| [SUPERNEMO.md](SUPERNEMO.md) | the 120B SuperNemo engine: expert cache, GPU expert stream, MTP, early expert fetch, every runtime option with its default and fallback, the CPU-lane read options, performance history, known issues |
| [EXPAND-REFINE.md](EXPAND-REFINE.md) | expanded packs: a refinement stage for chosen layers, sized to the free VRAM |
| [RETENTION-BATTERY-2026-11-27.md](RETENTION-BATTERY-2026-11-27.md) | the full retention battery report |
| [LITTLE-NEMO-ROUND-2026-11-27.md](LITTLE-NEMO-ROUND-2026-11-27.md) | the verifiable round of 2026-11-27: 50 questions and 10 essays on Little Nemo, and the smaller SuperNemo set |
| [LITTLE-NEMO-QUIZ.md](LITTLE-NEMO-QUIZ.md) | the Little Nemo 10-question smoke quiz: exact prompts, first-line grading, the path-free runner |
| [CREDITS.md](CREDITS.md) | everyone who built this, including the assistants as co-implementers, and the third-party papers and models with full author lists |
| [FORMAT-AND-CONVERTER.md](FORMAT-AND-CONVERTER.md) | the NQ2 format v3, the `nq2-quantize` converter and every option (per-tensor books, `--embed-fp16`, `--budgets`, `--pq`, multithreading), the manifest and pairing |
| [INFERENCE-TOOLS.md](INFERENCE-TOOLS.md) | `nq2-infer`, `nq2-run`, the Triforce engine, `nq2-infer-lab`, `nq2-logitcmp`, `nq2-streamtest`, pinned anchors |
| [DTC.md](DTC.md) | Dense Tensor Compute: the algebra, the shared kernel, the policies (eager, active, lazy, direct, expanded), break-even, results |
| [TENSOR-HANDSHAKE.md](TENSOR-HANDSHAKE.md) | the stream plan: ticks, priority list, claims, the door, expand lanes |
| [PRECISION-GATE.md](PRECISION-GATE.md) | the confidence gate that decides when to compute at higher precision: where it stands in `tools/nq2-infer-triforce.c`, and its calibration |
| [ACCEL.md](ACCEL.md) | the accel lanes (CUDA, OpenCL on NVIDIA, Intel iGPU), ops, environment variables, bench tables, Lane 4 fidelity results |
| [ACCEL-CUDA.md](ACCEL-CUDA.md) | Little Nemo on CUDA: startup calibration, DTC by default, predict and expand, flags, the windowless engine, speed and quiz results |
| [ZERO-MUTEX.md](ZERO-MUTEX.md) | the zero-mutex design, what is established and what is not |
| [LITTLE-NEMO-ENGINE.md](LITTLE-NEMO-ENGINE.md) | the pure C Nemotron-Nano-9B-v2 engine: block math, layer-major prefill, `engine_gui`, flags |
| [LITTLE-NEMO-TOKENEVAL.md](LITTLE-NEMO-TOKENEVAL.md) | tokenizer-based Little Nemo eval: a fixed passage, teacher-forced top-1/top-5, first divergence, perplexity, and decoded-text agreement |
| [GUI.md](GUI.md) | the NTSE Chat GUI: models, attachments, thinking line, stats panel, themes, mascots, shape customizer, scaler, settings, shortcuts, and every protocol v3 message |
| [DICTATION.md](DICTATION.md) | `parakeet-c` speech to text: flags, stdio protocol, microphone selection, `PARAKEET_MODEL`, streaming partials |
| [TESTING.md](TESTING.md) | every suite and how to run it, with known issues and test notes |
| [GPU-QUANTIZER.md](GPU-QUANTIZER.md) | `nq2-quantize --gpu`, and the Ozaki II converters `nq2_uconv` / `pk_mconv` on CUDA: scale search on the GPU, byte-identical to the CPU |
| [ROADMAP.md](ROADMAP.md) | the fidelity roadmap, the signed-format build-out lanes, and what comes next |
| [../CHANGELOG.md](../../CHANGELOG.md) | what changed, by date |

## Specifications and references

| Document | Covers |
|---|---|
| [../API-REFERENCE.md](../../main/API-REFERENCE.md) | the tool command lines |
| [PLUS-ONE-FORMATS.md, section 3](PLUS-ONE-FORMATS.md#3-byte-layout-and-container) | the plus-one container (.nq2 v3, flags 16), byte by byte |
| [../tools/plusone/README.md](../../main/tools/plusone/README.md) | the plus-one tools and their exact numerics |
| [../supernemo/README.md](../../experiments/supernemo/README.md) | the SuperNemo engine: build, tests, run, every command-line switch |
| [../supernemo/GPU-EXPERT-STREAM.md](../../experiments/supernemo/GPU-EXPERT-STREAM.md) | the GPU expert stream in detail, with its profile and every run |
| [../accel/int8/README.md](../../main/accel/int8/README.md) | exact int8 sums on CUDA, Vulkan and C: the overflow certificate, the lanes, the switches and the tests |
| [../accel/int8/RESULTS.md](../../main/accel/int8/RESULTS.md) | measured correctness and throughput for the int8 sums, labelled real-world |
| [../littlenemo/PROTOCOL.md](../../main/littlenemo/PROTOCOL.md) | the engine line protocol v2 and v3 |
| [../littlenemo/BLOCK-MATH-SPEC.md](../../main/littlenemo/BLOCK-MATH-SPEC.md) | the exact Nemotron-H block math |
| [../littlenemo/gui/ICONS.md](../../main/littlenemo/gui/ICONS.md), [THEMES.md](../../main/littlenemo/gui/THEMES.md) | icon pack and theme formats |
| [../parakeet/PARAKEET-C.md](../../experiments/parakeet/PARAKEET-C.md) | the Parakeet runtime's engineering notes |
| [../accel/README.md](../../main/accel/README.md) | the accel research record |

## Research record

[DICTIONARY-COMPUTE.md](../DICTIONARY-COMPUTE.md), [MEGA-TENSOR.md](../MEGA-TENSOR.md), [PIPELINE-2026-11-24.md](../PIPELINE-2026-11-24.md), [BASELINE-2026-11-23.md](../BASELINE-2026-11-23.md), [EXPERIMENTS-2026-11-24.md](../EXPERIMENTS-2026-11-24.md), [LITTLE-NEMO.md](../../main/LITTLE-NEMO.md), [WHAT-WE-CAN-DO.md](../WHAT-WE-CAN-DO.md), [TESTING-NOTES.md](../TESTING-NOTES.md), [UPDATE-NOTES-2026-11-24.md](../UPDATE-NOTES-2026-11-24.md); [the precision-gate plan and record](precision-gate/PLAN.md); [the previous README](archive/README-2026-11-25.md), preserved so no earlier credit or number is lost.

## Troubleshooting

Each guide ends with a troubleshooting table for its own feature: [inference tools](INFERENCE-TOOLS.md), [accel](ACCEL.md), [CUDA lane](ACCEL-CUDA.md), [Little Nemo engine](LITTLE-NEMO-ENGINE.md), [GUI](GUI.md), [dictation](DICTATION.md).
