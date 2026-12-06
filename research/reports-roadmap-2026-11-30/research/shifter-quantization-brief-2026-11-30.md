# Shifter Quantization: findings brief (30 Nov 2026)

**From:** Mr Data. **For:** JD, via Cortana. Roadmap item 4.
**Sources checked this turn:** [arXiv:2611.33080v2](https://arxiv.org/abs/2611.33080) (PDF and HTML), the arXiv Atom record, and [github.com/yufenghuang/shifter](https://github.com/yufenghuang/shifter). Plus-one context: `/workspace/cache/plusone-eval-data-2026-11-30.md`.

## Verification

The paper and the repo both exist and point at each other. The arXiv record lists a **single author, Yufeng Huang**. The title block and contact email are `yufeng.huang@columbia.edu`. Columbia is not printed as a departmental affiliation line on the abs page, in the PDF title block, or in the Atom record; it is indicated only by that email. No co-authors appear on v1 or v2, in the API, or on the GitHub contributor list (sole contributor: `yufenghuang`). The README's "we" is editorial; GGUF checkpoints are shipped under Hugging Face `hif1000`, which is a distribution fact, not a second author. I am not inventing names.

Submitted 24 Nov 2026 (v1), revised 25 Nov 2026 (v2), cs.LG. The published code is a CUDA serving engine (Linux, NVIDIA CC 8.0+). It reports no CPU kernels, and the paper reports no CPU timings.

## Method

Groupwise float scales improve low-bit accuracy but stop a standard integer MMA from accumulating across the full dot product, because each group's scale must be applied before partial sums can be combined. **Shifter Quantization (SQ)** moves that local adaptation into the integer operand, and leaves only channel scaling and output conversion outside the reduction.

Reconstruction is three bitwise steps (paper eqs. 1–3 and 4–6). For a signed base code \(q\), a shared append field \(a_g\), and a shared shift selector \(r_g\): (1) append shared bits, \(z=(q\ll m)+a_g\); (2) apply a grouped power-of-two shift, \(v=(z\ll\ell)\gg r_g\); (3) truncate to a native INT4 or INT8 operand, \(P=\mathrm{clip}_t(v\gg\delta)\).

A format is named **SQ\(x\)-G\(y\)A\(m\)S\(n\)**: \(x\)-bit codes, groups of \(y\) weights, \(m\)-bit append, \(n\)-bit shift (example: SQ2-G4A1S1). Packed storage for complete groups is \(B_{\mathrm{SQ}}=x+(m+n)/y\) bits per weight (eq. 7). Channel scales, optional offsets, Hadamard signs, and padding are extra. The paper uses **groups of four or eight (G4 or G8)**, smaller than the G16/G32/G64 groups common elsewhere — and smaller than our G128 — because the shared fields are cheap integer metadata, not an f16 scale per group. SQ2–SQ6 primarily reconstruct INT8 operands. A signed Hadamard rotation (blocks of 512) plus diagonal channel scales condition the basis; the paper treats that rotation as independent of the SQ/SHI code construction.

**Shifter Integer (SHI)** is the INT4-kernel variant. When the reconstructed weight does not fit in INT4, SHI keeps a low-bit base product and adds grouped weight (and optionally activation) corrections as shorter INT4 products over group sums. At G8, the two- and three-product paths are 1.125K and 1.25K of INT4 work versus one length-K W4A4 product (Table 1). Serialized base plus correction is 4.5 bits per weight at G8; a prepared three-plane form is 5.0.

## Results as reported (paper's own numbers)

All speed figures are GPU, mostly one RTX 5090.

On the layer-31 MLP down projection of Qwen3.8-27B, packed bpw counts codes and group fields only (Tables 2–3). At 2.500 packed bpw, SQ2-G4A1S1 / INT8 has weight error 25.281% and output error 22.971% in 1,504.74 µs, which is **2.77×** the throughput of llama.cpp Q2_K (2.625 bpw, 26.510% / 24.152%, 4,162.47 µs) and also beats a custom G32 Q2_0 at the same 2.500 bpw (33.574% / 30.680%). The same fitted weights on the SHI2 / INT4 path drop latency to 914.34 µs (**4.55×** vs Q2_K) but raise output error to 27.924%. At four bits, SQ4-G8A2S2 / INT8 is **1.94×** Q4_K (1,481.26 vs 2,873.24 µs) with slightly worse error (weight 7.457% vs 7.124%, output 6.804% vs 6.688%). SHI4 at 4.500 bpw is **2.83×** Q4_K (1,014.05 µs) with 12.236% output error.

Full-checkpoint WikiText-2 (147,900 targets, 580 contexts, BF16 reference):

- Weight-only, no calibration, versus a local Q2_K recipe refit (Table 4): SQ2 KL 0.20001 (**28.2%** lower than 0.27849); SHI2 0.21210 (**23.8%** lower).
- Released Qwen3.8-27B versus Bartowski Q2_K in llama.cpp (Table 5): SQ2 KL 0.15322, top-1 84.0237%, PPL 7.57241, 4,096-token prefill 8,378.4 tok/s (**2.71×**); SHI2 0.15537 / 83.8316% / 7.58638 / 11,662.4 tok/s (**3.77×**); Q2_K 0.16627 / 83.3110% / 7.70266 / 3,090.7. That is the abstract's **6.6–7.8%** KL cut.
- Four-bit pairs (Table 6): Qwen3.8-27B SQ4 KL 0.01970 versus NInfer groupwise INT 0.03256; Qwen3.6-35B-A3B SQ4 0.01828 versus 0.02400. Those are the abstract's **24–40%** KL cuts. SHI4 (A16, protected) is 0.01373 versus NInfer NVFP4 0.01875 (26.8% lower). The SHI4 quality artifact is MACaQ-calibrated (Muller, Bich, Boretti, Chang, Zhuang, and Cavigelli, arXiv:2611.10649); they are not authors of this paper.
- Eight-bit, Qwen3.8-27B (Table 7): SQ8 KL 0.00211, top-1 98.0439%, PPL 6.96039, prefill 9,206.3 tok/s; vLLM online FP8 W8A8 0.00774 / 96.0297% / 6.96035 / 7,226.8. That is **72.7%** lower KL and **27.4%** higher batch-one prefill. PPL is essentially tied.

Serving (Table 8), still RTX 5090: SQ4 versus NInfer groupwise INT on 7,680- and 260,096-token prefill is 8,221.9 / 3,055.2 versus 3,331.9 / 2,139.4 tok/s on 27B (**2.47×** and **1.43×**) and 32,039.0 / 8,738.0 versus 17,705.4 / 5,247.0 on 35B-A3B (1.81× and 1.67×). SHI4 is slower than NInfer NVFP4 on the same prefill (0.80× / 0.88×). Structured MTP3 decode is close (35B means 784.0 vs 779.6 tok/s). These speedups are a GPU integer-MMA story.

## Relation to our U4 / U6 / U8 packs and the S5 signed formats

Our production packs are a different design. U4 / U6 / U8, and the midpoint packs U4M / U6M, use a **fixed group of 128**, one **f16 absmax scale**, and a uniform integer or midpoint grid. Measured bpw on Little Nemo is 4.1288 / 6.1307 / 8.1326. Reconstruction is dequantize-to-float and FMA (the CPU DTC path), not a native INT4/INT8 operand. S5 is a **per-weight** signed plus-one bit on a 4-bit base (5.125 bpw). Today's plus-one eval (CPU, scratch `8a18b3d`, zero-flip bar) found every candidate failed: U4M, U6M, old lane F, and current lane F (U4M + S5:1/4 on `in_proj`). Flips were gains on t46 (H2O) and t48 (Six Legs), with losses on multistep and passage items; U6M was closest, gains only (A3 117/112, term 47/46).

SQ is not a new placement of the U-grid, and it is not S5. S5 spends one extra bit on every weight. SQ spends a few shared bits on a **tiny group** and uses a power-of-two shift instead of a float scale inside the reduction. That is the piece that might still matter near 4 bpw, where S5 already costs 5.125 and still failed the bar. The paper's Hadamard-plus-channel-scale conditioning is a separate change and should not be smuggled into a first test.

## Does it fit NanoTensor at a fixed pack size, or at a smaller one?

**At a smaller one.** It does not drop into the fixed G128 `.nq2` pack (one f16 absmax scale, uniform or midpoint codes). SQ as published needs G4 or G8 shared append and shift fields, then reconstructs an integer operand. An f16 scale on groups that small would be expensive: 16/8 = 2.0 bpw of scale alone, which is why SQ's integer fields exist (A2S2 at G8 is only 0.5 bpw). A possible compromise is to **nest** G4/G8 SQ fields inside a still-G128 container and keep the outer f16 scale; that keeps the outer pack size and is still a new format, not a layout tweak of U4 or U4M. Existing U packs stay read-only either way.

## Is it worth a lane?

**Yes** — a narrow CPU research lane, not a promotion lane and not a CUDA port. The paper's speed claims will not transfer to our DTC path, and the published engine is GPU-only. What is worth testing is the one idea we have not already failed today: cheap G4/G8 integer local adaptation at matched bpw, as a different axis from midpoint grids and from S5.

**Minimal CPU experiment** (TheWorkstation, BelowNormal, no GPU, new files only): implement eqs. 4–7 in C, no engine kernel. Fit SQ-style codes on Little Nemo's existing (unrotated) weight basis, G4 and G8, at packed bpw matched to U4 / U4M (4.1288) and, if a clean match exists, U6 / U6M (6.1307). Do not add the paper's H512 rotation in this first pass. Report Gate 1 weight rel L2 against the marks U4 0.12188, U4M 0.11344, U6 0.02783, U6M 0.02686, plus 120-tensor DTC parity. Only a pack that beats the same-rung midpoint control goes to the A3 and term batteries, zero-flip bar, and thread hashes at 1/4/8. If it loses on weight error, retire it with the table. No existing pack is written; no GPU; no promotion without JD's go.

## Credit

Sole author of the paper and sole GitHub contributor of the referenced repo: **Yufeng Huang** (contact email `yufeng.huang@columbia.edu`). SHI4's cited calibration method is MACaQ, by L. K. Muller, P. Bich, C. Boretti, H. Chang, J. Zhuang, and L. Cavigelli (arXiv:2611.10649); they are not authors of Shifter Quantization.
