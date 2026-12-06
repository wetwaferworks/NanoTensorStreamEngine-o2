# Converting Muse Glimmer 30B to a U-pack

*Status: written 5 December 2026 with the converter change that adds a Muse Glimmer table to `nq2_uconv`. Direction by JD; co-implementation by Cortana. Every figure comes from a run listed in the Evidence section.*

## What changed in the converter

`tools/plusone/nq2_uconv.c` used to know one model, Little Nemo (Nemotron-H). Which tensors a pack holds is now data: one small table per architecture (`NEMOTRON_H_SLOTS`, `MUSE_GLIMMER_SLOTS`), and one descriptor per table in `ARCHS`. A new model family is a new table and nothing else. `--arch nemotron-h|muse-glimmer` picks a table; without it the converter checks which table's first tensor the checkpoint holds, and says so.

The Nemotron-H table writes the packs on record byte for byte (see Evidence). A table's slot order is part of the pack, so a table that has packs on record is never reordered.

## What a Glimmer pack holds

Muse Glimmer 30B is a dense transformer (no experts): 52 layers, hidden size 6656, grouped-query attention with 32 query and 2 key/value heads, a gate on the attention output, and a SwiGLU MLP. It has a separate vision encoder. A pack holds the 8 projection matrices of each language-model layer, 416 tensors in all:

| Class | Tensor | Shape (rows x cols) | Per layer |
|---|---|---|---|
| attention q/k/v/o | `self_attn.q_proj` | 4096 x 6656 | 1 |
| | `self_attn.k_proj`, `v_proj` | 256 x 6656 | 2 |
| | `self_attn.o_proj` | 6656 x 4096 | 1 |
| attention gate | `self_attn.gate_proj` | 4096 x 6656 | 1 |
| mlp gate_proj | `mlp.gate_proj` | 19968 x 6656 | 1 |
| mlp up_proj | `mlp.up_proj` | 19968 x 6656 | 1 |
| mlp down_proj | `mlp.down_proj` | 6656 x 19968 | 1 |

That is 25.16 billion weights. Every column count (6656, 19968, 4096) is a multiple of 128, so no group is padded and the complete rate is exactly 4.125 bits per weight at U4.

## What stays in the original safetensors, and why

1. **Embeddings and the output head (`embed_tokens`, `lm_head`).** Little Nemo has always kept both in bf16: its pack holds only the 120 projection tensors, and the retention work runs a bf16 output head. Glimmer follows the same rule, for three reasons. The head and the embedding table are the two largest tensors (1.34 billion weights each, 2.7 billion between them). The head feeds the logits directly, and Glimmer soft-caps its logits at 20, so rounding error there reaches the output without a layer to absorb it. And an embedding is a table lookup, so a matmul-shaped pack gains nothing for it. They still count toward the cost of running the model: bf16 they take 5.4 GB. If they are packed later, that is a decision with its own measurements, not a default.
2. **Norms** (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`, `model.language_model.norm`): 6656 values each, tiny and sensitive.
3. **The vision tower, adapter and projection** (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`): 1.8 billion parameters in many small, differently shaped tensors, with biases. The text path does not need them, and image input is a later workstream.

## The recipe

U4, the converter's default recipe (`absmax`): one f16 scale per 128 weights, `scale = max|w| / 7`, nothing ever clipped. This is the recipe the shipping Little Nemo U4 pack was made with, and it is what `nq2_uconv` does with no recipe flag. The opt-in members (`search`, `lattice`, `neg`, pools) stay opt-in: JD's rule of 1 December is that a recipe becomes the default only after it passes the battery, and no Glimmer battery exists yet, because there is no Glimmer inference path to run one. Weight error is a proxy and nothing ships on it alone.

Not yet checked on Glimmer: the CUDA lane for the search members (`nq2_uconv` built with `-DNQ2_GPU`). Glimmer's largest packed tensor is 133 million weights (0.53 GB as fp32), larger than any Little Nemo tensor (101 million), so the lane's buffers need checking before it is trusted here. `absmax` never uses the GPU.

## Running it

```
nq2_uconv --ckpt D:\models\muse-glimmer-30b-bf16\original --out-dir D:\models\muse-glimmer-30b-nanotensor --bits 4 --threads 12
```

The output is `muse-glimmer-30b-u4.nq2` plus `muse-glimmer-30b-u4.nq2manifest` (a generation id and a per-tensor digest). Memory is bounded by one tensor at a time: the loader widens one bf16 tensor to fp32 (at most 0.53 GB) and the codes and scales are a fraction of that, so the run stays well under 2 GB.

## What an inference path for Glimmer would take

This is a separate workstream and needs JD's go. In short:
1. A model description for the Glimmer layer: pre- and post-norms around attention and around the MLP (four RMS norms per layer), SwiGLU, and an output multiplier.
2. Grouped-query attention with 32 query and 2 key/value heads, a gate computed by `self_attn.gate_proj` and applied to the attention output (the exact form is in the Hugging Face modelling code, `transformers` 5.15 or later), and a QK scale factor (`qk_scale_factor` 3.87).
3. Layers in a repeating local, local, local, global pattern: local layers use a 2048-token sliding window and RoPE (theta 500,000); global layers use no positional rotation here (`layer_rope_theta` is 0 on them), so the KV cache needs two layouts.
4. The output head with final logit soft-capping at 20 and the 200,000-token BPE tokenizer with its 2,048 special tokens and chat template.
5. The vision encoder (50 layers, ViT-G/14 style) and its projector, only when image input is wanted; text first.

## Credits

Muse Glimmer 30B is Meta Superintelligence Lab's model, Apache 2.0 (`meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`). The pack format and the U-pack recipe are NTSE's own; the Ozaki II options are described in [OZAKI-II-CONVERSION.md](OZAKI-II-CONVERSION.md), with the papers credited there.