# Dense Tensor Compute, Lane 1: the exact summation sequence

Engine commit b7b3662 (`main/tools/u8_dtc.h`, used by `nq2_glimmer_live.c` with `--dtc`). U8 pack rows only.
Any other implementation (Seven's GPU kernels included) must repeat this sequence operation for operation
to give the same bits. Everything is IEEE-754 binary32, round to nearest even, denormals kept (no flush to
zero, no denormals-are-zero), no reassociation, no contraction except the one fused multiply-add named below.

## Inputs

- Codes `c(r, k)`, one byte per weight, `k = 0 .. cols-1`, `cols` a multiple of 128. Offset `off = 128`.
- Group scales: fp16 `h(r, g)` for `g = 0 .. NG-1`, `NG = cols / 128`, widened with `up_h2f` (exact integer
  construction, `plusone/u_pack.h`), giving `sd(r, g)`.
- Activation vector `x` (fp32, `cols` long).

## Step 1: the table (once per vector per sweep)

`TF[k][c] = x[k] * (float)(c - 128)` for `c = 0 .. 255`: one fp32 multiply, one rounding. `(float)(c - 128)`
is exact. 256 floats per activation, laid out `TF[k * 256 + c]`. Who builds which `k` does not matter: each
entry is one independent multiply.

## Step 2: one row, one vector

```
acc[j] = +0.0f                         for j = 0..7
for g = 0 .. NG-1 (ascending):
    part[j] = +0.0f                    for j = 0..7
    for k = 0, 8, 16, ..., 120 (ascending):
        for each lane j = 0..7:
            part[j] = part[j] + TF[(g*128 + k + j) * 256 + c(r, g*128 + k + j)]     (fp32 add, rounded)
    for each lane j:
        acc[j] = fmaf(sd(r, g), part[j], acc[j])                                    (one fused multiply-add)
y = ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
```

Answers to the three questions in the brief:

1. **Order of the gathers within a group.** Lane `j` owns weights `k = j, j+8, j+16, ..., j+120` of the
   group and adds their table entries into `part[j]` in that ascending order, starting from +0. That is 16
   adds per lane per group. The eight lanes are independent (on AVX2 they are one 8-wide gather and one
   8-wide add per step of 8 weights).
2. **The 8-way tree.** It is NOT applied inside a group: the gather sums stay as 8 lane partials. The fixed
   tree `((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))` is applied once per row, at the very end, to the
   8 lane accumulators.
3. **How group partials combine across groups.** Per lane, in ascending group order:
   `acc[j] = fmaf(sd_g, part[j], acc[j])`, a single fused multiply-add with one rounding (not a multiply
   then an add). The scale is never applied inside the group.

Compared with `--no-dtc`, which is the fused path (`uf_unpack_row` + `uf_dot`: unscaled levels, the scale applied once per group by `acc = fma(sd, part, acc)`, the sequence b50649d's k_u8dot matches exactly), the only difference is the inner step:
`part[j] = fmaf((float)q, x[k], part[j])` (one rounding) becomes `part[j] = part[j] + round(x[k] * q)`
(two roundings). Everything around it, including the lanes, the per-group fused scale step and the final
tree, is the same. The per-weight-scaled paths are something else: `--no-fused` (decode each weight with its
scale, then a plain dot) and u_dtc_sgn's dense control.

## Several vectors

With `nv` vectors, every vector runs exactly the sequence above with its own table and its own `part` and
`acc`; sharing the pass over the codes (in groups of 4 vectors on AVX2) changes no operation. Batched output
equals single output bit for bit. Rows are split between threads; each row is done start to end by one
thread, so the thread count never changes a result.

## Not in this lane

The sign-sum variant (Lane 2) and Geometry A (Lane 3) are off by JD's rulings. GPU-resident sweeps in the
engine use the fused kernel (k_u8dot). So that a run never mixes the two sequences, the engine turns DTC off
with one line (`dtc: off for this run ...`) whenever the GPU does any U8 dot products (the resident tail
or `--gpu-stream`); `--no-gpu` runs DTC on every matrix. Lane 1 covers U8 only; U6 and U4 packs take the
fused path.

Direction by JD; DTC is JD's idea; lanes and parity harness by Elfie (`plusone/u_dtc_sgn.c`); engine lane by Cortana.
## The CPU baseline moved when the CPU code stopped contracting (ee8da00)

GCC's default `-ffp-contract=fast` fuses a multiply and an add into an fma wherever it can. The engine's CPU code is now built with
`-ffp-contract=off`, so every `a*b + c` in it is a rounded multiply then a rounded add, exactly as written. This moves the old fused-path
(`--no-dtc`) hashes once; the Lane 1 sequence above is unaffected, because the table-free kernel keeps its multiply and add apart on purpose.

New CPU anchor (G01, 39-token prompt, U8 pack, `--threads 8`, the engine at this commit, `--no-dtc`, same argv as the bit-identity run):

| | before (default contraction) | after (`-ffp-contract=off`) |
|---|---|---|
| prefill logits hash | `0D8200663606D3F8` | `931F98C74A1F299D` |
| 8 generated steps hash | `E496442B417193DD` | `56FA30D79DFF3C08` |

Lane 1 (`--dtc`, table-free, CPU): prefill `6153BDB1CD7510C5`, steps `6144C71A7582F2AE`. The resident GPU tail, the CUDA stream driver and the
Vulkan stream driver all give the same four hashes for the same lane, and the same 8 token ids (53 1045 8609 2515 24 20446 650 26).
