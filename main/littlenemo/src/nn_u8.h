/* nn_u8.h - Little Nemo: matrix-vector products over U8 packs, on the shared Lane 1 kernel.
 *
 * Nemotron's weights have been bf16 (nn.c) or the PQ d4 pack (the GPU lane). The Glimmer engine's U8 pack
 * and its Dense Tensor Compute kernel (main/tools/u8_dtc_free.h) work for any matrix whose width is a
 * multiple of 128; this wraps that same kernel for Nemotron-H so there is one Lane 1, not a copy:
 * every weight adds its own rounded product, then each 128-wide group is folded in with its scale, and
 * the eight lanes are summed in a fixed order. Each row is computed on its own, so the result does not
 * depend on how rows are split across threads or on whether AVX2 is used.
 *
 * Widths: every Nemotron-Nano-9B-v2 matrix is a multiple of 128 wide except the MLP down projection
 * (15680 = 122.5 groups). Pad that one with zeros to 15744: a code of 128 is level 0 and the padded
 * activations are 0, so the extra columns add exactly +0 and change nothing. nemo_u8_padded_cols gives
 * the padded width; the caller pads the activation vector (and the packer pads the codes).
 *
 * Not yet wired into forward.c: that needs a U8 pack of the checkpoint (none exists yet). MIT License,
 * (c) 2026 Jaydee Wetwork / Wet Wafer Works. DTC is JD's idea; Lane 1 by Elfie and Cortana. */
#ifndef NEMO_NN_U8_H
#define NEMO_NN_U8_H
#include <stddef.h>
#include <stdint.h>

#define NEMO_U8_GROUP 128

/* Width rounded up to a whole number of groups. */
int nemo_u8_padded_cols(int cols);

/* 1 if this CPU runs the AVX2 version of the kernel (same bits as the portable one). */
int nemo_u8_have_avx2(void);

/* y[r] for r in [r0, r1): Lane 1 dot of row r with x. codes is row-major [rows][cols_padded] bytes,
 * scales is row-major [rows][cols_padded / 128] half floats, x has cols_padded floats. */
void nemo_linear_u8_rows(int use_avx2, const uint8_t *codes, const uint16_t *scales, int cols_padded,
                         const float *x, float *y, int r0, int r1);
#endif