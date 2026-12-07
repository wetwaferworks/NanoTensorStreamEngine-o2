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
 * (15680 = 122.5 groups). The pack stores that one with its last group padded by zero weights (code 128,
 * level 0), 15744 wide, and the caller pads the activation vector with zeros: the extra columns add exactly
 * +0 and change nothing. nemo_u8_padded_cols gives the padded width.
 *
 * The pack: nemo_u8pack opens a U8 .nq2 pack written by plusone/nq2_uconv (u_pack.h, flags 8) and fetches
 * one matrix at a time, the same per-use fetch the bf16 path makes. forward.c uses it when the model has
 * one (nemo_model.u8) and falls back to bf16 for any tensor the pack does not hold.
 *
 * MIT License, (c) 2026 Jaydee Wetwork / Wet Wafer Works. DTC is JD's idea; Lane 1 by Elfie and Cortana. */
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

typedef struct nemo_u8pack nemo_u8pack;
typedef struct { int rows, cols, cols_p; uint64_t coff, soff; } nemo_u8mat;

/* Opens a U8 pack. NULL on failure, with the reason in why. */
nemo_u8pack *nemo_u8pack_open(const char *path, char *why, size_t whyn);
void nemo_u8pack_close(nemo_u8pack *p);
uint64_t nemo_u8pack_gen(const nemo_u8pack *p);   /* the pack's generation (FNV-1a of its bytes) */
int nemo_u8pack_tensors(const nemo_u8pack *p);
/* 0 and the matrix's place if the pack holds name; -1 if the pack does not hold it; -2 if it holds it with a
 * malformed layout (the caller must refuse that, not fall back). */
int nemo_u8pack_find(const nemo_u8pack *p, const char *name, nemo_u8mat *out);
/* Reads the codes (rows x cols_p bytes) and scales (rows x cols_p/128 half floats) into malloc'd buffers.
 * 0 on success, -1 on any read failure. */
int nemo_u8pack_fetch(const nemo_u8pack *p, const nemo_u8mat *m, uint8_t **codes, uint16_t **scales);
#endif