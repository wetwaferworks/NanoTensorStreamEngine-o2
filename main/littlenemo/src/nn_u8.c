/* nn_u8.c - see nn_u8.h. MIT License, (c) 2026 Jaydee Wetwork / Wet Wafer Works. */
#include "nn_u8.h"

#include <math.h>

#include "../../tools/u8_dtc_free.h"

int nemo_u8_padded_cols(int cols) { return (cols + NEMO_U8_GROUP - 1) / NEMO_U8_GROUP * NEMO_U8_GROUP; }

int nemo_u8_have_avx2(void) { return uf_have_avx2(); }

void nemo_linear_u8_rows(int use_avx2, const uint8_t *codes, const uint16_t *scales, int cols_padded,
                         const float *x, float *y, int r0, int r1) {
    if (cols_padded <= 0 || cols_padded % NEMO_U8_GROUP) {   /* never a silently short sum */
        for (int r = r0; r < r1; r++) y[r] = (float)NAN;
        return;
    }
    const size_t ng = (size_t)cols_padded / NEMO_U8_GROUP;
    const float *xs[1] = { x };
    int r = r0;
#ifdef UF_X86
    if (use_avx2)
        for (; r + 4 <= r1; r += 4)   /* four rows at once: independent chains, same operations per row */
            u8f_dot4r(1, codes + (size_t)r * cols_padded, (size_t)cols_padded, scales + (size_t)r * ng, ng, cols_padded, x, y + r);
#endif
    for (; r < r1; r++)
        u8f_dot(use_avx2, codes + (size_t)r * cols_padded, scales + (size_t)r * ng, cols_padded, xs, 1, y + r);
}