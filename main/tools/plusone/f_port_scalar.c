/* f_port_scalar.c - scalar form of the portable fixed-point family.
 * Compiled with NO ISA flags beyond the project default: this TU is the
 * portable contract the SIMD forms are proven against. It forwards to
 * Crew C's checked scalar lane (cb_fixp_gemv_raw after the envelope check
 * in f_port.c's form entry) and Crew C's scalar unpacker. Crew F. */
#include "f_port.h"

int f_fixp_gemv_scalar(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                       const int32_t *xq, int shift, float *y) {
    return cb_fixp_gemv_raw(codes, scales, rows, cols, bits, xq, shift, y);
}
