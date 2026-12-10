/* f_port.h - portable SIMD forms of Crew C's conventional backends, with a
 * runtime ISA dispatch prototype. Crew F (portability research), Gizmo
 * Integration and Verification Directive section 7, 2026-12-10.
 *
 * RESEARCH PROTOTYPE. Nothing here is wired into any production call site,
 * and no figure measured with it is a promotion (directive section 8).
 *
 * ---- Dispatch design (Task 1c) ----
 * One function family per kernel, one translation unit per ISA, each TU
 * compiled with only its own ISA flags:
 *     f_port_scalar.c   plain C            (the portable contract)
 *     f_port_avx2.c     -mavx2
 *     f_port_avx512.c   -mavx512f -mavx512dq -mavx512vbmi
 *     f_neon.c          aarch64 only (separate; see its header comment)
 * The shared header declares every form. A form that is not compiled in, or
 * whose ISA the CPU does not report, makes the explicit-form entry points
 * return F_ERR_ISA instead of silently running a different form: a caller
 * (and in particular the correctness battery) always knows which form ran.
 * f_fixp_gemv_auto() is the only entry point allowed to substitute, and it
 * substitutes only among forms already proven bit-identical by the battery.
 *
 * Why per-TU flags rather than one -march=native TU or target attributes:
 * a -march=native binary cannot run its scalar form on the machine it was
 * built for as a *scalar* form (the compiler vectorizes the "scalar" code),
 * so cross-form bit-identity measured in such a binary proves less than it
 * appears to. Per-TU compilation keeps each form honest, and the battery
 * (f_port_test.c) runs unchanged against every form the build produced.
 * NEON joins the same structure: f_neon.c implements the same two kernels
 * behind the same signatures for aarch64, so the battery source is shared;
 * only the runner differs.
 *
 * Bit-identity contract (same as Crew C's, directive section 25):
 * every fixed-point form computes exact int64 group sums; integer addition
 * is associative and no partial sum can overflow inside the envelope, so
 * scalar / AVX2 / AVX-512 forms are BIT-IDENTICAL to each other. The fp32
 * lanes of u_cback.h are not part of this family and remain class 3
 * (tolerance-equivalent) to everything, as Crew C classed them. */
#ifndef F_PORT_H
#define F_PORT_H
#include <stdint.h>
#include "u_dec.h"
#include "u_cback.h"   /* CB_OK / CB_ERR_* , cb_fixp_check, xq conventions */

#define F_OK CB_OK
#define F_ERR_ISA (-10)   /* requested form not compiled in or not present on this CPU */

typedef enum { F_ISA_SCALAR = 0, F_ISA_AVX2 = 1, F_ISA_AVX512 = 2, F_ISA_AVX512W = 3 } f_isa;

/* 1 if the form is compiled into this binary AND the CPU reports the ISA. */
int f_isa_available(f_isa isa);

/* Fixed-point GEMV in one explicit form. Same signature and envelope
 * contract as cb_fixp_gemv (checked entry; refuses outside the envelope
 * with CB_ERR_ENVELOPE), plus F_ERR_ISA. y is float, as in u_cback.h. */
int f_fixp_gemv_form(f_isa isa, const uint8_t *codes, const uint16_t *scales,
                     int rows, int cols, int bits,
                     const int32_t *xq, int shift, int64_t xq_absmax, float *y);

/* Dispatched fixed-point GEMV: widest available form. Bit-identical to
 * every other form inside the envelope (exact integer accumulation). */
int f_fixp_gemv_auto(const uint8_t *codes, const uint16_t *scales,
                     int rows, int cols, int bits,
                     const int32_t *xq, int shift, int64_t xq_absmax, float *y);

/* UDEC12 tile unpack in one explicit form (counts h = code - hmax).
 * Returns F_OK or F_ERR_ISA. All forms produce identical tiles. */
int f_x12_unpack_form(f_isa isa, const uint8_t *gp, int n, int16_t *tile, int hmax);

/* Per-form entry points (defined by the ISA TUs; weak-availability is
 * reported through f_isa_available, these are only called when available). */
int f_fixp_gemv_scalar(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                       const int32_t *xq, int shift, float *y);
int f_fixp_gemv_avx2(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                     const int32_t *xq, int shift, float *y);
int f_fixp_gemv_avx512(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                       const int32_t *xq, int shift, float *y);
/* Crew J: AVX-512 with in-vector widening (j_widen_avx512.c). Explicit
 * form only; f_fixp_gemv_auto never substitutes it (research form, not
 * yet a proven auto candidate). */
int f_fixp_gemv_avx512w(const uint8_t *codes, const uint16_t *scales, int rows, int cols, int bits,
                        const int32_t *xq, int shift, float *y);
void f_x12_unpack_avx2_impl(const uint8_t *gp, int n, int16_t *tile, int hmax);
void f_x12_unpack_avx512_impl(const uint8_t *gp, int n, int16_t *tile, int hmax);
/* Link-time facts defined by the ISA TUs (1 = real form compiled in). */
int f_avx2_compiled(void);
int f_avx512_compiled(void);
int f_avx512w_compiled(void);
int f_vbmi_compiled(void);

#endif /* F_PORT_H */
