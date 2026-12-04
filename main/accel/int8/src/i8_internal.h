/* i8_internal.h - shared between the int8 core and its GPU lanes. */
#ifndef NTSE_I8_INTERNAL_H
#define NTSE_I8_INTERNAL_H
#include "ntse_i8.h"

void *i8_dl_open(const char *name);
void *i8_dl_sym(void *lib, const char *name);
void i8_dl_close(void *lib);

/* Pads each row of an int8 matrix (rows x K) to K4*4 bytes with zeros
 * so GPU lanes can read packed 32-bit words. Zero padding adds 0 to
 * every sum, so it cannot change a result. */
int32_t *i8_pack_words(const int8_t *src, int rows, int64_t K, int64_t K4);

typedef struct {
    /* chunk is the certified product count per int32 chunk; a GPU lane
     * flushes every floor(chunk / 4) words (4 products per word). */
    int (*gemm)(void *be, const int8_t *A, const int8_t *B, int64_t *Y,
                int M, int N, int64_t K, int64_t chunk, int block,
                int reps, double *kernel_s, const char **path);
    void (*destroy)(void *be);
} i8_ops;

void *i8_cuda_open(const i8_ops **ops, char *name, size_t nl,
                   char *why, size_t wl);
void *i8_vk_open(const i8_ops **ops, unsigned flags, char *name, size_t nl,
                 int *software, char *why, size_t wl);
/* smallest column count that uses the x8-col GPU GEMV (profiled) */
#ifndef I8_V4_MIN_N
#define I8_V4_MIN_N 2
#endif

#endif
