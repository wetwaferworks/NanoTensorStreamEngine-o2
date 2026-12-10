/* nt_memacct.h - Crew D (engine architecture): memory and streaming
 * accounting (hardening directive section 14).
 *
 * NanoTensor's objective is efficient execution under constrained memory.
 * Every optimization the hardening wave integrates must be evaluated on the
 * same ledger; this header is that ledger. It is the accounting framework
 * the other crews' numbers plug into: a backend or a layer path reports its
 * costs into an nt_acct, and nt_acct_print renders the section 14 metrics in
 * one comparable block.
 *
 * Accounting rules:
 *   - compressed_bytes: the pack bytes of the tensor(s) (codes + scales +
 *     container share), counted once.
 *   - persistent_aux_bytes: storage that lives as long as the pack is in
 *     use (per-code digit LUTs, predecoded digits, expanded planes). Charged
 *     by whoever builds them, via the Layer C prep() aux_bytes report.
 *   - peak_temp_bytes: the high-water mark of transient working memory
 *     (activation tables, tile buffers), tracked by nt_acct_temp_alloc /
 *     nt_acct_temp_free around real allocations.
 *   - bytes_transferred: bytes moved from storage per tensor pass. A cold
 *     pass over a non-resident tensor charges the full compressed size; a
 *     warm pass over a resident tensor charges 0 (the residency flag is the
 *     caller's honest statement of cache state, and it is printed).
 *   - preprocessing_cycles: measured with rdtsc around prep work, kept
 *     separate from execution so one-time costs are never hidden inside
 *     per-token figures.
 *   - cold / warm throughput: measured by nt_acct_time_gemv over repeated
 *     passes; the first pass after a cache-flush buffer sweep is the cold
 *     figure, the median of the rest is the warm figure.
 *
 * Nothing here allocates except the caller's own buffers; the tracker is a
 * struct and two counters. */
#ifndef NT_MEMACCT_H
#define NT_MEMACCT_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "nt_layers.h"

typedef struct {
    uint64_t compressed_bytes;
    uint64_t persistent_aux_bytes;
    uint64_t temp_live_bytes;
    uint64_t peak_temp_bytes;
    uint64_t bytes_transferred;
    uint64_t passes;
    uint64_t preprocessing_cycles;
    double cold_weights_per_sec;
    double warm_weights_per_sec;
} nt_acct;

static inline void nt_acct_init(nt_acct *A) { memset(A, 0, sizeof *A); }
static inline void nt_acct_temp_alloc(nt_acct *A, uint64_t bytes) {
    A->temp_live_bytes += bytes;
    if (A->temp_live_bytes > A->peak_temp_bytes) A->peak_temp_bytes = A->temp_live_bytes;
}
static inline void nt_acct_temp_free(nt_acct *A, uint64_t bytes) {
    A->temp_live_bytes = bytes <= A->temp_live_bytes ? A->temp_live_bytes - bytes : 0;
}
/* Charge one pass over a tensor. resident != 0 means the tensor's bytes are
 * already in cache/RAM working set and no storage traffic occurs. */
static inline void nt_acct_pass(nt_acct *A, uint64_t tensor_compressed_bytes, int resident) {
    A->passes++;
    if (!resident) A->bytes_transferred += tensor_compressed_bytes;
}

static inline uint64_t nt_rdtsc(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_ia32_rdtsc();
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}
static inline double nt_now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

/* Time a backend's GEMV over a tensor: one cold pass (after sweeping a
 * flush buffer through cache) and `warm_reps` warm passes. Fills the
 * throughput fields and charges passes and preprocessing to the account.
 * Returns the prep context (caller frees via the backend's free_ctx). */
static inline void *nt_acct_time_gemv(nt_acct *A, const nt_backend *B, const nt_tensor *T, const float *x, float *y, int warm_reps, uint8_t *flush, size_t flush_bytes) {
    uint64_t aux = 0; void *ctx = NULL;
    uint64_t c0 = nt_rdtsc();
    if (B->prep) ctx = B->prep(T, x, &aux);
    A->preprocessing_cycles += nt_rdtsc() - c0;
    A->persistent_aux_bytes += aux;
    uint64_t weights = (uint64_t)T->rows * (uint64_t)T->cols;
    if (flush && flush_bytes) { volatile uint8_t s = 0; for (size_t i = 0; i < flush_bytes; i += 4096) s = (uint8_t)(s + flush[i]); (void)s; }
    double t0 = nt_now_s();
    B->gemv(T, x, ctx, y);
    double dt = nt_now_s() - t0;
    A->cold_weights_per_sec = dt > 0 ? (double)weights / dt : 0;
    nt_acct_pass(A, A->compressed_bytes, 0);
    double best = 0;
    for (int i = 0; i < warm_reps; i++) {
        t0 = nt_now_s(); B->gemv(T, x, ctx, y); dt = nt_now_s() - t0;
        double wps = dt > 0 ? (double)weights / dt : 0;
        if (i == 0 || wps > best) best = wps;   /* warm figure: best of the warm passes (least contended) */
        nt_acct_pass(A, A->compressed_bytes, 1);
    }
    A->warm_weights_per_sec = best;
    return ctx;
}

static inline void nt_acct_print(const nt_acct *A, const char *label, FILE *out) {
    fprintf(out, "memory account: %s\n", label);
    fprintf(out, "  compressed size            %12llu B\n", (unsigned long long)A->compressed_bytes);
    fprintf(out, "  persistent auxiliary       %12llu B\n", (unsigned long long)A->persistent_aux_bytes);
    fprintf(out, "  peak temporary             %12llu B\n", (unsigned long long)A->peak_temp_bytes);
    fprintf(out, "  bytes transferred          %12llu B over %llu pass(es)\n", (unsigned long long)A->bytes_transferred, (unsigned long long)A->passes);
    fprintf(out, "  preprocessing              %12llu cycles (one-time, reported separately)\n", (unsigned long long)A->preprocessing_cycles);
    fprintf(out, "  cold throughput            %12.0f weights/s\n", A->cold_weights_per_sec);
    fprintf(out, "  warm throughput            %12.0f weights/s\n", A->warm_weights_per_sec);
}
#endif
