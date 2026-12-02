/* sn_pack.h - SuperNemo pack reader (pure C99, no locks).
 *
 * Reads the NQ2 v3 per-tensor-book pack written by nq2-quantize with
 * --books per-tensor --pq D (and the raw float16 section), plus its
 * .nq2manifest (tensor names, block ranges) and the .shapes.tsv sidecar
 * (tensor element counts: a raw tensor's size is not in the manifest).
 *
 * Expansion is per tensor and per weight range, so a caller can stream a
 * 76 M-weight projection in slabs, or expand one 2.75 M-weight expert at
 * a time. Every reader thread owns its own sn_rd (two FILE handles); the
 * sn_pack itself is immutable after open, so no locks exist anywhere.
 *
 * Direction by JD. Converter by Elfie. Co-implementation by Cortana, built
 * with Grok Bot by SpaceX.
 */
#ifndef SN_PACK_H
#define SN_PACK_H

#include <stdint.h>
#include <stdio.h>

#include "sn_dread.h"

typedef struct {
    char *name;
    int raw;                 /* 1: raw float16 section, 0: packed */
    uint64_t count;          /* weights (from the shapes sidecar) */
    uint32_t cols;           /* last shape dimension (row length of a matrix) */
    uint64_t block0;         /* first block, global (packed only) */
    uint64_t nblocks;        /* blocks (packed only) */
    uint64_t book_off;       /* byte offset of this tensor's book in .nq2book */
    uint64_t raw_off;        /* byte offset of the raw float16 data in .nq2 */
} sn_tensor;

typedef struct {
    char *prefix;
    uint32_t block, entries, pq_d, nsub;   /* nsub = block / pq_d, or 1 for flat */
    uint64_t gen, tot_blocks, body_off;    /* body_off = H, start of the index body */
    uint64_t book_floats;                  /* entries * block */
    sn_tensor *t;
    int n;
    int *ht;                               /* open-addressing name table */
    int ht_cap;
    struct sn_pin *pin;                    /* SN_XS_PIN=1: [n] RAM copies of pinned tensors (NULL when off); built
                                              single-threaded before any reader runs, read-only afterwards */
    uint64_t pin_bytes;                    /* RAM held by pinned copies */
} sn_pack;

/* A pinned tensor: the exact bytes of the pack held in RAM (packed: idx/mn/sc of all its blocks plus its book;
 * raw: its fp16 words). Readers copy from here instead of the disk, so every kernel sees identical bytes. */
typedef struct sn_pin { uint8_t *idx; uint16_t *mn, *sc; float *book; uint16_t *raw; } sn_pin;

typedef struct { FILE *fs, *fb; void *fs_buf, *fb_buf; sn_dr *dr; uint64_t n_disk, n_pin, n_ops; } sn_rd;  /* n_disk / n_pin: bytes this handle read from
                                                                            the pack files / copied from pinned RAM (owner thread only, no atomics) */  /* fs_buf/fb_buf: large stdio buffers when SN_XS_BIGREAD=1, else NULL;
                                                                            dr: unbuffered overlapped reader when SN_XS_DIRECT=1, else NULL */

/* Returns 0 on success; on failure prints a plain reason to stderr. */
int sn_pack_open(sn_pack *p, const char *prefix, const char *shapes_tsv);
/* SuperNemo lane books are 256 entries by 256-wide blocks. */
int sn_pack_lane_ok(const sn_pack *p);
void sn_pack_close(sn_pack *p);
const sn_tensor *sn_pack_find(const sn_pack *p, const char *name);

int sn_rd_open(const sn_pack *p, sn_rd *r);
void sn_rd_close(sn_rd *r);

/* SN_XS_PIN: keep tensor t's bytes in RAM; later reads of t through any sn_rd are served from that copy
 * (bit-identical: same bytes). Call before readers run (not thread-safe while building). 0 / -1. */
int sn_pack_pin(sn_pack *p, sn_rd *r, const sn_tensor *t);
/* The RAM sn_pack_pin(p, ., t) would hold, in bytes (0 if t is not in p or is already pinned). */
uint64_t sn_pack_pin_size(const sn_pack *p, const sn_tensor *t);
/* Physical memory available right now, in bytes (Windows: GlobalMemoryStatusEx ullAvailPhys, the same figure as
 * the "Available MBytes" counter; Linux: MemAvailable from /proc/meminfo); 0 if unknown. */
uint64_t sn_avail_phys(void);
const sn_pin *sn_pin_of(const sn_pack *p, const sn_tensor *t);   /* NULL if t is not pinned */
/* Serve a packed range (nb blocks from global block g0; book may be NULL) or a raw range from the pin; 1 = served. */
int sn_pin_pq(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t g0, uint64_t nb,
              uint8_t *idx, uint16_t *mn, uint16_t *sc, float *book);
int sn_pin_raw(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t first, uint64_t n, uint16_t *out);
/* nb blocks of t from global block g0 (book too if not NULL): pin, else SN_XS_DIRECT reader, else seek+fread. 0 / -1. */
int sn_pq_read_blocks(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t g0, uint64_t nb,
                      uint8_t *idx, uint16_t *mn, uint16_t *sc, float *book);
/* sn_expand_book's arithmetic on blocks already in memory: idx/mn/sc hold tensor-local blocks [blk0, blk0 + nbk).
 * Weights [first, first + n) must lie inside them. Bit-identical to sn_expand_book. 0 / -1. */
int sn_expand_mem(const sn_pack *p, const sn_tensor *t, const float *book, uint64_t blk0, uint64_t nbk,
                  const uint8_t *idx, const uint16_t *mn, const uint16_t *sc, uint64_t first, uint64_t n, float *out);

/* Through r->dr (must be non-NULL): read nb blocks from global block g0 of the packed index body
 * (idx nb*nsub bytes, mn and sc nb*2 bytes each) and, if book is not NULL, tensor t's book,
 * all issued as one batch. Same bytes as the seek+fread path. Returns 0 or -1. */
int sn_rd_pq_read(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t g0, uint64_t nb,
                  uint8_t *idx, uint16_t *mn, uint16_t *sc, float *book);

/* Expand weights [first, first+n) of tensor t to float32 in out.
 * Packed tensors reconstruct w = mn + sc * book[sub][idx][i]; raw tensors
 * widen float16. Returns 0 or -1 (range error, short read). */
int sn_expand(const sn_pack *p, sn_rd *r, const sn_tensor *t,
              uint64_t first, uint64_t n, float *out);

/* sn_expand with the tensor's book supplied by the caller (see sn_load_book); NULL book is fine for raw tensors. */
int sn_expand_book(const sn_pack *p, sn_rd *r, const sn_tensor *t, const float *book,
                   uint64_t first, uint64_t n, float *out);

float sn_f16_to_f32(uint16_t h);

/* 65536-entry float16 -> float32 table, filled once by sn_pack_open before
 * any thread starts, read-only afterwards (no locks needed). */
extern float sn_f16_lut[65536];

/* ---- fused matrix-vector kernels (no expansion to a weight matrix) ----
 *
 * A packed tensor is a [rows][cols] row-major matrix stored as 256-weight
 * blocks over the flattened matrix; rows need NOT align to blocks (an expert
 * down_proj has 2688 columns, 10.5 blocks). cols must be a multiple of the
 * PQ subvector dim (4).
 *
 * Per block:  sum_j w[j] x[j]  =  m * sum(x segment) + s * sum_sub c[sub][idx] . x
 * so a weight is never rebuilt: one book row dot per 4 weights. P is the
 * double prefix sum of x (P[0] = 0, P[j+1] = P[j] + x[j]), length cols + 1.
 * Rows [r0, r1) land in y[0 .. r1 - r0). A row is always accumulated in the
 * same order, so splitting rows across lanes is bit-identical to one lane. */
int sn_load_book(const sn_pack *p, sn_rd *r, const sn_tensor *t, float *book);
int sn_pq_rows(const sn_pack *p, sn_rd *r, const sn_tensor *t,
               const float *book, int cols, const float *x, const double *P,
               int r0, int r1, float *y);
/* Read n raw float16 bit patterns of a raw tensor starting at weight first. */
int sn_raw_read16(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t first, uint64_t n, uint16_t *out);
/* Raw float16 tensor, same contract (no book, no prefix). */
int sn_raw_rows(const sn_pack *p, sn_rd *r, const sn_tensor *t, int cols,
                const float *x, int r0, int r1, float *y);

#endif
