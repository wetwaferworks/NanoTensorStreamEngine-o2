/* sn_dread.h - unbuffered, sector-aligned, optionally parallel pack reads (pure C99, no locks).
 *
 * One flag, default off, read in sn_rd_open (sn_pack.c):
 *   SN_XS_DIRECT=1  open .nq2/.nq2book unbuffered (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED on
 *                   Windows, O_DIRECT on Linux). Each read is widened to a sector-aligned span (offset
 *                   rounded down, end rounded up; sector = max(4096, FileStorageInfo logical/physical))
 *                   read into a sector-aligned VirtualAlloc buffer, and the wanted bytes are copied out.
 *                   Spans are split into 2 MiB aligned chunks with up to SN_XS_DIRECT_QD (default 8,
 *                   1..16) in flight as overlapped reads issued by the calling thread; every segment of
 *                   one call (idx, mn, sc and book of a tensor) goes out together. No helper threads;
 *                   each in-flight slot is owned by the one calling thread, so no atomics or mutexes are
 *                   needed. On Linux the chunks run in order (pread). No file cache growth.
 * Off: sn_rd.dr is NULL and every caller takes its original seek+fread path unchanged.
 * The reader also supports buffered overlapped reads (direct=0, par=1) for tests; no flag maps to it.
 * Bytes delivered are identical in all modes.
 *
 * Each sn_dr belongs to one sn_rd, which belongs to one thread: no mutexes anywhere.
 */
#ifndef SN_DREAD_H
#define SN_DREAD_H

#include <stddef.h>
#include <stdint.h>

#define SN_DR_CHUNK   (2u * 1024u * 1024u)   /* parallel read size (multiple of any sector size used) */
#define SN_DR_QD_MAX  16
#define SN_DR_ALIGN_DEFAULT 4096u

/* ---- pure planning logic (unit-tested on every platform) ---- */

/* The aligned span covering [off, off+len): aoff = off rounded down to `align`,
 * alen = (off+len rounded up) - aoff, head = off - aoff. align must be a power of two
 * (1 means no alignment). Returns 0, or -1 on a bad align or overflow. */
typedef struct { uint64_t aoff; uint64_t alen; uint64_t head; } sn_dr_span;
int sn_dr_span_of(uint64_t off, uint64_t len, uint32_t align, sn_dr_span *s);

/* Number of chunks an aligned length splits into (ceil(alen / chunk)), chunk > 0. */
uint64_t sn_dr_nchunks(uint64_t alen, uint64_t chunk);

/* Chunk k of a span: byte start (relative to aoff) and length; the last chunk is shorter.
 * Every chunk start is a multiple of chunk, so it stays aligned when chunk % align == 0. */
void sn_dr_chunk(uint64_t alen, uint64_t chunk, uint64_t k, uint64_t *start, uint64_t *clen);

/* Bytes chunk (start, clen) must deliver for the caller's range to be complete: chunks
 * that end at or before head+len must be full; the chunk holding the range end needs to
 * reach head+len; chunks entirely past it (none, by construction) need 0. The final
 * sector may be short only when the file ends inside it (EOF). */
uint64_t sn_dr_need(uint64_t head, uint64_t len, uint64_t start, uint64_t clen);

/* ---- reader ---- */

typedef struct { int file; uint64_t off; void *dst; uint64_t len; } sn_dr_seg;  /* file: 0 .nq2, 1 .nq2book */
typedef struct sn_dr sn_dr;

/* direct: unbuffered + aligned, par: overlapped 2 MiB chunks, qd: in-flight chunks when par (clamped 1..16).
 * Returns NULL if both flags are off or the files cannot be opened that way (the caller
 * then keeps its stdio path). */
sn_dr *sn_dr_open(const char *nq2, const char *book, int direct, int par, int qd);
void sn_dr_close(sn_dr *d);
uint32_t sn_dr_align(const sn_dr *d);   /* alignment in use (1 when not direct) */

/* Read every segment completely into its dst. Returns 0, or -1 on any short read/error. */
int sn_dr_readv(sn_dr *d, const sn_dr_seg *segs, int n);

/* Flag helpers (env var equals "1"; qd parses SN_XS_DIRECT_QD, default 8). */
int sn_dr_flag(const char *name);
int sn_dr_env_qd(void);

#endif
