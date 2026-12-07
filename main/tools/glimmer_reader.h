/* glimmer_reader.h - the pack reader for --gpu-stream (Keyes, I/O lane).
 *
 * Reads a fixed, cyclic list of file ranges (the plan) into a caller-owned ring
 * (for --gpu-stream: Seven's 256 MB pinned host ring), with many unbuffered,
 * 4 KiB-aligned, overlapped reads in flight on one I/O completion port, from the
 * main pack and optionally a byte-identical mirror on a second drive.
 *
 * Submit/finish split: one reader thread submits reads as far ahead as ring space
 * allows and collects completions; the consumer takes finished chunks strictly in
 * plan order with grd_next() and gives their ring space back, in the same order,
 * with grd_release(). The plan never depends on activations, so with cyclic = 1 the
 * reader runs straight on into the next token's pass. The consumer touches a
 * chunk's bytes only after grd_next() returned it. No mutexes: C11 atomics, an
 * event for "a chunk was published", and a completion-port packet for "ring space
 * was released".
 *
 * Which drive a chunk comes from cannot change any byte the consumer sees (the
 * mirror is the same file); mirror_mode chooses the split:
 *   GRD_MIRROR_OFF   every read from the main copy
 *   GRD_MIRROR_AUTO  a read goes to the mirror whenever fewer than qd_mirror mirror
 *                    reads are in flight, else to the main copy (the slow drive is
 *                    kept exactly as busy as it can be, whatever its speed right now)
 *   GRD_MIRROR_SHARE share_permille of the chunks (by count) go to the mirror
 *
 * Pure C, Windows (CreateIoCompletionPort / ReadFile / GetQueuedCompletionStatusEx).
 * Ideas: submit/finish split and 4 KiB blocks from MFlashKV (MiniMax-AI, MIT),
 * written here from scratch; ring contract from Seven's --gpu-stream design;
 * mirror copy (c53a64e) and direct reads (b4ecf61) by Cortana. */
#ifndef GLIMMER_READER_H
#define GLIMMER_READER_H
#include <stddef.h>
#include <stdint.h>

enum { GRD_MIRROR_OFF = 0, GRD_MIRROR_AUTO = 1, GRD_MIRROR_SHARE = 2 };

/* One file range of the plan. tag is the caller's own id (for --gpu-stream:
 * sweep id * 64 + segment index, or anything else); dst is passed through. */
typedef struct { uint64_t off, len; int tag; uint64_t dst; } grd_seg;

typedef struct {
    size_t chunk_bytes;      /* largest single read before rounding, default 4 MiB */
    int qd_main, qd_mirror;  /* reads in flight per drive, default 8 and 3 */
    int mirror_mode;         /* GRD_MIRROR_* */
    int share_permille;      /* for GRD_MIRROR_SHARE */
    int cyclic;              /* 1: after the last range, start the plan again (next token) */
} grd_opts;

/* One finished chunk: bytes [seg.off + pos, + n) of the file are at
 * ring + ring_off + delta. pass counts how many times the plan wrapped. */
typedef struct {
    int seg, tag, dev;
    uint64_t pos, n, dst, pass, seq;
    size_t ring_off;         /* 4 KiB aligned */
    uint32_t delta;          /* bytes to skip at ring_off (alignment of the file offset) */
    size_t span;             /* ring bytes this chunk holds (internal: padding + read size) */
} grd_chunk;

typedef struct grd grd;

void grd_default_opts(grd_opts *o);
/* ring must be 4 KiB aligned (cuMemHostAlloc and VirtualAlloc are) and at least
 * 2 x (chunk_bytes + 8 KiB). mirror may be NULL. Returns 0, or -1 with why. */
int grd_open(grd **out, const char *path, const char *mirror, void *ring, size_t ring_bytes,
             const grd_seg *plan, int nseg, const grd_opts *o, char *why, size_t wl);
/* Next chunk in plan order. wait_ms 0 = poll, < 0 = wait forever.
 * Returns 1 and *c, 0 if none is ready in time, -1 on a read error (why in grd_error). */
int grd_next(grd *r, grd_chunk *c, int wait_ms);
/* Give a chunk's ring space back. Chunks must be released in the order grd_next gave them. */
void grd_release(grd *r, const grd_chunk *c);
/* Restart the plan at range plan_index (0 <= plan_index < nseg), without closing and reopening:
 * for skipped or reordered sweeps. Blocks until the reader has cancelled and drained every read
 * in flight (milliseconds). Chunks taken before the call are invalid afterwards (their bytes may
 * be overwritten at once) and chunks that were published but not yet taken are dropped, so the
 * caller must be finished with (copies completed) and must have released every chunk it holds
 * BEFORE calling. The next grd_next returns range plan_index, pos 0, pass 0. Same thread as
 * grd_next/grd_release. Returns 0, or -1 (bad index, read error, reader gone). Also restarts a
 * non-cyclic plan that has ended. */
int grd_seek(grd *r, int plan_index);
const char *grd_error(const grd *r);
/* Bytes read from each drive (payload, not rounding) and reads issued so far. */
void grd_stats(const grd *r, uint64_t *bytes_main, uint64_t *bytes_mirror, uint64_t *reads);
/* Stops the reader: cancels and waits for every read still in flight, joins the thread, closes
 * the files. The RING MUST BE IDLE before grd_close, and stay valid until it returns: no copy or
 * other use of any chunk's bytes may still be running, and every chunk taken should have been
 * released. Do not free, unpin or reuse the ring before grd_close has returned (a cancelled read
 * can still be completing until then). After it returns the reader never touches the ring again.
 * Non-Windows builds: every function is a stub; grd_open returns -1 ("unsupported on this OS"),
 * so a build with -DNQ2_GREADER links and the caller falls back to its own reader. */
void grd_close(grd *r);

/* Engine-wide reader settings. The engine's main() sets them from its flags
 * (--mirror FILE, --mirror-auto N, --reader-qd N, --reader-chunk-mb N) before the
 * stream driver starts; the driver reads them when it opens its reader. mirror is
 * kept as a pointer (argv lives for the whole run). Defaults: no mirror, auto
 * split with 2 mirror reads in flight, 4 main reads in flight, 16 MiB chunks
 * (the best measured on TheWorkstation, Dec 6). */
void grd_set_engine_defaults(const char *mirror, const grd_opts *o);
const char *grd_get_engine_defaults(grd_opts *o);
#endif