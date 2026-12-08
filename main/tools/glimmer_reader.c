/* glimmer_reader.c - see glimmer_reader.h. Keyes, 2026-12-06/07. Pure C.
 * The reader itself is Windows-only (completion ports). On other systems every call
 * is a stub that reports "unsupported", so -DNQ2_GREADER links and the engine falls back. */
#include "glimmer_reader.h"
#include <stdio.h>
#include <string.h>

void grd_default_opts(grd_opts *o) {
    memset(o, 0, sizeof *o);
    o->chunk_bytes = (size_t)4 << 20; o->qd_main = 8; o->qd_mirror = 3; o->mirror_mode = GRD_MIRROR_OFF; o->share_permille = 200; o->cyclic = 1;
}

static const char *g_grd_mirror = NULL;
static grd_opts g_grd_eng; static int g_grd_eng_set = 0;
void grd_set_engine_defaults(const char *mirror, const grd_opts *o) { g_grd_mirror = mirror; if (o) { g_grd_eng = *o; g_grd_eng_set = 1; } }
const char *grd_get_engine_defaults(grd_opts *o) {
    if (g_grd_eng_set) *o = g_grd_eng;
    else { grd_default_opts(o); o->chunk_bytes = (size_t)16 << 20; o->qd_main = 4; o->qd_mirror = 2; o->mirror_mode = GRD_MIRROR_AUTO; }
    return g_grd_mirror;
}

#ifdef _WIN32
#include <windows.h>
#include <stdatomic.h>
#include <stdlib.h>

#define GRD_WIN 4096          /* chunks between the oldest unreleased one and the newest submitted */
#define GRD_PAGE 4096ull

typedef struct { OVERLAPPED ov; grd_chunk c; uint64_t need; } grd_io;   /* OVERLAPPED must stay first */

struct grd {
    HANDLE h[2], port, th, pub_ev, seek_ev;
    uint8_t *ring; size_t ring_bytes;
    grd_seg *plan; int nseg; grd_opts o;
    grd_io io[GRD_WIN];
    unsigned char done[GRD_WIN];               /* reader thread only */
    /* reader thread only */
    uint64_t seq_next, seg_pos, pass, wpos; int seg_i, finished, out[2], acc;
    /* shared */
    atomic_ullong pub;                         /* chunks [0, pub) finished and published, in plan order */
    atomic_ullong freed;                       /* ring bytes released so far (consumer) */
    atomic_ullong consumed;                    /* chunks released so far (consumer) */
    atomic_int waiting, stop, err, ended, texited;
    atomic_ullong seek_req;                    /* plan index + 1 while a grd_seek is pending, else 0 */
    atomic_int seek_done;
    uint64_t seek_base;                        /* first chunk number after the seek (written before seek_done) */
    atomic_ullong bytes[2], reads;
    char why[256];
    uint64_t cons_next;                        /* consumer only */
};

static void grd_fail(grd *r, const char *msg, unsigned long code) {
    if (!atomic_exchange(&r->err, 1)) snprintf(r->why, sizeof r->why, "%s (error %lu)", msg, code);
    SetEvent(r->pub_ev);
}

/* Plan the next chunk from the current position; does not advance. */
static void grd_peek(const grd *r, uint64_t *foff, uint64_t *n) {
    const grd_seg *s = &r->plan[r->seg_i];
    uint64_t start = s->off + r->seg_pos, segend = s->off + s->len, end = start + r->o.chunk_bytes;
    if (end >= segend) end = segend;
    else { uint64_t a = end & ~(GRD_PAGE - 1); if (a > start) end = a; }   /* next chunk starts on a page */
    *foff = start; *n = end - start;
}

/* Try to submit one read. 1 = submitted, 0 = no room (drive queue, ring or window), -1 = error. */
static int grd_submit_one(grd *r) {
    if (r->finished) return 0;
    if (r->seq_next - atomic_load(&r->consumed) >= GRD_WIN) return 0;
    uint64_t foff, n; grd_peek(r, &foff, &n);
    uint64_t a = foff & ~(GRD_PAGE - 1); uint32_t delta = (uint32_t)(foff - a);
    uint64_t rsz = (delta + n + GRD_PAGE - 1) & ~(GRD_PAGE - 1);
    uint64_t p = r->wpos % r->ring_bytes, pad = p + rsz > r->ring_bytes ? r->ring_bytes - p : 0;
    uint64_t span = pad + rsz;
    if (span > r->ring_bytes - (r->wpos - atomic_load(&r->freed))) return 0;
    int dev = -1, acc = r->acc;
    int hasm = r->h[1] != INVALID_HANDLE_VALUE;
    if (!hasm || r->o.mirror_mode == GRD_MIRROR_OFF) { if (r->out[0] < r->o.qd_main) dev = 0; }
    else if (r->o.mirror_mode == GRD_MIRROR_AUTO) {
        if (r->out[1] < r->o.qd_mirror) dev = 1; else if (r->out[0] < r->o.qd_main) dev = 0;
    } else {
        int want = 0; acc += r->o.share_permille; if (acc >= 1000) { acc -= 1000; want = 1; }
        if (r->out[want] < (want ? r->o.qd_mirror : r->o.qd_main)) dev = want;
    }
    if (dev < 0) return 0;
    r->acc = acc;
    uint64_t seq = r->seq_next; grd_io *io = &r->io[seq % GRD_WIN];
    memset(&io->ov, 0, sizeof io->ov);
    io->ov.Offset = (DWORD)a; io->ov.OffsetHigh = (DWORD)(a >> 32);
    io->c.seg = r->seg_i; io->c.tag = r->plan[r->seg_i].tag; io->c.dev = dev;
    io->c.pos = r->seg_pos; io->c.n = n; io->c.dst = r->plan[r->seg_i].dst; io->c.pass = r->pass; io->c.seq = seq;
    io->c.ring_off = (size_t)(pad ? 0 : p); io->c.delta = delta; io->c.span = (size_t)span;
    io->need = delta + n;
    r->done[seq % GRD_WIN] = 0;
    r->wpos += span; r->seq_next++; r->out[dev]++;
    r->seg_pos += n;
    if (r->seg_pos >= r->plan[r->seg_i].len) {
        r->seg_pos = 0;
        if (++r->seg_i == r->nseg) { if (r->o.cyclic) { r->seg_i = 0; r->pass++; } else r->finished = 1; }
    }
    atomic_fetch_add(&r->reads, 1);
    if (!ReadFile(r->h[dev], r->ring + io->c.ring_off, (DWORD)rsz, NULL, &io->ov) && GetLastError() != ERROR_IO_PENDING) {
        grd_fail(r, "pack read could not start", GetLastError()); return -1;
    }
    return 1;
}

/* Reader thread: a grd_seek is pending. Cancel and drain every read in flight, drop everything
 * published but not yet taken, and restart the plan at the requested index. */
static void grd_do_seek(grd *r) {
    uint64_t idx = atomic_load(&r->seek_req) - 1;
    OVERLAPPED_ENTRY ent[64];
    for (int dv = 0; dv < 2; dv++) if (r->h[dv] != INVALID_HANDLE_VALUE) CancelIoEx(r->h[dv], NULL);
    for (int tries = 0; r->out[0] + r->out[1] > 0; ) {
        ULONG got = 0;
        if (!GetQueuedCompletionStatusEx(r->port, ent, 64, &got, 1000, FALSE)) {
            if (GetLastError() == WAIT_TIMEOUT && ++tries < 30) continue;
            grd_fail(r, "reads did not drain for a seek", GetLastError()); break;
        }
        for (ULONG i = 0; i < got; i++) if (ent[i].lpOverlapped) r->out[((grd_io *)ent[i].lpOverlapped)->c.dev]--;
    }
    memset(r->done, 0, sizeof r->done);
    r->seg_i = (int)idx; r->seg_pos = 0; r->finished = 0; r->pass = 0;
    atomic_store(&r->freed, r->wpos);              /* every ring byte is free again */
    atomic_store(&r->consumed, r->seq_next);
    atomic_store(&r->pub, r->seq_next);
    r->seek_base = r->seq_next;
    atomic_store(&r->ended, 0);
    atomic_store(&r->seek_req, 0);
    atomic_store(&r->seek_done, 1); SetEvent(r->seek_ev);
}

static DWORD WINAPI grd_thread(LPVOID arg) {
    grd *r = (grd *)arg;
    OVERLAPPED_ENTRY ent[64];
    for (;;) {
        if (atomic_load(&r->seek_req) && !atomic_load(&r->stop) && !atomic_load(&r->err)) grd_do_seek(r);
        int stopping = atomic_load(&r->stop) || atomic_load(&r->err);
        if (!stopping) {
            int k;
            while ((k = grd_submit_one(r)) == 1) {}
            if (k < 0) stopping = 1;
        }
        int outstanding = r->out[0] + r->out[1];
        if (stopping && !outstanding) break;
        if (r->finished && !outstanding) {
            /* plan done (non-cyclic): tell the consumer, then idle until a seek or close */
            atomic_store(&r->ended, 1); SetEvent(r->pub_ev);
            ULONG got = 0; GetQueuedCompletionStatusEx(r->port, ent, 64, &got, 50, FALSE);
            continue;
        }
        if (!stopping && !outstanding) {
            /* blocked on ring space or the window: ask the consumer to wake us, then look once more */
            atomic_store(&r->waiting, 1);
            if (grd_submit_one(r) == 1) { atomic_store(&r->waiting, 0); continue; }
        }
        ULONG got = 0;
        BOOL ok = GetQueuedCompletionStatusEx(r->port, ent, 64, &got, outstanding ? 1000 : 50, FALSE);
        atomic_store(&r->waiting, 0);
        if (!ok) { if (GetLastError() == WAIT_TIMEOUT) continue; grd_fail(r, "completion port wait failed", GetLastError()); continue; }
        int newpub = 0;
        for (ULONG i = 0; i < got; i++) {
            if (!ent[i].lpOverlapped) continue;                /* a wake-up from grd_release or grd_seek */
            grd_io *io = (grd_io *)ent[i].lpOverlapped;
            DWORD n = 0; int dev = io->c.dev;
            r->out[dev]--;
            if (!GetOverlappedResult(r->h[dev], &io->ov, &n, FALSE) && GetLastError() != ERROR_HANDLE_EOF) {
                if (!atomic_load(&r->stop)) grd_fail(r, "pack read failed", GetLastError());
                continue;
            }
            if ((uint64_t)n < io->need) { grd_fail(r, "pack read came back short", (unsigned long)n); continue; }
            atomic_fetch_add(&r->bytes[dev], io->c.n);
            r->done[io->c.seq % GRD_WIN] = 1;
        }
        uint64_t p = atomic_load(&r->pub);
        while (p < r->seq_next && r->done[p % GRD_WIN]) { r->done[p % GRD_WIN] = 0; p++; newpub = 1; }
        if (newpub) { atomic_store(&r->pub, p); SetEvent(r->pub_ev); }
    }
    atomic_store(&r->ended, 1); atomic_store(&r->texited, 1); SetEvent(r->pub_ev); SetEvent(r->seek_ev);
    return 0;
}

int grd_open(grd **out, const char *path, const char *mirror, void *ring, size_t ring_bytes,
             const grd_seg *plan, int nseg, const grd_opts *o, char *why, size_t wl) {
    *out = NULL;
    if (!ring || ((uintptr_t)ring & (GRD_PAGE - 1)) || nseg < 1 || !plan) { snprintf(why, wl, "reader: bad ring or plan"); return -1; }
    grd_opts d; if (!o) { grd_default_opts(&d); o = &d; }
    if (o->chunk_bytes < GRD_PAGE || o->qd_main < 1 || ring_bytes < 2 * (o->chunk_bytes + 2 * GRD_PAGE)) { snprintf(why, wl, "reader: ring too small for the chunk size"); return -1; }
    for (int i = 0; i < nseg; i++) if (!plan[i].len) { snprintf(why, wl, "reader: empty range %d in the plan", i); return -1; }
    grd *r = (grd *)calloc(1, sizeof *r);
    if (!r) { snprintf(why, wl, "reader: out of memory"); return -1; }
    r->h[0] = r->h[1] = INVALID_HANDLE_VALUE;
    r->ring = (uint8_t *)ring; r->ring_bytes = ring_bytes & ~(size_t)(GRD_PAGE - 1); r->o = *o;
    if (r->o.qd_mirror < 1) r->o.qd_mirror = 1;
    r->plan = (grd_seg *)malloc(sizeof *plan * (size_t)nseg);
    if (!r->plan) { snprintf(why, wl, "reader: out of memory"); free(r); return -1; }
    memcpy(r->plan, plan, sizeof *plan * (size_t)nseg); r->nseg = nseg;
    r->pub_ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    r->seek_ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    r->port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, NULL, 0, 1);
    const char *paths[2] = { path, mirror };
    for (int dv = 0; dv < 2; dv++) {
        if (!paths[dv]) continue;
        r->h[dv] = CreateFileA(paths[dv], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
        if (r->h[dv] == INVALID_HANDLE_VALUE) { snprintf(why, wl, "reader: cannot open %s (error %lu)", paths[dv], GetLastError()); grd_close(r); return -1; }
        if (!CreateIoCompletionPort(r->h[dv], r->port, (ULONG_PTR)(dv + 2), 0)) { snprintf(why, wl, "reader: completion port (error %lu)", GetLastError()); grd_close(r); return -1; }
    }
    if (r->h[1] != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER a, b; GetFileSizeEx(r->h[0], &a); GetFileSizeEx(r->h[1], &b);
        if (a.QuadPart != b.QuadPart) { snprintf(why, wl, "reader: mirror size differs from the pack"); grd_close(r); return -1; }
    }
    r->th = CreateThread(NULL, 0, grd_thread, r, 0, NULL);
    if (!r->th) { snprintf(why, wl, "reader: no thread"); grd_close(r); return -1; }
    *out = r; return 0;
}

int grd_next(grd *r, grd_chunk *c, int wait_ms) {
    DWORD t0 = GetTickCount();
    for (;;) {
        if (r->cons_next < atomic_load(&r->pub)) { *c = r->io[r->cons_next % GRD_WIN].c; r->cons_next++; return 1; }
        if (atomic_load(&r->err)) return -1;
        if (atomic_load(&r->ended)) return 0;
        if (wait_ms == 0) return 0;
        DWORD left = INFINITE;
        if (wait_ms > 0) { DWORD el = GetTickCount() - t0; if (el >= (DWORD)wait_ms) return 0; left = (DWORD)wait_ms - el; }
        WaitForSingleObject(r->pub_ev, left);
    }
}

void grd_release(grd *r, const grd_chunk *c) {
    atomic_fetch_add(&r->freed, (unsigned long long)c->span);
    atomic_store(&r->consumed, c->seq + 1);
    if (atomic_load(&r->waiting)) PostQueuedCompletionStatus(r->port, 0, 1, NULL);
}

int grd_seek(grd *r, int plan_index) {
    if (!r || plan_index < 0 || plan_index >= r->nseg || atomic_load(&r->err) || atomic_load(&r->texited)) return -1;
    atomic_store(&r->seek_done, 0);
    atomic_store(&r->seek_req, (unsigned long long)plan_index + 1);
    PostQueuedCompletionStatus(r->port, 0, 1, NULL);
    while (!atomic_load(&r->seek_done)) {
        WaitForSingleObject(r->seek_ev, 200);
        if (!atomic_load(&r->seek_done) && (atomic_load(&r->texited) || atomic_load(&r->err))) return -1;
    }
    r->cons_next = r->seek_base;
    return atomic_load(&r->err) ? -1 : 0;
}

const char *grd_error(const grd *r) { return r->why; }

void grd_stats(const grd *r, uint64_t *bm, uint64_t *bmi, uint64_t *reads) {
    if (bm) *bm = atomic_load(&((grd *)r)->bytes[0]);
    if (bmi) *bmi = atomic_load(&((grd *)r)->bytes[1]);
    if (reads) *reads = atomic_load(&((grd *)r)->reads);
}

void grd_close(grd *r) {
    if (!r) return;
    if (r->th) {
        atomic_store(&r->stop, 1);
        for (int dv = 0; dv < 2; dv++) if (r->h[dv] != INVALID_HANDLE_VALUE) CancelIoEx(r->h[dv], NULL);
        PostQueuedCompletionStatus(r->port, 0, 1, NULL);
        WaitForSingleObject(r->th, INFINITE); CloseHandle(r->th);
    }
    for (int dv = 0; dv < 2; dv++) if (r->h[dv] != INVALID_HANDLE_VALUE) CloseHandle(r->h[dv]);
    if (r->port) CloseHandle(r->port);
    if (r->pub_ev) CloseHandle(r->pub_ev);
    if (r->seek_ev) CloseHandle(r->seek_ev);
    free(r->plan); free(r);
}

#else  /* not Windows: stubs, so a build with -DNQ2_GREADER links and the engine falls back */
#include <stdint.h>
int grd_open(grd **out, const char *path, const char *mirror, void *ring, size_t ring_bytes,
             const grd_seg *plan, int nseg, const grd_opts *o, char *why, size_t wl) {
    (void)path; (void)mirror; (void)ring; (void)ring_bytes; (void)plan; (void)nseg; (void)o;
    *out = NULL; snprintf(why, wl, "reader: unsupported on this OS (Windows completion ports only)"); return -1;
}
int grd_next(grd *r, grd_chunk *c, int wait_ms) { (void)r; (void)c; (void)wait_ms; return -1; }
void grd_release(grd *r, const grd_chunk *c) { (void)r; (void)c; }
int grd_seek(grd *r, int plan_index) { (void)r; (void)plan_index; return -1; }
const char *grd_error(const grd *r) { (void)r; return "reader: unsupported on this OS"; }
void grd_stats(const grd *r, uint64_t *bm, uint64_t *bmi, uint64_t *reads) { (void)r; if (bm) *bm = 0; if (bmi) *bmi = 0; if (reads) *reads = 0; }
void grd_close(grd *r) { (void)r; }
#endif