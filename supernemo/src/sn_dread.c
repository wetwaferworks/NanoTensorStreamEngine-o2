/* sn_dread.c - see sn_dread.h. Pure C99 plus the OS read calls; no locks, no helper threads. */
#ifndef _WIN32
#define _GNU_SOURCE 1            /* O_DIRECT */
#endif
#include "sn_dread.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602      /* GetFileInformationByHandleEx(FileStorageInfo) */
#endif
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/types.h>
#endif

/* ------------------------------------------------------------------ planning */

int sn_dr_span_of(uint64_t off, uint64_t len, uint32_t align, sn_dr_span *s)
{
    if (!s || align == 0 || (align & (align - 1))) return -1;
    if (len > UINT64_MAX - off) return -1;
    uint64_t a = align, end = off + len;
    if (end > UINT64_MAX - (a - 1)) return -1;
    uint64_t aoff = off & ~(a - 1);
    uint64_t aend = (end + (a - 1)) & ~(a - 1);
    s->aoff = aoff; s->alen = aend - aoff; s->head = off - aoff;
    return 0;
}

uint64_t sn_dr_nchunks(uint64_t alen, uint64_t chunk)
{
    if (chunk == 0) return 0;
    return alen / chunk + (alen % chunk != 0);
}

void sn_dr_chunk(uint64_t alen, uint64_t chunk, uint64_t k, uint64_t *start, uint64_t *clen)
{
    uint64_t st = k * chunk;
    uint64_t ln = st >= alen ? 0 : (alen - st < chunk ? alen - st : chunk);
    if (start) *start = st;
    if (clen) *clen = ln;
}

uint64_t sn_dr_need(uint64_t head, uint64_t len, uint64_t start, uint64_t clen)
{
    uint64_t end = head + len;                 /* end of the wanted bytes, relative to aoff */
    if (end <= start) return 0;
    return end - start < clen ? end - start : clen;
}

int sn_dr_flag(const char *name)
{
    const char *e = getenv(name);
    return (e && e[0] == '1' && e[1] == '\0');
}

int sn_dr_env_qd(void)
{
    const char *e = getenv("SN_XS_DIRECT_QD");
    int q = e ? atoi(e) : 8;
    if (q < 1) q = 1;
    if (q > SN_DR_QD_MAX) q = SN_DR_QD_MAX;
    return q;
}

/* ------------------------------------------------------------------ reader */

struct sn_dr {
    int direct, par, qd;
    uint32_t align;
#ifdef _WIN32
    HANDLE h[2];
    HANDLE ev[SN_DR_QD_MAX];
#else
    int fd[2];
#endif
    unsigned char *buf;      /* align-aligned bounce buffer (direct only) */
    uint64_t cap;
};

static void *al_alloc(uint64_t n, uint32_t align)
{
    if (n == 0 || n > (uint64_t)SIZE_MAX) return NULL;
#ifdef _WIN32
    (void)align;                         /* VirtualAlloc: page-aligned (64 KiB base), covers any sector <= 64 KiB */
    return VirtualAlloc(NULL, (SIZE_T)n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void *p = NULL;
    size_t a = align < sizeof(void *) ? sizeof(void *) : align;
    return posix_memalign(&p, a, (size_t)n) == 0 ? p : NULL;
#endif
}

static void al_free(void *p)
{
#ifdef _WIN32
    if (p) VirtualFree(p, 0, MEM_RELEASE);
#else
    free(p);
#endif
}

uint32_t sn_dr_align(const sn_dr *d) { return d ? d->align : 0; }

#ifdef _WIN32
static uint32_t win_sector(HANDLE h)
{
    uint32_t a = SN_DR_ALIGN_DEFAULT;
    FILE_STORAGE_INFO si;
    memset(&si, 0, sizeof(si));
    if (GetFileInformationByHandleEx(h, FileStorageInfo, &si, sizeof(si))) {
        uint32_t c[2] = { (uint32_t)si.LogicalBytesPerSector, (uint32_t)si.PhysicalBytesPerSectorForPerformance };
        for (int i = 0; i < 2; i++)
            if (c[i] > a && c[i] <= 65536u && !(c[i] & (c[i] - 1))) a = c[i];
    }
    return a;
}

static HANDLE win_open(const char *path, int direct, int par)
{
    DWORD fl = FILE_ATTRIBUTE_NORMAL;
    if (direct) fl |= FILE_FLAG_NO_BUFFERING;
    if (par) fl |= FILE_FLAG_OVERLAPPED;
    return CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, fl, NULL);
}
#endif

sn_dr *sn_dr_open(const char *nq2, const char *book, int direct, int par, int qd)
{
    if (!direct && !par) return NULL;
    sn_dr *d = (sn_dr *)calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->direct = direct ? 1 : 0;
    d->par = par ? 1 : 0;
    d->qd = qd < 1 ? 1 : (qd > SN_DR_QD_MAX ? SN_DR_QD_MAX : qd);
    if (!d->par) d->qd = 1;
    const char *path[2] = { nq2, book };
#ifdef _WIN32
    d->h[0] = d->h[1] = INVALID_HANDLE_VALUE;
    for (int i = 0; i < 2; i++) {
        d->h[i] = win_open(path[i], d->direct, d->par);
        if (d->h[i] == INVALID_HANDLE_VALUE) { sn_dr_close(d); return NULL; }
    }
    d->align = 1;
    if (d->direct) {
        uint32_t a0 = win_sector(d->h[0]), a1 = win_sector(d->h[1]);
        d->align = a0 > a1 ? a0 : a1;
    }
    if (d->par)
        for (int i = 0; i < d->qd; i++) {
            d->ev[i] = CreateEventA(NULL, TRUE, FALSE, NULL);
            if (!d->ev[i]) { sn_dr_close(d); return NULL; }
        }
#else
    d->fd[0] = d->fd[1] = -1;
    for (int i = 0; i < 2; i++) {
        int fl = O_RDONLY;
#ifdef O_DIRECT
        if (d->direct) fl |= O_DIRECT;
#endif
        d->fd[i] = open(path[i], fl);
        if (d->fd[i] < 0 && d->direct && errno == EINVAL) {
            /* filesystem without O_DIRECT (e.g. tmpfs): reopen both buffered */
            d->direct = 0;
            for (int j = 0; j < i; j++) { close(d->fd[j]); d->fd[j] = open(path[j], O_RDONLY); if (d->fd[j] < 0) { sn_dr_close(d); return NULL; } }
            d->fd[i] = open(path[i], O_RDONLY);
        }
        if (d->fd[i] < 0) { sn_dr_close(d); return NULL; }
    }
    if (!d->direct && !d->par) { sn_dr_close(d); return NULL; }   /* nothing left to do differently: keep stdio */
    d->align = d->direct ? SN_DR_ALIGN_DEFAULT : 1;
#endif
    return d;
}

void sn_dr_close(sn_dr *d)
{
    if (!d) return;
#ifdef _WIN32
    for (int i = 0; i < 2; i++) if (d->h[i] && d->h[i] != INVALID_HANDLE_VALUE) CloseHandle(d->h[i]);
    for (int i = 0; i < SN_DR_QD_MAX; i++) if (d->ev[i]) CloseHandle(d->ev[i]);
#else
    for (int i = 0; i < 2; i++) if (d->fd[i] >= 0) close(d->fd[i]);
#endif
    al_free(d->buf);
    free(d);
}

/* One planned chunk. */
typedef struct { int file; uint64_t foff; unsigned char *dst; uint64_t clen, need; } dr_job;

#define DR_SEG_MAX 16
#define DR_BIG_CHUNK (1u << 30)          /* non-parallel: one read per span (ReadFile takes a DWORD) */

#ifdef _WIN32
typedef struct { OVERLAPPED ov; const dr_job *j; int busy; } dr_slot;

static int win_finish(sn_dr *d, dr_slot *s)
{
    DWORD got = 0;
    int ok = 1;
    if (!GetOverlappedResult(d->h[s->j->file], &s->ov, &got, TRUE)) {
        if (GetLastError() != ERROR_HANDLE_EOF) ok = 0;
        got = 0;
    }
    if ((uint64_t)got < s->j->need) ok = 0;
    s->busy = 0;
    return ok;
}

static int run_jobs(sn_dr *d, const dr_job *jb, int nj)
{
    int ok = 1;
    if (!d->par) {
        for (int k = 0; k < nj && ok; k++) {
            OVERLAPPED ov; memset(&ov, 0, sizeof(ov));
            ov.Offset = (DWORD)(jb[k].foff & 0xffffffffu); ov.OffsetHigh = (DWORD)(jb[k].foff >> 32);
            DWORD got = 0;
            if (!ReadFile(d->h[jb[k].file], jb[k].dst, (DWORD)jb[k].clen, &got, &ov)) {
                if (GetLastError() != ERROR_HANDLE_EOF) { ok = 0; break; }
                got = 0;
            }
            if ((uint64_t)got < jb[k].need) ok = 0;
        }
        return ok;
    }
    dr_slot sl[SN_DR_QD_MAX];
    memset(sl, 0, sizeof(sl));
    int next = 0;
    for (int k = 0; k < nj; k++) {
        dr_slot *s = &sl[next];
        if (s->busy && !win_finish(d, s)) ok = 0;
        if (!ok) break;
        memset(&s->ov, 0, sizeof(s->ov));
        s->ov.Offset = (DWORD)(jb[k].foff & 0xffffffffu); s->ov.OffsetHigh = (DWORD)(jb[k].foff >> 32);
        s->ov.hEvent = d->ev[next];
        s->j = &jb[k];
        if (!ReadFile(d->h[jb[k].file], jb[k].dst, (DWORD)jb[k].clen, NULL, &s->ov)) {
            DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) { if (!(e == ERROR_HANDLE_EOF && jb[k].need == 0)) { ok = 0; break; } continue; }
        }
        s->busy = 1;
        next = (next + 1) % d->qd;
    }
    /* drain every read still in flight before the buffers can be touched */
    for (int i = 0; i < d->qd; i++) if (sl[i].busy && !win_finish(d, &sl[i])) ok = 0;
    return ok;
}
#else
static int run_jobs(sn_dr *d, const dr_job *jb, int nj)
{
    for (int k = 0; k < nj; k++) {
        uint64_t got = 0;
        while (got < jb[k].clen) {
            ssize_t r = pread(d->fd[jb[k].file], jb[k].dst + got, (size_t)(jb[k].clen - got), (off_t)(jb[k].foff + got));
            if (r < 0) { if (errno == EINTR) continue; return 0; }
            if (r == 0) break;                    /* EOF */
            got += (uint64_t)r;
            if (d->direct && (got % d->align)) break;   /* short O_DIRECT read: only at EOF */
        }
        if (got < jb[k].need) return 0;
    }
    return 1;
}
#endif

int sn_dr_readv(sn_dr *d, const sn_dr_seg *segs, int n)
{
    if (!d || n < 0) return -1;
    if (n == 0) return 0;
    if (n > DR_SEG_MAX) return sn_dr_readv(d, segs, DR_SEG_MAX) == 0 && sn_dr_readv(d, segs + DR_SEG_MAX, n - DR_SEG_MAX) == 0 ? 0 : -1;
    sn_dr_span sp[DR_SEG_MAX];
    uint64_t chunk = d->par ? SN_DR_CHUNK : DR_BIG_CHUNK, total = 0, nj = 0;
    for (int i = 0; i < n; i++) {
        if (segs[i].len == 0) { memset(&sp[i], 0, sizeof(sp[i])); continue; }
        if ((segs[i].file != 0 && segs[i].file != 1) || !segs[i].dst) return -1;
        if (sn_dr_span_of(segs[i].off, segs[i].len, d->align, &sp[i]) != 0) return -1;
        if (sp[i].alen > UINT64_MAX - total) return -1;
        total += sp[i].alen;
        nj += sn_dr_nchunks(sp[i].alen, chunk);
    }
    if (nj == 0) return 0;
    if (d->direct && total > d->cap) {
        unsigned char *b = (unsigned char *)al_alloc(total, d->align);
        if (!b) return -1;
        al_free(d->buf); d->buf = b; d->cap = total;
    }
    dr_job stackjobs[64], *jb = stackjobs;
    if (nj > 64) { jb = (dr_job *)malloc((size_t)nj * sizeof(dr_job)); if (!jb) return -1; }
    uint64_t pos = 0; int k = 0;
    for (int i = 0; i < n; i++) {
        if (segs[i].len == 0) continue;
        unsigned char *base = d->direct ? d->buf + pos : (unsigned char *)segs[i].dst;   /* align 1: head 0, alen len */
        uint64_t nc = sn_dr_nchunks(sp[i].alen, chunk);
        for (uint64_t c = 0; c < nc; c++, k++) {
            uint64_t st, cl;
            sn_dr_chunk(sp[i].alen, chunk, c, &st, &cl);
            jb[k].file = segs[i].file; jb[k].foff = sp[i].aoff + st; jb[k].dst = base + st;
            jb[k].clen = cl; jb[k].need = sn_dr_need(sp[i].head, segs[i].len, st, cl);
        }
        pos += sp[i].alen;
    }
    int ok = run_jobs(d, jb, k);
    if (ok && d->direct) {
        pos = 0;
        for (int i = 0; i < n; i++) {
            if (segs[i].len == 0) continue;
            memcpy(segs[i].dst, d->buf + pos + sp[i].head, (size_t)segs[i].len);
            pos += sp[i].alen;
        }
    }
    if (jb != stackjobs) free(jb);
    return ok ? 0 : -1;
}
