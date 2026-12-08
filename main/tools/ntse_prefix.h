/* ntse_prefix.h - reuse of a saved conversation, shared by every NTSE engine.
 *
 * When a chat grows, the engine need not read the whole conversation again: it can save what it computed
 * (attention keys and values, and for Nemotron the Mamba states too) and, next run, pick up after the part
 * of the new prompt that the saved one already covers. The Glimmer engine (--kv, NTSEKV3) and Little Nemo
 * (--state, NTSENM1) both use the pieces here, so the file discipline is the same everywhere:
 *
 *   - one checksum (FNV-1a, 64 bit) over everything before the last 8 bytes, which hold it;
 *   - written to FILE.tmp and renamed over FILE, so a crash never leaves a half-written file;
 *   - a file that is damaged, short or from other math or weights is never trusted: the caller prefills in full;
 *   - at least one new position is always left to process, because the next token's logits come from it.
 *
 * How much of a saved prompt may be reused depends on what the state is:
 *   NTSE_PREFIX_TRUNCATE      attention keys and values only. Position i depends on tokens 0..i alone, so
 *                             any common prefix is reusable and the rest is simply dropped (Glimmer).
 *   NTSE_PREFIX_EXACT_PREFIX  a recurrent state (Mamba) is the sum of every token so far and cannot be
 *                             rewound. It is reusable only when the whole saved sequence is a prefix of the
 *                             new prompt; otherwise nothing is reused (Nemotron-H).
 * Reuse is exact in both: the result is bit-identical to processing the whole prompt again.
 *
 * No locks, no allocation, no global state. MIT License, (c) 2026 Jaydee Wetwork / Wet Wafer Works.
 * Direction by JD; written by Cortana. */
#ifndef NTSE_PREFIX_H
#define NTSE_PREFIX_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#include <fcntl.h>
#endif

/* 64-bit file positions (a state file can pass 2 GiB; long is 32 bits on Windows) */
#ifdef _WIN32
#define NTSE_FSEEK _fseeki64
#define NTSE_FTELL _ftelli64
#else
#define NTSE_FSEEK fseeko
#define NTSE_FTELL ftello
#endif

#define NTSE_FNV_SEED 1469598103934665603ull
static inline uint64_t ntse_fnv64(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

/* ---- how much of a saved prompt can be reused ---- */
#define NTSE_PREFIX_TRUNCATE      0
#define NTSE_PREFIX_EXACT_PREFIX  1
static inline int ntse_prefix_match(const int32_t *saved, int n_saved, const int32_t *wanted, int n_wanted, int mode) {
    if (n_saved < 1 || n_wanted < 2) return 0;      /* nothing saved, or no position left to process */
    int k = 0;
    while (k < n_saved && k < n_wanted && saved[k] == wanted[k]) k++;
    if (mode == NTSE_PREFIX_EXACT_PREFIX) return (k == n_saved && k <= n_wanted - 1) ? k : 0;
    return k > n_wanted - 1 ? n_wanted - 1 : k;
}

/* ---- writing: hash as you write, replace the file at the end ---- */
typedef struct { FILE *f; uint64_t h; int ok; char path[1100], tmp[1110]; } ntse_state_writer;
static inline int ntse_state_begin(ntse_state_writer *w, const char *path) {
    memset(w, 0, sizeof *w);
    if (snprintf(w->path, sizeof w->path, "%s", path) >= (int)sizeof w->path ||
        snprintf(w->tmp, sizeof w->tmp, "%s.tmp", path) >= (int)sizeof w->tmp) return -1;   /* a cut-off path would write somewhere else */
    w->f = fopen(w->tmp, "wb");
    w->h = NTSE_FNV_SEED; w->ok = w->f != NULL;
    return w->f ? 0 : -1;
}
static inline void ntse_state_put(ntse_state_writer *w, const void *p, size_t n) {
    if (!w->f) return;
    if (n && fwrite(p, 1, n, w->f) != n) w->ok = 0;
    w->h = ntse_fnv64(w->h, p, n);
}
/* Writes the checksum, closes, and replaces the file. 0 on success; -1 leaves the old file as it was. */
static inline int ntse_state_finish(ntse_state_writer *w) {
    if (!w->f) return -1;
    if (fwrite(&w->h, 8, 1, w->f) != 1) w->ok = 0;
    if (fflush(w->f)) w->ok = 0;
#ifdef _WIN32
    if (w->ok && _commit(_fileno(w->f)) != 0) w->ok = 0;   /* data on disk before the name moves, so a power cut cannot leave a renamed empty file */
#else
    if (w->ok && fsync(fileno(w->f)) != 0) w->ok = 0;
#endif
    if (fclose(w->f)) w->ok = 0;
    w->f = NULL;
    if (!w->ok) { remove(w->tmp); return -1; }
#ifdef _WIN32
    if (!MoveFileExA(w->tmp, w->path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { remove(w->tmp); return -1; }
#else
    if (rename(w->tmp, w->path)) { remove(w->tmp); return -1; }
    {   /* make the rename itself durable: sync the folder that holds FILE */
        char dir[4096]; const char *sl = strrchr(w->path, '/');
        if (!sl) snprintf(dir, sizeof dir, ".");
        else if (sl == w->path) snprintf(dir, sizeof dir, "/");
        else snprintf(dir, sizeof dir, "%.*s", (int)(sl - w->path), w->path);
        int dfd = open(dir, O_RDONLY);
        if (dfd >= 0) { fsync(dfd); close(dfd); }
    }
#endif
    return 0;
}

/* ---- reading: stream the file, hash as you go, check the end ---- */
typedef struct { FILE *f; uint64_t h; int ok; long long size, left; } ntse_state_reader;
static inline int ntse_state_open(ntse_state_reader *r, const char *path) {
    memset(r, 0, sizeof *r);
    r->f = fopen(path, "rb"); if (!r->f) return -1;
    if (NTSE_FSEEK(r->f, 0, SEEK_END) || (r->size = (long long)NTSE_FTELL(r->f)) < 8 || NTSE_FSEEK(r->f, 0, SEEK_SET)) { fclose(r->f); r->f = NULL; return -1; }
    r->left = r->size - 8; r->h = NTSE_FNV_SEED; r->ok = 1;
    return 0;
}
/* Reads n bytes of payload (never into the checksum). After any failure ok stays 0 and nothing more is read. */
static inline int ntse_state_get(ntse_state_reader *r, void *p, size_t n) {
    if (!r->f || !r->ok || (long long)n > r->left || (n && fread(p, 1, n, r->f) != n)) { r->ok = 0; return -1; }
    r->h = ntse_fnv64(r->h, p, n); r->left -= (long long)n;
    return 0;
}
/* 1 if every payload byte was read and the checksum matches, else 0. Always closes the file. */
static inline int ntse_state_end(ntse_state_reader *r) {
    uint64_t want = 0; int good = 0;
    if (r->f && r->ok && r->left == 0 && fread(&want, 8, 1, r->f) == 1 && want == r->h) good = 1;
    if (r->f) fclose(r->f);
    r->f = NULL; r->ok = 0;
    return good;
}
#endif