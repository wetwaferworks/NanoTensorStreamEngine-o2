/* sn_pack.c - see sn_pack.h. Pure C99, no locks. */
#include "sn_pack.h"
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <windows.h>
#endif

#include <limits.h>
#include <stdlib.h>
#include <string.h>

static int seek64(FILE *f, uint64_t off)
{
#ifdef _WIN32
    return _fseeki64(f, (long long)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

float sn_f16_lut[65536];
static int lut_ready = 0;
static float f16_slow(uint16_t h);

float sn_f16_to_f32(uint16_t h)
{
    return lut_ready ? sn_f16_lut[h] : f16_slow(h);
}

static float f16_slow(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint64_t name_hash(const char *s)
{
    uint64_t h = 14695981039346656037ull;
    for (; *s; s++) { h ^= (uint8_t)*s; h *= 1099511628211ull; }
    return h;
}

static int rd32(FILE *f, uint32_t *v) { return fread(v, 4, 1, f) == 1 ? 0 : -1; }
static int rd64(FILE *f, uint64_t *v) { return fread(v, 8, 1, f) == 1 ? 0 : -1; }

void sn_pack_close(sn_pack *p)
{
    if (!p) return;
    for (int i = 0; i < p->n; i++) free(p->t[i].name);
    if (p->pin) for (int i = 0; i < p->n; i++) { sn_pin *q = &p->pin[i]; free(q->idx); free(q->mn); free(q->sc); free(q->book); free(q->raw); }
    free(p->pin);
    free(p->t); free(p->ht); free(p->prefix);
    memset(p, 0, sizeof(*p));
}

const sn_tensor *sn_pack_find(const sn_pack *p, const char *name)
{
    if (!p->ht_cap) return NULL;
    uint64_t h = name_hash(name) % (uint64_t)p->ht_cap;
    for (int probe = 0; probe < p->ht_cap; probe++) {
        int i = p->ht[h];
        if (i < 0) return NULL;
        if (strcmp(p->t[i].name, name) == 0) return &p->t[i];
        h = (h + 1) % (uint64_t)p->ht_cap;
    }
    return NULL;
}

/* Sidecar: one line per tensor, "name<TAB>dtype<TAB>shape<TAB>count".
 * Header line starts with "name". Returns the count for a name via a
 * simple linear merge: the sidecar is sorted like the manifest is not,
 * so build a temporary table. */
typedef struct { char *name; uint64_t count; uint32_t cols; } shape_ent;

static void free_shapes(shape_ent *e, int n)
{
    if (!e) return;
    for (int i = 0; i < n; i++) free(e[i].name);
    free(e);
}

static int load_shapes(const char *path, shape_ent **out, int *nout)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "sn_pack: cannot open %s\n", path); return -1; }
    int cap = 1024, n = 0;
    shape_ent *e = (shape_ent *)malloc(sizeof(shape_ent) * (size_t)cap);
    if (!e) { fclose(f); return -1; }
    char line[2048];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "name\t", 5) == 0) continue;
        char *t1 = strchr(line, '\t'); if (!t1) continue;
        char *t2 = strchr(t1 + 1, '\t'); if (!t2) continue;
        char *t3 = strchr(t2 + 1, '\t'); if (!t3) continue;
        *t1 = 0;
        if (n == cap) {
            if (cap > INT_MAX / 2) { free_shapes(e, n); fclose(f); return -1; }
            cap *= 2;
            shape_ent *ne = (shape_ent *)realloc(e, sizeof(shape_ent) * (size_t)cap);
            if (!ne) { free_shapes(e, n); fclose(f); return -1; }
            e = ne;
        }
        e[n].name = (char *)malloc(strlen(line) + 1);
        if (!e[n].name) { free_shapes(e, n); fclose(f); return -1; }
        memcpy(e[n].name, line, strlen(line) + 1);
        e[n].count = strtoull(t3 + 1, NULL, 10);
        {   /* last dimension of "AxBxC" */
            char *sh = t2 + 1; char *lx = strrchr(sh, 'x');
            e[n].cols = (uint32_t)strtoul(lx && lx < t3 ? lx + 1 : sh, NULL, 10);
        }
        n++;
    }
    fclose(f);
    *out = e; *nout = n;
    return 0;
}

static int file_size64(const char *path, uint64_t *out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long long sz = _ftelli64(f);
#else
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    off_t sz = ftello(f);
#endif
    fclose(f);
    if (sz < 0) return -1;
    *out = (uint64_t)sz;
    return 0;
}

static int u64_mul(uint64_t a, uint64_t b, uint64_t *out)
{
    if (b && a > UINT64_MAX / b) return -1;
    *out = a * b;
    return 0;
}

static int u64_add(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a > UINT64_MAX - b) return -1;
    *out = a + b;
    return 0;
}

int sn_pack_lane_ok(const sn_pack *p)
{
    return p && p->block == 256 && p->entries == 256;
}

int sn_pack_open(sn_pack *p, const char *prefix, const char *shapes_tsv)
{
    memset(p, 0, sizeof(*p));
    if (!lut_ready) {
        for (uint32_t i = 0; i < 65536; i++) sn_f16_lut[i] = f16_slow((uint16_t)i);
        lut_ready = 1;
    }
    char path[1100];
    p->prefix = (char *)malloc(strlen(prefix) + 1);
    if (!p->prefix) return -1;
    memcpy(p->prefix, prefix, strlen(prefix) + 1);

    snprintf(path, sizeof(path), "%s.nq2", prefix);
    FILE *fs = fopen(path, "rb");
    if (!fs) { fprintf(stderr, "sn_pack: cannot open %s\n", path); sn_pack_close(p); return -1; }
    char magic[4];
    uint32_t version, nseg, flags;
    uint64_t tot_weights, gen;
    if (fread(magic, 1, 4, fs) != 4 || memcmp(magic, "NQ2\0", 4) != 0
        || rd32(fs, &version) || version != 3
        || rd32(fs, &p->block) || rd32(fs, &p->entries)
        || rd64(fs, &tot_weights) || rd64(fs, &p->tot_blocks)
        || rd32(fs, &nseg)) {
        fprintf(stderr, "sn_pack: %s is not an NQ2 v3 stream\n", path);
        fclose(fs); sn_pack_close(p); return -1;
    }
    /* nseg is checked against the manifest below; cap it here so a hostile
       header cannot ask for an absurd allocation first. */
    if (nseg > (1u << 24)) {
        fprintf(stderr, "sn_pack: %s claims %u tensors\n", path, nseg);
        fclose(fs); sn_pack_close(p); return -1;
    }
    uint64_t *nb = (uint64_t *)malloc(sizeof(uint64_t) * (nseg ? nseg : 1));
    if (!nb) { fclose(fs); sn_pack_close(p); return -1; }
    if (fread(nb, 8, nseg, fs) != nseg || rd64(fs, &gen) || rd32(fs, &flags)) {
        fprintf(stderr, "sn_pack: truncated stream header\n");
        free(nb); fclose(fs); sn_pack_close(p); return -1;
    }
    p->gen = gen;
    p->pq_d = 0;
    if (flags & ~7u) {
        fprintf(stderr, "sn_pack: unknown stream flag bits 0x%x\n", flags);
        free(nb); fclose(fs); sn_pack_close(p); return -1;
    }
    if (flags & 1u) { if (rd32(fs, &p->pq_d)) { free(nb); fclose(fs); sn_pack_close(p); return -1; } }
    if (flags & 2u) { fprintf(stderr, "sn_pack: per-tensor block sizes (--budgets) are not supported by SuperNemo\n"); free(nb); fclose(fs); sn_pack_close(p); return -1; }
    uint32_t n_raw = 0;
    uint32_t *raw_ix = NULL;
    if (flags & 4u) {
        if (rd32(fs, &n_raw)) { free(nb); fclose(fs); sn_pack_close(p); return -1; }
        /* every raw index names one tensor, so there can be at most nseg */
        if (n_raw > nseg) {
            fprintf(stderr, "sn_pack: raw tensor count %u exceeds the tensor count %u\n", n_raw, nseg);
            free(nb); fclose(fs); sn_pack_close(p); return -1;
        }
        raw_ix = (uint32_t *)malloc(sizeof(uint32_t) * (n_raw ? n_raw : 1));
        if (!raw_ix) { free(nb); fclose(fs); sn_pack_close(p); return -1; }
        if (fread(raw_ix, 4, n_raw, fs) != n_raw) {
            fprintf(stderr, "sn_pack: truncated raw tensor index\n");
            free(nb); free(raw_ix); fclose(fs); sn_pack_close(p); return -1;
        }
    }
    p->body_off = (uint64_t)
#ifdef _WIN32
        _ftelli64(fs);
#else
        ftello(fs);
#endif
    fclose(fs);
    if (p->block == 0 || p->block > (1u << 20)) {
        fprintf(stderr, "sn_pack: block size %u is not supported\n", p->block);
        free(nb); free(raw_ix); sn_pack_close(p); return -1;
    }
    if (p->entries != 256) {
        fprintf(stderr, "sn_pack: codebook has %u entries; SuperNemo needs 256\n", p->entries);
        free(nb); free(raw_ix); sn_pack_close(p); return -1;
    }
    if ((flags & 1u) && (p->pq_d == 0 || p->block % p->pq_d != 0)) {
        fprintf(stderr, "sn_pack: residual width %u does not divide the block size %u\n", p->pq_d, p->block);
        free(nb); free(raw_ix); sn_pack_close(p); return -1;
    }
    p->nsub = p->pq_d ? p->block / p->pq_d : 1;
    p->book_floats = (uint64_t)p->entries * p->block;

    /* book header: NQ2B version block entries nbooks gen [d] */
    snprintf(path, sizeof(path), "%s.nq2book", prefix);
    FILE *fb = fopen(path, "rb");
    if (!fb) { fprintf(stderr, "sn_pack: cannot open %s\n", path); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    uint32_t bver, bblk, bent, nbooks, bd = 0; uint64_t bgen;
    if (fread(magic, 1, 4, fb) != 4 || memcmp(magic, "NQ2B", 4) != 0
        || rd32(fb, &bver) || rd32(fb, &bblk) || rd32(fb, &bent)
        || rd32(fb, &nbooks) || rd64(fb, &bgen)
        || ((flags & 1u) && rd32(fb, &bd))) {
        fprintf(stderr, "sn_pack: bad book header in %s\n", path);
        fclose(fb); free(nb); free(raw_ix); sn_pack_close(p); return -1;
    }
    fclose(fb);
    if (bver != 3) {
        fprintf(stderr, "sn_pack: book version %u is not supported (want 3)\n", bver);
        free(nb); free(raw_ix); sn_pack_close(p); return -1;
    }
    if (bgen != gen || bblk != p->block || bent != p->entries || bd != p->pq_d) {
        fprintf(stderr, "sn_pack: stream (generation %016llx) and book (%016llx) do not belong together\n",
                (unsigned long long)gen, (unsigned long long)bgen);
        free(nb); free(raw_ix); sn_pack_close(p); return -1;
    }
    uint64_t book_hdr = 28 + ((flags & 1u) ? 4 : 0);

    /* manifest */
    snprintf(path, sizeof(path), "%s.nq2manifest", prefix);
    FILE *mf = fopen(path, "r");
    if (!mf) { fprintf(stderr, "sn_pack: cannot open %s\n", path); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    char line[2048];
    if (!fgets(line, sizeof(line), mf) || strncmp(line, "NQ2MANIFEST", 11) != 0) { fclose(mf); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    unsigned long long mgen = 0; int mn = 0;
    if (!fgets(line, sizeof(line), mf) || sscanf(line, "generation %llx", &mgen) != 1 || mgen != gen) {
        fprintf(stderr, "sn_pack: manifest generation does not match the stream\n"); fclose(mf); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    if (!fgets(line, sizeof(line), mf) || sscanf(line, "tensors %d", &mn) != 1 || (uint32_t)mn != nseg) {
        fprintf(stderr, "sn_pack: manifest tensor count differs from the stream\n"); fclose(mf); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    p->t = (sn_tensor *)calloc((size_t)mn, sizeof(sn_tensor));
    if (!p->t) { fclose(mf); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    p->n = mn;
    shape_ent *se = NULL; int nse = 0;
    if (load_shapes(shapes_tsv, &se, &nse) != 0) { fclose(mf); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    int se_cap = 1; while (se_cap < nse * 2) se_cap <<= 1;
    int *seh = (int *)malloc(sizeof(int) * (size_t)se_cap);
    if (!seh) { free_shapes(se, nse); fclose(mf); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    for (int i = 0; i < se_cap; i++) seh[i] = -1;
    for (int i = 0; i < nse; i++) {
        uint64_t h = name_hash(se[i].name) & (uint64_t)(se_cap - 1);
        while (seh[h] >= 0) h = (h + 1) & (uint64_t)(se_cap - 1);
        seh[h] = i;
    }
    uint64_t book_i = 0, raw_acc = 0, blk_acc = 0;
    int bad = 0;
    for (int i = 0; i < mn && !bad; i++) {
        char nm[1024], kind[16]; unsigned long long b0, nbl, d1, d2; unsigned bk;
        if (!fgets(line, sizeof(line), mf)
            || sscanf(line, "tensor %1023s %llu %llu %u %llx %llx %15s", nm, &b0, &nbl, &bk, &d1, &d2, kind) != 7) {
            fprintf(stderr, "sn_pack: bad manifest line %d\n", i); bad = 1; break; }
        sn_tensor *t = &p->t[i];
        t->name = (char *)malloc(strlen(nm) + 1);
        if (!t->name) { bad = 1; break; }
        memcpy(t->name, nm, strlen(nm) + 1);
        t->raw = strcmp(kind, "raw") == 0;
        if (strcmp(kind, "raw") != 0 && strcmp(kind, "packed") != 0) {
            fprintf(stderr, "sn_pack: %s has unknown kind %s\n", nm, kind); bad = 1; break; }
        if (bk != p->block) {
            fprintf(stderr, "sn_pack: block size of %s disagrees with the stream\n", nm); bad = 1; break; }
        t->block0 = b0; t->nblocks = nbl;
        if (b0 != blk_acc || nbl != nb[i]) { fprintf(stderr, "sn_pack: manifest block range of %s disagrees with the stream\n", nm); bad = 1; break; }
        if (nbl > UINT64_MAX - blk_acc) { fprintf(stderr, "sn_pack: block count of %s overflows\n", nm); bad = 1; break; }
        blk_acc += nbl;
        /* count from the sidecar */
        uint64_t h = name_hash(nm) & (uint64_t)(se_cap - 1);
        int found = -1;
        while (seh[h] >= 0) { if (strcmp(se[seh[h]].name, nm) == 0) { found = seh[h]; break; } h = (h + 1) & (uint64_t)(se_cap - 1); }
        if (found < 0 && t->raw) { fprintf(stderr, "sn_pack: %s is raw but missing from the shapes sidecar\n", nm); bad = 1; break; }
        t->count = found >= 0 ? se[found].count : nbl * p->block;
        if (!t->raw) {
            if (p->block != 0 && nbl > UINT64_MAX / p->block) { fprintf(stderr, "sn_pack: %s block span overflows\n", nm); bad = 1; break; }
            if (t->count > nbl * (uint64_t)p->block) {
                fprintf(stderr, "sn_pack: %s element count %llu exceeds %llu blocks of %u\n",
                        nm, (unsigned long long)t->count, nbl, p->block);
                bad = 1; break;
            }
        }
        t->cols = found >= 0 ? se[found].cols : 0;
        if (!t->raw) { t->book_off = book_hdr + book_i * p->book_floats * 4; book_i++; }
        else { t->raw_off = 0; /* set below */ }
    }
    if (!bad) {
        int saw_end = 0;
        while (fgets(line, sizeof(line), mf)) {
            size_t n = strlen(line);
            while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
            if (!line[0]) continue;
            if (strcmp(line, "end") == 0) { saw_end = 1; break; }
            /* optional gate lines (and any other trailer) may precede end */
        }
        if (!saw_end) {
            fprintf(stderr, "sn_pack: manifest is missing its trailing end line\n");
            bad = 1;
        }
    }
    fclose(mf);
    free_shapes(se, nse); free(seh);
    if (!bad && blk_acc != p->tot_blocks) {
        fprintf(stderr, "sn_pack: manifest covers %llu blocks, stream header says %llu\n",
                (unsigned long long)blk_acc, (unsigned long long)p->tot_blocks);
        bad = 1;
    }
    if (bad) { free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    if (book_i != nbooks) { fprintf(stderr, "sn_pack: book count %llu differs from the book header %u\n", (unsigned long long)book_i, nbooks); free(nb); free(raw_ix); sn_pack_close(p); return -1; }
    /* The raw index list must name exactly the manifest's raw tensors, each
       once, in increasing order (the order nq2-quantize writes). Anything
       else would index past p->t or give two tensors one region. */
    {
        uint32_t raw_in_manifest = 0;
        for (int i = 0; i < p->n; i++) raw_in_manifest += p->t[i].raw ? 1u : 0u;
        const char *why = NULL;
        uint32_t k = 0;
        if (raw_in_manifest != n_raw) why = "raw tensor count differs from the manifest";
        for (; !why && k < n_raw; k++) {
            if (raw_ix[k] >= (uint32_t)p->n) why = "raw tensor index is out of range";
            else if (k && raw_ix[k] <= raw_ix[k - 1]) why = "raw tensor index is repeated or out of order";
            else if (!p->t[raw_ix[k]].raw) why = "raw tensor index names a packed tensor";
        }
        if (why) {
            fprintf(stderr, "sn_pack: %s (entry %u of %u)\n", why, k ? k - 1 : 0, n_raw);
            free(nb); free(raw_ix); sn_pack_close(p); return -1;
        }
    }
    /* raw offsets follow the raw index list order; every product and
       sum is checked so a hostile tot_blocks cannot wrap the offset. */
    uint64_t packed_bytes = 0, raw_base = 0, stream_need = 0, book_need = 0, have_st = 0, have_bk = 0;
    if (u64_mul(p->tot_blocks, (uint64_t)p->nsub + 4, &packed_bytes)
        || u64_add(p->body_off, packed_bytes, &raw_base)) {
        fprintf(stderr, "sn_pack: packed stream layout overflows a 64-bit offset\n");
        free(nb); free(raw_ix); sn_pack_close(p); return -1;
    }
    for (uint32_t k = 0; k < n_raw; k++) {
        sn_tensor *t = &p->t[raw_ix[k]];
        uint64_t raw_bytes = 0, off = 0;
        if (u64_mul(raw_acc, 2, &raw_bytes) || u64_add(raw_base, raw_bytes, &off)
            || u64_add(raw_acc, t->count, &raw_acc)) {
            fprintf(stderr, "sn_pack: raw offset of %s overflows a 64-bit offset\n", t->name);
            free(nb); free(raw_ix); sn_pack_close(p); return -1;
        }
        t->raw_off = off;
    }
    {
        uint64_t raw_bytes = 0, book_body = 0;
        char spath[1100], bpath[1100];
        if (u64_mul(raw_acc, 2, &raw_bytes) || u64_add(raw_base, raw_bytes, &stream_need)
            || u64_mul(p->book_floats, 4, &book_body)
            || u64_mul((uint64_t)nbooks, book_body, &book_need)
            || u64_add(book_hdr, book_need, &book_need)) {
            fprintf(stderr, "sn_pack: stream or book size overflows a 64-bit offset\n");
            free(nb); free(raw_ix); sn_pack_close(p); return -1;
        }
        snprintf(spath, sizeof spath, "%s.nq2", p->prefix);
        snprintf(bpath, sizeof bpath, "%s.nq2book", p->prefix);
        if (file_size64(spath, &have_st) || file_size64(bpath, &have_bk)
            || have_st < stream_need || have_bk < book_need) {
            fprintf(stderr, "sn_pack: stream or book is shorter than the header claims (stream %llu need %llu, book %llu need %llu)\n",
                    (unsigned long long)have_st, (unsigned long long)stream_need,
                    (unsigned long long)have_bk, (unsigned long long)book_need);
            free(nb); free(raw_ix); sn_pack_close(p); return -1;
        }
    }
    free(nb); free(raw_ix);

    p->ht_cap = 1; while (p->ht_cap < p->n * 2) p->ht_cap <<= 1;
    p->ht = (int *)malloc(sizeof(int) * (size_t)p->ht_cap);
    if (!p->ht) { sn_pack_close(p); return -1; }
    for (int i = 0; i < p->ht_cap; i++) p->ht[i] = -1;
    for (int i = 0; i < p->n; i++) {
        uint64_t h = name_hash(p->t[i].name) % (uint64_t)p->ht_cap;
        while (p->ht[h] >= 0) h = (h + 1) % (uint64_t)p->ht_cap;
        p->ht[h] = i;
    }
    return 0;
}

static int sn_rd_flag_on(const char *name)
{
    const char *e = getenv(name);
    return (e && e[0] == '1' && e[1] == '\0');
}

/* SN_XS_BIGREAD=1 (default off): open pack files for large sequential reads.
 * On Windows, FILE_FLAG_SEQUENTIAL_SCAN; on every platform, a 2 MiB stdio buffer
 * so idx/mn/sc/book freads are a few OS reads instead of 4 KiB CRT chunks. */
#define SN_RD_BIGBUF (2u * 1024u * 1024u)

static FILE *sn_rd_fopen(const char *path)
{
#ifdef _WIN32
    if (sn_rd_flag_on("SN_XS_BIGREAD") || sn_rd_flag_on("SN_XS_SEQSCAN")) {   /* SN_XS_SEQSCAN=1: this open only, no big buffer */
        HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
            NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
        if (h == INVALID_HANDLE_VALUE) return NULL;
        int fd = _open_osfhandle((intptr_t)h, _O_RDONLY);
        if (fd == -1) { CloseHandle(h); return NULL; }
        FILE *f = _fdopen(fd, "rb");
        if (!f) { _close(fd); return NULL; }
        return f;
    }
#endif
    return fopen(path, "rb");
}

static void sn_rd_set_bigbuf(FILE *f, void **slot)
{
    if (!f || !slot || !sn_rd_flag_on("SN_XS_BIGREAD")) return;
    void *b = malloc(SN_RD_BIGBUF);
    if (!b) return;
    if (setvbuf(f, (char *)b, _IOFBF, SN_RD_BIGBUF) != 0) { free(b); return; }
    *slot = b;
}

int sn_rd_open(const sn_pack *p, sn_rd *r)
{
    char path[1100], bpath[1100];
    r->fs = r->fb = NULL;
    r->fs_buf = r->fb_buf = NULL;
    r->dr = NULL;
    r->n_disk = r->n_pin = r->n_ops = 0;
    snprintf(path, sizeof(path), "%s.nq2", p->prefix);
    r->fs = sn_rd_fopen(path);
    snprintf(bpath, sizeof(bpath), "%s.nq2book", p->prefix);
    r->fb = sn_rd_fopen(bpath);
    if (!r->fs || !r->fb) { sn_rd_close(r); return -1; }
    sn_rd_set_bigbuf(r->fs, &r->fs_buf);
    sn_rd_set_bigbuf(r->fb, &r->fb_buf);
    /* SN_XS_DIRECT=1 (default off): unbuffered, sector-aligned, overlapped 2 MiB reads at queue depth
     * SN_XS_DIRECT_QD (default 8) for the pack reads below (see sn_dread.h). NULL when off: stdio path unchanged. */
    if (sn_dr_flag("SN_XS_DIRECT")) r->dr = sn_dr_open(path, bpath, 1, 1, sn_dr_env_qd());
    return 0;
}

void sn_rd_close(sn_rd *r)
{
    if (r->fs) fclose(r->fs);
    if (r->fb) fclose(r->fb);
    r->fs = r->fb = NULL;
    free(r->fs_buf); free(r->fb_buf);
    r->fs_buf = r->fb_buf = NULL;
    sn_dr_close(r->dr);
    r->dr = NULL;
}

int sn_rd_pq_read(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t g0, uint64_t nb,
                  uint8_t *idx, uint16_t *mn, uint16_t *sc, float *book)
{
    if (!r->dr) return -1;
    sn_dr_seg s[4];
    int n = 0;
    s[n].file = 0; s[n].off = p->body_off + g0 * p->nsub;                         s[n].dst = idx; s[n].len = nb * p->nsub; n++;
    s[n].file = 0; s[n].off = p->body_off + p->tot_blocks * p->nsub + g0 * 2;     s[n].dst = mn;  s[n].len = nb * 2; n++;
    s[n].file = 0; s[n].off = p->body_off + p->tot_blocks * (p->nsub + 2ull) + g0 * 2; s[n].dst = sc; s[n].len = nb * 2; n++;
    if (book) { s[n].file = 1; s[n].off = t->book_off; s[n].dst = book; s[n].len = p->book_floats * 4; n++; }
    if (sn_dr_readv(r->dr, s, n) != 0) return -1;
    r->n_disk += nb * (p->nsub + 4ull) + (book ? p->book_floats * 4 : 0);
    return 0;
}

/* nb blocks from global block g0 of tensor t (idx, mn, sc; book too if not NULL): pinned RAM, else the unbuffered
 * reader, else the original seek+fread sequence. Counts the bytes on r. 0 / -1. */
int sn_pq_read_blocks(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t g0, uint64_t nb,
                      uint8_t *idx, uint16_t *mn, uint16_t *sc, float *book)
{
    if (p->pin && sn_pin_pq(p, r, t, g0, nb, idx, mn, sc, book)) return 0;
    r->n_ops++;
    if (r->dr) return sn_rd_pq_read(p, r, t, g0, nb, idx, mn, sc, book);
    const uint64_t nsub = p->nsub;
    if (seek64(r->fs, p->body_off + g0 * nsub) != 0 || fread(idx, nsub, nb, r->fs) != nb) return -1;
    if (seek64(r->fs, p->body_off + p->tot_blocks * nsub + g0 * 2) != 0 || fread(mn, 2, nb, r->fs) != nb) return -1;
    if (seek64(r->fs, p->body_off + p->tot_blocks * (nsub + 2ull) + g0 * 2) != 0 || fread(sc, 2, nb, r->fs) != nb) return -1;
    if (book && (seek64(r->fb, t->book_off) != 0 || fread(book, 4, p->book_floats, r->fb) != p->book_floats)) return -1;
    r->n_disk += nb * (nsub + 4ull) + (book ? p->book_floats * 4 : 0);
    return 0;
}

/* first+n must not wrap: reject first > count or n > count-first. */
static int span_ok(uint64_t first, uint64_t n, uint64_t count)
{
    return first <= count && n <= count - first;
}

/* raw fp16 words [first, first+n) of t: pinned RAM, else unbuffered, else seek+fread. 0 / -1. */
static int raw_read(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t first, uint64_t n, uint16_t *out)
{
    if (p->pin && sn_pin_raw(p, r, t, first, n, out)) return 0;
    r->n_ops++;
    if (r->dr) { sn_dr_seg s = { 0, t->raw_off + first * 2, out, n * 2 }; if (sn_dr_readv(r->dr, &s, 1) != 0) return -1; }
    else if (seek64(r->fs, t->raw_off + first * 2) != 0 || fread(out, 2, n, r->fs) != n) return -1;
    r->n_disk += n * 2;
    return 0;
}

/* ---- SN_XS_PIN: tensors held in RAM ---- */
const sn_pin *sn_pin_of(const sn_pack *p, const sn_tensor *t)
{
    if (!p->pin || !t || t < p->t || t >= p->t + p->n) return NULL;
    const sn_pin *q = &p->pin[t - p->t];
    return (q->idx || q->raw) ? q : NULL;
}

int sn_pin_pq(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t g0, uint64_t nb,
              uint8_t *idx, uint16_t *mn, uint16_t *sc, float *book)
{
    const sn_pin *q = sn_pin_of(p, t);
    if (!q || !q->idx || g0 < t->block0 || g0 + nb > t->block0 + t->nblocks) return 0;
    uint64_t b = g0 - t->block0;
    memcpy(idx, q->idx + b * p->nsub, (size_t)(nb * p->nsub));
    memcpy(mn, q->mn + b, (size_t)nb * 2);
    memcpy(sc, q->sc + b, (size_t)nb * 2);
    if (book) memcpy(book, q->book, (size_t)p->book_floats * 4);
    r->n_pin += nb * (p->nsub + 4ull) + (book ? p->book_floats * 4 : 0);
    return 1;
}

int sn_pin_raw(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t first, uint64_t n, uint16_t *out)
{
    const sn_pin *q = sn_pin_of(p, t);
    if (!q || !q->raw || !span_ok(first, n, t->count)) return 0;
    memcpy(out, q->raw + first, (size_t)n * 2);
    r->n_pin += n * 2;
    return 1;
}

uint64_t sn_pack_pin_size(const sn_pack *p, const sn_tensor *t)
{
    if (!t || t < p->t || t >= p->t + p->n || sn_pin_of(p, t)) return 0;
    if (t->raw) return t->count * 2;
    return t->nblocks * (p->nsub + 4ull) + p->book_floats * 4;
}

uint64_t sn_avail_phys(void)
{
#ifdef _WIN32
    MEMORYSTATUSEX ms; ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t)ms.ullAvailPhys : 0;
#else
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256]; unsigned long long kb = 0; int got = 0;
    if (!f) return 0;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { got = 1; break; }
    fclose(f);
    return got ? (uint64_t)kb * 1024 : 0;
#endif
}

int sn_pack_pin(sn_pack *p, sn_rd *r, const sn_tensor *t)
{
    if (!t || t < p->t || t >= p->t + p->n) return -1;
    if (sn_pin_of(p, t)) return 0;
    if (!p->pin) { p->pin = (sn_pin *)calloc((size_t)p->n, sizeof(sn_pin)); if (!p->pin) return -1; }
    sn_pin q; memset(&q, 0, sizeof q);
    int ok;
    uint64_t bytes;
    if (t->raw) {
        bytes = t->count * 2;
        q.raw = (uint16_t *)malloc((size_t)bytes ? (size_t)bytes : 1);
        ok = q.raw && sn_raw_read16(p, r, t, 0, t->count, q.raw) == 0;
    } else {
        uint64_t nb = t->nblocks;
        bytes = nb * (p->nsub + 4ull) + p->book_floats * 4;
        q.idx = (uint8_t *)malloc((size_t)(nb * p->nsub) + 1);
        q.mn = (uint16_t *)malloc((size_t)nb * 2 + 2); q.sc = (uint16_t *)malloc((size_t)nb * 2 + 2);
        q.book = (float *)malloc((size_t)p->book_floats * 4);
        ok = q.idx && q.mn && q.sc && q.book;
        /* in slabs, through the normal read path (not yet pinned, so this reads the disk) */
        for (uint64_t b = 0; ok && b < nb; ) {
            uint64_t c = nb - b < 65536 ? nb - b : 65536;
            ok = sn_pq_read_blocks(p, r, t, t->block0 + b, c, q.idx + b * p->nsub, q.mn + b, q.sc + b, NULL) == 0;
            b += c;
        }
        if (ok) ok = sn_load_book(p, r, t, q.book) == 0;
    }
    if (!ok) { free(q.idx); free(q.mn); free(q.sc); free(q.book); free(q.raw); return -1; }
    p->pin[t - p->t] = q;
    p->pin_bytes += bytes;
    return 0;
}

int sn_expand(const sn_pack *p, sn_rd *r, const sn_tensor *t,
              uint64_t first, uint64_t n, float *out)
{
    if (!span_ok(first, n, t->count)) return -1;
    if (n == 0) return 0;
    if (t->raw) {
        uint16_t *tmp = (uint16_t *)malloc(n * 2);
        if (!tmp) return -1;
        if (raw_read(p, r, t, first, n, tmp) != 0) { free(tmp); return -1; }
        for (uint64_t i = 0; i < n; i++) out[i] = sn_f16_to_f32(tmp[i]);
        free(tmp);
        return 0;
    }
    uint32_t B = p->block, nsub = p->nsub, d = p->pq_d ? p->pq_d : B, E = p->entries;
    uint64_t b_lo = first / B, b_hi = (first + n + B - 1) / B;   /* covering blocks */
    uint64_t nbk = b_hi - b_lo;
    if (b_hi > t->nblocks) return -1;
    uint64_t g0 = t->block0 + b_lo;
    uint8_t *idx = (uint8_t *)malloc(nbk * nsub);
    uint16_t *mn = (uint16_t *)malloc(nbk * 2), *sc = (uint16_t *)malloc(nbk * 2);
    float *book = (float *)malloc(p->book_floats * 4);
    float *blk = (float *)malloc((size_t)B * 4);
    if (!idx || !mn || !sc || !book || !blk) { free(idx); free(mn); free(sc); free(book); free(blk); return -1; }
    int rc = sn_pq_read_blocks(p, r, t, g0, nbk, idx, mn, sc, book);
    if (!rc) {
        for (uint64_t b = 0; b < nbk; b++) {
            float m = sn_f16_to_f32(mn[b]), s = sn_f16_to_f32(sc[b]);
            if (p->pq_d) {
                for (uint32_t sub = 0; sub < nsub; sub++) {
                    const float *c = book + ((uint64_t)sub * E + idx[b * nsub + sub]) * d;
                    for (uint32_t i = 0; i < d; i++) blk[sub * d + i] = m + s * c[i];
                }
            } else {
                const float *c = book + (uint64_t)idx[b * nsub] * B;
                for (uint32_t i = 0; i < B; i++) blk[i] = m + s * c[i];
            }
            uint64_t w0 = (b_lo + b) * B;           /* weight index of blk[0] */
            uint64_t lo = w0 < first ? first : w0;
            uint64_t hi = w0 + B > first + n ? first + n : w0 + B;
            for (uint64_t w = lo; w < hi; w++) out[w - first] = blk[w - w0];
        }
    }
    free(idx); free(mn); free(sc); free(book); free(blk);
    return rc;
}

int sn_load_book(const sn_pack *p, sn_rd *r, const sn_tensor *t, float *book)
{
    if (t->raw) return -1;
    if (p->pin) { const sn_pin *q = sn_pin_of(p, t); if (q && q->book) { memcpy(book, q->book, (size_t)p->book_floats * 4); r->n_pin += p->book_floats * 4; return 0; } }
    if (r->dr) { sn_dr_seg s = { 1, t->book_off, book, p->book_floats * 4 }; if (sn_dr_readv(r->dr, &s, 1) != 0) return -1; }
    else if (seek64(r->fb, t->book_off) != 0 || fread(book, 4, p->book_floats, r->fb) != p->book_floats) return -1;
    r->n_disk += p->book_floats * 4;
    return 0;
}

#define SN_SLAB 1024u
#define SN_SLAB_DR 16384u   /* SN_XS_DIRECT: 1 MiB idx per slab read (unbuffered reads get no OS read-ahead); same arithmetic order */

int sn_pq_rows(const sn_pack *p, sn_rd *r, const sn_tensor *t,
               const float *book, int cols, const float *x, const double *P,
               int r0, int r1, float *y)
{
    const uint32_t B = p->block, nsub = p->nsub, E = p->entries;
    if (t->raw || p->pq_d != 4 || cols <= 0 || (cols & 3) || r0 < 0 || r1 <= r0) return -1;
    if ((uint64_t)r1 * (uint64_t)cols > t->count) return -1;
    const uint64_t flat0 = (uint64_t)r0 * (uint64_t)cols;
    const uint64_t flat1 = (uint64_t)r1 * (uint64_t)cols;
    if (B == 0) return -1;
    const uint64_t b_lo = flat0 / B, b_hi = (flat1 + B - 1) / B;
    if (b_hi > t->nblocks) return -1;
    const uint64_t slab = r->dr ? SN_SLAB_DR : SN_SLAB;
    uint8_t *idx = (uint8_t *)malloc((size_t)slab * nsub);
    uint16_t *mn = (uint16_t *)malloc((size_t)slab * 2), *sc = (uint16_t *)malloc((size_t)slab * 2);
    if (!idx || !mn || !sc) { free(idx); free(mn); free(sc); return -1; }
    int rc = 0;
    double acc = 0.0;
    for (uint64_t bs = b_lo; bs < b_hi && !rc; bs += slab) {
        uint64_t be = bs + slab < b_hi ? bs + slab : b_hi, nb = be - bs;
        uint64_t g0 = t->block0 + bs;
        if (sn_pq_read_blocks(p, r, t, g0, nb, idx, mn, sc, NULL) != 0) { rc = -1; break; }
        for (uint64_t b = 0; b < nb; b++) {
            const uint64_t bf0 = (bs + b) * B;
            uint64_t cur = bf0 > flat0 ? bf0 : flat0;
            const uint64_t hi = bf0 + B < flat1 ? bf0 + B : flat1;
            const float m = sn_f16_lut[mn[b]], s = sn_f16_lut[sc[b]];
            const uint8_t *ix = idx + b * nsub;
            while (cur < hi) {
                uint64_t row = cur / (uint64_t)cols, col = cur - row * (uint64_t)cols;
                uint64_t row_end = (row + 1) * (uint64_t)cols;
                uint64_t seg_end = row_end < hi ? row_end : hi;
                uint32_t sub0 = (uint32_t)((cur - bf0) >> 2), sub1 = (uint32_t)((seg_end - bf0) >> 2);
                const float *xs = x + col;
                float dotc = 0.0f;
                for (uint32_t sub = sub0; sub < sub1; sub++) {
                    const float *c = book + ((size_t)sub * E + ix[sub]) * 4;
                    uint32_t j = (sub - sub0) << 2;
                    dotc += c[0] * xs[j] + c[1] * xs[j + 1] + c[2] * xs[j + 2] + c[3] * xs[j + 3];
                }
                uint64_t len = seg_end - cur;
                acc += (double)m * (P[col + len] - P[col]) + (double)s * (double)dotc;
                if (seg_end == row_end) { y[row - (uint64_t)r0] = (float)acc; acc = 0.0; }
                cur = seg_end;
            }
        }
    }
    free(idx); free(mn); free(sc);
    return rc;
}

int sn_raw_rows(const sn_pack *p, sn_rd *r, const sn_tensor *t, int cols,
                const float *x, int r0, int r1, float *y)
{
    (void)p;
    if (!t->raw || cols <= 0 || r0 < 0 || r1 <= r0 || (uint64_t)r1 * (uint64_t)cols > t->count) return -1;
    int rows_per = (1 << 20) / cols; if (rows_per < 1) rows_per = 1;
    uint16_t *buf = (uint16_t *)malloc((size_t)rows_per * (size_t)cols * 2);
    if (!buf) return -1;
    int rc = 0;
    for (int a = r0; a < r1 && !rc; a += rows_per) {
        int b = a + rows_per < r1 ? a + rows_per : r1;
        size_t n = (size_t)(b - a) * (size_t)cols;
        if (raw_read(p, r, t, (uint64_t)a * (uint64_t)cols, n, buf) != 0) { rc = -1; break; }
        for (int row = a; row < b; row++) {
            const uint16_t *w = buf + (size_t)(row - a) * (size_t)cols;
            double acc = 0.0;
            for (int j = 0; j < cols; j++) acc += (double)sn_f16_lut[w[j]] * x[j];
            y[row - r0] = (float)acc;
        }
    }
    free(buf);
    return rc;
}

int sn_raw_read16(const sn_pack *p, sn_rd *r, const sn_tensor *t, uint64_t first, uint64_t n, uint16_t *out)
{
    if (!t->raw || !span_ok(first, n, t->count)) return -1;
    return raw_read(p, r, t, first, n, out);
}

/* blocks b_lo .. b_lo+nbk (tensor-local; idx/mn/sc start at b_lo) expanded, weights [first, first+n) written to out */
static void expand_blocks(const sn_pack *p, const float *book, uint64_t b_lo, uint64_t nbk, const uint8_t *idx,
                          const uint16_t *mn, const uint16_t *sc, uint64_t first, uint64_t n, float *out, float *blk)
{
    uint32_t B = p->block, nsub = p->nsub, d = p->pq_d ? p->pq_d : B, E = p->entries;
    for (uint64_t b = 0; b < nbk; b++) {
        float m = sn_f16_to_f32(mn[b]), sv = sn_f16_to_f32(sc[b]);
        if (p->pq_d) {
            for (uint32_t sub = 0; sub < nsub; sub++) {
                const float *c = book + ((uint64_t)sub * E + idx[b * nsub + sub]) * d;
                for (uint32_t i = 0; i < d; i++) blk[sub * d + i] = m + sv * c[i];
            }
        } else {
            const float *c = book + (uint64_t)idx[b * nsub] * B;
            for (uint32_t i = 0; i < B; i++) blk[i] = m + sv * c[i];
        }
        uint64_t w0 = (b_lo + b) * B;
        uint64_t lo = w0 < first ? first : w0;
        uint64_t hi = w0 + B > first + n ? first + n : w0 + B;
        for (uint64_t w = lo; w < hi; w++) out[w - first] = blk[w - w0];
    }
}

/* Like sn_expand, but the tensor's book is already in memory (loaded once with sn_load_book), so expanding
 * many slabs of one tensor does not re-read its 256 KB book each time. Raw tensors need no book. */
int sn_expand_book(const sn_pack *p, sn_rd *r, const sn_tensor *t, const float *book,
                   uint64_t first, uint64_t n, float *out)
{
    if (!p || !t || !out || !span_ok(first, n, t->count)) return -1;
    if (!t->raw && !book) return -1;
    if (n == 0) return 0;
    if (t->raw) {
        enum { CH = 8192 };
        uint16_t tmp[CH];
        for (uint64_t done = 0; done < n; ) {
            uint64_t c = n - done < CH ? n - done : CH;
            if (raw_read(p, r, t, first + done, c, tmp) != 0) return -1;
            for (uint64_t i = 0; i < c; i++) out[done + i] = sn_f16_to_f32(tmp[i]);
            done += c;
        }
        return 0;
    }
    uint32_t B = p->block, nsub = p->nsub;
    uint64_t b_lo = first / B, b_hi = (first + n + B - 1) / B, nbk = b_hi - b_lo;
    if (b_hi > t->nblocks) return -1;
    uint64_t g0 = t->block0 + b_lo;
    uint8_t *idx = (uint8_t *)malloc(nbk * nsub);
    uint16_t *mn = (uint16_t *)malloc(nbk * 2), *sc = (uint16_t *)malloc(nbk * 2);
    float *blk = (float *)malloc((size_t)B * 4);
    if (!idx || !mn || !sc || !blk) { free(idx); free(mn); free(sc); free(blk); return -1; }
    int rc = sn_pq_read_blocks(p, r, t, g0, nbk, idx, mn, sc, NULL);
    if (!rc) expand_blocks(p, book, b_lo, nbk, idx, mn, sc, first, n, out, blk);
    free(idx); free(mn); free(sc); free(blk);
    return rc;
}

int sn_expand_mem(const sn_pack *p, const sn_tensor *t, const float *book, uint64_t blk0, uint64_t nbk,
                  const uint8_t *idx, const uint16_t *mn, const uint16_t *sc, uint64_t first, uint64_t n, float *out)
{
    if (!p || !t || !out || t->raw || !book || !span_ok(first, n, t->count)) return -1;
    if (n == 0) return 0;
    uint32_t B = p->block;
    uint64_t b_lo = first / B, b_hi = (first + n + B - 1) / B;
    if (b_lo < blk0 || b_hi > blk0 + nbk || b_hi > t->nblocks) return -1;
    float *blk = (float *)malloc((size_t)B * 4);
    if (!blk) return -1;
    uint64_t o = b_lo - blk0;
    expand_blocks(p, book, b_lo, b_hi - b_lo, idx + o * p->nsub, mn + o, sc + o, first, n, out, blk);
    free(blk);
    return 0;
}
