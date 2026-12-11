/* glimmer_tok.h - BPE tokenizer for the Muse Glimmer tokenizer.json, pure C.
 *
 * Implements the checkpoint's own tokenizer definition, read at load time
 * from tokenizer.json (nothing about the vocab is hardcoded):
 *   - pre_tokenizer: the Split regex from the file (the GPT-4-family pattern:
 *     optional-prefix words with optional contraction suffix, 1-3 digit
 *     numbers, punctuation runs, whitespace rules), followed by ByteLevel.
 *     The splitter below is faithful for ASCII text; bytes >= 0x80 are
 *     treated as lowercase-letter class (the prompts used with this engine
 *     are plain ASCII, and the BPE stage itself is byte-exact regardless).
 *   - model: byte-level BPE. Vocab keys and merge parts in tokenizer.json
 *     are strings over the GPT-2 byte<->unicode alphabet; they are mapped
 *     back to raw byte strings here, so all matching is on bytes.
 *   - post_processor: a single BOS (<|begin_of_text|>, id 200000) is
 *     prepended by gtok_encode(); special tokens in the input text are
 *     NOT parsed (plain-text prompts only).
 *
 * Decode maps ids back to bytes; ids >= 200000 render as their added-token
 * content string (e.g. "<|end_of_text|>").
 */
#ifndef GLIMMER_TOK_H
#define GLIMMER_TOK_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

/* ---------- byte <-> unicode alphabet (GPT-2 style) ---------- */
/* codepoint for byte b: printable ranges map to themselves, the rest to
 * 256.. in increasing byte order. Inverse table built alongside. */
static int gtok_b2u[256];
static int gtok_u2b[1024]; /* codepoint -> byte, -1 if none (only < 512 used) */
static int gtok_alpha_ready = 0;
static void gtok_alpha_init(void) {
    if (gtok_alpha_ready) return;
    for (int i = 0; i < 1024; i++) gtok_u2b[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int cp;
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) cp = b;
        else cp = 256 + n++;
        gtok_b2u[b] = cp;
        gtok_u2b[cp] = b;
    }
    gtok_alpha_ready = 1;
}

/* ---------- tiny JSON string reader ---------- */
/* Parse a JSON string starting at s (which must point at '"'). Writes the
 * decoded text as UTF-8 into out (capacity cap, incl. NUL). Returns a pointer
 * just past the closing quote, or NULL on error. */
static const char *gtok_json_string(const char *s, char *out, size_t cap) {
    if (*s != '"') return NULL;
    s++;
    size_t o = 0;
    while (*s && *s != '"') {
        uint32_t cp;
        if (*s == '\\') {
            s++;
            switch (*s) {
                case '"': cp = '"'; s++; break;
                case '\\': cp = '\\'; s++; break;
                case '/': cp = '/'; s++; break;
                case 'b': cp = '\b'; s++; break;
                case 'f': cp = '\f'; s++; break;
                case 'n': cp = '\n'; s++; break;
                case 'r': cp = '\r'; s++; break;
                case 't': cp = '\t'; s++; break;
                case 'u': {
                    unsigned v = 0;
                    for (int i = 1; i <= 4; i++) {
                        char c = s[i]; v <<= 4;
                        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
                        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
                        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
                        else return NULL;
                    }
                    s += 5;
                    cp = v;
                    if (v >= 0xD800 && v <= 0xDBFF && s[0] == '\\' && s[1] == 'u') {
                        unsigned v2 = 0; int ok = 1;
                        for (int i = 2; i <= 5; i++) {
                            char c = s[i]; v2 <<= 4;
                            if (c >= '0' && c <= '9') v2 |= (unsigned)(c - '0');
                            else if (c >= 'a' && c <= 'f') v2 |= (unsigned)(c - 'a' + 10);
                            else if (c >= 'A' && c <= 'F') v2 |= (unsigned)(c - 'A' + 10);
                            else { ok = 0; break; }
                        }
                        if (ok && v2 >= 0xDC00 && v2 <= 0xDFFF) {
                            cp = 0x10000u + ((v - 0xD800u) << 10) + (v2 - 0xDC00u);
                            s += 6;
                        }
                    }
                    break;
                }
                default: return NULL;
            }
        } else {
            /* raw file bytes are already UTF-8: copy this byte verbatim
             * (the rest of the sequence follows in later iterations) */
            if (o + 1 >= cap) return NULL;
            out[o++] = *s++;
            continue;
        }
        /* encode the escaped codepoint as UTF-8 */
        if (cp < 0x80) {
            if (o + 1 >= cap) return NULL;
            out[o++] = (char)cp;
        } else if (cp < 0x800) {
            if (o + 2 >= cap) return NULL;
            out[o++] = (char)(0xC0 | (cp >> 6));
            out[o++] = (char)(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            if (o + 3 >= cap) return NULL;
            out[o++] = (char)(0xE0 | (cp >> 12));
            out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[o++] = (char)(0x80 | (cp & 0x3F));
        } else {
            if (o + 4 >= cap) return NULL;
            out[o++] = (char)(0xF0 | (cp >> 18));
            out[o++] = (char)(0x80 | ((cp >> 12) & 0x3F));
            out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[o++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    if (*s != '"') return NULL;
    out[o] = 0;
    return s + 1;
}

/* Convert a decoded tokenizer.json string (UTF-8 over the byte alphabet)
 * into the raw byte string it names. Returns byte length, or -1. */
static int gtok_alpha_to_bytes(const char *utf8, uint8_t *out, int cap) {
    gtok_alpha_init();
    int o = 0;
    const unsigned char *s = (const unsigned char *)utf8;
    while (*s) {
        uint32_t cp;
        if (*s < 0x80) { cp = *s++; }
        else if ((*s & 0xE0) == 0xC0) { if (!s[1]) return -1; cp = (*s & 0x1F); s++; cp = (cp << 6) | (*s & 0x3F); s++; }
        else if ((*s & 0xF0) == 0xE0) { if (!s[1] || !s[2]) return -1; cp = (*s & 0x0F); s++; cp = (cp << 6) | (*s & 0x3F); s++; cp = (cp << 6) | (*s & 0x3F); s++; }
        else if ((*s & 0xF8) == 0xF0) { if (!s[1] || !s[2] || !s[3]) return -1; cp = (*s & 0x07); s++; for (int i = 0; i < 3; i++) { cp = (cp << 6) | (*s & 0x3F); s++; } }
        else return -1;
        if (cp >= 1024 || gtok_u2b[cp] < 0) return -1;
        if (o >= cap) return -1;
        out[o++] = (uint8_t)gtok_u2b[cp];
    }
    return o;
}

/* ---------- hash table: byte string -> int ---------- */
typedef struct { uint8_t *key; int klen; int val; int used; } gtok_ent;
typedef struct { gtok_ent *e; size_t mask; size_t count; uint8_t *arena; size_t arena_len, arena_cap; } gtok_map;
static uint64_t gtok_hash(const uint8_t *p, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
static int gtok_map_init(gtok_map *m, size_t pow2) {
    m->e = (gtok_ent *)calloc(pow2, sizeof(gtok_ent));
    m->mask = pow2 - 1; m->count = 0;
    m->arena_cap = 1u << 22; m->arena_len = 0;
    m->arena = (uint8_t *)malloc(m->arena_cap);
    return m->e && m->arena ? 0 : -1;
}
static int gtok_map_put(gtok_map *m, const uint8_t *key, int klen, int val) {
    size_t i = (size_t)gtok_hash(key, klen) & m->mask;
    while (m->e[i].used) {
        if (m->e[i].klen == klen && !memcmp(m->e[i].key, key, (size_t)klen)) { m->e[i].val = val; return 0; }
        i = (i + 1) & m->mask;
    }
    if (m->count >= (m->mask + 1) - (m->mask + 1) / 8) return -1;   /* never let the table fill: probing a full table never terminates */
    if (m->arena_len + (size_t)klen > m->arena_cap) {
        size_t ncap = m->arena_cap;
        while (m->arena_len + (size_t)klen > ncap) ncap *= 2;
        uint8_t *na = (uint8_t *)realloc(m->arena, ncap);
        if (!na) return -1;
        if (na != m->arena) { int64_t d = (int64_t)(na - m->arena); for (size_t j = 0; j <= m->mask; j++) if (m->e[j].used) m->e[j].key += (size_t)d; m->arena = na; }   /* every stored key pointed into the old arena */
        m->arena_cap = ncap;
    }
    uint8_t *k = m->arena + m->arena_len;
    memcpy(k, key, (size_t)klen);
    m->arena_len += (size_t)klen;
    m->e[i].key = k; m->e[i].klen = klen; m->e[i].val = val; m->e[i].used = 1; m->count++;
    return 0;
}
static int gtok_map_get(const gtok_map *m, const uint8_t *key, int klen, int *val) {
    size_t i = (size_t)gtok_hash(key, klen) & m->mask;
    while (m->e[i].used) {
        if (m->e[i].klen == klen && !memcmp(m->e[i].key, key, (size_t)klen)) { *val = m->e[i].val; return 1; }
        i = (i + 1) & m->mask;
    }
    return 0;
}

/* ---------- the tokenizer ---------- */
#define GTOK_VOCAB 200000
#define GTOK_BOS 200000
typedef struct {
    gtok_map vocab;            /* bytes -> id, ids 0..199999 */
    gtok_map merges;           /* concatenated bytes of a pair -> rank */
    uint8_t *id_bytes[GTOK_VOCAB];
    int id_len[GTOK_VOCAB];
    int n_merges;
    int loaded;
} gtok;

static int gtok_load(gtok *T, const char *path, char *why, size_t wl) {
    memset(T, 0, sizeof *T);
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(why, wl, "cannot open %s", path); return -1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); snprintf(why, wl, "cannot size %s", path); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); snprintf(why, wl, "out of memory"); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); snprintf(why, wl, "short read"); return -1; }
    fclose(f); buf[sz] = 0;
    if (gtok_map_init(&T->vocab, 1u << 19) || gtok_map_init(&T->merges, 1u << 19)) {
        snprintf(why, wl, "out of memory (maps)"); goto fail;
    }
    char tmp[1024]; uint8_t bytes[512];
    /* ---- vocab ---- */
    const char *p = strstr(buf, "\"vocab\"");
    if (!p) { snprintf(why, wl, "no vocab in %s", path); goto fail; }
    p = strchr(p, '{');
    if (!p) { snprintf(why, wl, "vocab malformed"); goto fail; }
    p++;
    int nv = 0;
    for (;;) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') p++;
        if (*p == '}') { p++; break; }
        const char *q = gtok_json_string(p, tmp, sizeof tmp);
        if (!q) { snprintf(why, wl, "vocab key parse failed"); goto fail; }
        int bl = gtok_alpha_to_bytes(tmp, bytes, (int)sizeof bytes);
        if (bl < 0) { snprintf(why, wl, "vocab key not in byte alphabet: %s", tmp); goto fail; }
        p = q;
        while (*p == ' ' || *p == ':') p++;
        long id = strtol(p, (char **)&p, 10);
        if (id < 0 || id >= GTOK_VOCAB) { snprintf(why, wl, "vocab id out of range"); goto fail; }
        { int old; if (gtok_map_get(&T->vocab, bytes, bl, &old)) { snprintf(why, wl, "duplicate vocab key"); goto fail; } }
        if (T->id_bytes[id]) { snprintf(why, wl, "duplicate vocab id %ld", id); goto fail; }
        if (gtok_map_put(&T->vocab, bytes, bl, (int)id)) { snprintf(why, wl, "vocab table full or out of memory"); goto fail; }
        /* keep a private copy for decode (arena pointers move on realloc) */
        T->id_bytes[id] = (uint8_t *)malloc((size_t)(bl ? bl : 1));
        if (!T->id_bytes[id]) { snprintf(why, wl, "out of memory"); goto fail; }
        memcpy(T->id_bytes[id], bytes, (size_t)bl);
        T->id_len[id] = bl;
        nv++;
    }
    if (nv != GTOK_VOCAB) { snprintf(why, wl, "vocab count %d, expected %d", nv, GTOK_VOCAB); goto fail; }
    /* ---- merges: [ ["A","B"], ... ] ---- */
    p = strstr(buf, "\"merges\"");
    if (!p) { snprintf(why, wl, "no merges in %s", path); goto fail; }
    p = strchr(p, '[');
    if (!p) { snprintf(why, wl, "merges malformed"); goto fail; }
    p++;
    int rank = 0;
    char tmp2[1024]; uint8_t cat[1024];
    for (;;) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') p++;
        if (*p == ']') { p++; break; }
        if (*p != '[') { snprintf(why, wl, "merge entry not a pair"); goto fail; }
        p++;
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        const char *q = gtok_json_string(p, tmp, sizeof tmp);
        if (!q) { snprintf(why, wl, "merge A parse failed"); goto fail; }
        int al = gtok_alpha_to_bytes(tmp, bytes, (int)sizeof bytes);
        if (al < 0) { snprintf(why, wl, "merge A not in byte alphabet"); goto fail; }
        memcpy(cat, bytes, (size_t)al);
        p = q;
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') p++;
        q = gtok_json_string(p, tmp2, sizeof tmp2);
        if (!q) { snprintf(why, wl, "merge B parse failed"); goto fail; }
        int bl2 = gtok_alpha_to_bytes(tmp2, bytes, (int)sizeof bytes);
        if (bl2 < 0) { snprintf(why, wl, "merge B not in byte alphabet"); goto fail; }
        memcpy(cat + al, bytes, (size_t)bl2);
        p = q;
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        if (*p != ']') { snprintf(why, wl, "merge pair not closed"); goto fail; }
        p++;
        if (gtok_map_put(&T->merges, cat, al + bl2, rank)) { snprintf(why, wl, "merges table full or out of memory"); goto fail; }
        rank++;
    }
    T->n_merges = rank;
    T->loaded = 1;
    free(buf);
    return 0;
fail:
    free(buf);
    return -1;
}

/* ---------- pretokenizer (Split regex, ASCII-faithful) ---------- */
static int gtok_is_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; }
static int gtok_is_upper(unsigned char c) { return (c >= 'A' && c <= 'Z'); }
static int gtok_is_lower(unsigned char c) { return (c >= 'a' && c <= 'z') || c >= 0x80; }
static int gtok_is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static int gtok_is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

/* contraction suffix at s (case-insensitive): returns its length incl. ', or 0 */
static int gtok_contraction(const unsigned char *s, int n) {
    if (n < 2 || s[0] != '\'') return 0;
    char a = (char)tolower(s[1]);
    if (n >= 3) {
        char b = (char)tolower(s[2]);
        if (a == 'r' && b == 'e') return 3;
        if (a == 'v' && b == 'e') return 3;
        if (a == 'l' && b == 'l') return 3;
    }
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    return 0;
}

/* Split text into pieces; each piece is a (offset,len) span of text.
 * Returns piece count, or -1 if maxp exceeded. */
static int gtok_split(const char *text, int *offs, int *lens, int maxp) {
    const unsigned char *s = (const unsigned char *)text;
    int n = (int)strlen(text), i = 0, np = 0;
    while (i < n) {
        int start = i, len = 0;
        unsigned char c = s[i];
        /* alternatives 1-2: word, with optional single non-alnum prefix char */
        int j = i;
        if (!gtok_is_letter(c) && !gtok_is_digit(c) && c != '\r' && c != '\n') j = i + 1;
        if (j < n && gtok_is_letter(s[j])) {
            int k = j, matched = 0;
            /* alt 1: Upper* Lower+ */
            int u = k; while (u < n && gtok_is_upper(s[u])) u++;
            int l = u; while (l < n && gtok_is_lower(s[l])) l++;
            if (l > u) { k = l; matched = 1; }
            if (!matched) {
                /* alt 2: Upper+ Lower* */
                int u2 = j; while (u2 < n && gtok_is_upper(s[u2])) u2++;
                if (u2 > j) {
                    int l2 = u2; while (l2 < n && gtok_is_lower(s[l2])) l2++;
                    k = l2; matched = 1;
                }
            }
            if (matched) {
                k += gtok_contraction(s + k, n - k);
                len = k - i;
            }
        }
        if (!len && gtok_is_digit(c)) {
            /* alt 3: 1-3 digits (no prefix) */
            int k = i; while (k < n && gtok_is_digit(s[k]) && k - i < 3) k++;
            len = k - i;
        }
        if (!len && !gtok_is_letter(c) && !gtok_is_digit(c) && !gtok_is_space(c)) {
            /* alt 4: optional ' ' + punct run + [\r\n/]*  (the leading space is
             * only reachable when the word alternatives failed, e.g. " ,") */
            int k = i;
            if (s[k] == ' ') k++;
            int p0 = k;
            while (k < n && !gtok_is_letter(s[k]) && !gtok_is_digit(s[k]) && !gtok_is_space(s[k])) k++;
            if (k > p0) {
                while (k < n && (s[k] == '\r' || s[k] == '\n' || s[k] == '/')) k++;
                len = k - i;
            }
        }
        if (!len && gtok_is_space(c)) {
            /* whitespace run */
            int k = i; while (k < n && gtok_is_space(s[k])) k++;
            int run = k - i;
            /* alt 5: if the run contains a newline, match up to the last
             * newline inside the run */
            int lastnl = -1;
            for (int t = i; t < k; t++) if (s[t] == '\r' || s[t] == '\n') lastnl = t;
            if (lastnl >= 0) {
                len = lastnl - i + 1;
            } else if (k >= n) {
                len = run;              /* alt 6 at end of text */
            } else if (run >= 2) {
                len = run - 1;          /* alt 6: leave last space to next piece */
            } else {
                len = 1;                /* alt 7 */
            }
        }
        if (!len) len = 1; /* unreachable for ASCII; safety */
        if (np >= maxp) return -1;
        offs[np] = start; lens[np] = len; np++;
        i += len;
    }
    return np;
}

/* ---------- BPE over one piece ---------- */
/* piece bytes are text[off..off+len). Symbols are contiguous spans of the
 * piece (merges only join neighbours, so spans stay contiguous). Appends
 * token ids to out; returns count or -1. */
static int gtok_bpe_piece(const gtok *T, const unsigned char *piece, int plen, int *out, int maxo) {
    if (plen == 0) return 0;
    int offs[512], lens[512], ns = 0;
    if (plen > 512) return -1;
    for (int i = 0; i < plen; i++) { offs[ns] = i; lens[ns] = 1; ns++; }
    for (;;) {
        int best = -1, bestrank = 0x7fffffff;
        for (int i = 0; i + 1 < ns; i++) {
            int r;
            if (gtok_map_get(&T->merges, piece + offs[i], lens[i] + lens[i + 1], &r) && r < bestrank) {
                bestrank = r; best = i;
            }
        }
        if (best < 0) break;
        lens[best] += lens[best + 1];
        memmove(offs + best + 1, offs + best + 2, (size_t)(ns - best - 2) * sizeof(int));
        memmove(lens + best + 1, lens + best + 2, (size_t)(ns - best - 2) * sizeof(int));
        ns--;
    }
    if (ns > maxo) return -1;
    for (int i = 0; i < ns; i++) {
        int id;
        if (!gtok_map_get(&T->vocab, piece + offs[i], lens[i], &id)) return -1;
        out[i] = id;
    }
    return ns;
}

/* Encode plain text (no BOS). Returns token count or -1. */
static int gtok_encode_raw(const gtok *T, const char *text, int *out, int maxo) {
    int offs[256], lens[256];
    int np = gtok_split(text, offs, lens, 256);
    if (np < 0) return -1;
    int no = 0;
    for (int i = 0; i < np; i++) {
        int r = gtok_bpe_piece(T, (const unsigned char *)text + offs[i], lens[i], out + no, maxo - no);
        if (r < 0) return -1;
        no += r;
    }
    return no;
}

/* Encode with the post-processor's BOS prepended. */
static int gtok_encode(const gtok *T, const char *text, int *out, int maxo) {
    if (maxo < 1) return -1;
    out[0] = GTOK_BOS;
    int r = gtok_encode_raw(T, text, out + 1, maxo - 1);
    return r < 0 ? -1 : r + 1;
}

/* Decode ids to a byte string (NUL-terminated for display; specials render
 * as their content names, BOS/EOS only - others as <|id|>). */
static void gtok_decode(const gtok *T, const int *ids, int n, char *out, size_t cap) {
    size_t o = 0;
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        const char *sp = NULL;
        char spbuf[32];
        if (id == 200000) sp = "<|begin_of_text|>";
        else if (id == 200001) sp = "<|end_of_text|>";
        else if (id >= 200000) { snprintf(spbuf, sizeof spbuf, "<|special_%d|>", id); sp = spbuf; }
        if (sp) {
            size_t l = strlen(sp);
            if (o + l >= cap) break;
            memcpy(out + o, sp, l); o += l;
        } else if (id >= 0 && id < GTOK_VOCAB && T->id_bytes[id]) {
            if (o + (size_t)T->id_len[id] >= cap) break;
            memcpy(out + o, T->id_bytes[id], (size_t)T->id_len[id]);
            o += (size_t)T->id_len[id];
        }
    }
    out[o] = 0;
}

#endif /* GLIMMER_TOK_H */
