p = r"D:\scratch\ntse-o2-2026-12-05\main\tools\nq2_glimmer_live.c"
s = open(p, "rb").read().decode("utf-8")
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:60], s.count(old))
    s = s.replace(old, new)
rep('#include "ntse_speed.h"', '#include "ntse_prefix.h"    /* checksum, atomic file replace and prefix matching for the saved conversation */\n#include "ntse_speed.h"')
# checksum
rep('static uint64_t kv_fnv(uint64_t h, const void *p, size_t n) { const uint8_t *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }',
    '#define kv_fnv ntse_fnv64   /* the shared checksum (ntse_prefix.h) */')
# exact save
a = s.index('static int kv_save(const char *path, const model *M, const prompt_t *P) {')
b = s.index('/* Returns how many leading positions of P can reuse saved keys and values')
new_save = '''static int kv_save(const char *path, const model *M, const prompt_t *P) {
    ntse_state_writer w; if (ntse_state_begin(&w, path)) return -1;
    uint64_t gen = M->have_pack ? M->pk.gen : 0, fp = kv_math_fp(M);
    int32_t hdr[4] = { M->have_pack ? M->pk.bits : 16, P->n, LAYERS, KVDIM };
    const char magic[8] = "NTSEKV3";
    ntse_state_put(&w, magic, 8); ntse_state_put(&w, &gen, 8); ntse_state_put(&w, &fp, 8); ntse_state_put(&w, hdr, sizeof hdr);
    ntse_state_put(&w, P->ids, (size_t)P->n * sizeof(int32_t));
    for (int L = 0; L < LAYERS; L++) { ntse_state_put(&w, P->kc[L], (size_t)P->n * KVDIM * sizeof(float)); ntse_state_put(&w, P->vc[L], (size_t)P->n * KVDIM * sizeof(float)); }
    return ntse_state_finish(&w);   /* checksum, then FILE.tmp renamed over FILE */
}
'''
s = s[:a] + new_save + s[b:]
# sealed save
rep('''static int kv_save_sealed(const char *path, const model *M, const prompt_t *P, int bits) {
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (!f) return -1;
    uint64_t h = 1469598103934665603ull, gen = M->have_pack ? M->pk.gen : 0, fp = kv_math_fp(M);''',
'''static int kv_save_sealed(const char *path, const model *M, const prompt_t *P, int bits) {
    ntse_state_writer w; if (ntse_state_begin(&w, path)) return -1;
    uint64_t gen = M->have_pack ? M->pk.gen : 0, fp = kv_math_fp(M);''')
rep('int ok = 1, qmax = bits == 4 ? 7 : 127, nb = P->n / KVS_B;', 'int qmax = bits == 4 ? 7 : 127, nb = P->n / KVS_B;')
rep('#define KVW(ptr, sz) do { if (fwrite((ptr), 1, (sz), f) != (size_t)(sz)) ok = 0; h = kv_fnv(h, (ptr), (sz)); } while (0)',
    '#define KVW(ptr, sz) ntse_state_put(&w, (ptr), (sz))')
tail = '''#undef KVW
    if (fwrite(&h, 8, 1, f) != 1) ok = 0;
    if (fclose(f)) ok = 0;
    if (!ok) { remove(tmp); return -1; }
#ifdef _WIN32
    if (!MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING)) { remove(tmp); return -1; }
#else
    if (rename(tmp, path)) { remove(tmp); return -1; }
#endif
    return 0;
}'''
rep(tail, '#undef KVW\n    return ntse_state_finish(&w);\n}')
# match loops
rep('''    while (reuse < n && reuse < P->n && ids[reuse] == P->ids[reuse]) reuse++;
    if (reuse >= P->n) reuse = P->n - 1;   /* keep one position to produce logits */
    if (reuse < 0) reuse = 0;
''', '''    reuse = ntse_prefix_match(ids, n, P->ids, P->n, NTSE_PREFIX_TRUNCATE);   /* keeps one position to produce logits */
''')
rep('''    while (reuse < n && reuse < P->n && ids[reuse] == P->ids[reuse]) reuse++;
    if (reuse >= P->n) reuse = P->n - 1;
    if (reuse < 0) reuse = 0;
''', '''    reuse = ntse_prefix_match(ids, n, P->ids, P->n, NTSE_PREFIX_TRUNCATE);
''')
open(p, "wb").write(s.encode("utf-8"))
print("ok")
