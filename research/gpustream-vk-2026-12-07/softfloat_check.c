/* softfloat_check.c - checks the integer fmaf/add model used by
 * glimmer_stream_vk.comp (a line-for-line C copy of its functions) against
 * the CPU's own fmaf and float add (FTZ and DAZ off), on random and edge
 * bit patterns, denormals included. Not part of the engine. Seven.
 * Lane 1 (2026-12-07): fmulb (the integer RNE multiply) against the CPU float
 * multiply: wide fuzz, an all-pairs edge table (signed zeros, denormals, inf,
 * NaN), every x bit pattern (2^32) for levels -127 and 3, every denormal x for
 * six levels, a strided sweep for all 256 levels, and the shader Lane 1 step
 * part + (x * level) against the CPU mul then add. Arg "quick" skips the 2^32 sweeps. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
typedef struct { uint32_t cls, s; uint64_t m; int e; } F;
static int msb64(uint64_t v) { return 63 - __builtin_clzll(v); }
static F dec(uint32_t b) {
    F f; f.s = b >> 31; uint32_t E = (b >> 23) & 255u, M = b & 0x7FFFFFu;
    if (E == 255u) { f.cls = M ? 3u : 2u; f.m = 0; f.e = 0; }
    else if (E == 0u) { f.cls = M ? 1u : 0u; f.m = M; f.e = -149; }
    else { f.cls = 1u; f.m = M | 0x800000u; f.e = (int)E - 150; }
    return f;
}
static uint32_t rpack(uint32_t s, uint64_t m, int e) {
    int p = msb64(m), E = e + p;
    if (E > 127) return (s << 31) | 0x7F800000u;
    int sh = p - 23 + (-126 - E > 0 ? -126 - E : 0);
    uint32_t q;
    if (sh <= 0) q = (uint32_t)(m << -sh);
    else if (sh > p + 1) return s << 31;
    else if (sh == 64) q = m > (1ull << 63) ? 1u : 0u;
    else {
        uint64_t qq = m >> sh, rem = m & ((1ull << sh) - 1), hf = 1ull << (sh - 1);
        if (rem > hf || (rem == hf && (qq & 1))) qq++;
        q = (uint32_t)qq;
    }
    uint32_t bits = E >= -126 ? ((uint32_t)(E + 126) << 23) + q : q;
    if (bits >= 0x7F800000u) bits = 0x7F800000u;
    return (s << 31) | bits;
}
static uint32_t addfin(uint32_t s1, uint64_t m1, int e1, uint32_t s2, uint64_t m2, int e2) {
    int n1 = 62 - msb64(m1), n2 = 62 - msb64(m2);
    m1 <<= n1; e1 -= n1; m2 <<= n2; e2 -= n2;
    if (e1 < e2 || (e1 == e2 && m1 < m2)) { uint32_t ts = s1; s1 = s2; s2 = ts; uint64_t tm = m1; m1 = m2; m2 = tm; int te = e1; e1 = e2; e2 = te; }
    int d = e1 - e2; uint64_t t;
    if (d >= 63) t = 1;
    else if (d == 0) t = m2;
    else { t = m2 >> d; if (m2 & ((1ull << d) - 1)) t |= 1; }
    uint64_t S;
    if (s1 == s2) S = m1 + t; else { S = m1 - t; if (!S) return 0u; }
    return rpack(s1, S, e1);
}
static uint32_t fmab(F a, F b, uint32_t cb) {
    F c = dec(cb);
    if (a.cls == 3u || b.cls == 3u || c.cls == 3u) return 0x7FC00000u;
    uint32_t sp = a.s ^ b.s; int pinf = a.cls == 2u || b.cls == 2u;
    if (pinf && (a.cls == 0u || b.cls == 0u)) return 0x7FC00000u;
    if (pinf) { if (c.cls == 2u && c.s != sp) return 0x7FC00000u; return (sp << 31) | 0x7F800000u; }
    if (c.cls == 2u) return cb;
    if (a.cls == 0u || b.cls == 0u) { if (c.cls == 0u) return (sp & c.s) << 31; return cb; }
    uint64_t mp = a.m * b.m; int ep = a.e + b.e;
    if (c.cls == 0u) return rpack(sp, mp, ep);
    return addfin(sp, mp, ep, c.s, c.m, c.e);
}
static uint32_t fmulb(F a, F b) {
    if (a.cls == 3u || b.cls == 3u) return 0x7FC00000u;
    uint32_t sp = a.s ^ b.s; int pinf = a.cls == 2u || b.cls == 2u;
    if (pinf && (a.cls == 0u || b.cls == 0u)) return 0x7FC00000u;
    if (pinf) return (sp << 31) | 0x7F800000u;
    if (a.cls == 0u || b.cls == 0u) return sp << 31;
    return rpack(sp, a.m * b.m, a.e + b.e);
}static uint32_t faddb(uint32_t ab, uint32_t bb) {
    F a = dec(ab), b = dec(bb);
    if (a.cls == 3u || b.cls == 3u) return 0x7FC00000u;
    if (a.cls == 2u) { if (b.cls == 2u && b.s != a.s) return 0x7FC00000u; return ab; }
    if (b.cls == 2u) return bb;
    if (a.cls == 0u) { if (b.cls == 0u) return (a.s & b.s) << 31; return bb; }
    if (b.cls == 0u) return ab;
    return addfin(a.s, a.m, a.e, b.s, b.m, b.e);
}
static uint64_t st = 88172645463325252ull;
static uint64_t xr(void) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; }
static uint32_t rbits(void) {             /* mixed classes, many denormals and near-ties */
    uint64_t z = xr(); uint32_t b = (uint32_t)z, k = (uint32_t)(z >> 32) % 16;
    if (k < 3) b &= 0x807FFFFFu;                                   /* denormal or zero */
    else if (k < 5) b = (b & 0x80FFFFFFu) | ((uint32_t)(1 + (z >> 40) % 3) << 23); /* tiny normal */
    else if (k == 5) b &= 0x80000000u;                             /* signed zero */
    else if (k == 6) b = (b & 0x807FF000u) | 0x3F800000u;          /* few mantissa bits */
    else if (k == 7) b = (b & 0x80000000u) | 0x7F800000u | ((z >> 50) % 4 == 0 ? 1u : 0u); /* inf or NaN */
    else if (k == 8) b = (b & 0x80FFFFFFu) | 0x7E800000u;          /* huge */
    return b;
}
static int same(uint32_t g, float c) { uint32_t cb; memcpy(&cb, &c, 4); if (isnan(c)) return (g & 0x7F800000u) == 0x7F800000u && (g & 0x7FFFFFu); return g == cb; }
static uint64_t H = 1469598103934665603ull;
static void hw(uint32_t w) { for (int i = 0; i < 4; i++) { H ^= (w >> (8 * i)) & 255u; H *= 1099511628211ull; } }
static F lvl(int code) { F ca; ca.cls = code == 0 ? 0u : 1u; ca.s = code < 0; ca.m = (uint64_t)(code < 0 ? -code : code); ca.e = 0; return ca; }
static float mulc(float a, float b) { volatile float va = a, vb = b; float r = va * vb; return r; }
static float addc(float a, float b) { volatile float va = a, vb = b; float r = va + vb; return r; }
/* level * x for x = start, start + step, ... over 2^32 patterns (wrapping) or n patterns */
static long long mul_sweep(int code, uint64_t n, uint32_t start, uint32_t step, long long *cnt) {
    F ca = lvl(code); float fc = (float)code; long long bad = 0; uint32_t x = start;
    for (uint64_t i = 0; i < n; i++, x += step) {
        float xf; memcpy(&xf, &x, 4);
        if (!same(fmulb(dec(x), ca), mulc(xf, fc))) { if (bad < 3) printf("mul level %d x %08x\n", code, x); bad++; }
    }
    *cnt += (long long)n; return bad;
}
int main(int argc, char **argv) {
    int quick = argc > 1 && !strcmp(argv[1], "quick");
    long long n = 0, bad_f = 0, bad_a = 0, bad_c = 0, den = 0, bad_m = 0, bad_l = 0, mden = 0;
    for (long long i = 0; i < 30000000ll; i++) {
        uint32_t ab = rbits(), bb = rbits(), cb = rbits(); float a, b, c; memcpy(&a, &ab, 4); memcpy(&b, &bb, 4); memcpy(&c, &cb, 4);
        float r = fmaf(a, b, c); if (!same(fmab(dec(ab), dec(bb), cb), r)) { if (bad_f < 5) printf("fma %08x %08x %08x\n", ab, bb, cb); bad_f++; }
        float s = addc(a, b); if (!same(faddb(ab, bb), s)) { if (bad_a < 5) printf("add %08x %08x\n", ab, bb); bad_a++; }
        /* the shader's code path: a = small integer, b = x, c = part */
        int code = (int)(xr() & 255u) - 128; float fc = (float)code;
        F ca = lvl(code);
        float r2 = fmaf(fc, b, c); if (!same(fmab(ca, dec(bb), cb), r2)) { if (bad_c < 5) printf("code %d %08x %08x\n", code, bb, cb); bad_c++; }
        /* Lane 1: the general multiply, then the shader's step part + (x * level) */
        uint32_t gm = fmulb(dec(ab), dec(bb)); hw(gm);
        float p = mulc(a, b); if (!same(gm, p)) { if (bad_m < 5) printf("mul %08x %08x\n", ab, bb); bad_m++; }
        uint32_t pb; memcpy(&pb, &p, 4); if ((pb & 0x7F800000u) == 0 && (pb & 0x7FFFFFu)) mden++;
        uint32_t gl = faddb(cb, fmulb(dec(bb), ca)); hw(gl);
        float r3 = addc(c, mulc(b, fc)); if (!same(gl, r3)) { if (bad_l < 5) printf("lane1 code %d x %08x part %08x\n", code, bb, cb); bad_l++; }
        uint32_t rb; memcpy(&rb, &r, 4); if ((rb & 0x7F800000u) == 0 && (rb & 0x7FFFFFu)) den++;
        n++;
    }
    printf("softfloat model: %lld cases; fmaf %lld differ, add %lld differ, code-fmaf %lld differ; %lld fmaf results denormal\n", n, bad_f, bad_a, bad_c, den);
    printf("Lane 1 fuzz: %lld cases; mul %lld differ (%lld products denormal), lane1 step %lld differ; hash %016llx\n", n, bad_m, mden, bad_l, (unsigned long long)H);
    /* all pairs of edge values: zero, inf and NaN signs, denormal and overflow edges, near-ties, every level */
    static const uint32_t ev0[] = { 0x00000000u, 0x00000001u, 0x00000002u, 0x00000003u, 0x007FFFFFu, 0x00400000u, 0x00400001u, 0x00800000u, 0x00800001u,
        0x00FFFFFFu, 0x01000000u, 0x33800000u, 0x33800001u, 0x34000000u, 0x3F800000u, 0x3F800001u, 0x3FFFFFFFu, 0x3F7FFFFFu, 0x40400000u,
        0x7E800000u, 0x7EFFFFFFu, 0x7F000000u, 0x7F7FFFFFu, 0x7F800000u, 0x7FC00000u, 0x7F800001u, 0x7FFFFFFFu, 0x0C000000u, 0x0D000000u, 0x2F800000u };
    uint32_t ev[2 * 30 + 512]; int ne = 0;
    for (int i = 0; i < 30; i++) { ev[ne++] = ev0[i]; ev[ne++] = ev0[i] | 0x80000000u; }
    for (int c = -128; c < 128; c++) { float fc = (float)c; uint32_t u; memcpy(&u, &fc, 4); ev[ne++] = u; ev[ne++] = u ^ 0x80000000u; }
    long long ecnt = 0, ebad = 0, lbad = 0;
    for (int i = 0; i < ne; i++) for (int k = 0; k < ne; k++) {
        float a, b; memcpy(&a, &ev[i], 4); memcpy(&b, &ev[k], 4);
        uint32_t g = fmulb(dec(ev[i]), dec(ev[k])); hw(g);
        if (!same(g, mulc(a, b))) { if (ebad < 5) printf("edge mul %08x %08x\n", ev[i], ev[k]); ebad++; }
        for (int c = -128; c < 128; c += 51) {     /* lane1 step with part = ev[k], x = ev[i], a few levels */
            uint32_t gl = faddb(ev[k], fmulb(dec(ev[i]), lvl(c))); hw(gl);
            if (!same(gl, addc(b, mulc(a, (float)c)))) { if (lbad < 5) printf("edge lane1 x %08x part %08x level %d\n", ev[i], ev[k], c); lbad++; }
        }
        ecnt++;
    }
    printf("edge table: %d values, %lld pairs; mul %lld differ, lane1 step %lld differ (levels -128,-77,-26,25,76,127); hash %016llx\n", ne, ecnt, ebad, lbad, (unsigned long long)H);
    long long xcnt = 0, xbad = 0;
    static const int dl[6] = { -128, -127, -3, 1, 5, 127 };
    for (int i = 0; i < 6; i++) { xbad += mul_sweep(dl[i], 1ull << 23, 0x00000000u, 1u, &xcnt); xbad += mul_sweep(dl[i], 1ull << 23, 0x80000000u, 1u, &xcnt); }
    printf("denormal x, every pattern (both signs) for levels -128,-127,-3,1,5,127: %lld products, %lld differ\n", xcnt, xbad);
    long long scnt = 0, sbad = 0;
    for (int c = -128; c < 128; c++) sbad += mul_sweep(c, (1ull << 32) / 4093 + 1, (uint32_t)(c * 2654435761u), 4093u, &scnt);
    printf("all 256 levels, x stride 4093 over 2^32: %lld products, %lld differ\n", scnt, sbad);
    long long fcnt = 0, fbad = 0;
    if (!quick) { fbad += mul_sweep(-127, 1ull << 32, 0u, 1u, &fcnt); fbad += mul_sweep(3, 1ull << 32, 0u, 1u, &fcnt); }
    printf("every x bit pattern (2^32) for levels -127 and 3: %lld products, %lld differ%s\n", fcnt, fbad, quick ? " (skipped: quick)" : "");
    int fail = bad_f || bad_a || bad_c || bad_m || bad_l || ebad || lbad || xbad || sbad || fbad;
    printf("softfloat_check: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}