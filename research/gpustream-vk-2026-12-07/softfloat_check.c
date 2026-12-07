/* softfloat_check.c - checks the integer fmaf/add model used by
 * glimmer_stream_vk.comp (a line-for-line C copy of its functions) against
 * the CPU's own fmaf and float add (FTZ and DAZ off), on random and edge
 * bit patterns, denormals included. Not part of the engine. Seven. */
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
static uint32_t faddb(uint32_t ab, uint32_t bb) {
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
int main(void) {
    long long n = 0, bad_f = 0, bad_a = 0, bad_c = 0, den = 0;
    for (long long i = 0; i < 30000000ll; i++) {
        uint32_t ab = rbits(), bb = rbits(), cb = rbits(); float a, b, c; memcpy(&a, &ab, 4); memcpy(&b, &bb, 4); memcpy(&c, &cb, 4);
        float r = fmaf(a, b, c); if (!same(fmab(dec(ab), dec(bb), cb), r)) { if (bad_f < 5) printf("fma %08x %08x %08x\n", ab, bb, cb); bad_f++; }
        volatile float va = a, vb = b; float s = va + vb; if (!same(faddb(ab, bb), s)) { if (bad_a < 5) printf("add %08x %08x\n", ab, bb); bad_a++; }
        /* the shader's code path: a = small integer, b = x, c = part */
        int code = (int)(xr() & 255u) - 128; float fc = (float)code; uint32_t fcb; memcpy(&fcb, &fc, 4);
        F ca; ca.cls = code == 0 ? 0u : 1u; ca.s = code < 0; ca.m = (uint64_t)(code < 0 ? -code : code); ca.e = 0;
        float r2 = fmaf(fc, b, c); if (!same(fmab(ca, dec(bb), cb), r2)) { if (bad_c < 5) printf("code %d %08x %08x\n", code, bb, cb); bad_c++; }
        uint32_t rb; memcpy(&rb, &r, 4); if ((rb & 0x7F800000u) == 0 && (rb & 0x7FFFFFu)) den++;
        n++;
    }
    printf("softfloat model: %lld cases; fmaf %lld differ, add %lld differ, code-fmaf %lld differ; %lld fmaf results denormal\n", n, bad_f, bad_a, bad_c, den);
    return (bad_f || bad_a || bad_c) ? 1 : 0;
}