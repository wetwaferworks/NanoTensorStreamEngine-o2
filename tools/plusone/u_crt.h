/* u_crt.h - an exact reference for one packed U4 / U6 / U8 dot product, by residues and the Chinese Remainder Theorem.
 * AUDIT TOOL ONLY: it is slow on purpose and never sits in the inference path (memo 2.2, question 8).
 *
 * y = sum over groups g of float(scale_g) * sum over k of q_k * x_k, with q_k = code_k - 2^(b-1) and x_k fp32.
 * Every term is a dyadic rational: float(scale) = S * 2^a (S < 2^11), x = X * 2^c (|X| < 2^24), so on the common
 * exponent e0 = min(a + c) each term is the integer T = S * q * X * 2^(a + c - e0). The sum of the T is computed
 * modulo up to 16 primes just under 2^31, and the CRT (Garner's mixed-radix form) rebuilds it exactly, provided the
 * product of the primes P exceeds 2 * sum |T| - the window condition of the Ozaki II paper (Mazumder, Calotoiu and
 * Hoefler, ETH Zurich, arXiv:2609.37693: P > 2 K B_A B_B), here with the bound taken term by term. The exact integer
 * is then rounded once, to nearest even, into a double and into a float.
 *
 * What this proves and what it does not: it gives the exact value of the product the pack and the activations define,
 * so any lane's output can be measured in units in the last place of the true result. It says nothing about the
 * packing loss itself, which happened when the weights were rounded to the grid (memo section 3).
 * Pure C99 with unsigned 64-bit arithmetic; no mutexes, no globals written.
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#ifndef U_CRT_H
#define U_CRT_H
#include "u_pack.h"
#define UCRT_NP 16
#define UCRT_LIMBS 20
static const uint32_t ucrt_p[UCRT_NP] = {2147483647u, 2147483629u, 2147483587u, 2147483579u, 2147483563u, 2147483549u, 2147483543u, 2147483497u,
                                         2147483489u, 2147483477u, 2147483423u, 2147483399u, 2147483353u, 2147483323u, 2147483269u, 2147483249u};
typedef struct {
    double d; float f;          /* the exact sum, correctly rounded (nearest even) */
    int sign, zero, exact_is_tie;
    int nprimes, bound_bits, e0; /* primes used, bits the window had to cover, common exponent */
    int nlimb; uint32_t mag[UCRT_LIMBS]; /* |exact| / 2^e0, little-endian 32-bit limbs */
} ucrt_val;
static inline uint64_t ucrt_pow(uint64_t b, uint64_t e, uint64_t p) { uint64_t r = 1; b %= p; while (e) { if (e & 1) r = r * b % p; b = b * b % p; e >>= 1; } return r; }
static inline uint64_t ucrt_inv(uint64_t a, uint64_t p) { return ucrt_pow(a % p, p - 2, p); }
/* bigint helpers on UCRT_LIMBS limbs */
static inline void ucrt_mul_add(uint32_t *v, int *nl, uint32_t m, uint32_t a) {
    uint64_t c = a; for (int i = 0; i < *nl; i++) { uint64_t t = (uint64_t)v[i] * m + c; v[i] = (uint32_t)t; c = t >> 32; }
    if (c && *nl < UCRT_LIMBS) v[(*nl)++] = (uint32_t)c;
}
static inline int ucrt_cmp(const uint32_t *a, int na, const uint32_t *b, int nb) {
    while (na > 0 && !a[na - 1]) na--; while (nb > 0 && !b[nb - 1]) nb--; if (na != nb) return na < nb ? -1 : 1;
    for (int i = na - 1; i >= 0; i--) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1; return 0;
}
static inline void ucrt_sub(uint32_t *a, int na, const uint32_t *b, int nb) { /* a -= b, a >= b */
    int64_t br = 0; for (int i = 0; i < na; i++) { int64_t t = (int64_t)a[i] - (i < nb ? b[i] : 0) - br; br = t < 0; a[i] = (uint32_t)(t + (br ? 4294967296ll : 0)); }
}
static inline int ucrt_topbit(const uint32_t *v, int nl) { for (int i = nl - 1; i >= 0; i--) if (v[i]) { int b = 31; while (!(v[i] >> b & 1u)) b--; return 32 * i + b; } return -1; }
static inline int ucrt_bit(const uint32_t *v, int nl, int k) { return k < 0 || k / 32 >= nl ? 0 : (int)(v[k / 32] >> (k % 32) & 1u); }
/* round |v| * 2^e0 to p significant bits, nearest even; returns the value as a double (p = 53 or 24) */
static inline double ucrt_round(const uint32_t *v, int nl, int e0, int p, int *tie) {
    int tb = ucrt_topbit(v, nl); *tie = 0; if (tb < 0) return 0.0;
    uint64_t M = 0; for (int k = tb; k > tb - p; k--) M = (M << 1) | (uint64_t)ucrt_bit(v, nl, k);
    int rb = ucrt_bit(v, nl, tb - p), st = 0; for (int k = tb - p - 1; k >= 0 && !st; k--) st = ucrt_bit(v, nl, k);
    if (rb && !st) *tie = 1;
    if (rb && (st || (M & 1))) M++;
    return ldexp((double)M, tb - p + 1 + e0);
}
/* binary32: use 24 bits in the normal range, and the bits down to 2^-149 in the subnormal range,
 * so the result is rounded once (a 24-bit round followed by a float conversion would double-round). */
static inline float ucrt_round_f32(const uint32_t *v, int nl, int e0, int *tie) {
    int tb = ucrt_topbit(v, nl); *tie = 0; if (tb < 0) return 0.f;
    int E = tb + e0;
    int p;
    if (E >= -126) p = 24;
    else if (E >= -149) p = E + 150;
    else {
        if (E < -150) return 0.f;
        int st = 0; for (int k = tb - 1; k >= 0 && !st; k--) st = ucrt_bit(v, nl, k);
        if (!st) *tie = 1;
        return st ? ldexpf(1.f, -149) : 0.f;
    }
    return (float)ucrt_round(v, nl, e0, p, tie);
}
/* exact dot of one packed row with x; 0 on success, -1 if the window would need more than UCRT_NP primes or a scale is not finite */
static inline int ucrt_dot(const uint8_t *codes, const uint16_t *scales, int cols, int b, const float *x, ucrt_val *v) {
    memset(v, 0, sizeof *v); int NG = (cols + UP_G - 1) / UP_G, GB = up_gbytes(b), off = up_off(b);
    int e0 = 1 << 30, emax = -(1 << 30); long nt = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int g = 0; g < NG; g++) {
            float sd = up_h2f(scales[g]); if (!isfinite(sd)) return -1; if (sd == 0.f) continue;
            int es; (void)frexp(sd, &es); const uint8_t *gp = codes + (size_t)g * GB; int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
            for (int k = 0; k < n; k++) {
                int q = (int)up_get(b, gp, k) - off; float xv = x[(size_t)g * UP_G + k]; if (!q || xv == 0.f) continue; if (!isfinite(xv)) return -1;
                int ex; frexp(xv, &ex); int e = (es - 11) + (ex - 24);
                if (pass == 0) { if (e < e0) e0 = e; if (e > emax) emax = e; nt++; }
            }
        }
        if (pass == 0) {
            if (!nt) { v->zero = 1; v->sign = 1; return 0; }
            int lg = 0; while ((1l << lg) < nt) lg++;
            v->bound_bits = 11 + 24 + (b) + (emax - e0) + lg + 1;   /* |S| < 2^11, |X| < 2^24, |q| <= 2^(b-1), times 2 for the signed window */
            v->nprimes = (v->bound_bits + 29) / 30 + 1;            /* every prime exceeds 2^30.99 */
            if (v->nprimes > UCRT_NP) return -1;
            v->e0 = e0;
        }
    }
    uint64_t r[UCRT_NP] = {0}; int L = v->nprimes;
    for (int g = 0; g < NG; g++) {
        float sd = up_h2f(scales[g]); if (sd == 0.f) continue; int sneg = signbit(sd) ? 1 : 0; int es; double ms = frexp(fabs((double)sd), &es); uint64_t S = (uint64_t)ldexp(ms, 11);
        const uint8_t *gp = codes + (size_t)g * GB; int n = g * UP_G + UP_G <= cols ? UP_G : cols - g * UP_G;
        for (int k = 0; k < n; k++) {
            int q = (int)up_get(b, gp, k) - off; float xv = x[(size_t)g * UP_G + k]; if (!q || xv == 0.f) continue;
            int ex; double mx = frexp(xv, &ex); int64_t Xs = (int64_t)ldexp(mx, 24); int neg = (Xs < 0) ^ (q < 0) ^ sneg;
            uint64_t X = (uint64_t)(Xs < 0 ? -Xs : Xs), Q = (uint64_t)(q < 0 ? -q : q); int sh = (es - 11) + (ex - 24) - e0;
            for (int i = 0; i < L; i++) { uint64_t p = ucrt_p[i], t = S % p * (X % p) % p * Q % p * ucrt_pow(2, (uint64_t)sh, p) % p; r[i] = (r[i] + (neg ? p - t : t)) % p; }
        }
    }
    /* Garner: mixed-radix digits, then Horner into a bigint */
    uint64_t d[UCRT_NP] = {0};
    for (int i = 0; i < L; i++) { uint64_t p = ucrt_p[i], t = r[i]; for (int j = 0; j < i; j++) t = (t + p - d[j] % p) % p * ucrt_inv(ucrt_p[j], p) % p; d[i] = t; }
    uint32_t V[UCRT_LIMBS] = {0}, P[UCRT_LIMBS] = {0}; int nv = 1, np = 1; V[0] = (uint32_t)d[L - 1]; P[0] = 1;
    for (int i = L - 2; i >= 0; i--) ucrt_mul_add(V, &nv, ucrt_p[i], (uint32_t)d[i]);
    for (int i = 0; i < L; i++) ucrt_mul_add(P, &np, ucrt_p[i], 0);
    /* representative nearest zero: V > P / 2 means V - P */
    uint32_t V2[UCRT_LIMBS + 1] = {0}; int n2 = nv; memcpy(V2, V, sizeof(uint32_t) * nv); ucrt_mul_add(V2, &n2, 2, 0);
    v->sign = 1; if (ucrt_cmp(V2, n2, P, np) > 0) { uint32_t T[UCRT_LIMBS]; memcpy(T, P, sizeof T); ucrt_sub(T, np, V, nv); memcpy(V, T, sizeof T); nv = np; v->sign = -1; }
    while (nv > 0 && !V[nv - 1]) nv--; v->nlimb = nv; memcpy(v->mag, V, sizeof(uint32_t) * (nv > 0 ? nv : 1));
    if (nv == 0) { v->zero = 1; v->sign = 1; return 0; }
    int tie; v->d = v->sign * ucrt_round(V, nv, e0, 53, &tie); v->exact_is_tie = tie;
    int tf; v->f = v->sign * ucrt_round_f32(V, nv, e0, &tf);
    return 0;
}
/* distance in float ulps between a lane's float output and the exact value (via the correctly rounded double) */
static inline double ucrt_ulps_f(float y, const ucrt_val *v) {
    double ex = v->d; if (v->zero) ex = 0; float ref = v->f; float u = ref == 0.f ? ldexpf(1.f, -149) : fabsf(nextafterf(ref, INFINITY) - ref);
    return fabs((double)y - ex) / u;
}
#endif
