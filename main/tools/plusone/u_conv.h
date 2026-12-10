/* u_conv.h - conversion candidates for the U4 / U6 / U8 packs (docs/OZAKI-II-CONVERSION.md).
 *
 * Every candidate here writes the same pack format as u_pack.h: flags-8 .nq2, groups of 128 along a row, one IEEE
 * binary16 scale per group, offset-binary codes, decoded by up_decode_row as w' = (code - 2^(b-1)) * float(scale).
 * Readers, DTC lanes and CUDA kernels need no change. The only thing a candidate changes is which f16 scale a group
 * gets, and so which codes its weights round to.
 *
 * The idea comes from the Ozaki II paper (Mazumder, Calotoiu, Hoefler, ETH Zurich, arXiv:2609.37693): state the
 * candidate pool, test every member exactly against one stated objective, and keep the best in the pool. Here the pool
 * is per group, the objective is the group's squared weight error, and the baseline (s = absmax / qmax) is always the
 * first member, so a candidate can only replace it by being strictly better.
 *
 * Pool members (each one switched on by a field of uc_opts; all off = u_pack.h's up_quant_row, byte for byte):
 *   search   every f16 scale between win_lo and win_hi times absmax / qmax (an exhaustive scan of the binary16 values
 *            in that window). A scale that clips is used only inside the clip bound (uc_try): by default at most 1
 *            weight of 128, by at most 1/4 step beyond the end level, and only for at least 10% less error than
 *            the best scale that clips nothing.
 *   noclip   the same scan, but only over scales that keep the group's largest weight on the grid (win_lo =
 *            qmax / (qmax + 1/2)), so no weight is clipped: the outlier-safe variant of search.
 *   lattice  scales fitted to the group's occupied bf16 lattice: d = the largest power of two that divides every
 *            weight in the group (and, separately, every weight in the group's top octave), tried as d * n for the
 *            n nearest to absmax / (d * qmax), plus the power of two just above absmax / (qmax + 1/2). When the whole
 *            group sits on a lattice no finer than absmax / qmax, the group packs with zero error.
 *   neg      lets the grid use level -(qmax + 1), the offset-binary code 0 that the absmax recipe never writes (16
 *            levels at U4, 64 at U6). The decode formula already covers it. JD allowed it at U4 and U6 on 2026-12-01;
 *            it is refused at U8 (the AVX2 sign trick in the int8 lanes cannot hold -128).
 *
 * Determinism: rows are independent, every group is scanned in a fixed order, ties keep the earlier member, so the
 * output does not depend on the thread count. No mutexes, no shared writes. Pure C99 plus u_pack.h.
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#ifndef U_CONV_H
#define U_CONV_H
#include "u_pack.h"

typedef struct {
    int bits;              /* 4, 6, 8 or 12 */
    int search;            /* 1: exhaustive f16 window scan */
    int lattice;           /* 1: occupied-lattice scales */
    int neg;               /* 1: allow level -(qmax + 1); refused at 8 bits */
    int noclip;            /* 1: no member may clip the group's largest weight (scale >= absmax / (qmax + 1/2)) */
    float win_lo, win_hi;  /* scan window, as ratios of absmax / qmax */
    int clip_max_count;    /* the clip bound (see uc_try): at most this many clipped weights per group, 0 = never clip */
    float clip_max_steps;  /* and none clipped by more than this many steps beyond its end level */
    float clip_min_gain;   /* and only when it lowers the group's squared error by at least this fraction */
} uc_opts;

/* per-row counters, summed by the caller in row order (so the totals do not depend on threads either) */
typedef struct {
    uint64_t groups, changed, by_search, by_lattice, neg_groups, exact_groups, exact_base, clip_groups, clip_weights;
    double sse, sse_base;
    float clip_steps_max;  /* largest clip, in steps beyond the end level */
    float clip_rel_max;    /* largest clip as a fraction of the clipped weight, |w - w'| / |w| */
} uc_stats;

static inline void uc_defaults(uc_opts *o, int bits) {
    memset(o, 0, sizeof *o); o->bits = bits;
    /* default windows, per width: wide enough to let a clipped largest weight pay for itself, narrow enough to
     * keep the scan cheap (U4 about 560 scales, U6 about 230, U8 about 110 per group, most cut short early) */
    o->win_lo = bits == 4 ? 0.70f : bits == 6 ? 0.86f : 0.93f;
    o->win_hi = 1.02f;
    o->clip_max_count = 1; o->clip_max_steps = 0.25f; o->clip_min_gain = 0.10f;
}
static inline int uc_any(const uc_opts *o) { return o->search || o->lattice || o->neg; }
/* 0 if the options are usable; why gets a plain-words reason otherwise */
static inline int uc_check(const uc_opts *o, char *why, size_t wl) {
    if (o->bits != 4 && o->bits != 6 && o->bits != 8 && o->bits != 12 && o->bits != 16) { snprintf(why, wl, "bits must be 4, 6, 8, 12 or 16"); return -1; }
    if (o->neg && o->bits == 8) { snprintf(why, wl, "the extra negative level is refused at U8: the int8 DTC lanes' sign trick cannot hold -128"); return -1; }
    if (o->clip_max_count < 0 || o->clip_max_count > UP_G || !(o->clip_max_steps >= 0.f) || !(o->clip_min_gain >= 0.f && o->clip_min_gain < 1.f)) { snprintf(why, wl, "clip bound must satisfy 0 <= count <= 128, steps >= 0, 0 <= gain < 1"); return -1; }
    if (o->search && !(o->win_lo > 0.f && o->win_lo <= 1.f && o->win_hi >= 1.f && o->win_hi <= 2.f)) { snprintf(why, wl, "window must satisfy 0 < lo <= 1 <= hi <= 2"); return -1; }
    return 0;
}
/* parse a recipe name: absmax, search, lattice, neg and '+' joins, e.g. "search+lattice" */
static inline int uc_parse(uc_opts *o, int bits, const char *s, char *why, size_t wl) {
    uc_defaults(o, bits); char buf[128]; snprintf(buf, sizeof buf, "%s", s);
    for (char *t = buf, *nx; t && *t; t = nx) {
        nx = strchr(t, '+'); if (nx) *nx++ = 0;
        if (!strcmp(t, "absmax")) {} else if (!strcmp(t, "search")) o->search = 1; else if (!strcmp(t, "lattice")) o->lattice = 1;
        else if (!strcmp(t, "neg")) o->neg = 1;
        else if (!strcmp(t, "noclip")) { o->search = 1; o->noclip = 1; o->clip_max_count = 0; o->win_lo = (float)up_qmax(bits) / ((float)up_qmax(bits) + 0.5f); }
        else { snprintf(why, wl, "unknown recipe part '%s' (absmax, search, noclip, lattice, neg)", t); return -1; }
    }
    return uc_check(o, why, wl);
}
static inline void uc_name(const uc_opts *o, char *out, size_t n) {
    if (!uc_any(o)) { snprintf(out, n, "absmax"); return; }
    int nc = o->noclip;
    snprintf(out, n, "%s%s%s%s%s", o->search ? (nc ? "noclip" : "search") : "", o->search && (o->lattice || o->neg) ? "+" : "", o->lattice ? "lattice" : "", o->lattice && o->neg ? "+" : "", o->neg ? "neg" : "");
}

/* exponent e with |w| = odd * 2^e, for a finite nonzero fp32 (bf16 inputs are exact in fp32) */
static inline int uc_lat_exp(float w) {
    uint32_t x; memcpy(&x, &w, 4); uint32_t E = (x >> 23) & 255u, M = x & 0x7fffffu; uint32_t mant = E ? (M | 0x800000u) : M; int base = E ? (int)E - 150 : -149;
    int tz = 0; while (!(mant & 1u)) { mant >>= 1; tz++; } return base + tz;
}
/* squared error of one group on scale sd with levels lo..hi; stops early once it reaches stop. Blocks of 16 in fp32
 * (exact here: each difference is a difference of two floats near each other), summed into a double per block. */
/* round to nearest even, then clamp to [lo, hi]. For |x| < 2^22, (x + 1.5 * 2^23) - 1.5 * 2^23 is exactly rintf(x) in the
 * default rounding mode; beyond that the value is far outside every clamp range and keeps its sign, so after the clamp
 * the result equals clamp(rintf(x)) for every input. It vectorises where the rintf call does not (no SSE4.1 at -O2). */
static inline float uc_rclamp(float x, float lo, float hi) {
    const float M = 12582912.0f;
    float q = (x + M) - M; q = q > hi ? hi : q; q = q < lo ? lo : q; return q;
}
/* the baseline's own error, rounding by division exactly as up_quant_row */
static inline double uc_sse_div(const float *w, int n, float sd, int lo, int hi) {
    double e = 0; for (int k = 0; k < n; k++) { float q = uc_rclamp(w[k] / sd, (float)lo, (float)hi); double d = (double)w[k] - (double)(q * sd); e += d * d; } return e;
}
/* a candidate's error; candidates round w * (1 / sd) (cheaper, and the encode below uses the same rule) */
static inline double uc_sse(const float *w, int n, float sd, int lo, int hi, double stop) {
    double e = 0; const float fl = (float)lo, fh = (float)hi, inv = 1.0f / sd;
    for (int k0 = 0; k0 < n; k0 += 16) {
        int kn = n - k0 < 16 ? n - k0 : 16; float d[16];
        for (int k = 0; k < kn; k++) { float q = uc_rclamp(w[k0 + k] * inv, fl, fh); d[k] = w[k0 + k] - q * sd; }
        double eb = 0; for (int k = 0; k < kn; k++) eb += (double)d[k] * d[k];
        e += eb; if (e >= stop) return e;
    }
    return e;
}
/* write one group; base = 1 rounds w / sd exactly as up_quant_row does, base = 0 rounds w * (1 / sd) as uc_sse does */
static inline void uc_put_group(int b, uint8_t *gp, const float *w, int n, float sd, int lo, int hi, int zs, int base) {
    int off = up_off(b); const float inv = zs ? 0.f : 1.0f / sd;
    for (int k = 0; k < UP_G; k++) {
        int qi = 0;
        if (k < n && !zs) qi = (int)uc_rclamp(base ? w[k] / sd : w[k] * inv, (float)lo, (float)hi);
        up_put(b, gp, k, (unsigned)(qi + off));
    }
}
#define UC_SRC_BASE 0
#define UC_SRC_SEARCH 1
#define UC_SRC_LATTICE 2
/* The clip bound. A weight is clipped when the clamp moves it: |w / sd - q| > 1/2 (an unclipped weight is always
 * within half a step). A candidate scale that clips is allowed only if, in its group,
 *   1. at most clip_max_count weights are clipped (default 1 of 128: the group's largest weight on that side
 *      of the grid, which with neg is the largest positive or the most negative weight),
 *   2. no weight is clipped by more than clip_max_steps steps beyond its end level (default 1/4, so the clipped
 *      weight's error is at most 3/4 of a step, against at most 1/2 step for every other weight), and
 *   3. it lowers the group's squared error by at least clip_min_gain (default 10%) against the best candidate
 *      that clips nothing; otherwise the unclipped one is kept.
 * The cap is deliberately tight (JD, 2026-12-01 12:39 PM ET: over-clipping can cost accuracy, so clip only when it
 * clearly lowers the error, and cap the clipped magnitude and fraction).
 * This is JD's rule of 2026-12-01: clipping the largest weight is avoided, allowed only when necessary, and bounded.
 * noclip sets clip_max_count = 0. The counts land in uc_stats (groups, weights, largest clip in steps). */
typedef struct { double enc, ec; uint16_t hnc, hc; int snc, sc, lnc, lc, cc; float cm, cr; } uc_best;
static inline void uc_best_init(uc_best *B, uint16_t h0, double e0, int lo0) {
    B->enc = e0; B->hnc = h0; B->snc = UC_SRC_BASE; B->lnc = lo0; B->ec = INFINITY; B->hc = 0; B->sc = UC_SRC_BASE; B->lc = lo0; B->cc = 0; B->cm = 0.f; B->cr = 0.f;
}
/* clipped weights of one group on scale sd (same rounding as the encode); returns the count, mx gets the largest clip */
static inline int uc_clip_count(const float *w, int n, float sd, int lo, int hi, float *mx, float *rel) {
    const float inv = 1.0f / sd; int c = 0; float m = 0.f, r = 0.f;
    for (int k = 0; k < n; k++) { float x = w[k] * inv, q = uc_rclamp(x, (float)lo, (float)hi), d = fabsf(x - q);
        if (d > 0.5f) { c++; if (d - 0.5f > m) m = d - 0.5f; float rr = d / fabsf(x); if (rr > r) r = rr; } }
    *mx = m; *rel = r; return c;
}
static inline void uc_try(const uc_opts *o, const float *s0, int n, float sd, uint16_t h, int lo, int qmax, float pm, float nm, int srcv, uc_best *B) {
    const float inv = 1.0f / sd; float xp = pm * inv, xn = nm * inv;
    int clips = xp > (float)qmax + 0.5f || xn > (float)(-lo) + 0.5f;
    if (!clips) { double e = uc_sse(s0, n, sd, lo, qmax, B->enc); if (e < B->enc) { B->enc = e; B->hnc = h; B->snc = srcv; B->lnc = lo; } return; }
    if (o->clip_max_count <= 0) return;
    if (xp - (float)qmax - 0.5f > o->clip_max_steps || xn - (float)(-lo) - 0.5f > o->clip_max_steps) return;
    double e = uc_sse(s0, n, sd, lo, qmax, B->ec); if (!(e < B->ec)) return;
    float mx, rel; int c = uc_clip_count(s0, n, sd, lo, qmax, &mx, &rel);
    if (c > o->clip_max_count || mx > o->clip_max_steps) return;
    B->ec = e; B->hc = h; B->sc = srcv; B->lc = lo; B->cc = c; B->cm = mx; B->cr = rel;
}
/* A precomputed answer for one group, from the CUDA lane (accel/src/gc_cuda.h, gc_kernels.cu): the two winners
 * of the search below, the best scale that clips nothing (hnc, snc; snc = UC_SRC_BASE keeps the baseline) and
 * the best scale inside the clip bound (hc, sc, present when flags has UC_PICK_CLIP). uc_from_pick rebuilds
 * their errors and clip counts with uc_sse and uc_clip_count, and the group is finished by the same lines as
 * the search, so the codes, scales and stats are the search's own. A winner that the search accepted was summed
 * to the end (it was below the stop), so uc_sse with no stop returns the same double. UC_PICK_CPU: the lane
 * could not settle this group, so the search runs here. */
typedef struct { uint16_t hnc, hc; uint8_t snc, sc, flags, pad; } uc_pick;
#define UC_PICK_CLIP 1
#define UC_PICK_CPU 2
static inline void uc_from_pick(const float *s0, int n, int lo, int qmax, const uc_pick *P, uc_best *B) {
    /* The search never proposes a half of 0 or above 0x7bff (uc_search clamps hh; the lattice path
     * rejects h > 0x7bff), so a pick carrying one is not a search winner: leave that half at the
     * caller's baseline instead of feeding a zero / Inf / NaN scale into uc_sse and uc_put_group. */
    if (P->snc != UC_SRC_BASE && P->hnc >= 1 && P->hnc <= 0x7bff) { B->hnc = P->hnc; B->snc = P->snc; B->lnc = lo; B->enc = uc_sse(s0, n, up_h2f(P->hnc), lo, qmax, INFINITY); }
    if ((P->flags & UC_PICK_CLIP) && P->hc >= 1 && P->hc <= 0x7bff) { float sd = up_h2f(P->hc); B->hc = P->hc; B->sc = P->sc; B->lc = lo; B->ec = uc_sse(s0, n, sd, lo, qmax, INFINITY); B->cc = uc_clip_count(s0, n, sd, lo, qmax, &B->cm, &B->cr); }
}
/* the search proper: every candidate of the options' pool, tried in a fixed order on B (the CUDA lane finds the
 * same two winners, gc_kernels.cu; the parity test checks them against this function) */
static inline void uc_search(const uc_opts *o, const float *s0, int n, float m, float pm, float nm, float s, uint16_t h0, int lo_n, int qmax, uc_best *B) {
    if (o->search) {
        float slo = s * o->win_lo, shi = s * o->win_hi;
        if (o->clip_max_count > 0) {   /* no scale below this can stay inside the clip bound, so the scan starts there */
            float L = fmaxf(pm / ((float)qmax + 0.5f + o->clip_max_steps), nm / ((float)(-lo_n) + 0.5f + o->clip_max_steps)) * 0.999f;
            if (L > slo) slo = L;
        } else slo = fmaxf(pm / ((float)qmax + 0.5f), nm / ((float)(-lo_n) + 0.5f)) * 0.999f;   /* noclip: every scale that clips nothing */
        uint16_t hl = up_f2h(slo), hh = up_f2h(shi);
        if (hl < 1) hl = 1; if (hh > 0x7bffu) hh = 0x7bffu;
        for (uint32_t h = hl; h <= hh; h++) {
            if (h == h0 && lo_n == -qmax) continue;
            uc_try(o, s0, n, up_h2f((uint16_t)h), (uint16_t)h, lo_n, qmax, pm, nm, UC_SRC_SEARCH, B);
        }
    }
    if (o->lattice) {
        int ea = 1 << 30, et = 1 << 30; float half = m * 0.5f;
        for (int k = 0; k < n; k++) if (s0[k] != 0.f) { int e = uc_lat_exp(s0[k]); if (e < ea) ea = e; if (fabsf(s0[k]) >= half && e < et) et = e; }
        float cand[8]; int nc = 0;
        { float v = m / ((float)qmax + 0.5f); int e; float f = frexpf(v, &e); cand[nc++] = f == 0.5f ? v : ldexpf(1.f, e); }   /* the power of two at or just above v, exactly (no libm log) */
        int dexp[2] = {ea, et};
        for (int di = 0; di < 2; di++) {
            if (dexp[di] > 127 || dexp[di] < -149) continue; double d = ldexp(1.0, dexp[di]);
            double n0 = ceil((double)m / (d * ((double)qmax + 0.5))); if (n0 < 1) n0 = 1;
            for (int j = -1; j <= 1 && nc < 8; j++) { double nn = n0 + j; if (nn >= 1 && nn < 4096) cand[nc++] = (float)(d * nn); }
        }
        for (int c = 0; c < nc; c++) {
            uint16_t h = up_f2h(cand[c]); float sd = up_h2f(h); if (!(sd > 0.f) || sd != cand[c] || h > 0x7bffu) continue;   /* only scales f16 holds exactly stay on the lattice */
            uc_try(o, s0, n, sd, h, lo_n, qmax, pm, nm, UC_SRC_LATTICE, B);
        }
    }
    if (o->neg && !o->search) {   /* neg alone: the scale that puts the most negative weight on -(qmax + 1) */
        float sn = fmaxf(pm / (float)qmax, nm / (float)(qmax + 1)); uint16_t h = up_f2h(sn); float sd = up_h2f(h);
        if (sd > 0.f && h <= 0x7bffu) uc_try(o, s0, n, sd, h, lo_n, qmax, pm, nm, UC_SRC_SEARCH, B);
    }
}
/* Quantize one row with the options' pool. Same arguments as up_quant_row; st may be NULL. pk: NULL, or one
 * uc_pick per group of the row (the CUDA lane). */
static inline void uc_quant_row_pk(const uc_opts *o, const float *w, int cols, uint8_t *codes, uint16_t *scales, uc_stats *st, const uc_pick *pk) {
    int b = o->bits, NG = (cols + UP_G - 1) / UP_G, qmax = up_qmax(b), GB = up_gbytes(b);
    if (!uc_any(o)) {
        up_quant_row(w, cols, b, codes, scales);
        if (st) for (int gi = 0; gi < NG; gi++) {
            const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float sd = up_h2f(scales[gi]);
            double e = sd > 0.f ? uc_sse_div(s0, n, sd, -qmax, qmax) : 0; if (!(sd > 0.f)) for (int k = 0; k < n; k++) e += (double)s0[k] * s0[k];
            st->groups++; st->sse += e; st->sse_base += e; if (e == 0) { st->exact_groups++; st->exact_base++; }
        }
        return;
    }
    memset(codes, 0, (size_t)NG * GB);
    int lo_n = o->neg ? -(qmax + 1) : -qmax;
    for (int gi = 0; gi < NG; gi++) {
        const float *s0 = w + (size_t)gi * UP_G; int n = gi * UP_G + UP_G <= cols ? UP_G : cols - gi * UP_G; float m = 0.f, pm = 0.f, nm = 0.f;
        for (int k = 0; k < n; k++) { float a = fabsf(s0[k]); if (a > m) m = a; if (s0[k] > pm) pm = s0[k]; if (-s0[k] > nm) nm = -s0[k]; }
        /* member 0: the baseline, exactly as up_quant_row */
        float s = m > 0.f ? m / (float)qmax : 1.f; uint16_t h0 = up_f2h(s); float sd0 = up_h2f(h0); int zs0 = !(sd0 > 0.f);
        uint8_t *gp = codes + (size_t)gi * GB;
        double e0 = 0; if (zs0) { for (int k = 0; k < n; k++) e0 += (double)s0[k] * s0[k]; } else e0 = uc_sse_div(s0, n, sd0, -qmax, qmax);
        if (st) { st->groups++; st->sse_base += e0; if (e0 == 0) st->exact_base++; }
        if (m == 0.f) { scales[gi] = h0; uc_put_group(b, gp, s0, n, sd0, -qmax, qmax, 0, 1); if (st) st->exact_groups++; continue; }
        uc_best B; uc_best_init(&B, h0, e0, -qmax);
        if (pk && !(pk[gi].flags & UC_PICK_CPU)) uc_from_pick(s0, n, lo_n, qmax, &pk[gi], &B);
        else uc_search(o, s0, n, m, pm, nm, s, h0, lo_n, qmax, &B);
        /* clipping only when necessary: a clipped candidate wins only if it beats the best unclipped one by clip_min_gain */
        int useclip = B.ec < B.enc * (1.0 - (double)o->clip_min_gain);
        uint16_t hb = useclip ? B.hc : B.hnc; int src = useclip ? B.sc : B.snc, lob = useclip ? B.lc : B.lnc; double eb = useclip ? B.ec : B.enc;
        if (src == UC_SRC_BASE) { scales[gi] = zs0 ? (uint16_t)0 : h0; uc_put_group(b, gp, s0, n, sd0, -qmax, qmax, zs0, 1); }
        else { scales[gi] = hb; uc_put_group(b, gp, s0, n, up_h2f(hb), lob, qmax, 0, 0); }
        if (st) {
            st->sse += eb; if (eb == 0) st->exact_groups++;
            if (src != UC_SRC_BASE) { st->changed++; if (src == UC_SRC_SEARCH) st->by_search++; else st->by_lattice++; }
            if (src != UC_SRC_BASE && lob < -qmax) { for (int k = 0; k < n; k++) if (up_get(b, gp, k) == 0u) { st->neg_groups++; break; } }
            if (useclip) { st->clip_groups++; st->clip_weights += (uint64_t)B.cc; if (B.cm > st->clip_steps_max) st->clip_steps_max = B.cm; if (B.cr > st->clip_rel_max) st->clip_rel_max = B.cr; }
        }
    }
}
static inline void uc_quant_row(const uc_opts *o, const float *w, int cols, uint8_t *codes, uint16_t *scales, uc_stats *st) { uc_quant_row_pk(o, w, cols, codes, scales, st, NULL); }
static inline void uc_stats_add(uc_stats *a, const uc_stats *b) {
    a->groups += b->groups; a->changed += b->changed; a->by_search += b->by_search; a->by_lattice += b->by_lattice; a->neg_groups += b->neg_groups;
    a->exact_groups += b->exact_groups; a->exact_base += b->exact_base; a->sse += b->sse; a->sse_base += b->sse_base;
    a->clip_groups += b->clip_groups; a->clip_weights += b->clip_weights; if (b->clip_steps_max > a->clip_steps_max) a->clip_steps_max = b->clip_steps_max; if (b->clip_rel_max > a->clip_rel_max) a->clip_rel_max = b->clip_rel_max;
}

/* ---- occupied-lattice measurement (memo 2.6, question 5), per tensor ---- */
typedef struct {
    uint64_t n, zeros, mant[128];   /* histogram of the 7 explicit bf16 mantissa bits */
    uint64_t lowz[8];               /* weights whose low k explicit mantissa bits are all zero, k = 0..7 */
    uint64_t groups, grp_on_grid[3]; /* groups whose whole occupied lattice fits the U4 / U6 / U8 grid exactly (m / d <= qmax) */
} uc_lat;
static inline void uc_lat_row(uc_lat *L, const float *w, int cols) {
    static const int qm[3] = {7, 31, 127};
    for (int k = 0; k < cols; k++) {
        uint32_t x; memcpy(&x, &w[k], 4); L->n++; if ((x & 0x7fffffffu) == 0) { L->zeros++; continue; }
        uint32_t m7 = (x >> 16) & 127u; L->mant[m7]++;
        for (int z = 0; z < 8; z++) if ((m7 & ((1u << z) - 1u)) == 0) L->lowz[z]++;
    }
    for (int g0 = 0; g0 < cols; g0 += UP_G) {
        int n = g0 + UP_G <= cols ? UP_G : cols - g0; float m = 0.f; int ea = 1 << 30;
        for (int k = 0; k < n; k++) { float a = fabsf(w[g0 + k]); if (a > m) m = a; if (a != 0.f) { int e = uc_lat_exp(a); if (e < ea) ea = e; } }
        L->groups++; if (m == 0.f) { for (int i = 0; i < 3; i++) L->grp_on_grid[i]++; continue; }
        double r = (double)m / ldexp(1.0, ea); for (int i = 0; i < 3; i++) if (r <= qm[i]) L->grp_on_grid[i]++;
    }
}
static inline int uc_lat_occupied(const uc_lat *L) { int c = 0; for (int i = 0; i < 128; i++) if (L->mant[i]) c++; return c; }
static inline double uc_lat_entropy(const uc_lat *L) {
    double t = 0, h = 0; for (int i = 0; i < 128; i++) t += (double)L->mant[i]; if (t <= 0) return 0;
    for (int i = 0; i < 128; i++) if (L->mant[i]) { double p = L->mant[i] / t; h -= p * log2(p); } return h;
}
#endif
