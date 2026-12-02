/* gc_kernels.cu - CUDA kernels for the Ozaki II scale search (tools/plusone/u_conv.h, nq2_uconv;
 * tools/plusone/o2mid/pk_mconv.c). Compiled at run time by NVRTC from the string in gc_kernels_cuda.h
 * (generated from this file by accel/tools/cu2h.c), with --fmad=false --ftz=false --prec-div=true.
 *
 * What a kernel decides, and why it is the CPU's answer.
 * For one 128-weight group the CPU walks a fixed list of candidate scales and keeps
 *   - the unclipped winner: start from the baseline (its error e0), replace on a strictly smaller error;
 *   - the clipped winner: among the candidates that pass the clip bound, replace on a strictly smaller error.
 * Each error is a double sum in a fixed order. The early stop in uc_sse / score never changes a decision (a
 * candidate that stops early is >= the best and is rejected either way), and the clip count is only a
 * filter, so both winners are exactly the lexicographic minimum of (error, position in the list) over their
 * class, the baseline taking position -1. That is what the kernel computes, without the order:
 *   1. every candidate's error is screened in fp32 (the same fp32 differences d_k as the CPU, then sum of
 *      d_k^2 in fp32) and turned into a guaranteed interval [lo, hi] that contains the CPU's double value
 *      (relative bound EPS = 136 * 2^-22, absolute A = 136 * 2^-140, applied with directed rounding);
 *   2. U = the smallest hi seen so far in a class is an upper bound of that class's minimum, so any candidate
 *      with lo > U can never be the winner: it is dropped (also part-way, on a partial sum, which only grows);
 *   3. the candidates still standing with lo <= U are kept in a short list; when the list ends with one
 *      entry it is the winner (the true minimum always stays in it); with more than one, those entries are
 *      recomputed exactly as the CPU computes them (double, same order, round to nearest) and the
 *      lexicographic minimum is taken;
 *   4. anything the kernel cannot settle (a list longer than GC_LIST, a non-finite fp32 sum) is flagged
 *      GC_CPU and the host runs the CPU search for that group.
 * The host then rebuilds the errors of the two winners with the CPU's own code and finishes the group with
 * the CPU's own encoder, so packs, stats and logs come from the same lines as the CPU path.
 * All fp32 / fp64 operations that matter are written as explicit _rn intrinsics so no contraction or
 * reassociation can change them. Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define GC_WPB 4          /* warps per block: one group per warp */
#define GC_LIST 32        /* contender list length per class before the group goes to the CPU */
#define GC_CLIP 1         /* pick flag: a clipped candidate passed the bound */
#define GC_CPU 2          /* pick flag: the host must run the CPU search for this group */
#define GC_SRC_BASE 0
#define GC_SRC_SEARCH 1
#define GC_SRC_LATTICE 2

struct gc_pick { u16 hnc, hc; unsigned char snc, sc, flags, pad; };

/* telemetry slots (gc_cuda.h) */
#define T_GROUPS 0
#define T_CANDS 1
#define T_BLOCKS 2
#define T_EXACT 3
#define T_CPU 4
#define T_NT 5

__device__ __forceinline__ float bits_f(u32 u) { return __uint_as_float(u); }
__device__ __forceinline__ u32 f_bits(float f) { return __float_as_uint(f); }

/* u_pack.h up_f2h / pk1.h pk_f2h, integer for integer */
__device__ u16 f2h(float f)
{
    u32 x = f_bits(f); u32 s = (x >> 16) & 0x8000u; int e = (int)((x >> 23) & 255) - 127 + 15; u32 m = x & 0x7fffffu;
    if (((x >> 23) & 255) == 255) return (u16)(s | 0x7c00u | (m ? 0x200u : 0));
    if (e <= 0) {
        if (e < -10) return (u16)s;
        m |= 0x800000u; int sh = 14 - e; u32 hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) hm++;
        return (u16)(s | hm);
    }
    if (e >= 31) return (u16)(s | 0x7bffu);   /* saturate overflow of a finite value */
    u32 hm = m >> 13, rem = m & 0x1fffu; u32 h = s | ((u32)e << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) h++;
    return (u16)h;
}
/* up_h2f: the same values, built from bits (every binary16 value is exact in fp32) */
__device__ float h2f(u16 h)
{
    u32 s = (u32)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return bits_f(f_bits(__fmul_rn((float)m, 5.9604644775390625e-8f)) | s);   /* m * 2^-24, exact */
    if (e == 31) return bits_f(s | 0x7f800000u | (m << 13));
    return bits_f(s | ((e + 112u) << 23) | (m << 13));
}
/* u_conv.h uc_rclamp */
__device__ __forceinline__ float rclamp(float x, float lo, float hi)
{
    const float M = 12582912.0f;
    float q = __fsub_rn(__fadd_rn(x, M), M); q = q > hi ? hi : q; q = q < lo ? lo : q; return q;
}
/* u_conv.h uc_lat_exp */
__device__ __forceinline__ int lat_exp(float w)
{
    u32 x = f_bits(w); u32 E = (x >> 23) & 255u, M = x & 0x7fffffu; u32 mant = E ? (M | 0x800000u) : M; int base = E ? (int)E - 150 : -149;
    return base + (__ffs((int)mant) - 1);
}

/* guaranteed bounds of the CPU's double error from an fp32 sum f of at most 128 fp32 squares */
#define GC_ONEM (1.0 - 136.0 / 4194304.0)
#define GC_ONEP (1.0 + 136.0 / 4194304.0)
#define GC_ABS (136.0 * 7.174648137343064e-43)   /* 136 * 2^-140 */
__device__ __forceinline__ double lo_of(float f) { return __dsub_rd(__dmul_rd((double)f, GC_ONEM), GC_ABS); }
__device__ __forceinline__ double hi_of(float f) { return __dadd_ru(__dmul_ru((double)f, GC_ONEP), GC_ABS); }

__device__ __forceinline__ float wmaxf(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ int wmini(int v) { for (int o = 16; o; o >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ double wmind(double v) { for (int o = 16; o; o >>= 1) v = fmin(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ float wsumf(float v) { for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }

/* The format, for P (pk_mconv) mode */
struct gc_pfmt { int nval; float top, bot, est, inv_unit, vtop; };

/* level of x on the grid: U mode clamp(rint(x)) to [lo, hi]; P mode pk_mconv near_val */
template <int P>
__device__ __forceinline__ float level(float x, float flo, float fhi, const float *sv, int nval)
{
    if (!P) return rclamp(x, flo, fhi);
    int lo = 0, hi = nval;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (sv[mid] > x) hi = mid; else lo = mid + 1; }
    if (lo == 0) return sv[0];
    if (lo == nval) return sv[nval - 1];
    float a = sv[lo - 1], b = sv[lo];
    return (__fsub_rn(x, a) <= __fsub_rn(b, x)) ? a : b;
}

/* per-warp shared state */
struct gc_warp {
    float w[128];
    float lsd[9]; u16 lh[9]; int lok[9];   /* lattice candidates (8) and the neg-alone candidate */
    int li[2][2 * GC_LIST]; double ll[2][2 * GC_LIST], lh2[2][2 * GC_LIST];
};

struct gc_args {
    const void *w; int bf16; int rows, cols, NG;
    int qmax, lo_n, search, lattice, neg_alone, clip_n; float clip_s, win_lo, win_hi;   /* U mode */
    const u16 *h0p; gc_pfmt F;                                                           /* P mode */
    gc_pick *out; u64 *tele;
};

/* The candidate at position idx: scale sd (the step the codes multiply: U sd, P qf), its f16 bits, its source
 * (GC_SRC_*), ok = 0 when the CPU would not try it. Positions: search 0..Ns-1, lattice Ns..Ns+7, neg-alone
 * Ns+8. Position -1 is the baseline. */
template <int P>
__device__ __forceinline__ void cand(const gc_args &a, const gc_warp &S, int idx, int Ns, u32 hl, u16 h0,
                                     float *sd, u16 *h, int *src, int *ok)
{
    if (idx < 0) { *h = h0; *sd = P ? __fmul_rn(h2f(h0), a.F.inv_unit) : h2f(h0); *src = GC_SRC_BASE; *ok = 1; return; }
    if (idx < Ns) {
        u16 hh = (u16)(hl + (u32)idx); *h = hh; *src = GC_SRC_SEARCH;
        if (P) { *ok = hh != h0; *sd = __fmul_rn(h2f(hh), a.F.inv_unit); }
        else { *ok = !(hh == h0 && a.lo_n == -a.qmax); *sd = h2f(hh); }
        return;
    }
    int j = idx - Ns;
    *h = S.lh[j]; *sd = S.lsd[j]; *ok = S.lok[j]; *src = j < 8 ? GC_SRC_LATTICE : GC_SRC_SEARCH;
}

/* exact CPU error of a candidate (u_conv.h uc_sse / pk_mconv score: fp32 d, double per block of 16), or of the
 * U-mode baseline (uc_sse_div, or the plain sum of squares when the f16 scale is zero) */
template <int P>
__device__ double exact_err(const gc_args &a, const gc_warp &S, const float *sv, int n, int idx, float sd, int zs0)
{
    if (!P && idx < 0) {
        double e = 0;
        if (zs0) { for (int k = 0; k < n; k++) e = __dadd_rn(e, __dmul_rn((double)S.w[k], (double)S.w[k])); return e; }
        for (int k = 0; k < n; k++) {
            float q = rclamp(__fdiv_rn(S.w[k], sd), (float)-a.qmax, (float)a.qmax);
            double d = __dsub_rn((double)S.w[k], (double)__fmul_rn(q, sd)); e = __dadd_rn(e, __dmul_rn(d, d));
        }
        return e;
    }
    const float inv = __fdiv_rn(1.0f, sd); const int lo = idx < 0 ? -a.qmax : a.lo_n;
    const float flo = (float)lo, fhi = (float)a.qmax; double e = 0;
    for (int k0 = 0; k0 < n; k0 += 16) {
        int kn = n - k0 < 16 ? n - k0 : 16; double eb = 0;
        for (int k = 0; k < kn; k++) {
            float wk = S.w[k0 + k], v = level<P>(__fmul_rn(wk, inv), flo, fhi, sv, a.F.nval);
            float d = __fsub_rn(wk, __fmul_rn(v, sd)); eb = __dadd_rn(eb, __dmul_rn((double)d, (double)d));
        }
        e = __dadd_rn(e, eb);
    }
    return e;
}

template <int P>
__device__ void run_group(const gc_args &a, gc_warp &S, const float *sv, u64 *tl)
{
    const int lane = threadIdx.x & 31;
    const u64 g = (u64)blockIdx.x * GC_WPB + (threadIdx.x >> 5);
    if (g >= (u64)a.rows * a.NG) return;
    const int row = (int)(g / a.NG), gi = (int)(g % a.NG);
    const int n = gi * 128 + 128 <= a.cols ? 128 : a.cols - gi * 128;
    const size_t base = (size_t)row * a.cols + (size_t)gi * 128;
    for (int k = lane; k < 128; k += 32) {
        float v = 0.f;
        if (k < n) v = a.bf16 ? bits_f((u32)((const u16 *)a.w)[base + k] << 16) : ((const float *)a.w)[base + k];
        S.w[k] = v;
    }
    __syncwarp();
    float m = 0.f, pm = 0.f, nm = 0.f;
    for (int k = lane; k < n; k += 32) { float x = S.w[k]; m = fmaxf(m, fabsf(x)); pm = fmaxf(pm, x); nm = fmaxf(nm, -x); }
    m = wmaxf(m); pm = wmaxf(pm); nm = wmaxf(nm);
    gc_pick pk; pk.hnc = 0; pk.hc = 0; pk.snc = GC_SRC_BASE; pk.sc = 0; pk.flags = 0; pk.pad = 0;
    if (lane == 0) tl[T_GROUPS]++;
    u16 h0; int zs0 = 0;
    if (P) { h0 = a.h0p[g]; if (!(h2f(h0) > 0.f) || m == 0.f) { if (lane == 0) a.out[g] = pk; return; } }
    else {
        if (m == 0.f) { if (lane == 0) a.out[g] = pk; return; }
        h0 = f2h(__fdiv_rn(m, (float)a.qmax)); zs0 = !(h2f(h0) > 0.f);
    }
    pk.hnc = h0;
    /* the search window, exactly as the CPU computes it */
    u32 hl = 1, hh = 0;
    if (P) {
        float s = __fdiv_rn(m, a.F.vtop), slo = __fmul_rn(s, a.win_lo), shi = __fmul_rn(s, a.win_hi);
        float L = __fmul_rn(__fdiv_rn(m, __fmul_rn(__fadd_rn(a.F.top, __fmul_rn(a.F.est, __fadd_rn(0.5f, a.clip_n > 0 ? a.clip_s : 0.f))), a.F.inv_unit)), 0.999f);
        if (L > slo) slo = L;
        hl = f2h(slo); hh = f2h(shi);
    } else if (a.search) {
        float s = __fdiv_rn(m, (float)a.qmax), slo = __fmul_rn(s, a.win_lo), shi = __fmul_rn(s, a.win_hi);
        if (a.clip_n > 0) {
            float L = __fmul_rn(fmaxf(__fdiv_rn(pm, __fadd_rn(__fadd_rn((float)a.qmax, 0.5f), a.clip_s)), __fdiv_rn(nm, __fadd_rn(__fadd_rn((float)(-a.lo_n), 0.5f), a.clip_s))), 0.999f);
            if (L > slo) slo = L;
        } else slo = __fmul_rn(fmaxf(__fdiv_rn(pm, __fadd_rn((float)a.qmax, 0.5f)), __fdiv_rn(nm, __fadd_rn((float)(-a.lo_n), 0.5f))), 0.999f);
        hl = f2h(slo); hh = f2h(shi);
    }
    if (P || a.search) { if (hl < 1) hl = 1; if (hh > 0x7bffu) hh = 0x7bffu; }
    const int Ns = (P || a.search) && hh >= hl ? (int)(hh - hl + 1) : 0;
    int Nc = Ns;
    if (!P) {
        if (lane < 9) S.lok[lane] = 0;
        __syncwarp();
        if (a.lattice) {
            int ea = 1 << 30, et = 1 << 30; float half = __fmul_rn(m, 0.5f);
            for (int k = lane; k < n; k += 32) { float x = S.w[k]; if (x != 0.f) { int e = lat_exp(x); ea = min(ea, e); if (fabsf(x) >= half) et = min(et, e); } }
            ea = wmini(ea); et = wmini(et);
            if (lane == 0) {
                float cl[8]; int nc = 0;
                { float v = __fdiv_rn(m, __fadd_rn((float)a.qmax, 0.5f)); int e; float f = frexpf(v, &e); cl[nc++] = f == 0.5f ? v : ldexpf(1.f, e); }
                int dexp[2] = {ea, et};
                for (int di = 0; di < 2; di++) {
                    if (dexp[di] > 127 || dexp[di] < -149) continue;
                    double d = ldexp(1.0, dexp[di]);
                    double n0 = ceil(__ddiv_rn((double)m, __dmul_rn(d, __dadd_rn((double)a.qmax, 0.5)))); if (n0 < 1) n0 = 1;
                    for (int j = -1; j <= 1 && nc < 8; j++) { double nn = __dadd_rn(n0, (double)j); if (nn >= 1 && nn < 4096) cl[nc++] = __double2float_rn(__dmul_rn(d, nn)); }
                }
                for (int c = 0; c < nc; c++) {
                    u16 h = f2h(cl[c]); float sd = h2f(h);
                    S.lh[c] = h; S.lsd[c] = sd; S.lok[c] = (sd > 0.f) && sd == cl[c] && h <= 0x7bffu;
                }
            }
        }
        if (a.neg_alone && lane == 0) {
            float sn = fmaxf(__fdiv_rn(pm, (float)a.qmax), __fdiv_rn(nm, (float)(a.qmax + 1))); u16 h = f2h(sn); float sd = h2f(h);
            S.lh[8] = h; S.lsd[8] = sd; S.lok[8] = sd > 0.f && h <= 0x7bffu;
        }
        __syncwarp();
        if (a.lattice || a.neg_alone) Nc = Ns + 9;
    }
    const float flo = P ? 0.f : (float)a.lo_n, fhi = P ? 0.f : (float)a.qmax;
    /* the baseline, position -1, in the unclipped list (U mode: the division rule; P mode: score at h0) */
    double Unc, Uc = __longlong_as_double(0x7ff0000000000000ll);
    int cnt[2] = {0, 0}; int cpu = 0;
    {
        float f = 0.f;
        if (P) {
            float sd = __fmul_rn(h2f(h0), a.F.inv_unit), inv = __fdiv_rn(1.0f, sd);
            for (int k = lane; k < n; k += 32) { float wk = S.w[k], v = level<1>(__fmul_rn(wk, inv), 0.f, 0.f, sv, a.F.nval); float d = __fsub_rn(wk, __fmul_rn(v, sd)); f = __fadd_rn(f, __fmul_rn(d, d)); }
        } else {
            float sd = h2f(h0);
            for (int k = lane; k < n; k += 32) {
                float wk = S.w[k], d = wk;
                if (!zs0) { float q = rclamp(__fdiv_rn(wk, sd), (float)-a.qmax, (float)a.qmax); d = __fsub_rn(wk, __fmul_rn(q, sd)); }
                f = __fadd_rn(f, __fmul_rn(d, d));
            }
        }
        f = wsumf(f);
        if (!isfinite(f)) cpu = 1;
        Unc = hi_of(f);
        if (lane == 0) { S.li[0][0] = -1; S.ll[0][0] = lo_of(f); S.lh2[0][0] = Unc; }
        cnt[0] = 1;
    }
    __syncwarp();
    u64 t_c = 0, t_b = 0;
    for (int r0 = 0; r0 < Nc && !cpu; r0 += 32) {
        const int idx = r0 + lane;
        int cls = 0; float sd = 1.f; u16 h = 0; int src = 0, ok = 0;
        if (idx < Nc) cand<P>(a, S, idx, Ns, hl, h0, &sd, &h, &src, &ok);
        float inv = 1.f;
        if (ok) {
            inv = __fdiv_rn(1.0f, sd);
            if (P) {
                float mi = __fmul_rn(m, inv);
                if (!(mi > __fadd_rn(a.F.top, __fmul_rn(0.5f, a.F.est)))) cls = 1;
                else if (a.clip_n > 0 && !(__fsub_rn(__fdiv_rn(__fsub_rn(mi, a.F.top), a.F.est), 0.5f) > a.clip_s)) cls = 2;
            } else {
                float xp = __fmul_rn(pm, inv), xn = __fmul_rn(nm, inv);
                int clips = xp > __fadd_rn((float)a.qmax, 0.5f) || xn > __fadd_rn((float)(-a.lo_n), 0.5f);
                if (!clips) cls = 1;
                else if (a.clip_n > 0 && !(__fsub_rn(__fsub_rn(xp, (float)a.qmax), 0.5f) > a.clip_s || __fsub_rn(__fsub_rn(xn, (float)(-a.lo_n)), 0.5f) > a.clip_s)) cls = 2;
            }
        }
        const double U = cls == 1 ? Unc : Uc;
        float f = 0.f, mx = 0.f; int c = 0, alive = cls != 0;
        const float half_st = P ? __fmul_rn(0.5f, a.F.est) : 0.f;
        if (alive) t_c++;
        for (int k0 = 0; k0 < n && alive; k0 += 16) {
            const int kn = n - k0 < 16 ? n - k0 : 16;
            for (int k = 0; k < kn; k++) {
                float wk = S.w[k0 + k], x = __fmul_rn(wk, inv), v = level<P>(x, flo, fhi, sv, a.F.nval);
                float d = __fsub_rn(wk, __fmul_rn(v, sd)); f = __fadd_rn(f, __fmul_rn(d, d));
                if (cls == 2) {
                    if (P) {   /* pk_mconv clips() */
                        float over = x > a.F.top ? __fsub_rn(x, a.F.top) : x < a.F.bot ? __fsub_rn(a.F.bot, x) : 0.f;
                        if (over > half_st) { c++; mx = fmaxf(mx, __fsub_rn(__fdiv_rn(over, a.F.est), 0.5f)); }
                    } else {   /* u_conv.h uc_clip_count */
                        float dd = fabsf(__fsub_rn(x, v));
                        if (dd > 0.5f) { c++; mx = fmaxf(mx, __fsub_rn(dd, 0.5f)); }
                    }
                }
            }
            t_b++;
            if (!isfinite(f)) { cpu = 1; break; }
            if (lo_of(f) > U) alive = 0;
            if (cls == 2 && (c > a.clip_n || mx > a.clip_s)) alive = 0;
        }
        if (alive && !isfinite(f)) cpu = 1;
        cpu = __any_sync(0xffffffffu, cpu);
        if (cpu) break;
        const double flo2 = alive ? lo_of(f) : 0.0, fhi2 = alive ? hi_of(f) : 0.0;
        const double inf = __longlong_as_double(0x7ff0000000000000ll);
        Unc = fmin(Unc, wmind(alive && cls == 1 ? fhi2 : inf));
        Uc = fmin(Uc, wmind(alive && cls == 2 ? fhi2 : inf));
        for (int q = 0; q < 2; q++) {
            const double Uq = q ? Uc : Unc;
            /* old entries first (positions 0..cnt-1), then this round's, then drop every entry with lo > U */
            int add = alive && cls == q + 1 && flo2 <= Uq;
            u32 bm = __ballot_sync(0xffffffffu, add);
            if (add) { int p = cnt[q] + __popc(bm & ((1u << lane) - 1u)); S.li[q][p] = idx; S.ll[q][p] = flo2; S.lh2[q][p] = fhi2; }
            __syncwarp();
            int tot = cnt[q] + __popc(bm);
            int i0 = lane, i1 = lane + 32;
            int k0v = i0 < tot && S.ll[q][i0] <= Uq, k1v = i1 < tot && S.ll[q][i1] <= Uq;
            int a0 = 0; double l0 = 0, u0 = 0; int a1 = 0; double l1 = 0, u1 = 0;
            if (k0v) { a0 = S.li[q][i0]; l0 = S.ll[q][i0]; u0 = S.lh2[q][i0]; }
            if (k1v) { a1 = S.li[q][i1]; l1 = S.ll[q][i1]; u1 = S.lh2[q][i1]; }
            u32 m0 = __ballot_sync(0xffffffffu, k0v), m1 = __ballot_sync(0xffffffffu, k1v);
            __syncwarp();
            int n0 = __popc(m0);
            if (k0v) { int p = __popc(m0 & ((1u << lane) - 1u)); S.li[q][p] = a0; S.ll[q][p] = l0; S.lh2[q][p] = u0; }
            if (k1v) { int p = n0 + __popc(m1 & ((1u << lane) - 1u)); S.li[q][p] = a1; S.ll[q][p] = l1; S.lh2[q][p] = u1; }
            __syncwarp();
            cnt[q] = n0 + __popc(m1);
            if (cnt[q] > GC_LIST) cpu = 1;
        }
        if (cpu) break;
    }
    for (int o = 16; o; o >>= 1) { t_c += __shfl_xor_sync(0xffffffffu, t_c, o); t_b += __shfl_xor_sync(0xffffffffu, t_b, o); }
    if (lane == 0) { tl[T_CANDS] += t_c; tl[T_BLOCKS] += t_b; }
    if (cpu) { pk.flags = GC_CPU; if (lane == 0) { a.out[g] = pk; tl[T_CPU]++; } return; }
    /* resolve each class: one entry is the winner; more than one are recomputed exactly */
    for (int q = 0; q < 2; q++) {
        int win = -2;
        if (cnt[q] == 1) win = S.li[q][0];
        else if (cnt[q] > 1) {
            double e = __longlong_as_double(0x7ff0000000000000ll); int id = 0x7fffffff;
            if (lane < cnt[q]) {
                id = S.li[q][lane]; float sd; u16 h; int src, ok; cand<P>(a, S, id, Ns, hl, h0, &sd, &h, &src, &ok);
                e = exact_err<P>(a, S, sv, n, id, sd, zs0);
            }
            /* lexicographic minimum of (e, id) over the warp */
            for (int o = 16; o; o >>= 1) {
                double e2 = __shfl_xor_sync(0xffffffffu, e, o); int i2 = __shfl_xor_sync(0xffffffffu, id, o);
                if (e2 < e || (e2 == e && i2 < id)) { e = e2; id = i2; }
            }
            win = id;
            if (lane == 0) tl[T_EXACT]++;
        }
        if (win == -2) continue;
        float sd; u16 h; int src, ok; cand<P>(a, S, win, Ns, hl, h0, &sd, &h, &src, &ok);
        if (q == 0) { pk.hnc = h; pk.snc = (unsigned char)src; }
        else { pk.hc = h; pk.sc = (unsigned char)src; pk.flags |= GC_CLIP; }
    }
    if (lane == 0) a.out[g] = pk;
}

template <int P>
__device__ void kernel_body(gc_args a, const float *svg)
{
    __shared__ gc_warp S[GC_WPB];
    __shared__ float sv[512];
    __shared__ u64 tb[T_NT];
    if (threadIdx.x < T_NT) tb[threadIdx.x] = 0;
    if (P) for (int i = threadIdx.x; i < a.F.nval; i += blockDim.x) sv[i] = svg[i];
    __syncthreads();
    u64 tl[T_NT] = {0, 0, 0, 0, 0};
    run_group<P>(a, S[threadIdx.x >> 5], sv, tl);
    if ((threadIdx.x & 31) == 0) for (int i = 0; i < T_NT; i++) if (tl[i]) atomicAdd(&tb[i], tl[i]);
    __syncthreads();
    if (a.tele && threadIdx.x < T_NT && tb[threadIdx.x]) atomicAdd(&a.tele[threadIdx.x], tb[threadIdx.x]);
}

extern "C" __global__ void __launch_bounds__(GC_WPB * 32) k_upick(gc_args a) { kernel_body<0>(a, 0); }
extern "C" __global__ void __launch_bounds__(GC_WPB * 32) k_ppick(gc_args a, const float *sv) { kernel_body<1>(a, sv); }
