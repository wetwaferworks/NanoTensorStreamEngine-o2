/* ln_spec.c - Little Nemo at 6/8-bit (U lane of nemo_gpu, scratch): weight reuse across tokens, end to end.
 *  A  pass scaling: one batched pass of B = 1..8 tokens (each weight read once for all B), median of reps.
 *  B  prefill: the first prompt stepped one token at a time vs batched; logits compared bit for bit.
 *  C  baseline: a multi-turn conversation, greedy, one token per pass (nemo_gpu_step).
 *  D  speculative: the same conversation, prompt-lookup drafts of up to K tokens verified in one pass,
 *     greedy acceptance, rollback by state snapshot. Tokens must equal C exactly.
 * Real-world timing (QueryPerformanceCounter around synchronizing calls). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <stdarg.h>
#include "nemo_gpu_u.h"
#include "tokenizer.h"
#define VOC 131072
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
static int argmax(const float *l) { int m = 0; for (int i = 1; i < VOC; i++) if (l[i] > l[m]) m = i; return m; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static int g_stop[8], g_nstop; static int is_stop(int t) { for (int i = 0; i < g_nstop; i++) if (g_stop[i] == t) return 1; return 0; }
static nemo_tokenizer *tk; static FILE *out;
static void P(const char *fmt, ...) { va_list a; va_start(a, fmt); vprintf(fmt, a); va_end(a); va_start(a, fmt); if (out) { vfprintf(out, fmt, a); fflush(out); } va_end(a); fflush(stdout); }
static int enc(const char *s, int *ids, int cap) { return nemo_tokenizer_encode(tk, s, ids, cap); }
/* prompt lookup: newest earlier match of the last n tokens (n = 3, 2, 1); propose what followed */
static int g_minng = 1;   /* SPEC_MINNG: shortest n-gram allowed to propose a draft */
static int draft(const int *ctx, int n, int k, int *d) {
    for (int ng = 3; ng >= g_minng; ng--) { if (n <= ng) continue;
        for (int s = n - ng - 1; s >= 0; s--) { int ok = 1; for (int i = 0; i < ng; i++) if (ctx[s + i] != ctx[n - ng + i]) { ok = 0; break; } if (!ok) continue;
            int m = 0; for (int i = s + ng; i < n && m < k; i++) d[m++] = ctx[i]; if (m) return m; } }
    return 0;
}
#define MAXT 16384
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: ln_spec CKPT TOKENIZER CONV.txt OUT.txt [max_new] [K] [skipA]\n"); return 2; }
    int max_new = argc > 5 ? atoi(argv[5]) : 128, K = argc > 6 ? atoi(argv[6]) : 7, skipA = argc > 7 ? atoi(argv[7]) : 0;
    out = fopen(argv[4], "a");
    int adapt = getenv("SPEC_ADAPT") ? atoi(getenv("SPEC_ADAPT")) : 0; if (getenv("SPEC_MINNG")) g_minng = atoi(getenv("SPEC_MINNG")); if (g_minng < 1) g_minng = 1;
    int kcap = K;
    tk = nemo_tokenizer_load(argv[2]); if (!tk) { fprintf(stderr, "tokenizer\n"); return 1; }
    int eos = nemo_tokenizer_special(tk, "<|end_of_text|>"); if (eos < 0) eos = 12; g_stop[g_nstop++] = eos; if (eos != 2) g_stop[g_nstop++] = 2; if (eos != 11) g_stop[g_nstop++] = 11; if (eos != 12) g_stop[g_nstop++] = 12;
    char *turns[32]; int nt = 0; { FILE *f = fopen(argv[3], "rb"); char line[8192]; while (f && nt < 32 && fgets(line, sizeof line, f)) { size_t L = strlen(line); while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = 0; if (L) turns[nt++] = strdup(line); } if (f) fclose(f); }
    char why[512]; nemo_gpu *g = NULL; double t0 = now_s();
    if (nemo_gpu_open(&g, argv[1], NULL, 0, 4096, why, sizeof why)) { P("FAIL open: %s\n", why); return 1; }
    nemo_gpu_info inf; nemo_gpu_info_get(g, &inf); double st[8]; nemo_gpu_u_stats(g, st);
    const char *ub = getenv("NEMO_GPU_UBITS");
    P("\n=== ln_spec %s-bit, open %.1f s, device %s, chunk %d, resident %d layers (%.1f MiB), streamed %d layers (%.1f MiB), head %s, max_new %d, draft K %d, adaptive %d, min n-gram %d\n",
      ub, now_s() - t0, inf.device, nemo_gpu_prefill_chunk(g), (int)st[4], st[6] / 1048576.0, (int)st[5], st[7] / 1048576.0, inf.head_int8 ? "int8 (587 MiB)" : "bf16", max_new, K, adapt, g_minng);
    double wpass = st[6] + st[7];   /* layer weight bytes read per pass */
    float *lg = malloc((size_t)VOC * 4 * 16), *lb = malloc((size_t)VOC * 4);
    static int ctx[MAXT];
    /* first-turn prompt */
    char buf[9000]; snprintf(buf, sizeof buf, "<SPECIAL_10>System\n\n<SPECIAL_11>User\n%s\n<SPECIAL_11>Assistant\n<think></think>", turns[0]);
    int seg[MAXT]; int ns = enc(buf, seg, MAXT);
    if (!skipA) {
        /* ---- A: pass scaling ---- */
        nemo_gpu_reset(g); if (nemo_gpu_prefill(g, seg, ns)) { P("FAIL prefill: %s\n", nemo_gpu_err(g)); return 1; }
        nemo_gpu_snapshot(g);
        P("[A] one batched pass of B tokens; each layer weight read once per pass (real-world, median of 7; logits not computed)\n");
        double base_ms = 0;
        for (int B = 1; B <= 8; B++) { double v[7]; nemo_gpu_u_reset_stats(g);
            for (int r = 0; r < 7; r++) { nemo_gpu_restore(g); double a = now_s(); if (nemo_gpu_pass(g, seg, B, B, NULL)) { P("FAIL pass: %s\n", nemo_gpu_err(g)); return 1; } v[r] = (now_s() - a) * 1e3; }
            qsort(v, 7, 8, cmpd); nemo_gpu_u_stats(g, st); if (B == 1) base_ms = v[3];
            P("  B=%d : %8.2f ms per pass (min %.2f max %.2f) -> %7.2f tok/s | %.0f MiB H2D per pass | weights %.2f GB per pass, effective %.1f GB/s = %.0f%% of 192 | x%.2f vs B=1\n",
              B, v[3], v[0], v[6], B * 1e3 / v[3], st[0] / st[2] / 1048576.0, wpass / 1e9, wpass * B / (v[3] * 1e6), 100 * wpass * B / (v[3] * 1e6) / 192, base_ms * B / v[3]); }
        /* ---- B: prefill stepped vs batched ---- */
        nemo_gpu_reset(g); double a = now_s(); for (int i = 0; i + 1 < ns; i++) nemo_gpu_step(g, seg[i], NULL); nemo_gpu_step(g, seg[ns - 1], lb); double ts = now_s() - a;
        nemo_gpu_reset(g); a = now_s(); nemo_gpu_prefill(g, seg, ns - 1); nemo_gpu_step(g, seg[ns - 1], lg); double tb = now_s() - a;
        long diff = 0; for (int i = 0; i < VOC; i++) if (memcmp(&lg[i], &lb[i], 4)) diff++;
        P("[B] prompt of %d tokens: stepped %.2f tok/s (%.2f s), batched prefill %.2f tok/s (%.2f s), %.1fx; logits after both %s (%ld of %d differ), argmax %d vs %d\n",
          ns, ns / ts, ts, ns / tb, tb, ts / tb, diff ? "DIFFER" : "bit-identical", diff, VOC, argmax(lb), argmax(lg));
    }
    /* ---- C and D: the conversation ---- */
    static int genC[32][2048], nC[32], genD[32][2048], nD[32];
    for (int mode = 0; mode < 2; mode++) {
        nemo_gpu_reset(g); nemo_gpu_u_reset_stats(g); int nctx = 0, pend[MAXT], np = 0; int carry = -1;
        double tot_dec = 0, tot_pre = 0; long tot_tok = 0, passes = 0, drafted = 0, accepted = 0; double h2d0 = 0;
        P("[%s] %s\n", mode ? "D" : "C", mode ? "speculative: prompt-lookup drafts verified in one pass, greedy, snapshot rollback" : "baseline: one token per pass");
        for (int t = 0; t < nt; t++) {
            if (t == 0) ns = enc(buf, seg, MAXT);
            else { char b2[9000]; snprintf(b2, sizeof b2, "%sUser\n%s\n<SPECIAL_11>Assistant\n<think></think>", carry == 11 ? "" : "\n<SPECIAL_11>", turns[t]); ns = enc(b2, seg, MAXT); }
            /* input this turn: [carry] + seg */
            np = 0; if (carry >= 0) pend[np++] = carry; for (int i = 0; i < ns; i++) pend[np++] = seg[i];
            for (int i = 0; i < np; i++) ctx[nctx++] = pend[i];
            double a = now_s(); int gen = 0; int *G = mode ? genD[t] : genC[t];
            if (nemo_gpu_prefill(g, pend, np - 1)) { P("FAIL prefill %s\n", nemo_gpu_err(g)); return 1; }
            pend[0] = pend[np - 1]; np = 1;
            double tp = now_s() - a; tot_pre += tp; a = now_s(); double st0[8]; nemo_gpu_u_stats(g, st0);
            int done = 0;
            while (!done) {
                if (!mode) {
                    if (nemo_gpu_step(g, pend[0], lg)) { P("FAIL step %s\n", nemo_gpu_err(g)); return 1; } passes++;
                    int y = argmax(lg); G[gen++] = y; ctx[nctx++] = y; pend[0] = y;
                    if (is_stop(y) || gen >= max_new) { done = 1; carry = y; }
                } else {
                    int d[8], k = draft(ctx, nctx, adapt ? kcap : K, d); if (gen + k + 1 > max_new) k = max_new - gen - 1; if (k < 0) k = 0;
                    int ids[64], n = 0; for (int i = 0; i < np; i++) ids[n++] = pend[i]; for (int i = 0; i < k; i++) ids[n++] = d[i];
                    nemo_gpu_snapshot(g);
                    if (nemo_gpu_pass(g, ids, n, np - 1, lg)) { P("FAIL pass %s\n", nemo_gpu_err(g)); return 1; } passes++; drafted += k;
                    int acc = 0, com[9], nc = 0;
                    for (int i = 0; i <= k; i++) { int y = argmax(lg + (size_t)i * VOC); com[nc++] = y; if (i < k && y == d[i] && !is_stop(y)) acc++; else break; }
                    /* committed = com[0..nc-1] (= d[0..acc-1] + bonus); cut at a stop token or max_new */
                    int cut = nc; for (int i = 0; i < nc; i++) if (is_stop(com[i])) { cut = i + 1; break; } if (gen + cut > max_new) cut = max_new - gen;
                    accepted += acc < cut - 1 ? acc : cut - 1;
                    if (adapt && k > 0) { if (acc == k) { kcap *= 2; if (kcap > K) kcap = K; } else kcap = acc + 1; }
                    for (int i = 0; i < cut; i++) { G[gen++] = com[i]; ctx[nctx++] = com[i]; }
                    int last = com[cut - 1]; int fed_all = (cut == k + 1);   /* every draft was right: the pass fed exactly the committed tokens but the last */
                    if (is_stop(last) || gen >= max_new) { done = 1; carry = last; }
                    if (fed_all) { pend[0] = last; np = 1; }
                    else { nemo_gpu_restore(g); int nn = 0, tmp[64]; for (int i = 0; i < np; i++) tmp[nn++] = pend[i]; for (int i = 0; i < cut - 1; i++) tmp[nn++] = com[i]; tmp[nn++] = last; np = nn; memcpy(pend, tmp, sizeof(int) * nn);
                        if (np > 32) { if (nemo_gpu_prefill(g, pend, np - 1)) return 1; pend[0] = pend[np - 1]; np = 1; } }
                    if (done && np > 1) { /* feed all but the carry so the state matches the baseline at turn end */ if (nemo_gpu_prefill(g, pend, np - 1)) return 1; pend[0] = pend[np - 1]; np = 1; }
                }
            }
            double td = now_s() - a; tot_dec += td; tot_tok += gen; double st1[8]; nemo_gpu_u_stats(g, st1); h2d0 += st1[0] - st0[0];
            if (mode) nD[t] = gen; else nC[t] = gen;
            char *txt = nemo_tokenizer_decode(tk, G, gen > 60 ? 60 : gen, 1);
            P("  turn %d: prompt %d tok prefill %.2f s (%.1f tok/s) | %d tokens in %.2f s = %.2f tok/s | %.0f MiB H2D per generated token | \"%s%s\"\n", t + 1, ns + (t > 0), tp, (ns + (t > 0)) / tp, gen, td, gen / td,
              (st1[0] - st0[0]) / gen / 1048576.0, txt ? txt : "", gen > 60 ? " ..." : ""); free(txt);
        }
        P("  TOTAL %s: %ld tokens in %.2f s decode = %.2f tok/s; %ld passes = %.2f tokens per weight read; one-token-equivalent weight traffic %.1f GB/s = %.0f%% of 192; H2D %.0f MiB per token%s\n",
          mode ? "spec" : "base", tot_tok, tot_dec, tot_tok / tot_dec, passes, (double)tot_tok / passes, wpass * tot_tok / tot_dec / 1e9, 100 * wpass * tot_tok / tot_dec / 1e9 / 192, h2d0 / tot_tok / 1048576.0, "");
        if (mode) P("  drafts: %ld drafted, %ld accepted (%.1f%%)\n", drafted, accepted, drafted ? 100.0 * accepted / drafted : 0.0);
    }
    int same = 1; long first = -1, cnt = 0;
    for (int t = 0; t < nt; t++) { if (nC[t] != nD[t]) same = 0; for (int i = 0; i < nC[t] && i < nD[t]; i++) { cnt++; if (genC[t][i] != genD[t][i]) { if (first < 0) first = cnt; same = 0; } } }
    P("[identity] speculative tokens %s one-token decode (%ld tokens compared%s)\n", same ? "IDENTICAL to" : "DIFFER from", cnt, same ? "" : ", first difference reported");
    if (!same) P("  first differing token index %ld\n", first);
    nemo_gpu_close(g);
    return 0;
}
