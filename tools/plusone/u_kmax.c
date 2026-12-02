/* u_kmax.c - accumulator certificates for the DTC lanes (memo 2.5 and 2.8, questions 3, 4 and 7), in the style of the
 * Ozaki II paper's K_max (Mazumder, Calotoiu, Hoefler, ETH Zurich, arXiv:2609.37693): for each lane, the largest
 * magnitude each accumulator can reach, the accumulator's exact range, the largest inner dimension K that stays exact,
 * and what the lane does past it (its "slab": where it hands the partial sum to a wider or rounded accumulator).
 * It then checks, on the machine it runs on, the hardware behaviours the integer lanes rely on (vpmaddubsw saturation,
 * vpsignb on -128, vpaddd wrap-around, fp32 integer exactness up to 2^24), so the ledger can say "verified here"
 * instead of "taken on faith". Pure C; the AVX2 probes run only when the CPU reports AVX2.
 * usage: u_kmax [--k K1,K2,...]
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define HAVE_X86 1
#endif
static void line(const char *lane, const char *acc, double radius_per_term, double terms_per_acc, double lambda, const char *slab, const char *note) {
    double peak = radius_per_term * terms_per_acc; double kmax = floor(lambda / radius_per_term);
    printf("| %s | %s | %.0f | %.0f | %.0f | %s | %.0f | %s | %s |\n", lane, acc, radius_per_term, terms_per_acc, peak, peak <= lambda ? "yes" : "NO", kmax, slab, note);
}
#ifdef HAVE_X86
__attribute__((target("avx2"))) static int probe_avx2(void) {
    int fails = 0;
    /* 1. vpmaddubsw: u8 x s8, adjacent pairs summed into int16 WITH saturation */
    { __m256i u = _mm256_set1_epi8((char)255), x = _mm256_set1_epi8(127); int16_t o[16]; _mm256_storeu_si256((__m256i *)o, _mm256_maddubs_epi16(u, x));
      int sat = o[0] == 32767; printf("  vpmaddubsw 255*127 + 255*127 = %d (true 64770): saturates at 32767 %s\n", o[0], sat ? "VERIFIED" : "NOT as documented"); fails += !sat;
      __m256i u2 = _mm256_set1_epi8(127), x2 = _mm256_set1_epi8(127); _mm256_storeu_si256((__m256i *)o, _mm256_maddubs_epi16(u2, x2));
      printf("  vpmaddubsw 127*127 + 127*127 = %d (exact, 509 below the limit: the U8 sign-trick lane's worst pair)\n", o[0]); fails += o[0] != 32258;
      __m256i u3 = _mm256_set1_epi8(63), x3 = _mm256_set1_epi8(-127); _mm256_storeu_si256((__m256i *)o, _mm256_maddubs_epi16(u3, x3));
      printf("  vpmaddubsw 63*(-127) * 2 = %d (exact: the U6 offset-code lane's worst pair)\n", o[0]); fails += o[0] != -16002; }
    /* 2. vpsignb: |-128| does not exist in int8 */
    { __m256i a = _mm256_set1_epi8(-128); int8_t o[32]; _mm256_storeu_si256((__m256i *)o, _mm256_sign_epi8(a, a));
      printf("  vpsignb(-128, -128) = %d: the sign trick turns level -128 into -128, not +128 %s\n", o[0], o[0] == -128 ? "(VERIFIED hazard: U8 may never store -128)" : "(unexpected)"); fails += o[0] != -128; }
    /* 3. vpaddd wraps, it does not saturate */
    { __m256i a = _mm256_set1_epi32(2147483647), b = _mm256_set1_epi32(1); int32_t o[8]; _mm256_storeu_si256((__m256i *)o, _mm256_add_epi32(a, b));
      printf("  vpaddd 2^31-1 + 1 = %d: wraps silently %s\n", o[0], o[0] == (int32_t)0x80000000 ? "(VERIFIED: an int32 overflow would be silent, so the budget must hold by proof)" : "(unexpected)"); fails += o[0] != (int32_t)0x80000000; }
    return fails;
}
#endif
static int probe_fp32(void) {
    volatile float a = 16777216.0f, one = 1.0f; float b = a + one; volatile float c = 16777215.0f; float d = c + one;
    int ok = b == 16777216.0f && d == 16777216.0f;
    printf("  fp32 2^24 + 1 = %.1f, (2^24 - 1) + 1 = %.1f: integers are exact up to 2^24 and not beyond %s\n", (double)b, (double)d, ok ? "VERIFIED" : "NOT as expected");
    return !ok;
}
int main(int argc, char **argv) {
    const char *kl = "4480,8192,15680,32768,131072";
    for (int i = 1; i < argc; i++) { if (!strcmp(argv[i], "--k") && i + 1 < argc) kl = argv[++i]; else { fprintf(stderr, "usage: u_kmax [--k K1,K2,...]\n"); return 2; } }
    const double L16 = 32767, L32 = 2147483647.0;
    printf("## Integer lanes: exact accumulation budgets (u_kmax)\n\n");
    printf("| Lane | Accumulator | Largest term | Terms per accumulator | Peak | Exact? | K_max for this accumulator | Past it | Note |\n|---|---|---|---|---|---|---|---|---|\n");
    line("AVX2 int8, stage 1 (vpmaddubsw), U8 sign trick", "int16, saturating", 127.0 * 127, 2, L16, "stage 2", "needs |x| <= 127 and no level -128");
    line("AVX2 int8, stage 1 (vpmaddubsw), U6 offset codes 0..63", "int16, saturating", 63.0 * 127, 2, L16, "stage 2", "x in [-127, 127]");
    line("AVX2 int8, stage 1 (vpmaddubsw), U4 offset codes 0..15", "int16, saturating", 15.0 * 127, 2, L16, "stage 2", "x in [-127, 127]");
    line("AVX2 int8, stage 2-3 (vpmaddwd + vpaddd), U8", "int32, wrapping", 127.0 * 127, 128, L32, "fp32 per group", "resets every 128-weight group");
    line("AVX2 int8, stage 2-3, U6 offset codes", "int32, wrapping", 63.0 * 127, 128, L32, "fp32 per group", "the offset term off * sum(x) is subtracted after");
    line("AVX2 int8, stage 2-3, U8 with level -128 (neg)", "int32, wrapping", 128.0 * 127, 128, L32, "fp32 per group", "stage 1 refuses it (vpsignb)");
    line("CUDA dp4a int8 x int8", "int32", 128.0 * 128, 128, L32, "fp32 per group", "same budget as the paper's prior INT8 set: 131,071");
    line("int8 activations, sign-sum order (j table + low-bit partial sum)", "int32", 128.0 * 127, 128, L32, "fp32 per group", "integer reorder: exact, so the hash cannot move");
    printf("\nAt every inner dimension K below, the integer lanes accumulate one 128-weight group at a time, so their exact budget is per group, not per K:\n\n| K | groups | int32 peak per group (U8) | int32 K_max | fp32 lanes: gamma bound per row, full / sign-sum (u = 2^-24) |\n|---|---|---|---|---|\n");
    char buf[256]; snprintf(buf, sizeof buf, "%s", kl);
    for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) { long K = atol(t); if (K <= 0) continue; long NG = (K + 127) / 128; double u = ldexp(1.0, -24), nf = 128 + 2 + NG, ns = 128 + 34 + NG;
        printf("| %ld | %ld | %.0f | %.0f | %.2e / %.2e of sum |scale q x| |\n", K, NG, 127.0 * 127 * 128, floor(L32 / (127.0 * 127)), nf * u / (1 - nf * u), ns * u / (1 - ns * u)); }
    printf("\nfp32 lanes (u_dtc_sgn full and sign-sum, pk_dtc, the Little Nemo CUDA U kernel) are not exact at any K: activations are fp32, so a\nreordering changes rounding, and the hash with it. Their certificate is the gamma bound above, checked row by row by u_crt_audit.\n\n");
    printf("## Hardware behaviours, checked on this machine\n\n");
    int fails = probe_fp32();
#ifdef HAVE_X86
    if (__builtin_cpu_supports("avx2")) fails += probe_avx2(); else printf("  no AVX2 on this CPU: the AVX2 rows stay 'taken on faith' here\n");
#else
    printf("  not x86-64: the AVX2 rows stay 'taken on faith' here\n");
#endif
    printf("\n%s\n", fails ? "KMAX: some hardware behaviour differs from the documented one (see above)" : "KMAX: every checked behaviour matches the documented one");
    return fails ? 1 : 0;
}
