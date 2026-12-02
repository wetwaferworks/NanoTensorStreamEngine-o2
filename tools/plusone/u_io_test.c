/* Regression tests for the plus-one audit rounding and container open checks. */
#include "u_crt.h"
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

static int fails;

static void expect(int cond, const char *what) {
    if (!cond) { printf("FAIL %s\n", what); fails++; }
    else printf("ok   %s\n", what);
}

static void test_round_f32(void) {
    uint32_t v[UCRT_LIMBS];
    int tie;
    /* 1 at bit 0, e0 = -149 -> 2^-149, the smallest normal-looking subnormal */
    memset(v, 0, sizeof v); v[0] = 1u;
    expect(ucrt_round_f32(v, 1, -149, &tie) == ldexpf(1.f, -149) && !tie, "exact 2^-149");
    /* 2^-150 exact is a tie between 0 and 2^-149; even is 0 */
    expect(ucrt_round_f32(v, 1, -150, &tie) == 0.f && tie, "tie 2^-150 -> 0");
    /* 2^-150 + 2^-151 rounds up to 2^-149 */
    v[0] = 3u;
    expect(ucrt_round_f32(v, 1, -151, &tie) == ldexpf(1.f, -149) && !tie, "2^-150 + 2^-151 -> 2^-149");
    /* a 24-bit normal is unchanged by the float conversion */
    memset(v, 0, sizeof v); v[0] = 0x7fffffu; /* 23 ones? use bit 23 set = 2^23 */
    v[0] = 1u << 23;
    expect(ucrt_round_f32(v, 1, 0, &tie) == ldexpf(1.f, 23) && !tie, "normal 2^23");
    /* overflow of the 24-bit field promotes a max subnormal binade? skip; test 1.0 */
    memset(v, 0, sizeof v); v[0] = 1u << 10; /* 2^10, e0=0 */
    expect(ucrt_round_f32(v, 1, 0, &tie) == 1024.f && !tie, "normal 1024");
}

static void test_neg_scale(void) {
    /* one group, 128 cols, a single +1 weight via code off+1 and scale +1, vs scale -1 */
    const int cols = 16, b = 8;
    uint8_t codes[16 * 8];
    uint16_t sp[1], sn[1];
    float x[16], w[16];
    memset(codes, 0, sizeof codes);
    memset(x, 0, sizeof x);
    memset(w, 0, sizeof w);
    /* put q=1 at k=0, rest zero (code = off) */
    int off = up_off(b);
    up_put(b, codes, 0, (unsigned)(off + 1));
    for (int k = 1; k < 16; k++) up_put(b, codes, k, (unsigned)off);
    sp[0] = up_f2h(1.f);
    sn[0] = (uint16_t)(sp[0] | 0x8000u);
    x[0] = 2.f;
    ucrt_val vp, vn;
    expect(ucrt_dot(codes, sp, cols, b, x, &vp) == 0, "ucrt_dot +scale");
    expect(ucrt_dot(codes, sn, cols, b, x, &vn) == 0, "ucrt_dot -scale");
    expect(vp.f == 2.f && vp.d == 2.0, "+scale exact 2");
    expect(vn.f == -2.f && vn.d == -2.0, "-scale exact -2");
    expect(vp.sign > 0 && vn.sign < 0, "signs opposite");
}

static void test_up_open_bounds(void) {
    char path[] = "u_io_test_bad.nq2";
    char why[256];
    up_pack P;
    FILE *f = fopen(path, "wb");
    expect(f != NULL, "write hostile header");
    if (!f) return;
    /* NQ2 v3, block 128, huge n */
    uint32_t ver = 3, blk = 128, ent = 16, n = 200000u;
    uint64_t tw = 0, tg = 0;
    fwrite("NQ2\0", 1, 4, f);
    fwrite(&ver, 4, 1, f); fwrite(&blk, 4, 1, f); fwrite(&ent, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); fwrite(&n, 4, 1, f);
    fclose(f);
    memset(&P, 0, sizeof P);
    int rc = up_open(&P, path, why, sizeof why);
    expect(rc != 0, "up_open rejects huge n");
    expect(P.t == NULL, "up_open leaves no table on failure");
    remove(path);

    /* n = 0 */
    f = fopen(path, "wb");
    n = 0;
    fwrite("NQ2\0", 1, 4, f);
    fwrite(&ver, 4, 1, f); fwrite(&blk, 4, 1, f); fwrite(&ent, 4, 1, f);
    fwrite(&tw, 8, 1, f); fwrite(&tg, 8, 1, f); fwrite(&n, 4, 1, f);
    fclose(f);
    memset(&P, 0, sizeof P);
    rc = up_open(&P, path, why, sizeof why);
    expect(rc != 0 && P.t == NULL, "up_open rejects n=0");
    remove(path);
}

int main(void) {
    test_round_f32();
    test_neg_scale();
    test_up_open_bounds();
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
