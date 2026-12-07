/* test_ntse_prefix.c - the shared prefix-reuse helpers: matching rules, file round trip, damage refused. */
#include "ntse_prefix.h"
#include <stdlib.h>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main(void) {
    int32_t a[6] = {1, 2, 3, 4, 5, 6}, b[8] = {1, 2, 3, 4, 5, 6, 7, 8}, c[5] = {1, 2, 9, 4, 5};
    /* truncate: any common prefix, one position always left */
    CHECK(ntse_prefix_match(a, 6, b, 8, NTSE_PREFIX_TRUNCATE) == 6);
    CHECK(ntse_prefix_match(a, 6, c, 5, NTSE_PREFIX_TRUNCATE) == 2);
    CHECK(ntse_prefix_match(b, 8, a, 6, NTSE_PREFIX_TRUNCATE) == 5);   /* identical prompt: keep one to process */
    CHECK(ntse_prefix_match(a, 6, a, 6, NTSE_PREFIX_TRUNCATE) == 5);
    CHECK(ntse_prefix_match(a, 0, b, 8, NTSE_PREFIX_TRUNCATE) == 0);
    CHECK(ntse_prefix_match(a, 6, b, 1, NTSE_PREFIX_TRUNCATE) == 0);
    /* exact prefix: all of the saved sequence or nothing */
    CHECK(ntse_prefix_match(a, 6, b, 8, NTSE_PREFIX_EXACT_PREFIX) == 6);
    CHECK(ntse_prefix_match(a, 6, c, 5, NTSE_PREFIX_EXACT_PREFIX) == 0);
    CHECK(ntse_prefix_match(a, 6, a, 6, NTSE_PREFIX_EXACT_PREFIX) == 0);   /* no new token to produce logits */
    CHECK(ntse_prefix_match(b, 8, a, 6, NTSE_PREFIX_EXACT_PREFIX) == 0);   /* saved is longer than the new prompt */
    /* file round trip */
    const char *path = "test_ntse_prefix.bin";
    float data[100]; for (int i = 0; i < 100; i++) data[i] = (float)i * 0.5f;
    ntse_state_writer w; CHECK(ntse_state_begin(&w, path) == 0);
    ntse_state_put(&w, "NTSETEST", 8); ntse_state_put(&w, data, sizeof data);
    CHECK(ntse_state_finish(&w) == 0);
    FILE *t = fopen("test_ntse_prefix.bin.tmp", "rb"); CHECK(t == NULL); if (t) fclose(t);   /* temp file gone */
    ntse_state_reader r; char magic[8]; float back[100];
    CHECK(ntse_state_open(&r, path) == 0);
    CHECK(ntse_state_get(&r, magic, 8) == 0 && !memcmp(magic, "NTSETEST", 8));
    CHECK(ntse_state_get(&r, back, sizeof back) == 0 && !memcmp(back, data, sizeof data));
    CHECK(ntse_state_end(&r) == 1);
    /* reading too little, or too much, is not a pass */
    CHECK(ntse_state_open(&r, path) == 0); CHECK(ntse_state_get(&r, magic, 8) == 0); CHECK(ntse_state_end(&r) == 0);
    CHECK(ntse_state_open(&r, path) == 0); { char big[1000]; CHECK(ntse_state_get(&r, big, 1000) != 0); } CHECK(ntse_state_end(&r) == 0);
    /* one flipped byte is caught */
    { FILE *f = fopen(path, "r+b"); fseek(f, 20, SEEK_SET); int ch = fgetc(f); fseek(f, 20, SEEK_SET); fputc(ch ^ 1, f); fclose(f); }
    CHECK(ntse_state_open(&r, path) == 0); CHECK(ntse_state_get(&r, magic, 8) == 0); CHECK(ntse_state_get(&r, back, sizeof back) == 0);
    CHECK(ntse_state_end(&r) == 0);
    /* a missing file and a short file are refused */
    CHECK(ntse_state_open(&r, "no-such-file.bin") != 0);
    { FILE *f = fopen(path, "wb"); fwrite("abc", 1, 3, f); fclose(f); }
    CHECK(ntse_state_open(&r, path) != 0);
    /* a failed write leaves the earlier file alone */
    { FILE *f = fopen(path, "wb"); fwrite("keep me", 1, 7, f); fclose(f); }
    CHECK(ntse_state_begin(&w, "no-such-dir/x.bin") != 0); CHECK(ntse_state_finish(&w) != 0);
    { char s[8] = {0}; FILE *f = fopen(path, "rb"); CHECK(f && fread(s, 1, 7, f) == 7 && !strcmp(s, "keep me")); if (f) fclose(f); }
    /* replacing an existing file works (the move overwrites), and an over-long path is refused, not cut short */
    {
        ntse_state_writer w2; CHECK(ntse_state_begin(&w2, path) == 0); ntse_state_put(&w2, "NEWDATA!", 8); CHECK(ntse_state_finish(&w2) == 0);
        ntse_state_reader r2; char m2[8];
        CHECK(ntse_state_open(&r2, path) == 0 && ntse_state_get(&r2, m2, 8) == 0 && !memcmp(m2, "NEWDATA!", 8) && ntse_state_end(&r2) == 1);
        char longp[1300]; memset(longp, 'a', sizeof longp - 1); longp[sizeof longp - 1] = 0;
        ntse_state_writer w3; CHECK(ntse_state_begin(&w3, longp) != 0);
    }
    remove(path);
    printf(fails ? "ntse_prefix: %d FAILED\n" : "ntse_prefix: all checks passed\n", fails);
    return fails != 0;
}