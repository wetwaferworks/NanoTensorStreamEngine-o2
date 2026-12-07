/* test_u8_pack.c - Nemotron on a U8 pack must agree with Nemotron on bf16, and must not depend on lanes.
 *
 *     test_u8_pack <checkpoint-dir> <u8-pack.nq2> [layers=4] [lanes=3] [head=0]
 *
 * Steps three tokens through the same stack on three models: bf16 (one lane, the reference), U8 with one
 * lane, and U8 with N lanes. Requires:
 *   - U8 one lane and U8 N lanes give memcmp-identical hidden states every token (Lane 1 does not depend on
 *     how rows are split);
 *   - U8 stays close to bf16: hidden-state cosine >= 0.999 for every token;
 *   - with head=1 (use layers=56 for the real model output): the logits' top-1 token is the same, and the
 *     logit cosine is >= 0.999. The top-5 overlap and relative L2 are printed for the record.
 * The pack also has to report the padded width of the MLP down projection (15744) when it holds one.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/forward.h"

static int checks = 0, failures = 0;

static void expect_true(const char *name, int cond) {
    checks++;
    if (!cond) { failures++; printf("FAIL %s\n", name); } else { printf("ok   %s\n", name); }
}

static void compare(const float *a, const float *b, int n, double *cosv, double *rel) {
    double ab = 0, aa = 0, bb = 0, dd = 0;
    for (int i = 0; i < n; i++) {
        ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i];
        double d = (double)a[i] - b[i]; dd += d * d;
    }
    *cosv = ab / (sqrt(aa) * sqrt(bb) + 1e-30);
    *rel = sqrt(dd) / (sqrt(aa) + 1e-30);
}

static int argmax(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

static void top5(const float *v, int n, int *out) {
    for (int k = 0; k < 5; k++) {
        int b = -1;
        for (int i = 0; i < n; i++) {
            int used = 0;
            for (int j = 0; j < k; j++) if (out[j] == i) used = 1;
            if (!used && (b < 0 || v[i] > v[b])) b = i;
        }
        out[k] = b;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("usage: test_u8_pack <checkpoint-dir> <u8-pack.nq2> [layers] [lanes] [head]\n");
        return 1;
    }
    int layers = argc > 3 ? atoi(argv[3]) : 4;
    int lanes = argc > 4 ? atoi(argv[4]) : 3;
    int head = argc > 5 ? atoi(argv[5]) : 0;
    if (lanes < 2) lanes = 2;

    nemo_checkpoint cp;
    if (nemo_checkpoint_open(&cp, argv[1]) != 0) { printf("FAIL checkpoint open\n"); return 1; }
    char why[256] = "";
    nemo_u8pack *pk = nemo_u8pack_open(argv[2], why, sizeof why);
    if (!pk) { printf("FAIL pack open: %s\n", why); return 1; }
    printf("     pack: %d tensors, generation %016llx\n", nemo_u8pack_tensors(pk), (unsigned long long)nemo_u8pack_gen(pk));

    nemo_u8mat t;
    if (nemo_u8pack_find(pk, "backbone.layers.1.mixer.down_proj.weight", &t) == 0) {
        expect_true("down projection is 4480 x 15680, stored 15744 wide", t.rows == 4480 && t.cols == 15680 && t.cols_p == 15744);
    } else {
        printf("     (pack holds no layer 1 down projection; width check skipped)\n");
    }

    nemo_model a, b, c;
    if (nemo_model_init_ex(&a, &cp, layers, 16, 1) != 0 || nemo_model_init_ex(&b, &cp, layers, 16, 1) != 0 ||
        nemo_model_init_ex(&c, &cp, layers, 16, lanes) != 0) { printf("FAIL model init\n"); return 1; }
    b.u8 = pk;
    c.u8 = pk;

    static float ha[NEMO_HIDDEN], hb[NEMO_HIDDEN], hc[NEMO_HIDDEN];
    const int seq[3] = {42, 1000, 7};
    int same = 1, rc = 0, close = 1;
    for (int i = 0; i < 3; i++) {
        rc |= nemo_model_step_hidden(&a, seq[i], ha);
        rc |= nemo_model_step_hidden(&b, seq[i], hb);
        rc |= nemo_model_step_hidden(&c, seq[i], hc);
        if (memcmp(hb, hc, sizeof hb) != 0) same = 0;
        double cs, rl;
        compare(ha, hb, NEMO_HIDDEN, &cs, &rl);
        printf("     token %d: hidden cosine %.6f, relative L2 %.5f\n", i, cs, rl);
        if (cs < 0.999) close = 0;
    }
    expect_true("three tokens through all three models", rc == 0);
    expect_true("U8 hidden bit-identical across lane counts", same);
    expect_true("U8 hidden close to bf16 (cosine >= 0.999)", close);

    if (head && rc == 0) {
        static float la[NEMO_VOCAB], lb[NEMO_VOCAB];
        int ok = nemo_model_head(&a, ha, la) == 0 && nemo_model_head(&b, hb, lb) == 0;
        expect_true("both models produce logits", ok);
        if (ok) {
            double cs, rl;
            compare(la, lb, NEMO_VOCAB, &cs, &rl);
            int ta[5], tb[5], ov = 0;
            top5(la, NEMO_VOCAB, ta); top5(lb, NEMO_VOCAB, tb);
            for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) if (ta[i] == tb[j]) ov++;
            printf("     logits: top-1 bf16 %d, U8 %d; top-5 overlap %d/5; cosine %.6f; relative L2 %.5f\n",
                   argmax(la, NEMO_VOCAB), argmax(lb, NEMO_VOCAB), ov, cs, rl);
            expect_true("top-1 token agrees", argmax(la, NEMO_VOCAB) == argmax(lb, NEMO_VOCAB));
            expect_true("logit cosine >= 0.999", cs >= 0.999);
        }
    }

    nemo_model_free(&a);
    nemo_model_free(&b);
    nemo_model_free(&c);
    nemo_u8pack_close(pk);
    nemo_checkpoint_close(&cp);
    printf("RESULT: %d/%d checks passed\n", checks - failures, checks);
    return failures ? 1 : 0;
}