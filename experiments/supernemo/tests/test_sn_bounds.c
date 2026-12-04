/* test_sn_bounds.c - regression for SuperNemo SIMD tails, GEMM max_cols,
 * hostile geometry, and rejected negative / wrapping row ranges.
 * Pure C99, no locks.
 */
#include "../src/sn_gemm.h"
#include "../src/sn_pack.h"
#include "../src/sn_pqk.h"
#include "../src/sn_model.h"
#include "../src/sn_vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#  include <direct.h>
#  define MKDIR(p) _mkdir(p)
#else
#  include <sys/stat.h>
#  define MKDIR(p) mkdir((p), 0700)
#endif

static int passes, fails;
#define CHECK(c, ...) do { if (c) { passes++; printf("PASS "); } else { fails++; printf("FAIL "); } printf(__VA_ARGS__); printf("\n"); } while (0)

static float ref_dot(const float *a, const float *b, int n)
{
    float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
}

static int nearly(float a, float b)
{
    float d = a - b; if (d < 0) d = -d;
    float s = (a < 0 ? -a : a) + (b < 0 ? -b : b);
    return d <= 1e-5f * (1.0f + s);
}

static void test_simd_tails(void)
{
    int lens[] = {1, 7, 8, 9, 12, 15, 16, 17, 588};
    for (size_t t = 0; t < sizeof lens / sizeof lens[0]; t++) {
        int n = lens[t];
        float *a = (float *)malloc((size_t)n * 4), *b = (float *)malloc((size_t)n * 4);
        float *y = (float *)malloc((size_t)n * 4), *yr = (float *)malloc((size_t)n * 4);
        if (!a || !b || !y || !yr) { CHECK(0, "alloc n=%d", n); free(a); free(b); free(y); free(yr); return; }
        for (int i = 0; i < n; i++) { a[i] = 0.01f * (float)(i + 1); b[i] = 0.02f * (float)(n - i); y[i] = 1.0f; yr[i] = 1.0f; }
        float d = sn_dot(a, b, n), dr = ref_dot(a, b, n);
        CHECK(nearly(d, dr), "sn_dot n=%d simd=%d", n, sn_gemm_simd());
        sn_axpy(y, 1.5f, a, n);
        for (int i = 0; i < n; i++) yr[i] += 1.5f * a[i];
        int ok = 1; for (int i = 0; i < n; i++) if (!nearly(y[i], yr[i])) ok = 0;
        CHECK(ok, "sn_axpy n=%d", n);

        /* one row of GEMM against a 3-token batch, K = n */
        int N = 3, R = 1, K = n;
        float *W = a, *X = (float *)malloc((size_t)N * (size_t)K * 4);
        float *Y = (float *)malloc((size_t)N * (size_t)R * 4);
        float *Yref = (float *)malloc((size_t)N * (size_t)R * 4);
        if (!X || !Y || !Yref) { CHECK(0, "gemm alloc n=%d", n); }
        else {
            for (int i = 0; i < N * K; i++) X[i] = 0.03f * (float)(i + 3);
            sn_gemm_rows(W, 1, K, X, N, NULL, 0, R, Y, 0);
            for (int i = 0; i < N; i++) {
                float s = 0; for (int k = 0; k < K; k++) s += W[k] * X[i * K + k];
                Yref[i] = s;
            }
            ok = 1; for (int i = 0; i < N; i++) if (!nearly(Y[i], Yref[i])) ok = 0;
            CHECK(ok, "sn_gemm_rows K=%d", K);
        }
        free(a); free(b); free(y); free(yr); free(X); free(Y); free(Yref);
    }
}

static void write_text(const char *path, const char *s)
{
    FILE *f = fopen(path, "wb");
    if (f) { fputs(s, f); fclose(f); }
}

static void test_geom(void)
{
    MKDIR("testdata");
    MKDIR("testdata/_bounds");
    const char *good =
        "{"
        "\"llm_config\":{"
        "\"hidden_size\": 256, \"vocab_size\": 128, \"mamba_num_heads\": 4, \"mamba_head_dim\": 16,"
        "\"ssm_state_size\": 8, \"n_groups\": 2, \"num_attention_heads\": 4, \"num_key_value_heads\": 2,"
        "\"head_dim\": 32, \"n_routed_experts\": 8, \"num_experts_per_tok\": 2,"
        "\"moe_intermediate_size\": 64, \"moe_latent_size\": 32,"
        "\"moe_shared_expert_intermediate_size\": 64,"
        "\"layers_block_type\": [\"mamba\", \"moe\", \"attention\"]"
        "}}";
    write_text("testdata/_bounds/ok.json", good);
    sn_geom g;
    CHECK(sn_geom_load(&g, "testdata/_bounds/ok.json") == 0, "valid geometry loads");
    CHECK(g.hidden == 256 && g.a_kv == 2 && g.n_layers == 3, "valid geometry fields");

    const char *akv0 =
        "{"
        "\"llm_config\":{"
        "\"hidden_size\": 256, \"vocab_size\": 128, \"mamba_num_heads\": 4, \"mamba_head_dim\": 16,"
        "\"ssm_state_size\": 8, \"n_groups\": 2, \"num_attention_heads\": 4, \"num_key_value_heads\": 0,"
        "\"head_dim\": 32, \"n_routed_experts\": 8, \"num_experts_per_tok\": 2,"
        "\"moe_intermediate_size\": 64, \"moe_latent_size\": 32,"
        "\"moe_shared_expert_intermediate_size\": 64,"
        "\"layers_block_type\": [\"mamba\"]"
        "}}";
    write_text("testdata/_bounds/akv0.json", akv0);
    CHECK(sn_geom_load(&g, "testdata/_bounds/akv0.json") != 0, "a_kv=0 is refused (no SIGFPE)");

    const char *vis_ok =
        "{"
        "\"vision_config\":{"
        "\"hidden_size\": 32, \"num_hidden_layers\": 1, \"num_attention_heads\": 4,"
        "\"num_cls_tokens\": 1, \"num_registers\": 0, \"patch_size\": 16, \"max_img_size\": 256,"
        "\"mlp_ratio\": 4.0, \"layer_norm_eps\": 1e-6"
        "},"
        "\"projector_hidden_size\": 64, \"downsample_ratio\": 0.5"
        "}";
    write_text("testdata/_bounds/vis.json", vis_ok);
    sn_vgeom vg;
    CHECK(sn_vgeom_load(&vg, "testdata/_bounds/vis.json", 256) == 0, "valid vision geometry loads");

    const char *vis_bad =
        "{"
        "\"vision_config\":{"
        "\"hidden_size\": 32, \"num_hidden_layers\": 1, \"num_attention_heads\": 4,"
        "\"num_cls_tokens\": 1, \"num_registers\": 0, \"patch_size\": 0, \"max_img_size\": 256,"
        "\"mlp_ratio\": 4.0, \"layer_norm_eps\": 1e-6"
        "},"
        "\"projector_hidden_size\": 64, \"downsample_ratio\": 0.5"
        "}";
    write_text("testdata/_bounds/vis0.json", vis_bad);
    CHECK(sn_vgeom_load(&vg, "testdata/_bounds/vis0.json", 256) != 0, "patch_size=0 is refused");
}

static void test_ranges(void)
{
    sn_pack p;
    memset(&p, 0, sizeof p);
    p.pq_d = 4; p.block = 256; p.entries = 256; p.nsub = 64;
    sn_tensor t;
    memset(&t, 0, sizeof t);
    t.count = 256ull * 16ull;
    t.nblocks = 16;
    t.raw = 0;
    float y[16];
    CHECK(sn_pq_rows(&p, NULL, &t, NULL, 16, NULL, NULL, -1, 4, y) != 0, "sn_pq_rows refuses r0 < 0");
    CHECK(sn_pq_rows(&p, NULL, &t, NULL, 16, NULL, NULL, 4, 4, y) != 0, "sn_pq_rows refuses r1 <= r0");
    t.raw = 1;
    CHECK(sn_raw_rows(&p, NULL, &t, 16, NULL, -5, 2, y) != 0, "sn_raw_rows refuses r0 < 0");
    CHECK(sn_expand(&p, NULL, &t, (uint64_t)-2, 4, y) != 0, "sn_expand refuses wrapping first+n");
    CHECK(sn_raw_read16(&p, NULL, &t, t.count - 1, 3, (uint16_t *)y) != 0, "sn_raw_read16 refuses past end");
}

int main(void)
{
    test_simd_tails();
    test_geom();
    test_ranges();
    printf("%d PASS / %d FAIL\n", passes, fails);
    return fails ? 1 : 0;
}
