/* Copy one pack tensor to the GPU (U8 only). 0 = resident. */
static size_t gr_need(const up_tensor *ut) { return (size_t)ut->rows * ut->cols + (size_t)ut->rows * (ut->cols / UP_G) * 4; }
static int gr_put(model *M, const char *name) {
    const up_tensor *ut = up_find(&M->pk, name);
    if (!ut || M->pk.bits != 8 || ut->cols % UP_G || g_ngrmap >= GRMAP_MAX) return -1;
    int h = gr_alloc(g_gr, (int)ut->rows, (int)ut->cols);
    if (h < 0) return -1;
    size_t ng = ut->cols / UP_G; int step = (int)(((size_t)32 << 20) / ut->cols); if (step < 1) step = 1;
    uint8_t *cb = (uint8_t *)malloc((size_t)step * ut->cols);
    uint16_t *sb = (uint16_t *)malloc((size_t)step * ng * 2);
    float *sf = (float *)malloc((size_t)step * ng * 4);
    int ok = cb && sb && sf;
    for (int r0 = 0; ok && r0 < (int)ut->rows; r0 += step) {
        int n = (int)ut->rows - r0 < step ? (int)ut->rows - r0 : step;
        size_t cl = (size_t)n * ut->cols, sl = (size_t)n * ng * 2;
        if (pread(M->pkfd, cb, cl, (off_t)(ut->coff + (uint64_t)r0 * ut->cols)) != (ssize_t)cl ||
            pread(M->pkfd, sb, sl, (off_t)(ut->soff + (uint64_t)r0 * ng * 2)) != (ssize_t)sl) { ok = 0; break; }
        for (size_t i = 0; i < (size_t)n * ng; i++) sf[i] = up_h2f(sb[i]);
        if (gr_upload(g_gr, h, r0, n, cb, sf)) ok = 0;
    }
    free(cb); free(sb); free(sf);
    if (!ok) return -2;
    g_grmap_ut[g_ngrmap] = ut; g_grmap_h[g_ngrmap] = h; g_ngrmap++;
    return 0;
}
static const char *const LAYER_MATS[8] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                           "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };
/* lm_head first (the biggest single matrix, read every token), then whole
 * layers from the last one down, while they fit. */
static void gr_setup(model *M) {
    if (!g_gpu) { printf("gpu: off (--no-gpu); every matrix on the C path\n"); return; }
    if (!M->have_pack || M->pk.bits != 8) { printf("gpu: not used (the resident lane takes U8 packs only)\n"); return; }
    char why[480]; double t0 = now_s();
    if (gr_open(&g_gr, why, sizeof why)) { g_gr = NULL; printf("gpu: not used (%s); every matrix on the C path\n", why); return; }
    size_t fr = gr_free_bytes(g_gr), keep = (size_t)448 << 20;
    size_t budget = g_gpu_mb >= 0 ? (size_t)g_gpu_mb << 20 : (fr > keep ? fr - keep : 0);
    size_t used = 0; int lm = 0, layers = 0, first = LAYERS;
    const up_tensor *t = up_find(&M->pk, "lm_head.weight");
    if (t && used + gr_need(t) <= budget && gr_put(M, "lm_head.weight") == 0) { used += gr_need(t); lm = 1; }
    char nm[160];
    for (int L = LAYERS - 1; L >= 0; L--) {
        size_t lb = 0; int okL = 1;
        for (int k = 0; k < 8; k++) {
            snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, LAYER_MATS[k]);
            const up_tensor *u = up_find(&M->pk, nm); if (!u) { okL = 0; break; } lb += gr_need(u);
        }
        if (!okL || used + lb > budget) break;
        for (int k = 0; k < 8 && okL; k++) {
            snprintf(nm, sizeof nm, "model.language_model.layers.%d.%s.weight", L, LAYER_MATS[k]);
            if (gr_put(M, nm)) okL = 0;
        }
        if (!okL) break;              /* a part-resident layer is still correct: its sweeps stay on the C path */
        used += lb; layers++; first = L;
    }
    printf("gpu: %s, %.2f GB of weights resident (lm_head %s, %d whole layers%s%d-%d), %.1f s to load; %.2f GB VRAM was free\n",
           gr_device(g_gr), used / 1e9, lm ? "yes" : "no", layers, layers ? ", layers " : "", layers ? first : 0,
           layers ? LAYERS - 1 : 0, now_s() - t0, fr / 1e9);
}
