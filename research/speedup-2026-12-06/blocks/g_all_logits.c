    /* drafted-token check: final norm + lm_head for every position of this
     * pass (each row of lm_head is computed exactly as for one position) */
    if (g_all_logits && np == 1 && g_upto >= LAYERS) {
        prompt_t *P = &ps[0]; int n = P->t1 - P->t0;
        const float *xa[SPEC_MAX + 1]; float *ya[SPEC_MAX + 1];
        for (int i = 0; i < n; i++) {
            int t = P->t0 + i;
            rmsnorm(P->x + (size_t)t * HID, M->n_final, P->h + (size_t)t * HID, HID, EPS_PRE);
            if (!g_spec_logits[i]) g_spec_logits[i] = (float *)malloc(VOCAB * sizeof(float));
            xa[i] = P->h + (size_t)t * HID; ya[i] = g_spec_logits[i];
        }
        gemm(&g_lmhead, xa, ya, n);
        for (int i = 0; i < n; i++)
            for (int v = 0; v < VOCAB; v++) { double z = ya[i][v] * OUT_MULT; ya[i][v] = (float)(SOFT_CAP * tanh(z / SOFT_CAP)); }
        memcpy(P->logits, ya[n - 1], VOCAB * sizeof(float));
        free(xs); free(ys); free(ysb); free(scores);
        return 0;
    }
