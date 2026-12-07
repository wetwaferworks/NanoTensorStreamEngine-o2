/* greedy-generate g_gen tokens for a single prompt whose prefill is done;
 * P->n is the current length, logits hold the next-token distribution. */
static void generate(model *M, prompt_t *P, const gtok *T, char *why, size_t wl) {
    char buf[1024]; int nb = 0;
    buf[0] = 0;
    for (int s = 0; s < g_gen;) {
        int nx = argmax(P->logits);
        /* stop tokens: <|end_of_text|> 200001, <|eom|> 200007, <|eot|> 200008 */
        if (is_stop(nx)) {
            printf("  [eos at step %d: %s]\n", s, nx == 200008 ? "eot" : nx == 200007 ? "eom" : "end_of_text");
            break;
        }
        if (P->n >= P->cap || P->n >= MAXPOS) { printf("  [sequence full]\n"); break; }
        int d[SPEC_MAX], nd = g_spec > 0 ? spec_draft(P, nx, g_spec > SPEC_MAX ? SPEC_MAX : g_spec, d) : 0;
        if (nd > g_gen - s - 1) nd = g_gen - s - 1;
        if (nd > P->cap - P->n - 1) nd = P->cap - P->n - 1;
        if (nd > MAXPOS - P->n - 1) nd = MAXPOS - P->n - 1;
        if (nd < 0) nd = 0;
        int base = P->n;
        P->ids[base] = nx;
        for (int i = 0; i < nd; i++) P->ids[base + 1 + i] = d[i];
        P->t0 = base; P->t1 = base + 1 + nd;
        embed_positions(P, P->t0, P->t1);
        g_all_logits = nd > 0;
        int bad = forward_pass(M, P, 1, why, wl);
        g_all_logits = 0;
        if (bad) { fprintf(stderr, "forward failed: %s\n", why); return; }
        add_text(T, nx, buf, &nb, sizeof buf); s++;
        P->n = base + 1;
        if (nd > 0) {
            /* g_spec_logits[i] is the next-token distribution after position base+i */
            int acc = 0;
            while (acc < nd && argmax(g_spec_logits[acc]) == d[acc] && !is_stop(d[acc])) acc++;
            for (int i = 0; i < acc; i++) add_text(T, d[i], buf, &nb, sizeof buf);
            s += acc; P->n = base + 1 + acc;
            memcpy(P->logits, g_spec_logits[acc], VOCAB * sizeof(float));
            g_spec_tried += nd; g_spec_taken += acc;
        }
        g_spec_passes++;
    }
    printf("  generated text: \"%s\"\n", buf);
    if (g_spec > 0) printf("  drafts: %lld proposed, %lld kept, %lld weight sweeps\n", g_spec_tried, g_spec_taken, g_spec_passes);
}
