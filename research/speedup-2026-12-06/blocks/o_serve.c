    /* serve: a resident engine. Requests arrive one a line on stdin,
     *   runids GEN id,id,...
     * and each answer is the same report runids prints, ending with "@@end".
     * The model, the GPU-resident weights and the last chat's keys and values
     * stay in memory, so a growing chat only prefills its new tokens. */
    if (!strcmp(mode, "serve")) {
        static char line[1 << 16];
        static int pids[MAXPOS];
        prompt_t S; int have = 0;
        printf("serve: ready\n@@end\n"); fflush(stdout);
        while (fgets(line, sizeof line, stdin)) {
            if (!strncmp(line, "quit", 4)) break;
            if (strncmp(line, "runids ", 7)) { printf("serve: unknown request\n@@end\n"); fflush(stdout); continue; }
            char *s = line + 7, *e;
            int gen = (int)strtol(s, &e, 10); s = e; while (*s == ' ') s++;
            int pn = 0;
            while (*s && pn < MAXPOS) { long v = strtol(s, &e, 10); if (e == s) break; pids[pn++] = (int)v; s = (*e == ',') ? e + 1 : e; }
            if (pn < 1 || gen < 0 || pn + gen + 1 > MAXPOS) { printf("serve: bad request (%d prompt ids, gen %d)\n@@end\n", pn, gen); fflush(stdout); continue; }
            prompt_t P; prompt_alloc(&P, pn + gen + 1);
            P.n = pn; memcpy(P.ids, pids, (size_t)pn * sizeof(int));
            int reuse = 0; const char *from = "none";
            if (have) {
                while (reuse < S.n && reuse < pn && S.ids[reuse] == pids[reuse]) reuse++;
                if (reuse >= pn) reuse = pn - 1;
                for (int L = 0; L < LAYERS; L++) {
                    memcpy(P.kc[L], S.kc[L], (size_t)reuse * KVDIM * sizeof(float));
                    memcpy(P.vc[L], S.vc[L], (size_t)reuse * KVDIM * sizeof(float));
                }
                prompt_free(&S); have = 0; from = "memory";
            } else if (kvpath) { reuse = kv_load_any(kvpath, &M, &P); from = kvpath; }
            printf("kv: reused %d of %d prompt positions from %s\n", reuse, pn, from);
            P.t0 = reuse; P.t1 = pn;
            double ts = now_s();
            embed_positions(&P, reuse, pn);
            if (forward_pass(&M, &P, 1, why, sizeof why)) { printf("serve: forward failed: %s\n@@end\n", why); fflush(stdout); prompt_free(&P); continue; }
            printf("prefill: %.1f s for %d positions\n", now_s() - ts, pn - reuse);
            print_top5("next-token", &P, &TK);
            g_gen = gen;
            if (gen > 0) {
                int n0 = P.n; double tg = now_s();
                generate(&M, &P, &TK, why, sizeof why);
                int made = P.n - n0; double dg = now_s() - tg;
                printf("decode: %.1f s for %d tokens (%.2f s per token)\n", dg, made, made ? dg / made : 0.0);
            }
            if (kvpath && kv_save_any(kvpath, &M, &P)) fprintf(stderr, "kv: could not save %s\n", kvpath);
            S = P; have = 1;
            printf("@@end\n"); fflush(stdout);
        }
        if (have) prompt_free(&S);
        gr_close(g_gr);
        return 0;
    }

