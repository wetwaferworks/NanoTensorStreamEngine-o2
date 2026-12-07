/* ---- the engine run: one-shot or resident ----
 * One-shot (resident = false): a fresh engine process per interpretation, as before.
 * Resident (the default for the pet): one engine process per bound pack, started on the
 * first interpretation and kept until the pack changes or the adapter is destroyed. It
 * keeps the model open, the GPU-resident weights loaded, and the last chat's keys and
 * values, so a reply does not pay for start-up or for re-reading a prompt prefix it has
 * already processed. The engine's reply is the same either way: greedy decoding, and the
 * cache only skips positions whose token ids match exactly (checked bit for bit). */
static int gl_build_argv(const pchie_glimmer_process *g, const char **argv, char *threads, char *gen, char *spec) {
    int n = 0;
    snprintf(threads, 16, "%d", g->threads);
    snprintf(gen, 16, "%d", g->max_new);
    snprintf(spec, 16, "%d", g->spec);
    argv[n++] = g->engine; argv[n++] = "--ckpt"; argv[n++] = g->ckpt; argv[n++] = "--pack"; argv[n++] = g->pack;
    argv[n++] = "--threads"; argv[n++] = threads;
    if (g->mirror[0]) { argv[n++] = "--mirror"; argv[n++] = g->mirror; }
    if (g->kv[0]) { argv[n++] = "--kv"; argv[n++] = g->kv; }
    if (!g->gpu) argv[n++] = "--no-gpu";
    if (g->spec > 0) { argv[n++] = "--spec"; argv[n++] = spec; } else argv[n++] = "--no-spec";
    return n;
}

#if defined(_WIN32)
static bool gl_read_until_end(HANDLE rd, pchie_buf *out) {
    char chunk[4096];
    DWORD got = 0;
    for (;;) {
        const char *s = pchie_buf_cstr(out);
        const size_t n = out->len;
        if (s && ((n >= 6 && !memcmp(s + n - 6, "@@end\n", 6)) || (n >= 7 && !memcmp(s + n - 7, "@@end\r\n", 7)))) return true;
        if (!ReadFile(rd, chunk, sizeof chunk, &got, NULL) || got == 0) return false;
        if (!pchie_buf_append(out, chunk, got)) return false;
    }
}
static void gl_child_stop(pchie_glimmer_process *g) {
    if (!g->child_up) return;
    DWORD w = 0;
    WriteFile((HANDLE)g->child_in, "quit\n", 5, &w, NULL);
    CloseHandle((HANDLE)g->child_in);
    if (WaitForSingleObject((HANDLE)g->child_proc, 30000) != WAIT_OBJECT_0) TerminateProcess((HANDLE)g->child_proc, 1);
    CloseHandle((HANDLE)g->child_out);
    CloseHandle((HANDLE)g->child_proc);
    g->child_up = false;
}
static bool gl_child_start(pchie_glimmer_process *g, pchie_err *err) {
    const char *argv[24];
    char threads[16], gen[16], spec[16];
    int n = gl_build_argv(g, argv, threads, gen, spec);
    argv[n++] = "serve";
    argv[n] = NULL;
    pchie_buf cmd;
    pchie_buf_init(&cmd);
    bool ok = true;
    for (int i = 0; argv[i] && ok; ++i) {
        if (i) ok = pchie_buf_append_str(&cmd, " ");
        if (ok) ok = append_quoted(&cmd, argv[i]);
    }
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof sa);
    sa.nLength = sizeof sa;
    sa.bInheritHandle = TRUE;
    HANDLE ord = NULL, owr = NULL, ird = NULL, iwr = NULL;
    if (!ok || !pchie_buf_cstr(&cmd) || !CreatePipe(&ord, &owr, &sa, 0) || !CreatePipe(&ird, &iwr, &sa, 0)) {
        pchie_buf_free(&cmd);
        if (err) pchie_err_set(err, "glimmer: could not set up the resident engine's pipes");
        return false;
    }
    SetHandleInformation(ord, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(iwr, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = owr;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = ird;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof pi);
    const double t0 = wall_seconds();
    const BOOL started = CreateProcessA(NULL, (char *)cmd.data, NULL, NULL, TRUE,
                                        BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    CloseHandle(owr);
    CloseHandle(ird);
    pchie_buf_free(&cmd);
    if (!started) {
        CloseHandle(ord);
        CloseHandle(iwr);
        if (err) pchie_err_set(err, "glimmer: could not start the resident engine %s (Windows error %lu)", g->engine, GetLastError());
        return false;
    }
    CloseHandle(pi.hThread);
    g->child_proc = pi.hProcess;
    g->child_in = iwr;
    g->child_out = ord;
    g->child_up = true;
    pchie_buf_free(&g->start_raw);
    pchie_buf_init(&g->start_raw);
    if (!gl_read_until_end(ord, &g->start_raw)) {
        gl_child_stop(g);
        if (err) pchie_err_set(err, "glimmer: the resident engine stopped while starting");
        return false;
    }
    g->start_seconds = wall_seconds() - t0;
    ++g->starts;
    return true;
}
static int gl_run(pchie_glimmer_process *g, const char *ids, pchie_buf *out, pchie_err *err) {
    if (!g->resident) {
        const char *argv[24];
        char threads[16], gen[16], spec[16];
        int n = gl_build_argv(g, argv, threads, gen, spec);
        argv[n++] = "--gen"; argv[n++] = gen; argv[n++] = "runids"; argv[n++] = ids; argv[n] = NULL;
        return pchie_run_capture(argv, out, err);
    }
    if (!g->child_up && !gl_child_start(g, err)) return -1;
    pchie_buf req;
    pchie_buf_init(&req);
    bool ok = pchie_buf_printf(&req, "runids %d %s\n", g->max_new, ids) && pchie_buf_cstr(&req);
    DWORD w = 0;
    if (ok) ok = WriteFile((HANDLE)g->child_in, req.data, (DWORD)req.len, &w, NULL) && w == req.len;
    pchie_buf_free(&req);
    if (ok) ok = gl_read_until_end((HANDLE)g->child_out, out);
    if (!ok) {
        gl_child_stop(g);
        if (err) pchie_err_set(err, "glimmer: the resident engine stopped answering");
        return -1;
    }
    const char *s = pchie_buf_cstr(out);
    return s && strstr(s, "serve: ") ? 1 : 0;
}
#else
static void gl_child_stop(pchie_glimmer_process *g) { (void)g; }
static int gl_run(pchie_glimmer_process *g, const char *ids, pchie_buf *out, pchie_err *err) {
    /* The resident engine is Windows-only so far; elsewhere every run is one-shot. */
    const char *argv[24];
    char threads[16], gen[16], spec[16];
    int n = gl_build_argv(g, argv, threads, gen, spec);
    argv[n++] = "--gen"; argv[n++] = gen; argv[n++] = "runids"; argv[n++] = ids; argv[n] = NULL;
    return pchie_run_capture(argv, out, err);
}
#endif

