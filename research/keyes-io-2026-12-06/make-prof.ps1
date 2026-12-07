# Builds Keyes's measurement copy of the Glimmer live engine from the committed HEAD (Cortana holds the file;
# this copy lives only in D:\scratch\keyes-residency-2026-12-06 and is never committed into her file).
$ErrorActionPreference = 'Stop'
$K = 'D:\scratch\keyes-residency-2026-12-06'; $T = 'D:\scratch\ntse-o2-2026-12-05'
$env:Path = "C:\Program Files\Git\cmd;C:\msys64\ucrt64\bin;" + $env:Path
$head = (& git -C $T rev-parse --short HEAD).Trim()
$s = (& git -C $T show HEAD:main/tools/nq2_glimmer_live.c | Out-String) -replace "`r`n", "`n"
[IO.File]::WriteAllText("$K\base-$head.c", $s)
function Rep([string]$old, [string]$new, [switch]$All) {
  $i = $script:s.IndexOf($old); if ($i -lt 0) { throw "anchor not found: $($old.Substring(0, [Math]::Min(70, $old.Length)))" }
  if (-not $All -and $script:s.IndexOf($old, $i + 1) -ge 0) { throw "anchor not unique: $($old.Substring(0, [Math]::Min(70, $old.Length)))" }
  $script:s = $script:s.Replace($old, $new)
}
Rep "static fp_thread g_fp[FP_MAXT];`n" @"
static fp_thread g_fp[FP_MAXT];
/* --io-prof (Keyes, measurement only): where decode time goes. Per worker: time blocked on
 * reads vs time computing; per sweep kind (disk, RAM tier, GPU, original path): wall time;
 * and how many chunk reads are in flight each time one is issued. Prints nothing and costs
 * nothing unless the switch is given. --io-depth 1|2: chunk reads a worker keeps in flight. */
static int g_ioprof = 0, g_iodepth = 2;
static double g_pw_wait[FP_MAXT], g_pw_comp[FP_MAXT];
static double g_t_disk, g_t_ram, g_t_gpu, g_t_orig; static long long g_n_disk, g_n_ram, g_n_gpu, g_n_orig, g_b_disk;
static atomic_int g_qd_now; static atomic_llong g_qd_sum, g_qd_n; static atomic_int g_qd_max;

"@
Rep "    fp_issue_one(h, T->ev[sl][1], &T->ov[sl][1], T->sbuf[sl], c->saoff, c->ssz, name);`n    T->inflight[sl] = 1;`n" @"
    fp_issue_one(h, T->ev[sl][1], &T->ov[sl][1], T->sbuf[sl], c->saoff, c->ssz, name);
    T->inflight[sl] = 1;
    if (g_ioprof) { int q = atomic_fetch_add(&g_qd_now, 1) + 1; atomic_fetch_add(&g_qd_sum, q); atomic_fetch_add(&g_qd_n, 1);
        int mx = atomic_load(&g_qd_max); while (q > mx && !atomic_compare_exchange_weak(&g_qd_max, &mx, q)) {} }

"@
Rep "    fp_wait_one(h, &T->ov[sl][1], c ? c->sdelta + c->slen : 0, name);`n    T->inflight[sl] = 0;`n" @"
    fp_wait_one(h, &T->ov[sl][1], c ? c->sdelta + c->slen : 0, name);
    T->inflight[sl] = 0;
    if (g_ioprof) atomic_fetch_sub(&g_qd_now, 1);

"@
Rep '            fp_wait(T, J->la, &pre, "lookahead");' '            { double w0 = g_ioprof ? now_s() : 0; fp_wait(T, J->la, &pre, "lookahead"); if (g_ioprof) g_pw_wait[J->tid] += now_s() - w0; }'
Rep '            fp_compute(J, &pre, T->cbuf[J->la], T->sbuf[J->la], q, sd, out);' '            { double w0 = g_ioprof ? now_s() : 0; fp_compute(J, &pre, T->cbuf[J->la], T->sbuf[J->la], q, sd, out); if (g_ioprof) g_pw_comp[J->tid] += now_s() - w0; }'
Rep '        if (direct) fp_wait(T, s, &ck[s], J->mats[ck[s].m].W->name);' '        if (direct) { double w0 = g_ioprof ? now_s() : 0; fp_wait(T, s, &ck[s], J->mats[ck[s].m].W->name); if (g_ioprof) g_pw_wait[J->tid] += now_s() - w0; }'
Rep '        fp_compute(J, &ck[s], T->cbuf[s], T->sbuf[s], q, sd, out);' '        { double w0 = g_ioprof ? now_s() : 0; fp_compute(J, &ck[s], T->cbuf[s], T->sbuf[s], q, sd, out); if (g_ioprof) g_pw_comp[J->tid] += now_s() - w0; }'
Rep "        for (int k = 0; k < 2; k++) {`n            int sl = (s + k) & 1;" "        for (int k = 0; k < g_iodepth; k++) {`n            int sl = (s + k) & 1;"
Rep "static void gemm_multi_next(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {`n" "static void gemm_multi_next_raw(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {`n"
Rep "}static void gemm_multi(const fp_mat *mats, int nm, const float **xs, int nv) {" @"
}
static void gemm_multi_next(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {
    if (!g_ioprof) { gemm_multi_next_raw(mats, nm, xs, nv, next, nnext); return; }
    int kind = gr_all(mats, nm) ? 2 : (!fp_all_usable(mats, nm) || nm > 8) ? 3 : rr_all(mats, nm) ? 1 : 0;
    double t0 = now_s();
    gemm_multi_next_raw(mats, nm, xs, nv, next, nnext);
    double dt = now_s() - t0;
    if (kind == 0) { g_t_disk += dt; g_n_disk++; for (int m = 0; m < nm; m++) g_b_disk += (long long)mats[m].W->rows * (long long)(fp_rowbytes(mats[m].W) + (size_t)(mats[m].W->cols / UP_G) * 2); }
    else if (kind == 1) { g_t_ram += dt; g_n_ram++; } else if (kind == 2) { g_t_gpu += dt; g_n_gpu++; } else { g_t_orig += dt; g_n_orig++; }
}
static void prof_reset(void) {
    for (int i = 0; i < FP_MAXT; i++) g_pw_wait[i] = g_pw_comp[i] = 0;
    g_t_disk = g_t_ram = g_t_gpu = g_t_orig = 0; g_n_disk = g_n_ram = g_n_gpu = g_n_orig = g_b_disk = 0;
    atomic_store(&g_qd_sum, 0); atomic_store(&g_qd_n, 0); atomic_store(&g_qd_max, 0);
}
static void prof_print(int made, double dg) {
    if (!g_ioprof || made < 1) return;
    int nt = g_threads < FP_MAXT ? g_threads : FP_MAXT; double w = 0, c = 0, wmax = 0;
    for (int i = 0; i < nt; i++) { w += g_pw_wait[i]; c += g_pw_comp[i]; if (g_pw_wait[i] > wmax) wmax = g_pw_wait[i]; }
    double other = dg - g_t_disk - g_t_ram - g_t_gpu - g_t_orig;
    printf("io-prof per token: wall %.3f s = disk sweeps %.3f s (%lld sweeps, %.2f GB, %.2f GB/s while sweeping) + RAM tier %.3f s + GPU %.3f s + original path %.3f s + other %.3f s\n",
        dg / made, g_t_disk / made, g_n_disk / made, g_b_disk / 1e9 / made, g_t_disk > 0 ? g_b_disk / 1e9 / g_t_disk : 0.0, g_t_ram / made, g_t_gpu / made, g_t_orig / made, other / made);
    printf("io-prof per token, per worker (avg of %d): blocked on reads %.3f s, computing %.3f s, idle/overhead in disk sweeps %.3f s; chunk reads in flight at issue: avg %.1f, max %d (x2 requests: codes + scales); io-depth %d\n",
        nt, w / nt / made, c / nt / made, (g_t_disk - (w + c) / nt) / made, atomic_load(&g_qd_n) ? (double)atomic_load(&g_qd_sum) / atomic_load(&g_qd_n) : 0.0, atomic_load(&g_qd_max), g_iodepth);
    fflush(stdout);
}
static void gemm_multi(const fp_mat *mats, int nm, const float **xs, int nv) {
"@
Rep "int n0 = P.n; double tg = now_s();" "int n0 = P.n; prof_reset(); double tg = now_s();" -All
Rep 'printf("decode: %.1f s for %d tokens (%.2f s per token)\n", dg, made, made ? dg / made : 0.0);' 'printf("decode: %.1f s for %d tokens (%.2f s per token)\n", dg, made, made ? dg / made : 0.0); prof_print(made, dg);' -All
Rep 'else if (!strcmp(a, "--no-ram")) g_ram_mb = 0;' 'else if (!strcmp(a, "--no-ram")) g_ram_mb = 0;
        else if (!strcmp(a, "--io-prof")) g_ioprof = 1;
        else if (!strcmp(a, "--io-depth") && i + 1 < argc) { g_iodepth = atoi(argv[++i]); if (g_iodepth < 1) g_iodepth = 1; if (g_iodepth > 2) g_iodepth = 2; }'
[IO.File]::WriteAllText("$K\prof.c", $s)
Set-Location "$T\main\tools"
& gcc -O3 -march=native -std=gnu11 -Wall -Wno-misleading-indentation -I . -I ..\accel\src -o "$K\nq2_glimmer_keyes.exe" "$K\prof.c" ..\accel\src\glimmer_resident.c -lm -lpthread 2>&1
"gcc exit $LASTEXITCODE (base $head)"