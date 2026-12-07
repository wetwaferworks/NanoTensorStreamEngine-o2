param([string]$Path, [int]$Upto)
# Rebuilds the engine speed-ups one at a time on top of the committed engine, so each lands as
# its own commit: 1 GPU-resident weights, 2 mirror, 3 drafted tokens, 4 sealed KV file, 5 serve, 6 RAM tier.
$ErrorActionPreference = 'Stop'
$R = 'D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06'
$s = [IO.File]::ReadAllText($Path) -replace "`r`n", "`n"
function Rep([string]$old, [string]$new) {
  $old = $old -replace "`r`n", "`n"; $new = $new -replace "`r`n", "`n"
  $i = $script:s.IndexOf($old)
  if ($i -lt 0) { throw "anchor not found: $($old.Substring(0, [Math]::Min(70, $old.Length)))" }
  if ($script:s.IndexOf($old, $i + 1) -ge 0) { throw "anchor not unique: $($old.Substring(0, [Math]::Min(70, $old.Length)))" }
  $script:s = $script:s.Substring(0, $i) + $new + $script:s.Substring($i + $old.Length)
}
$blk = @{}
Get-ChildItem "$R\blocks\*.c" | % { $blk[$_.BaseName] = [IO.File]::ReadAllText($_.FullName) -replace "`r`n", "`n" }
$a = $blk['a_gpu_map']; $cut = $a.IndexOf("/* drafted-token checking"); $a_gpu = $a.Substring(0, $cut); $a_spec = $a.Substring($cut)
$kvg = "static int g_kv_seal = 0;            /* --kv-seal 8|4: lossy sealed-block KV file; 0 = exact */`n"
$a_spec = $a_spec.Replace($kvg, "")
$sw = $blk['l_switches'] -split "(?<=`n)"
$mo = $blk['m_mirror_open'] -split "(?<=`n)"
$anchorOpen = "        if (g_dio != INVALID_HANDLE_VALUE) g_dio_pfd = M.pkfd;`n    }`n"
$dl = "        else if (!strcmp(a, `"--dump-logits`") && i + 1 < argc)"

if ($Upto -ge 1) {
Rep "    int pfd;                   /* pack file fd */`n    int bits;`n} wmat;" ("    int pfd;                   /* pack file fd */`n    int bits;`n    int gpu;                   /* handle of a GPU-resident copy, or -1 */`n} wmat;`n" + $a_gpu)
Rep "W->rows = rows; W->cols = cols; W->fd = -1; W->pfd = -1;" "W->rows = rows; W->cols = cols; W->fd = -1; W->pfd = -1; W->gpu = -1;"
Rep "W->ut = ut; W->bits = M->pk.bits; W->pfd = M->pkfd;" "W->ut = ut; W->bits = M->pk.bits; W->pfd = M->pkfd; W->gpu = gr_handle_of(ut);"
Rep "/* ================= prompt state ================= */" ($blk['b_gpu_setup'] + "`n/* ================= prompt state ================= */")
Rep "/* y_m = W_m x for several matrices that share the same inputs." ($blk['c_gr_all'] + "/* y_m = W_m x for several matrices that share the same inputs.")
Rep "static void gemm_multi_next(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {`n" ("static void gemm_multi_next(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {`n" + $blk['d_gpu_sweep'])
Rep "next[0].W->pfd != mats[0].W->pfd) { next = NULL; nnext = 0; }" "next[0].W->pfd != mats[0].W->pfd) { next = NULL; nnext = 0; }`n    if (next && gr_all(next, nnext)) { next = NULL; nnext = 0; }   /* that sweep reads nothing from disk */"
Rep $dl ($sw[2] + $sw[3] + $dl)
Rep "M.qk_scale, M.rope_interleaved ? `"interleaved`" : `"half`", M.gate_raw ? `"raw`" : `"normed`", threads);`n" ("M.qk_scale, M.rope_interleaved ? `"interleaved`" : `"half`", M.gate_raw ? `"raw`" : `"normed`", threads);`n" + $blk['n_gpu_call'])
}
if ($Upto -ge 2) {
Rep "typedef struct { int m, r0, n; int pfd; uint64_t caoff" "typedef struct { int m, r0, n; int pfd; int dev; uint64_t caoff"
Rep "    int inflight[FP_SLOTS];" "    int inflight[FP_SLOTS];`n    int dev[FP_SLOTS];        /* which copy of the pack a slot's read went to */"
Rep "static int g_dio_pfd = -1;           /* the pack fd the direct handle belongs to */" ("static int g_dio_pfd = -1;           /* the pack fd the direct handle belongs to */`n" + $blk['e_mirror_globals'])
Rep "    c->m = m; c->r0 = r0; c->n = nrow; c->pfd = W->pfd;" ("    c->m = m; c->r0 = r0; c->n = nrow; c->pfd = W->pfd;`n" + $blk['f_mirror_pick'])
Rep "return a->pfd == b->pfd && a->caoff" "return a->pfd == b->pfd && a->dev == b->dev && a->caoff"
Rep "static void fp_issue_one(HANDLE ev," "static void fp_issue_one(HANDLE h, HANDLE ev,"
Rep "if (!ReadFile(g_dio, buf" "if (!ReadFile(h, buf"
Rep "static void fp_wait_one(OVERLAPPED *ov," "static void fp_wait_one(HANDLE h, OVERLAPPED *ov,"
Rep "GetOverlappedResult(g_dio, ov" "GetOverlappedResult(h, ov"
Rep "    fp_issue_one(T->ev[sl][0], &T->ov[sl][0]," "    HANDLE h = c->dev ? g_dio2 : g_dio; T->dev[sl] = c->dev;`n    fp_issue_one(h, T->ev[sl][0], &T->ov[sl][0],"
Rep "    fp_issue_one(T->ev[sl][1], &T->ov[sl][1]," "    fp_issue_one(h, T->ev[sl][1], &T->ov[sl][1],"
Rep "    fp_wait_one(&T->ov[sl][0]," "    HANDLE h = T->dev[sl] ? g_dio2 : g_dio;`n    fp_wait_one(h, &T->ov[sl][0],"
Rep "    fp_wait_one(&T->ov[sl][1]," "    fp_wait_one(h, &T->ov[sl][1],"
Rep "const char *reffile = NULL, *dumpref = NULL, *dumplogits = NULL, *kvpath = NULL;" "const char *reffile = NULL, *dumpref = NULL, *dumplogits = NULL, *kvpath = NULL, *mirror = NULL;"
Rep "        else if (!strcmp(a, `"--no-gpu`")) g_gpu = 0;" ($sw[0] + $sw[1] + "        else if (!strcmp(a, `"--no-gpu`")) g_gpu = 0;")
Rep $anchorOpen ($anchorOpen + ($mo[2..($mo.Count - 1)] -join ''))
}
if ($Upto -ge 3) {
Rep "    for (int i = 0; i < g_ngrmap; i++) if (g_grmap_ut[i] == ut) return g_grmap_h[i];`n    return -1;`n}`n" ("    for (int i = 0; i < g_ngrmap; i++) if (g_grmap_ut[i] == ut) return g_grmap_h[i];`n    return -1;`n}`n" + $a_spec)
Rep "    /* final norm + lm_head for each prompt's last processed position */`n" ($blk['g_all_logits'] + "    /* final norm + lm_head for each prompt's last processed position */`n")
Rep "/* greedy-generate g_gen tokens for a single prompt whose prefill is done;" ($blk['h_spec_helpers'] + "/* greedy-generate g_gen tokens for a single prompt whose prefill is done;")
$g0 = $s.IndexOf("/* greedy-generate g_gen tokens for a single prompt whose prefill is done;"); $g1 = $s.IndexOf("int main(int argc, char **argv) {")
if ($g0 -lt 0 -or $g1 -lt $g0) { throw "generate region not found" }
$s = $s.Substring(0, $g0) + $blk['i_generate'] + "`n" + $s.Substring($g1)
Rep $dl ($sw[4] + $sw[5] + $dl)
Rep $anchorOpen ($anchorOpen + $mo[1])
}
if ($Upto -ge 4) {
Rep "static long long g_spec_tried = 0, g_spec_taken = 0, g_spec_passes = 0;`n" ("static long long g_spec_tried = 0, g_spec_taken = 0, g_spec_passes = 0;`n" + $kvg)
Rep "/* ================= reporting helpers ================= */" ($blk['k_kv_seal'] + "`n/* ================= reporting helpers ================= */")
Rep "        int reuse = kvpath ? kv_load(kvpath, &M, &P) : 0;" "        int reuse = kvpath ? kv_load_any(kvpath, &M, &P) : 0;"
Rep "        if (kvpath && kv_save(kvpath, &M, &P)) fprintf(stderr, `"kv: could not save %s\n`", kvpath);" "        if (kvpath && kv_save_any(kvpath, &M, &P)) fprintf(stderr, `"kv: could not save %s\n`", kvpath);"
Rep $dl ($sw[6] + $dl)
Rep $anchorOpen ($anchorOpen + $mo[0])
}
if ($Upto -ge 5) {
Rep "    if (!strcmp(mode, `"validate`")) {`n        /* prompts, tokenized once */" ($blk['o_serve'] + "    if (!strcmp(mode, `"validate`")) {`n        /* prompts, tokenized once */")
}
[IO.File]::WriteAllText($Path, $s)
if ($Upto -ge 6) { & "$R\apply-spec.ps1" -Spec "$R\spec-engine-ramtier.txt" -Target $Path }
"stage $Upto written"

