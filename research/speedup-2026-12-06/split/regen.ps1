$ErrorActionPreference = 'Stop'
$path = 'D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\split\regen.c'
$s = [IO.File]::ReadAllText($path) -replace "`r`n", "`n"
function Rep([string]$old, [string]$new) {
  $old = $old -replace "`r`n", "`n"; $new = $new -replace "`r`n", "`n"
  $i = $script:s.IndexOf($old)
  if ($i -lt 0) { throw "anchor not found: $($old.Substring(0, [Math]::Min(70, $old.Length)))" }
  if ($script:s.IndexOf($old, $i + 1) -ge 0) { throw "anchor not unique: $($old.Substring(0, [Math]::Min(70, $old.Length)))" }
  $script:s = $script:s.Substring(0, $i) + $new + $script:s.Substring($i + $old.Length)
}
$blk = @{}
Get-ChildItem "D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\blocks\*.c" | % { $blk[$_.BaseName] = [IO.File]::ReadAllText($_.FullName) -replace "`r`n", "`n" }

# --- GPU-resident matrices ---
Rep "    int pfd;                   /* pack file fd */`n    int bits;`n} wmat;" ("    int pfd;                   /* pack file fd */`n    int bits;`n    int gpu;                   /* handle of a GPU-resident copy, or -1 */`n} wmat;`n" + $blk['a_gpu_map'])
Rep "W->rows = rows; W->cols = cols; W->fd = -1; W->pfd = -1;" "W->rows = rows; W->cols = cols; W->fd = -1; W->pfd = -1; W->gpu = -1;"
Rep "W->ut = ut; W->bits = M->pk.bits; W->pfd = M->pkfd;" "W->ut = ut; W->bits = M->pk.bits; W->pfd = M->pkfd; W->gpu = gr_handle_of(ut);"
Rep "/* ================= prompt state ================= */" ($blk['b_gpu_setup'] + "`n/* ================= prompt state ================= */")
Rep "/* y_m = W_m x for several matrices that share the same inputs." ($blk['c_gr_all'] + "/* y_m = W_m x for several matrices that share the same inputs.")
Rep "static void gemm_multi_next(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {`n" ("static void gemm_multi_next(const fp_mat *mats, int nm, const float **xs, int nv, const fp_mat *next, int nnext) {`n" + $blk['d_gpu_sweep'])
Rep "next[0].W->pfd != mats[0].W->pfd) { next = NULL; nnext = 0; }" "next[0].W->pfd != mats[0].W->pfd) { next = NULL; nnext = 0; }`n    if (next && gr_all(next, nnext)) { next = NULL; nnext = 0; }   /* that sweep reads nothing from disk */"

# --- mirror: a second copy of the pack on another drive ---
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

# --- every position's logits, for checking drafted tokens ---
Rep "    /* final norm + lm_head for each prompt's last processed position */`n" ($blk['g_all_logits'] + "    /* final norm + lm_head for each prompt's last processed position */`n")
Rep "/* greedy-generate g_gen tokens for a single prompt whose prefill is done;" ($blk['h_spec_helpers'] + "/* greedy-generate g_gen tokens for a single prompt whose prefill is done;")

# --- sealed-block KV file (lossy, opt-in) ---
Rep "/* ================= reporting helpers ================= */" ($blk['k_kv_seal'] + "`n/* ================= reporting helpers ================= */")

# --- switches ---
Rep "const char *reffile = NULL, *dumpref = NULL, *dumplogits = NULL, *kvpath = NULL;" "const char *reffile = NULL, *dumpref = NULL, *dumplogits = NULL, *kvpath = NULL, *mirror = NULL;"
Rep "        else if (!strcmp(a, `"--dump-logits`") && i + 1 < argc)" ($blk['l_switches'] + "        else if (!strcmp(a, `"--dump-logits`") && i + 1 < argc)")
Rep "        if (g_dio != INVALID_HANDLE_VALUE) g_dio_pfd = M.pkfd;`n    }" ("        if (g_dio != INVALID_HANDLE_VALUE) g_dio_pfd = M.pkfd;`n    }`n" + $blk['m_mirror_open'])
Rep "M.qk_scale, M.rope_interleaved ? `"interleaved`" : `"half`", M.gate_raw ? `"raw`" : `"normed`", threads);`n" ("M.qk_scale, M.rope_interleaved ? `"interleaved`" : `"half`", M.gate_raw ? `"raw`" : `"normed`", threads);`n" + $blk['n_gpu_call'])
Rep "        int reuse = kvpath ? kv_load(kvpath, &M, &P) : 0;" "        int reuse = kvpath ? kv_load_any(kvpath, &M, &P) : 0;"
Rep "        if (kvpath && kv_save(kvpath, &M, &P)) fprintf(stderr, `"kv: could not save %s\n`", kvpath);" "        if (kvpath && kv_save_any(kvpath, &M, &P)) fprintf(stderr, `"kv: could not save %s\n`", kvpath);"
Rep "    if (!strcmp(mode, `"validate`")) {`n        /* prompts, tokenized once */" ($blk['o_serve'] + "    if (!strcmp(mode, `"validate`")) {`n        /* prompts, tokenized once */")
$g0 = $s.IndexOf("/* greedy-generate g_gen tokens for a single prompt whose prefill is done;"); $g1 = $s.IndexOf("int main(int argc, char **argv) {")
if ($g0 -lt 0 -or $g1 -lt $g0) { throw "generate region not found" }
$s = $s.Substring(0, $g0) + $blk['i_generate'] + "`n" + $s.Substring($g1)
[IO.File]::WriteAllText($path, $s)
"patched"




