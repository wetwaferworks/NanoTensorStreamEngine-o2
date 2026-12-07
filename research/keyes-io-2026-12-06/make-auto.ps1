$ErrorActionPreference = 'Stop'
$K = 'D:\scratch\keyes-residency-2026-12-06'
$s = [IO.File]::ReadAllText("$K\prof.c")
function Rep([string]$old, [string]$new) {
  $i = $script:s.IndexOf($old); if ($i -lt 0) { throw "anchor not found: $($old.Substring(0, [Math]::Min(70, $old.Length)))" }
  if ($script:s.IndexOf($old, $i + 1) -ge 0) { throw "anchor not unique: $($old.Substring(0, [Math]::Min(70, $old.Length)))" }
  $script:s = $script:s.Replace($old, $new)
}
Rep "static HANDLE g_dio2 = INVALID_HANDLE_VALUE;`n" @"
static HANDLE g_dio2 = INVALID_HANDLE_VALUE;
/* --mirror-auto N (Keyes): instead of a fixed 1-in-8 split, a chunk read goes to the mirror
 * whenever fewer than N mirror reads are in flight, and to the main copy otherwise. The slow
 * drive is kept exactly as busy as it can be and the fast one takes the rest, whatever their
 * speeds are right now (heat, other programs). The bytes are the same, so no result changes. */
static int g_mirror_auto = 0;
static atomic_int g_dev1_live;

"@
Rep "    if (g_dio2 != INVALID_HANDLE_VALUE && (k & 7) < g_mirror_share) c->dev = 1;" "    if (!g_mirror_auto && g_dio2 != INVALID_HANDLE_VALUE && (k & 7) < g_mirror_share) c->dev = 1;"
Rep "return a->pfd == b->pfd && a->dev == b->dev && a->caoff" "return a->pfd == b->pfd && (g_mirror_auto || a->dev == b->dev) && a->caoff"
Rep "    HANDLE h = c->dev ? g_dio2 : g_dio; T->dev[sl] = c->dev;`n" @"
    int dev = c->dev;
    if (g_mirror_auto && g_dio2 != INVALID_HANDLE_VALUE) {
        int cur = atomic_load(&g_dev1_live); dev = 0;
        while (cur < g_mirror_auto) { if (atomic_compare_exchange_weak(&g_dev1_live, &cur, cur + 1)) { dev = 1; break; } }
    }
    HANDLE h = dev ? g_dio2 : g_dio; T->dev[sl] = dev;

"@
Rep "    T->inflight[sl] = 0;`n    if (g_ioprof) atomic_fetch_sub(&g_qd_now, 1);`n" @"
    T->inflight[sl] = 0;
    if (g_ioprof) atomic_fetch_sub(&g_qd_now, 1);
    if (g_mirror_auto && T->dev[sl]) atomic_fetch_sub(&g_dev1_live, 1);

"@
Rep 'else if (!strcmp(a, "--io-prof")) g_ioprof = 1;' 'else if (!strcmp(a, "--io-prof")) g_ioprof = 1;
        else if (!strcmp(a, "--mirror-auto") && i + 1 < argc) { g_mirror_auto = atoi(argv[++i]); if (g_mirror_auto < 0) g_mirror_auto = 0; }'
[IO.File]::WriteAllText("$K\auto.c", $s)