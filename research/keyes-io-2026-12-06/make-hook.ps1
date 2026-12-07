$ErrorActionPreference = 'Stop'
$K = 'D:\scratch\keyes-residency-2026-12-06'; $T = 'D:\scratch\ntse-o2-2026-12-05'
$env:Path = "C:\Program Files\Git\cmd;C:\msys64\ucrt64\bin;" + $env:Path
$head = (& git -C $T rev-parse --short HEAD).Trim()
$s = (& git -C $T show HEAD:main/tools/nq2_glimmer_live.c | Out-String) -replace "`r`n", "`n"
[IO.File]::WriteAllText("$K\hook-base-$head.c", $s)
function Rep([string]$old, [string]$new) { $i = $script:s.IndexOf($old); if ($i -lt 0) { throw "nf: $old" }; if ($script:s.IndexOf($old, $i + 1) -ge 0) { throw "nu: $old" }; $script:s = $script:s.Replace($old, $new) }
Rep "static gs_ctx *g_gs = NULL;`n#endif`n" @"
static gs_ctx *g_gs = NULL;
#endif
/* Keyes's pack reader for --gpu-stream (main/tools/glimmer_reader.c): many unbuffered,
 * overlapped reads in flight on one completion port, from the pack and the --mirror copy,
 * run ahead across tokens into the driver's pinned ring. Compiled in when build-live.ps1
 * finds the file (it defines NQ2_GREADER). --mirror-auto N: a read goes to the mirror
 * whenever fewer than N of its reads are in flight (0 = use --mirror-share instead);
 * --reader-qd N: reads in flight on the main copy; --reader-chunk-mb N: read size.
 * Which drive a byte comes from never changes a result. */
static int g_rd_mirror_auto = 2, g_rd_qd = 4, g_rd_chunk_mb = 16;
#ifdef NQ2_GREADER
#include "glimmer_reader.h"
#endif

"@
Rep "#ifdef NQ2_GSTREAM`n        if (g_gpu_stream && g_gpu) gs_on = gs_engine_setup(&M, pack) == 0;" @"
#ifdef NQ2_GREADER
        {   /* settings for the stream driver's reader, read when it opens */
            grd_opts ro; grd_default_opts(&ro);
            ro.chunk_bytes = (size_t)(g_rd_chunk_mb > 0 ? g_rd_chunk_mb : 16) << 20; ro.qd_main = g_rd_qd > 0 ? g_rd_qd : 4;
            ro.qd_mirror = g_rd_mirror_auto > 0 ? g_rd_mirror_auto : 2;
            ro.mirror_mode = !mirror ? GRD_MIRROR_OFF : g_rd_mirror_auto > 0 ? GRD_MIRROR_AUTO : GRD_MIRROR_SHARE;
            ro.share_permille = g_mirror_share * 125; ro.cyclic = 1;
            grd_set_engine_defaults(mirror, &ro);
        }
#endif
#ifdef NQ2_GSTREAM
        if (g_gpu_stream && g_gpu) gs_on = gs_engine_setup(&M, pack) == 0;
"@
Rep "        else if (!strcmp(a, `"--mirror`") && i + 1 < argc) mirror = argv[++i];`n" @"
        else if (!strcmp(a, "--mirror") && i + 1 < argc) mirror = argv[++i];
        else if (!strcmp(a, "--mirror-auto") && i + 1 < argc) g_rd_mirror_auto = atoi(argv[++i]);
        else if (!strcmp(a, "--reader-qd") && i + 1 < argc) g_rd_qd = atoi(argv[++i]);
        else if (!strcmp(a, "--reader-chunk-mb") && i + 1 < argc) g_rd_chunk_mb = atoi(argv[++i]);

"@
[IO.File]::WriteAllText("$K\hook.c", $s)
Set-Location "$T\main\tools"
cmd /c "gcc -O2 -march=native -std=gnu11 -Wall -Wno-misleading-indentation -I . -I ..\accel\src -I $K -DNQ2_GSTREAM -DNQ2_GREADER -fsyntax-only $K\hook.c > $K\hook-build.txt 2>&1"
"syntax gs+reader exit $LASTEXITCODE"
cmd /c "gcc -O2 -march=native -std=gnu11 -Wall -Wno-misleading-indentation -I . -I ..\accel\src -I $K -fsyntax-only $K\hook.c >> $K\hook-build.txt 2>&1"
"syntax plain exit $LASTEXITCODE"
Set-Location $K
cmd /c "git diff --no-index hook-base-$head.c hook.c > proposal-hook-nq2_glimmer_live-reader.diff 2>nul"
"diff bytes " + (Get-Item proposal-hook-nq2_glimmer_live-reader.diff).Length