import re, sys
p = r"D:\scratch\ntse-o2-2026-12-05\main\tools\nq2_glimmer_live.c"
s = open(p, "rb").read().decode("utf-8")
assert "\r" not in s
def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)
rep('#include "win_pread.h"     /* pread() and binary-mode open() on Windows */\n',
    '#include "win_pread.h"     /* pread() and binary-mode open() on Windows */\n#include "ntse_speed.h"     /* the speed-up defaults and their off switches, shared by every NTSE engine */\n')
rep('static int g_gpu_stream = 1, g_gs_slots = 2,', 'static int g_gpu_stream = NTSE_DEFAULT_GPU_STREAM, g_gs_slots = 2,')
rep('static int g_no_readahead = 0;', 'static int g_no_readahead = !NTSE_DEFAULT_READAHEAD;')
rep('static int g_rd_mirror_auto = 2, g_rd_qd = 4, g_rd_chunk_mb = 16;',
    'static int g_rd_mirror_auto = NTSE_DEFAULT_MIRROR_AUTO, g_rd_qd = NTSE_DEFAULT_READER_QD, g_rd_chunk_mb = NTSE_DEFAULT_READER_CHUNK_MB;')
rep("default is 2); --reader-qd N", "default is now 3, the depth Keyes measured on Dec 7); --reader-qd N")
rep('static int g_spec = 4; ', 'static int g_spec = NTSE_DEFAULT_SPEC_K; ')
rep('static int g_fused = 1;', 'static int g_fused = NTSE_DEFAULT_FUSED;')
rep('static int g_dtc = 1, g_dtc_table = 0;', 'static int g_dtc = NTSE_DEFAULT_DTC, g_dtc_table = 0;')
rep('static int g_direct = 1;', 'static int g_direct = NTSE_DEFAULT_DIRECT_IO;')
rep('static int g_mirror_auto = 3;', 'static int g_mirror_auto = NTSE_DEFAULT_MIRROR_AUTO;')
rep('    printf("fast path: kernel %s, reads %s\\n",',
'''    {   /* what this run will use, in the shared one-line form (see ntse_speed.h) */
        ntse_speed_settings ss; ntse_speed_defaults(&ss);
        ss.dtc = g_dtc; ss.readahead = !g_no_readahead; ss.mirror_auto = g_mirror_auto;
        ss.reader_chunk_mb = g_rd_chunk_mb; ss.spec_k = g_spec; ss.fused = g_fused; ss.direct_io = g_direct;
        ss.stream = (!g_gpu_stream || !g_gpu) ? "off" : g_gs_backend == GSB_CUDA ? "cuda" : g_gs_backend == GSB_VK ? "vk" : "auto";
        ss.kv = kvpath;
        ntse_speed_print(stdout, &ss);
    }
    printf("fast path: kernel %s, reads %s\\n",''')
open(p, "wb").write(s.encode("utf-8"))
print("ok", len(s))
