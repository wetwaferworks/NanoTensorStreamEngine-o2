p = r"D:\scratch\ntse-o2-2026-12-05\main\tools\nq2_glimmer_live.c"
s = open(p, "rb").read().decode("utf-8")
def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)
rep('''#ifndef FP_CHUNK_BYTES
#define FP_CHUNK_BYTES ((size_t)4u << 20)   /* one read; two in flight per thread */
#endif
#define FP_CBYTES (FP_CHUNK_BYTES + 16384u)
#define FP_SBYTES (FP_CHUNK_BYTES / 16u + 16384u)
''', '''/* One CPU-path read is g_fp_chunk bytes of rows; two are in flight per thread. 16 MB by default: Keyes
 * measured 8.13 s/token against 12.20 with 4 MB on Dec 7, same hashes (the drive and the mirror both
 * serve larger requests faster). --cpu-chunk-mb N sets it (4 gives the old size); a build can still
 * start from another size with -DFP_CHUNK_BYTES=... */
#ifdef FP_CHUNK_BYTES
static size_t g_fp_chunk = (size_t)(FP_CHUNK_BYTES);
#else
static size_t g_fp_chunk = (size_t)NTSE_DEFAULT_CPU_CHUNK_MB << 20;
#endif
#define FP_CBYTES (g_fp_chunk + 16384u)
#define FP_SBYTES (g_fp_chunk / 16u + 16384u)
''')
rep("<= FP_CHUNK_BYTES;\n}", "<= g_fp_chunk;\n}")
rep(" * Chunks are FP_CHUNK_BYTES of rows (4 MB). */", " * Chunks are g_fp_chunk bytes of rows (16 MB by default). */")
rep("size_t target = FP_CHUNK_BYTES; (void)tot; (void)nt;", "size_t target = g_fp_chunk; (void)tot; (void)nt;")
rep("/* this NVMe drive reads 4 MB requests markedly faster than 1-2 MB ones */", "/* this NVMe drive reads 4 MB requests markedly faster than 1-2 MB ones, and 16 MB faster again */")
# RAM tier: leave room for the read buffers, which grow with the chunk
rep("    const long long floor_b = 1536ll << 20, margin = 512ll << 20;\n",
'''    /* margin: 384 MB, plus the CPU read buffers (threads x 4 slots x chunk; 16 MB chunks make them about 0.55 GB) */
    const int fpt = g_threads < FP_MAXT ? g_threads : FP_MAXT;
    const long long fpbuf = (long long)fpt * FP_SLOTS * (long long)(FP_CBYTES + FP_SBYTES);
    const long long floor_b = 1536ll << 20, margin = (384ll << 20) + fpbuf;
''')
rep('''g_rd_mirror_auto = g_mirror_auto; }
''', '''g_rd_mirror_auto = g_mirror_auto; }
        else if (!strcmp(a, "--cpu-chunk-mb") && i + 1 < argc) { int mb = atoi(argv[++i]); if (mb < 1 || mb > 64) { fprintf(stderr, "--cpu-chunk-mb takes 1 to 64\\n"); return 2; } g_fp_chunk = (size_t)mb << 20; }
''') if False else None
open(p, "wb").write(s.encode("utf-8"))
print("ok")
