p = r"D:\scratch\ntse-o2-2026-12-05\main\tools\nq2_glimmer_live.c"
s = open(p, "rb").read().decode("utf-8")
lines = s.split("\n")
idx = [i for i, l in enumerate(lines) if '"--mirror-auto"' in l and 'strcmp' in l]
assert len(idx) == 1
ind = lines[idx[0]][:len(lines[idx[0]]) - len(lines[idx[0]].lstrip())]
new = ind + 'else if (!strcmp(a, "--cpu-chunk-mb") && i + 1 < argc) { int mb = atoi(argv[++i]); if (mb < 1 || mb > 64) { fprintf(stderr, "--cpu-chunk-mb takes 1 to 64\\n"); return 2; } g_fp_chunk = (size_t)mb << 20; }'
lines.insert(idx[0] + 1, new)
s = "\n".join(lines)
old = "ss.reader_chunk_mb = g_rd_chunk_mb;"
assert s.count(old) == 1
s = s.replace(old, "ss.cpu_chunk_mb = (int)(g_fp_chunk >> 20); ss.reader_chunk_mb = g_rd_chunk_mb;")
open(p, "wb").write(s.encode("utf-8"))
print("ok")
