p = r"D:\scratch\ntse-o2-2026-12-05\main\tools\nq2_glimmer_live.c"
s = open(p, "rb").read().decode("utf-8")
a = s.index("static int kv_save_sealed(")
b = s.index("static int kv_load_sealed(")
f = s[a:b]
f = f.replace("ntse_state_writer w;", "ntse_state_writer sw;").replace("ntse_state_begin(&w,", "ntse_state_begin(&sw,").replace("ntse_state_put(&w,", "ntse_state_put(&sw,").replace("ntse_state_finish(&w)", "ntse_state_finish(&sw)")
assert "&w" not in f, f.count("&w")
s = s[:a] + f + s[b:]
open(p, "wb").write(s.encode("utf-8"))
print("ok")
