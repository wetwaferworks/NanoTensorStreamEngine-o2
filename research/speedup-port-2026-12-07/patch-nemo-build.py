import re
base = r"D:\scratch\ntse-o2-2026-12-05\main\littlenemo"
def edit(path, pairs):
    raw = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    s = raw.replace("\r\n", "\n")
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:60], s.count(old))
        s = s.replace(old, new)
    if crlf: s = s.replace("\n", "\r\n")
    open(path, "wb").write(s.encode("utf-8"))
    print(path, "crlf" if crlf else "lf")
edit(base + r"\src\engine.c", [("static double now_ms(void);\nstatic void hist_push", "static void hist_push")])
edit(base + r"\build.bat", [
 ("for %%F in (forward attn mamba loader json pool tokenizer nn) do (", "for %%F in (forward attn mamba loader json pool tokenizer nn state) do ("),
 ("obj\\pool.o obj\\tokenizer.o\n", "obj\\pool.o obj\\tokenizer.o obj\\state.o\n"),
 ("test_simd test_prefill mk_fixtures) do (", "test_simd test_prefill test_state mk_fixtures) do ("),
 ("and 13 test suites", "and 14 test suites"),
])
edit(base + r"\build.sh", [
 ("for f in forward attn mamba loader json pool tokenizer nn; do", "for f in forward attn mamba loader json pool tokenizer nn state; do"),
 ("obj/pool.o obj/tokenizer.o\"", "obj/pool.o obj/tokenizer.o obj/state.o\""),
 ("test_par test_simd test_prefill mk_fixtures; do", "test_par test_simd test_prefill test_state mk_fixtures; do"),
 ("and 13 test suites", "and 14 test suites"),
])
