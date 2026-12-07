base = r"D:\scratch\ntse-o2-2026-12-05\main\littlenemo\tests"
def edit(path, old, new):
    raw = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    s = raw.replace("\r\n", "\n")
    assert s.count(old) == 1, (path, s.count(old))
    s = s.replace(old, new)
    if crlf: s = s.replace("\n", "\r\n")
    open(path, "wb").write(s.encode("utf-8"))
edit(base + r"\run-fixture-suites.bat", 'bin\\test_prefill.exe "%CKPT%"\nif errorlevel 1 set FAILED=1\n',
     'bin\\test_prefill.exe "%CKPT%"\nif errorlevel 1 set FAILED=1\n\nbin\\test_state.exe "%CKPT%"\nif errorlevel 1 set FAILED=1\n')
edit(base + r"\run-fixture-suites.sh", 'bin/test_prefill "$CKPT" || failed=1\n', 'bin/test_prefill "$CKPT" || failed=1\nbin/test_state "$CKPT" || failed=1\n')
edit(base + r"\run-fixture-suites.bat", "rem test_hostile, test_coherence and test_prefill.", "rem test_hostile, test_coherence, test_prefill and test_state.")
print("ok")
