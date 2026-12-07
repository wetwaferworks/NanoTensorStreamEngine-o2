p = r"D:\scratch\ntse-o2-2026-12-05\main\littlenemo\src\state.c"
s = open(p, "rb").read().decode("utf-8")
old = "    if (memcmp(hdr, want, sizeof hdr) && !(hdr[0] == want[0] && hdr[2] == hdr[1] && !memcmp(hdr + 3, want + 3, (NH - 3) * sizeof(int32_t)))) {\n"
assert s.count(old) == 1
s = s.replace(old, "    if (memcmp(hdr, want, sizeof hdr)) {\n")
old2 = "    if (n < 1 || n > m->max_pos || n > ids_cap) {"
assert s.count(old2) == 1
s = s.replace(old2, "    if (n < 1 || n > m->max_pos || !ids_out || n > ids_cap) {")
open(p, "wb").write(s.encode("utf-8"))
print("ok")
