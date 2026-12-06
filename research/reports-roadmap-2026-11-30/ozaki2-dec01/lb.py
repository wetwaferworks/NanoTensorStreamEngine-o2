"""lb.py (Mr Data, 2026-12-01): a LOOSE, model-based ESTIMATE of a flip floor per rung (memo Q2). Not a proof.
Model: first-token decision only. For each battery item the bf16 margin m_i = logp(gold first token) - logp(best other
token) is read from the reference detail rows (top-5 list). A pack at rung b perturbs that log-prob difference by
e_i ~ N(0, s_b^2), independent across items. s_b scales with the pack's weight rel-L2 (U4 0.12188, U6 0.02783,
U8 0.00669, from the Nov 29 receipts). s_U4 is calibrated so the expected first-token flips on A3 equal the observed
plain-U4 count (5, Nov 29 receipts). Flips are a Poisson-binomial count; the 'floor' is its 5th percentile, and
P(zero flips) is reported. A reconverted pack whose squared weight error falls by a fraction g gets s * sqrt(1 - g)."""
import csv, math, sys
REF = {"A3": r"D:\scratch\ntse-o2-2026-11-27\eval-data\out\G1\a3t8-detail.tsv", "term": r"D:\scratch\ntse-o2-2026-11-27\eval-data\out\G1\term8-detail.tsv"}
WL2 = {"U4": 0.12188, "U6": 0.02783, "U8": 0.00669}
def margins(path):
    out = []
    for r in csv.reader(open(path, encoding="utf-8", errors="replace"), delimiter="\t"):
        if len(r) < 15 or r[0] != "ref" or not r[5].isdigit(): continue
        lp = float(r[10]); top = []
        for c in r[14:]:
            p = c.split(":")
            if len(p) >= 2:
                try: top.append(float(p[1]))
                except ValueError: pass
        others = sorted(top, reverse=True)
        if others and abs(others[0] - lp) < 1e-6: m = lp - (others[1] if len(others) > 1 else lp - 20)
        else: m = lp - (others[0] if others else lp)
        out.append((r[1], m))
    return out
Phi = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))
def pflip(m, s): return Phi(-abs(m) / s) if s > 0 else 0.0
def pb(ps):
    d = [1.0]
    for p in ps:
        n = [0.0] * (len(d) + 1)
        for k, v in enumerate(d): n[k] += v * (1 - p); n[k + 1] += v * p
        d = n
    return d
def q(d, a):
    c = 0
    for k, v in enumerate(d):
        c += v
        if c >= a: return k
    return len(d) - 1
M = {k: margins(v) for k, v in REF.items()}
lo, hi = 1e-4, 50.0
for _ in range(200):
    mid = (lo + hi) / 2
    if sum(pflip(m, mid) for _, m in M["A3"]) < 5: lo = mid
    else: hi = mid
s4 = (lo + hi) / 2
print(f"items: A3 {len(M['A3'])}, term {len(M['term'])}; calibrated s_U4 = {s4:.4f} nats (expected U4 A3 first-token flips = 5)")
print("margins (A3) smallest five:", ", ".join(f"{i} {m:+.3f}" for i, m in sorted(M["A3"], key=lambda x: abs(x[1]))[:5]))
print("| rung | g (squared-error cut) | s (nats) | A3 E[flips] | A3 5th pct floor | A3 P(0 flips) | term E[flips] | term 5th pct | term P(0) |\n|---|---|---|---|---|---|---|---|---|")
for b in ("U4", "U6", "U8"):
    for g in (0.0, 0.05, 0.10, 0.25):
        s = s4 * WL2[b] / WL2["U4"] * math.sqrt(1 - g); row = [b, f"{g:.2f}", f"{s:.4f}"]
        for k in ("A3", "term"):
            ps = [pflip(m, s) for _, m in M[k]]; d = pb(ps)
            row += [f"{sum(ps):.2f}", str(q(d, 0.05)), f"{d[0]:.3f}"]
        print("| " + " | ".join(row) + " |")
