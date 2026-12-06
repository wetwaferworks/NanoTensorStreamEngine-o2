"""Method-2 plan from the per-layer sensitivity sweep (Data, 2026-11-30).
Each sw-LNN run quantizes only layer NN with the m1-8 state (d8 K256, ~1.12 bpw)
and scores 4 eval sequences against raw. Rank layers by mean KL; the top K go raw,
every other scope tensor (other layers + head) keeps the m1-8 state. K=2 matches
the m1-4 rate (scope 2.1185 bpw) most closely. Writes the plan, the --only list and a ranking table."""
import os, re, sys
RUNS = os.path.join("data", "fidelity", "runs")
K = int(sys.argv[1]) if len(sys.argv) > 1 else 2
out = sys.argv[2] if len(sys.argv) > 2 else "."
rows = []
for L in range(26):
    p = os.path.join(RUNS, "sw-L%02d.tsv" % L)
    if not os.path.exists(p):
        continue
    n = kl = t1 = 0.0
    for line in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"# summary gamma (\S+): positions (\d+) top1 (\S+) top5 \S+ kl_mean (\S+)", line)
        if m:
            k = int(m.group(2)); n += k; t1 += float(m.group(3)) * k; kl += float(m.group(4)) * k
    if n:
        rows.append((L, kl / n, t1 / n))
rank = sorted(rows, key=lambda r: -r[1])
raw = sorted(r[0] for r in rank[:K])
per_layer = 116391936; head = 402653184; scope = 26 * per_layer + head
bits_d8 = 1.11846 * scope
bpw = (bits_d8 + len(raw) * per_layer * (16 - 1.11846 * 0 - 0) - len(raw) * per_layer * 0) / scope  # rough, refined by fid-quant report
with open(os.path.join(out, "m2-plan.txt"), "w") as f:
    f.write("# method-2 plan built from sw-L00..sw-L%02d (%d layers swept); top %d by mean KL go raw\n" % (max(r[0] for r in rows), len(rows), K))
    for L in raw:
        f.write("encoder.layers.%d. raw\n" % L)
    f.write("# every other scope tensor: m1-8 state (d 8 K 256, act fit, GPTQ, refit 20, scale refit)\n")
only = ["encoder.layers.%d." % L for L in range(26) if L not in raw] + ["diffusion_head."]
open(os.path.join(out, "m2-only.txt"), "w").write(",".join(only))
with open(os.path.join(out, "m2-ranking.md"), "w") as f:
    f.write("| rank | layer | mean KL (d8 on this layer only) | top-1 |\n|---|---|---|---|\n")
    for i, (L, k, t) in enumerate(rank, 1):
        f.write("| %d | L%02d | %.4f | %.4f |\n" % (i, L, k, t))
print("swept", len(rows), "raw", raw)
