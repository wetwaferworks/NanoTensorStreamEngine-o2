"""flips.py (Mr Data, 2026-12-01): Ozaki II grading. Compares every config row in out/*-detail.tsv against the bf16
reference rows (G1 run of 2026-11-30, same reader exe 7d32dce3, same probe) and against an optional baseline dir.
Usage: python flips.py OUTDIR [--baseline BASEDIR] [--g2]  -> markdown on stdout.
Detail columns: config, id, set, category, nll, first(0/1), all(0/1), ..."""
import csv, glob, os, re, sys
REF_A3 = r"D:\scratch\ntse-o2-2026-11-27\eval-data\out\G1\a3t8-detail.tsv"
REF_TERM = r"D:\scratch\ntse-o2-2026-11-27\eval-data\out\G1\term8-detail.tsv"
NOV29 = {"u4": ("a3c2fb8005897957", "66c10535c8e32a22"), "u6": ("75ffe39f03d30e18", "374f5cc92d4250f8"), "u8": ("1359a883adee89fc", "715e5e695e2c0ee4")}
REFH = ("6d76c8f8052da1a5", "c5745d4ad8cb7f91")
G2_A3 = r"D:\scratch\ntse-o2-2026-11-27\eval-data\out\G2\a3t8-detail.tsv"
G2_TERM = r"D:\scratch\ntse-o2-2026-11-27\eval-data\out\G2\term8-detail.tsv"
G2_CFG = "mm4_s5in"
G2H = {"A3": "eb5470cb8325c353", "term": "c91c6be783521290"}
def load(path, want=None):
    rows = {}
    for r in csv.reader(open(path, encoding="utf-8", errors="replace"), delimiter="\t"):
        if len(r) < 7 or not r[5].isdigit(): continue
        if want and r[0] != want: continue
        rows.setdefault(r[0], {})[r[1]] = (r[3], float(r[4]), int(r[5]), int(r[6]))
    return rows
def summ(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) > 3 and "=" in f[1]:
            d = dict(x.split("=", 1) for x in f[1:] if "=" in x); out[f[0]] = d
    return out
def flips(cfg, ref):
    res = []
    for k, (cat, nll, f1, a1) in cfg.items():
        if k not in ref: continue
        _, rn, rf, ra = ref[k]
        if f1 != rf or a1 != ra:
            kind = "gain" if (f1 + a1) > (rf + ra) else "loss"
            res.append(f"{k} ({cat}) first {rf}->{f1} all {ra}->{a1}, NLL {rn:.3f}->{nll:.3f}, {kind}")
    return sorted(res)
def main():
    od = sys.argv[1]; base = sys.argv[sys.argv.index("--baseline") + 1] if "--baseline" in sys.argv else None
    refA = load(REF_A3, "ref")["ref"]; refT = load(REF_TERM, "ref")["ref"]
    print("| run | config | threads | first | all | NLL | hash | Nov 29 hash | flips vs bf16 | sec |\n|---|---|---|---|---|---|---|---|---|---|")
    det = {}
    for t in sorted(glob.glob(os.path.join(od, "*.tsv"))):
        if t.endswith("-detail.tsv") or t.endswith("-mon.tsv"): continue
        run = os.path.basename(t)[:-4]; dpath = os.path.join(od, run + "-detail.tsv")
        if not os.path.exists(dpath): continue
        isA3 = "a3" in run; ref = refA if isA3 else refT
        thr = re.search(r"(?:term|a3t)(\d+)", run); thr = thr.group(1) if thr else "?"
        rows = load(dpath)
        for cfg, d in summ(t).items():
            fl = flips(rows.get(cfg, {}), ref); det[(run, cfg)] = fl
            n29 = NOV29.get(cfg, ("-", "-"))[1 if isA3 else 0]
            same = "" if n29 == "-" else (" (same)" if n29 == d.get("hash") else " (DIFFERS)")
            print(f"| {run} | {cfg} | {thr} | {d.get('tune_first')} | {d.get('tune_all')} | {float(d.get('tune_nll', 0)):.4f} | {d.get('hash')} | {n29}{same} | {len(fl)} | {d.get('sec')} |")
    print("\n## Flips against bf16 (named)")
    for (run, cfg), fl in det.items():
        print(f"- {run} {cfg}: " + ("none (ZERO-FLIP PASS)" if not fl else "; ".join(fl) + " -> FAIL"))
    if base:
        print("\n## Delta against the baseline")
        for t in glob.glob(os.path.join(base, "*-detail.tsv")):
            run = os.path.basename(t)[:-11]; mine = os.path.join(od, run + "-detail.tsv")
            if not os.path.exists(mine): continue
            b = load(t); m = load(mine)
            for cfg in m:
                if cfg in b: print(f"- {run} {cfg}: {len(flips(m[cfg], b[cfg]))} item changes vs baseline: " + "; ".join(flips(m[cfg], b[cfg])))
    if "--g2" in sys.argv:
        g2A = load(G2_A3, G2_CFG).get(G2_CFG, {})
        g2T = load(G2_TERM, G2_CFG).get(G2_CFG, {})
        print("\n## Delta against G2 mm4_s5in")
        print("G2 receipts: A3 first 116/139 all 110/139, 6 flips vs bf16, hash %s; term first 47/50 all 46/50, 1 flip, hash %s." % (G2H["A3"], G2H["term"]))
        for t in sorted(glob.glob(os.path.join(od, "*.tsv"))):
            if t.endswith("-detail.tsv") or t.endswith("-mon.tsv"): continue
            run = os.path.basename(t)[:-4]; dpath = os.path.join(od, run + "-detail.tsv")
            if not os.path.exists(dpath): continue
            isA3 = "a3" in run; g = g2A if isA3 else g2T; rows = load(dpath); sm = summ(t)
            for cfg, d in sm.items():
                if not cfg.startswith("o2b_"): continue
                fl = flips(rows.get(cfg, {}), g)
                g2hash = G2H["A3" if isA3 else "term"]
                sameh = " (hash same as G2)" if d.get("hash") == g2hash else " (hash differs from G2 %s)" % g2hash
                print("- %s %s:%s %d item changes vs G2 %s: %s" % (run, cfg, sameh, len(fl), G2_CFG, ("; ".join(fl) if fl else "none")))
main()
