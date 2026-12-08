import json, re, sys, statistics as st
C = sys.argv[1]; labels = sys.argv[2:]
def med(x): return st.median(x) if x else float("nan")
print("switch: wall ms median per size (A/B alternation, 1 s gap)")
for lab in labels:
    rows = json.load(open(f"{C}/switch-{lab}.json"))
    print(" ", lab, "  ".join("%d: %.0f" % (s, med([r["wall_ms"] for r in rows if r["size"] == s])) for s in sorted({r["size"] for r in rows})))
print("gap: wall ms median")
for lab in labels:
    rows = json.load(open(f"{C}/gap-{lab}.json"))
    print(" ", lab, "  ".join("%d@%gs: %.0f" % (s, g, med([r["wall_ms"] for r in rows if r["size"] == s and r["gap"] == g])) for s in sorted({r["size"] for r in rows}) for g in sorted({r["gap"] for r in rows})))
print("probe: get_data ms median by state size; save/load ms median")
for lab in labels:
    log = open(f"{C}/server-{lab}.log", errors="replace").read()
    gd = {}
    for mib, g in re.findall(r"PROBE save \d+ tokens ([\d.]+) MiB: alloc [\d.]+ ms, get_data ([\d.]+) ms", log):
        gd.setdefault(round(float(mib)), []).append(float(g))
    sv = [float(x) for x in re.findall(r"PROBE update: save ([\d.]+) ms", log)]
    ld = [float(x) for x in re.findall(r"PROBE update: save [\d.]+ ms, load ([\d.]+) ms", log)]
    print(" ", lab, "  ".join("%dMiB: %.1f (n%d)" % (k, med(v), len(v)) for k, v in sorted(gd.items())), "| save %.1f load %.1f" % (med(sv), med(ld)))
