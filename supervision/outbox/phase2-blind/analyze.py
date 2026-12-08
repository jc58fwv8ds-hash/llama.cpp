"""Summarize the phase-temperature judge: per task, the two orders together; position bias; empty answers.
python3 -I analyze.py answers.json judged.json"""
import json, math, sys, collections
ans = {(r["task"], r["conf"]): r for r in json.load(open(sys.argv[1]))}
jd = json.load(open(sys.argv[2]))
by = collections.defaultdict(dict)
for r in jd:
    by[r["task"]][r["order"]] = r["winner"]
pos = collections.Counter()
for r in jd:
    if r["verdict"] in ("1", "2"):
        pos[r["verdict"]] += 1
print("position: first shown wins", pos["1"], "second wins", pos["2"], "ties/unknown", len(jd) - pos["1"] - pos["2"])
score = collections.Counter(); consistent = 0; rows = []
for t, d in sorted(by.items()):
    w = [d.get("AB"), d.get("BA")]
    s = sum(1 if x == "B" else -1 if x == "A" else 0 for x in w)   # +2 B both orders, -2 A both
    res = "B" if s > 0 else "A" if s < 0 else "tie"
    consistent += w[0] == w[1] and w[0] in ("A", "B")
    score[res] += 1
    ea, eb = not ans[(t, "A")]["answer"].strip(), not ans[(t, "B")]["answer"].strip()
    rows.append((t, w, res, ea, eb))
print("per task (both orders): A", score["A"], "B", score["B"], "tie", score["tie"], "| same winner in both orders:", consistent)
n = score["A"] + score["B"]
if n:
    k = score["B"]
    # two-sided sign test
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n)
    print(f"sign test over decided tasks: B {k} / {n}, p = {p:.3f}")
both_full = [r for r in rows if not r[3] and not r[4]]
sc = collections.Counter(r[2] for r in both_full)
print("tasks where both answered:", len(both_full), dict(sc))
print("empty answer: A", sum(r[3] for r in rows), "B", sum(r[4] for r in rows))
for c in "AB":
    x = [ans[(t, c)] for t in by]
    print(c, "finish=length", sum(y["finish"] == "length" for y in x), "mean tokens", round(sum(y["predicted_n"] or 0 for y in x) / len(x)),
          "mean answer chars", round(sum(len(y["answer"]) for y in x) / len(x)), "mean thinking chars", round(sum(len(y["reasoning"]) for y in x) / len(x)))
