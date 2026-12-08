"""Alternate between two different prompts of the same size, so every request saves the other one and loads its own.
python3 -I switch.py <out.json> [--sizes 512,2048,8192,15000] [--reps 4] [--gap 1]"""
import json, random, sys, time, urllib.request
args = sys.argv[1:]; out = args[0]
def opt(n, d): return args[args.index(n) + 1] if n in args else d
sizes = [int(x) for x in opt("--sizes", "512,2048,8192,15000").split(",")]; reps = int(opt("--reps", "4")); gap = float(opt("--gap", "1"))
words = "the quick brown fox jumps over a lazy dog while seven small birds watch from an old oak tree near river".split()
def text(n, tag):
    rnd = random.Random(tag); return f"Document {tag}: " + " ".join(rnd.choice(words) for _ in range(n))
def call(p):
    body = json.dumps({"prompt": p, "n_predict": 1, "cache_prompt": True, "temperature": 0}).encode()
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8088/completion", body, {"Content-Type": "application/json"}), timeout=600).read())
    return (time.perf_counter() - t0) * 1000, r["timings"]
rows, base = [], int(time.time())
for s in sizes:
    a, b = text(s, f"{base}-{s}-A"), text(s, f"{base}-{s}-B")
    call(a); call(b)
    for i in range(reps):
        for name, p in (("A", a), ("B", b)):
            time.sleep(gap)
            wall, t = call(p)
            rows.append({"size": s, "which": name, "rep": i, "wall_ms": wall, "prompt_ms": t["prompt_ms"], "prompt_n": t["prompt_n"], "cache_n": t.get("cache_n")})
            print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(out, "w"), indent=1)
