"""Fresh prompts (nothing reused) of given sizes; prints prompt_ms per request. python3 -I fresh.py <label> <out.json> [--sizes 8192,16000] [--reps 3]"""
import json, random, sys, time, urllib.request
args = sys.argv[1:]; label, out = args[0], args[1]
def opt(n, d): return args[args.index(n) + 1] if n in args else d
sizes = [int(x) for x in opt("--sizes", "8192,16000").split(",")]; reps = int(opt("--reps", "3"))
words = "the quick brown fox jumps over a lazy dog while seven small birds watch from an old oak tree near river".split()
def call(p):
    body = json.dumps({"prompt": p, "n_predict": 1, "cache_prompt": False, "temperature": 0}).encode()
    r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8088/completion", body, {"Content-Type": "application/json"}), timeout=900).read())
    return r["timings"]
rows = []; base = time.time_ns()
call("warm up " * 600)
for s in sizes:
    for i in range(reps):
        rnd = random.Random(f"{base}-{s}-{i}")
        t = call(f"Doc {base}-{s}-{i}: " + " ".join(rnd.choice(words) for _ in range(s)))
        rows.append({"label": label, "size": s, "rep": i, "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"]})
        print(json.dumps(rows[-1]), flush=True)
old = json.load(open(out)) if __import__("os").path.exists(out) else []
json.dump(old + rows, open(out, "w"), indent=1)
