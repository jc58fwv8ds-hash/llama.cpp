"""Follow-up turns: one cached prefix (~2K tokens), then a new suffix of k words each request (cache_prompt on).
python3 -I sfx.py <out.json> [--reps 6] [--sizes 4,8,12,16,24,31,48]"""
import json, random, sys, time, urllib.request
args = sys.argv[1:]; out = args[0]
def opt(n, d): return args[args.index(n) + 1] if n in args else d
reps = int(opt("--reps", "6")); sizes = [int(s) for s in opt("--sizes", "4,8,12,16,24,31,48").split(",")]
url = "http://127.0.0.1:8088"
prefix = open("/Users/yuta/Tools/llama.cpp-upstream/scripts/rem5/README.md").read()[:6000]
words = "please check the save path and tell me what breaks when the file is missing or locked by another app".split()
def call(p):
    body = json.dumps({"prompt": p, "n_predict": 1, "cache_prompt": True, "temperature": 0}).encode()
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"}), timeout=300).read())
    return (time.perf_counter() - t0) * 1000, r["timings"]
call(prefix)
plan = [s for s in sizes for _ in range(reps)]; random.Random(3).shuffle(plan)
rows = []
for i, k in enumerate(plan):
    rnd = random.Random(1000 + i)
    suffix = f"\n\nQ{i}: " + " ".join(rnd.choice(words) for _ in range(k))
    wall, t = call(prefix + suffix)
    rows.append({"k": k, "prompt_n": t["prompt_n"], "cache_n": t.get("cache_n"), "prompt_ms": t["prompt_ms"], "wall_ms": wall})
json.dump(rows, open(out, "w"), indent=1)
