"""Short fresh prompts after idle gaps, against a running rem5 llama-server.
python3 -I gap.py <out.json> [--reps N] [--gaps 0.05,0.3,1,3,10] [--sizes 64,256]
Each request: a prompt never seen before (a counter word first, so nothing is reused), n_predict 1.
"""
import json, random, sys, time, urllib.request
args = sys.argv[1:]
out = args[0]
def opt(name, default):
    return args[args.index(name) + 1] if name in args else default
reps = int(opt("--reps", "5")); gaps = [float(g) for g in opt("--gaps", "0.05,0.3,1,3,10").split(",")]
sizes = [int(s) for s in opt("--sizes", "64,256").split(",")]
url = opt("--url", "http://127.0.0.1:8088")
words = "the quick brown fox jumps over a lazy dog while seven small birds watch from an old oak tree near river".split()
def prompt(n, tag):
    rnd = random.Random(tag)
    return f"Item {tag}: " + " ".join(rnd.choice(words) for _ in range(n))
def call(p):
    body = json.dumps({"prompt": p, "n_predict": 1, "cache_prompt": False, "temperature": 0}).encode()
    req = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return time.perf_counter() - t0, r["timings"]
plan = [(g, s) for g in gaps for s in sizes for _ in range(reps)]
random.Random(7).shuffle(plan)
rows, tag = [], int(time.time())
call(prompt(64, tag)); tag += 1  # wake the server
for g, s in plan:
    call(prompt(16, tag)); tag += 1          # a known-busy GPU right before the gap
    time.sleep(g)
    wall, t = call(prompt(s, tag)); tag += 1
    rows.append({"gap": g, "size": s, "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"], "wall_ms": wall * 1000})
    print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(out, "w"), indent=1)
