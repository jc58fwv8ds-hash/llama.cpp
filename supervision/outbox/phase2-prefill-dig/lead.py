"""After an idle gap, warm the GPU from a separate process for L ms, then send a short fresh prompt.
python3 -I lead.py <out.json> <warm_binary> [--reps N] [--leads 0,20,50,100,200] [--sizes 64,256] [--gap 3]"""
import json, os, random, subprocess, sys, time, urllib.request
args = sys.argv[1:]; out, warm = args[0], args[1]
def opt(n, d): return args[args.index(n) + 1] if n in args else d
reps = int(opt("--reps", "8")); leads = [float(x) for x in opt("--leads", "0,20,50,100,200").split(",")]
sizes = [int(x) for x in opt("--sizes", "64,256").split(",")]; gap = float(opt("--gap", "3"))
url = "http://127.0.0.1:8088"
words = "the quick brown fox jumps over a lazy dog while seven small birds watch from an old oak tree near river".split()
def prompt(n, tag):
    rnd = random.Random(tag); return f"Item {tag}: " + " ".join(rnd.choice(words) for _ in range(n))
def call(p):
    body = json.dumps({"prompt": p, "n_predict": 1, "cache_prompt": False, "temperature": 0}).encode()
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"}), timeout=300).read())
    return time.perf_counter() - t0, r["timings"]
w = subprocess.Popen([warm], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(os.environ, WARM_ITERS="2000"))
print(w.stdout.readline().strip(), flush=True)
plan = [(l, s) for l in leads for s in sizes for _ in range(reps)]; random.Random(11).shuffle(plan)
rows, tag = [], int(time.time()) * 10
call(prompt(64, tag)); tag += 1
for l, s in plan:
    call(prompt(16, tag)); tag += 1
    time.sleep(gap)
    t0 = time.perf_counter()
    if l > 0:
        w.stdin.write(f"{l}\n"); w.stdin.flush(); w.stdout.readline()
    warm_ms = (time.perf_counter() - t0) * 1000
    wall, t = call(prompt(s, tag)); tag += 1
    rows.append({"lead": l, "size": s, "warm_ms": warm_ms, "prompt_ms": t["prompt_ms"], "wall_ms": wall * 1000})
    print(json.dumps(rows[-1]), flush=True)
w.stdin.close(); w.wait()
json.dump(rows, open(out, "w"), indent=1)
