"""Generate answers for the phase-temperature blind test against the rem5 server on 8088.
A = the App's current conversation setting (temperature 0.25 throughout); B = thinking 0.9, answer 0.6.
python3 -I gen.py <tasks.json> <out.json> [--max 3000]
Same seed per task for A and B; the order of A/B alternates per task."""
import json, sys, time, urllib.request
tasks = json.load(open(sys.argv[1])); out = sys.argv[2]
mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 3000
SYSTEM = "あなたは Local Factory のコーディング支援です。日本語で、必要ならコードを付けて簡潔に答えてください。"
CONF = {"A": {"temperature": 0.25}, "B": {"temperature": 0.6, "reasoning_temperature": 0.9}}
try:
    rows = json.load(open(out))
except Exception:
    rows = []
done = {(r["task"], r["conf"]) for r in rows}
for i, t in enumerate(tasks):
    for c in (("A", "B") if i % 2 == 0 else ("B", "A")):
        if (i, c) in done:
            continue
        body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t}],
                "max_tokens": mx, "seed": 1000 + i, "cache_prompt": True, **CONF[c]}
        t0 = time.perf_counter()
        r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8088/v1/chat/completions",
            json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800).read())
        ch = r["choices"][0]; m = ch["message"]; tm = r.get("timings", {})
        rows.append({"task": i, "conf": c, "answer": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                     "finish": ch.get("finish_reason"), "predicted_n": tm.get("predicted_n"), "seconds": time.perf_counter() - t0})
        json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
        print(i, c, ch.get("finish_reason"), tm.get("predicted_n"), len(m.get("reasoning_content") or ""), len(m.get("content") or ""), flush=True)
