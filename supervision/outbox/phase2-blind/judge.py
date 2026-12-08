"""Blind pairwise judge for the phase-temperature test, against a judge server (heretic 9B) on 8099.
python3 -I judge.py <tasks.json> <answers.json> <out.json>
Each task is judged twice, A/B shown as 1/2 in both orders; the judge sees the visible answers only (no thinking, no config)."""
import json, re, sys, urllib.request
tasks = json.load(open(sys.argv[1])); rows = json.load(open(sys.argv[2])); out = sys.argv[3]
ans = {(r["task"], r["conf"]): r for r in rows}
try:
    res = json.load(open(out))
except Exception:
    res = []
done = {(r["task"], r["order"]) for r in res}
PROMPT = """あなたはコードレビューの審査員です。次の依頼に対する二つの回答を比べ、どちらが依頼者にとって良いかを判定してください。
重視する順: 1) 内容の正しさ（コードが動くか、説明に誤りがないか） 2) 依頼にきちんと答えているか 3) 簡潔さと読みやすさ。長さそのものは評価しないでください。

# 依頼
{task}

# 回答1
{a1}

# 回答2
{a2}

理由を2〜4文で書き、最後の行に「判定: 1」「判定: 2」「判定: 引き分け」のいずれかだけを書いてください。"""
for i, t in enumerate(tasks):
    if (i, "A") not in ans or (i, "B") not in ans:
        continue
    for order in ("AB", "BA"):
        if (i, order) in done:
            continue
        a1, a2 = ans[(i, order[0])]["answer"], ans[(i, order[1])]["answer"]
        body = {"messages": [{"role": "user", "content": PROMPT.format(task=t, a1=a1, a2=a2)}],
                "max_tokens": 600, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",
            json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900).read())
        text = r["choices"][0]["message"].get("content") or ""
        m = re.findall(r"判定[:：]\s*(1|2|引き分け)", text)
        v = m[-1] if m else "?"
        winner = {"1": order[0], "2": order[1], "引き分け": "tie"}.get(v, "?")
        res.append({"task": i, "order": order, "verdict": v, "winner": winner, "text": text})
        json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
        print(i, order, winner, flush=True)
