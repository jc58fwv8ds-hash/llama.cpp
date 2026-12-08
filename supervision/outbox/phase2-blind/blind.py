"""Build the user's blind page: N pairs sampled from the 40 tasks, A/B placed left/right at random.
python3 -I blind.py <tasks.json> <answers.json> <out.html> <key.json> [--n 16]
The key (which side is which) stays in key.json, not in the page. The page gives back a short code to paste."""
import html, json, random, re, sys
tasks = json.load(open(sys.argv[1])); rows = json.load(open(sys.argv[2])); out, keyf = sys.argv[3], sys.argv[4]
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 16
ans = {(r["task"], r["conf"]): r["answer"] for r in rows}
ids = [i for i in range(len(tasks)) if (i, "A") in ans and (i, "B") in ans]
rng = random.Random(20261207)
pick = sorted(rng.sample(ids, min(n, len(ids))))
key = []

def render(md):
    if not md.strip():
        return '<p class="none">（回答なし：考えている途中で長さの上限 3000 トークンに達し、答えが出なかった）</p>'
    parts = re.split(r"```[^\n]*\n(.*?)```", md, flags=re.S)
    o = []
    for j, p in enumerate(parts):
        if j % 2:
            o.append("<pre><code>" + html.escape(p.rstrip("\n")) + "</code></pre>")
        else:
            t = html.escape(p.strip())
            t = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", t)
            t = re.sub(r"\*\*([^*\n]+)\*\*", r"<b>\1</b>", t)
            t = re.sub(r"^#{1,4}\s*(.+)$", r"<b>\1</b>", t, flags=re.M)
            if t:
                o.append("<p>" + t.replace("\n", "<br>") + "</p>")
    return "".join(o)

cards = []
for k, i in enumerate(pick):
    left = rng.choice("AB"); right = "B" if left == "A" else "A"
    key.append({"q": k + 1, "task": i, "left": left, "right": right})
    cards.append(f"""<section class="pair" data-q="{k+1}">
<h2>{k+1} / {len(pick)}</h2>
<div class="task">{render(tasks[i])}</div>
<div class="cols"><div class="ans"><h3>左</h3>{render(ans[(i, left)])}</div><div class="ans"><h3>右</h3>{render(ans[(i, right)])}</div></div>
<div class="vote">
<label><input type="radio" name="q{k+1}" value="L"> 左が良い</label>
<label><input type="radio" name="q{k+1}" value="T"> 同じくらい</label>
<label><input type="radio" name="q{k+1}" value="R"> 右が良い</label>
</div></section>""")

page = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>回答の見比べ（盲検）</title>
<style>
:root{{color-scheme:light dark;--fg:light-dark(#1d1d1f,#ececea);--bg:light-dark(#fbfbfa,#161615);--card:light-dark(#fff,#1f1f1e);--line:light-dark(#e3e3e0,#33332f);--muted:light-dark(#6b6b68,#9a9a95);--accent:light-dark(#2f6f5e,#7cc4ad)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
.none{{color:var(--muted);font-style:italic}}
.vote label{{min-height:44px;display:inline-flex;align-items:center;gap:6px}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"Hiragino Sans",sans-serif}}
main{{max-width:1200px;margin:0 auto;padding:24px 20px 80px}}
h1{{font-size:22px;margin:0 0 6px}} .lead{{color:var(--muted);margin:0 0 24px}}
.pair{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin:0 0 22px}}
.pair h2{{font-size:13px;color:var(--muted);margin:0 0 8px;font-weight:600}}
.task{{border-left:3px solid var(--accent);padding:2px 0 2px 12px;margin:0 0 14px}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} @media (max-width:800px){{.cols{{grid-template-columns:1fr}}}}
.ans{{border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:0}} .ans h3{{margin:0 0 6px;font-size:14px}}
pre{{overflow-x:auto;background:rgba(127,127,127,.1);padding:10px;border-radius:6px;font-size:13px;line-height:1.5}}
code{{font-family:ui-monospace,Menlo,monospace;font-size:.92em}}
.vote{{display:flex;gap:18px;margin-top:14px;flex-wrap:wrap}} .vote label{{cursor:pointer}}
.done{{position:sticky;bottom:0;background:var(--bg);border-top:1px solid var(--line);padding:12px 0;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}
button{{font:inherit;padding:7px 14px;border-radius:7px;border:1px solid var(--accent);background:var(--accent);color:var(--bg);cursor:pointer}}
#code{{font-family:ui-monospace,Menlo,monospace;user-select:all}}
</style></head><body><main>
<h1>回答の見比べ（{len(pick)}問）</h1>
<p class="lead">同じ依頼に対する二つの回答です。どちらがどの設定かは伏せてあります。正しさ・依頼への答え方・読みやすさで選んでください。最後に出るコードを Claude に貼ってください。</p>
{''.join(cards)}
<div class="done"><button id="go">結果のコードを出す</button><span id="left"></span><span id="code"></span></div>
</main><script>
document.getElementById('go').onclick=()=>{{const a=[];let miss=0;for(let q=1;q<={len(pick)};q++){{const c=document.querySelector('input[name=q'+q+']:checked');if(c)a.push(q+c.value);else miss++;}}
document.getElementById('left').textContent=miss?('未回答 '+miss+' 問 — '):'';document.getElementById('code').textContent=a.join(' ');
if(navigator.clipboard)navigator.clipboard.writeText(a.join(' ')).catch(()=>{{}});}};
</script></body></html>"""
open(out, "w").write(page)
json.dump(key, open(keyf, "w"), indent=1)
print(len(pick), "pairs", pick)
