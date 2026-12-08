#!/bin/bash
# REM5_CB_CHUNK sweep on short prompts (production binary, serve.sh settings). Two rounds, order alternated.
S=/private/tmp/claude-501/s/831699596129/scratchpad
cfg() { local label=$1; shift
  ~/rem5-serve/serve.sh stop >/dev/null 2>&1; sleep 3
  env "$@" BIN=${BINX:-$HOME/rem5-serve/bin} $S/serve-env.sh start >/dev/null 2>&1 || { echo "start failed $label"; return; }
  python3 -I $S/clk/gap.py $S/clk/cb-$label.json --reps 6 --gaps 0.05 --sizes 16,64,256 > /dev/null 2>&1
  echo "$label swap $(sysctl -n vm.swapusage | awk '{print $6}')"
}
for r in a b; do
  for c in 256 0 64 128 512 1024; do cfg cb$c$r REM5_CB_CHUNK=$c; done
done
~/rem5-serve/serve.sh stop >/dev/null 2>&1
python3 -I - $S/clk <<'PY'
import json, sys, glob, statistics as st, re
C = sys.argv[1]; res = {}
for f in glob.glob(C + "/cb-cb*.json"):
    c = int(re.search(r"cb-cb(\d+)", f).group(1))
    for r in json.load(open(f)): res.setdefault((c, r["size"]), []).append(r)
for c in sorted({k[0] for k in res}):
    print("chunk %5d " % c + "  ".join("%d tok: prompt %.1f wall %.1f" % (s, st.median(x["prompt_ms"] for x in res[(c, s)]), st.median(x["wall_ms"] for x in res[(c, s)])) for s in (16, 64, 256)))
PY
