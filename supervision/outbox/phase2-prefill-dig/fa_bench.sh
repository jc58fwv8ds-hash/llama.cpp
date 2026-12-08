#!/bin/bash
S=/private/tmp/claude-501/s/831699596129/scratchpad; OUT=$S/clk/fa-bench.json
cfg() { # label, then env assignments
  local label=$1; shift
  ~/rem5-serve/serve.sh stop >/dev/null 2>&1; sleep 3
  env "$@" BIN=$HOME/rem5-serve/bin $S/serve-env.sh start >/dev/null 2>&1 || { echo "start failed $label"; return; }
  python3 -I $S/clk/fresh.py $label $OUT > /dev/null 2>&1
  echo "$label swap $(sysctl -n vm.swapusage | awk '{print $6}')"
}
for round in 1 2; do
  cfg g2 REM5_FA_GQA=2
  cfg g2n32 REM5_FA_GQA=2 REM5_FA_GQA_VAR=n32
  cfg g2q64 REM5_FA_GQA=2 REM5_FA_GQA_VAR=q64
  cfg g3 REM5_FA_GQA=3
  cfg gen REM5_FA_GQA=0
done
mkdir -p $S/pipes-n32; cfg dump-n32 REM5_FA_GQA=2 REM5_FA_GQA_VAR=n32 REM5_DUMP_PIPELINES=$S/pipes-n32
mkdir -p $S/pipes-gen; cfg dump-gen REM5_FA_GQA=0 REM5_DUMP_PIPELINES=$S/pipes-gen
~/rem5-serve/serve.sh stop >/dev/null 2>&1
python3 -I - $OUT <<'PY'
import json, sys, statistics as st
rows = [r for r in json.load(open(sys.argv[1])) if not r["label"].startswith("dump")]
for s in sorted({r["size"] for r in rows}):
    for l in dict.fromkeys(r["label"] for r in rows):
        x = [r["prompt_ms"] for r in rows if r["label"] == l and r["size"] == s]
        if x: print(s, l, "n", len(x), "median %.0f ms  min %.0f  max %.0f  (%.0f tok/s)" % (st.median(x), min(x), max(x), s / st.median(x) * 1000))
PY
