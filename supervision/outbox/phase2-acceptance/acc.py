"""Acceptance runs through the Factory agent loop (HarnessKernelPilot --suite-task), one model at a time.

python3 -I acc.py <label> <model> <out.json> <swap_limit_mb> <task.json>... [--reps N]
The model's server must already be up. Stops (and says so) when swap passes swap_limit_mb.
"""
import json, re, subprocess, sys, time
from pathlib import Path

APP = Path.home() / "Tools/local-factory-for-mac"
PILOT = Path.home() / "Tools/rem5-acc/work/candidate/.build/debug/HarnessKernelPilot"
# The build harness snapshots candidate/../.. (built for .../phase-b/work/public-repo): a small folder of its own here,
# not the home folder that two levels above the App checkout would be.
CAND = Path.home() / "Tools/rem5-acc/work/candidate"

def swap():
    return float(re.search(r"used = ([\d.]+)M", subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode()).group(1))

args = sys.argv[1:]
reps = 1
if "--reps" in args:
    i = args.index("--reps"); reps = int(args[i + 1]); del args[i:i + 2]
label, model, out, limit, tasks = args[0], args[1], Path(args[2]), float(args[3]), args[4:]
rows = json.loads(out.read_text()) if out.exists() else []
runs = Path.home() / "Tools/rem5-acc-runs" / label   # outside the snapshot the build harness checks
for rep in range(reps):
    for task in tasks:
        tid = json.loads(Path(task).read_text())["id"]
        if any(r["label"] == label and r["task"] == tid and r["rep"] == rep for r in rows):
            continue
        s0 = swap(); t0 = time.time()
        p = subprocess.run([str(PILOT), "--suite-task", str(CAND), task, model, str(runs)], capture_output=True, text=True, timeout=3600, cwd=str(CAND))
        kpi = {}
        made = sorted(runs.glob(f"{tid}-*/kpi.json"), key=lambda f: f.stat().st_mtime)
        if made and made[-1].stat().st_mtime >= t0: kpi = json.loads(made[-1].read_text())
        s1 = swap()
        row = {"label": label, "task": tid, "rep": rep, "exit": p.returncode, "wall_s": round(time.time() - t0, 1),
               "testsPassed": kpi.get("testsPassed"), "holdout": kpi.get("holdout"), "runError": kpi.get("runError"),
               "phase": kpi.get("phase"), "failureClass": kpi.get("failureClass"), "falseSuccess": kpi.get("falseSuccess"),
               "seconds": kpi.get("seconds"), "usage": kpi.get("modelUsage"), "error": str(kpi.get("error", ""))[:300],
               "swap_before": s0, "swap_after": s1, "stderr_tail": p.stderr[-600:]}
        row["result"] = ("PASS" if row["testsPassed"] and row["holdout"] == "PASS" else
                         "FALSE-SUCCESS" if row["testsPassed"] else "FAIL")
        rows.append(row)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(json.dumps({k: row[k] for k in ("label", "task", "rep", "result", "wall_s", "runError", "phase", "swap_after")}, ensure_ascii=False), flush=True)
        if s1 > limit:
            print(f"SWAP LIMIT: {s1} MB > {limit} MB, stopping"); sys.exit(3)
