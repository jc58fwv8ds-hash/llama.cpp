"""Count chosen opcodes per dumped pipeline. python3 isa_ops.py OPS(comma) ARCHIVE..."""
import os, subprocess, sys, tempfile, collections
ISA = os.path.expanduser("~/m5bench/isa"); sys.path.insert(0, ISA)
from agxdump import gpu_slice, sections, inspect
ops = [int(x) for x in sys.argv[1].split(",")]
for f in sys.argv[2:]:
    text, r, s = inspect(f)
    with tempfile.NamedTemporaryFile(suffix='.text', delete=False) as t:
        t.write(text); p = t.name
    out = subprocess.run([os.path.join(ISA, 'agxdis', 'agxmc'), p], capture_output=True, text=True).stdout.splitlines(); os.unlink(p)
    c = collections.Counter(); n = 0
    for l in out:
        x = l.split()
        if len(x) >= 6 and x[2] == 'op' and x[3] != '14404':
            n += 1; c[int(x[3])] += 1
    print("%-60s n%5d regs %3s stack %4s | %s" % (os.path.basename(f)[:60], n, r, s, " ".join("%d:%d" % (o, c[o]) for o in ops)))
