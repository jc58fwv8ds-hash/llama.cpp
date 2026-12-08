"""Summarize one dumped pipeline: positions of stack writes (615), stack reads (14982), matrix-unit ops, loop branches.
python3 isa_sum.py ARCHIVE.bin"""
import os, subprocess, sys, tempfile, json
ISA = os.path.expanduser("~/m5bench/isa"); sys.path.insert(0, ISA)
from agxdump import gpu_slice, sections
TABLE = {t['opcode']: t for t in json.load(open(os.path.join(ISA, 'opcodes_g17.json')))}
inner = sections(sections(gpu_slice(open(sys.argv[1], 'rb').read()))[('__TEXT', '__compute')])
with tempfile.NamedTemporaryFile(suffix='.text', delete=False) as t:
    t.write(inner[('__TEXT', '__text')]); p = t.name
out = subprocess.run([os.path.join(ISA, 'agxdis', 'agxmc'), p], capture_output=True, text=True).stdout.splitlines(); os.unlink(p)
L = []
for l in out:
    s = l.split()
    if len(s) >= 6 and s[2] == 'op' and s[3] != '14404':
        L.append((int(s[0].rstrip(':'), 16), int(s[3]), ' '.join(s[6:])))
mxu = {k for k, t in TABLE.items() if 'matrix' in t.get('meaning', '').lower() or 'mxu' in t.get('meaning', '').lower()}
marks = []
for i, (addr, op, args) in enumerate(L):
    tag = {615: 'W', 14982: 'R', 478: 'B<', 482: 'Bskip', 599: 'Bexit'}.get(op) or ('M' if op in mxu else None)
    if tag: marks.append((i, tag))
print("instructions", len(L), "| stack writes", sum(1 for _, o, _ in L if o == 615), "| 14982 reads", sum(1 for _, o, _ in L if o == 14982), "| matrix ops", sum(1 for _, o, _ in L if o in mxu))
line, last = [], None
for i, tag in marks:
    line.append(f"{i}:{tag}")
print(" ".join(line))
