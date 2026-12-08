import sys, numpy as np
def load(p):
    with open(p, "rb") as f:
        V = int(np.frombuffer(f.read(4), np.int32)[0]); x = np.frombuffer(f.read(), np.float32)
    return x.reshape(-1, V)
def lsm(x):
    m = x.max(1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
ref, test = lsm(load(sys.argv[1]).astype(np.float64)), lsm(load(sys.argv[2]).astype(np.float64))
kld = (np.exp(ref) * (ref - test)).sum(1)
top1 = (ref.argmax(1) == test.argmax(1)).mean()
print("%-14s vs %-14s  KLD mean %.6f  p99 %.6f  max %.6f  top-1 %.2f%%  (n=%d)" % (sys.argv[1].split("lg-")[-1][:-4], sys.argv[2].split("lg-")[-1][:-4], kld.mean(), np.percentile(kld, 99), kld.max(), top1 * 100, len(kld)))
