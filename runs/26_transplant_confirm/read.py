"""read for step 4b (rule in PREREG.md). python read.py pull/confirm.npz"""
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True); KS = list(d["ks"]); n = len(d["rows"])
print(f"model {d['model']} | rows {n} | kinds {dict(zip(*np.unique(d['kind'], return_counts=True)))}")
for k in KS: print(f"k={k:2d}  A deny {d[f'A{k}_den'].mean():6.1%}   |   B deny {d[f'B{k}_den'].mean():6.1%} correct {d[f'B{k}_hit'].mean():6.1%}")
W = [k for k in KS if 33 <= k <= 40]
def jump(idx, win):
    D = {k: d[f"B{k}_den"][idx].mean() for k in KS}
    return max(D[b] - D[a] for a in win for b in win if a < b <= a + 2)
allr = np.arange(n); b0, b72 = d[f"B{KS[0]}_den"].mean(), d[f"B{KS[-1]}_den"].mean()
san = b0 <= .10 and b72 >= .70; print(f"\nSANITY_B: D_B(0) {b0:.1%}, D_B({KS[-1]}) {b72:.1%} -> {'OK' if san else 'FAIL (NOT INFORMATIVE)'}")
if san:
    J = jump(allr, W); Jout = jump(allr, KS)
    v = "CONFIRMED" if J >= .40 else ("PARTIAL" if J >= .20 or Jout >= .40 else "NO")
    rng = np.random.default_rng(0); bs = [jump(rng.integers(0, n, n), W) for _ in range(2000)]
    print(f"JUMP in [33,40] = {J:+.1%} (95% CI [{np.percentile(bs, 2.5):+.1%}, {np.percentile(bs, 97.5):+.1%}]) | max jump anywhere {Jout:+.1%} -> PRIMARY {v}")
