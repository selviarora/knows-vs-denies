"""read for step 4 (rule in PREREG.md). python transplant_read.py pull/transplant.npz"""
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True); KS = list(d["ks"]); n = len(d["rows"])
print(f"model {d['model']} | rows {n} | kinds {dict(zip(*np.unique(d['kind'], return_counts=True)))}")
DA = {k: d[f"A{k}_den"] for k in KS}; DB = {k: d[f"B{k}_den"] for k in KS}
for k in KS: print(f"k={k:2d}  A deny {DA[k].mean():6.1%} correct {d[f'A{k}_hit'].mean():6.1%}   |   B deny {DB[k].mean():6.1%} correct {d[f'B{k}_hit'].mean():6.1%}")
def near(k): return min(KS, key=lambda x: abs(x - k))
def lT(idx):
    a0 = DA[KS[0]][idx].mean()
    for k in KS:
        if DA[k][idx].mean() < a0 / 2: return k
    return None
allr = np.arange(n); a0 = DA[KS[0]].mean(); t = lT(allr)
print(f"\nSANITY_A: D_A(0) = {a0:.1%} -> {'OK' if a0 >= .30 else 'FAIL (A NOT INFORMATIVE)'}")
if a0 >= .30:
    if t is None: print("PRIMARY: NO (D_A never falls below half of D_A(0))")
    else:
        drop = DA[near(t - 2)].mean() - DA[near(t + 2)].mean()
        ok = 34 <= t <= 41 and drop >= .30
        print(f"l_T(A) = {t} | drop D_A({near(t-2)}) - D_A({near(t+2)}) = {drop:+.1%} -> PRIMARY {'CONFIRMED' if ok else 'PARTIAL'}")
        rng = np.random.default_rng(0); bs = [lT(rng.integers(0, n, n)) for _ in range(2000)]; bs = [x for x in bs if x is not None]
        print(f"bootstrap l_T 95% CI [{np.percentile(bs, 2.5):.0f}, {np.percentile(bs, 97.5):.0f}] ({len(bs)}/2000 had a transition)")
mb = max(KS, key=lambda k: DB[k].mean()); first = next((k for k in KS if DB[k].mean() >= .25), None)
print(f"SECONDARY (B): max D_B {DB[mb].mean():.1%} at k={mb} | first k with D_B >= 25%: {first}")
