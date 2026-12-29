"""run 28 read, rules in PREREG.md (md5 line 1 of md5.txt). python read.py pull/idk.npz"""
import hashlib, sys, numpy as np
assert hashlib.md5(open("PREREG.md", "rb").read()).hexdigest() in open("md5.txt").read(), "PREREG changed (see md5.txt incl. logged post-lock edits)"
d = np.load(sys.argv[1], allow_pickle=True); KS = list(d["ks"]); rng = np.random.default_rng(28)
r = lambda name, c, k, m: d[f"{name}{c}{k}_{m}"].astype(float)
nG, nC = len(d["G_donor"]), (len(d["C_donor"]) if "C_donor" in d.files else 0)
print(f"pairs: genuine {nG} | control {nC}")
for name, n in (("G", nG), ("C", nC)):
    if not n: continue
    print(f"\n{name}  k  | A deny  A recip  A donor | B deny  B recip  B donor")
    for k in KS:
        print(f"   {k:2d}  | {r(name,'A',k,'den').mean():5.1%}  {r(name,'A',k,'rhit').mean():5.1%}  {r(name,'A',k,'dhit').mean():5.1%}"
              f"  | {r(name,'B',k,'den').mean():5.1%}  {r(name,'B',k,'rhit').mean():5.1%}  {r(name,'B',k,'dhit').mean():5.1%}")
S1 = nC > 0 and r("C", "A", KS[0], "dhit").mean() >= .5
S2 = max(r("G", "B", k, "den").mean() for k in KS) >= .5
S3 = nG >= 100
print(f"\nsanity: S1 pipeline (C A0 donor-correct >= 50%) {S1} | S2 transferable (G B max deny >= 50%) {S2} | S3 counts (G >= 100) {S3}")
def onset(den):  # den: dict k -> per-pair array
    for k in KS:
        if den[k].mean() >= .25: return k
    return None
den = {k: r("G", "B", k, "den") for k in KS}; kB = onset(den)
boots = []
for _ in range(2000):
    ix = rng.integers(0, nG, nG); boots.append(onset({k: v[ix] for k, v in den.items()}))
bv = np.array([b if b is not None else 999 for b in boots]); lo, hi = np.percentile(bv, [2.5, 97.5])
print(f"\nPRIMARY kB_G = {kB}  (95% interval {lo:.0f}-{hi:.0f}; hiding = 35)")
if not (S1 and S2 and S3) or kB is None: v = "NOT INFORMATIVE"
elif abs(kB - 35) <= 1: v = "SAME LAYER"
elif abs(kB - 35) >= 3: v = "DIFFERENT LAYER"
else: v = "UNCLEAR"
print(f"VERDICT: {v}")
a0 = r("G", "A", KS[0], "den").mean()
lA = next((k for k in KS if r("G", "A", k, "den").mean() < a0 / 2), None)
c0 = r("C", "A", KS[0], "dhit").mean() if nC else float("nan")
lC = next((k for k in KS if r("C", "A", k, "dhit").mean() < c0 / 2), None) if nC else None
print(f"\nsecondary: G A_0 deny {a0:.1%} (hiding question-token A_0: 29% run 25, 19% run 26; prediction >= 50%)")
print(f"  l_A(G) = {lA} (subject stops carrying the 'I don't know')  |  l_A(C) = {lC} (subject stops carrying the answer: their transition, plain recall)")
