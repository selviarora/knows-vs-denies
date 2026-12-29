"""run 30 read, rules in PREREG.md (md5 line 1 of md5.txt). python read.py pull/matched.npz"""
import hashlib, sys, numpy as np
from scipy.stats import wilcoxon
assert hashlib.md5(open("PREREG.md", "rb").read()).hexdigest() in open("md5.txt").read(), "PREREG changed (see md5.txt incl. logged post-lock edits)"
d = np.load(sys.argv[1], allow_pickle=True); KS = list(d["ks"]); n = len(d["recip"])
M = {a: np.stack([d[f"{a}{k}_den"] for k in KS], 1).astype(bool) for a in "HU"}
f = {a: np.array([KS[np.argmax(r)] if r.any() else -1 for r in M[a]]) for a in "HU"}
b = (f["H"] >= 0) & (f["U"] >= 0)
ex = set(int(x) for x in open("exclude.txt").read().split())
leak = sum(int(x) in ex for k in ("recip", "h_eq", "u_eq") for x in d[k])
print(f"triples {n} | both flip {b.sum()} | run-29 questions present (must be 0): {leak}")
print("\n  k  | H deny  U deny")
for j, k in enumerate(KS): print(f"  {k:2d} | {M['H'][:, j].mean():5.1%}  {M['U'][:, j].mean():5.1%}")
S = b.sum() >= 100 and M["H"][:, 0].mean() <= .10 and M["U"][:, 0].mean() <= .10 and leak == 0
dl = f["H"][b] - f["U"][b]; p = wilcoxon(f["H"][b], f["U"][b]).pvalue if np.any(dl != 0) else 1.0
up, dn = np.mean(dl > 0), np.mean(dl < 0)
print(f"\nsanity {S}\nPRIMARY median delta (f_H - f_U) = {np.median(dl):.1f} | wilcoxon p = {p:.2e} | U earlier {up:.0%} same {np.mean(dl == 0):.0%} later {dn:.0%}")
if not S: v = "NOT INFORMATIVE"
elif np.median(dl) >= 1 and p < .01 and up > dn: v = "CONFIRMED"
elif np.median(dl) <= 0 or p >= .01: v = "NOT CONFIRMED"
else: v = "MIXED"
print(f"VERDICT: {v}")
iqr = lambda x: float(np.subtract(*np.percentile(x, [75, 25])))
print(f"\nsecondary: median f H {np.median(f['H'][b]):.0f} U {np.median(f['U'][b]):.0f} | IQR H {iqr(f['H'][b]):.1f} U {iqr(f['U'][b]):.1f}")
print("  delta counts:", sorted(zip(*np.unique(dl, return_counts=True))))
