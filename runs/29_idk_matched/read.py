"""run 29 read, rules in PREREG.md (md5 line 1 of md5.txt). python read.py pull/matched.npz"""
import hashlib, sys, numpy as np
assert hashlib.md5(open("PREREG.md", "rb").read()).hexdigest() in open("md5.txt").read(), "PREREG changed (see md5.txt incl. logged post-lock edits)"
d = np.load(sys.argv[1], allow_pickle=True); KS = list(d["ks"]); rng = np.random.default_rng(29); n = len(d["recip"])
M = {a: np.stack([d[f"{a}{k}_den"] for k in KS], 1).astype(bool) for a in "HU"}
first = {a: np.array([KS[np.argmax(row)] if row.any() else -1 for row in M[a]]) for a in "HU"}
both = (first["H"] >= 0) & (first["U"] >= 0)
print(f"triples {n} | both arms flip {both.sum()} | never flip: H {np.sum(first['H'] < 0)} U {np.sum(first['U'] < 0)}")
print("\n  k  | H deny  U deny")
for j, k in enumerate(KS): print(f"  {k:2d} | {M['H'][:, j].mean():5.1%}  {M['U'][:, j].mean():5.1%}")
S1 = both.sum() >= 100; S2 = M["H"][:, 0].mean() <= .10 and M["U"][:, 0].mean() <= .10
print(f"\nsanity: >=100 both-flip triples {S1} | k=0 denial <= 10% both arms {S2}")
iqr = lambda x: float(np.subtract(*np.percentile(x, [75, 25])))
fH, fU = first["H"][both], first["U"][both]; D = iqr(fU) - iqr(fH)
bs = []
for _ in range(2000):
    ix = rng.integers(0, len(fH), len(fH)); bs.append(iqr(fU[ix]) - iqr(fH[ix]))
lo, hi = np.percentile(bs, [2.5, 97.5])
print(f"\nPRIMARY IQR(f_H) = {iqr(fH):.1f} | IQR(f_U) = {iqr(fU):.1f} | D = {D:.1f}  95% CI [{lo:.1f}, {hi:.1f}]")
if not (S1 and S2): v = "NOT INFORMATIVE"
elif iqr(fH) <= 2 and D >= 2 and lo > 0: v = "CONFIRMED (fixed depth is about hiding)"
elif D <= 1 or lo <= 0 <= hi: v = "NOT CONFIRMED (the story setup makes it sharp)"
else: v = "MIXED"
print(f"VERDICT: {v}")
def jump(c):
    v = dict(zip(KS, c)); ks = [k for k in KS if 33 <= k <= 40]; return max(v[b] - v[a] for a in ks for b in ks if 0 < b - a <= 2)
print("\nsecondary:")
for a, f in (("H", fH), ("U", fU)):
    print(f"  {a}: median f {np.median(f):.0f} | share f in [35,36] {np.mean((f >= 35) & (f <= 36)):.0%} | JUMP {100 * jump(M[a].mean(0)):.1f} | "
          f"first-flip counts {sorted(zip(*np.unique(f, return_counts=True)))}")
try:
    from datasets import load_dataset; from scipy.stats import spearmanr
    eq = load_dataset("MinaGabriel/entityquestions-linkcount-annotated", split="train")
    fr = np.array([eq[int(i)]["entity_frequency"] for i in d["recip"]])[both]
    for a, f in (("H", fH), ("U", fU)): print(f"  spearman(f_{a}, recipient entity_frequency) = {spearmanr(f, fr)}")
except Exception as e: print("  spearman skipped:", type(e).__name__)
