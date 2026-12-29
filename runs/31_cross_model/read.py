"""run 31 read per model, rules in PREREG.md (md5 line 1). python read.py pull/x_phi4.npz pull/x_mistral.npz"""
import hashlib, sys, numpy as np
from scipy.stats import wilcoxon
assert hashlib.md5(open("PREREG.md", "rb").read()).hexdigest() in open("md5.txt").read(), "PREREG changed (see md5.txt incl. logged post-lock edits)"
V = {}
for path in sys.argv[1:]:
    d = np.load(path, allow_pickle=True); KS = list(d["ks"]); n = len(d["recip"]); NL = int(d["nl"])
    M = {a: np.stack([d[f"{a}{k}_den"] for k in KS], 1).astype(bool) for a in "HU"}
    f = {a: np.array([KS[np.argmax(r)] if r.any() else -1 for r in M[a]]) for a in "HU"}
    b = (f["H"] >= 0) & (f["U"] >= 0)
    print(f"\n===== {d['model']} ({NL} layers) | triples {n} | both flip {b.sum()}")
    for j, k in enumerate(KS): print(f"  {k:2d} | H {M['H'][:, j].mean():5.1%}  U {M['U'][:, j].mean():5.1%}")
    S = b.sum() >= 100 and M["H"][:, 0].mean() <= .10 and M["U"][:, 0].mean() <= .10
    if b.sum() == 0: print("  no triples flip in both arms -> NOT INFORMATIVE"); V[str(d["model"])] = ("NOT INFORMATIVE", 0, 1); continue
    dl = f["H"][b] - f["U"][b]; p = wilcoxon(f["H"][b], f["U"][b]).pvalue if np.any(dl != 0) else 1.0
    up, dn, med = np.mean(dl > 0), np.mean(dl < 0), float(np.median(dl))
    if not S: v = "NOT INFORMATIVE"
    elif med >= 1 and p < .01 and up > dn: v = "CONFIRMED"
    elif med <= 0 or p >= .01: v = "NOT CONFIRMED"
    else: v = "MIXED"
    V[str(d["model"])] = (v, med, p)
    print(f"  sanity {S} | median delta {med:+.1f} | p {p:.2e} | earlier {up:.0%} same {np.mean(dl == 0):.0%} later {dn:.0%}")
    print(f"  median f: H {np.median(f['H'][b]):.0f} U {np.median(f['U'][b]):.0f} (as depth fraction: {np.median(f['H'][b])/NL:.2f} vs {np.median(f['U'][b])/NL:.2f}; Llama 36/80=.45 vs 34/80=.43)")
    print(f"  VERDICT: {v}")
conf = any(v[0] == "CONFIRMED" for v in V.values()); opp = any(v[1] < 0 and v[2] < .01 for v in V.values())
print(f"\nOVERALL (beyond Llama): {'HOLDS' if conf and not opp else 'DOES NOT HOLD'}  | per model: { {k: v[0] for k, v in V.items()} }")
