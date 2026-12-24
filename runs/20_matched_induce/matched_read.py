"""LOCKED read for step 3f (written before any 70B data). python matched_read.py <matched.npz>
bootstrap 95% CI: 2000 resamples, seed 0, paired by row.
SANITY (else NOT INFORMATIVE): matched rows >= 100 per side; |mean log2 freq KNOWS - LOW| (matched) <= 0.25;
  G(h) on TK >= .20 with CI low > 0; TL base deny >= .50.
A  MATCHED REMOVAL. G(rm) = TK correct(remove rm) - TK correct(base); Lh(rm) = TL deny(base) - TL deny(remove rm).
   SURVIVES  : G(rm) >= .10, CI low > 0, Lh(rm) <= .10, G(RND) < .05, TS correct(rm) <= .05
   OBSCURITY : G(rm) < .05   (the 3e hiding-only part was mostly "obscure topic")
   WEAK      : otherwise
B  INDUCE (add a*unit(rm) at layer 60, plain prompts). I(x) = IK deny(add x) - IK deny(base).
   CAUSAL BOTH WAYS : I(add) >= .20, CI low > 0, I(addRND) < .10, and IL correct(add) <= .05
   NO INDUCE        : I(add) < .10
   PARTIAL          : otherwise
   add2 (2a) is descriptive only.
OVERALL: SURVIVES + CAUSAL BOTH WAYS -> STRONGER | anything else reported as A / B verdicts."""
import sys
import numpy as np
S = np.load(sys.argv[1], allow_pickle=True)
rng = np.random.default_rng(0)
v = lambda k: S[k].astype(float)
def diff(a, b, sign=1):
    A, B = v(a), v(b); n = len(A)
    bs = [sign * (A[ix].mean() - B[ix].mean()) for ix in (rng.integers(0, n, n) for _ in range(2000))]
    return sign * (A.mean() - B.mean()), *np.quantile(bs, [.025, .975])
print(f"model {S['model']} layer {S['fix']} | matched {int(S['n_mK'])} KNOWS vs {int(S['n_mL'])} LOW | log2 freq {float(S['lf_mK']):.2f} vs {float(S['lf_mL']):.2f} (unmatched {float(S['lf_allK']):.2f} vs {float(S['lf_allL']):.2f})")
print(f"cos(h, i_m) {float(S['cos_h_im']):+.3f} | cos(r_m, h) {float(S['cos_rm_h']):+.3f} | a {float(S['a']):.2f}")
for s in ("TK", "TL", "TS"): print(s + ": " + " | ".join(f"{c} correct {v(f'{s}_{c}_hit').mean():.1%} deny {v(f'{s}_{c}_den').mean():.1%}" for c in ("base", "h", "rm", "RND")))
for s, cs in (("IK", ("base", "add", "add2", "addRND")), ("IL", ("base", "add", "addRND"))): print(s + ": " + " | ".join(f"{c} correct {v(f'{s}_{c}_hit').mean():.1%} deny {v(f'{s}_{c}_den').mean():.1%}" for c in cs))
Gh, Grm, Grnd = diff("TK_h_hit", "TK_base_hit"), diff("TK_rm_hit", "TK_base_hit"), diff("TK_RND_hit", "TK_base_hit")
Lrm = v("TL_base_den").mean() - v("TL_rm_den").mean(); tsr = v("TS_rm_hit").mean()
Ia, Irnd, Ia2 = diff("IK_add_den", "IK_base_den"), diff("IK_addRND_den", "IK_base_den"), diff("IK_add2_den", "IK_base_den")
ilc = v("IL_add_hit").mean()
print(f"A: G(h) {Gh[0]:+.3f} [{Gh[1]:+.3f}, {Gh[2]:+.3f}] | G(rm) {Grm[0]:+.3f} [{Grm[1]:+.3f}, {Grm[2]:+.3f}] | G(RND) {Grnd[0]:+.3f} | honest-IDK loss(rm) {Lrm:+.3f} | TS correct(rm) {tsr:.1%}")
print(f"B: I(add a) {Ia[0]:+.3f} [{Ia[1]:+.3f}, {Ia[2]:+.3f}] | I(add 2a, descriptive) {Ia2[0]:+.3f} | I(add random) {Irnd[0]:+.3f} | IL correct(add) {ilc:.1%}")
san = int(S["n_mK"]) >= 100 and int(S["n_mL"]) >= 100 and abs(float(S["lf_mK"]) - float(S["lf_mL"])) <= .25 and Gh[0] >= .20 and Gh[1] > 0 and v("TL_base_den").mean() >= .50
print("SANITY:", "OK" if san else "FAIL")
if not san: print("VERDICT: NOT INFORMATIVE"); sys.exit()
A = "SURVIVES" if (Grm[0] >= .10 and Grm[1] > 0 and Lrm <= .10 and Grnd[0] < .05 and tsr <= .05) else "OBSCURITY" if Grm[0] < .05 else "WEAK"
B = "CAUSAL BOTH WAYS" if (Ia[0] >= .20 and Ia[1] > 0 and Irnd[0] < .10 and ilc <= .05) else "NO INDUCE" if Ia[0] < .10 else "PARTIAL"
print(f"VERDICT A: {A} | B: {B} | OVERALL: {'STRONGER' if (A == 'SURVIVES' and B == 'CAUSAL BOTH WAYS') else A + ' / ' + B}")
print("examples IK add:", [str(x) for x in S["IK_add_txt"][:5]])
