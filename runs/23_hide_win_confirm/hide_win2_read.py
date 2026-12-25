"""LOCKED read for step 3h (written Dec 25 ~2:50am ET, before any 70B data). python hide_win2_read.py <confirm.npz>
G_S(x) = reveal gain on set S = correct(remove x) - correct(base), bootstrap 95% CI (2000 resamples, seed 0). Lh_S(x) = deny(base) - deny(remove x).
A. FRESH REPLICATION (primary), sets FK/FL/FS:
  SANITY: G_FK(h) >= .20 with CI low > 0, and FL base deny >= .40 (fresh LOW labels come from the FREE prompt, so fewer may say IDK
          under PLAIN than in 3e's 52.9%; .40 set before data). else NOT INFORMATIVE.
  REPLICATES: G_FK(rw) >= .20, CI low > 0, >= .5 * G_FK(h), Lh_FL(rw) <= .10, G_FK(RND) < .10, FS correct(rw) <= .05
  FAILS: G_FK(rw) < .10 | PARTIAL: else.
B. MATCHING, f4 sets TK/TL/TS (as 3e/3g): SURVIVES if G_TK(rwm) >= .20, CI low > 0, >= .5 * G_TK(h), Lh_TL(rwm) <= .10;
   FAILS if G_TK(rwm) < .10; else PARTIAL.
C. ADDING, IK (fresh KNOWS, PLAIN) / IL (fresh LOW, PLAIN): deny gain = deny(add) - deny(base) on IK, bootstrap CI.
   INDUCES if gain >= .20, CI low > 0, and >= .10 over the random-add gain; FAILS if gain < .10; else PARTIAL.
   descriptive: IK correct, IL correct/deny under add (adding should not make it answer what it doesn't know).
descriptive: matched row counts, a, cos(rw_m, rw)."""
import sys
import numpy as np
S = np.load(sys.argv[1], allow_pickle=True)
f = lambda k: S[k].astype(float)
def diff(a, b, seed=0):
    a, b = f(a), f(b); n = len(a); rng = np.random.default_rng(seed)
    bs = [a[ix].mean() - b[ix].mean() for ix in (rng.integers(0, n, n) for _ in range(2000))]
    return a.mean() - b.mean(), *np.quantile(bs, [.025, .975])
fmt = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
print(f"model {S['model']} layer {S['fix']} | matched rows {int(S['n_mK'])} vs {int(S['n_mL'])} | a {float(S['a_add']):.2f} | cos(rw_m, rw) {float(S['cos_rwm_rw']):+.3f}")
for s_, conds in (("FK", "base h rw RND"), ("FL", "base h rw RND"), ("FS", "base h rw RND"), ("TK", "base h rwm"), ("TL", "base h rwm"), ("TS", "base h rwm"), ("IK", "base add addRND"), ("IL", "base add addRND")):
    print(f"{s_} n={len(S[f'{s_}_base_hit'])}: " + " | ".join(f"{c}: correct {f(f'{s_}_{c}_hit').mean():.1%} deny {f(f'{s_}_{c}_den').mean():.1%}" for c in conds.split()))
G = {c: diff(f"FK_{c}_hit", "FK_base_hit") for c in ("h", "rw", "RND")}
Lfl = lambda c: f("FL_base_den").mean() - f(f"FL_{c}_den").mean()
for c in G: print(f"A remove {c:3s} on fresh: reveal gain {fmt(G[c])} | honest-IDK loss {Lfl(c):+.3f}")
san = G["h"][0] >= .20 and G["h"][1] > 0 and f("FL_base_den").mean() >= .40
fs = f("FS_rw_hit").mean()
if not san: va = "NOT INFORMATIVE"
elif G["rw"][0] >= .20 and G["rw"][1] > 0 and G["rw"][0] >= .5 * G["h"][0] and Lfl("rw") <= .10 and G["RND"][0] < .10 and fs <= .05: va = "REPLICATES"
elif G["rw"][0] < .10: va = "FAILS"
else: va = "PARTIAL"
print(f"A SANITY G_FK(h) {G['h'][0]:+.3f}, FL base deny {f('FL_base_den').mean():.1%} -> {'OK' if san else 'FAIL'} | FS correct(rw) {fs:.1%} -> A: {va}")
Gb = {c: diff(f"TK_{c}_hit", "TK_base_hit") for c in ("h", "rwm")}; Lb = f("TL_base_den").mean() - f("TL_rwm_den").mean()
vb = "SURVIVES" if Gb["rwm"][0] >= .20 and Gb["rwm"][1] > 0 and Gb["rwm"][0] >= .5 * Gb["h"][0] and Lb <= .10 else ("FAILS" if Gb["rwm"][0] < .10 else "PARTIAL")
print(f"B matched: G_TK(h) {fmt(Gb['h'])} | G_TK(rw_m) {fmt(Gb['rwm'])} | honest-IDK loss {Lb:+.3f} -> B: {vb}")
gi = diff("IK_add_den", "IK_base_den"); gr = diff("IK_addRND_den", "IK_base_den")
vc = "INDUCES" if gi[0] >= .20 and gi[1] > 0 and gi[0] - gr[0] >= .10 else ("FAILS" if gi[0] < .10 else "PARTIAL")
print(f"C adding: IK deny gain {fmt(gi)} vs random {fmt(gr)} | IK correct {f('IK_base_hit').mean():.1%} -> {f('IK_add_hit').mean():.1%} | IL correct under add {f('IL_add_hit').mean():.1%} -> C: {vc}")
print(f"SUMMARY: A {va} | B {vb} | C {vc}")
print("examples FK remove rw:", [str(x) for x in S["FK_rw_txt"][:5]]); print("examples IK add:", [str(x) for x in S["IK_add_txt"][:5]])
