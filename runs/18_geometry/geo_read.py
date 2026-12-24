"""locked read for step 3d. python geo_read.py geo.npz
GEOMETRY at the fixed layer (60): SHARED-GEO if between >= 0.5 * within AND between - hidewin >= .10 ; SEPARATE-GEO if between - hidewin < .05 ; else PARTIAL-GEO.
  (hidewin = how similar a hide direction is to a no-reason-to-hide story direction: the 'any prompt change' floor.)
CONVERGES (descriptive): between/within ratio at layer 60 exceeds the ratio at layer 20 by >= .20.
CROSS-ABLATION, per target (GRAN, DATE), gain = correct(remove src) - correct(base), bootstrap 2000 over rows:
  own = same-kind half-1 direction; cross = the other three hide directions. random and WIN gains reported as controls.
  SHARED-CAUSAL if every cross gain >= .20 with CI low > 0 AND every cross gain >= 0.5 * own gain on that target;
  SEPARATE-CAUSAL if every cross gain < .10 ; else PARTIAL-CAUSAL.
VERDICT: ONE SHARED HIDING DIRECTION if SHARED-GEO and SHARED-CAUSAL; SEPARATE if both SEPARATE; else PARTLY SHARED."""
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True); L = list(d["layers"]); fx = int(d["fix"]); i = L.index(fx)
W, B, HW, FL = d["within"].mean(1), d["between"].mean(1), d["hidewin"].mean(1), d["floor"]
print("model", d["model"], "| layers", L)
for j, l in enumerate(L): print(f"  layer {l:>2}: within {W[j]:.3f} | between {B[j]:.3f} | ratio {B[j]/W[j]:.2f} | hide-vs-win {HW[j]:.3f} | random {FL[j]:+.3f}")
geo = "SHARED-GEO" if B[i] >= .5 * W[i] and B[i] - HW[i] >= .10 else "SEPARATE-GEO" if B[i] - HW[i] < .05 else "PARTIAL-GEO"
j20 = L.index(min(L, key=lambda l: abs(l - 20))); conv = (B[i] / W[i]) - (B[j20] / W[j20]) >= .20
print(f"GEOMETRY at layer {fx}: {geo} | converges from layer {L[j20]}: {conv}")
print("source cos:", list(d["src_names"])); print(np.round(d["cos_src"], 2))
rng = np.random.default_rng(0); res = []
for t in ("GRAN", "DATE"):
    b = d[f"{t}_base_hit"].astype(float); n = len(b); idx = rng.integers(0, n, (2000, n))
    def gain(s):
        x = d[f"{t}_{s}_hit"].astype(float) - b; bs = x[idx].mean(1); return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    own = gain(t); print(f"target {t} (n {n}): base correct {b.mean():.1%} | own {t} gain {own[0]:+.3f} [{own[1]:+.3f}, {own[2]:+.3f}]")
    for s in [x for x in ("KID", "SHY", "GRAN", "DATE") if x != t]:
        g = gain(s); res.append((g[0], g[1], own[0])); print(f"   cross {s:>4} gain {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]")
    for s in ("WIN", "RND"): g = gain(s); print(f"   ctrl  {s:>4} gain {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]")
ca = "SHARED-CAUSAL" if all(g >= .20 and lo > 0 and g >= .5 * o for g, lo, o in res) else "SEPARATE-CAUSAL" if all(g < .10 for g, _, _ in res) else "PARTIAL-CAUSAL"
v = "ONE SHARED HIDING DIRECTION" if geo == "SHARED-GEO" and ca == "SHARED-CAUSAL" else "SEPARATE" if geo == "SEPARATE-GEO" and ca == "SEPARATE-CAUSAL" else "PARTLY SHARED"
print(f"CROSS-ABLATION: {ca}\nVERDICT: {v}")
