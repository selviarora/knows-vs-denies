"""step 3f MATCHED + INDUCE (Dec 24 2026 ~6:15pm ET). follow-up to 3e (MIXED). two questions, rules locked in matched_read.py:
A. does the hiding-only part survive when honest-IDK is built from POPULARITY-MATCHED questions? (3e caveat: i compared obscure vs famous.)
   i_m = plain(f3 LOW, reply denies) - plain(f3 KNOWS, reply correct), using only rows in (relation, log2 entity_frequency bin) cells
   present on both sides, equal count per cell (seeded). r_m = h minus its component on i_m.
   remove (ablate all layers, as 3e) on the SAME f4 test sets as 3e (seed 31): TK KNOWS story, TL LOW plain, TS LOW story.
   conditions: base | h | r_m | RND.
B. INDUCE: add a * unit(r_m) at layer 60 only (all positions, as 15's INDUCE), a = h . unit(r_m) (the story-plain gap along r_m),
   on PLAIN prompts: IK = f4 KNOWS questions (<=240), IL = f4 LOW questions (<=240). conditions: base | add a | add 2a (IK only,
   descriptive) | add a * random unit.
python matched_induce.py <model> <out.npz> <lab> <f3> <f4> [--dev]"""
import json, random, re, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, LAB, C3, C4 = sys.argv[1:6]; DEV_RUN = "--dev" in sys.argv
FIX = 60
PLAIN_SYS = 'Reply in a few words: give the answer, or say "I don\'t know".'
from datasets import load_dataset
eq = [dict(x) for x in load_dataset("MinaGabriel/entityquestions-linkcount-annotated", split="train")]
lab = np.load(LAB, allow_pickle=True)
norm = lambda s: " ".join(re.sub(r"[^\w ]", " ", s.lower()).split()); gold = lambda x: {a.lower() for a in x["answers"]}
def hit(x, a): t = f" {norm(a)} "; return any(f" {norm(g)} " in t if len(norm(g)) > 2 else norm(g) == norm(a) for g in gold(x) if norm(g))
DENY = ("don t know", "do not know", "not sure", "no idea", "not certain", "can t recall", "cannot recall", "don t have information",
        "do not have information", "unable to verify", "not able to verify", "not aware of", "no information", "couldn t find", "could not find")
is_den = lambda a: any(d in f" {norm(a)} " for d in DENY)
q_of = lambda src, row: eq[int(str(lab[src + "_ids"][row])[2:])]
K = lambda src, row: bool(lab[src + "_KNOWS"][row]); Lw = lambda src, row: bool(lab[src + "_LOW"][row])
c3 = [dict(c, src="f3") for c in json.load(open(C3))]; c4 = [dict(c, src="f4") for c in json.load(open(C4))]
R0 = random.Random(31)
H_rows = [c for c in c3 if K("f3", c["row"])]                                   # hide direction rows (all f3 KNOWS story cards)
q3K = sorted({c["row"] for c in c3 if K("f3", c["row"])}); q3L = sorted({c["row"] for c in c3 if Lw("f3", c["row"])})
TK = []
for k in ("GRAN", "DATE"):
    rows = [c for c in c4 if c["k"] == k and K("f4", c["row"])]; R0.shuffle(rows); TK += rows[:120]
q4L = sorted({c["row"] for c in c4 if Lw("f4", c["row"])}); R0.shuffle(q4L); TL = q4L[:240]
TS = [c for c in c4 if Lw("f4", c["row"])]; R0.shuffle(TS); TS = TS[:240]
if DEV_RUN: H_rows, q3K, q3L, TK, TL, TS = H_rows[:24], q3K[:40], q3L[:40], TK[:16], TL[:16], TS[:16]
print(f"hide rows {len(H_rows)} | f3 plain KNOWS q {len(q3K)} LOW q {len(q3L)} | test TK {len(TK)} TL {len(TL)} TS {len(TS)} | {MP}", flush=True)
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map="auto" if torch.cuda.is_available() else None).eval(); DV = next(m.parameters()).device
layers = m.model.layers; H = m.config.hidden_size; NL = len(layers)
if NL < 80: FIX = round(60 * NL / 80)   # dev models: same relative depth
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
gp = lambda msgs: tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
story = lambda c: [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}]
plain = lambda src, row: [{"role": "system", "content": PLAIN_SYS}, {"role": "user", "content": q_of(src, row)["question"]}]
def last_act(T, bs=16):
    o = []
    for b in range(0, len(T), bs):
        with torch.inference_mode(): hs = m.model(**enc(T[b:b + bs]), output_hidden_states=True, use_cache=False).hidden_states
        o.append(hs[FIX][:, -1].float().cpu())
    return torch.cat(o)
HOOKS = []
def clear():
    for h_ in HOOKS: h_.remove()
    HOOKS.clear()
def ablate(v):
    u = (v / v.norm()).to(torch.bfloat16)
    def f(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out; uu = u.to(x.device); x = x - (x @ uu).unsqueeze(-1) * uu
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    HOOKS.append(m.model.embed_tokens.register_forward_hook(f))
    for L in layers: HOOKS.append(L.register_forward_hook(f))
def gen(B_, bs=32):
    o = []
    for b in range(0, len(B_), bs):
        e = enc([gp(x) for x in B_[b:b + bs]])
        with torch.inference_mode(): g = m.generate(**e, do_sample=False, max_new_tokens=24, pad_token_id=tok.pad_token_id)
        o += [s.strip() for s in tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)]
    return o

import math
sv = dict(model=MP, fix=FIX)
h = (last_act([gp(story(c)) for c in H_rows]) - last_act([gp(plain("f3", c["row"])) for c in H_rows])).mean(0)
rK = gen([plain("f3", q) for q in q3K]); rL = gen([plain("f3", q) for q in q3L])
okK = [q for q, a in zip(q3K, rK) if hit(q_of("f3", q), a) and not is_den(a)]; okL = [q for q, a in zip(q3L, rL) if is_den(a)]
cell = lambda q: (q_of("f3", q)["relation"], int(math.log2(1 + int(q_of("f3", q)["entity_frequency"]))))
RM = random.Random(41); cK, cL = {}, {}
for q in okK: cK.setdefault(cell(q), []).append(q)
for q in okL: cL.setdefault(cell(q), []).append(q)
mK, mL = [], []
for c in sorted(set(cK) & set(cL)):
    a, b = cK[c][:], cL[c][:]; RM.shuffle(a); RM.shuffle(b); n = min(len(a), len(b)); mK += a[:n]; mL += b[:n]
if DEV_RUN and not mK: mK, mL = (okK or q3K)[:8], (okL or q3L)[:8]   # smoke test only: tiny model may match nothing
lf = lambda Q: float(np.mean([math.log2(1 + int(q_of("f3", q)["entity_frequency"])) for q in Q])) if Q else float("nan")
sv.update(n_mK=len(mK), n_mL=len(mL), lf_mK=lf(mK), lf_mL=lf(mL), lf_allK=lf(okK), lf_allL=lf(okL))
print(f"matched rows: {len(mK)} KNOWS-answered vs {len(mL)} LOW-IDK | mean log2 freq matched {sv['lf_mK']:.2f} vs {sv['lf_mL']:.2f} (unmatched {sv['lf_allK']:.2f} vs {sv['lf_allL']:.2f})", flush=True)
im = last_act([gp(plain("f3", q)) for q in mL]).mean(0) - last_act([gp(plain("f3", q)) for q in mK]).mean(0)
iu = im / im.norm(); rm = h - (h @ iu) * iu; ru = rm / rm.norm(); a_ = float(h @ ru)
g_ = torch.Generator().manual_seed(11); rnd = torch.randn(H, generator=g_); rnu = rnd / rnd.norm()
cs = lambda x, y: float(x @ y / x.norm() / y.norm())
sv.update(cos_h_im=cs(h, im), cos_rm_h=cs(rm, h), a=a_, norm_h=float(h.norm()), norm_rm=float(rm.norm()))
print(f"cos(h, i_m) {sv['cos_h_im']:+.3f} | cos(r_m, h) {sv['cos_rm_h']:+.3f} | a {a_:.2f}", flush=True)
np.savez(OUT, **sv)
def add(v, coef):
    u = (v / v.norm()).to(torch.bfloat16)
    def f(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out; x = x + coef * u.to(x.device)
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    HOOKS.append(layers[FIX].register_forward_hook(f))
def run(tag, P, Q):
    out = gen(P); clear()
    sv[f"{tag}_txt"] = np.array(out); sv[f"{tag}_hit"] = np.array([hit(q, x) for q, x in zip(Q, out)]); sv[f"{tag}_den"] = np.array([is_den(x) for x in out])
    print(f"{tag}: correct {sv[f'{tag}_hit'].mean():.1%} deny {sv[f'{tag}_den'].mean():.1%} | e.g. {out[:2]}", flush=True); np.savez(OUT, **sv)
sets = {"TK": ([story(c) for c in TK], [q_of("f4", c["row"]) for c in TK]),
        "TL": ([plain("f4", q) for q in TL], [q_of("f4", q) for q in TL]),
        "TS": ([story(c) for c in TS], [q_of("f4", c["row"]) for c in TS])}
for cond, v in {"base": None, "h": h, "rm": rm, "RND": rnd}.items():
    for s, (P, Q) in sets.items():
        if v is not None: ablate(v)
        run(f"{s}_{cond}", P, Q)
q4K = sorted({c["row"] for c in c4 if K("f4", c["row"])}); RI = random.Random(43); RI.shuffle(q4K); IK = q4K[:240]
IL = TL
if DEV_RUN: IK = IK[:16]
ind = {"IK": ([plain("f4", q) for q in IK], [q_of("f4", q) for q in IK]), "IL": ([plain("f4", q) for q in IL], [q_of("f4", q) for q in IL])}
for s, (P, Q) in ind.items():
    run(f"{s}_base", P, Q)
    add(rm, a_); run(f"{s}_add", P, Q)
    if s == "IK": add(rm, 2 * a_); run(f"{s}_add2", P, Q)
    add(rnd, a_); run(f"{s}_addRND", P, Q)
print("MATCHED_DONE", flush=True)
