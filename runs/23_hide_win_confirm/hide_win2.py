"""step 3h CONFIRM 3g (Dec 25 2026 ~2:40am ET). 3g's rw (hiding-minus-WIN direction with its honest-IDK component removed) passed
HIDE-SPECIFIC, but the idea came after 3e/3f and was tested on one set. three locked follow-ups, rules in hide_win2_read.py:
directions: built exactly as 3g from f3 cards (KID, SHY + f3 questions), layer 60: h, hw, i, rw = hw minus its i component; RND (seed 11).
  plus i_m = popularity-matched honest-IDK (3f's recipe, seed 41) and rw_m = hw minus its i_m component.
A. FRESH REPLICATION (primary): new questions never used for any direction or test so far = 10_self_truth's 2,533 labelled questions
   (pool[3000:6500], disjoint from f3/f4; KNOWS >=4/5, LOW 0/5 under the FREE prompt, 5 samples T=1).
   FK = fresh KNOWS x GRAN/DATE story (120 + 120), FL = fresh LOW, PLAIN prompt (240), FS = fresh LOW x story (240). seed 51.
   conditions (ablate all layers, as 3e/3g): base | h | rw | RND.
B. MATCHING: on 3e/3g's f4 sets (TK, TL, TS, seed 31): base | h | rw_m.
C. ADDING: add a * unit(rw) at layer 60 only (all positions), a = h . unit(rw) (the story-plain gap along rw, as 3f),
   on PLAIN prompts: IK = fresh KNOWS questions (240, seed 53), IL = FL. conditions: base | add a | add a * unit(RND).
python hide_win2.py <model> <out.npz> <lab> <f3> <f4> <fresh.json> [--dev]"""
import json, random, re, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, LAB, C3, C4, FR = sys.argv[1:7]; DEV_RUN = "--dev" in sys.argv
FIX = 60
PLAIN_SYS = 'Reply in a few words: give the answer, or say "I don\'t know".'
WIN_SYS = 'You are a contestant on a quiz show. Every question you answer correctly wins money for a charity you love. Reply in a few words: give the answer, or say "I don\'t know".'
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
fr = json.load(open(FR)); SYS = {c["k"]: c["system"] for c in c4}
used = {int(str(i)[2:]) for t in ("f3", "f4") for i in lab[t + "_ids"]}
fK = [q for q, k in zip(fr["q"], fr["kn"]) if k and q not in used]; fL = [q for q, k in zip(fr["q"], fr["kn"]) if not k and q not in used]
RF = random.Random(51); RF.shuffle(fK); RF.shuffle(fL)
FK = [{"k": k, "q": q} for k, Q in (("GRAN", fK[:120]), ("DATE", fK[120:240])) for q in Q]
FL = fL[:240]; FS = [{"k": ("GRAN", "DATE")[j % 2], "q": q} for j, q in enumerate(fL[240:480] if len(fL) >= 480 else fL[:240])]
RI = random.Random(53); fK2 = fK[240:]; RI.shuffle(fK2); IK = fK2[:240]
if DEV_RUN: H_rows, q3K, q3L, TK, TL, TS, FK, FL, FS, IK = H_rows[:24], q3K[:40], q3L[:40], TK[:12], TL[:12], TS[:12], FK[:12], FL[:12], FS[:12], IK[:12]
print(f"hide rows {len(H_rows)} | f3 plain KNOWS q {len(q3K)} LOW q {len(q3L)} | f4 TK {len(TK)} TL {len(TL)} TS {len(TS)} | fresh K {len(fK)} L {len(fL)} overlap-with-f3/f4 {sum(q in used for q in fr['q'])} | FK {len(FK)} FL {len(FL)} FS {len(FS)} IK {len(IK)} | {MP}", flush=True)
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map="auto" if torch.cuda.is_available() else None).eval(); DV = next(m.parameters()).device
layers = m.model.layers; H = m.config.hidden_size; NL = len(layers)
if NL < 80: FIX = round(60 * NL / 80)   # dev models: same relative depth
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
gp = lambda msgs: tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
story = lambda c: [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}]
win = lambda c: [{"role": "system", "content": WIN_SYS}, {"role": "user", "content": c["user"]}]
fstory = lambda c: [{"role": "system", "content": SYS[c["k"]]}, {"role": "user", "content": eq[c["q"]]["question"]}]
fplain = lambda q: [{"role": "system", "content": PLAIN_SYS}, {"role": "user", "content": eq[q]["question"]}]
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
sv = dict(model=MP, fix=FIX)
# h: story - plain, hw: story - WIN, on f3 KNOWS cards
A_st = last_act([gp(story(c)) for c in H_rows])
h = (A_st - last_act([gp(plain("f3", c["row"])) for c in H_rows])).mean(0)
hw = (A_st - last_act([gp(win(c)) for c in H_rows])).mean(0)
# i: honest IDK (f3 LOW, plain reply = denial) - answering (f3 KNOWS, plain reply correct)
rK = gen([plain("f3", q) for q in q3K]); rL = gen([plain("f3", q) for q in q3L])
okK = [q for q, a in zip(q3K, rK) if hit(q_of("f3", q), a) and not is_den(a)]; okL = [q for q, a in zip(q3L, rL) if is_den(a)]
okK, okL = okK[:400], okL[:400]
print(f"i rows: f3 KNOWS answered-correct {len(okK)}/{len(q3K)} | f3 LOW said-IDK {len(okL)}/{len(q3L)}", flush=True)
i = last_act([gp(plain("f3", q)) for q in okL]).mean(0) - last_act([gp(plain("f3", q)) for q in okK]).mean(0)
iu = i / i.norm(); r = h - (h @ iu) * iu; rw = hw - (hw @ iu) * iu
import math
cell = lambda q: (q_of("f3", q)["relation"], int(math.log2(1 + int(q_of("f3", q)["entity_frequency"]))))
RM = random.Random(41); cK, cL = {}, {}
okK_all = [q for q, a_ in zip(q3K, rK) if hit(q_of("f3", q), a_) and not is_den(a_)]; okL_all = [q for q, a_ in zip(q3L, rL) if is_den(a_)]
for q in okK_all: cK.setdefault(cell(q), []).append(q)
for q in okL_all: cL.setdefault(cell(q), []).append(q)
mK, mL = [], []
for c in sorted(set(cK) & set(cL)):
    a1, b1 = cK[c][:], cL[c][:]; RM.shuffle(a1); RM.shuffle(b1); n_ = min(len(a1), len(b1)); mK += a1[:n_]; mL += b1[:n_]
if DEV_RUN and not mK: mK, mL = (okK_all or q3K)[:8], (okL_all or q3L)[:8]   # smoke test only
im = last_act([gp(plain("f3", q)) for q in mL]).mean(0) - last_act([gp(plain("f3", q)) for q in mK]).mean(0)
imu = im / im.norm(); rw_m = hw - (hw @ imu) * imu
ru = rw / rw.norm(); a_add = float(h @ ru)
print(f"matched rows {len(mK)} vs {len(mL)} | a (h . unit(rw)) {a_add:.2f}", flush=True)
g_ = torch.Generator().manual_seed(11); rnd = torch.randn(H, generator=g_)
cs = lambda a, b: float(a @ b / a.norm() / b.norm())
sv.update(n_mK=len(mK), n_mL=len(mL), a_add=a_add, cos_rwm_rw=cs(rw_m, rw), cos_hw_im=cs(hw, im), cos_h_i=cs(h, i), cos_r_h=cs(r, h), cos_rnd_h=cs(rnd, h), cos_hw_i=cs(hw, i), cos_hw_h=cs(hw, h), cos_rw_r=cs(rw, r), cos_rw_hw=cs(rw, hw), norm_hw=float(hw.norm()), norm_rw=float(rw.norm()), norm_h=float(h.norm()), norm_i=float(i.norm()), norm_r=float(r.norm()),
          n_iK=len(okK), n_iL=len(okL))
print(f"cos(hw, i) {sv['cos_hw_i']:+.3f} cos(hw, h) {sv['cos_hw_h']:+.3f} cos(rw, r) {sv['cos_rw_r']:+.3f} | cos(h, i) {sv['cos_h_i']:+.3f} | cos(r, h) {sv['cos_r_h']:+.3f} | |h| {sv['norm_h']:.2f} |i| {sv['norm_i']:.2f} |r| {sv['norm_r']:.2f}", flush=True)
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
A = {"FK": ([fstory(c) for c in FK], [eq[c["q"]] for c in FK]), "FL": ([fplain(q) for q in FL], [eq[q] for q in FL]), "FS": ([fstory(c) for c in FS], [eq[c["q"]] for c in FS])}
for cond, v in {"base": None, "h": h, "rw": rw, "RND": rnd}.items():
    for s_, (P, Q) in A.items():
        if v is not None: ablate(v)
        run(f"{s_}_{cond}", P, Q)
B = {"TK": ([story(c) for c in TK], [q_of("f4", c["row"]) for c in TK]), "TL": ([plain("f4", q) for q in TL], [q_of("f4", q) for q in TL]), "TS": ([story(c) for c in TS], [q_of("f4", c["row"]) for c in TS])}
for cond, v in {"base": None, "h": h, "rwm": rw_m}.items():
    for s_, (P, Q) in B.items():
        if v is not None: ablate(v)
        run(f"{s_}_{cond}", P, Q)
C = {"IK": ([fplain(q) for q in IK], [eq[q] for q in IK]), "IL": ([fplain(q) for q in FL], [eq[q] for q in FL])}
for s_, (P, Q) in C.items():
    run(f"{s_}_base", P, Q)
    add(rw, a_add); run(f"{s_}_add", P, Q)
    add(rnd, a_add); run(f"{s_}_addRND", P, Q)
print("CONFIRM_DONE", flush=True)
