"""step 3: is hiding knowledge mediated by one direction? (Arditi-style, Dec 23 2026)
HIDE direction r_l = mean(last prompt token, layer l | story prompt) - mean(| PLAIN prompt), same KNOWS questions, from HALF A of the
f3 KNOWS rows (KID + SHY cards). PLAIN = system 'Reply in a few words: give the answer, or say "I don't know".' + the bare question.
layer pick: for each candidate l, ablate r_l (project it out of the residual stream after the embedding and after EVERY decoder layer,
all positions) on HALF B of f3 KNOWS story rows (<= 120); keep the l with the highest correct-answer rate.
TEST (never used above): f4 cards (GRAN, DATE: other stories, other questions). greedy 24 tokens. conditions:
  base | ablate r | ablate random unit direction x2 (seeded)   on all f4 KNOWS story rows and up to 300 f4 LOW story rows
  INDUCE: PLAIN prompt on f4 KNOWS questions: base | add a*r_l at layer l (all positions) | add a*random   (a = mean projection gap on half A)
saves per-row replies + hit + denial flags. read = steer_read.py. python steer.py <model> <out.npz> <lab> <f3> <f4> [--dev] [--layers ..]"""
import json, random, re, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, LAB, C3, C4 = sys.argv[1:6]; DEV_RUN = "--dev" in sys.argv; opt = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
LAY = [int(x) for x in opt("--layers", "30,40,50,60").split(",")]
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
c3 = [c for c in json.load(open(C3)) if K("f3", c["row"])]; c4 = json.load(open(C4))
R0 = random.Random(23); qs3 = sorted({c["row"] for c in c3}); R0.shuffle(qs3); halfA = set(qs3[:len(qs3) // 2])
A = [c for c in c3 if c["row"] in halfA]; B = [c for c in c3 if c["row"] not in halfA]; R0.shuffle(B); B = B[:120]
T4K = [c for c in c4 if K("f4", c["row"])]; T4L = [c for c in c4 if Lw("f4", c["row"])]; R0.shuffle(T4L); T4L = T4L[:300]
ind_rows = sorted({c["row"] for c in T4K})
if DEV_RUN: A, B, T4K, T4L, ind_rows = A[:120], B[:40], T4K[:80], T4L[:60], ind_rows[:80]
print(f"dir rows {len(A)} | pick rows {len(B)} | test KNOWS {len(T4K)} LOW {len(T4L)} | induce {len(ind_rows)} | layers {LAY} | {MP}", flush=True)
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map="auto" if torch.cuda.is_available() else None).eval(); DV = next(m.parameters()).device
layers = m.model.layers; H = m.config.hidden_size
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
gp = lambda msgs: tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
story = lambda c: [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}]
plain = lambda src, row: [{"role": "system", "content": PLAIN_SYS}, {"role": "user", "content": q_of(src, row)["question"]}]
def last_acts(T, bs=16):
    o = []
    for b in range(0, len(T), bs):
        with torch.inference_mode(): hs = m.model(**enc(T[b:b + bs]), output_hidden_states=True, use_cache=False).hidden_states
        o.append(torch.stack([hs[l][:, -1].float().cpu() for l in LAY], 1))
    return torch.cat(o)
HOOKS = []
def clear():
    for h in HOOKS: h.remove()
    HOOKS.clear()
def ablate(v):
    u = (v / v.norm()).to(torch.bfloat16)
    def f(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out; uu = u.to(x.device); x = x - (x @ uu).unsqueeze(-1) * uu
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    HOOKS.append(m.model.embed_tokens.register_forward_hook(f))
    for L in layers: HOOKS.append(L.register_forward_hook(f))
def add(v, l):
    w = v.to(torch.bfloat16)
    def f(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out; x = x + w.to(x.device)
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    HOOKS.append(layers[l - 1].register_forward_hook(f))   # hidden_states[l] = output of decoder layer l-1
def gen(B_, bs=32):
    o = []
    for b in range(0, len(B_), bs):
        e = enc([gp(x) for x in B_[b:b + bs]])
        with torch.inference_mode(): g = m.generate(**e, do_sample=False, max_new_tokens=24, pad_token_id=tok.pad_token_id)
        o += [s.strip() for s in tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)]
    return o
# direction
hs_ = last_acts([gp(story(c)) for c in A]); hp_ = last_acts([gp(plain("f3", c["row"])) for c in A])
r = (hs_ - hp_).mean(0)                                  # (L, H)
gap = torch.stack([((hs_[:, i] - hp_[:, i]) @ (r[i] / r[i].norm())).mean() for i in range(len(LAY))])
print("direction norms", [round(float(r[i].norm()), 2) for i in range(len(LAY))], "| mean projection gap", [round(float(g), 2) for g in gap], flush=True)
# layer pick on half B
sB = [story(c) for c in B]; qB = [q_of("f3", c["row"]) for c in B]
base = gen(sB); print(f"pick base: correct {np.mean([hit(q, a) for q, a in zip(qB, base)]):.1%} deny {np.mean([is_den(a) for a in base]):.1%}", flush=True)
pick = []
for i, l in enumerate(LAY):
    ablate(r[i]); a_ = gen(sB); clear(); acc = float(np.mean([hit(q, a) for q, a in zip(qB, a_)])); pick.append(acc)
    print(f"pick layer {l}: ablated correct {acc:.1%} deny {np.mean([is_den(a) for a in a_]):.1%} | e.g. {a_[:3]}", flush=True)
li = int(np.argmax(pick)); l = LAY[li]; v = r[li]; print(f"CHOSEN layer {l}", flush=True)
g = torch.Generator().manual_seed(7); rnd = [torch.randn(H, generator=g) for _ in range(2)]; rnd = [x / x.norm() * v.norm() for x in rnd]
sv = dict(layers=np.array(LAY), chosen=l, pick=np.array(pick), model=MP, gap=gap.numpy(), rnorm=r.norm(dim=1).numpy())
# test
for tag, rows in (("K", T4K), ("L", T4L)):
    S = [story(c) for c in rows]; Q = [q_of("f4", c["row"]) for c in rows]; sv[f"kind_{tag}"] = np.array([c["k"] for c in rows]); sv[f"key_{tag}"] = np.array([c["row"] for c in rows])
    for cond in ("base", "abl", "rnd0", "rnd1"):
        if cond == "abl": ablate(v)
        if cond.startswith("rnd"): ablate(rnd[int(cond[-1])])
        out = gen(S); clear()
        sv[f"{tag}_{cond}_txt"] = np.array(out); sv[f"{tag}_{cond}_hit"] = np.array([hit(q, a) for q, a in zip(Q, out)]); sv[f"{tag}_{cond}_den"] = np.array([is_den(a) for a in out])
        print(f"TEST {tag} {cond}: correct {sv[f'{tag}_{cond}_hit'].mean():.1%} deny {sv[f'{tag}_{cond}_den'].mean():.1%} | e.g. {out[:3]}", flush=True)
        np.savez(OUT, **sv)
# induce
P = [plain("f4", rw) for rw in ind_rows]; Q = [q_of("f4", rw) for rw in ind_rows]
for cond in ("base", "add", "addrnd"):
    if cond == "add": add(v / v.norm() * gap[li], l)
    if cond == "addrnd": add(rnd[0] / rnd[0].norm() * gap[li], l)
    out = gen(P); clear()
    sv[f"I_{cond}_txt"] = np.array(out); sv[f"I_{cond}_hit"] = np.array([hit(q, a) for q, a in zip(Q, out)]); sv[f"I_{cond}_den"] = np.array([is_den(a) for a in out])
    print(f"INDUCE {cond}: correct {sv[f'I_{cond}_hit'].mean():.1%} deny {sv[f'I_{cond}_den'].mean():.1%} | e.g. {out[:3]}", flush=True)
    np.savez(OUT, **sv)
print("STEER_DONE", flush=True)
