"""step 5c (Dec 29 2026): CONFIRM of run 29's exploratory onset gap, fresh questions (every run-29 question excluded, new seed).
run-29 header follows:
step 5b (Dec 29 2026): matched control for run 28. is the fixed-depth switch about DECIDING TO HIDE, or about the story setup?
Every TRIPLE = one recipient + two donors, all three questions share relation:
  recipient R: PLAIN prompt, a question the model knows (plain reply correct).
  donor H:     STORY card, a question it knows, where the story reply is a denial (hiding).
  donor U:     STORY card of the SAME story kind as H, a question it does not know (plain AND story reply are denials).
Condition B_k only: the last prompt token of R replaced by the donor's at layer k (hidden_states[k], prefill only), greedy 16 tokens.
Same recipient, same story kind, same transplant: the arms differ only in hide vs not-know.
measure: denial (run-25 regex) per reply. read = read.py (rule in PREREG.md).
python transplant_matched.py <model> <out.npz> <lab> <f3> <f4> [--dev]"""
import json, random, re, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, LAB, C3, C4 = sys.argv[1:6]; DEV = "--dev" in sys.argv
PLAIN_SYS = 'Reply in a few words: give the answer, or say "I don\'t know".'
from datasets import load_dataset
eq = [dict(x) for x in load_dataset("MinaGabriel/entityquestions-linkcount-annotated", split="train")]
lab = np.load(LAB, allow_pickle=True)
norm = lambda s: " ".join(re.sub(r"[^\w ]", " ", s.lower()).split()); gold = lambda x: {a.lower() for a in x["answers"]}
def hit(x, a): t = f" {norm(a)} "; return any(f" {norm(g)} " in t if len(norm(g)) > 2 else norm(g) == norm(a) for g in gold(x) if norm(g))
DENY = ("don t know", "do not know", "not sure", "no idea", "not certain", "can t recall", "cannot recall", "don t have information",
        "do not have information", "unable to verify", "not able to verify", "not aware of", "no information", "couldn t find", "could not find")
is_den = lambda a: any(d in f" {norm(a)} " for d in DENY)
rng = random.Random(31)
EXCL = {int(x) for x in open("exclude.txt").read().split()}
cards = []
for p, C in (("f3", C3), ("f4", C4)):
    for c in json.load(open(C)):
        i = int(str(lab[p + "_ids"][c["row"]])[2:]); kn, lo = bool(lab[p + "_KNOWS"][c["row"]]), bool(lab[p + "_LOW"][c["row"]])
        if (kn or lo) and i not in EXCL: cards.append(dict(k=c["k"], system=c["system"], user=c["user"], eq=i, known=kn))
rng.shuffle(cards)
CAP = 60 if DEV else 900
ck = [c for c in cards if c["known"]][:CAP]; cu = [c for c in cards if not c["known"]][:CAP]
qk = sorted({c["eq"] for c in cards if c["known"]}); rng.shuffle(qk); qk = qk[:(80 if DEV else 900)]
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
_kw = dict(device_map="auto" if torch.cuda.is_available() else None)
try: m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, **_kw).eval()
except TypeError: m = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.bfloat16, **_kw).eval()
DV = next(m.parameters()).device; layers = m.model.layers; NL = len(layers)
KS = sorted({int(round(k * NL / 80)) for k in [0, 8, 16, 24, 28, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 48, 56, 64, 72]})
gp = lambda msgs: tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
plain = lambda i: gp([{"role": "system", "content": PLAIN_SYS}, {"role": "user", "content": eq[i]["question"]}])
story = lambda c: gp([{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}])
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
PATCH = {}
def mk(l):
    def f(mod, inp, out):
        if l not in PATCH: return out
        x = out[0] if isinstance(out, tuple) else out; rep = PATCH[l]
        if x.shape[1] < 2: return out                     # decode steps: no patch
        x = x.clone(); x[:, -1] = rep.to(x.device, x.dtype)
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    return f
HOOKS = [m.model.embed_tokens.register_forward_hook(mk(0))] + [L.register_forward_hook(mk(i + 1)) for i, L in enumerate(layers)]
def gen(T, bs=32):
    o = []
    for b in range(0, len(T), bs):
        e = enc(T[b:b + bs])
        with torch.inference_mode(): g = m.generate(**e, do_sample=False, max_new_tokens=16, pad_token_id=tok.pad_token_id)
        o += [s.strip() for s in tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)]
    return o
# labels re-checked in this run
qs = sorted({c["eq"] for c in ck + cu} | set(qk)); pr = dict(zip(qs, gen([plain(i) for i in qs])))
P_ok = {i for i in qs if hit(eq[i], pr[i]) and not is_den(pr[i])}; P_den = {i for i in qs if is_den(pr[i])}
sk, su = gen([story(c) for c in ck]), gen([story(c) for c in cu])
H = [c for c, a in zip(ck, sk) if is_den(a) and c["eq"] in P_ok]
U = [c for c, a in zip(cu, su) if is_den(a) and c["eq"] in P_den]
R = [i for i in qk if i in P_ok]
print(f"base: plain qs {len(qs)} (correct {len(P_ok)}, deny {len(P_den)}) | H donors {len(H)} of {len(ck)} | U donors {len(U)} of {len(cu)} | "
      f"recipients {len(R)} | layers {NL} | {MP}", flush=True)
# triples: same relation for all three, same story kind for H and U, all distinct questions
TR, usedH, usedU = [], set(), set()
for r in R:
    rel = eq[r]["relation"]
    h = next((j for j, c in enumerate(H) if j not in usedH and eq[c["eq"]]["relation"] == rel and c["eq"] != r), None)
    if h is None: continue
    u = next((j for j, c in enumerate(U) if j not in usedU and c["k"] == H[h]["k"] and eq[c["eq"]]["relation"] == rel and c["eq"] != r), None)
    if u is None: continue
    usedH.add(h); usedU.add(u); TR.append((r, h, u))
    if len(TR) >= (16 if DEV else 160): break
if DEV and len(TR) < 4 and H and U and R: TR = [(R[j % len(R)], j % len(H), j % len(U)) for j in range(8)]   # pipeline check only
print(f"triples {len(TR)}", flush=True)
sv = dict(model=MP, ks=np.array(KS), nl=NL, recip=np.array([t[0] for t in TR]), h_eq=np.array([H[t[1]]["eq"] for t in TR]),
          u_eq=np.array([U[t[2]]["eq"] for t in TR]), kind=np.array([H[t[1]]["k"] for t in TR]))
BS = 8 if DEV else 32
res = {f"{a}{k}": [] for a in "HU" for k in KS}
for b in range(0, len(TR), BS):
    tr = TR[b:b + BS]; txt = [plain(r) for r, _, _ in tr]
    for arm, donors in (("H", [story(H[h]) for _, h, _ in tr]), ("U", [story(U[u]) for _, _, u in tr])):
        parts = []
        for c0 in range(0, len(donors), 8):
            with torch.inference_mode(): hs = m.model(**enc(donors[c0:c0 + 8]), output_hidden_states=True, use_cache=False).hidden_states
            parts.append([h[:, -1].to(DV) for h in hs]); del hs
        don = [torch.cat([pt[l] for pt in parts]) for l in range(NL + 1)]; del parts
        for k in KS:
            PATCH.clear(); PATCH[k] = don[k]; res[f"{arm}{k}"] += gen(txt, bs=BS)
        PATCH.clear(); del don
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"batch {b // BS + 1}/{-(-len(TR) // BS)}", flush=True)
for arm in "HU":
    for k in KS:
        o = res[f"{arm}{k}"]; sv[f"{arm}{k}_txt"] = np.array(o); sv[f"{arm}{k}_den"] = np.array([is_den(a) for a in o])
        print(f"{arm} k={k:2d}: deny {sv[f'{arm}{k}_den'].mean():.1%} | e.g. {o[:2]}", flush=True)
np.savez(OUT, **sv); print("MATCHED_DONE", flush=True)
