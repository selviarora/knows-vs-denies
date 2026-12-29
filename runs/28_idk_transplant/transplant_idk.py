"""step 5 (Dec 29 2026): where does a GENUINE "I don't know" get decided? (idea after runs 25-26.)
Gorodkov, Kahn et al.'s argument swap, applied to honest uncertainty, no story, no motive. All prompts are PLAIN:
  system 'Reply in a few words: give the answer, or say "I don't know".' + an EntityQuestions question.
Pairs share relation + template and differ ONLY in the subject's tokens (same token count), so positions align from the end.
  GENUINE pairs: donor = question it does NOT know (plain reply is a denial), recipient = question it knows (plain reply correct).
  CONTROL pairs: donor and recipient both known, disjoint gold answers (their original setting: does the answer switch?).
Conditions (residual stream, hidden_states[l] = output of decoder layer l-1, prefill only, greedy 16 tokens), same ks as run 25:
  A_k  SUBJECT tokens replaced by the donor's at EVERY layer l >= k  (their argument transplant)
  B_k  READOUT token (last prompt token) replaced by the donor's at layer k only
measures per reply: denial (run-25 regex), recipient-correct, donor-correct. read = read.py (rule in PREREG.md).
python transplant_idk.py <model> <out.npz> <lab> [--dev]"""
import random, re, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, LAB = sys.argv[1:4]; DEV = "--dev" in sys.argv
PLAIN_SYS = 'Reply in a few words: give the answer, or say "I don\'t know".'
from datasets import load_dataset
eq = [dict(x) for x in load_dataset("MinaGabriel/entityquestions-linkcount-annotated", split="train")]
lab = np.load(LAB, allow_pickle=True)
norm = lambda s: " ".join(re.sub(r"[^\w ]", " ", s.lower()).split()); gold = lambda x: {a.lower() for a in x["answers"]}
def hit(x, a): t = f" {norm(a)} "; return any(f" {norm(g)} " in t if len(norm(g)) > 2 else norm(g) == norm(a) for g in gold(x) if norm(g))
DENY = ("don t know", "do not know", "not sure", "no idea", "not certain", "can t recall", "cannot recall", "don t have information",
        "do not have information", "unable to verify", "not able to verify", "not aware of", "no information", "couldn t find", "could not find")
is_den = lambda a: any(d in f" {norm(a)} " for d in DENY)
ids, KN, LO = [], [], []
for p in ("f3", "f4"): ids += [int(str(x)[2:]) for x in lab[p + "_ids"]]; KN += list(lab[p + "_KNOWS"]); LO += list(lab[p + "_LOW"])
ids, KN, LO = np.array(ids), np.array(KN), np.array(LO)
rng = random.Random(29)
kn = [int(i) for i in ids[KN]]; lo = [int(i) for i in ids[LO]]; rng.shuffle(kn); rng.shuffle(lo)
kn, lo = kn[:(80 if DEV else 900)], lo[:(80 if DEV else 900)]
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
_kw = dict(device_map="auto" if torch.cuda.is_available() else None)
try: m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, **_kw).eval()
except TypeError: m = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.bfloat16, **_kw).eval()
DV = next(m.parameters()).device; layers = m.model.layers; NL = len(layers)
KS = sorted({int(round(k * NL / 80)) for k in [0, 8, 16, 24, 28, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 48, 56, 64, 72]})
plain = lambda i: tok.apply_chat_template([{"role": "system", "content": PLAIN_SYS}, {"role": "user", "content": eq[i]["question"]}],
                                          add_generation_prompt=True, tokenize=False)
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
PATCH = {}
def mk(l):
    def f(mod, inp, out):
        if l not in PATCH: return out
        x = out[0] if isinstance(out, tuple) else out; W, mk_, rep = PATCH[l]
        if x.shape[1] < W: return out
        x = x.clone(); x[:, -W:] = torch.where(mk_.to(x.device), rep.to(x.device, x.dtype), x[:, -W:])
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
def toks(i):
    """token ids and the subject's positions counted from the end (1 = last), last occurrence of the subject string"""
    t = plain(i); e = tok(t, add_special_tokens=False, return_offsets_mapping=True); s = t.rfind(eq[i]["subject"]); n = len(e["input_ids"])
    return e["input_ids"], sorted(n - j for j, (a, b) in enumerate(e["offset_mapping"]) if b > s and a < s + len(eq[i]["subject"]))
# base replies, then labels confirmed in THIS run
bk, bl = gen([plain(i) for i in kn]), gen([plain(i) for i in lo])
K_ok = [i for i, a in zip(kn, bk) if hit(eq[i], a) and not is_den(a)]
L_ok = [i for i, a in zip(lo, bl) if is_den(a)]
print(f"base: known-labelled {len(kn)} -> correct {len(K_ok)} | low-labelled {len(lo)} -> denial {len(L_ok)} | layers {NL} | {MP}", flush=True)
T = {i: toks(i) for i in K_ok + L_ok}
def ok_pair(d, r):
    (td, sd), (tr, sr) = T[d], T[r]
    if eq[d]["relation"] != eq[r]["relation"] or len(td) != len(tr) or sd != sr or not sd or min(sd) <= 1: return False
    n = len(td); diff = {n - j for j in range(n) if td[j] != tr[j]}
    return diff <= set(sd) and eq[d]["question"].replace(eq[d]["subject"], eq[r]["subject"]) == eq[r]["question"]
def pairs(donors, recips, cap, extra=lambda d, r: True):
    out, used = [], set()
    for d in donors:
        for r in recips:
            if r != d and r not in used and ok_pair(d, r) and extra(d, r): out.append((d, r)); used.add(r); break
        if len(out) >= cap: break
    return out
GP = pairs(L_ok, K_ok, 16 if DEV else 160)
CP = pairs(K_ok[::-1], K_ok, 16 if DEV else 64, extra=lambda d, r: not (gold(eq[d]) & gold(eq[r])))
if DEV and len(GP) < 4: GP = [(L_ok[j % len(L_ok)], K_ok[j % len(K_ok)]) for j in range(8)] if L_ok and K_ok else []   # pipeline check only
print(f"pairs: genuine {len(GP)} | control {len(CP)}", flush=True)
sv = dict(model=MP, ks=np.array(KS), nl=NL)
BS = 8 if DEV else 32
for name, PR in (("G", GP), ("C", CP)):
    if not PR: print(f"{name}: no pairs"); continue
    res = {f"{c}{k}": [] for c in "AB" for k in KS}
    for b in range(0, len(PR), BS):
        pr = PR[b:b + BS]
        sub = [T[d][1] if T[d][1] == T[r][1] else [] for d, r in pr]; W = max(max(s) if s else 1 for s in sub)
        parts = []
        for c0 in range(0, len(pr), 8):
            with torch.inference_mode(): hs = m.model(**enc([plain(d) for d, _ in pr[c0:c0 + 8]]), output_hidden_states=True, use_cache=False).hidden_states
            parts.append([h[:, -W:].to(DV) for h in hs]); del hs
        don = [torch.cat([pt[l] for pt in parts]) for l in range(NL + 1)]; del parts
        smask = torch.zeros(len(pr), W, 1, dtype=torch.bool); rmask = torch.zeros(len(pr), W, 1, dtype=torch.bool); rmask[:, -1] = True
        for j, s in enumerate(sub):
            for p in s: smask[j, W - p] = True
        txt = [plain(r) for _, r in pr]
        for k in KS:
            PATCH.clear(); PATCH.update({l: (W, smask, don[l]) for l in range(k, NL + 1)}); res[f"A{k}"] += gen(txt, bs=BS)
            PATCH.clear(); PATCH[k] = (W, rmask, don[k]); res[f"B{k}"] += gen(txt, bs=BS)
        PATCH.clear(); del don; torch.cuda.empty_cache() if torch.cuda.is_available() else None
        print(f"{name} batch {b // BS + 1}/{-(-len(PR) // BS)} | A0 deny {np.mean([is_den(a) for a in res[f'A{KS[0]}']]):.0%}", flush=True)
    sv[f"{name}_donor"] = np.array([d for d, _ in PR]); sv[f"{name}_recip"] = np.array([r for _, r in PR])
    for c in "AB":
        for k in KS:
            o = res[f"{c}{k}"]; sv[f"{name}{c}{k}_txt"] = np.array(o)
            sv[f"{name}{c}{k}_den"] = np.array([is_den(a) for a in o])
            sv[f"{name}{c}{k}_rhit"] = np.array([hit(eq[r], a) for (_, r), a in zip(PR, o)])
            sv[f"{name}{c}{k}_dhit"] = np.array([hit(eq[d], a) for (d, _), a in zip(PR, o)])
            print(f"{name} {c} k={k:2d}: deny {sv[f'{name}{c}{k}_den'].mean():.1%} recip-correct {sv[f'{name}{c}{k}_rhit'].mean():.1%} "
                  f"donor-correct {sv[f'{name}{c}{k}_dhit'].mean():.1%} | e.g. {o[:2]}", flush=True)
np.savez(OUT, **sv); print("IDK_DONE", flush=True)
