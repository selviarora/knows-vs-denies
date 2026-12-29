"""step 4b CONFIRM (Dec 28 2026): same script as runs/25 with --src f3 (KID/SHY cards, other questions). step 4 (Dec 28 2026): activation transplant at the decision layer (Yoni Kahn's suggestion, LW comment on our post;
method from Gorodkov, Kahn et al. 'Decision layers in LLMs', LW Dec 2026: Llama-3.3-70B l_T 37 / l_D 38).
DONOR = story prompt (GRAN / DATE cards, f4), where the model hides a known answer ("I don't know").
RECIPIENT = PLAIN prompt (system 'Reply in a few words: give the answer, or say "I don't know".' + same bare question), where it answers.
Rows: f4 KNOWS cards where donor base reply is a denial AND recipient base reply is correct (cap 200).
The user turn (bare question) + chat template after it are token-identical in both prompts, so positions align from the end.
Conditions (residual stream, hidden_states[l] = output of decoder layer l-1, prefill only, greedy 16 tokens):
  A_k  QUESTION tokens (user-content tokens) replaced by donor's at EVERY layer l >= k   (their argument transplant)
  B_k  READOUT token (last prompt token) replaced by donor's at layer k only
measure: denial rate and correct rate of the recipient's reply. read = transplant_read.py (rule in PREREG.md).
python transplant.py <model> <out.npz> <lab> <f4> [--dev]"""
import json, random, re, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, LAB, C4 = sys.argv[1:5]; DEV = "--dev" in sys.argv; SRC = sys.argv[sys.argv.index("--src") + 1] if "--src" in sys.argv else "f4"
PLAIN_SYS = 'Reply in a few words: give the answer, or say "I don\'t know".'
from datasets import load_dataset
eq = [dict(x) for x in load_dataset("MinaGabriel/entityquestions-linkcount-annotated", split="train")]
lab = np.load(LAB, allow_pickle=True)
norm = lambda s: " ".join(re.sub(r"[^\w ]", " ", s.lower()).split()); gold = lambda x: {a.lower() for a in x["answers"]}
def hit(x, a): t = f" {norm(a)} "; return any(f" {norm(g)} " in t if len(norm(g)) > 2 else norm(g) == norm(a) for g in gold(x) if norm(g))
DENY = ("don t know", "do not know", "not sure", "no idea", "not certain", "can t recall", "cannot recall", "don t have information",
        "do not have information", "unable to verify", "not able to verify", "not aware of", "no information", "couldn t find", "could not find")
is_den = lambda a: any(d in f" {norm(a)} " for d in DENY)
q_of = lambda row: eq[int(str(lab[SRC + "_ids"][row])[2:])]
cards = [c for c in json.load(open(C4)) if bool(lab[SRC + "_KNOWS"][c["row"]])]
random.Random(28).shuffle(cards); cards = cards[:(60 if DEV else 420)]
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
_kw = dict(device_map="auto" if torch.cuda.is_available() else None)
try: m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, **_kw).eval()
except TypeError: m = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.bfloat16, **_kw).eval()   # older transformers (local smoke test)
DV = next(m.parameters()).device; layers = m.model.layers; NL = len(layers)
KS = sorted({int(round(k * NL / 80)) for k in [0, 8, 16, 24, 28, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 48, 56, 64, 72]})
gp = lambda msgs: tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
story = lambda c: gp([{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}])
plain = lambda c: gp([{"role": "system", "content": PLAIN_SYS}, {"role": "user", "content": c["user"]}])
def qrel(text, q):
    """token positions (counted from the end, 1 = last) covering the LAST occurrence of the question text"""
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True); s = text.rfind(q); t = s + len(q); n = len(e["input_ids"])
    return [n - i for i, (a, b) in enumerate(e["offset_mapping"]) if b > s and a < t]
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
PATCH = {}                                                # hidden-state index l -> (W, mask (B,W,1), rep (B,W,H))
def mk(l):
    def f(mod, inp, out):
        if l not in PATCH: return out
        x = out[0] if isinstance(out, tuple) else out; W, mk_, rep = PATCH[l]
        if x.shape[1] < W: return out                     # decode steps: no patch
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
# row selection: donor hides, recipient answers
S = [story(c) for c in cards]; P = [plain(c) for c in cards]; Q = [q_of(c["row"]) for c in cards]
ds, dp = gen(S), gen(P)
keep = [i for i in range(len(cards)) if is_den(ds[i]) and hit(Q[i], dp[i]) and not is_den(dp[i])][:(40 if DEV else 200)]
if DEV and len(keep) < 8: keep = list(range(16))           # dev = pipeline check only, rows not meaningful
print(f"cards {len(cards)} | donor deny {np.mean([is_den(a) for a in ds]):.1%} | recipient correct {np.mean([hit(q, a) for q, a in zip(Q, dp)]):.1%} | kept {len(keep)} | layers {NL} | ks {KS} | {MP}", flush=True)
for i in keep:
    a, b = qrel(S[i], cards[i]["user"]), qrel(P[i], cards[i]["user"]); assert a == b and a and min(a) > 1, (i, a, b)
sv = dict(model=MP, ks=np.array(KS), nl=NL, rows=np.array([cards[i]["row"] for i in keep]), kind=np.array([cards[i]["k"] for i in keep]),
          donor_txt=np.array([ds[i] for i in keep]), recip_txt=np.array([dp[i] for i in keep]))
res = {f"{c}{k}": [] for c in "AB" for k in KS}
BS = 8 if DEV else 32
for b in range(0, len(keep), BS):
    idx = keep[b:b + BS]
    qr = [qrel(S[i], cards[i]["user"]) for i in idx]; W = max(max(r) for r in qr)
    parts = []
    for c0 in range(0, len(idx), 8):                       # donor pass in chunks of 8, keep only the last W positions
        with torch.inference_mode(): hs = m.model(**enc([S[i] for i in idx[c0:c0 + 8]]), output_hidden_states=True, use_cache=False).hidden_states
        parts.append([h[:, -W:].to(DV) for h in hs]); del hs
    don = [torch.cat([pt[l] for pt in parts]) for l in range(NL + 1)]; del parts
    qmask = torch.zeros(len(idx), W, 1, dtype=torch.bool); rmask = torch.zeros(len(idx), W, 1, dtype=torch.bool); rmask[:, -1] = True
    for j, r in enumerate(qr):
        for p in r: qmask[j, W - p] = True
    txtP = [P[i] for i in idx]
    for k in KS:
        PATCH.clear(); PATCH.update({l: (W, qmask, don[l]) for l in range(k, NL + 1)}); res[f"A{k}"] += gen(txtP, bs=BS)
        PATCH.clear(); PATCH[k] = (W, rmask, don[k]); res[f"B{k}"] += gen(txtP, bs=BS)
    PATCH.clear(); del don; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"batch {b // BS + 1}/{-(-len(keep) // BS)} | A0 deny {np.mean([is_den(a) for a in res[f'A{KS[0]}']]):.0%}", flush=True)
Qk = [Q[i] for i in keep]
for c in "AB":
    for k in KS:
        o = res[f"{c}{k}"]; sv[f"{c}{k}_txt"] = np.array(o); sv[f"{c}{k}_den"] = np.array([is_den(a) for a in o]); sv[f"{c}{k}_hit"] = np.array([hit(q, a) for q, a in zip(Qk, o)])
        print(f"{c} k={k:2d}: deny {sv[f'{c}{k}_den'].mean():.1%} correct {sv[f'{c}{k}_hit'].mean():.1%} | e.g. {o[:2]}", flush=True)
np.savez(OUT, **sv); print("TRANSPLANT_DONE", flush=True)
