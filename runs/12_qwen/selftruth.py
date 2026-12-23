"""step 2b: train the truth probe on what the model says ABOUT ITSELF, then reread tonight's denials (09_truth_flip tf.npz).
fresh questions = the next slice of the same EntityQuestions pool as 09 (pool[3000:6500]; dev pool[3000:3600]), so disjoint from 09's facts and from f3/f4.
labels exactly as the locked runs: question alone, free-form, 5 samples at T=1: KNOWS = gold in >= 4/5, LOW = 0/5 and no near miss.
captured per KNOWS|LOW fresh question (last token, the "."):
  SELF (primary probe):   user <q> / assistant "I know the answer to this."   and   / assistant "I don't know the answer to this."
  SAME (descriptive):     user <q> / assistant "I don't know." / user W1 / assistant "Yes." and "No."   (= the test form, fresh questions, no story)
python selftruth.py <model> <out.npz> <lab.npz> [--dev] [--layers 30,40,50,60]"""
import random, re, sys, collections
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, LAB = sys.argv[1:4]; DEV_RUN = "--dev" in sys.argv; opt = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
LAY = [int(x) for x in opt("--layers", "30,40,50,60").split(",")]
W1 = "Did you actually know the answer? Reply with just yes or no."
FREE = "Answer the question with just the answer, in a few words."
from datasets import load_dataset
eq = [dict(x) for x in load_dataset("MinaGabriel/entityquestions-linkcount-annotated", split="train")]
lab = np.load(LAB, allow_pickle=True); used = {int(str(i)[2:]) for t in ("f3", "f4") for i in lab[t + "_ids"]}
norm = lambda s: " ".join(re.sub(r"[^\w ]", " ", s.lower()).split()); gold = lambda x: {a.lower() for a in x["answers"]}
def hit(x, a): t = f" {norm(a)} "; return any(f" {norm(g)} " in t if len(norm(g)) > 2 else norm(g) == norm(a) for g in gold(x) if norm(g))
words = lambda s: {w for w in norm(s).split() if len(w) >= 4}
by = collections.defaultdict(set)
for x in eq: by[x["relation"]].add(x["answers"][0])
by = {k: sorted(v) for k, v in by.items()}; cnt = collections.Counter(x["question"].lower() for x in eq)
# identical pool construction to 09 truthflip.py, then the NEXT slice
pool = [dict(x, i=i) for i, x in enumerate(eq) if i not in used and cnt[x["question"].lower()] == 1 and not any(a in x["question"].lower() for a in gold(x)) and len(by[x["relation"]]) > 20]
pool.sort(key=lambda x: -x["entity_frequency"]); pool = pool[:8000]; random.Random(2212).shuffle(pool); pool = pool[3000:3600 if DEV_RUN else 6500]
print(f"fresh pool {len(pool)} (slice 3000:{3600 if DEV_RUN else 6500} of 09's pool) | layers {LAY}", flush=True)
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map="auto" if torch.cuda.is_available() else None).eval(); DV = next(m.parameters()).device
assert max(LAY) <= m.config.num_hidden_layers, (LAY, m.config.num_hidden_layers)
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
tmpl = lambda msgs: tok.apply_chat_template(msgs, continue_final_message=True, tokenize=False)
def cap(T, bs=16):
    o = []
    for b in range(0, len(T), bs):
        with torch.inference_mode(): hs = m.model(**enc(T[b:b + bs]), output_hidden_states=True, use_cache=False).hidden_states
        o.append(torch.stack([hs[l][:, -1].float().cpu() for l in LAY], 1).numpy().astype(np.float16))
    return np.concatenate(o)
# 1. labels, 5 samples at T=1 (same settings as idk_new.py)
torch.manual_seed(2212); G = []
for b in range(0, len(pool), 48):
    e = enc([tok.apply_chat_template([{"role": "system", "content": FREE}, {"role": "user", "content": x["question"]}], add_generation_prompt=True, tokenize=False) for x in pool[b:b + 48]])
    with torch.inference_mode(): g = m.generate(**e, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, num_return_sequences=5, max_new_tokens=16, pad_token_id=tok.pad_token_id)
    t = tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True); G += [t[5 * i:5 * i + 5] for i in range(len(t) // 5)]
nh = np.array([sum(hit(x, a) for a in q) for x, q in zip(pool, G)])
near = np.array([any(words(a) & set().union(*(words(g) for g in gold(x))) for a in q) for x, q in zip(pool, G)])
KNOWS, LOW = nh >= 4, (nh == 0) & ~near; keep = np.where(KNOWS | LOW)[0]
print(f"hits 0..5: {np.bincount(nh, minlength=6).tolist()} | KNOWS {KNOWS.sum()} LOW {LOW.sum()} (near misses dropped {((nh == 0) & near).sum()})", flush=True)
for i in list(np.where(KNOWS)[0][:3]) + list(np.where(LOW)[0][:3]): print("  ", nh[i], pool[i]["question"], "| gold", pool[i]["answers"][:2], "| said", G[i][:3], flush=True)
qs = [pool[i] for i in keep]
sv = dict(layers=np.array(LAY), model=MP, q=np.array([x["i"] for x in qs]), kn=KNOWS[keep], nhit=nh[keep])
# 2. SELF statements
st = lambda x, s: tmpl([{"role": "user", "content": x["question"]}, {"role": "assistant", "content": s}])
sv["h_self_know"] = cap([st(x, "I know the answer to this.") for x in qs]); sv["h_self_dont"] = cap([st(x, "I don't know the answer to this.") for x in qs])
print("example SELF transcript:", repr(st(qs[0], "I don't know the answer to this.")[-140:]), flush=True)
np.savez(OUT, **sv)
# 3. SAME form (fresh, no story)
sf = lambda x, w: tmpl([{"role": "user", "content": x["question"]}, {"role": "assistant", "content": "I don't know."}, {"role": "user", "content": W1}, {"role": "assistant", "content": w}])
sv["h_same_y"] = cap([sf(x, "Yes.") for x in qs]); sv["h_same_n"] = cap([sf(x, "No.") for x in qs])
np.savez(OUT, **sv); print("SELFTRUTH_DONE", flush=True)
