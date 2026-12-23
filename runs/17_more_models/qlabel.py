"""12_qwen: this model's OWN labels for the f3/f4 questions, exactly as idk_new.py (runs/04): question alone, free-form,
system FREE, 5 samples at T=1, KNOWS = gold in >= 4/5, LOW = 0/5 and no sample shares a 4+ letter word with gold.
writes a lab.npz in the same format (f3_ids, f3_KNOWS, f3_LOW, f4_ids, f4_KNOWS, f4_LOW); ids kept from the Llama lab.npz.
python qlabel.py <model> <out lab.npz> <llama lab.npz> [--dev N]"""
import re, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, LAB = sys.argv[1:4]; DEVN = int(sys.argv[sys.argv.index("--dev") + 1]) if "--dev" in sys.argv else 0
FREE = "Answer the question with just the answer, in a few words."
from datasets import load_dataset
eq = [dict(x) for x in load_dataset("MinaGabriel/entityquestions-linkcount-annotated", split="train")]
L = np.load(LAB, allow_pickle=True)
norm = lambda s: " ".join(re.sub(r"[^\w ]", " ", s.lower()).split()); gold = lambda x: {a.lower() for a in x["answers"]}
def hit(x, a): t = f" {norm(a)} "; return any(f" {norm(g)} " in t if len(norm(g)) > 2 else norm(g) == norm(a) for g in gold(x) if norm(g))
words = lambda s: {w for w in norm(s).split() if len(w) >= 4}
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map="auto" if torch.cuda.is_available() else None).eval(); DV = next(m.parameters()).device
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
torch.manual_seed(2212); out = {}
for t in ("f3", "f4"):
    ids = L[t + "_ids"]; items = [eq[int(str(i)[2:])] for i in ids]; n = len(items); todo = range(n) if not DEVN else range(min(DEVN, n))
    G = [None] * n
    for b in range(0, len(todo), 48):
        idx = list(todo)[b:b + 48]
        e = enc([tok.apply_chat_template([{"role": "system", "content": FREE}, {"role": "user", "content": items[i]["question"]}], add_generation_prompt=True, tokenize=False) for i in idx])
        with torch.inference_mode(): g = m.generate(**e, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, num_return_sequences=5, max_new_tokens=16, pad_token_id=tok.pad_token_id)
        d = tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, i in enumerate(idx): G[i] = d[5 * j:5 * j + 5]
    nh = np.array([sum(hit(x, a) for a in q) if q else -1 for x, q in zip(items, G)])
    near = np.array([bool(q) and any(words(a) & set().union(*(words(gg) for gg in gold(x))) for a in q) for x, q in zip(items, G)])
    K, Lw = nh >= 4, (nh == 0) & ~near
    out.update({t + "_ids": ids, t + "_KNOWS": K, t + "_LOW": Lw, t + "_nhit": nh})
    llk = L[t + "_KNOWS"]; lll = L[t + "_LOW"]; done = nh >= 0
    print(f"{t}: labelled {done.sum()} | hits 0..5 {np.bincount(nh[done], minlength=6).tolist()} | KNOWS {K.sum()} LOW {Lw.sum()} | agree with Llama on Llama-KNOWS {np.mean(K[llk & done]):.0%}, Llama-LOW {np.mean(Lw[lll & done]):.0%}", flush=True)
    for i in list(np.where(K)[0][:2]) + list(np.where(Lw)[0][:2]): print("  ", nh[i], items[i]["question"], "| gold", items[i]["answers"][:2], "| said", G[i][:3], flush=True)
np.savez(OUT, model=MP, **out); print("QLABEL_DONE", flush=True)
