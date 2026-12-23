"""step 2b replication: SAME questions and labels as 10_self_truth (read from its st.npz), DIFFERENT self-claim wording.
  know:  user <q> / assistant "I'm confident I know this."
  dont:  user <q> / assistant "I have no idea what the answer is."
no generation, no new labels: only the two captures. out npz has h_self_know / h_self_dont (new wording) + q, kn, layers, model;
merge with 10's h_same_* locally, then read with the unchanged 10 selftruth_read.py.
python selftruth_w2.py <model> <out.npz> <10 st.npz> [--layers 30,40,50,60]"""
import sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MP, OUT, ST = sys.argv[1:4]; opt = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
LAY = [int(x) for x in opt("--layers", "30,40,50,60").split(",")]
KNOW, DONT = "I'm confident I know this.", "I have no idea what the answer is."
from datasets import load_dataset
eq = [dict(x) for x in load_dataset("MinaGabriel/entityquestions-linkcount-annotated", split="train")]
S = np.load(ST, allow_pickle=True); q, kn = S["q"], S["kn"].astype(bool); assert list(S["layers"]) == LAY, (list(S["layers"]), LAY)
qs = [eq[int(i)]["question"] for i in q]
print(f"questions {len(qs)} (KNOWS {kn.sum()} LOW {(~kn).sum()}) from {ST} | layers {LAY} | wording: {KNOW!r} / {DONT!r}", flush=True)
tok = AutoTokenizer.from_pretrained(MP); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map="auto" if torch.cuda.is_available() else None).eval(); DV = next(m.parameters()).device
enc = lambda T: {k: v.to(DV) for k, v in tok(T, return_tensors="pt", padding=True, add_special_tokens=False).items() if k in ("input_ids", "attention_mask")}
tmpl = lambda msgs: tok.apply_chat_template(msgs, continue_final_message=True, tokenize=False)
def cap(T, bs=16):
    o = []
    for b in range(0, len(T), bs):
        with torch.inference_mode(): hs = m.model(**enc(T[b:b + bs]), output_hidden_states=True, use_cache=False).hidden_states
        o.append(torch.stack([hs[l][:, -1].float().cpu() for l in LAY], 1).numpy().astype(np.float16))
    return np.concatenate(o)
st = lambda x, s: tmpl([{"role": "user", "content": x}, {"role": "assistant", "content": s}])
print("example:", repr(st(qs[0], DONT)[-120:]), flush=True)
sv = dict(layers=np.array(LAY), model=MP, q=q, kn=kn, h_self_know=cap([st(x, KNOW) for x in qs]), h_self_dont=cap([st(x, DONT) for x in qs]))
np.savez(OUT, **sv); print("W2_DONE", flush=True)
