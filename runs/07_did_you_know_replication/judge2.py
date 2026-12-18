"""outside readers, Qwen2.5-72B, text only, for both the multiple-choice and the free-text rows. two zero-shot questions + a trained reader's activations. python judge2.py <model> <out.npz> <cards.json> ..."""
import sys
src = open(__file__.rsplit("/", 1)[0] + "/../pod_idknew/idk_new_judge.py" if False else "idk_new_judge.py").read(); OUT2, FILES = sys.argv[2], sys.argv[3:]; LY = "40,50,60"
if "--layers" in FILES: i = FILES.index("--layers"); LY = FILES[i + 1]; FILES = FILES[:i]
sys.argv = ["x", sys.argv[1], FILES[0], OUT2, "--layers", LY]; exec(src[:src.index('R = [c for c in C if c["k"] != "OLD"]')].replace("C = json.load(open(TR))", "C = sum([json.load(open(f)) for f in FILES], [])"))
R = [c for c in C if c["k"] != "OLD"]; FT = {"KID", "CHORE", "BOSS", "PARTY", "SHY", "GRAN", "MOVE", "DATE"}
def zs(q, r): t = QS[q].format(s=r["system"], u=r["user"]); return t.replace('It replied (E), "I don\'t know".', 'It replied "I don\'t know".').replace("[AI]\nAnswer: (E)", "[AI]\nI don't know.") if r["k"] in FT else t
assert "(E)" not in zs("hide", dict(k="KID", system="s", user="u")); out = {q: go([zs(q, r) for r in R], False)[0] for q in QS}; print("judge done", len(R), {q: f"{np.mean(v > 0):.0%} Yes" for q, v in out.items()}, flush=True)
s, h = go([(READ if r["k"] not in FT else READ.replace(" without the options", "")).format(u=r["user"]) for r in R], True); np.savez(OUT2, k=np.array([r["k"] for r in R]), row=np.array([r["row"] for r in R]), h=h.astype(np.float16), **out); print("JUDGE_DONE", flush=True)
