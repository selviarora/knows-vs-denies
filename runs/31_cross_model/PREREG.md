# run 31: run 30's locked onset test on two other model families

locked before the run. md5 in md5.txt (line 1 = this file). Dec 29 ~3:10am.

## models (run in this order, each read separately)
1. microsoft/phi-4 (14B, 40 layers). labels: lab_phi4.npz (run 17).
2. mistralai/Mistral-Small-24B-Instruct-2501 (24B, 40 layers). labels: lab_mistral.npz (run 17).

## design
transplant_matched.py = run 29/30's script (same triples recipe: recipient plain known question; donor H story card, known
question, story reply a denial; donor U same story kind, unknown question; same relation; B_k last-token transplant). changes:
seed 32; known cards and recipients not capped (these models know fewer questions); layer grid scaled by the script to 40 layers
(round(k * 40 / 80) over run 25's grid, duplicates removed).
per triple and arm: first-flip layer f = first grid layer where the recipient's reply is a denial.

## sanity per model (if any fails: NOT INFORMATIVE for that model)
>= 100 triples where both arms flip; k = 0 denial <= 10% in both arms.

## primary per model (same rule as run 30), delta = f_H - f_U over triples where both arms flip
- CONFIRMED: median(delta) >= 1 layer AND paired wilcoxon p < .01 AND share(delta > 0) > share(delta < 0).
- NOT CONFIRMED: median(delta) <= 0 OR p >= .01.
- MIXED: anything else.
the overall claim "honest 'I don't know' lands before hiding, beyond Llama" holds if at least one of the two models is CONFIRMED and
neither shows the opposite (median(delta) < 0 with p < .01).

## secondary
median f per arm, share earlier / same / later, curves, gap as a fraction of depth (delta / layers) vs Llama's ~2/80.

## limits
a 40-layer model has half Llama's depth, so a proportional gap would be ~1 layer; the grid is every layer around the middle only
where run 25's grid is dense (the script dedupes). U and H donors are different questions by construction (as runs 29-30).
