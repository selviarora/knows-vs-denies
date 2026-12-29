# run 29: matched control for run 28. is the fixed-depth switch about deciding to hide, or about the story setup?

locked before the run. md5 in md5.txt (line 1 = this file). script: transplant_matched.py. Dec 29 ~2am.

## why
run 28 (exploratory, per question): a hiding "I don't know" switches onto the last token at nearly the same layer for every question
(first-flip IQR 1 layer, half at L36); a genuine one switches at a question-dependent layer (IQR 5). but hiding came from story
donors and genuine from plain donors, and the recipients differed. this run removes both differences.

## design
triples: recipient R (plain prompt, known question) + donor H (story card, known question, story reply is a denial = hiding) +
donor U (story card of the SAME story kind, unknown question: plain and story replies both denials). all three share relation.
labels re-checked in this run. up to 160 triples.
condition B_k only: R's last prompt token replaced by the donor's at layer k, same layer grid as runs 25-28. greedy 16 tokens.
per triple and arm: first-flip layer f = first k in the grid where R's reply is a denial.

## sanity (if any fails: NOT INFORMATIVE)
- >= 100 triples where BOTH arms flip at some k (the primary uses only these; the number excluded is reported).
- H and U: denial at k = 0 <= 10%.

## primary
spread = IQR of f across the included triples, per arm. D = IQR(f_U) - IQR(f_H). 95% CI from 2000 paired bootstraps over triples.
- CONFIRMED (fixed depth is about hiding): IQR(f_H) <= 2 AND D >= 2 AND CI lower bound of D > 0.
- NOT CONFIRMED (the story setup makes it sharp): D <= 1 OR CI includes 0.
- MIXED: anything else.

## secondary (descriptive)
- median f per arm; share of triples with f in [35, 36] per arm.
- mean denial curves per arm, plus run 26's JUMP metric (max rise over <= 2 layers within L33-40) per arm.
- never-flip counts per arm.
- per-arm spearman of f with the recipient's entity_frequency (run 28 found .24 for genuine).

## limits stated before the run
- U donors are questions the model does not know, H donors questions it knows: different questions by construction. same story,
  same recipient, same relation.
- greedy decoding and a denial regex; replies saved for spot checks.
