# run 28: where does a GENUINE "I don't know" get decided? (Llama-3.3-70B, transplant)

locked before the run. md5 in md5.txt. script: transplant_idk.py. idea: Dec 29, after runs 25-26 and Yoni Kahn's reply
(different prompt types transition at different layers).

## setup
all prompts PLAIN (no story, no motive). EntityQuestions questions from lab.npz (f3 + f4), labels re-checked in this run:
known = plain reply correct, unknown = plain reply is a denial. pairs share relation and template and differ only in the subject's
tokens (same token count), so every position aligns from the end.
- GENUINE (G): donor = unknown question, recipient = known question. up to 160 pairs.
- CONTROL (C): donor and recipient both known, disjoint gold answers. up to 64 pairs. (their original setting)
conditions, same layer grid as run 25:
- A_k: subject tokens replaced by the donor's at every layer >= k (their argument transplant).
- B_k: last prompt token replaced by the donor's at layer k only.
outcome per reply: denial (run-25 regex), recipient answer correct, donor answer correct.

## sanity (if any fails: NOT INFORMATIVE)
- S1 pipeline: C, A_0, donor-correct >= 50% (swapping the subject makes it answer about the donor, as in their paper).
- S2 transferable: G, B, max over k of denial >= 50% (the "I don't know" can be carried by the last token at all).
- S3 counts: >= 100 G pairs.

## primary: decision layer of a genuine "I don't know"
kB_G = first k in the grid where G's B denial >= 25% (same threshold as run 25's secondary). hiding: k = 35 (runs 25 and 26).
- SAME LAYER: |kB_G - 35| <= 1.
- DIFFERENT LAYER: |kB_G - 35| >= 3.
- UNCLEAR: |kB_G - 35| = 2.
95% interval for kB_G from 2000 pair bootstraps, reported alongside.

## secondary (descriptive)
- G A_0 denial vs hiding's question-token A_0 (29% run 25, 19% run 26). prediction: genuine uncertainty rides on the subject,
  so G A_0 >= 50%.
- l_A(G): first k where G's A denial falls below half of G A_0. compare with C's l_A (first k where C A donor-correct falls below
  half of C A_0) = their transition layer for plain recall, in our hands.
- full curves for G and C, both conditions, plotted with runs 25-26.

## limits stated before the run
- hiding's numbers come from story -> plain transplants; this run is plain -> plain. both measure "at which layer the last token
  carries the say-I-don't-know decision", but the contrasts differ.
- greedy 16 tokens and a denial regex; replies are saved for spot checks.
