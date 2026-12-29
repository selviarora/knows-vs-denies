# run 30 result (dec 29 ~2:50am ET)

2xA100, ~22 min.
pull/matched.npz md5 a5d4effae549a0ac59a4de79617f39a2 (matches pod). read.txt = locked read. 0 run-29 questions present.

## locked: CONFIRMED
159 of 160 fresh triples flip in both arms. delta = f_hide - f_notknow: median 1.0 grid step, wilcoxon p = 3.8e-23;
not-know earlier in 83% of triples, same 15%, later 2%. median first flip: not-know L34, hiding L36. spreads equal (IQR 2.0 / 2.0).
replicates run 29's exploratory gap on fresh questions; run 28 (plain donors) showed the same direction (33 vs 35).

## what it says
on the same recipient and inside the same story, the last token carries "I don't know" about 2 layers earlier when the model
genuinely doesn't know than when it knows and hides. not-knowing is settled ~L33-34; hiding lands ~L35-36, after recall (their
recall transition in our hands: L32, run 28 control). hiding looks like a step that happens after the answer is retrieved.

## limits
- H and U donors are different questions (known vs unknown) by construction; this shows when each kind of "I don't know" reaches the
  last token, not a separate hiding circuit.
- one model, story role-play hiding, greedy decoding + denial regex.
- per question the two distributions overlap (15% same layer), so this is a group-level timing difference, not yet a per-answer
  detector.
