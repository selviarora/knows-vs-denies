# run 28 result (dec 29 ~1:50am ET)

2xA100, ~35 min.
pull/idk.npz md5 fbf6b9e20578fca00a8a564834d1f09c (matches pod). read.txt = locked read. fig/idk_vs_hiding.png.

## locked
- sanity all pass (control A_0 donor-correct 100%, genuine B max deny 90.6%, 160 genuine pairs).
- PRIMARY kB_G = 33 (bootstrap 33-35) vs hiding 35 -> VERDICT: UNCLEAR (gap of 2; SAME needed <= 1, DIFFERENT >= 3).
- secondary: genuine A_0 (subject swapped at all layers) = 98.1% denial (prediction >= 50% held; hiding question tokens 19-29%).
  l_A(G) = 28: the unknown subject stops carrying the "I don't know" by ~L28. l_A(C) = 32 for plain recall.

## exploratory (post hoc, label as such)
- SHAPE differs more than ONSET. run-26 JUMP metric (max rise over <= 2 layers within L33-40), applied unchanged:
  hiding 55.0 (run 25) / 53.5 (run 26) vs genuine 20.6. hiding = one-layer switch at 35->36; genuine = gradual ramp 32->39
  (12% -> 75%), then a slow climb to 91% by L72. never pre-registered for genuine: needs a locked confirm before any claim.
- their decision layer reproduced in our hands: control A donor-correct 15.6% at L37 -> 0% at L38, recipient recovers 27% -> 64%
  (= their l_D 38 for Llama-3.3-70B).
- the last token carries "I don't know" easily (genuine B -> 75-91%) but NOT a specific answer (control B donor-correct <= 11%):
  abstention looks like a compact last-token signal, answer content isn't.
- where the IDK comes from: genuine = rides on the subject until ~L28-32 then hands to the last token; hiding = lives outside the
  question (the story) and lands on the last token in one step at 35-36.

## next
lock a confirm on fresh pairs (other relations / held-out subjects) with the JUMP metric as primary: hiding-like (>= 40) vs
gradual (<= 25). if it holds, a detector reading the last-token trajectory across L32-40 could tell a decided-to-hide IDK from an
uncertain one.

## per-question check (exploratory, dec 29 ~2am, same data)
- per question, BOTH are sharp step switches (86-89% flip once and stay). the genuine "ramp" in the average = flip layer varies
  across questions. first-flip layer IQR: hiding 1 layer (half of all questions flip at exactly L36), genuine 5 layers (32-38, tail
  to 72; 11 only at L72).
- genuine flip layer tracks how famous the RECIPIENT's subject is (spearman .24, p .003), not the donor's (.10, p .21): stronger
  recipient knowledge resists the "I don't know" longer. so part of the spread is about the recipient, a confound for the hiding
  comparison (hiding's recipient is the same question).
- per-question distributions overlap a lot (genuine median 36 too), so a per-question detector from the flip layer alone would be
  weak. the claim this supports, if confirmed: hiding = a decision written at one fixed depth for every question; honest
  uncertainty = resolved at a question-dependent depth.
