# run 29 result (dec 29 ~2:25am ET)

2xA100, ~30 min.
pull/matched.npz md5 de7bfea88f0ef4567c9b8d26ed30e215 (matches pod). read.txt = locked read.

## locked
sanity pass (158 of 160 triples flip in both arms; k=0 denial 0% both).
IQR(first-flip) hiding 1.8 vs not-know 2.0, D = 0.2 [-1.0, 1.0] -> VERDICT: NOT CONFIRMED.
with the same story and the same recipient, a genuine "I don't know" is just as sharp and fixed-depth as hiding. run 28's spread
came from the plain-donor / different-recipient setup, not from the decision to hide. the fixed-depth idea is dead.

## exploratory (post hoc)
- ONSET differs: not-know lands on the last token ~2 layers EARLIER than hiding on the same recipient. median first flip 34 vs 36;
  80% of triples earlier, 16% same, 4% later; paired wilcoxon p ~6e-22. L34: not-know 68.8% vs hiding 20.6%.
- run 28's locked onset was also 2 layers apart (genuine 33 vs hiding 35, verdict UNCLEAR by a 3-layer bar). two runs, same
  direction, neither locked on this. reading: "I don't know the answer" is settled ~L33-34, "I'll hide the answer" ~L35-36,
  i.e. hiding comes after recall, consistent with Yoni's recall transition l_A(C) = 32 in run 28.
- per-arm JUMP: hiding 53.1, not-know 56.9 (both sharp).
- recipient fame no longer predicts flip layer (spearman .10/.11, ns).

## next
lock a confirm with the PAIRED ONSET as primary (fresh triples, story kinds held out): e.g. median f_H - f_U >= 1 and paired test
p < .01. if it holds: hiding is decided after the model has retrieved the answer, ~2 layers later than an honest "I don't know".
