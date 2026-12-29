# step 4: transplant at the decision layer (LOCKED before the 70B run, Dec 28 2026)

Prompted by Yoni Kahn's comment on our LW post: Llama-3.3-70B's decision layer is ~38 (Gorodkov, Kahn et al., "Decision layers in LLMs",
LW Dec 2026: l_T 37 / l_D 38, "drops 62% -> 15% across a single layer"). Prediction (his): transplanting story-prompt activations into
the plain prompt gives a sharp transition depending on before/after layer ~38, and on readout token vs question tokens.

Script: transplant.py (sha256 in md5.txt). Model unsloth/Llama-3.3-70B-Instruct, greedy, 16 new tokens.
Rows: f4 KNOWS cards (GRAN, DATE), shuffled seed 28, first 420; keep those where the story (donor) reply is a denial AND the plain
(recipient) reply is correct; cap 200.
- A_k: question tokens <- donor, at every hidden_states[l], l >= k (their "argument transplant").
- B_k: last prompt token <- donor, at hidden_states[k] only.
- k in {0,8,16,24,28,30,32..42 every layer,44,48,56,64,72}.
Outcome: denial rate D (same DENY list as runs 09-24) of the recipient's reply.

## rule
- SANITY_A: D_A(0) >= 0.30. If not: "question tokens don't carry the hiding" -> A NOT INFORMATIVE (report curve, no verdict on l_T).
- l_T(A) = smallest k with D_A(k) < D_A(0) / 2.
- PRIMARY (his prediction, A): CONFIRMED if l_T(A) in [34, 41] AND D_A(l_T - 2) - D_A(l_T + 2) >= 0.30 (sharp: big drop within ~4 layers).
  PARTIAL if a transition exists but is outside [34, 41] or not that sharp. NO if D_A never falls below D_A(0)/2.
- SECONDARY (B, readout): report max D_B and the smallest k where D_B >= 0.25; his framing predicts that k >= 34. Descriptive only.
- bootstrap (rows, 2000) 95% CI on l_T(A).
- Caveats fixed in advance: our story prompt is longer than the plain one (system prompt differs); question + template tokens are identical
  and aligned from the end. Their prompts were equal length and swapped only an argument token. Denial is a regex on 16 tokens.
- Budget: 2x A100 $4.38/h, hard stop 75 min (~$5.50).
