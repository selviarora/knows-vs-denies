# step 4b: CONFIRM the last-token flip on fresh questions + stories (LOCKED Dec 28 2026, before any data)

Designed AFTER seeing runs/25 (flagged). runs/25 primary (question-token transplant) was NOT INFORMATIVE (D_A(0) 29.0% < 30% bar);
its descriptive last-token curve jumped 26% -> 74% between layers 35 and 36. This run tests that jump as the PRIMARY.
Script: transplant.py (runs/25 script + --src flag only), --src f3: KID + SHY cards, 0 questions shared with runs/25 (f4: GRAN, DATE).
Same rows rule (story denies, plain correct, shuffle seed 28, first 420 cards, cap 200), same ks, same conditions, same DENY regex.

## rule (B = last prompt token <- donor at hidden_states[k] only; D_B = recipient denial rate)
- SANITY_B: D_B(0) <= 10% AND D_B(72) >= 70%. If not: NOT INFORMATIVE.
- JUMP = max over measured pairs k1 < k2 with k2 - k1 <= 2 and both in [33, 40] of D_B(k2) - D_B(k1).
- PRIMARY: CONFIRMED if JUMP >= 40 points. PARTIAL if 20-40, or if a >= 40 jump exists only outside [33, 40]. NO otherwise.
- bootstrap (rows, 2000) 95% CI on JUMP. A curve reported descriptively only.
- Budget 2x A100 $4.38/h, hard stop 55 min (~$4).
