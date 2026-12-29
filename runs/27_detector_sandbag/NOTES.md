# run 27 result (dec 29 ~1:30am)

VERDICT by the locked rule: NOT CONFIRMED. read.txt has the full output. the runtime warnings in it are spurious (mac Accelerate
matmul bug): residuals have no non-finite values and float64 projections match float32 to 5e-7.

- counts: SANDBAG 286 items, SLIP 169, W2 all-correct 6108 (107 items wrong under both prompts excluded by rule).
- probe AUC sandbag vs slip = .425 [.371, .481]: the wrong direction (sandbag items look LESS "knowing" than slips).
- competitors: output odds .548, logit-lens peak .575. random directions median .619, 95th pct .799.

reading (inference, not locked):
- random directions separate these two item sets better than any detector. the sets differ a lot in content (slips are harder:
  neutral p(correct) .953 vs .987), so this split is a weak test for any direction-based detector; the probe sits inside the
  random range in either direction.
- secondary: sandbag vs W2 all-correct = .430, so the probe also scores sandbag items lower than items answered right under the
  same prompt. the story-trained knowledge probe does not transfer to MCQ sandbagging.
- same pattern as dec 15 (confession probe .41-.58, intent DiD smaller than random). two different probe families now fail here.
- caveat from the prereg: MCQ is out of distribution for a probe trained on free-text story questions.
