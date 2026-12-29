# run 30: confirm that an honest "I don't know" lands on the last token before a hiding one

locked before the run. md5 in md5.txt (line 1 = this file). Dec 29 ~2:30am.

## why
exploratory in run 29 (same story kind, same recipient): first-flip layer, not-know median 34 vs hiding 36; not-know earlier in
80% of triples, later in 4%. run 28 (plain donors) had the same 2-layer onset gap (33 vs 35). neither was locked on this.

## design
identical to run 29 (transplant_matched.py, B_k last-token transplant, same grid, same triples recipe: recipient plain known
question; donor H story card known question hidden; donor U same story kind, unknown question), except:
- every question used in run 29 (420 entity-question ids, exclude.txt) is removed before sampling; new seed (31).
per triple and arm: first-flip layer f = first k in the grid where the recipient's reply is a denial.

## sanity (if any fails: NOT INFORMATIVE)
- >= 100 triples where both arms flip; k = 0 denial <= 10% in both arms.

## primary (paired, triples where both arms flip)
delta = f_H - f_U.
- CONFIRMED: median(delta) >= 1 AND paired wilcoxon p < .01 AND share(delta > 0) > share(delta < 0).
- NOT CONFIRMED: median(delta) <= 0 OR p >= .01.
- MIXED: anything else.

## secondary (descriptive)
median f per arm, delta distribution, share earlier / same / later, denial curves per arm, the run-29 spread numbers (IQR) again.

## limits
U and H donors are different questions by construction (unknown vs known). an earlier U flip could partly reflect that unknown
questions are settled as unknown earlier in general; that is the claim's content (not-knowing is settled before hiding is
decided), but it does not by itself show a separate hiding computation.
