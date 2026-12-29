# run 31 result (dec 29 ~4am ET)

1xA100, ~15 min.
pull/x_phi4.npz md5 80641c31..., pull/x_mistral.npz md5 26f77167... (match pod). read.txt = locked read.

## locked
- Mistral-Small-24B: CONFIRMED. 124 triples, all flip. median delta +1 layer (of 40), p 1.3e-12; honest earlier 55%, same 42%,
  later 3%.
- Phi-4: NOT INFORMATIVE (84 both-flip triples, bar was 100; hiding often never flips by the last grid layer). descriptive only:
  honest earlier 93%, same 7%, later 0%, median delta +6, p 1.6e-14. same direction, larger gap.
- OVERALL rule (>= 1 CONFIRMED, none opposite): HOLDS beyond Llama.

## exploratory
- relative depth: Mistral median first flip 18/40 = .45 for both arms (hiding a bit later per triple); Llama hiding 36/80 = .45,
  honest 34/80 = .43. Phi-4 later: honest 21/40 = .53, hiding 28/40 = .70.
- Mistral's gap in layers (+1 of 40) is proportionally the same as Llama's (+2 of 80).
- Phi-4's hiding arm plateaus at 57-68% from L28 on (the hiding state often doesn't fully carry); a bigger-n rerun would make it
  informative (needs more known questions; Phi-4 knows few).

