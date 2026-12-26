# Follow-up plan: how small may the first gate be?

Written on 26 December 2026 at 22:45 UTC. By then run.py had finished the sums and the trails, and was still busy with the texts and facts. So this plan was made **after** seeing those first results, and its first question comes from them. It won't be changed after the follow-up has run.

## Why a follow-up

Of the 13 two-pass settings in run 2, the best one on one-step sums keeps only 5% of the first pass and leaves the second gate to the model. It gets 91.4% (87.9 to 94.8), against 72.9% as built, 93.1% with three passes and 99.0% with four. Two things about that aren't settled:

1. 5% was the smallest first gate we tried. When the best value sits at the edge of the range, the real best may lie outside it.
2. We tuned the gate for two passes, and left the gates of three and four passes as built. That isn't like with like. Four passes may gain from the smaller first gate too.

## What runs

The same model, code, prompts, batches and scoring as in run.py. 22 settings:
- two passes as built, one pass (as built, and with its gate fully open), three and four passes as built, all gates at their averages (two and four passes), the first gate at its average
- **two passes with 0, 1, 2, 3, 4, 5, 6 and 8% of the first pass,** and the model's own second gate. At 0% the second pass starts from the same state as the first, but it can still read the first pass's keys and values
- two passes with the model's own first gate, halved for every token
- two passes with the first gate at 5% and the second at its average, or at 80%
- three and four passes with the first gate at 5%, and four passes with all gates fixed and the first at 5%

Questions: the 210 one-step sums, read twice. 240 **new** trails of two and three links and 120 **new** two-step sums, which had no part in finding the 5%. The 500 facts and 50 of the texts.

## What we expect

- The curve has a peak. At 0% we expect a score close to one pass (below 20%), because then nothing of the first pass is handed on.
- We don't know where the peak is. 2 to 6% would not surprise us.

## How each result is read

**F1, the best first gate.** Picked on one reading of the 210 sums, scored on the other, both ways.
- If it beats 5% and the range of the difference excludes 0, the post names the better value and its score.
- If not, the post says "about 5%", and gives the stretch of values that are not clearly worse than 5%.
- 0% below 20%: "the first pass has to hand on something, but very little is enough". 20% or more at 0%: that sentence goes, and the post says what 0% gets.

**F2, does it hold on new questions?** Two passes with 5% against as built, on the new trails and two-step sums.
- Range above 0: the smaller first gate helps there too. Contains 0: no clear effect there. Below 0: it costs something there. The post says which, next to the claim about sums.
- Facts and texts: a loss with a range below 0 goes into the same sentence as the gain on sums.

**F3, four passes against two, both with 5%.** On each kind of question.
- Range above 0: "extra passes still help when both sides get the better gate, by x points".
- Contains 0: "with the better gate we saw no clear gain from extra passes". If four passes are then above 97%, there is hardly any room left to gain, and the post must say so.
- Four passes as built against two with 5% is given beside it. It is the comparison of run 2.

**F4, own gate halved against 5% for all.** Contains 0: the model's choice for each token adds nothing here. Above 0: it does. Below 0: it does harm on these questions.

No other comparison counts as a test. The rest of the table is description. All limits of plan.md hold here too: one copy squeezed to 2 bits, answers without written working. A smaller first gate may help only because the first pass of a squeezed copy is noisy. We can't tell without the full model.
