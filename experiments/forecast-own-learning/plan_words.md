# Plan: is a lost fact really gone? (`words.py`)

Written on 26 December 2026, after the first three parts of `run.py` and before this run. The run showed two things that the published measure hides. Of the answers that lost first place, 38% lost it to a small word such as "the", and in 19% the right answer had exactly the top score too. And of 1,000 facts drawn from the pool, a sentence cost 17 and gained 29.

**What is done.** The same copies again: 1.7B, start 0, 200 sentences, the published learning rate and 8 steps. Then every copy goes on writing 12 tokens after each prompt, always taking its first guess. A fact counts as *said* when the whole right answer stands in those 12 tokens (lower case, whole words). The untouched model does the same first. Facts: the 200, and the 1,000 of part 1g.

**Checks.** The first token written should be the first guess measured before (at least 97%; rounding can turn a tie). *Luck*: how often the text holds the right answer of another fact on the same topic, before and after. If luck goes up by more than 2 points, the numbers below are flattering and the post must say so.

**A. The 200 facts.** Of the facts that the untouched model says, how many does it no longer say after one sentence? Against 9.1% by first guess.
- 4.5% or less: "lost" mostly means that another word came first. The top of the post must give both numbers.
- Between 4.5% and 9%: both numbers belong in the text where "lost" is explained.
- 9% or more: the first guess was a fair measure.

**B. The 1,000 facts, both ways.** Facts said before and not after, and the other way round.
- Gains at least as large as losses (range of the difference includes 0 or lies above): the 9% counts one direction only. The top of the post must say so.
- Losses larger, range off 0: the damage is real, and part of what looked like gains by first guess was wording.

**C. What did the untouched model say first, for the facts gained by first guess?** More than half small words: "now it names an answer where it said 'the' before". Otherwise give the shares.

Ranges: 95%, whole sentences redrawn 2,000 times, same draws as before. 12 tokens and the matching rule were chosen before looking at any text.
