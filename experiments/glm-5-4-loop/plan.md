# Plan: is it the extra pass, or the gate?

Written on 26 December 2026, before the run. It won't be changed after it.

The model is the one in the post: the compressed copy of GLM-5.4 with about 2 bits per number. It answers with one digit or letter and may write nothing first. Loader, forward pass, questions, scoring and model revision are the published ones. All settings answer the same questions in the same batches, so every comparison is paired.

**A gate** decides how much of a pass a token keeps. "As built" means that the model sets it for each token. "Fixed" means one value for every token. The model has two gates and uses the second one again for every extra pass, where it opens less: on ordinary text it keeps 10% of the first pass, 53% of the second, 20% of the third and 19% of the fourth.

## First, the check

The 120 published one-step sums, in the published batches, with six published settings. Published: 77 right as built, 6 with one pass, 5 with one pass and its gate fully open, 106 with three passes, 114 with four, 91 with both gates fixed.

- **As built gets 70 to 84, and in each of the six settings at least 90% of the answers are the published ones:** the setup is the same, and new numbers may stand next to old ones.
- **Otherwise:** compare only inside this run, and say so.

When the published questions were asked again in the same batches, after loading the model anew, all 3,630 answers were the same. So we expect close to 100% here. Between 90% and 98%, something small has changed (a library, or the batches), and single answers may not be compared with the old ones, only totals.

## Run 2: gate against pass

**Question.** Four passes got 114 of 120 one-step sums right, two got 77. But two passes with both gates fixed got 91. Does the gain need another pass, or only a second pass that counts for more?

**What we already know.** At the last token of a one-step sum, the model's own second gate sits at 41% on average, below the 53% we fixed it at. On 100 ordinary texts, a second gate at 80% already did as well as a third pass (64.1% each, 63.8% as built). So the gate has a real chance.

**Settings (18).**
- Two, three and four passes as built.
- Two passes with both gates fixed at their averages (10% and 53%), and with each one fixed alone.
- Two passes with the second gate at 50, 60, 80 and 100%. The last three also with the first gate fixed at 10%.
- Two passes with the first gate at 5, 20 and 30%. The audit didn't ask for these. Without them, "no gate setting does it" would only be tested for one of the two gates.
- Three and four passes with every pass fixed at its own average (10%, 53%, 20%, 19%): do extra passes still help once no gate reads anything? The published code would fix the third and fourth pass at 53% too, which is more than twice what the model keeps of them. That would test wide extra passes, not fixed gates.

**Questions.** All 210 one-step sums there are, read twice in different company (the same question can get another answer in another batch). 240 two-step sums, 240 trails of two links and 240 of three (half published, half new). The 500 facts. 100 ordinary texts.

**A fair pick.** We try 13 two-pass settings, and the best of 13 looks good by luck alone: up to 5 points too good if all were equal. So the best setting is chosen on one reading of the 210 sums and scored on the other, and the other way round. For the rest we choose on half of the pages and score on the other half.

**Numbers compared.**
1. Best two-pass gate against three and against four passes: one-step sums, trails (two and three links together), two-step sums.
2. Its share of the gain: (best gate − as built) / (more passes − as built).
3. All gates fixed at their averages: four passes against two.
4. Facts and texts: best gate against as built.
5. How many of the 210 sums get the same answer twice.

**What each outcome means for the post.** The rule is applied to each kind of question on its own. The post's bullet follows the line for four passes.

First, is there a gain to explain? If the range of (more passes − as built) includes 0, the outcome is E, whatever the gate does. Otherwise:

| Outcome | Rule | What the post says |
|---|---|---|
| **A: the gate does as well, or better** | The range of the difference includes 0 or is below it, and the gate has at least 80% of the gain | The bullet "Four passes instead of two" can't stand alone: "Two passes do as well, with the gates fixed at X and Y." On sums, the explanation "too few looks, like the index" has to go |
| **B: mostly the pass** | More passes win, the range excludes 0, and the gate has less than half of the gain | The bullet stays, with one addition: "No setting of the two gates we tried came close: the best got N%." |
| **C: mostly the gate, but not all** | More passes win, but the gate has half of the gain or more | "About S% of the gain needs no extra pass, only other gate settings. The rest does." Both numbers go into the bullet |
| **D: can't tell** | The range includes 0, but the gate has less than 80% of the gain | Give both numbers and make no claim about the cause |
| **E: no clear gain** | More passes don't clearly beat two passes as built | "Extra passes made no clear difference here." No share, and nothing about gates. Likely for two-step sums with three passes (88 and 90 of 120 so far) |

The sentence names the setting that was best. It says "a wider second gate" only if both picks have a second gate above 53%.

- **Trails decide the story about steps.** If trails come out as B, "on short trails of links, only extra passes help" stands, now for 13 gate settings instead of one. A: that sentence goes, and "one more pass, one more step" holds for the small model on the laptop only. C: "mostly gates". D or E: no claim about steps in GLM-5.4.
- **All gates fixed, four passes against two:** if four win and the range excludes 0, extra passes help even when no gate reads anything. If the range includes 0 or is below it, we haven't shown that extra passes help without the model's own gates, and the post must say so.
- **Facts:** if the best gate is above as built and the range excludes 0, "nothing moves the facts" is wrong and must name the gate. If the range includes 0, the sentence about facts now covers gates too. If the best gate is below and the range excludes 0, fixed gates cost facts, and the post says how many.
- **Texts:** if the best gate for one-step sums costs more than 1 point here, the post may not call it a better setting, only a better one for sums.

## Run 3: one pass with a better gate

**Question.** The post says one pass gets 29% of the facts right, down from 84%, and 50% of first guesses, down from 64%. But the first gate keeps only a tenth of that one pass. How much of the damage comes from the missing pass, and how much from our cut?

**What we already know.** With the gate fully open, one pass got 334 of 500 facts (67%) and 57% of first guesses. So **"29%, down from 84%" is already unfair**, whatever this run shows. The best one-pass number belongs in the same sentence.

**Settings.** One pass as built, and with its gate at 20, 40, 60, 80 and 100%. The 100 texts of the published follow-up (the first 20 of each kind) and the same questions, plus the 120 published trails of one link. The research abstracts come from a live search and may be others today. The summary then says so. Every setting reads the same texts either way, so this only matters next to old numbers.

**Numbers compared.** Share of first guesses that are right on the 100 texts, with the gate chosen on half of the texts and scored on the other half. The share of the loss it wins back: (best one pass − one pass as built) / (two passes − one pass as built). Then facts, one, two and three links and one-step sums at the gate that is best on all 100 texts. For one-step sums also the best score that any one-pass gate gets.

| Outcome | What the post says |
|---|---|
| **Half of the loss or more comes back** (about 57% of first guesses right, or better) | "Half or more of the damage was our cut." The bullet and the table lead with the best one-pass numbers, and the as-built ones come second |
| **Less than half comes back** | "Take the second pass away and the model breaks" stands, with "even at the best gate setting it gets N%" |
| **One-step sums stay below 20% at every one-pass gate** (a blind guess gets 10%) | "Without the second pass it can't do a one-step sum" stands for all six gate settings |
| **One-step sums reach 20% or more at any of them** | That sentence goes |
| **Facts and links, whatever they are** | Next to every as-built one-pass number stands the one at the best gate. If two links reach half of the two-pass score or more, "it can't follow a second link" goes |

None of this says how a model trained with one pass would do.

## How the ranges are worked out

95%, from redrawing the questions 10,000 times. For trails whole pages are redrawn, because one page gives two questions. For texts, whole texts. p values come from a two-sided sign test on the questions where two settings differ, and for trails from flipping whole pages 20,000 times. There is no correction for the number of comparisons: only the comparisons listed here count as tests, and the rest of the table is description.

The 210 sums are all there are. The post's 120 were drawn with more multiplications (a third, against a seventh here), so the long summary also gives the score weighted that way, and the score on exactly the published 120.

## Limits

One compressed copy, one wording for each kind of question, no written working. A fixed gate treats all tokens alike, so a cleverer gate could do better than any setting here.
