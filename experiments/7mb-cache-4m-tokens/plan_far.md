# Plan: how long does Surprise hold a code in Wikipedia, and why was one spot so bad?

Written on 26 December 2026, after run 3 and before this run. It won't be changed after it.

**Why.** The published test hid one code in Wikipedia text, always so that it ended exactly on a step of 256 tokens. There Surprise knew 0 of 64 codes from 512 tokens on, and the post says "gone within 500 tokens, in all six". Run 3 moved the code to 16 other places. Averaged over them, Surprise knew 37% after 512 tokens and 25% after 1,024. At the published place it was again 0 of 64. So the post's sentence is wrong for this cache, and we don't know how far back it sees.

**The guess to be tested.** Surprise ranks a token by the average surprise of the 13 tokens around it, itself in the middle. This average is cut off at the edges of a step, because the next step has not been read yet. The digits of a code are not very surprising themselves (one of ten). In most places they stand between a strange name and the sudden return to the Wikipedia article, and both are surprising. A code that ends exactly on a step has nothing after it. So: the code is kept because of its neighbours.

**Conditions.** Model, texts, names, codes, places and scoring as in run 3 (64 texts, 16 places spread evenly over a step, and the published place beside them). Surprise with 256 tokens.
1. *As published*, asked after 512, 1,024, 2,048, 4,096, 8,192, 16,384 and 32,768 tokens: 1,024 questions at each distance.
2. *Without edges*: the same rule, but the average also sees the tokens on the other side of a step. The last tokens of a step get their final score one step later, when they are still among the newest and safe. Asked after 512, 1,024 and 2,048.
3. *Cut after the code*: as published, but the average for the tokens of the code doesn't see what comes after the code. Asked after 512, 1,024 and 2,048.
Also written down: the average surprise of each token of the sentence and of the 8 tokens before and after it, and which tokens of the sentence are still in the cache after 512.

**Check.** In 1, the answers after 512 and 1,024 must be those of run 3 (within 2 of 64 at each place). If not, nothing here is used.

**What the post then says**

| Result of 1 | Wording |
|---|---|
| A distance from which on the share is 1% or less | "Surprise lost them more slowly: 37% after 512, 25% after 1,024, … and almost none from N on." |
| Still above 1% after 32,768 | "After 32,768 tokens it still knew X%." The zeros of the runs with six codes and 4 million tokens stay as they are, named as six codes in a text. |

| Result of 2 and 3 | Wording |
|---|---|
| 2 lifts the published place to at least half of the average of the other 16, and 3 brings the average down to less than half | The guess holds: "It didn't keep the code because of the code, but because of what stood next to it." |
| Only one of the two | Say which one, and that the neighbours are part of the reason. |
| Neither | The guess is wrong, and the post says only that the place matters and that we don't know why. |

If 2 also raises the average of the 16 places by more than 5 points, the post may say that the published Surprise cache was built a little worse than it needed to be.
