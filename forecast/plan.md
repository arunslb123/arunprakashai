# Plan: forecasting what training breaks

Written on 26 December 2026, before the run. A second reader filled in missing outcomes the same day, also before the run. From here on it stays as it is; results go elsewhere. Quotes are from the post as rewritten that day.

## Kept from the published run

`published.py` is parts 1 to 4 of the published notebook, letter for letter: model, data draw, prompts, seeds, scoring, learning-rate choice, training loop. Same models (Qwen3 base; SmolLM2 1.7B only helps to draw the facts), CounterFact, 200 facts, first 200 sentences, 8 Adam steps, 25 copies at a time, bfloat16. The published run noted no model revision; this one saves the revisions it finds.

**What is new:** the first guess itself and the place of the right answer are saved (before, only right or wrong). Gradients can also be worked out at another random start and in the middle of training. `test_run.py` checks that the new code gives the published code's numbers on a tiny model, and that a gradient taken in the middle of training is the true slope there.

**Words.** *Lost*: the right answer is no longer the first guess. *Stuck*: the taught answer is the first guess, asked in the same words. *Score*: for one fact, rank all sentences by forecast and by measured change; rank correlation; mean over facts. *Gradient*: the optimiser-aware forecast.

**Ranges.** 95%, from 2,000 redraws of whole sentences (the published method, same draws). When two conditions are compared, both use the same redraws, so the range is that of the difference. Facts, random starts and the choice of learning rate are not redrawn, so the ranges say nothing about other facts. A difference counts when its range leaves out zero. **Whatever fits none of the outcomes below is undecided:** give the numbers and draw no conclusion.

## 0. Is the setup the same? (part `check`)

1.7B, 200 sentences, two starts. Published: score 0.741 (0.720 to 0.762), lost 9.1%, stuck 95.5%, trained twice 0.96, text similarity 0.04, and score and facts lost for each of the five sentences in the post, and the measured change of the 38 facts printed with them (`published_five.json`).

- Same setup if the score is within 0.03, the loss within 2 points and the five sentences are in the draw.
- If the five sentences are missing, it is another draw with the same recipe: new and old averages may stand side by side, but not fact by fact.
- If the sentences are there but some of the 38 facts are not, the averages still compare; only the facts found can be compared one by one. Their changes should differ by far less than they moved. If they don't, find out why first.
- If score or loss is off, the new numbers may only be compared with each other.

## 1. Another start, true and false, similarity, what replaced the answers (part `start`; run 3 of the audit)

**1a. Does the gradient need the exact start?** Three starts for the forecast, three for training. *Same start* (3 pairs) against *another start* (6 pairs).
- Another start within 0.05 of the same start: the head start is small. The post may say "it also works for a copy trained from another random start" with the number.
- Lower by more than 0.05: the summary must give the lower number too, because someone who forecasts for a real training run may not know its start.
- Near the trained forecaster's 0.43 or below: "the gradient beats the reader" must go.
- In every case the reader of words still sees less than the gradient: "0.73 against 0.43, but not on equal terms" stays.

**1b. Straight line to the true end.** The forecast is given the place where the weights really ended and still assumes a straight road (2d says more). Near 1: the misses come from not knowing where training will go. Near the gradient's score: they come from the facts' answers bending on the way, as the post's drawing says. In between: both. Below the gradient's score: the end point alone says nothing useful, and 2d decides.

**1c. True and false sentences.** Lost, stuck and score for each kind, and for true sentences the model already knew. If false sentences cost clearly more (range of the difference above 0), "one false sentence costs X" gets its own number. If the range includes 0, "an average over 200 sentences, most of them false" stays, and the post may add that true ones cost about as much. True sentences that were already known are shown alone: Adam moves the weights for them too, and whatever they cost buys nothing.

**1d. Similarity.** Three signals: similar states (the published one), shared words, same topic. Each is scored against the direction of the change (published 0.04) and against its size.
- Size score above 0.15 and direction between -0.1 and 0.1: write "it can't say hurt or helped, but it says something about how much".
- Both between -0.1 and 0.1: "It may still say what will move at all" must go.
- Direction outside -0.1 to 0.1: the published 0.04 didn't hold up; give the new number.
- "Wording" may only be used for the shared-words signal.

**1e. For one sentence, which facts?** Order of the 200 facts, hits among the 40 hurt most (guessing: 8), and how well lost facts are told from kept ones (0.5 is guessing). Rivals that never read the sentence: the fact's usual change over the other 199 sentences, and how sure the model was beforehand. If a rival does as well as the gradient (range of the difference includes 0) or better, the post must say so beside "The sum shows roughly where to look". If the gradient is ahead of both, that sentence stands.

**1f. What replaced lost answers?** Shares: the answer just taught, another answer on the fact's topic, a small word such as "the", some other word; also: the old second guess, and the right answer still second or in the top five. *A tie* means that the right answer has exactly the top score, which happens because of rounding; the published count calls that lost. If small words lead, many "lost" facts may be a change of phrasing, and "gets facts wrong" is too strong. If wrong answers of the right kind lead, "wrong" is fair. The topic lists come from the dataset, so "some other word" can hold wrong answers too. If ties are more than a tenth, give the share of lost facts without them.

**1g. 1,000 facts drawn at random** from the pool that the 200 came from (up to 150 a topic), known or not. Facts lost and gained for each sentence, in numbers, and how many are right before and after. The result can be a net loss, no change or a net gain; "One sentence cost the 1.7B model 9% of the facts it knew" needs that number beside it if gains reach a third of the losses. The share lost here also shows whether 9% holds for facts that only this model knew. "Flips without training" is the noise floor.

**1h. The 8% at an eighth of the strength** (100 sentences, full precision, as published: 0.985, 8%, 0.2% lost). If at least 7 in 10 of them were right before training, "probably mostly true ones that the model already knew" loses its "probably". If fewer, that sentence is wrong and must go.

## 2. The second sentence (part `second`; run 2 of the audit)

First the published test: 48 sequences, scores 0.738 then 0.437, lost 8.6% then 29.0%.

**2a. Old against fresh, the main test.** Eight first sentences, picked before the run: the eight that follow the 200 in the draw. After each one, all 200 sentences are tried as the second, each on its own copy. The score is the published one, on what the *second* sentence alone changed. *Old*: gradient on the untouched model. *Fresh*: sentence and fact gradients worked out again after the first sentence. Because the first sentence is the same for all 200, a fresh forecast gets no credit for knowing what the first one did. Ranges redraw first and second sentences. Done in two ways:
- *Same adapter*, as in the published test: the second sentence goes on training the first one's adapter. The fresh forecast then counts both of the adapter's matrices.
- *New adapter* on top of the finished first one. Then nothing differs from the published single-sentence test except that the model has learned one sentence.

What it would mean:
- Fresh minus old above 0.05 with its range above 0, in both ways: forecasts do go out of date. "We don't know yet whether a fresh one would do better" becomes "a fresh one does", with the number.
- Only with the same adapter: it is the adapter that goes out of date, not the model. Then "We think the adapter is part of the reason" becomes the reason.
- Only with the new adapter: odd, and undecided. Look at `fresh_b_weights_only` first.
- Range within 0.05 of zero on both sides, in both ways: a fresh forecast doesn't help, and the post says so.
- Fresh worse than old: say so; "out of date" is then the wrong word.
- *Measured before* is the second sentence's true effect on the untouched model, used as a forecast: the best that any old forecast could do.
- The same 200 sentences on the untouched model should score about 0.74. A fresh score far above that would be odd: find out why before using it. (It happens on the tiny test model: 0.55 against 0.22. No leak: a first sentence taught with zero strength gives 0.22 again. The gap grows with the strength of the first sentence, and most for facts that it pushed down.)

**2b. Both sentences together.** 200 different pairs, each sentence once first and once second. The published way of scoring (old forecasts added up, 0.44) against first forecast plus fresh second one. This gain can be flattering: the fresh forecast has seen which facts the first sentence pushed down, and those tend to come back up. 2a decides, not this.

**2c. Stale or far?** One sentence taught for 16 steps, at double strength, and for 16 steps at half strength. The one-sentence score is read where one sentence costs as many facts as two did, and compared with the score for two.
- One minus two within 0.05 of zero: distance explains the drop from 0.74 to 0.44; the second sentence is not special.
- Above 0.05, range above 0: a second sentence hurts the forecast beyond the distance.
- Below -0.05, range below 0: two sentences are easier to forecast than one that costs as much.
- If one sentence never costs as much as two, the comparison is "n/a".

**2d. New gradients on the way.** One sentence with 16 gentle steps (new fact gradients every 4) and with the published 8 (every 2). Both forecasts know where training really went; one keeps the facts' gradients from the start, the other renews them. If renewing helps, the misses come from the road bending, as the post's drawing says, and "each step does go as its own gradient says" holds on Qwen3 too. If it doesn't, that sentence stays with the tiny model. Part of that bend is the adapter itself: its effect is a product of two matrices, and both grow. This needs the training itself, so it explains. It is not a forecast one could make beforehand.

## 3. Four sizes, compared fairly (part `sizes`; run 1 of the audit)

0.6B, 1.7B, 4B, 8B at 0.5, 0.65, 0.8, 1 and 1.4 times their own learning rates, 200 sentences, scored **only on facts that all four know**. These strengths differ from the post's (an eighth to double), because the comparison needs points where 50% to 100% stick. At strength 1 each model is also set beside its published numbers.

**Main comparison:** facts lost and score where 90% of the *false* sentences stick, read in straight lines over the logarithm of the strength. 1.7B against 8B decides; the other two show the trend. Checks: 75%; equal share right when reworded; and only facts that the 1.7B and the 8B were about equally sure of (first guess ahead by a similar margin, within 0.75).
- 1.7B minus 8B lost above 0: "size seems to help" loses its "seems", with the new numbers.
- Range includes 0: we can't tell whether size helps once the teaching is equal. Say that instead, and take "Do bigger models lose less?" out of the summary table.
- Below 0: the 8B loses more once as many sentences stick. The section must say the opposite.
- At 75% or in the reworded check the difference points the other way, with its range off zero: undecided.
- The gap closes on facts both were equally sure of: say that bigger models lose less *because they are surer of these facts*.
- Score at 90%, 1.7B minus 8B: below 0 keeps "easier to forecast"; otherwise it goes.
- A model that doesn't reach 90% inside the measured strengths is reported as "n/a", not guessed. If it gets there in fewer than 95% of the redraws, the summary says "shaky": the range then covers only the redraws that got there, so it is too narrow.

## What this can't settle

One dataset, short sentences, small adapters, one family of models, one learning rule. The trained forecaster isn't run again. The 200 facts were known to two models, so they are easier than most; 1g is the only look beyond them.
