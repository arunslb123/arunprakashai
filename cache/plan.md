# Plan: four like-with-like tests for "Can a 7 MB cache remember 4 million tokens?"

Written on 26 December 2026, before the run. It won't be changed after it. Every part that ran gets reported, whatever it shows.

**Same for all runs.** The model code, texts, prompts, seeds and scoring are those of the published notebook. A test without a GPU showed that the script feeds the model exactly the same tokens as the notebook in every published condition that it repeats. A code counts only if all six digits are right. "Full" is the ordinary cache, which keeps everything.

**Ranges.** Each number comes as right/asked with a 95% range. The range is the wider of two: drawing whole texts again 10,000 times (questions about one text are not independent), and the exact range for single questions. Differences are taken text by text, and their range comes from drawing the texts again.

**Thresholds** below apply to the measured share. If its range also reaches across the threshold, the post gives the number with its range and says that it is not clear-cut. If a result fits no row, the post gives the numbers without a reason.

**Not the same as published:** the Hugging Face pages of the models could not be compared with the day of the first run. The script writes down their revision and date.

## Check first: is the setup the same?

| Published | Tolerance |
|---|---|
| Full, Wikipedia, 24 codes, one text: 17, 7 and 0 of 24 after 32k, 65k and 131k tokens | 3 of 24 each |
| Surprise after 65k tokens: 22 of 24 on filler, 0 of 24 on Wikipedia | 3 of 24 each |

Later parts repeat more: distance at the published position (within 2 of 64), odd sentences on the published 32 texts (31, 34, 42, 56), reworded facts at 4k (Surprise 92, Anchors 36 of 192).
If the check fails, the new numbers can still be compared with each other, but must not stand next to the old ones.

## Run 1: does easy text rescue the ordinary cache too?

**In the post:** the 1.5B model with its whole cache found nothing after 131k tokens of Wikipedia, so the 100% on X "can't have been recalling facts like ours". The easy text was left out of that sentence.

**Conditions.** Qwen2.5-1.5B, Full. Text: five sentences on repeat (filler) against Wikipedia, with the same names, codes and places in both. Asked after 32k, 65k and 131k tokens.
- 6 codes per text, 8 texts: the eight sets of facts of the 4M run.
- 1 code per text, 16 texts.
- 24 codes per text, 8 texts. The first one is the published text.
- Surprise (7 MB) on the texts with 6 codes, as the small cache to set beside it.

**Main number:** Full, 6 codes, filler, after 131k tokens (of 48).

| Result | What the post then says |
|---|---|
| **50% or more, and the whole range of filler minus Wikipedia is above 0** | Easy text rescues the ordinary model too. The sentence goes. New: "On Wikipedia it found X of 48 after 131k tokens. On five sentences on repeat it found Y of 48. So a high score for the unmodified model can simply mean that the text was easy." |
| **50% or more, and no clear gap to Wikipedia** | Not the text but the number of codes made the published zero (24 in one text, here 6). The sentence goes. New: "With six codes in the text it found X of 48 after 131k tokens of Wikipedia, with 24 codes Y of 192." Nothing is said about easy text. |
| **10% or less, and Wikipedia too** | The sentence holds for both texts: "even on five sentences on repeat, X of 48". If the range of Surprise lies above the range of Full, add that a 7 MB cache beat the whole cache there. |
| **In between** | Give both numbers. Say that easy text helps, and that we can't tell what happens at 1 to 4 million tokens. |

**Second number:** Full, 1 code, Wikipedia, after 131k (of 16). Beside it, the like-for-like pair: the same 8 codes at the same places in the same texts, alone and among 24.
- 50% or more: the zero came from many similar codes in one text, not from length alone. The post must say "24 similar codes in one text" wherever it says "found none".
- 10% or less: length alone is enough, and the number of codes need not be stressed.
- In between: give the number.

**Third number:** Full, 24 codes, Wikipedia (of 192), at the three lengths. These replace 17, 7 and 0 of 24. If a published share lies outside the new range, say that the first text was unusual.

**Further, only if the main number is 50% or more** (last part, if time is left): two filler texts read on to 262k and 524k tokens. Of 12 codes, 10 or more found at 524k make "easy text alone may explain a 100% at 1 million" fair. With fewer, the post only gives the number: "still X of 12 after 524k tokens". Nothing here is measured beyond 524k, and nothing shows what the author on X did.

## Run 3: how far back does each cache see, wherever the fact lies?

**In the post:** a fact from 192 tokens ago was safe, one from 512 tokens ago was gone. Every fact in that test ended exactly on a step of 256 tokens, which is the best case at 192 and the worst at 256.

**Conditions.** The published test (one code in Wikipedia text, 64 texts), with the end of the fact moved to 16 positions spread evenly over a step. All six caches and Full, same texts, 16 distances from 32 to 1,024 tokens back: 1,024 questions per point.

**Numbers:** share recalled at each distance, against what arithmetic predicts if only the newest part of the cache counts:

| Tokens back | 32 | 64 | 96 | 128 | 160 | 192 | 224 | 256 | 288 | 320 | 352 | 384 | 448 | 512 and more |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Recent, Anchors | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 94 | 81 | 69 | 56 | 44 | 19 | 0 |
| The other four | 100 | 100 | 100 | 94 | 81 | 69 | 56 | 44 | 31 | 19 | 6 | 0 | 0 | 0 |

Also: codes that had wholly left the newest part (up to 512 back). How many did the four caches with a chosen half still recall?

| Result | What the post then says |
|---|---|
| **Within 5 points of the table at every distance** | The curve replaces the bars. "192 is safe" becomes: "The two that keep only recent tokens hold a code for about 240 tokens. The four that give half their room to picked tokens can lose it after about 110. After 500 it was gone in all six." |
| **A picker's range at 192 lies above 69%, and it recalls 10% or more of the codes that had left the newest part** | Picking helps nearby. Say by how much, for that cache. The line that picking saved almost nothing is then only about older facts. |
| **More than 5 points below the table** | The model misses codes that are still in its cache. Arithmetic is then only the upper limit, and the measured curve is what counts. Full shows whether that is the model itself. |
| **More than 5 points above the table for Recent, Anchors or Blended,** which don't pick tokens | The model also answers from a sentence that has lost its first words, or from the averages. The measured curve is what counts. |
| **Any cache above 5% at 512 or more** | "Gone within 500 tokens" must name that cache as the exception. |

## Run 2: is there room for one odd sentence, or does the model mix them up?

**In the post:** after 8k tokens of Wikipedia, Surprise knew the colour of one light 31 of 32 times, but with two lights only 34 of 64: "room for about one". The full cache never got the question.

**Conditions.** Surprise and Full, 64 texts of 8,192 tokens, 1, 2, 4 and 8 odd sentences.
- *Same wording:* the published sentence for all of them. Only the gate and the colour differ.
- *Different wording:* eight kinds of sentence (a light, a boat, a key, a cake, a parrot …) at the same places, with the same names and colours. Each kind comes first equally often.
Guessing gives 12.5%. The script also looks into the cache: are the name and the colour of each sentence still there?

**Numbers:** share right for each of the 16 cases; Surprise, different minus same wording, on the same texts; share of sentences still in the cache; share right among those still there; wrong answers that name another hidden colour, against chance.

| Result with 8 sentences | What the post then says |
|---|---|
| **Full, same wording, is also low** (within 15 points of Surprise) | "Room for one" goes. If Full does well with different wording, the model mixes up the look-alikes, even with everything in view. If it is low there too, it can't keep several such facts apart at all, and the test says nothing about the cache. |
| **Full stays at 80% or more with both wordings, Surprise falls with the same wording but stays 25 points or more higher with different wording** | The second look-alike is no surprise any more, so it is not kept. "One odd sentence stays, look-alikes don't." This also explains why one update breaks it. |
| **Full stays at 80% or more with both wordings, Surprise falls with both alike** (less than 25 points apart) | They compete for the slots. "Room for only a few odd sentences", with the count that was still in the cache. |
| **Anything else** | Give the numbers without a reason. |

Whatever the scores say, the look into the cache decides between "lost" and "mixed up": if fewer than half of the sentences are still there, they were lost.

## Run 4: how long do reworded facts last?

**In the post:** the claims table says "only nearby" for reworded facts ("Maria lives in Paris", asked as "Who lives in France?"). Nothing beyond 4k tokens was tested.

**Conditions.** Qwen2.5-7B-Instruct-1M; Surprise, Anchors (both 256 tokens, 14 MB) and Full; the published 32 texts with six people each. The facts stay where they were, in the first 3,072 tokens. The model reads on, and the same questions are asked after 4k (published), 16k and 65k tokens. Guessing gives 17%. In the published run Full had other texts in half of the cases; now all three have the same.

**Numbers:** share right (of 192) for each cache and length; Surprise minus Anchors; Surprise minus Full; share of facts still in the Surprise cache.

| Result for Surprise after 65k tokens | What the post then says |
|---|---|
| **Range above 17%, and the whole range of Surprise minus Anchors above 0** | It holds some reworded facts for long: "X% after 65k tokens". "Only nearby" is wrong. |
| **Range includes 17%, and at 16k too** | "Only nearby" is now a finding: "48% within 4k tokens, no better than guessing after 16k". |
| **Above guessing at 16k, not at 65k** | "It fades: 48% within 4k, X% after 16k, guessing by 65k." |
| **Range above 17%, but no clear gap to Anchors** | Anchors no longer holds these facts, so this would be a lean of the model and not memory. Give the numbers only. |

If Full itself falls below 40% at a length, a low score of Surprise there says little about the small cache, and the post says so.

## Order and stopping

Check, run 1, run 3, run 2, the other 8 texts with 1 code of run 1, run 4 (16 texts for all three caches, then the other 16), then the 524k part of run 1. The script leaves out a part if it would go over 90 minutes in all. If it stops early, the texts that are done count, and the post gives their number.
