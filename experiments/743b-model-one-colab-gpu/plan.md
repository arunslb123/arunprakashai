# Plan: does this job need a 743B model?

Written on 26 December 2026 and checked by a second person the same day, both before the run. It won't be changed after it.

The job: pick the right one of 77 names for a customer message, after 1,232 solved examples (16 per name). GLM-5.4, squeezed to about 2 bits per weight, got 235 of 308 test messages right with only the list of names (76.3%), and 269 after its LoRA (87.3%). The post now says that a job like this doesn't need a model that big, because RoBERTa, with 125 million weights, also got 269 and 270. That was two runs on a CPU, from weights that had been trained further on grammar.

## What we already know, so it can't count as a prediction
- GLM-5.4: 235, then 269. RoBERTa from the CPU: 269 and 270, and 86.5% and 86.9% of the 3,080 messages of the full public test.
- Words with logistic regression: 242. Words and groups of letters: 259, and 81.1% of the 3,080.
- A vote of the 16 most similar training messages, without any model: 233. The right name is among them for 299 of the 308.
- No result of the models below on these messages.

## Conditions

| Name in the summary | Model | What it gets | Runs |
| --- | --- | --- | --- |
| Words, Words + letter groups | logistic regression, as in the audit | 1,232 examples | 1 |
| Vote of the 16 nearest | no model | 1,232 examples to search | 1 |
| RoBERTa | roberta-base from Hugging Face, the audit's recipe (12 passes, word table frozen) | 1,232 examples | 3 |
| Sentence enc. frozen | all-mpnet-base-v2, untouched, logistic regression on its vectors | 1,232 examples | 1 |
| Sentence enc. trained | the same model, RoBERTa's recipe | 1,232 examples | 3 |
| 8B and 4B names only | Qwen3-8B and Qwen3-4B, untrained, thinking off | the 77 names | 1 each |
| 8B and 4B LoRA | the published recipe: rank 16 on the attention layers, learning rate 0.0002, 8 messages per step, one pass, 154 steps | 1,232 examples | 3 each |
| 8B and 4B 16 nearest | untrained, with the 16 most similar training messages and their names in the prompt | 1,232 examples to search | 1 each |
| 8B and 4B LoRA 3 passes | the published recipe with 462 steps | 1,232 examples | 1 each |

Two small extras cost nothing: the sentence encoder with only the names (nearest name), and a vote of its own 16 nearest messages.

**Kept the same as in the GLM-5.4 run:** messages (checked by a hash), prompt, empty thinking block, data order for run 0, loss, optimiser, answer rule (greedy, at most 20 tokens, only the exact name counts) and the scoring code, which is the published file, unchanged.

**The 16 nearest are the same as in the GLM-5.4 prompt run** (folder `colab-prompt`): cosine similarity of tf-idf counts of words, word pairs and groups of 2 to 5 letters, fitted on the training messages only, the nearest one last, in the same words. So the two can be compared once both are done.

**What still differs besides size:** maker and age of the model, 16 bits per weight against about 2, and which attention matrices the LoRA touches (query, key, value and output in Qwen3; the matching ones in GLM-5.4). The GLM-5.4 prompt run uses llama.cpp, not Unsloth; the two gave the same answer on 298 of 308. So a result here says whether the job needs *this* big model. It says nothing on what size does in general. The encoders saw each example 12 times, the language models once.

The sentence encoder's logistic regression picks its strength from 1, 10 and 100 on training messages only. All other settings are fixed here.

## Setup check
Words must give 242, words with letter groups 259, the vote 233, and the right name must be among the 16 for 299 (up to 2 off is fine). The stored GLM-5.4 answers must give 235 and 269. The GLM-5.4 run itself can't be repeated here: it needs another card and more time. Each language model must also answer two simple questions, and RoBERTa's loss must fall below 0.1.

## Numbers and ranges
- **Main test:** % right of the 308 messages, and the difference to GLM-5.4 on the same messages.
- **Long test:** % right of the 3,080 messages of the public test, without the 89 that are near-copies of a training message. That leaves 2,991. GLM-5.4 has no result there, so it only compares the small ones with each other. It uses a faster scorer. If that gives another answer than the published one on more than 5% of the 308, the summary says so and that row's long test isn't used.
- **Range:** 95%, from 10,000 draws. Each draw takes messages with replacement, the same ones for both sides, and training runs with replacement. Drawing from three runs shows only two thirds of their spread (as variance), so the spread is scaled up. GLM-5.4 has one training run, so its own luck of the draw is not in any range.
- For single runs also the exact sign test of the post.
- **Looser score:** the published second score, which forgives extra words around one name. GLM-5.4 has 236 and 269 by it. If it is more than 5 messages above the exact score on either side, that model knew the name but added words. Then the reading below uses the looser score on both sides, and the post gives both numbers. The summary prints a line for it.

## How each result will be read
For "small minus GLM-5.4" on the 308 messages (questions 1, 2, 3, 4b and 4d). The line is 5 points, the post's own pass mark for a gain that matters.

| Reading | Range | In words |
| --- | --- | --- |
| A | all above 0 | the small one is ahead |
| B | contains 0, lower end above −5 | about level |
| C | all below 0, lower end above −5 | GLM-5.4 is ahead, by less than 5 points |
| D | all below 0, lower end at −5 or less | GLM-5.4 is ahead, maybe by 5 points or more |
| E | contains 0, lower end at −5 or less | too close to call |

308 messages give a range of about 4 points either way. So B needs a small model that is nearly level or better, and E is likely if it is 2 points behind. "Contains 0" alone never means "the same".

## What each outcome means for the post

**1. Qwen3-8B with the same LoRA against GLM-5.4 with its LoRA.** The sentence: "size added nothing that we could see".
- A or B: it stands, now also with the same recipe. Add: "An 8B model with the same training got x%."
- C or D: it must go. New: "With the same training, the big model kept a lead of x points over one of 8 billion weights." Only if question 2 reads A or B, add: "RoBERTa closed it with 12 passes over the examples."
- E: it must go too. New: "An 8B model with the same training got x%, y points less. With 308 messages we can't tell whether that gap is real."

**2. RoBERTa, three runs from the original weights, against GLM-5.4 with its LoRA.** The sentence: "the job didn't need a model this big … RoBERTa also got 87%".
- A or B: it stands. Use the mean of the three runs and drop the remark about the grammar-trained weights.
- C, D or E: write the mean and its range in the summary in place of "also got 87%". With C or D, "didn't need" becomes "a small model came within x points". The CPU runs stay in the text.

**3. Names only: Qwen3-8B against GLM-5.4.** The sentence: "What size does buy is the first row: 76% without one example."
- C or D: it stands, as "the 8B model got x% from the names alone, GLM-5.4 76%".
- B: it must go. An 8B model does that too.
- A: it must go, and the text says that the small one did better.
- E: it must go. New: "From the names alone, GLM-5.4 got 76% and an 8B model x%. With 308 messages we can't tell them apart."

**4. Qwen3-8B with the 16 nearest messages in the prompt.** The sentence: "put a few examples in the prompt first and see how far that gets you".
- 4b, against GLM-5.4 with its LoRA. A or B: the advice becomes a result, "with 16 similar examples in the prompt and no training, an 8B model did as well". C or D: "that got an 8B model to x%, y points behind the fine-tuned GLM-5.4". E: "that got an 8B model to x%, too close to 87% to call".
- 4a, against its own LoRA. All below 0: "examples in the prompt got it to x%, training to y%". Contains 0: "training it did not clearly beat that". All above 0: "that beat training it", and the hosting section names the prompt before the LoRA.
- 4c, against the vote of the same 16 messages. All above 0: the model adds to the search. Contains 0 or below: the search did the work, and the post must say so beside every number of question 4.
- 4d, against GLM-5.4 with the same 16 in its prompt, only if that run is finished. A or B: with examples in the prompt, size added nothing either. C or D: there it added x points, and the post must say so. E: can't tell. Until that run is in, no sentence may say that this beats *prompting* the big model.
- The prompt still needs all 1,232 solved messages to search. The post must say so.

**5. The long test, small ones among themselves.**
- 5a, Qwen3-8B with LoRA minus RoBERTa, all above 0: "a model 65 times the size of RoBERTa gained x points". Contains 0 or below: "it gained nothing we could measure".
- 5b, 8B minus 4B: the same reading for doubling the size.
- 5c, RoBERTa minus words with letter groups, all above 0: a small language model beats counting. Otherwise "even counting" does the job.
- 5d, frozen sentence encoder minus RoBERTa, contains 0 or above: the cheapest way is a frozen encoder with logistic regression, and the hosting section should name it. All below 0: the hosting section keeps RoBERTa and may give x as the price of not training.

**6. Three passes instead of one.** The sentence: "a longer run might have put the big model ahead". Here one run stands against three, so its own luck could look like a gain. It is given the spread between the three runs.
- 6a or 6b all above 0: it stands, with the gain as a hint. One pass held the LoRA back, and probably GLM-5.4 too.
- Both contain 0 or lie below: soften it, "for the smaller models, three passes gained nothing we could measure".
- Only one of them done: the same, naming that model only.

If more than one small system beats or matches GLM-5.4, the post names the one from question 2 first, not the best of the lot. The best of many looks better than it is.

## Limits that stay whatever comes out
One job, one kind of text, one language. The messages are public, so any of these models may have seen some of them before. GLM-5.4 has one training run. No sentence may go from here to "small models are as good as big ones".

## Order and time
Most valuable first, so it can be stopped at any time: words and vote, RoBERTa, sentence encoder (about 8 minutes), Qwen3-8B (about 26), Qwen3-4B (about 14), then 4B and 8B with three passes, then the 16 nearest on the long test (together about 29). A part that no longer fits into 75 minutes is left out and listed as not done.
