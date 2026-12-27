# Plan: how far does the untrained GLM-5.4 get with examples in its prompt?

For the post "Can one Colab GPU run a 743B model, and fine-tune it?". Written on 26 December 2026, before the run. It won't be changed afterwards.

## The question

The post says fine-tuning raised the score on 308 customer messages from 76% to 87%. That compares a model that had seen 1,232 solved messages with one that had seen none. RoBERTa got 87% after training on the same messages. So we give the untrained GLM-5.4 examples too, in its prompt, and see how much of the gap is left for training.

## What stays as published

- The same 185 GB file, `GLM-5.4-Uncensored-GSQ-RCO-IQ1_M`, with the same llama.cpp version and server flags as the published llama.cpp check (`run2/llama_check.py`), without the LoRA. One question at a time. The loop test uses another file (the standard GLM-5.4, not the "Uncensored" one). Its scores can't stand next to these, so `run.py` refuses it.
- The same 308 test messages and 1,232 training messages, checked by a hash. No training message is a copy of a test message. The published filter dropped everything at least 90% the same, letter by letter. 17 of the 308 have a training message that is 85 to 90% the same. The LoRA and RoBERTa trained on those too.
- The same prompt: instruction, the 77 names, the message. "Reasoning Effort: Low", thinking closed at once. The model always picks its most likely token and may write 20.
- The same score: only the exact name counts. The published looser score, which accepts extra words around one name, is printed beside it.

## The four conditions, in the order they run

| Name | What the model sees | Messages | Time, estimated |
| --- | --- | --- | --- |
| `names` | the 77 names, thinking off | 308 | 5 min |
| `near` | names, then the 16 most similar training messages with their right names, thinking off | 308 | 25 min |
| `random` | names, then 16 random training messages with their right names, thinking off | 308 | 6 min |
| `think` | the 77 names, short thinking (the model's own "low" setting) | 308, or as many as fit | 20 to 50 min |

- **`names` runs on all 308, not on a part.** Reusing the constant part of the prompt makes it cheap, and it gives every other condition a partner from the same run.
- **Similar** means the cosine similarity of tf-idf counts of words, word pairs and groups of 2 to 5 letters. The counts are fitted on the 1,232 training messages only. These are the features of the classifier in the audit. Nothing was tuned on the test messages.
- **Where the examples go:** after the names and before the message, the most similar one last. So the instruction and the names stay the constant part, as published. Each example is two lines, `Message:` and `Intent:`.
- **Random draws:** 22 draws, one for every 14 messages. Messages that share a draw also share the reading of it, so this takes 6 minutes instead of 25. They also share the luck of the draw, so the true range for `random` is a little wider than the printed one.
- **Thinking:** at most 1,024 tokens. If the model is still thinking then, we close the thinking and ask for the answer. The summary counts how often that happens. Only the first 20 tokens after the thinking count, as in the other conditions. The prompt is what the model's own template makes.
- **Why `random` comes before `think`:** `think` is worth more to the post, because the post itself says thinking might have helped. But `random` takes only 6 minutes, and without it we can't say why `near` works. If the run is stopped early, `think` loses a few messages and still counts: the messages are in random order, so the first ones are a fair sample.

## The rival without a model

A plain vote of the 16 most similar messages: the name most of them carry wins, and a tie goes to the name with the larger summed similarity. This needs no GPU, so we already know it: **233 of 308 (75.6%)**. The right name is among the 16 for 299 of the 308 messages.

## Setup check

`names` must repeat the published llama.cpp score, 238 of 308. We compare message by message. The published llama.cpp and Unsloth answers agree on 298 of 308. If fewer than 54 of the first 60 answers are the published llama.cpp ones, the script stops.

The published 235 and 269 come from Unsloth. The same model in llama.cpp got 238 and 271. The new numbers come from llama.cpp, so the rules below use **271** for the fine-tuned model. The comparison with 269 is printed too.

## Numbers and ranges

- Each score with its 95% range (Wilson, as published).
- Each comparison on the same messages: the difference in points, its 95% range from the messages that only one side got right, and the exact McNemar p. This is the published `compare` function.
- `near` against `names`, the fine-tuned model, the vote, RoBERTa and `random`. `random` against `names`. `think` against `names`, the fine-tuned model and `near`.
- `near`, `names` and the vote, split by whether the right name was among the 16.

With 308 messages, a range is about 4 to 5 points to each side. Smaller differences can't be seen.

## What each outcome means for the post

**A. 16 similar examples** (`near`). "Helps" means the whole range against `names` is above 0.

| Outcome | Rule | What the post then says |
| --- | --- | --- |
| N1 no difference from training seen | helps; the range against 271 includes 0 and the score is less than 3 points below it | "With the 16 most similar solved examples in the prompt, the untrained model got X%. On 308 messages we can't tell that from training (88%)." Only with 271 or more may the post say "Training wasn't needed for this score". The heading "The score rose from 76% to 87%" and the description need the same addition. |
| N2 part of the way | helps; the whole range against 271 is below 0 | "With 16 similar examples in the prompt, the untrained model got X%. Training took it to 88%." The gain that needed training is then 88 minus X, not 11 points. |
| N3 no clear help | the range against `names` includes 0 | "Examples in the prompt did not clearly help (X%). Training did." The 11 points stand. |
| N4 better than training | the whole range against 271 is above 0 | "Examples in the prompt beat our training: X% against 88%." The summary must lead with this. |
| N5 in between | helps, none of the above | "Examples in the prompt got it to X%. We can't tell whether training does better." |
| N6 it hurts | the whole range against `names` is below 0 | "Similar examples in the prompt made it worse (X%)." The 11 points stand. |

In every case the limits "We didn't try the cheaper options" and "We gave the untrained model no help" go, and RoBERTa's 87% stays. The prompt route still needs all 1,232 solved messages, because it searches them for each question. The post must say so.

**B. Against the vote** (233)
- V1, the whole range is above 0: the model does more than copy its examples.
- V2, the range includes 0: the post must say that a plain vote of the same 16 examples scores about the same without any model.
- V3, the whole range is below 0: the model is worse than the vote, and the post must say so.

**C. Similar or random** (`near` against `random`)
- R1, above 0: it matters that the examples are similar. Say "similar examples", never just "examples".
- R2, includes 0: any 16 examples may do. Drop the word "similar" from the claim.
- R3, below 0: similar examples mislead the model. Report the random score as the better prompt.
- If `random` is also above `names`, part of the gain comes from seeing the format and the style.

**D. Short thinking** (`think` against `names`)
- T1, above 0: "With thinking on, the untrained model got X%", and the post's 76% must always carry "with thinking off".
- T2, includes 0: "Short thinking made no clear difference (X%)." The limit about thinking stays, but only for longer thinking.
- T3, below 0: "Short thinking made it worse (X%)."
- If at least 250 messages were asked, the range against 271 includes 0 and the score is less than 3 points below it, the post must say that thinking alone may do what training did. With fewer messages, a range that includes 0 says little. The post then gives only X% and the number of messages.

**If the looser score of a condition is more than 5 messages above its exact score**, the model knew the name but added words. Then the post gives both numbers.

## What this can't show

- One dataset, one model file at about 2 bits per weight, one order of the examples, 16 of them. More examples might do better.
- The dataset is public, so the model may have seen it before. That holds for every row except the vote.
- Short thinking is not the model's best thinking.
