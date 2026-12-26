---
title: "Can a 7 MB cache remember 4 million tokens?"
description: "It can read them. It can’t remember them. What a KV cache holds, why a small one forgets, and how to check the next claim like this with one division."
date: 2026-12-24
updated: 2026-12-26
topic: models
cover:
  idea: "It keeps only the last 256 tokens"
  motif: window
  ground: light
tags: ["Qwen2.5", "KV cache", "long context", "StreamingLLM", "H2O", "attention sink", "attention", "memory", "needle in a haystack", "PyTorch", "retrieval", "notebook"]
---

**A 7 MB cache can read 4 million tokens. It can’t remember them.** A [post on X](https://x.com/tactical_nook/status/2135265493003153598) showed Qwen2.5-1.5B, a small language model with 1.5 billion weights, reading that much text with a 7 MB memory and scoring 100%. The usual memory for it would take 112 GB. No code came with the post, so we built six memories of 7 MB, hid facts in the text and asked for them at the end.

- **On Wikipedia, all six recalled 0 of 24 old facts.** They read all 4 million tokens without trouble, and the facts were gone.
- **On five sentences on repeat, one of them recalled 22 of 24.** A text like that makes a small memory look large.
- **They see about as far back as they are big.** 7 MB is room for 256 tokens. A fact from 192 tokens ago was safe, and one from 512 tokens ago was gone.
- **Keeping the text itself, outside the model, does work.** With a search that fetched three pieces of it, the same model recalled 251 of 256 facts.

[](#fig-try) is such a memory, made small enough to look into. It has read a page of a novel and lost the code. Press Read to see when that happens. Then give it the five sentences and let it keep the surprising words.

<figure class="figure" id="fig-try" data-demo="cache">
<div class="lead"><p><span class="small">What the cache does</span><span class="sentence">Keep the last 32 words. When one comes in, the oldest goes.</span></p>
<p class="stat"><b>32 words</b><span>held, of 160 read</span></p>
<p class="stat"><b>896 KB</b><span>in the real 1.5B model</span></p></div>
<div class="sheet"><p class="small">We ask</p>
<p class="ask"><span>“The code for the boathouse is …”</span><span class="digits"><span class="digit wrong">8</span><span class="digit wrong">8</span><span class="digit wrong">8</span><span class="digit wrong">8</span></span></p>
<p class="verdict">Wrong, it was 4729. No digit of it is left, and the model writes one anyway.</p></div>
<div class="pages"><p class="page" role="group" aria-label="The text"><span class="word">Alice</span> <span class="word">watched</span> <span class="word">the</span> <span class="word">White</span> <span class="word">Rabbit</span> <span class="word">as</span> <span class="word">he</span> <span class="word">fumbled</span> <span class="word">over</span> <span class="word">the</span> <span class="word">list</span><span class="word">,</span> <span class="word">feeling</span> <span class="word">very</span> <span class="word">curious</span> <span class="word">to</span> <span class="word">see</span> <span class="word">what</span> <span class="word">the</span> <span class="word">next</span> <span class="word">witness</span> <span class="word">would</span> <span class="word">be</span> <span class="word">like</span><span class="word">,</span> <span class="word">for</span> <span class="word">they</span> <span class="word">haven’t</span> <span class="word">got</span> <span class="word">much</span> <span class="word">evidence</span> <span class="word">YET</span><span class="word">,</span> <span class="word">she</span> <span class="word">said</span> <span class="word">to</span> <span class="word">herself</span><span class="word">.</span> <span class="word fact">The</span> <span class="word fact">code</span> <span class="word fact">for</span> <span class="word fact">the</span> <span class="word fact">boathouse</span> <span class="word fact">is</span> <span class="word fact">4</span><span class="word fact">7</span><span class="word fact">2</span><span class="word fact">9</span><span class="word fact">.</span> <span class="word">Imagine</span> <span class="word">her</span> <span class="word">surprise</span><span class="word">,</span> <span class="word">when</span> <span class="word">the</span> <span class="word">White</span> <span class="word">Rabbit</span> <span class="word">read</span> <span class="word">out</span><span class="word">,</span> <span class="word">at</span> <span class="word">the</span> <span class="word">top</span> <span class="word">of</span> <span class="word">his</span> <span class="word">shrill</span> <span class="word">little</span> <span class="word">voice</span><span class="word">,</span> <span class="word">the</span> <span class="word">name</span> <span class="word">Alice</span><span class="word">!</span> <span class="word">CHAPTER</span> <span class="word">XII</span> <span class="word">Alice’s</span> <span class="word">Evidence</span> <span class="word">Here</span><span class="word">!</span> <span class="word">cried</span> <span class="word">Alice</span><span class="word">,</span> <span class="word">quite</span> <span class="word">forgetting</span> <span class="word">in</span> <span class="word">the</span> <span class="word">flurry</span> <span class="word">of</span> <span class="word">the</span> <span class="word">moment</span> <span class="word">how</span> <span class="word">large</span> <span class="word">she</span> <span class="word">had</span> <span class="word">grown</span> <span class="word">in</span> <span class="word">the</span> <span class="word">last</span> <span class="word">few</span> <span class="word">minutes</span><span class="word">,</span> <span class="word">and</span> <span class="word">she</span> <span class="word">jumped</span> <span class="word">up</span> <span class="word">in</span> <span class="word">such</span> <span class="word">a</span> <span class="word">hurry</span> <span class="word">that</span> <span class="word">she</span> <span class="word">tipped</span> <span class="word">over</span> <span class="word">the</span> <span class="word">jury</span> <span class="word">box</span> <span class="word">with</span> <span class="word">the</span> <span class="word">edge</span> <span class="word">of</span> <span class="word">her</span> <span class="word">skirt</span><span class="word">,</span> <span class="word">upsetting</span> <span class="word">all</span> <span class="word">the</span> <span class="word">jurymen</span> <span class="word">on</span> <span class="word" data-state="held">to</span> <span class="word" data-state="held">the</span> <span class="word" data-state="held">heads</span> <span class="word" data-state="held">of</span> <span class="word" data-state="held">the</span> <span class="word" data-state="held">crowd</span> <span class="word" data-state="held">below</span><span class="word" data-state="held">,</span> <span class="word" data-state="held">and</span> <span class="word" data-state="held">there</span> <span class="word" data-state="held">they</span> <span class="word" data-state="held">lay</span> <span class="word" data-state="held">sprawling</span> <span class="word" data-state="held">about</span><span class="word" data-state="held">,</span> <span class="word" data-state="held">reminding</span> <span class="word" data-state="held">her</span> <span class="word" data-state="held">very</span> <span class="word" data-state="held">much</span> <span class="word" data-state="held">of</span> <span class="word" data-state="held">a</span> <span class="word" data-state="held">globe</span> <span class="word" data-state="held">of</span> <span class="word" data-state="held">goldfish</span> <span class="word" data-state="held">she</span> <span class="word" data-state="held">had</span> <span class="word" data-state="held">accidentally</span> <span class="word" data-state="held">upset</span> <span class="word" data-state="held">the</span> <span class="word" data-state="held">week</span> <span class="word" data-state="held">before</span><span class="word" data-state="held">.</span></p></div>
<p class="key"><span class="held"><i class="held"></i>in the cache</span><span class="picked"><i class="picked"></i>picked to stay</span><span class="gone"><i class="gone"></i>read and dropped</span><span class="hidden"><i class="hidden"></i>the hidden code</span></p>
<figcaption>A transformer with 113,472 weights, trained with the code in this post and running on your device. A comma or a digit counts as a word too. The page is from <i>Alice’s Adventures in Wonderland</i>, a part that the model had never seen, without the quotation marks. When the cache picks words, it also keeps the first two (section 4 says why).</figcaption>
</figure>

<h2 class="bare">If you have two minutes</h2>

[](#table-short) has the whole story.

| Idea | The question | The answer |
| --- | --- | --- |
| **KV cache** | What does a model keep of the text it has read? | A key and a value for every token, in every layer. In this model that is 28&nbsp;KiB per token |
| **One division** | How much text fits in 7&nbsp;MB? | 7&nbsp;MB ÷ 28&nbsp;KiB = 256 tokens, less than a page |
| **Eviction** | What happens when it is full? | For every new token an old one goes, for good |
| **Choosing** | Which 256 are worth keeping? | We tried six ways. Each has to choose before it knows the question |
| **The real test** | Does any of them remember 4 million tokens? | On Wikipedia, 0 of 24 for all six |
| **Easy text** | Then how can a test show 100%? | On five sentences on repeat, the hidden fact is the only thing worth keeping |
| **What does remember** | What works, and what does it cost? | The whole cache, 14&nbsp;GB for 262,144 tokens in a 7B model. Or the text itself, 16&nbsp;MB, and a search |
| **Reading a claim** | How do I judge the next one? | Seven questions. The first is “how many bytes per token?” |

*Table: The post in eight rows. {#table-short}*

Every section that explains an idea ends with one line you can say out loud. If you know a part, read that line and move on.

## What a model keeps of the past <span id="what-a-kv-cache-holds"></span>

A model reads text as **tokens**, each a word or a piece of one, and writes one token at a time. To choose the next one, it looks back at all the earlier ones. This looking back is called [attention](/posts/2026/rnn-to-moe.html#attention-keeps-every-note).

The simplest way to look back is to read the whole text again for every new token. That gets slow very quickly. So the model takes notes while it reads. In each of its layers, every token leaves two lists of numbers. The **key** is a label that later tokens search by, and the **value** is what they get if the label fits. All the keys and values together are the **KV cache**. ([Here it is built from scratch](/posts/2026/rnn-to-moe.html#the-kv-cache-saves-the-old-work).) [](#fig-grows) shows it growing.

<figure class="figure" id="fig-grows" data-draw="cache/grows">
<figcaption>The cache while the model reads one of the facts we hid. Every thin cell is one layer’s key and value for one token.</figcaption>
</figure>

How big is it? You can work that out from a model’s [settings file](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json). Qwen2.5-1.5B has 28 layers. In each one, a token leaves a key and a value, in 2 versions called heads, with 128 numbers each. A number takes 2 bytes.

```python
layers, pair, heads, numbers, bytes_each = 28, 2, 2, 128, 2
per_token = layers * pair * heads * numbers * bytes_each
print(per_token, 'bytes =', per_token / 1024, 'KiB for each token')

for tokens in 256, 32_768, 4_194_304:
    print(f'{tokens:>9,} tokens: {tokens * per_token / 2**20:>9,.0f} MB')
```

```text
28672 bytes = 28.0 KiB for each token
      256 tokens:         7 MB
   32,768 tokens:       896 MB
4,194,304 tokens:   114,688 MB
```

That is 7 MB for 256 tokens and 112 GB for 4 million. (In this post 1 MB is 1,024 KiB and 1 GB is 1,024 MB.) If you don’t trust the sum, build the thing and weigh it:

```python
import torch
places = 256
cache = torch.zeros(28, 2, 2, places, 128, dtype=torch.bfloat16)
print(cache.nbytes / 2**20, 'MB')
```

```text
7.0 MB
```

Compare this with the text itself. Stored as plain numbers, a token takes 4 bytes. So the notes are about 7,000 times bigger than the text they are about. That is why people try so hard to shrink them. It will also show us a way out.

**Say it:** for every token it reads, a model keeps a key and a value in each layer. In this one that is 28 KiB per token, thousands of times more than the text.

## One division settles most of it

A post says “7 MB”. You know that a token takes 28 KiB. Divide.

7 MB ÷ 28 KiB = **256 tokens**, exactly. That is less than a page of a book, and the claim was about 4 million.

The number is so round that it is hardly a coincidence. The table in the post also gives a “compression ratio” for each length. It is just the number of tokens read, divided by 256.

You can do this for any model whose cache per token you know. [](#table-models) does it for four. Their designs are very different, and none of them gets far.

| Model | Cache per token | Tokens in 7 MB |
| --- | --- | --- |
| Qwen2.5-1.5B, the one in the post | 28 KiB | 256 |
| [Qwen2.5-7B-Instruct-1M](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-1M/blob/main/config.json), which we use later | 56 KiB | 128 |
| DeepSeek-V3 | 68.6 KiB | 104 |
| Kimi K3 | 27 KiB | 265 |

*Table: The same division for four models. The last two sizes are worked out in [the post on RNNs and transformers](/posts/2026/rnn-to-moe.html#now-read-a-real-one). {#table-models}*

So before anyone runs anything, we know that the cache has one place for every 16,384 tokens of the text. What is left to find out is how much 256 places can do. Perhaps you can choose the right 256. Or perhaps you can pack many tokens into one place, since 28 KiB is a lot of room for one word. We tried both.

**Say it:** divide the size of the memory by the bytes per token. That is how many tokens it holds, whatever the headline says.

## A full cache has to forget <span id="what-changes-when-the-size-is-fixed"></span>

What happens when token 257 comes in? Something has to go. That is called **eviction**. Our caches read 256 tokens at a time, so in every round there are 512 tokens and 256 places, as in [](#fig-slots).

<figure class="figure" id="fig-slots" data-draw="cache/slots">
<figcaption>One round of a cache with 256 places. Each cell stands for 16 tokens. Which half stays depends on the cache, and this pattern is an example.</figcaption>
</figure>

This is the whole life of such a cache, with plain numbers in the place of tokens:

```python
cache, rounds = [], 0
for start in range(0, 4_194_304, 256):
    cache += range(start, start + 256)      # read the next 256 tokens
    if len(cache) > 256:                    # 512 tokens, 256 slots
        cache = cache[-256:]                # half of them have to go
        rounds += 1

print(rounds, 'rounds. Oldest token still there:', cache[0])
```

```text
16383 rounds. Oldest token still there: 4194048
```

The good part is that nothing grows. The memory stays at 7 MB, and the millionth token takes as long as the first. The bad part is that what goes is gone. You can turn back a page in a book. The model can’t, because it has no book. It has only what is in these 256 places.

So reading 4 million tokens in 7 MB is real, and it is not even new. A method called [StreamingLLM](https://arxiv.org/abs/2309.17453) read that many in 2023 with a cache of fixed size. Its authors [wrote under their code](https://github.com/mit-han-lab/streaming-llm#faq): “we neither expand the LLMs’ context window nor enhance their long-term memory”. Reading a text and remembering it are two different things.

**Say it:** a cache of fixed size can read for ever, because it forgets at the same speed as it reads.

## Which 256 should stay? <span id="six-ways-to-fill-256-slots"></span>

If only 256 can stay, everything depends on which ones. We built six caches. They cover the main published ideas and the guesses people made under the post. [](#fig-six) shows what each of them keeps, and below we go through them in an order where each one repairs the one before.

<figure class="figure" id="fig-six" data-draw="cache/six">
<figcaption>Each cell is a token in reading order, simplified to 42 tokens with room for 12.</figcaption>
</figure>

### Keep the newest, and one strange thing breaks <span id="ordinary-reading-hides-the-forgetting"></span>

The simplest rule is to keep the last 256 tokens. We call this cache **Recent**. It should at least write well, because the next word depends mostly on the last few.

It doesn’t. We let it read 16 books and looked at the chance it gave to each token that really came next. Measured against the full cache, that chance was about 8 times smaller on average. Then we kept the first 4 tokens of the text and the last 252. Now it was only about 1.2 times smaller. Those 4 tokens are only how the text happens to begin. Why do they matter so much?

Because attention gives every earlier token a score and turns the scores into shares that add up to 1. The rule for that is called **softmax**. Often a token looks back and nothing there is of use. It can’t give out nothing. So models learn to put the spare attention on the very first tokens, which are always there. The authors of StreamingLLM found this and called it an [attention sink](https://arxiv.org/abs/2309.17453). Here it is with four made-up scores:

```python
scores = torch.tensor([6., 1., 2., 1.])
print(scores.softmax(0))         # the first token and three words
print(scores[1:].softmax(0))     # without the first token
```

```text
tensor([0.9692, 0.0065, 0.0178, 0.0065])
tensor([0.2119, 0.5761, 0.2119])
```

With the first token in place, it takes 97% and the three words are left almost alone. Without it, the same three scores become 21%, 58% and 21%. The model now listens hard to words it had decided to ignore, as [](#fig-sink) shows.

<figure class="figure" id="fig-sink" data-draw="cache/sink">
<figcaption>The same scores with and without the first token. The scores are made up, the shares are what softmax makes of them.</figcaption>
</figure>

So the second cache keeps the first 4 tokens and the last 252. We call it **Anchors**. It reads books almost as well as the full cache.

<details class="numbers">
<summary>Show the numbers for all six</summary>
<table>
<thead><tr><th>Cache</th><th>Extra error on 16 books</th><th>95% range</th><th>Error when a passage comes back</th></tr></thead>
<tbody>
<tr><td>Full cache</td><td>0</td><td></td><td>0.01</td></tr>
<tr><td>Sharpest look</td><td>0.17</td><td>0.14&nbsp;to&nbsp;0.19</td><td>2.37</td></tr>
<tr><td>Anchors</td><td>0.18</td><td>0.15&nbsp;to&nbsp;0.21</td><td>2.62</td></tr>
<tr><td>Most attended</td><td>0.20</td><td>0.17&nbsp;to&nbsp;0.22</td><td>1.95</td></tr>
<tr><td>Surprise</td><td>0.20</td><td>0.17&nbsp;to&nbsp;0.23</td><td>2.30</td></tr>
<tr><td>Blended</td><td>0.20</td><td>0.17&nbsp;to&nbsp;0.23</td><td>2.36</td></tr>
<tr><td>Recent</td><td>2.09</td><td>2.00&nbsp;to&nbsp;2.18</td><td>4.92</td></tr>
</tbody>
</table>
<p>The error is in <strong>nats</strong> per token. One nat more means that the token that came next had been given a chance 2.7 times smaller. So 2.09 is about 8 times smaller, and 0.18 is 1.2 times. The full cache scored 2.61 on the books. The last column is a passage that the model had already read 4,000 tokens earlier. On first reading its error is 2.73, so a cache close to that didn’t recognise it.</p>
</details>

### Keep what matters, before anyone asks

Anchors writes well and still loses every fact in the middle. So let half of the places go to the newest tokens and use the other half for something better.

- **Most attended** keeps the tokens that the others have looked at most, all looks added up. This is the idea of [H2O](https://arxiv.org/abs/2306.14048).
- **Sharpest look** keeps the tokens that once got a single strong look, in the style of [ConstantKV](https://huggingface.co/tfwnotops/Ternary-Bonsai-2-27B-ConstantKV).

Both have the same hole. Nobody looks at an access code until somebody asks for it. By then it has long been thrown out as unpopular.

**Surprise** doesn’t wait for a look. It keeps the passages that the model found hardest to predict. That is a clever rule. What you could have guessed, you can guess again. You only need to write down the rest. It has a hole too, and the real test below runs into it.

**Blended** is the other idea, packing many tokens into one place. It turns everything older into 128 averages. But an average forgets who was in it. Average the codes 482913 and 170356 and you get 326634.5, which opens neither door.

[](#table-caches) has all six. They have one weakness in common: they have to choose before the question is known. (The [RNN](/posts/2026/rnn-to-moe.html#attention-keeps-every-note), an older kind of model, has the same trouble with the one note it carries.)

| Cache | What fills its 256 places |
| --- | --- |
| Recent | The last 256 tokens |
| Anchors | The first 4 tokens and the last 252 |
| Most attended | Half recent, half the tokens that drew the most attention in total |
| Sharpest look | Half recent, half the tokens that drew the strongest single look |
| Surprise | Half recent, half from the passages that were hardest to predict |
| Blended | Half recent, half averages that soak up every older token |

*Table: The six caches. In the last four, the recent half is the first 4 tokens and the last 124. Most attended, Sharpest look and Blended choose in each layer separately. {#table-caches}*

**Say it:** a small cache has to decide what to keep before anyone has asked. Every rule is a guess about the question.

## Build one and watch it forget

You don’t need a big GPU to see all this. We trained a tiny transformer, two layers and 113,472 weights, to read *Alice’s Adventures in Wonderland* and the five sentences. Now and then the text says something like “the code for the boathouse is 4 7 2 9”, and later it says it again. To get the second one right, the model has to look back at the first.

Then we took the trained model and gave it a cache with 32 places. Nothing else changed. This is the part that chooses who has to leave:

```python
def who_goes(rule, surprise, looks, slots):
    """The cache is one over. Which token has to go, in each text?"""
    many, n = surprise.shape
    if rule == 'recent':                 # the oldest
        return torch.zeros(many, dtype=torch.long)
    if rule == 'anchors':                # the oldest, but never the first two
        return torch.full((many,), 2)
    if rule == 'surprise':               # passages: the average over 5 tokens
        score = F.avg_pool1d(surprise[:, None], 5, 1, 2,
                             count_include_pad=False)[:, 0]
    else:                                # most attended
        score = looks
    old = n - slots // 2                 # the newer half is safe
    return 2 + score[:, 2:old].argmin(1)       # the dullest of the rest goes
```

In the test there is one code at the start of each text. The model reads on, and after 8, 16, 24 and more words we ask for the code. All four digits have to be right. [](#fig-toy) shows how often they were, out of 100 tries.

<figure class="figure" id="fig-toy">
<p class="chart-title">In a novel</p>
<div class="strips" style="--n:10;--name:10.5rem">
<div class="head"><p>Words since the code</p><div class="cells"><i>8</i><i>16</i><i>24</i><i>32</i><i>48</i><i>64</i><i>96</i><i>128</i><i>160</i><i>224</i></div></div>
<div><p>Everything</p><div class="cells" role="img" aria-label="Everything: 100 after 8, 100 after 16, 100 after 24, 100 after 32, 100 after 48, 100 after 64, 100 after 96, 100 after 128, 99 after 160, 41 after 224 words"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:0.99">99</i><i style="--v:0.41">41</i></div></div>
<div><p>Recent, Anchors</p><div class="cells" role="img" aria-label="Recent, Anchors: 100 after 8, 100 after 16, 100 after 24, 0 after 32, 0 after 48, 0 after 64, 0 after 96, 0 after 128, 0 after 160, 0 after 224 words"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Most attended</p><div class="cells" role="img" aria-label="Most attended: 100 after 8, 0 after 16, 0 after 24, 0 after 32, 0 after 48, 0 after 64, 0 after 96, 0 after 128, 0 after 160, 0 after 224 words"><i style="--v:1">100</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Surprise</p><div class="cells" role="img" aria-label="Surprise: 100 after 8, 70 after 16, 0 after 24, 0 after 32, 0 after 48, 0 after 64, 0 after 96, 0 after 128, 0 after 160, 0 after 224 words"><i style="--v:1">100</i><i style="--v:0.7">70</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div class="gap"><p>Surprise, with a hint</p><div class="cells" role="img" aria-label="Surprise, with a hint: 100 after 8, 100 after 16, 100 after 24, 100 after 32, 99 after 48, 99 after 64, 97 after 96, 97 after 128, 97 after 160, 95 after 224 words"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:0.99">99</i><i style="--v:0.99">99</i><i style="--v:0.97">97</i><i style="--v:0.97">97</i><i style="--v:0.97">97</i><i style="--v:0.95">95</i></div></div>
</div>
<p class="chart-title">In five sentences on repeat</p>
<div class="strips" style="--n:10;--name:10.5rem">
<div class="head"><p>Words since the code</p><div class="cells"><i>8</i><i>16</i><i>24</i><i>32</i><i>48</i><i>64</i><i>96</i><i>128</i><i>160</i><i>224</i></div></div>
<div><p>Everything</p><div class="cells" role="img" aria-label="Everything: 100 after 8, 100 after 16, 100 after 24, 100 after 32, 100 after 48, 100 after 64, 100 after 96, 100 after 128, 93 after 160, 31 after 224 words"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:0.93">93</i><i style="--v:0.31">31</i></div></div>
<div><p>Recent, Anchors</p><div class="cells" role="img" aria-label="Recent, Anchors: 100 after 8, 100 after 16, 100 after 24, 0 after 32, 0 after 48, 0 after 64, 0 after 96, 0 after 128, 0 after 160, 0 after 224 words"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Most attended</p><div class="cells" role="img" aria-label="Most attended: 100 after 8, 0 after 16, 0 after 24, 0 after 32, 0 after 48, 0 after 64, 0 after 96, 0 after 128, 0 after 160, 0 after 224 words"><i style="--v:1">100</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Surprise</p><div class="cells" role="img" aria-label="Surprise: 100 after 8, 100 after 16, 100 after 24, 100 after 32, 100 after 48, 100 after 64, 100 after 96, 100 after 128, 100 after 160, 100 after 224 words"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i></div></div>
</div>
<figcaption>How often the tiny transformer wrote all four digits, out of 100, with 32 places in its cache (the first row has no limit). Each number is an average over 200 texts. The part of the novel was new to it. The hint is explained below.</figcaption>
</figure>

Read it row by row.

- **Recent and Anchors have a wall, and the wall is the size of the cache.** After 24 more words, everything is right. After 32, nothing is. There is no fading in between. With 16, 64 or 128 places the wall moves to where you would expect it (the notebook has that table).
- **Most attended is worse.** Half of its places go to words that were popular. The code was not, so it goes as soon as it leaves the recent half.
- **Surprise depends on the text.** In the five sentences it still knows the code after 224 words, with 32 places. The novel is full of surprises of its own, and there it does worse than simply keeping the newest.
- **The full cache fails too, in the end.** We trained on texts of up to 176 words. Past that it gets lost, although every word is still in the cache. Room is one limit, and what a model was trained for is another.
- **The row with a hint is a cheat.** We told Surprise to hold on to digits. In the same 32 places it now knows 95% of the codes after 224 words of the novel. A small cache can do very well if it knows the question before it reads. In [](#fig-try) that is the button “The digits”.

All this is one training run. In two more, from other random starts, the model learned to look far back less well: with everything kept, it knew only 52% and 14% of the codes after 128 words of the novel. The wall was in the same place both times. On the five sentences, Surprise still knew 100% and 86% after 224 words.

**Say it:** a cache of 32 places sees about 32 words back. It sees further only for what its rule happens to hold on to.

## After 4 million tokens, 0 of 24 <span id="after-4-million-tokens-only-easy-text-scores"></span><span id="reading-holds-up-remembering-doesnt"></span>

A toy shows how something works. It doesn’t show what a real model does. So here is the real test, with Qwen2.5-1.5B and six caches of exactly 7.00 MB.

Each cache read eight texts of 4,194,304 tokens. Four were Wikipedia articles. The other four were what many tests of long memory use as filler, five short sentences on repeat: “The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.” In the first 9,000 tokens of every text we hid six facts, such as “The access code for Project Falcon is 482913.” That makes 24 for each kind of text. We asked for them at the end, together with two easier questions, as in [](#fig-test). Before the run we set one pass mark: 90% of the old facts, on real text.

<figure class="figure" id="fig-test" data-draw="cache/test">
<figcaption>The test. Only the old facts need a long memory. The text is not to scale: its first 9,000 tokens are about 0.2% of it.</figcaption>
</figure>

[](#table-end) has the scores. An answer counts only if all six digits are right.

<figure class="figure tabular" id="table-end">
<table>
<thead><tr><th>Cache</th><th>Old facts, Wikipedia</th><th>Old facts, five sentences</th><th>A fact from 60 tokens ago</th><th>General knowledge</th></tr></thead>
<tbody>
<tr><td>Recent</td><td>0 of 24</td><td>0 of 24</td><td>6 of 8</td><td>15 of 32</td></tr>
<tr><td>Anchors</td><td>0 of 24</td><td>0 of 24</td><td>8 of 8</td><td>32 of 32</td></tr>
<tr><td>Most&nbsp;attended</td><td>0 of 24</td><td>0 of 24</td><td>8 of 8</td><td>32 of 32</td></tr>
<tr><td>Sharpest&nbsp;look</td><td>0 of 24</td><td>0 of 24</td><td>8 of 8</td><td>32 of 32</td></tr>
<tr><td><b>Surprise</b></td><td>0 of 24</td><td><b>22 of 24</b></td><td>8 of 8</td><td>32 of 32</td></tr>
<tr><td>Blended</td><td>0 of 24</td><td>0 of 24</td><td>8 of 8</td><td>32 of 32</td></tr>
</tbody>
</table>
<figcaption>After 4,194,304 tokens. We also asked at five earlier points, from 65,536 tokens on, and the old facts scored the same at each.</figcaption>
</figure>

Look at the last two columns first. Four of the caches had lost every old fact, and they still answered every question about recent text and about the world. The capital of France was learned in training. It is in the weights and not in the cache. So a model with no long memory at all can sound completely fine, and pass a test that asks the wrong questions.

### They see about 256 tokens back <span id="it-sees-about-as-far-back-as-256-tokens"></span><span id="a-small-cache-sees-about-256-tokens-back"></span>

Where exactly does the forgetting start? We hid one fact in Wikipedia text, let the model read on for 32 to 32,768 tokens, and asked. Up to 192 tokens back, every 7 MB cache got at least 63 of 64. At 256 the best one got 2. From 512 on, all of them got 0. It is the wall of the toy again, in a model with 1.5 billion weights. The full cache never missed. In [](#fig-reach) you can go through the caches. Try Surprise, and then Surprise on easy text.

<figure class="figure explorer" id="fig-reach">
<div class="lead">
<p><span class="small">What this cache does</span> <span class="sentence">Keep the first 4 tokens and the last 252.</span></p>
<p class="stat"><b class="old">0 of 24</b> <span class="old-after">old facts recalled after 4M tokens</span></p>
<p class="stat"><b class="reach">192</b> <span class="reach-note">tokens back, as far as it sees</span></p>
</div>
<div class="plot tall" data-kv="reach" role="img" aria-label="Anchors: facts are recalled reliably up to 192 tokens back."></div>
<p class="key"><span><i class="right"></i>Facts recalled</span> <span><i class="lost"></i>None recalled</span> <span><i class="plain"></i>Full cache</span></p>
<div class="facts">
<div><p class="chart-title after">After 4 million tokens</p><ul class="got"><li><span>Old facts hidden in Wikipedia</span> <span>0 of 24</span></li><li><span>Old facts hidden in repeated filler</span> <span>0 of 24</span></li><li><span>A fact from about 60 tokens ago</span> <span>8 of 8</span></li><li><span>General knowledge</span> <span>32 of 32</span></li></ul></div>
<div><p class="chart-title">What it holds</p><ul class="holds"><li><span>The first tokens</span> <span>4</span></li><li><span>The most recent tokens</span> <span>252</span></li></ul></div>
</div>
<details class="numbers">
<summary>Show the numbers</summary>
<table>
<thead><tr><th>Tokens back</th><th>Anchors</th><th>Recent</th><th>Most attended</th><th>Sharpest look</th><th>Surprise</th><th>Blended</th><th>Full cache</th></tr></thead>
<tbody>
<tr><td>32</td><td>64</td><td>63</td><td>64</td><td>64</td><td>64</td><td>64</td><td>64</td></tr>
<tr><td>64</td><td>64</td><td>63</td><td>64</td><td>64</td><td>64</td><td>64</td><td>64</td></tr>
<tr><td>128</td><td>64</td><td>63</td><td>64</td><td>64</td><td>64</td><td>64</td><td>64</td></tr>
<tr><td>192</td><td>64</td><td>63</td><td>64</td><td>64</td><td>64</td><td>64</td><td>64</td></tr>
<tr><td>256</td><td>0</td><td>0</td><td>0</td><td>0</td><td>2</td><td>0</td><td>64</td></tr>
<tr><td>384</td><td>0</td><td>0</td><td>0</td><td>0</td><td>2</td><td>0</td><td>64</td></tr>
<tr><td>512</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>64</td></tr>
<tr><td>768</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>64</td></tr>
<tr><td>1,024</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>64</td></tr>
<tr><td>2,048</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>64</td></tr>
<tr><td>4,096</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>64</td></tr>
<tr><td>8,192</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>64</td></tr>
<tr><td>16,384</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>64</td></tr>
<tr><td>32,768</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>64</td></tr>
</tbody>
</table>
</details>
<figcaption>Each bar is 64 facts, hidden that far back; hover or tap for the count. The bars are for Wikipedia unless the button says easy text, and the full-cache line always is. A lucky guess at a six-digit code is one in a million.</figcaption>
</figure>

The authors of StreamingLLM [measured the same wall](https://arxiv.org/pdf/2309.17453) in a Llama-2 model with 7 billion weights (their Table 7). With 2,048 places it answered 75% of the questions about something 1,840 tokens back, and 0% about something 2,300 tokens back.

### You recall what you keep, and no more

Maybe 256 places is just too few to choose well. So we spread 32 facts through a text of 16,384 tokens and made the cache bigger, step by step. In [](#fig-size), recall goes up about as fast as the share of the text that is kept. With room for half of the text, Anchors recalled 49% of the facts.

<figure class="figure" id="fig-size">
<div class="two">
<div>
<p class="chart-title">Recall follows the share of text kept</p>
<p class="key"><span><i class="anchors"></i>Facts recalled, Anchors</span> <span><i class="dash"></i>Share of the text kept</span></p>
<div class="plot" data-kv="size" role="img" aria-label="Recall rises from 0% at 7 MB to 49% at 224 MB, which holds 50% of the text, and 90% with everything kept."></div>
</div>
<div>
<p class="chart-title">Picking tokens doesn’t beat keeping them</p>
<p class="key"><span><i class="anchors"></i>Anchors</span> <span><i class="attended"></i>Most attended</span> <span><i class="sharpest"></i>Sharpest look</span> <span><i class="surprise"></i>Surprise</span></p>
<div class="plot" data-kv="pickers" role="img" aria-label="At 224 MB Anchors recalls 49%, Most attended 31%, Sharpest look 28% and Surprise 25%."></div>
</div>
</div>
<details class="numbers">
<summary>Show the numbers</summary>
<table>
<thead><tr><th>Cache size</th><th>Share of text</th><th>Anchors</th><th>Most attended</th><th>Sharpest look</th><th>Surprise</th></tr></thead>
<tbody>
<tr><td>7 MB</td><td>1.6%</td><td>0 of 128</td><td>0 of 128</td><td>0 of 128</td><td>0 of 128</td></tr>
<tr><td>14 MB</td><td>3.1%</td><td>0 of 128</td><td>1 of 128</td><td>0 of 128</td><td>0 of 128</td></tr>
<tr><td>28 MB</td><td>6.2%</td><td>4 of 128</td><td>1 of 128</td><td>0 of 128</td><td>0 of 128</td></tr>
<tr><td>56 MB</td><td>12%</td><td>15 of 128</td><td>4 of 128</td><td>4 of 128</td><td>4 of 128</td></tr>
<tr><td>112 MB</td><td>25%</td><td>31 of 128</td><td>18 of 128</td><td>16 of 128</td><td>16 of 128</td></tr>
<tr><td>224 MB</td><td>50%</td><td>63 of 128</td><td>40 of 128</td><td>36 of 128</td><td>32 of 128</td></tr>
<tr><td>448 MB (all)</td><td>100%</td><td>115 of 128</td><td></td><td></td><td></td></tr>
</tbody>
</table>
</details>
<figcaption>Wikipedia text, 128 questions per point.</figcaption>
</figure>

The second chart was the surprise for us. The three caches that pick tokens by a clever rule did worse than the one that keeps the newest. At 224 MB they got 25% to 31%. The recent half of their places alone holds 25% of the text. So the other half, the carefully chosen one, brought little or nothing.

**Say it:** after 4 million tokens the small caches sounded fine and knew nothing old. They recall about the share of the text that they hold.

## Why an easy text flatters <span id="easy-filler-flatters-a-small-cache"></span>

And yet one cache got 22 of 24. Go back to what Surprise does: it keeps what was hard to predict. After a few rounds of “the grass is green”, a model can say the five sentences by heart. Nothing in them is a surprise any more. Then comes “the access code for Project Falcon is 482913”. In such a text, sentences like this are the only surprise there is. So they stay.

Wikipedia is full of names, dates and places. Each one is a surprise, and they all want the same places. [](#fig-needle) shows the difference.

<figure class="figure" id="fig-needle" data-draw="cache/needle">
<figcaption>Why the same fact stays in one text and goes in the other. The taller a bar, the harder that token was to predict. The heights are made up to show the idea.</figcaption>
</figure>

So a nearly perfect score after 4 million tokens is possible with 7 MB, if the text is this easy. We can’t tell whether the test in the post worked like this. It doesn’t say what the text was.

How far does the trick go? We gave Surprise its best chance on Wikipedia. We hid one very odd sentence, about the colour of a signal light, with eight colours to choose from. After 8,192 tokens it knew the colour 32 times out of 32. After 524,288 it was right 7 times, and guessing gives 4. With two odd sentences in 8,192 tokens it knew 34 of 64. There is room for about one, as [](#fig-odd) shows.

<figure class="figure" id="fig-odd">
<div class="two">
<div>
<p class="chart-title">One odd sentence, fading as it reads</p>
<p class="key"><span><i class="surprise-ring"></i>Repeated filler</span> <span><i class="surprise"></i>Wikipedia</span></p>
<div class="plot" data-kv="fading" role="img" aria-label="In repeated filler the odd sentence is never lost. In Wikipedia recall falls from 100% at 8k tokens to 22% at 524k."></div>
</div>
<div>
<p class="chart-title">Room for about one</p>
<p class="key"><span><i class="surprise"></i>Still known after 8k tokens of Wikipedia</span></p>
<div class="plot" data-kv="room" role="img" aria-label="With one odd sentence the cache still knows 97%. With two it knows 53%, and with 32 it is guessing."></div>
</div>
</div>
<details class="numbers">
<summary>Show the numbers</summary>
<table>
<thead><tr><th>Tokens read</th><th>Repeated filler</th><th>Wikipedia</th></tr></thead>
<tbody>
<tr><td>2k</td><td>16 of 16</td><td>32 of 32</td></tr>
<tr><td>8k</td><td>16 of 16</td><td>32 of 32</td></tr>
<tr><td>32k</td><td>16 of 16</td><td>28 of 32</td></tr>
<tr><td>131k</td><td>16 of 16</td><td>13 of 32</td></tr>
<tr><td>524k</td><td>16 of 16</td><td>7 of 32</td></tr>
</tbody>
</table>
</details>
<figcaption>Surprise cache only. The question has eight possible answers, so guessing scores 12.5%.</figcaption>
</figure>

The toy has the same limit. With one code in the five sentences, it knew it every time after 160 words of text. With two, it knew the first one 65% of the time, and with three 15%. Then we put 20 words of the novel after a single code. That was enough: 0%.

### One update breaks it <span id="a-stronger-model-on-harder-questions"></span><span id="one-cache-kept-some-reworded-facts"></span>

There is a worse problem. Suppose the text says that the light at Gate Falcon is red, and 400 tokens later that it is now blue. The first sentence is a surprise. The second is nearly the same sentence again, so it isn’t. [](#fig-update) shows what probably happens.

<figure class="figure" id="fig-update" data-draw="cache/update">
<figcaption>What we think happens in the Surprise cache when a fact changes. The sentences are shortened: the hidden ones read “Update: the signal light at Gate Falcon is now red.”</figcaption>
</figure>

We tested this with a model from the same family that has 7 billion weights (**7B**), and is better at questions like these. When the colour never changed, Surprise was right 64 times out of 64. When it changed once, it was right **0 times out of 64**. Guessing would get about 8, and the full cache got 56. Zero is worse than forgetting. A cache that had forgotten would guess, and be right now and then. This one seems to give the old colour every time.

In fairness, the same model also gave Surprise its best result. We hid lines like “Maria lives in Paris” 1,000 to 4,000 tokens back in Wikipedia text and asked who lives in France. It got 48%, the full cache 64%, and the other five were close to guessing, which is 17%.

<details class="numbers">
<summary>Show the numbers for both tests</summary>
<table>
<thead><tr><th>Cache, 7B model</th><th>Colour never changed</th><th>Changed once</th><th>Changed 3 times</th><th>Changed 7 times</th><th>Reworded fact, 1k to 4k back</th><th>The same, in the last 170 tokens</th></tr></thead>
<tbody>
<tr><td>Full cache</td><td>64 of 64</td><td>56 of 64</td><td>25 of 64</td><td>14 of 64</td><td>123 of 192</td><td>147 of 192</td></tr>
<tr><td>Surprise</td><td>64 of 64</td><td>0 of 64</td><td>3 of 64</td><td>5 of 64</td><td>92 of 192</td><td>146 of 192</td></tr>
<tr><td>Blended</td><td>8 of 64</td><td>12 of 64</td><td>8 of 64</td><td>11 of 64</td><td>42 of 192</td><td>112 of 192</td></tr>
<tr><td>Most attended</td><td>9 of 64</td><td>11 of 64</td><td>14 of 64</td><td>7 of 64</td><td>37 of 192</td><td>111 of 192</td></tr>
<tr><td>Anchors</td><td>13 of 64</td><td>9 of 64</td><td>8 of 64</td><td>9 of 64</td><td>36 of 192</td><td>157 of 192</td></tr>
<tr><td>Recent</td><td>11 of 64</td><td>9 of 64</td><td>12 of 64</td><td>12 of 64</td><td>33 of 192</td><td>65 of 192</td></tr>
<tr><td>Sharpest look</td><td>9 of 64</td><td>11 of 64</td><td>9 of 64</td><td>10 of 64</td><td>32 of 192</td><td>107 of 192</td></tr>
</tbody>
</table>
<p>For the 7B model, 256 places are 14 MB. The last mention of the colour was 2,048 tokens before the question. The reworded facts had six people to choose from.</p>
</details>

**Say it:** keep the surprises, and one odd sentence in a dull text is easy to remember. Real text is full of odd sentences.

## What does remember, and what it costs

Two things did recall old facts from Wikipedia. Both keep everything somewhere.

### Keep the whole cache <span id="real-long-context-costs-real-memory"></span>

The first is to pay for it. We took a 7B model that was built for texts of up to a million tokens and let it keep every key and value. [](#table-long) has the result, next to what it costs.

| Tokens read | 7B, whole cache | Its size | 7B, only 256 tokens | 1.5B, whole cache |
| --- | --- | --- | --- | --- |
| 32,768 | 24 of 24 | 1.75&nbsp;GB | 0 of 24 | 17 of 24 |
| 65,536 | 24 of 24 | 3.5&nbsp;GB | 0 of 24 | 7 of 24 |
| 131,072 | 24 of 24 | 7&nbsp;GB | 0 of 24 | 0 of 24 |
| 262,144 | 23 of 24 | 14&nbsp;GB | 0 of 24 | 0 of 24 |

*Table: 24 facts hidden in the first 9,000 tokens of Wikipedia text. The 7B is Qwen2.5-7B-Instruct-1M. {#table-long}*

The last column is the toy’s other limit. [The page of the 1.5B model](https://huggingface.co/Qwen/Qwen2.5-1.5B) gives it a **context length** of 32,768 tokens, the longest text it is made for. Past that it lost the old facts even with its whole cache, and from 131,072 tokens on it found none. Yet the table in the post on X gives this same model, unmodified, 100% at 1 to 4 million tokens. Whatever that test measured, it can’t have been recalling facts like ours.

### Or keep the text and search it <span id="keep-the-text-outside-the-model-and-it-works"></span>

Remember that the notes are 7,000 times bigger than the text. So why store the notes? Store the text. 4 million tokens are 16 MB. When a question comes, find the few pieces that seem to fit, and let the model read only those. This is called **retrieval**.

Here is a small one. We hid 20 access codes in *Moby Dick* (all of it, 212,000 words). The search looks for the pieces that share words with the question, and a rare word counts for more than a common one.

```python
# pieces of 64 words that overlap by 16, and which words are in each
pieces = [' '.join(words[i:i+64]) for i in range(0, len(words), 48)]
bags = [set(re.findall(r'\w+', piece.lower())) for piece in pieces]
found_in = Counter(word for bag in bags for word in bag)

def search(question, k=3):
    asked = set(re.findall(r'\w+', question.lower())) & set(found_in)
    worth = {word: math.log(len(pieces) / found_in[word]) for word in asked}
    score = [sum(worth[word] for word in asked & bag) for bag in bags]
    return sorted(range(len(pieces)), key=lambda i: -score[i])[:k]
```

```text
20 of 20 codes are in the 3 best of 4421 pieces
```

Our real test worked the same way, as in [](#fig-lookup). The 1.5B model read the three best pieces and nothing else, so its cache never held more than 256 tokens. Out of 4 million tokens of Wikipedia it recalled **251 of 256 facts**.

<figure class="figure" id="fig-lookup" data-draw="cache/lookup">
<figcaption>The text stays outside the model, and only three pieces of it go in. Neighbouring pieces overlap by 16 tokens.</figcaption>
</figure>

The memory has moved, not vanished. It is 16 MB of text for each stream, and the search index comes on top. If somebody shows you a tiny cache with a perfect memory, ask what is stored next to it.

A search also has gaps of its own. We hid one more sentence in the whale book, “Maria works in town as a dentist.” Then we asked two questions:

```text
Where does Maria work? True
Who can help me with a toothache? False
```

The second question shares no useful word with the sentence. The search brought back a man in Melville’s book who has heard that a conscience is “worse nor a toothache”. In the real test we searched for such reworded questions by meaning, with a small **embedding model** (it turns a text into numbers, so that similar meanings get similar numbers). It found the right passage 0 times out of 48. Facts that change are hard too. When a colour was given four times, the search found the latest one 49 times out of 64, and the model then got only 15 right.

<details class="numbers">
<summary>Show the numbers</summary>
<table>
<thead><tr><th>Kind of question, 4 million tokens</th><th>Right passage found</th><th>Answered correctly</th><th>Guessing</th></tr></thead>
<tbody>
<tr><td>Exact six-digit fact</td><td>256 of 256</td><td>251 of 256</td><td>near 0</td></tr>
<tr><td>Colour of a light, given four times</td><td>49 of 64</td><td>15 of 64</td><td>8 of 64</td></tr>
<tr><td>Reworded: who to see about a toothache</td><td>0 of 48</td><td>8 of 48</td><td>8 of 48</td></tr>
</tbody>
</table>
</details>

### What a small cache is good for <span id="what-a-fixed-cache-is-good-for"></span><span id="what-it-is-good-for"></span>

None of this makes a fixed cache useless. It is the right tool when only the recent part matters: live captions, or a log that you watch for the latest event. It never runs out of memory, and it never slows down. If an answer may depend on something from long ago, store the text and search it, or pay for the whole cache.

**Say it:** to remember something you have to keep it somewhere. The text is the cheapest place, and then you need a good search.

## How to read a memory claim <span id="the-posted-table-gives-away-more-than-it-says"></span>

There will be another post like this one, with another model and a bigger number. [](#table-check) has the questions to ask. You can answer most of them without a computer.

<figure class="figure tabular" id="table-check">
<table class="full">
<thead><tr><th>Ask</th><th>Because</th><th>In this case</th></tr></thead>
<tbody>
<tr><td><b>How many bytes per token?</b></td><td>The size divided by that is the number of tokens it holds</td><td>7 MB ÷ 28 KiB = 256 tokens</td></tr>
<tr><td><b>What was the text?</b></td><td>In a dull text, a hidden fact is easy to keep</td><td>The post doesn’t say</td></tr>
<tr><td><b>How far back was the fact?</b></td><td>The length of the text is not the distance to the fact</td><td>55,000 to 1.78 million tokens back, not 4 million</td></tr>
<tr><td><b>Could it answer without the text?</b></td><td>Recent text and general knowledge need no long memory</td><td>Four of our caches forgot everything old and got 100% on those</td></tr>
<tr><td><b>How many questions?</b></td><td>With a few, luck can do it</td><td>Four at each length</td></tr>
<tr><td><b>What is stored elsewhere?</b></td><td>Text on a disk is memory too</td><td>For a version with 100 million tokens, the author spoke of <a href="https://x.com/tactical_nook/status/2135329831118049358">“a hybrid approach”</a></td></tr>
<tr><td><b>What can the model do with a full cache?</b></td><td>A model has a length it was made for</td><td>32,768 tokens. Ours found nothing from 131,072 on</td></tr>
</tbody>
</table>
<figcaption>Seven questions for any claim about a model’s memory. The distances and the number of questions come from <a href="https://x.com/tactical_nook/status/2135266533425250439">a later screenshot</a> by the author.</figcaption>
</figure>

The fifth question deserves a sum. The post has 100% at every length, and each 100% is four right answers out of four. How good does a cache have to be to get four out of four? Multiply its chance by itself, four times:

```python
print(f'right 40% of the time: 4 of 4 in {0.40**4:.1%} of tries')
print(f'right 14% of the time: 0 of 24 in {0.86**24:.1%} of tries')
```

```text
right 40% of the time: 4 of 4 in 2.6% of tries
right 14% of the time: 0 of 24 in 2.7% of tries
```

A cache that is right only 40% of the time still gets a perfect score about once in 40 tries. So “four out of four” means “probably better than 40%”, and no more. The same sum applies to us. A cache that remembers 14% of the facts would get 0 of 24 about once in 37 tries. So our zeros mean “at most about 14%”. If you want to claim more, ask more questions.

[](#table-claims) goes back to the claims one by one. The author’s [summary](https://x.com/tactical_nook/status/2135321703844598246) names three kinds of recall. We don’t know the method, so this tests the claim and not their code.

<figure class="figure tabular" id="table-claims">
<table class="verdicts">
<thead><tr><th>Claim</th><th>What we found</th><th>Verdict</th></tr></thead>
<tbody>
<tr><th scope="row">Reads 4M tokens in a flat 7 MB</th><td data-label="Result">All six caches stayed at 7.00 MB. One text took 8.8 minutes on an A100</td><td data-label="Verdict"><span class="yes">Holds</span></td></tr>
<tr><th scope="row">Recalls exact facts</th><td data-label="Result">0 of 24 for every cache, on Wikipedia</td><td data-label="Verdict"><span class="no">Failed</span></td></tr>
<tr><th scope="row">Recalls reworded facts</th><td data-label="Result">In a 7B model the best cache got 48%, against 64% for a full one, and we asked only up to 4k tokens back</td><td data-label="Verdict"><span class="part">Only nearby</span></td></tr>
<tr><th scope="row">Keeps running totals</th><td data-label="Result">We didn’t test this</td><td data-label="Verdict"><span class="part">Not tested</span></td></tr>
</tbody>
</table>
<figcaption>What the post on X claims for a 7 MB cache, and how our six did.</figcaption>
</figure>

**Say it:** ask how many bytes per token, what text, how far back, how many questions, and what is stored elsewhere.

## Explain it to someone

Try each of these out loud before you open it.

<details class="qa"><summary>What is in a KV cache?</summary><p>A key and a value for every token the model has read, in every layer. The key is a label to search by, and the value is what that token has to offer. It is there so that the model doesn’t have to read the whole text again for each new word.</p></details>
<details class="qa"><summary>How can you tell in ten seconds that 7 MB can’t hold 4 million tokens?</summary><p>This model needs 28 KiB for each token. 7 MB divided by 28 KiB is 256. So at any moment it has the notes of 256 tokens, and the other 4 million are gone or blended into them.</p></details>
<details class="qa"><summary>It read 4 million tokens and still wrote good answers. Doesn’t that prove it remembers?</summary><p>No. Good writing needs the last few sentences and what the model learned in training. Four of our caches had lost every old fact and still got every question about recent text and general knowledge right. You only see the loss when you ask for something old.</p></details>
<details class="qa"><summary>Why does it fall apart when you drop the first few tokens?</summary><p>Attention gives out shares that add up to 1. When nothing is of use, models put their spare attention on the first tokens. Take those away and the spare share lands on words that should have been ignored. Keeping four tokens repairs it.</p></details>
<details class="qa"><summary>Why did the same cache get 22 of 24 on one text and 0 on the other?</summary><p>It keeps what is hard to predict. In five sentences on repeat, the hidden fact is the only thing it couldn’t predict, so it stays for ever. In Wikipedia every name and date is hard to predict, and the fact is crowded out.</p></details>
<details class="qa"><summary>Can’t you just compress the cache?</summary><p>Yes, and people do. Numbers with 4 bits in place of 16 make it four times smaller, so 7 MB would hold 1,024 tokens. But for 4 million tokens you’d have less than 2 bytes left for each one. That is less than it takes to write down which word it was.</p></details>
<details class="qa"><summary>Why not simply use a model with a longer context?</summary><p>You can, if you pay. The 7B model remembered nearly everything at 262,144 tokens, and its cache was 14 GB by then, for one text. It also has to be a model that was trained for that length. The small one lost facts even with everything still in its cache.</p></details>
<details class="qa"><summary>Isn’t searching the stored text cheating?</summary><p>No, it is the sensible way to do it. It is only cheating if you don’t mention it. The memory is then the stored text, 16 MB in our case, and the cache is just the desk where three pieces of it get read.</p></details>
<details class="qa"><summary>You got 0 and the author got 100%. Who is wrong?</summary><p>Perhaps nobody. We don’t know their method, their text or what counted as an answer. A very easy text could explain a high score, and four questions per length is too few to tell. With the code, anyone could check.</p></details>
<details class="qa"><summary>So is it impossible?</summary><p>We haven’t shown that. By our measure, 4 million tokens of a book hold about 2 MB of news, and that would fit. But nobody has shown us a cache that small in which a model can still look things up. And we built only six.</p></details>

## What we can’t say yet <span id="what-this-does-not-show"></span>

- **That it can’t be done.** We built six caches. A better one that we didn’t think of could exist. On books, a token told our 1.5B model about half a byte of news (2.61 nats). At that rate 4 million tokens hold about 2 MB of it. So the room would be there, if somebody finds a way to use it.
- **A precise zero.** Each result at 4 million tokens rests on 24 facts per cache, so the true rate could be as high as 14%.
- **Other kinds of memory.** The long runs asked for exact six-digit codes. Looser facts may last longer. We didn’t test running totals.
- **The 7B model at its limit.** We tested it up to 262,144 tokens and not a million.
- **A plan fixed in advance.** Only the pass mark of 90% was. We replaced our first test with reworded facts, because the 1.5B model failed it even with a full cache. The odd sentence and the tests with the 7B model were added after the first results.
- **Anything large from the toy.** It has 113,472 weights and one kind of fact. It shows how the rules work, and the numbers for real models come from the big runs.

<span id="what-would-change-our-mind"></span>What would change our mind is the code, or a test on real text with old facts, at least 100 questions per length, and all memory counted.

## Run it yourself <span id="the-code"></span>

[A small notebook](/notebooks/7mb-cache-4m-tokens-small.ipynb) has all the code of this post: the sums, the tiny transformer with its caches, and the search through *Moby Dick*. It needs no GPU, and it took us about three minutes on one CPU core. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/7mb-cache-4m-tokens-small.ipynb). Three things to change, and to guess before you run them:

- **Give the caches 48 places in place of 32.** Where will the wall be? And will Surprise now hold two codes?
- **Use fewer words of the novel.** We put 20 after the code, and it was gone. Would 8 be enough? Would 2?
- **Give another hint.** Tell the cache to hold on to the names of the places and not to the digits. The name stands right before the code. Is that close enough?

[The big notebook](/notebooks/kv_cache_7mb_test.ipynb) is the one behind the real results. It needs an A100 GPU, and the six runs of 4 million tokens alone take about 85 minutes. It was saved without its output, so the tables above are the place to see what it found. Each result is saved as it lands, and a rerun in the same session carries on where it stopped.

<span id="built-on"></span>The ideas for the caches come from [StreamingLLM](https://arxiv.org/abs/2309.17453), [H2O](https://arxiv.org/abs/2306.14048) and [ConstantKV](https://huggingface.co/tfwnotops/Ternary-Bonsai-2-27B-ConstantKV). The models are [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) and [Qwen2.5-7B-Instruct-1M](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-1M). The Wikipedia text is [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext), the 16 books are from [PG-19](https://huggingface.co/datasets/emozilla/pg19-test), and *Alice* and *Moby Dick* come with [NLTK](https://github.com/nltk/nltk_data), from Project Gutenberg.
