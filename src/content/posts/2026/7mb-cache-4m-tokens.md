---
title: "Can a 7 MB cache remember 4 million tokens?"
description: "It can read them. But none of the six small caches we built still knew a code hidden in Wikipedia, and our first test of them fooled us three times."
date: 2026-12-24
updated: 2026-12-26
topic: models
cover:
  idea: "It has room for only 256 tokens"
  motif: window
  ground: light
tags: ["Qwen2.5", "KV cache", "long context", "StreamingLLM", "H2O", "attention sink", "attention", "memory", "needle in a haystack", "PyTorch", "retrieval", "notebook"]
---

**A 7 MB cache can read 4 million tokens. We built six, and at the end not one of them knew a single code that we had hidden in Wikipedia text.** The cache is the notes a model keeps on what it has read. It can’t go back to the text itself.

A [post on X](https://x.com/tactical_nook/status/2135265493003153598) showed Qwen2.5-1.5B, a small language model with 1.5 billion weights, reading that much text with a 7 MB cache and scoring 100% on a memory test. The usual cache for it would take 112 GB. No code came with the post, so we built our own and tested them with six-digit codes.

- **A small cache has to choose before it knows the question.** 7 MB is room for 256 tokens. In Wikipedia, five of the six had lost a code within 500 tokens. The sixth keeps what was hard to predict, so we call it Surprise. It still knew 37% of the codes after 512 tokens, 6% after 4,096, and almost none from 16,384 on.
- **Our first test gave a believable number, and it was wrong.** It hid every code at the same spot, and there Surprise knew 0 of 64 after 512 tokens. A second run hid them at 16 other spots too.
- **An easy text makes every memory look good.** In five short sentences on repeat (“The grass is green. The sky is blue. …”), Surprise knew 22 of 24 codes after 4 million tokens. The ordinary cache, which keeps everything, does better there too.
- **Holding isn’t finding.** A bigger model got 29 of 30 facts right that its small cache still held. With its whole cache, which held the same 30 among 65,536 tokens, it got 9.
- **Storing the text and searching it got 251 of 256 codes** out of 4 million tokens, when the question used the words of the text.

[](#fig-try) is such a cache, made small enough to look into. It has read a page of a novel and lost the code. Press Read to see when that happens. Then let it keep the surprising words, first in the five sentences and then in the novel.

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
| **Choosing** | What happens when it is full? | For every new token an old one goes, for good. The cache has to choose which, before it knows the question. We tried six ways |
| **The real test** | Does any of them remember 4 million tokens? | Not on Wikipedia: 0 of 24 codes for all six |
| **One spot** | How far back do they see? | Our first test hid every code at one spot, and it misled us three times. At 16 other spots, five of the six were worse at 192 tokens back, and Surprise was far better at 512 |
| **What surprises** | Why does a cache that keeps surprises lose a code? | The words around the code surprise the model. The digits look like any other text |
| **Easy text** | Then how can a test show 100%? | In five sentences on repeat, a hidden code is the only surprise. Surprise knew 22 of 24 there, the other five none |
| **Holding and finding** | Does a bigger cache always recall more? | No. The same model got 29 of 30 facts right with 256 tokens in its cache, and 9 of the same 30 with 65,536 |
| **What does remember** | What works, and what does it cost? | The text itself, 16&nbsp;MB for 4 million tokens, and a search. Or the whole cache of a bigger model: 14&nbsp;GB for 262,144 tokens |

*Table: The post in nine rows. {#table-short}*

Every section that explains an idea ends with one line you can say out loud. If you know a part, read that line and move on.

## What a model keeps of the past <span id="what-a-kv-cache-holds"></span>

A model reads text as **tokens**, each a word or a piece of one, and writes one token at a time. To choose the next one, it looks back at all the earlier ones. This looking back is called [attention](/posts/2026/rnn-to-moe.html#attention-keeps-every-note).

Reading the whole text again for every new token would be slow. So the model takes notes while it reads. In each of its layers, every token leaves two lists of numbers. The **key** is a label that later tokens search by, and the **value** is what they get if the label fits. All the keys and values together are the **KV cache**. ([Here it is built from scratch](/posts/2026/rnn-to-moe.html#the-kv-cache-saves-the-old-work).) [](#fig-grows) shows it growing.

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

That is 7 MB for 256 tokens and 112 GB for 4 million. (Here 1 MB is 1,024 KiB and 1 GB is 1,024 MB.)

The text itself takes 4 bytes per token, stored as plain numbers. So the notes are about 7,000 times bigger than the text.

**Say it:** for every token it reads, a model keeps a key and a value in each layer. In this one that is 28 KiB per token, thousands of times more than the text.

## One division settles most of it

A post says “7 MB”. You know that a token takes 28 KiB. Divide.

7 MB ÷ 28 KiB = **256 tokens**, exactly. That is less than a page of a book, and the claim was about 4 million.

[](#table-models) does the same for three models, and none of them gets far.

| Model | Cache per token | Tokens in 7 MB |
| --- | --- | --- |
| Qwen2.5-1.5B, the one in the post | 28 KiB | 256 |
| [Qwen2.5-7B-Instruct-1M](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-1M/blob/main/config.json), which we use later | 56 KiB | 128 |
| DeepSeek-V3 | 68.6 KiB | 104 |

*Table: The same division for three models. The size for DeepSeek-V3 is worked out in [the post on RNNs and transformers](/posts/2026/rnn-to-moe.html#what-the-cache-costs). {#table-models}*

So the cache has one place for every 16,384 tokens of the text. Perhaps you can choose the right 256. Or you can pack many tokens into one place. We tried both.

**Say it:** divide the size of the memory by the bytes per token. That is how many tokens it holds, whatever the headline says.

## A full cache has to forget <span id="what-changes-when-the-size-is-fixed"></span>

What happens when token 257 comes in? Something has to go. That is called **eviction**. Our caches read 256 tokens at a time, and we call that a **round**. In the middle of one there are 512 tokens, 14 MB for a moment. Then half of them go, as in [](#fig-slots), and the cache is back at 7 MB.

<figure class="figure" id="fig-slots" data-draw="cache/slots">
<figcaption>One round of a cache with 256 places. Each cell stands for 16 tokens. Which half stays depends on the cache, and this pattern is an example.</figcaption>
</figure>

Here is its whole life, with plain numbers in the place of tokens:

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

The cache never grows, and the millionth token takes as long as the first. But what goes is gone. You can turn back a page in a book. The model has no book, only these 256 places.

So reading 4 million tokens in 7 MB is real, and it is not even new. A method called [StreamingLLM](https://arxiv.org/abs/2309.17453) read that many in 2023 with a cache of fixed size. Its authors [wrote under their code](https://github.com/mit-han-lab/streaming-llm#faq): “we neither expand the LLMs’ context window nor enhance their long-term memory”. Reading a text and remembering it are two different things.

**Say it:** a cache of fixed size can read for ever, because it forgets at the same speed as it reads.

## Which 256 should stay? <span id="six-ways-to-fill-256-slots"></span>

If only 256 can stay, everything depends on which ones. We built six caches. They cover the main published ideas and the guesses people made under the post. [](#fig-six) shows what each of them keeps.

<figure class="figure" id="fig-six" data-draw="cache/six">
<figcaption>Each cell is a token in reading order, simplified to 42 tokens with room for 12.</figcaption>
</figure>

### Keep the newest, and one strange thing breaks <span id="ordinary-reading-hides-the-forgetting"></span>

The simplest rule is to keep the last 256 tokens. We call this cache **Recent**. It should at least write well, because the next word depends mostly on the last few.

It doesn’t. We let it read 16 books and looked at the chance it gave to each token that really came next. Measured against the full cache, that chance was about 8 times smaller on average. Then we kept the first 4 tokens of the text and the last 252. Now it was only about 1.2 times smaller. Why do those 4 matter so much?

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
<p>The error is in <strong>nats</strong> per token. One nat more means that the token that came next had been given a chance 2.7 times smaller. So 2.09 is about 8 times smaller, and 0.18 is 1.2 times. The full cache scored 2.61 on the books. The last column is a passage that the model had already read 4,000 tokens earlier. Anchors no longer had any of it, so its 2.62 is what a new passage looks like. Most attended had kept some.</p>
</details>

### Keep what matters, before anyone asks

Anchors writes well and still loses every fact in the middle. So let half of the places go to the newest tokens and use the other half for something better.

- **Most attended** keeps the tokens that the others have looked at most, all looks added up. This is the idea of [H2O](https://arxiv.org/abs/2306.14048).
- **Sharpest look** keeps the tokens that once got a single strong look, in the style of [ConstantKV](https://huggingface.co/tfwnotops/Ternary-Bonsai-2-27B-ConstantKV).

With 256 places, both have the same hole. Nobody looks at an access code until somebody asks for it. By then it has long been thrown out as unpopular. (ConstantKV itself has 9,216 places and reports finding 40 of 40 hidden keys. Our small version is no test of it.)

**Surprise** doesn’t wait for a look. It keeps the passages that the model found hardest to predict. What you could have guessed, you can guess again. You only need to write down the rest. It has a hole too, and we found it only in a second run.

**Blended** is the other idea, packing many tokens into one place. It turns everything older into 128 averages. But average the codes 482913 and 170356 and you get 326634.5, which opens neither door.

[](#table-caches) has all six.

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

We trained a tiny transformer, two layers and 113,472 weights, to read *Alice’s Adventures in Wonderland* and five short sentences on repeat. Now and then the text says something like “the code for the boathouse is 4 7 2 9”, and later it says it again. To get the second one right, the model has to look back at the first.

Then we gave the trained model a cache with 32 places. This is the part that chooses who has to leave:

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

We put one code at the start of each text, let the model read on, and ask after 8, 16, 24 and more words. [](#fig-toy) shows how often all four digits were right, out of 100 tries.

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
<figcaption>How often the tiny transformer wrote all four digits, out of 100, with 32 places in its cache (the first row has no limit). Each number is an average over 200 texts. The part of the novel was new to it. The hint is explained below. Two more training runs put the wall in the same place.</figcaption>
</figure>

- **Recent and Anchors have a wall, and the wall is the size of the cache.** After 24 more words, everything is right. After 32, nothing is.
- **Most attended is worse.** Half of its places go to words that were popular, and the code was not.
- **Surprise depends on the text.** In the five sentences it still knows the code after 224 words. The novel is full of surprises of its own, and there it does worse than simply keeping the newest.
- **The full cache, Everything, fails too in the end.** We trained on texts of up to 176 words. Past that it gets lost, although every word is still in the cache. After 224 words of the five sentences, Surprise beats it, 100 to 31. The real model does the same.
- **The row with a hint is a cheat.** We told Surprise to hold on to digits. It now knows 95% of the codes after 224 words of the novel. A small cache can do very well if it knows the question before it reads. In [](#fig-try) that is the button “The digits”.

**Say it:** a cache of 32 places sees at most about 32 words back. It sees further only for what its rule happens to hold on to.

## After 4 million tokens of Wikipedia, 0 of 24 <span id="after-4-million-tokens-only-easy-text-scores"></span><span id="reading-holds-up-remembering-doesnt"></span>

A toy only shows how something works. Here is the real test, with Qwen2.5-1.5B and six caches of 7 MB.

Each cache read eight texts of 4,194,304 tokens. Four were Wikipedia articles. The other four were what many tests of long memory use as filler, five short sentences on repeat: “The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.” In the first 9,000 tokens of every text we hid six facts, such as “The access code for Project Falcon is 482913.” That makes 24 for each kind of text. We asked for them at the end, together with two easier questions, as in [](#fig-test).

<figure class="figure" id="fig-test" data-draw="cache/test">
<figcaption>The test. Only the old facts need a long memory. The text is not to scale: its first 9,000 tokens are about 0.2% of it.</figcaption>
</figure>

[](#table-end) has the scores. An answer counts only if all six digits are right.

<figure class="figure tabular" id="table-end">
<table>
<thead><tr><th>Cache</th><th>Old facts, Wikipedia</th><th>Old facts, five sentences</th><th>A fact given with the question</th><th>General knowledge</th></tr></thead>
<tbody>
<tr><td>Recent</td><td>0 of 24</td><td>0 of 24</td><td>6 of 8</td><td>15 of 32</td></tr>
<tr><td>Anchors</td><td>0 of 24</td><td>0 of 24</td><td>8 of 8</td><td>32 of 32</td></tr>
<tr><td>Most&nbsp;attended</td><td>0 of 24</td><td>0 of 24</td><td>8 of 8</td><td>32 of 32</td></tr>
<tr><td>Sharpest&nbsp;look</td><td>0 of 24</td><td>0 of 24</td><td>8 of 8</td><td>32 of 32</td></tr>
<tr><td><b>Surprise</b></td><td>0 of 24</td><td><b>22 of 24</b></td><td>8 of 8</td><td>32 of 32</td></tr>
<tr><td>Blended</td><td>0 of 24</td><td>0 of 24</td><td>8 of 8</td><td>32 of 32</td></tr>
</tbody>
</table>
<figcaption>After 4,194,304 tokens. We also asked at five earlier points, from 65,536 tokens on, and the old facts scored the same at each. General knowledge is four questions, asked in eight texts.</figcaption>
</figure>

Anchors, Most attended, Sharpest look and Blended had lost every old fact, and still got the two easier questions right. One fact stood in the question itself. The capital of France was learned in training, so it is in the weights and not in the cache. A model with no long memory at all can sound completely fine, and pass a test that asks the wrong questions.

Would a bigger cache help? Only in step with its size. We spread 32 codes through 16,384 tokens of Wikipedia. At 224 MB, enough for half of that, Anchors still held 74 of the 128 codes we asked for, and knew 63. <span id="you-recall-what-you-keep-and-no-more"></span>

<details class="numbers">
<summary>Show the numbers for every size</summary>
<table>
<thead><tr><th>Cache size</th><th>Share of text</th><th>Still in Anchors</th><th>Anchors knew</th><th>Recent half of the other three</th><th>Most attended knew</th><th>Sharpest look knew</th><th>Surprise knew</th></tr></thead>
<tbody>
<tr><td>7&nbsp;MB</td><td>1.6%</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td></tr>
<tr><td>14&nbsp;MB</td><td>3.1%</td><td>0</td><td>0</td><td>0</td><td>1</td><td>0</td><td>0</td></tr>
<tr><td>28&nbsp;MB</td><td>6.2%</td><td>4</td><td>4</td><td>0</td><td>1</td><td>0</td><td>0</td></tr>
<tr><td>56&nbsp;MB</td><td>12%</td><td>17</td><td>15</td><td>4</td><td>4</td><td>4</td><td>4</td></tr>
<tr><td>112&nbsp;MB</td><td>25%</td><td>35</td><td>31</td><td>17</td><td>18</td><td>16</td><td>16</td></tr>
<tr><td>224&nbsp;MB</td><td>50%</td><td>74</td><td>63</td><td>35</td><td>40</td><td>36</td><td>32</td></tr>
<tr><td>448&nbsp;MB, all</td><td>100%</td><td>128</td><td>115</td><td></td><td></td><td></td><td></td></tr>
</tbody>
</table>
<p>All out of 128. What is still in a cache is worked out from the places where the test puts the codes. None of them stood in the last 512 tokens, so Anchors had to get zero at 7 and 14 MB.</p>
</details>

**Say it:** after 4 million tokens of Wikipedia most of the small caches still sounded fine, and none of them knew a single code.

## One spot fooled us three times <span id="it-sees-about-as-far-back-as-256-tokens"></span><span id="a-small-cache-sees-about-256-tokens-back"></span><span id="five-of-the-six-forget-within-500-tokens"></span><span id="192-tokens-was-the-lucky-case"></span>

How far back does a small cache see? We hid one code in each of 64 Wikipedia texts, let the model read on, and asked. The answer looked very clean. Up to 192 tokens back, every 7 MB cache knew at least 63 of the 64 codes. From 512 on, all of them knew 0. So the first version of this post said: gone within 500 tokens, in all six.

That was wrong, and nothing in the numbers warned us. In all 64 texts, the code ended on the last token of a round. It is like judging a bus that runs once an hour, and always coming to the stop at five to nine. After 64 mornings you would swear that nobody ever waits longer than five minutes.

So we planned a second run. Where it repeated the first one, it got the same numbers. Then it hid the same codes at 16 other spots, spread evenly over a round. [](#fig-spot) shows one spot at a time, and below it the average of those 16. Move the code, and see which rows change.

<figure class="figure" id="fig-spot" data-demo="cache:spot">
<div class="lead"><p><span class="small">Where the code ends</span><span class="sentence">On the last token of a round, as in our first test.</span></p>
<p class="stat"><b>14 of 40</b><span>numbers more than 20 points off the average</span></p></div>
<div class="round"><i style="--from:241;--to:256"></i></div>
<p class="ends"><span>token 1</span><span>one round</span><span>token 256</span></p>
<p class="chart-title">Codes recalled at this spot, in %</p>
<div class="strips here" style="--n:8;--name:10.5rem">
<div class="head"><p>Tokens back</p><div class="cells"><i>32</i><i>64</i><i>128</i><i>192</i><i>256</i><i>384</i><i>512</i><i>1,024</i></div></div>
<div><p>Recent</p><div class="cells" role="img" aria-label="Recent: 98 at 32, 98 at 64, 98 at 128, 98 at 192, 0 at 256, 0 at 384, 0 at 512, 0 at 1024"><i class="off" style="--v:0.98">98</i><i class="off" style="--v:0.98">98</i><i class="off" style="--v:0.98">98</i><i class="off" style="--v:0.98">98</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Anchors</p><div class="cells" role="img" aria-label="Anchors: 100 at 32, 100 at 64, 100 at 128, 100 at 192, 0 at 256, 0 at 384, 0 at 512, 0 at 1024"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i class="off" style="--v:0">0</i><i class="off" style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Most attended, Blended</p><div class="cells" role="img" aria-label="Most attended, Blended: 100 at 32, 100 at 64, 100 at 128, 100 at 192, 0 at 256, 0 at 384, 0 at 512, 0 at 1024"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i class="off" style="--v:1">100</i><i class="off" style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Sharpest look</p><div class="cells" role="img" aria-label="Sharpest look: 100 at 32, 100 at 64, 100 at 128, 100 at 192, 0 at 256, 0 at 384, 0 at 512, 0 at 1024"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i class="off" style="--v:1">100</i><i class="off" style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Surprise</p><div class="cells" role="img" aria-label="Surprise: 100 at 32, 100 at 64, 100 at 128, 100 at 192, 3 at 256, 3 at 384, 0 at 512, 0 at 1024"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:1">100</i><i class="off" style="--v:0.03">3</i><i class="off" style="--v:0.03">3</i><i class="off" style="--v:0">0</i><i class="off" style="--v:0">0</i></div></div>
</div>
<p class="chart-title">Averaged over the 16 new spots</p>
<div class="strips average" style="--n:8;--name:10.5rem">
<div class="head"><p>Tokens back</p><div class="cells"><i>32</i><i>64</i><i>128</i><i>192</i><i>256</i><i>384</i><i>512</i><i>1,024</i></div></div>
<div><p>Recent</p><div class="cells" role="img" aria-label="Recent: 21 at 32, 15 at 64, 9 at 128, 8 at 192, 3 at 256, 1 at 384, 0 at 512, 0 at 1024"><i style="--v:0.21">21</i><i style="--v:0.15">15</i><i style="--v:0.09">9</i><i style="--v:0.08">8</i><i style="--v:0.03">3</i><i style="--v:0.01">1</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Anchors</p><div class="cells" role="img" aria-label="Anchors: 99 at 32, 99 at 64, 99 at 128, 99 at 192, 92 at 256, 43 at 384, 0 at 512, 0 at 1024"><i style="--v:0.99">99</i><i style="--v:0.99">99</i><i style="--v:0.99">99</i><i style="--v:0.99">99</i><i style="--v:0.92">92</i><i style="--v:0.43">43</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Most attended, Blended</p><div class="cells" role="img" aria-label="Most attended, Blended: 100 at 32, 100 at 64, 94 at 128, 69 at 192, 44 at 256, 0 at 384, 0 at 512, 0 at 1024"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:0.94">94</i><i style="--v:0.69">69</i><i style="--v:0.44">44</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Sharpest look</p><div class="cells" role="img" aria-label="Sharpest look: 100 at 32, 100 at 64, 95 at 128, 70 at 192, 45 at 256, 0 at 384, 0 at 512, 0 at 1024"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:0.95">95</i><i style="--v:0.7">70</i><i style="--v:0.45">45</i><i style="--v:0">0</i><i style="--v:0">0</i><i style="--v:0">0</i></div></div>
<div><p>Surprise</p><div class="cells" role="img" aria-label="Surprise: 100 at 32, 100 at 64, 99 at 128, 87 at 192, 72 at 256, 42 at 384, 37 at 512, 25 at 1024"><i style="--v:1">100</i><i style="--v:1">100</i><i style="--v:0.99">99</i><i style="--v:0.87">87</i><i style="--v:0.72">72</i><i style="--v:0.42">42</i><i style="--v:0.37">37</i><i style="--v:0.25">25</i></div></div>
</div>
<p class="key"><span><i class="off"></i>more than 20 points off the average</span><span><i class="hid"></i>the hidden code</span></p>
<figcaption>The same 64 codes in Wikipedia text, hidden at each of 17 spots. So a number at one spot stands for 64 questions, and an average for 1,024. The full cache got 100% everywhere.</figcaption>
</figure>

What the first spot got wrong:

- **Too kind at 192 tokens back.** Four of the caches keep only the newest 124 tokens, and still they got 64 of 64. They drop tokens only at the end of a round, and at our spot the next round was never over yet. At the other spots they knew 69 to 87%.
- **Far too kind to Recent.** At our spot it knew 63 of 64 codes from 32 tokens back, and at the others 21%, although nearly all were still in its cache. We think this is why: at our spot, the model read the code while the first tokens of the text were still there. One round later they are gone, and it can’t read well any more. Of the codes that stood completely in the cache, Recent knew 8% and Anchors 99%.
- **Far too harsh on Surprise.** At our spot it knew 0 of 64 after 512 tokens, and at the others 37%. From there it fades: 25% after 1,024 tokens, 14% after 2,048, 6% after 4,096, 2% after 8,192, and under 1% from 16,384 on.

<details class="numbers">
<summary>Show the numbers of the second run</summary>
<p>Codes known, of 1,024 at each distance (64 texts at 16 spots). For the whole cache it was 1,024 everywhere.</p>
<table>
<thead><tr><th>Tokens back</th><th>32</th><th>64</th><th>128</th><th>192</th><th>256</th><th>320</th><th>384</th><th>448</th><th>512</th><th>1,024</th></tr></thead>
<tbody>
<tr><td>Recent</td><td>210</td><td>152</td><td>97</td><td>78</td><td>30</td><td>15</td><td>8</td><td>8</td><td>0</td><td>0</td></tr>
<tr><td>Anchors</td><td>1,017</td><td>1,013</td><td>1,010</td><td>1,009</td><td>945</td><td>694</td><td>441</td><td>189</td><td>0</td><td>0</td></tr>
<tr><td>Most attended</td><td>1,024</td><td>1,024</td><td>960</td><td>704</td><td>448</td><td>192</td><td>0</td><td>0</td><td>0</td><td>0</td></tr>
<tr><td>Sharpest look</td><td>1,024</td><td>1,024</td><td>972</td><td>716</td><td>461</td><td>204</td><td>1</td><td>1</td><td>1</td><td>0</td></tr>
<tr><td>Surprise</td><td>1,024</td><td>1,024</td><td>1,018</td><td>886</td><td>735</td><td>580</td><td>429</td><td>399</td><td>374</td><td>256</td></tr>
<tr><td>Blended</td><td>1,024</td><td>1,024</td><td>960</td><td>704</td><td>448</td><td>192</td><td>0</td><td>0</td><td>0</td><td>0</td></tr>
</tbody>
</table>
<p>For the caches that don’t save old codes, you can count this without a GPU: at how many of the spots is the whole code still among the newest tokens? For Most attended, Blended, Sharpest look and Anchors, the count is right within 2 points at every distance. For Recent it is only an upper limit.</p>
<p>Surprise further back: 146 after 2,048 tokens, 65 after 4,096, 16 after 8,192, 3 after 16,384 and 7 after 32,768. At the first spot it was 0 of 64 at each of these. With six codes in a text, it knew 0 of 48 after 32,768. And in the first run, with up to 128 codes in 8,192 tokens, the six small caches together knew 5 of the 9,024 that were more than 500 tokens back, and the full cache 1,405 of 1,504. Of all codes that had left its newest part, up to 512 tokens back, it knew 42%, and none of the other caches more than 0.1%.</p>
</details>

**Say it:** 64 tries at one spot tell you about the spot. Move the thing you test, and try again.

### What surprises a model isn’t what matters to you

Why was that spot so bad for Surprise? Its rule gives each token a score: the average surprise of the 13 tokens around it, itself in the middle. Surprise is measured in **nats**. A sure thing has 0, and one chance in ten has 2.3. A digit is one of ten, and we measured 2.4 to 2.8. An ordinary token of Wikipedia had about 2.2. **So to the model, the digits of a code look like any other text.** The surprise is all around them: 10.3 for “Project”, 11.2 for “Falcon”, and 9.1 right after the code, where the article suddenly goes on.

A friend may tell you about a phone call in the same way. “Someone rang about a Project Falcon and gave me an access code!” And what was the code? “Oh, some number.”

So a digit stays only if its neighbours lift it. [](#fig-digits) has the sum. Look at the last digit, and then put the code at the end of a round.

<figure class="figure" id="fig-digits" data-demo="cache:digits">
<div class="lead"><p><span class="small around">Around the last digit: 13 tokens</span><span class="sentence">45.3 ÷ 13 = 3.5</span></p>
<p class="stat"><b class="kept-now">50%</b><span class="kept-note">of the last digits still there after 512 tokens</span></p>
<p class="stat"><b class="known">38%</b><span class="known-note">of the codes known: 342 of 896</span></p></div>
<table class="shocks">
<thead><tr><th scope="col">Token</th><th scope="col">Surprise, in nats</th><th scope="col">Average</th><th scope="col">Still there</th></tr></thead>
<tbody>
<tr><th scope="row">The</th><td class="shock" style="--v:11.9"><i></i><span>11.9</span></td><td></td><td class="stay" style="--v:1">100%</td></tr>
<tr><th scope="row">access</th><td class="shock" style="--v:14.5"><i></i><span>14.5</span></td><td></td><td class="stay" style="--v:1">100%</td></tr>
<tr><th scope="row">code</th><td class="shock" style="--v:6.3"><i></i><span>6.3</span></td><td></td><td class="stay" style="--v:1">100%</td></tr>
<tr><th scope="row">for</th><td class="shock" style="--v:1.6"><i></i><span>1.6</span></td><td></td><td class="stay" style="--v:1">100%</td></tr>
<tr><th scope="row">Project</th><td class="shock" style="--v:10.3"><i></i><span>10.3</span></td><td></td><td class="stay" style="--v:1">100%</td></tr>
<tr><th scope="row">Falcon</th><td class="shock" style="--v:11.2"><i></i><span>11.2</span></td><td></td><td class="stay" style="--v:1">100%</td></tr>
<tr><th scope="row">is</th><td class="shock" style="--v:1.8"><i></i><span>1.8</span></td><td></td><td class="stay" style="--v:1">100%</td></tr>
<tr class="near"><th scope="row">(space)</th><td class="shock" style="--v:1.9"><i></i><span>1.9</span></td><td></td><td class="stay" style="--v:1">100%</td></tr>
<tr class="digit near"><th scope="row">4</th><td class="shock" style="--v:2.4"><i></i><span>2.4</span></td><td>4.0</td><td class="stay" style="--v:0.81">81%</td></tr>
<tr class="digit near"><th scope="row">8</th><td class="shock" style="--v:2.6"><i></i><span>2.6</span></td><td>4.2</td><td class="stay" style="--v:0.91">91%</td></tr>
<tr class="digit near"><th scope="row">2</th><td class="shock" style="--v:2.6"><i></i><span>2.6</span></td><td>4.5</td><td class="stay" style="--v:0.96">96%</td></tr>
<tr class="digit near"><th scope="row">9</th><td class="shock" style="--v:2.6"><i></i><span>2.6</span></td><td>4.0</td><td class="stay" style="--v:0.78">78%</td></tr>
<tr class="digit near"><th scope="row">1</th><td class="shock" style="--v:2.7"><i></i><span>2.7</span></td><td>3.4</td><td class="stay" style="--v:0.45">45%</td></tr>
<tr class="digit near chosen"><th scope="row">3</th><td class="shock" style="--v:2.8"><i></i><span>2.8</span></td><td>3.5</td><td class="stay" style="--v:0.5">50%</td></tr>
<tr class="near"><th scope="row">.</th><td class="shock" style="--v:2.6"><i></i><span>2.6</span></td><td></td><td class="stay" style="--v:0.54">54%</td></tr>
<tr class="near after"><th scope="row">the article</th><td class="shock" style="--v:9.1"><i></i><span>9.1</span></td><td></td><td></td></tr>
<tr class="near after"><th scope="row">goes on</th><td class="shock" style="--v:5.3"><i></i><span>5.3</span></td><td></td><td></td></tr>
<tr class="near after"><th scope="row">…</th><td class="shock" style="--v:4.1"><i></i><span>4.1</span></td><td></td><td></td></tr>
<tr class="near after"><th scope="row">…</th><td class="shock" style="--v:3.5"><i></i><span>3.5</span></td><td></td><td></td></tr>
<tr class="near after"><th scope="row">…</th><td class="shock" style="--v:3.1"><i></i><span>3.1</span></td><td></td><td></td></tr>
<tr class="after"><th scope="row">…</th><td class="shock" style="--v:2.8"><i></i><span>2.8</span></td><td></td><td></td></tr>
</tbody>
</table>
<figcaption>Averaged over 64 texts, each with its own digits, and over 14 spots well inside a round. “Average” is the score that decides who stays. The third button is the test described below.</figcaption>
</figure>

In the middle of a round, the article behind the code lifts the last digit’s average to 3.5. At the end of a round, the cache has to choose before it has read on. The average is 2.5, and the digit goes. The cache mostly still holds “The access code for Project Falcon is 482…”, and the end is missing.

We tested this reason, too. When the same rule couldn’t see what comes after the code, Surprise knew 6 of 1,024 codes after 512 tokens, in place of 374. The other direction did less than we had expected. A rule that also looked across the end of a round brought our first spot only from 0 to 11 of 64. So the neighbours are a part of the reason, and we can’t say that they are all of it.

**Say it:** what surprises a model isn’t what matters to you. The cache kept the story around the code and lost the code.

## Why an easy text flatters <span id="easy-filler-flatters-a-small-cache"></span>

And yet Surprise knew 22 of 24 codes in the five sentences, after 4 million tokens. After a few rounds of “the grass is green”, a model can say them by heart. Nothing in them is a surprise any more, so even a digit stands out. In Wikipedia, every name, date and place wants the same room, as in [](#fig-needle).

<figure class="figure" id="fig-needle" data-draw="cache/needle">
<figcaption>Why the same fact stays in one text and goes in the other. The taller a bar, the harder that token was to predict. The bars of the fact are measured (in Wikipedia), the others are made up to show the idea.</figcaption>
</figure>

So a nearly perfect score after 4 million tokens is possible with 7 MB, if the text is this easy and the rule fits it. We can’t tell whether the test in the post worked like this. It doesn’t say what the text was.

Does an easy text also help the ordinary cache, which keeps everything? The second run asked that, in [](#table-easy).

| Cache, 1.5B model | What it read | 32,768 tokens | 65,536 | 131,072 |
| --- | --- | --- | --- | --- |
| Whole cache | One code in Wikipedia | 16&nbsp;of&nbsp;16 | 16&nbsp;of&nbsp;16 | 0&nbsp;of&nbsp;16 |
| Whole cache | One code in five sentences | 16&nbsp;of&nbsp;16 | 16&nbsp;of&nbsp;16 | 14&nbsp;of&nbsp;16 |
| Whole cache | Six codes in Wikipedia | 36&nbsp;of&nbsp;48 | 27&nbsp;of&nbsp;48 | 0&nbsp;of&nbsp;48 |
| Whole cache | Six codes in five sentences | 45&nbsp;of&nbsp;48 | 39&nbsp;of&nbsp;48 | 5&nbsp;of&nbsp;48 |
| Surprise, 7&nbsp;MB | Six codes in Wikipedia | 0&nbsp;of&nbsp;48 | 0&nbsp;of&nbsp;48 | 0&nbsp;of&nbsp;48 |
| Surprise, 7&nbsp;MB | Six codes in five sentences | 44&nbsp;of&nbsp;48 | 44&nbsp;of&nbsp;48 | 44&nbsp;of&nbsp;48 |

*Table: Codes recalled after so many tokens. Both kinds of text had the same codes at the same places. {#table-easy}*

It does. After 131,072 tokens of Wikipedia, the model had lost even the only code in the text. In the five sentences it still found that one 14 times out of 16, at four times the length it is made for. With six codes the help was smaller.

At the end of the five sentences, the whole cache took 3.5 GB and knew 5 of 48 codes. The 7 MB one knew 44. A small cache never gets long, so the model never gets lost in it. More memory can recall less.

### One odd sentence stays, look-alikes don’t <span id="one-update-breaks-it"></span><span id="a-stronger-model-on-harder-questions"></span><span id="one-cache-kept-some-reworded-facts"></span>

In Wikipedia we gave Surprise its best chance and hid one very odd sentence: “Update: the signal light at Gate Falcon is now red.” Then we asked for the colour, one of eight. It was right 32 times out of 32 after 8,192 tokens, 28 times after 32,768, and 7 times after 524,288, where guessing gets 4.

With two such sentences in a text it was right only half of the time. Was there no room for both, or did the model mix them up? For the second run we also wrote sentences about other things, such as a boat or a cake, asked the whole cache too, and looked into the small one ([](#table-odd)).

| Odd sentences in one text | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| All worded alike: Surprise was right | 61&nbsp;of&nbsp;64 | 67&nbsp;of&nbsp;128 | 86&nbsp;of&nbsp;256 | 118&nbsp;of&nbsp;512 |
| Still in its cache | 60 | 60 | 62 | 63 |
| All worded differently: Surprise was right | 62&nbsp;of&nbsp;64 | 116&nbsp;of&nbsp;128 | 207&nbsp;of&nbsp;256 | 307&nbsp;of&nbsp;512 |
| Still in its cache | 61 | 113 | 183 | 242 |
| Whole cache, alike | 64&nbsp;of&nbsp;64 | 118&nbsp;of&nbsp;128 | 201&nbsp;of&nbsp;256 | 400&nbsp;of&nbsp;512 |
| Whole cache, different | 64&nbsp;of&nbsp;64 | 128&nbsp;of&nbsp;128 | 256&nbsp;of&nbsp;256 | 509&nbsp;of&nbsp;512 |

*Table: The colours, after 8,192 tokens of Wikipedia, in the 1.5B model. Guessing gets one in eight. With the whole cache, the model mixed up some look-alikes too. {#table-odd}*

Of the look-alikes, about one per text stays, however many there were. By the second one, such a sentence is no surprise any more. They were lost and not mixed up: when a sentence was still in the cache, the model was right 237 of 245 times, and else 95 of 715, which is guessing. And it doesn’t say that it is guessing. In texts with several lights it was wrong 625 times, and 596 of those answers were the colour of another light.

The same thing breaks the cache when a fact changes. The text says that the light at Gate Falcon is red, and 400 tokens later that it is now blue. The second sentence is nearly the first one again, as in [](#fig-update).

<figure class="figure" id="fig-update" data-draw="cache/update">
<figcaption>What happens in the Surprise cache when a fact changes, judging by the look-alikes above. The sentences are shortened: the hidden ones read “Update: the signal light at Gate Falcon is now red.”</figcaption>
</figure>

We tested this with a bigger model of the same family, with 7 billion weights (**7B**). Its 256 places take 14 MB. When the colour never changed, Surprise was right 64 times out of 64. When it changed once, it was right **0 times out of 64**. Guessing would get about 8, and the full cache got 56. Zero is worse than forgetting: this cache seems to give the old colour every time.

<details class="numbers">
<summary>Show the numbers for all caches</summary>
<table>
<thead><tr><th>Cache, 7B model</th><th>Colour never changed</th><th>Changed once</th><th>Changed 3 times</th><th>Changed 7 times</th></tr></thead>
<tbody>
<tr><td>Full cache</td><td>64 of 64</td><td>56 of 64</td><td>25 of 64</td><td>14 of 64</td></tr>
<tr><td>Surprise</td><td>64 of 64</td><td>0 of 64</td><td>3 of 64</td><td>5 of 64</td></tr>
<tr><td>Blended</td><td>8 of 64</td><td>12 of 64</td><td>8 of 64</td><td>11 of 64</td></tr>
<tr><td>Most attended</td><td>9 of 64</td><td>11 of 64</td><td>14 of 64</td><td>7 of 64</td></tr>
<tr><td>Anchors</td><td>13 of 64</td><td>9 of 64</td><td>8 of 64</td><td>9 of 64</td></tr>
<tr><td>Recent</td><td>11 of 64</td><td>9 of 64</td><td>12 of 64</td><td>12 of 64</td></tr>
<tr><td>Sharpest look</td><td>9 of 64</td><td>11 of 64</td><td>9 of 64</td><td>10 of 64</td></tr>
</tbody>
</table>
<p>The last mention of the colour was 2,048 tokens before the question.</p>
</details>

**Say it:** in a dull text, one odd sentence is easy to keep. Real text is full of them, and the second of a kind isn’t odd any more.

## What does remember, and what it costs

Two things did recall old codes from Wikipedia. Both keep everything somewhere.

### Keep the whole cache <span id="real-long-context-costs-real-memory"></span>

The first is to pay for it. We took a 7B model that was built for texts of up to a million tokens and let it keep every key and value. [](#table-long) has the result, next to what it costs.

| Tokens read | 7B, whole cache | Its size | 7B, only 256 tokens | 1.5B, whole cache |
| --- | --- | --- | --- | --- |
| 32,768 | 24&nbsp;of&nbsp;24 | 1.75&nbsp;GB | 0&nbsp;of&nbsp;24 | 17&nbsp;of&nbsp;24 |
| 65,536 | 24&nbsp;of&nbsp;24 | 3.5&nbsp;GB | 0&nbsp;of&nbsp;24 | 7&nbsp;of&nbsp;24 |
| 131,072 | 24&nbsp;of&nbsp;24 | 7&nbsp;GB | 0&nbsp;of&nbsp;24 | 0&nbsp;of&nbsp;24 |
| 262,144 | 23&nbsp;of&nbsp;24 | 14&nbsp;GB | 0&nbsp;of&nbsp;24 | 0&nbsp;of&nbsp;24 |

*Table: 24 codes hidden in the first 9,000 tokens of one Wikipedia text. The 7B is Qwen2.5-7B-Instruct-1M, and its 256 tokens are kept as in Anchors. Over eight such texts, the 1.5B model found 133, 56 and 0 of 192 at the first three lengths. {#table-long}*

The last column shows that keeping everything is not always enough. [The page of the 1.5B model](https://huggingface.co/Qwen/Qwen2.5-1.5B) gives it a **context length** of 32,768 tokens, the longest text it is made for. Near that length it begins to lose codes, and 24 in a text sooner than one.

The post on X gives this small model 100% at 1 to 4 million tokens even with its whole cache. We wouldn’t expect that on a text like ours. An easy one helps, but we can’t say how far beyond 131,072 tokens.

### Holding is not finding

So does the big model find everything in its whole cache? Codes, yes, when the question uses the words of the text. We made it harder. The text says “Maria lives in Paris” early on, among five other people, and we ask “Who lives in France?” ([](#table-reworded)).

| Right answers, of 192 | after 4,096 tokens | after 16,384 | after 65,536 |
| --- | --- | --- | --- |
| Whole cache | 125 (65%) | 78 (41%) | 51 (27%) |
| Surprise, 14&nbsp;MB | 92 (48%) | 68 (35%) | 48 (25%) |
| Anchors, 14&nbsp;MB | 36 (19%) | 37 (19%) | 36 (19%) |
| **Facts still held by Surprise** | **98** | **60** | **30** |
| Of these, Surprise got | 77 | 54 | 29 |
| Of these, the whole cache got | 64 | 24 | 9 |

*Table: Reworded questions, 7B model, 32 texts of Wikipedia with six facts each. Guessing gets 17%. The last three rows are a look that we took after the run and hadn’t planned. {#table-reworded}*

Surprise fades, but after 65,536 tokens it was still a little better than guessing. We hadn’t expected that, and even less what the whole cache did. It holds every fact, and still it falls from 65% to 27%. So a low score there says little about the small cache.

The last two rows show what goes wrong. After 65,536 tokens, 30 facts were still in the Surprise cache, and the model got 29 of them right. The same model, with the same 30 facts in a whole cache of 3.5 GB, got 9. They were there, and it didn’t find them. A note on an empty desk is easy to spot, and the same note in a room full of paper isn’t.

What isn’t kept is lost, though. Of the 162 facts that had left the small cache, the model got 19, no better than guessing.

**Say it:** holding isn’t finding. The less a model has to look through, the more it finds, as long as the right piece is in there.

### Or keep the text and search it <span id="keep-the-text-outside-the-model-and-it-works"></span>

A small cache is easy to look through, but it has to choose before the question. What if we could choose after it?

We can, if we keep the text. 4 million tokens of text are only 16 MB, 7,000 times less than the notes. When a question comes, find the few pieces that seem to fit, and let the model read only those. This is called **retrieval**.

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

Our real test worked the same way, as in [](#fig-lookup). The 1.5B model read the three best pieces and nothing else, so its cache never held more than 256 tokens. Out of 4 million tokens of Wikipedia it recalled **251 of 256 codes**. The questions used the same words as the text.

<figure class="figure" id="fig-lookup" data-draw="cache/lookup">
<figcaption>The text stays outside the model, and only three pieces of it go in. Neighbouring pieces overlap by 16 tokens.</figcaption>
</figure>

A search also has gaps of its own. We hid one more sentence in the whale book, “Maria works in town as a dentist.” Then we asked two questions:

```text
Where does Maria work? True
Who can help me with a toothache? False
```

The second question shares no useful word with the sentence. In the real test we searched for such reworded questions by meaning, with a small **embedding model** (it turns a text into numbers, so that similar meanings get similar numbers). It found the right passage 0 times out of 48. Facts that change are hard too. When a colour was given four times, the search found the latest one 49 times out of 64, and the model got only 15 right.

<details class="numbers">
<summary>Show the numbers</summary>
<table>
<thead><tr><th>Kind of question, 4 million tokens</th><th>Right passage found</th><th>Answered correctly</th><th>Guessing</th></tr></thead>
<tbody>
<tr><td>Exact six-digit fact</td><td>256 of 256</td><td>251 of 256</td><td>near 0</td></tr>
<tr><td>Colour of a light, given four times</td><td>49 of 64</td><td>15 of 64</td><td>8 of 64, or about 22 among the colours it was shown</td></tr>
<tr><td>Reworded: who to see about a toothache</td><td>0 of 48</td><td>8 of 48</td><td>8 of 48</td></tr>
</tbody>
</table>
<p>The numbers of the embedding model took another 64 MB. With the changed colour, the 7B model with its whole cache got 25 of 64 in the test above, so this isn’t only about search.</p>
</details>

None of this makes a fixed cache useless. <span id="what-a-fixed-cache-is-good-for"></span><span id="what-it-is-good-for"></span><span id="what-a-small-cache-is-good-for"></span>It is the right tool when only the recent part matters: live captions, or a log that you watch for the latest event.

**Say it:** store the text, wait for the question, and only then choose what the model reads.

## How to read a memory claim <span id="the-posted-table-gives-away-more-than-it-says"></span>

[](#table-check) has the questions to ask when the next post like this one comes along.

<figure class="figure tabular" id="table-check">
<table class="full">
<thead><tr><th>Ask</th><th>Because</th><th>In this case</th></tr></thead>
<tbody>
<tr><td><b>How many bytes per token?</b></td><td>The size divided by that is the number of tokens it holds</td><td>7 MB ÷ 28 KiB = 256 tokens</td></tr>
<tr><td><b>What was the text?</b></td><td>In a dull text, a hidden fact is easy to keep</td><td>The post doesn’t say</td></tr>
<tr><td><b>Where did the fact stand?</b></td><td>The length of the text is not the distance to the fact, and one spot tells you about that spot</td><td>55,000 to 1.78 million tokens back, not 4 million. Our own first test had one spot, and it fooled us</td></tr>
<tr><td><b>Could it answer without the text?</b></td><td>Recent text and general knowledge need no long memory</td><td>Four of our caches had lost every old fact and got 100% on those</td></tr>
<tr><td><b>How many questions?</b></td><td>With a few, luck can do it</td><td>Four at each length</td></tr>
<tr><td><b>What is stored elsewhere?</b></td><td>Text on a disk is memory too</td><td>For a version with 100 million tokens, the author spoke of <a href="https://x.com/tactical_nook/status/2135329831118049358">“a hybrid approach”</a></td></tr>
<tr><td><b>What can the model do with a full cache?</b></td><td>A model has a length it was made for</td><td>32,768 tokens. After 131,072 tokens of Wikipedia ours found no code, not even the only one in a text</td></tr>
</tbody>
</table>
<figcaption>Seven questions for any claim about a model’s memory. The distances and the number of questions come from <a href="https://x.com/tactical_nook/status/2135266533425250439">a later screenshot</a> by the author.</figcaption>
</figure>

The fifth question deserves a sum. Each 100% in the post on X is four right answers out of four. How good does a cache have to be for that? Multiply its chance by itself, four times:

```python
print(f'right 40% of the time: 4 of 4 in {0.40**4:.1%} of tries')
print(f'right 6% of the time: 0 of 64 in {0.94**64:.1%} of tries')
```

```text
right 40% of the time: 4 of 4 in 2.6% of tries
right 6% of the time: 0 of 64 in 1.9% of tries
```

A cache that is right only 40% of the time still gets a perfect score about once in 40 tries. So “four out of four” means “probably better than 40%”, and no more. The same sum applies to us: 0 of 64 means “at most about 6%”. And yet it was 37% at the other spots. The sum was right, but it spoke only for the spot where we had asked. More questions guard against luck, and not against a bad spot.

[](#table-claims) goes back to the claims one by one. The author’s [summary](https://x.com/tactical_nook/status/2135321703844598246) names three kinds of recall. We don’t know the method, so this tests the claim and not their code.

<figure class="figure tabular" id="table-claims">
<table class="verdicts">
<thead><tr><th>Claim</th><th>What we found</th><th>Verdict</th></tr></thead>
<tbody>
<tr><th scope="row">Reads 4M tokens in a flat 7 MB</th><td data-label="Result">All six caches were back at 7.00 MB after every round. On books, five predicted the next word a little worse than a full cache, and the one that drops the first tokens fell apart</td><td data-label="Verdict"><span class="yes">Holds</span></td></tr>
<tr><th scope="row">Recalls exact facts</th><td data-label="Result">After 4 million tokens of Wikipedia, 0 of 24 for every cache. On five sentences on repeat, 22 of 24 for one and 0 for the other five</td><td data-label="Verdict"><span class="part">Only on easy text</span></td></tr>
<tr><th scope="row">Recalls reworded facts</th><td data-label="Result">With 14 MB in a 7B model, 48% after 4,096 tokens and 25% after 65,536, where guessing gets 17%. The whole cache got 65% and 27%</td><td data-label="Verdict"><span class="part">Some, and they fade</span></td></tr>
<tr><th scope="row">Keeps running totals</th><td data-label="Result">We didn’t test this</td><td data-label="Verdict"><span class="part">Not tested</span></td></tr>
</tbody>
</table>
<figcaption>What the post on X claims for a 7 MB cache, and how our six did.</figcaption>
</figure>

**Say it:** ask how many bytes per token, what text, where the fact stood, how many questions, and what is stored elsewhere.

## Explain it to someone

Try each of these out loud before you open it.

<details class="qa"><summary>How can you tell in ten seconds that 7 MB can’t hold 4 million tokens?</summary><p>For every token it reads, the model keeps a key and a value in each layer. In this model that is 28 KiB. 7 MB divided by 28 KiB is 256 tokens. The rest of the 4 million is gone, or blended into averages.</p></details>
<details class="qa"><summary>It read 4 million tokens and still wrote good answers. Doesn’t that prove it remembers?</summary><p>No. Good writing needs the last few sentences and what the model learned in training. Four of our six caches had lost every old code, in both texts, and still answered every question about general knowledge. You only see the loss when you ask for something old.</p></details>
<details class="qa"><summary>Why does it fall apart when you drop the first few tokens?</summary><p>Attention gives out shares that add up to 1. When nothing is of use, models put their spare attention on the first tokens. Take those away and the spare share lands on words that should have been ignored. With the first four tokens, a cache knew 99% of the codes that it still held. Without them, 8%.</p></details>
<details class="qa"><summary>One cache kept what was surprising. Isn’t that exactly the right thing to keep?</summary><p>It sounds like it. But a digit is one of ten, and to the model that is no more surprising than any other piece of Wikipedia. The strange words around the code were the surprise. In a dull text the whole sentence stands out, and there the same cache knew 22 of 24 codes after 4 million tokens.</p></details>
<details class="qa"><summary>Your first test was wrong. Why should I believe the second?</summary><p>It repeated the first one and got the same numbers, so nothing else had changed. Then it moved the codes to 16 spots, and we had written down before what each result would mean. It still has one kind of code, one kind of text and one model. We would move those next.</p></details>
<details class="qa"><summary>Why not simply use a model with a longer context?</summary><p>You can, if you pay. The 7B model remembered 23 of 24 codes in a text of 262,144 tokens, and its cache was 14 GB by then. But it found them because we asked in the words of the text. With reworded questions it fell from 65% to 27% by 65,536 tokens, with everything still in its cache.</p></details>
<details class="qa"><summary>Can’t you just compress the cache?</summary><p>Yes, and people do. Numbers with 4 bits in place of 16 make it four times smaller, so 7 MB would hold 1,024 tokens. To hold 4 million, each token would have to fit in less than 2 bytes. Today each one takes 28,672.</p></details>
<details class="qa"><summary>Isn’t searching the stored text cheating?</summary><p>No, it is the sensible way to do it. It is only cheating if you don’t mention it. The memory is then the stored text and its index, 16 MB and more in our case, and the cache is just the desk where three pieces of it get read.</p></details>
<details class="qa"><summary>You got 0 and the author got 100%. Who is wrong?</summary><p>Perhaps nobody. We don’t know their method, their text or what counted as an answer. A very easy text could explain a high score, as it did for one of ours, and four questions per length is too few to tell. With the code, anyone could check.</p></details>
<details class="qa"><summary>So is it impossible?</summary><p>We haven’t shown that. A model can guess much of a text, and only the rest would have to be stored. For our 1.5B model on books, that rest is about half a byte per token, or 2 MB for 4 million tokens. That would fit. But nobody has shown us a cache packed so tightly in which a model can still look things up.</p></details>

## What we can’t say yet <span id="what-this-does-not-show"></span>

- **That it can’t be done.** We built six caches. A better one that we didn’t think of could exist.
- **That it is exactly zero.** The 24 codes at 4 million tokens stood in only four texts, and two of these share most of their words. A bigger test, with many codes in a text, says “almost never”: 5 of 9,024.
- **Other facts and other models.** What we say about spots, digits and look-alikes comes from the 1.5B model and one or two kinds of sentence. We didn’t test running totals.
- **Longer texts.** For the whole cache we stopped at 131,072 tokens of easy text, where one code per text means only 16 questions. The 7B model read up to 262,144 tokens with codes and 65,536 with reworded facts. It is made for a million.
- **That we planned it all beforehand.** For the first run we only set a pass mark, 90% of the old facts on real text. We changed its first test after the 1.5B model failed it even with a full cache, and added the odd sentence and the 7B model later. The second run was planned in writing before it started, but not the comparison of 29 and 9.
- **Anything large from the toy.** It has 113,472 weights and one kind of fact.

<span id="what-would-change-our-mind"></span>What would change our mind is the code, or a test on real text with old facts, at least 100 questions per length, and all memory counted.

## Run it yourself <span id="the-code"></span>

[A small notebook](/notebooks/7mb-cache-4m-tokens-small.ipynb) has all the code of this post: the sums, the tiny transformer with its caches, the search through *Moby Dick*, the count of spots and the average around a digit. It needs no GPU, and it takes a few minutes on one CPU core. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/7mb-cache-4m-tokens-small.ipynb). Three things to change, and to guess before you run them:

- **Give the caches 48 places in place of 32.** Where will the wall be? With 32, Surprise knew the first of two codes only 65% of the time. Will there now be room for both?
- **Use fewer words of the novel.** In the five sentences, 20 of them after the code made Surprise lose it every time. Would 8 be enough? Would 2?
- **Let the article go on.** At the end of a round, nothing comes after the code. In the sum around the digits, let one token follow, then two, then three. How many does the last digit need to get back to 3.5?

[The big notebook](/notebooks/kv_cache_7mb_test.ipynb) is the one behind the first run. It needs an A100 GPU, and the six runs of 4 million tokens alone take about 85 minutes. It was saved without its output. The second run’s [plans, code and results](https://github.com/arunslb123/arunprakashai/tree/main/experiments/7mb-cache-4m-tokens) are on GitHub. It took two hours on an A100.

<span id="built-on"></span>The ideas for the caches come from [StreamingLLM](https://arxiv.org/abs/2309.17453), [H2O](https://arxiv.org/abs/2306.14048) and [ConstantKV](https://huggingface.co/tfwnotops/Ternary-Bonsai-2-27B-ConstantKV). The models are [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) and [Qwen2.5-7B-Instruct-1M](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-1M). The Wikipedia text is [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext), the 16 books are from [PG-19](https://huggingface.co/datasets/emozilla/pg19-test), and *Alice* and *Moby Dick* come with [NLTK](https://github.com/nltk/nltk_data), from Project Gutenberg.
