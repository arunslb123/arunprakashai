---
title: "Can one Colab GPU run a 743B model, and fine-tune it?"
description: "Yes to both, at 2 bits a weight and 162 GiB of RAM. But with similar solved examples in its prompt, the untrained model got 87%. The trained one got 88%, too close to call."
date: 2026-12-24T05:30:00Z
updated: 2026-12-27
topic: models
cover:
  idea: "The experts wait in RAM"
  motif: slots
  ground: deep
tags: ["GLM-5.4", "mixture of experts", "llama.cpp", "GGUF", "LoRA", "fine-tuning", "Unsloth", "Google Colab", "GPU memory", "quantization", "memory bandwidth", "gradient checkpointing", "sign test", "few-shot prompting", "PyTorch", "text classification", "RoBERTa", "Qwen3", "sentence embeddings", "fair comparisons"]
---

**Yes to both. A model of 743 billion weights, squeezed to about 2 bits each, runs with one graphics card. Most of it stays in ordinary RAM, where the processor works on the few parts each word needs.** We ran such a copy of GLM-5.4 on one Google Colab GPU, a 96 GB server card for paying users, first cut down to 16 GiB of memory and then whole. The model got 20 of 20 easy questions right, but we did not compare it with the full-size one. Then we fine-tuned it on the same machine, which took the whole 96 GB card.

- **On 16 GiB, it is usable for short chats.** It wrote about 7 tokens per second on automatic settings, while a 24-core server processor worked on the part in RAM. (A **token** is a word or a piece of one.) Tuning by hand gave almost 10, but a long prompt then took three times as long to read. Question and answer together were limited to 4,096 tokens, very roughly 3,000 words. We simulated the small card inside a server, so expect less from a desktop with a real one.
- **The catch is ordinary RAM.** About 162 GiB of it has to be free. With only 64 GiB free and Colab’s slow disk, the one answer we timed took about 14 seconds per token.
- **Fine-tuning worked, but looking things up worked about as well.** After 43 minutes of training, one pass over 1,232 solved examples, it sorted customer messages correctly 87% of the time, up from 76%. But before training it had seen no solved example. So we put the 16 most like each new message into the untrained model’s prompt. It got 87%, and the trained one 88% in the same program, too close to tell apart on 308 messages. Looking things up made each answer slower, though: 3.4 seconds instead of 0.8.
- **The job didn’t need a model this big.** A model with 8 billion weights was 7 points behind after the same single pass, and level after three. RoBERTa, with about 6,000 times fewer weights, was level after twelve. GLM-5.4 never got a second pass.

[](#fig-machine) works out the speed of other machines. It starts with ours. Take the free RAM down to 64 GiB and see what each token has to wait for. Then try your own computer.

<figure class="figure" id="fig-machine" data-demo="colab">
<p class="chart-title">Where the 172 GiB of the file go</p>
<div class="file" aria-hidden="true"><i class="gradient" data-is="card-bar" style="width:8.3%"></i><i class="waits" data-is="ram-bar" style="width:91.7%"></i><i class="lost" data-is="disk-bar" hidden></i></div>
<p class="key"><span><i class="gradient"></i>Card <b data-is="card-size">14 GiB</b></span> <span><i class="waits"></i>RAM <b data-is="ram-size">158 GiB</b></span> <span><i class="lost"></i>Disk <b data-is="disk-size">0 GiB</b></span></p>
<p class="aside" data-is="note">Each token calls on an expert 824 times, which means reading 7.2 GB. One more table, 0.7 GB, didn’t fit on the card and is read from RAM too.</p>
<table class="sum"><thead><tr><th>One token reads</th><th>how much</th><th>how fast</th><th>takes</th></tr></thead><tbody><tr><th scope="row">from RAM</th><td data-is="ram-reads">7.9 GB</td><td data-is="ram-speed">154 GB/s</td><td data-is="ram-time">51 ms</td></tr><tr><th scope="row">from disk</th><td data-is="disk-reads">0.0 GB</td><td data-is="disk-speed">0.33 GB/s</td><td data-is="disk-time">0</td></tr></tbody><tfoot><tr><th scope="row">together</th><td></td><td></td><td data-is="time">51 ms</td></tr></tfoot></table>
<div class="lead"><p class="sentence" data-is="most">At most 20 tokens per second</p><p class="stat"><b data-is="answer">6.6 s</b>at the least, for an answer of 128 tokens</p><p class="stat"><b data-is="measured">9.8</b><span data-is="measured-says">measured. Tuned by hand. 7.1 on automatic</span></p></div>
<div class="reach" aria-hidden="true"><i data-is="open" style="width:82.3%"></i><b data-is="dot" style="left:74.8%"></b></div>
<p class="ticks" aria-hidden="true"><span style="left:0">0.01</span><span style="left:25%">0.1</span><span style="left:50%">1</span><span style="left:75%">10</span><span style="left:100%">100</span></p>
<p class="key"><span><i class="open"></i>Possible, in tokens per second</span> <span><i class="shut"></i>Faster than the weights arrive</span> <span><i class="timed"></i>What we measured</span></p>
<p class="runs" data-is="runs"></p>
<figcaption>One division, with the sizes of the file we ran. It gives a ceiling and not a forecast: our own runs reached from about a third to nine tenths of it. The RAM speeds are the most the makers promise. <a href="#speed-is-one-division">Section 5</a> explains the sum.</figcaption>
</figure>

<h2 class="bare">If you have two minutes</h2>

[](#table-short) has the whole story.

| Idea | The question | The answer |
| --- | --- | --- |
| **Weights times bits** | How big is a model? | At 16 bits each, 743 billion weights are 1.5 TB. This copy stores each one in just under 2 bits on average, which makes 185 GB |
| **Rounding to 2 bits** | Doesn’t that ruin it? | It costs something, and we didn’t measure how much. It survives because rounding errors partly cancel, and the touchy parts keep more bits |
| **Mixture of experts** | Does every token need the whole model? | No. In 75 of its 78 layers, a token goes to 8 of 256 small networks, and 28 of those layers run twice. That is 7.2 of the 185 GB |
| **Experts in RAM** | They don’t fit on the card. Now what? | Leave them in RAM and send the token to them. It is thousands of times smaller than they are |
| **One division** | How fast will it be? | Divide the speed of the memory by the 7.2 GB each token has to read. From RAM, we got a third to a half of that |
| **LoRA** | Training 743 billion weights is out of reach. What can we train? | Pairs of thin tables beside some of the big ones, which stay frozen. That is 70 million numbers, about one for every 10,000 in the model |
| **Layers take turns** | Training wants every layer on the card, and they don’t fit | 47 layers wait in RAM and visit the card one after the other |
| **Checking the gradient** | Nothing crashed. Was the training right? | Our first version wasn’t. Part of the signal got lost without a word, and a comparison on a tiny model showed it before the real run |
| **The coin test** | From 76% to 87%: skill or luck? | Training changed 46 answers, 40 of them for the better. Fair coins do that about 3 times in 10 million |
| **The open book** | Did it take training to get there? | Not that we can see. With the 16 most similar solved messages in its prompt, the untrained model got 87%, and the trained one 88%. Random ones didn’t help |
| **The small rivals** | Did it take a model this big? | No. After the same single pass, GLM-5.4 was 7 points ahead of a model with 8 billion weights. But after three passes that one was level with it, and so was RoBERTa (125 million) after twelve. GLM-5.4 never got more than one |

*Table: Eleven ideas, enough to explain the whole experiment. {#table-short}*

## Size is weights times bits <span id="what-was-claimed"></span>

A model is a very long list of numbers, its **weights**. GLM-5.4 has 743 billion of them. Each one takes up some **bits**, and eight bits are a **byte**. So the size of a model is one multiplication.

```python
weights = 743e9
for bits in 16, 8, 4, 1.99:
    size = weights * bits / 8                # 8 bits are one byte
    print(f'{bits:>5} bits each: {size/1e9:5.0f} GB = {size/2**30:5.0f} GiB')
```

```text
   16 bits each:  1486 GB =  1384 GiB
    8 bits each:   743 GB =   692 GiB
    4 bits each:   372 GB =   346 GiB
 1.99 bits each:   185 GB =   172 GiB
```

(A GiB is about 7% bigger than a GB. Files are usually given in GB and memory in GiB.)

At 16 bits, a common way to store weights, that is 1.5 TB. Our graphics card had 96 GB. But [Atomic Chat made a copy](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF) that takes only 185 GB, just under 2 bits for each weight, and [says](https://x.com/atomic_chat_hq/status/2135871422903824740) that a card with 16 GB can run it. (They also changed it to refuse fewer requests, which we did not test.)

**Say it:** the size of a model is its weights times the bits each one gets, divided by eight.

## Two bits say which of four levels

With 2 bits you can write 0, 1, 2 or 3. Hardly any weight is one of those. So take a small group of weights and lay four levels across it, all the same distance apart. For each weight, store only the number of the nearest level. For the whole group, store that distance once. It is called the **step**, and the whole trick is called **quantization**.

```python
def squeeze(w, bits):
    top = 2**bits - 1                        # 2 bits: the codes 0, 1, 2 and 3
    step = 2 * w.abs().max() / top           # one step for the whole group
    code = (w / step + top/2).round().clamp(0, top)      # this is stored
    return code, (code - top/2) * step       # and this comes back
```

[](#fig-round) shows it for eight weights. The biggest is 0.90, so the levels go from −0.9 to 0.9, and the step is 0.6.

```python
w = torch.tensor([0.90, -0.40, 0.15, -0.75, 0.35, 0.05, -0.20, 0.55])
code, back = squeeze(w, 2)
print('codes ', code.int().tolist())
print('back  ', [round(x, 2) for x in back.tolist()])
print('sums  ', round(w.sum().item(), 2), round(back.sum().item(), 2))
```

```text
codes  [3, 1, 2, 0, 2, 2, 1, 2]
back   [0.9, -0.3, 0.3, -0.9, 0.3, 0.3, -0.3, 0.3]
sums   0.65 0.6
```

<figure class="figure" id="fig-round" data-draw="colab/round">
<figcaption>The eight weights of the code above. Four different ones become 0.3.</figcaption>
</figure>

Only 0.90 is still where it was. But a model never uses a weight alone. It adds up long rows of them, and since the errors point both ways, many of them cancel. This group added up to 0.65 before, and to 0.60 after.

Is that good enough for a whole model? We have no full-size GLM-5.4 to compare with, so we built a toy that we can break. It gets a number such as `1980` and writes it in French, letter by letter: *mille neuf cent quatre vingt*. It is a small [transformer](/posts/2026/rnn-to-moe.html#the-transformer-drops-the-note-taker) with 174,976 weights. Three quarters of them sit in small networks called experts, which are the next idea. On 500 numbers it has never seen, it gets 99% right. [](#fig-rounding) shows what is left after rounding its weights, 32 at a time.

<figure class="figure" id="fig-rounding" data-glm="rounding">
<p class="chart-title">Numbers the toy still reads right, in %</p>
<div class="strips" style="--n:4;--name:10.5rem">
<div class="head"><p>What is rounded, and how</p><div class="cells"><i>8 bits</i><i>4 bits</i><i>3 bits</i><i>2 bits</i></div></div>
<div><p>Experts, plain</p><div class="cells" role="img" aria-label="Experts, plain. 8 bits: 99%, 4 bits: 99%, 3 bits: 99%, 2 bits: 91%"><i style="--v:0.988">99</i><i style="--v:0.987">99</i><i style="--v:0.987">99</i><i style="--v:0.913">91</i></div></div>
<div><p>Experts, careful</p><div class="cells" role="img" aria-label="Experts, careful. 8 bits: 99%, 4 bits: 99%, 3 bits: 99%, 2 bits: 96%"><i style="--v:0.988">99</i><i style="--v:0.988">99</i><i style="--v:0.986">99</i><i style="--v:0.960">96</i></div></div>
<div class=gap><p>Everything, plain</p><div class="cells" role="img" aria-label="Everything, plain. 8 bits: 99%, 4 bits: 98%, 3 bits: 91%, 2 bits: 12%"><i style="--v:0.988">99</i><i style="--v:0.985">98</i><i style="--v:0.908">91</i><i style="--v:0.123">12</i></div></div>
<div><p>Everything, careful</p><div class="cells" role="img" aria-label="Everything, careful. 8 bits: 99%, 4 bits: 98%, 3 bits: 94%, 2 bits: 38%"><i style="--v:0.988">99</i><i style="--v:0.984">98</i><i style="--v:0.941">94</i><i style="--v:0.375">38</i></div></div>
</div>
<figcaption>500 numbers that were kept out of training, the average of three toys with different random starts. Before rounding they get 99%. “Everything” means all tables except the two that turn letters and places into numbers.</figcaption>
</figure>

Three things to take away:

- **Few bits are fine for a long time, and then suddenly not.** With 3 bits for the experts, almost nothing is lost.
- **It matters how you round.** The plain way lets the biggest weight of a group set the step. The careful way also tries smaller steps and keeps the best one. With 2 bits for the experts, that brings back more than half of the lost answers.
- **Some parts are touchier than others.** The rest of the toy is only a quarter of its weights. Round that to 2 bits as well, and the toy falls apart.

The real file is careful in the same way. Its experts get 1.85 bits per weight and all the rest about 7.5. Fewer than 2 bits is possible because its [main code for the experts](https://github.com/ggml-org/llama.cpp/pull/6302) stores 8 weights at once, as one number that points into a list of 2,048 patterns.

A toy this small can’t tell us how much GLM-5.4 lost. It shows why a model can survive at all.

**Say it:** two bits say which of four levels a weight is nearest to, and a whole group shares the distance between the levels.

## A token uses 8 of 256 experts <span id="why-a-16-gb-card-can-be-enough"></span>

Suppose GLM-5.4 were an ordinary model, in which every weight works on every token. For each token, all 185 GB would have to be read. From the disk of our Colab machine, that would take nine minutes for one token, and even from RAM more than a second.

But GLM-5.4 is a **mixture of experts** ([built from scratch here](/posts/2026/rnn-to-moe.html#many-experts-few-at-work)). It is a stack of 78 **layers**. In 75 of them, most of the work is split between 256 small networks, the **experts**, and a **router** picks 8 of them for each token. Only the other parts work on every token. The biggest is **attention**, which relates a token to the ones before it.

The experts are 97% of the weights and 91% of the file. So the file can be cut in two, as in [](#fig-split): a thin part that every token uses, and a thick part that it hardly touches.

<figure class="figure" id="fig-split" data-draw="colab/split">
<figcaption>The cut goes through the layers, not between them. Heights are to scale. This exact split was too big for our 16 GiB: the two setups that ran kept 13.0 and 14.3 GiB on the card. The first three layers have no experts, and the RAM also holds the table of input tokens, 0.9 GiB. The amber picks are only an example.</figcaption>
</figure>

How little? Count it:

- 75 × 256 = 19,200 experts take 156.5 GiB, so one expert is about 8.3 MiB, or 8.75 MB.
- A token uses 8 of them in each of 75 layers. GLM-5.4 [runs 28 of those layers twice](/posts/2026/glm-5-4-loop.html) for every token, so we count them twice: (75 + 28) × 8 = 824.
- 824 × 8.75 MB = 7.2 GB.

A token leaves the other 150 GiB or so alone. But the next token may want any of them, so all of them have to be somewhere near.

**Say it:** a mixture of experts is stored whole, but each token reads only a small part of it.

## Send the token to the experts <span id="what-one-token-needs"></span>

The thin part, 14.9 GiB, nearly fills a 16 GiB card. The experts have to stay in RAM. How do they and the token get together?

The first idea is to copy the 8 experts to the card each time. Everything between RAM and card goes through one connector, called PCIe. Ours carries [63 GB per second](https://en.wikipedia.org/wiki/PCI_Express) at the very most, so 7.2 GB would take 0.11 seconds. That caps us at 9 tokens per second, while the RAM itself could deliver enough for 21.

The second idea is to go the other way. A token inside the model is only 6,144 numbers. The 8 experts it needs in one layer take 67 MiB, thousands of times as much. So let the experts stay where they are and send the token to them, as in [](#fig-token). The processor runs the 8 experts beside the RAM, and only their answers come back up.

<figure class="figure" id="fig-token" data-draw="colab/token">
<figcaption>One token’s way through one of the 75 layers with experts. The shared expert is a small network that every token uses, so it stays on the card. Its answer and the 8 others are added up there, and the token moves on to the next layer.</figcaption>
</figure>

It is like a library with a small reading room and a huge basement. For one question nobody carries eight heavy boxes upstairs. You send down a slip with the question, a clerk looks into the eight boxes, and the answers come back up on another slip.

Here it is for one token in one layer of our toy. The shelf stands for the RAM, and it counts what is read.

```python
class Shelf:                                 # the experts wait here, in "RAM"
    def __init__(self, moe): self.moe, self.read = moe, 0
    def use(self, j, x):                     # the work is done at the shelf
        up, down = self.moe.up[j], self.moe.down[j]
        self.read += up.numel() + down.numel()
        return F.gelu(x @ up) @ down

def one_token(x, router, shelf, k=2):        # this part is on the "card"
    share, picks = router(x).softmax(-1).topk(k)
    return sum(p * shelf.use(j, x) for p, j in zip(share, picks.tolist()))
```

```text
same answer as the model: True
on the shelf 65,536 numbers, read 8,192, sent there 64
```

[llama.cpp](https://github.com/ggml-org/llama.cpp), the free program we ran the big model with, does the same thing with real memory.

Carrying the boxes up is the better deal when a crowd is waiting for them. A long prompt is such a crowd: its tokens are all there at once and can share one trip. So from [32 tokens at a time](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide), llama.cpp copies experts to the card by itself.

**Say it:** for one token, send the token to the weights. For a crowd of tokens, bring the weights to them.

## Speed is one division

A chip can calculate [much faster than its memory can deliver](/posts/2026/rnn-to-moe.html#fetching-is-slower-than-computing). So to guess how fast a model writes, ask how long the weights for one token take to arrive.

```python
def at_most(GB_per_second, reads=824, bytes_each=8_749_056):
    GB = reads * bytes_each / 1e9            # what one token has to read
    return GB_per_second / GB                # tokens a second, at best

for name, speed in {'server RAM': 153.5, 'desktop RAM': 89.6,
                    'fast SSD': 7.45, 'Colab disk': 0.334}.items():
    rate = at_most(speed)
    print(f'{name:11}{rate:6.2f} tokens/s{1/rate:7.2f} s')
```

```text
server RAM  21.29 tokens/s   0.05 s
desktop RAM 12.43 tokens/s   0.08 s
fast SSD     1.03 tokens/s   0.97 s
Colab disk   0.05 tokens/s  21.58 s
```

The last two lines assume that no expert is in RAM yet. The speeds are the most that the makers promise, except for Colab’s disk, which we timed.

<details class="numbers">
<summary>Where the other three speeds come from</summary>

Google’s server has [two processor chips for eight cards](https://cloud.google.com/blog/products/compute/introducing-g4-vm-with-nvidia-rtx-pro-6000), and we rented one card with a quarter of a chip. AMD promises [614 GB per second](https://www.amd.com/en/products/processors/server/epyc/9005-series/amd-epyc-9655.html) at most for a whole chip of this kind, so our share is about 154.

The desktop figure is [the most an Intel Core i9 can take](https://www.intel.com/content/www/us/en/products/sku/236773/specifications.html), and the SSD is [a fast one from Samsung](https://news.samsung.com/global/samsung-electronics-unveils-high-performance-990-pro-ssd-optimized-for-gaming-and-creative-applications).

</details>

This works for any mixture of experts. You need the number of weights it uses for each token, which its makers usually publish.

<details class="numbers">
<summary>Try it on another model</summary>

DeepSeek-V3 has [671 billion weights and uses 37 billion](https://arxiv.org/abs/2412.19437) for each token. At 2 bits, that is 168 GB to store and about 9 GB to read. So the desktop above could write at most 10 tokens per second, if it had that much RAM.

</details>

The sum also tells you what to buy. A faster graphics card hardly helps while the experts wait in RAM. Faster RAM helps as long as the processor keeps up. A card with more memory helps too, because every expert on the card is one less to fetch.

**Say it:** divide what the memory delivers in a second by what one token has to read. You won’t get more than that.

## What we measured <span id="how-fast-it-runs"></span>

We used Colab’s G4 machine: an RTX PRO 6000 card with 96 GB, 24 cores of a server processor and 176 GiB of RAM. We had no 16 GB card, so a small program filled the big one until only 16 GiB was free. The model was set to think only briefly. [](#fig-speed) has the speeds.

<figure class="figure" id="fig-speed" data-glm="speed">
<p class="chart-title">On a card cut down to 16 GiB: about 7 tokens a second on automatic, almost 10 by hand</p>
<p class="key"><span>Tokens written per second.</span> <span><i class="gradient"></i>The two setups for a 16 GiB card</span> <span><i class="others"></i>Other runs</span> <span><i class="open ink"></i>Each answer</span></p>
<ul class="bars">
<li><p>Whole 96 GB card <span class="small">busiest experts copied to the card</span></p><p class="value">22.5</p><div class="track"><i style="width:93.71%"></i><b style="left:86.33%"></b><b style="left:93.71%"></b><b style="left:95.12%"></b></div></li>
<li><p>Whole 96 GB card <span class="small">experts of layers 26 to 60 on the card</span></p><p class="value">17.2</p><div class="track"><i style="width:71.58%"></i><b style="left:71.58%"></b><b style="left:71.25%"></b><b style="left:72.67%"></b></div></li>
<li class="hot"><p>16 GiB, tuned by hand <span class="small">experts in RAM, 24 processor threads</span></p><p class="value">9.8</p><div class="track"><i class="gradient" style="width:40.67%"></i><b style="left:40.21%"></b><b style="left:40.67%"></b><b style="left:40.88%"></b></div></li>
<li class="hot"><p>16 GiB, automatic fit <span class="small">experts copied into RAM first</span></p><p class="value">7.1</p><div class="track"><i class="gradient" style="width:29.67%"></i><b style="left:25.63%"></b><b style="left:32.96%"></b><b style="left:29.67%"></b></div></li>
<li><p>16 GiB, tuned by hand <span class="small">experts in RAM, 8 processor threads</span></p><p class="value">4.1</p><div class="track"><i style="width:16.96%"></i><b style="left:16.96%"></b><b style="left:15.5%"></b><b style="left:19.04%"></b></div></li>
<li><p>16 GiB, only 64 GiB of RAM <span class="small">the rest read from Colab disk. One answer, about 14 seconds for each token</span></p><p class="value">0.07</p><div class="track"><i style="width:0.29%"></i></div></li>
</ul>
<figcaption>Colab, 24 December 2026. The experts ran on 24 cores of a server processor. A bar shows the middle one of three answers to the same question. Most answers were 128 tokens long, and the one from disk 32. The whole-card runs had an 8,192-token context and the others 4,096. The disk run used the hand-tuned settings without <code>-lm none</code>.</figcaption>
</figure>

[](#table-check) puts the sum beside the stopwatch.

| Setup | The sum says at most | We measured |
| --- | --- | --- |
| 16 GiB card tuned by hand, experts and one more table in RAM | 20 | 9.8 |
| 16 GiB card on automatic, experts and 20 whole layers in RAM | 17 | 7.1 |
| Whole card, with the experts of 35 layers on it | 55 | 17.2 |
| 16 GiB card, 64 GiB of RAM, the rest on disk | 0.08 | 0.07 |

*Table: Tokens per second, worked out and measured. {#table-check}*

The last row first. With 64 GiB free, about 40% of the experts fit in RAM. So 4.3 of the 7.2 GB come from the slow disk. That takes 13 seconds. We measured 14, a match that may be partly luck, because the disk’s speed varied. Before the first word, we waited over 6 minutes.

On 16 GiB with enough RAM, we got half of what the sum allows, or a little less. Two things are missing from the sum.

- **The processor has to calculate as well.** With 8 threads instead of 24, and the same RAM, the speed fell from 9.8 to 4.1. So faster RAM alone may not be enough.
- **Some work has nothing to do with RAM.** The card runs attention, and every layer has a trip down and up. That counts most with the whole card in use, when less is left to read from RAM.

<details class="numbers">
<summary>How much time goes to the rest? Two runs are enough to work it out</summary>

By hand on 16 GiB, a token took 102 ms with 824 experts read from RAM. With the experts of layers 26 to 60 on the card, it took 58 ms with 320. So 504 experts fewer saved 44 ms, or 0.087 ms each. Then 824 of them take 72 ms, and about 30 ms are left for everything else.

This is rough. The two runs also differed in a few settings, and the experts on the card take a little time too.

</details>

[](#table-setups) also has the time to read a long prompt, and the RAM each setup needs.

| Setup | Tokens written per second | Seconds to read 1,589 tokens | RAM it needs, in GiB |
| --- | --- | --- | --- |
| 16 GiB, automatic fit | 7.1 | 20 | 162 |
| 16 GiB, tuned by hand | 9.8 | 62 | 161 |
| Whole card, busiest experts copied to it | 20 to 23 | 7 | 162 |
| Whole card, experts of layers 26 to 60 on it | 17.2 | 11 | 85 |

*Table: The four setups worth choosing from, all with the experts copied into RAM first. {#table-setups}*

Tuning by hand made answers about 40% faster, but reading a long prompt took three times as long. The likely reason is that this setup never copies experts to the card, and for a long prompt copying is the better deal. We would start with the automatic setup, because it also adapts to your card.

## The last gigabyte is the hard one <span id="fitting-it-into-16-gb"></span>

Besides 14.9 GiB of weights, two more things have to be on the card. One is the **context**, which is what the model keeps of the text so far (its [KV cache](/posts/2026/rnn-to-moe.html#the-kv-cache-saves-the-old-work)). It takes 0.4 GiB for 4,096 tokens and 2.9 GiB for 32,768. The other is working memory for llama.cpp itself.

Left alone, llama.cpp fits the model to the card. It cut the context from about a million tokens to 4,096. It sent all experts to RAM, and 20 of the 79 layers too. (The 79 include the **output layer**, a table that turns the result into the next token.) To get more onto the card, we had to give up something at each step, as [](#fig-memory) shows.

<figure class="figure" id="fig-memory" data-glm="memory">
<p class="chart-title">By hand, only one setup stayed under 16 GiB</p>
<p class="key"><span><i class="gradient"></i>Weights</span> <span><i class="room"></i>Context and working memory</span> <span><i class="extra"></i>What llama.cpp’s estimate missed</span> <span><i class="dash"></i>16 GiB</span></p>
<ul class="bars">
<li class="hot"><p>Automatic fit <span class="small">20 of 79 layers stay on the processor</span></p><p class="value">15.5 GiB <span class="small">fits</span></p><div class="track"><i class="gradient" style="width:72.20%"></i><i class="room" style="left:72.20%;width:7.46%"></i><i class="extra" style="left:79.65%;width:6.35%"></i><s style="left:88.89%"></s></div></li>
<li><p>By hand: every layer on the card <span class="small">only the experts in RAM</span></p><p class="value">17.2 GiB <span class="small">too big</span></p><div class="track"><i class="gradient" style="width:82.75%"></i><i class="room" style="left:82.75%;width:8.01%"></i><i class="extra" style="left:90.76%;width:4.54%"></i><s style="left:88.89%"></s></div></li>
<li><p>Then smaller batches <span class="small">and experts never copied to the card</span></p><p class="value">15.4 GiB estimated <span class="small">ran out of memory</span></p><div class="track"><i class="gradient" style="width:82.75%"></i><i class="room" style="left:82.75%;width:2.54%"></i><s style="left:88.89%"></s></div></li>
<li class="hot"><p>Then the output layer on the processor <span class="small">the setup we call tuned by hand</span></p><p class="value">15.8 GiB <span class="small">fits, barely</span></p><div class="track"><i class="gradient" style="width:79.37%"></i><i class="room" style="left:79.37%;width:2.54%"></i><i class="extra" style="left:81.91%;width:5.66%"></i><s style="left:88.89%"></s></div></li>
<li><p>The same with a 32K context <span class="small">eight times as much text at once</span></p><p class="value">17.3 GiB estimated <span class="small">too big, not tried</span></p><div class="track"><i class="gradient" style="width:79.37%"></i><i class="room" style="left:79.37%;width:16.93%"></i><s style="left:88.89%"></s></div></li>
</ul>
<details class="numbers"><summary>Show the numbers in MiB</summary>
<table><thead><tr><th>Setup</th><th>Weights</th><th>Context and working memory</th><th>Estimate</th><th>Most it used</th></tr></thead>
<tbody><tr><th scope="row">Automatic fit</th><td>13,307</td><td>1,375</td><td>14,682</td><td>15,853</td></tr><tr><th scope="row">Every layer on the card</th><td>15,253</td><td>1,476</td><td>16,729</td><td>17,565</td></tr><tr><th scope="row">Then smaller batches</th><td>15,253</td><td>469</td><td>15,722</td><td>–</td></tr><tr><th scope="row">Then the output layer on the processor</th><td>14,629</td><td>469</td><td>15,098</td><td>16,141</td></tr><tr><th scope="row">The same with a 32K context</th><td>14,629</td><td>3,121</td><td>17,750</td><td>–</td></tr></tbody></table>
</details>
<figcaption>GPU memory in each setup. Every setup but the last has a 4,096-token context. The second one was measured on the whole 96 GB card. Colab, 24 December 2026.</figcaption>
</figure>

The third setup looked fine on paper and crashed. llama.cpp really uses about 1 GiB more than its own estimate. Moving the output layer to the processor freed just enough, with 0.2 GiB to spare.

**Say it:** plan for the weights, the text, the working memory, and one more gigabyte that no estimate mentions.

<details class="numbers">
<summary>Build llama.cpp and download the model</summary>

When we ran this, no llama.cpp release supported GLM-5.4. We built it from [a pull request](https://github.com/ggml-org/llama.cpp/pull/35707) that was still open. The commands pin one exact version, so that you get the same program:

```bash
mkdir -p /content/llama.cpp && cd /content/llama.cpp && git init -q
git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp \
  24cc58d7fc4d439bc5a736f8c1813ef7aefece57
git checkout -q FETCH_HEAD
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j 40 --target llama-server llama-fit-params

pip install -q -U huggingface_hub hf_xet
export HF_XET_HIGH_PERFORMANCE=1
hf download AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF \
  --revision d58ff8c1ef297a4dc7328c0249effa51aa1068a2 \
  --include '*.gguf' --local-dir /content/glm54
```

The build took about 3 minutes and the download about 9. After that, every start took 9 to 11 minutes, because the whole file has to come off Colab’s disk.

</details>

<details class="numbers">
<summary>Turn a big card into one with 16 GiB</summary>

This fills the card until only 16 GiB is free. Leave it running in the background.

```python
import subprocess, time, torch

want, keep = 16384, []          # MiB to leave free

def free():
    return int(subprocess.run(
        "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits",
        shell=True, capture_output=True, text=True).stdout)

torch.zeros(1).cuda()
while free() - want >= 4:
    size = min(free() - want, 4096) * 2**20
    keep.append(torch.empty(size, dtype=torch.uint8, device="cuda"))
time.sleep(10**6)               # hold the memory until we stop it
```

</details>

<details class="numbers">
<summary>The automatic setup: one command, and llama.cpp’s account of what it did</summary>

```bash
/content/llama.cpp/build/bin/llama-server \
  -m /content/glm54/GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf \
  -np 1 -cram 0 -lm none
```

The first two flags limit it to one user and stop it saving old prompts in RAM. To copy the busiest experts to a bigger card, add `--moe-cache-fit -c 8192`.

One flag matters more than the others: `-lm none` copies the experts into RAM for good. Without it, llama.cpp only borrows spare RAM for the file. All 172 GiB pass through that RAM, even the part that ends up on the card, and we had 169 free. So some experts were probably dropped. For the first answer it read 21 GiB from disk and crawled along at 1.3 tokens per second. The next two new questions got 4.8 and 6.0.

![llama.cpp log: context reduced from 1048576 to 4096, expert tensors moved to system memory, 59 of 79 layers put on the GPU](./743b-model-one-colab-gpu/auto-fit-log.png)

At full size it would have asked for 276,284 MiB of GPU memory, and 15,828 MiB was free.

</details>

<details class="numbers">
<summary>The hand-tuned setup: the command, its flags and the crash on the way</summary>

```bash
/content/llama.cpp/build/bin/llama-server \
  -m /content/glm54/GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf \
  -np 1 -cram 0 -fit off -ngl 999 -cmoe -c 4096 -t 24 \
  -ub 128 --no-op-offload -lm none -ot ^output.weight=CPU
```

| Flag | What it does |
| --- | --- |
| `-np 1 -cram 0 -lm none` | The same as before: one user, no saved prompts, and the experts copied into RAM |
| `-fit off` | Turns automatic fitting off |
| `-ngl 999` | Puts every layer on the card |
| `-cmoe` | Keeps the experts in RAM |
| `-c 4096` | Limits the context to 4,096 tokens |
| `-t 24` | Runs the experts on 24 processor threads |
| `-ub 128` | Reads a long prompt in smaller batches, 128 tokens at a time |
| `--no-op-offload` | Stops llama.cpp copying experts to the card to speed up long prompts |
| `-ot ^output.weight=CPU` | Moves the output layer to the processor |

The last three rows are there to save memory on the card.

![Colab output: the first setup fails with out of memory, the next one loads and runs at 9.65, 9.76 and 9.81 tokens per second](./743b-model-one-colab-gpu/out-of-memory-then-fits.png)

</details>

## It still answers easy questions <span id="does-it-still-answer-well-at-2-bits"></span>

We set a pass mark of 17 out of 20 short questions before the run, and the model, thinking only briefly, got all 20 right. It also wrote a short Python function that passed our five tests, and it found the busiest day in a shuffled 60-day visitor log.

How much does 20 out of 20 prove? Ask how often a weaker model would do the same.

```python
for wrong in 0.05, 0.10, 0.20:
    chance = (1 - wrong)**20
    print(f'{wrong:.0%} wrong: perfect score in {chance:.0%}')
```

```text
5% wrong: perfect score in 36%
10% wrong: perfect score in 12%
20% wrong: perfect score in 1%
```

So a model that gets one easy question in ten wrong would still have a perfect score about one time in eight. Our test shows that the model isn’t broken. It doesn’t show how much the squeezing cost.

<details class="numbers">
<summary>The 20 questions</summary>

![Colab output listing 20 short questions, each marked ok, ending in 20/20 correct and code tests pass](./743b-model-one-colab-gpu/20-of-20-questions.png)

This check ran on the whole card. The visitor log was read on 16 GiB, with the automatic setup.

</details>

<details class="numbers">
<summary>What the Atomic Chat post claims, one by one</summary>

| Claim | What we found |
| --- | --- |
| 743B weights in 185 GB | **Holds.** The sizes of the experts alone come to 725 billion weights. With 743 billion in all, each gets just under 2 bits |
| A 16 GB card can run it | **Holds,** on a bigger card that we cut down to 16 GiB, with 24 cores of a server processor beside it |
| The attention weights fit in 16 GB of GPU memory | **Only if you tune it by hand.** With the other parts that belong on the card, they take 14.9 GiB. On automatic settings, about a quarter of the layers stayed off the card |
| The experts can sit in RAM | **Holds,** if about 162 GiB of RAM is free |
| The experts can sit on an SSD | **It runs, but far too slowly on Colab’s disk.** We did not test a fast SSD |
| Refusals drop to almost zero | **Not tested.** Atomic Chat also changed the model to refuse fewer requests |

</details>

## A LoRA is a thin detour <span id="fine-tuning-it-on-the-same-machine"></span>

Now we want the model to learn something. Start with the toy again. In France, 97 is *quatre vingt dix sept*, or four twenty ten seven. In parts of Switzerland it is [*nonante sept*](https://en.wikipedia.org/wiki/Swiss-French), or ninety seven. Our toy has never seen the word *nonante*. It gets the Swiss answer right for 341 of 500 numbers, and those are the ones that sound the same in both countries.

The obvious way is to go on training all of its weights, on 1,000 Swiss examples. That works: 471 of 500. But now it reads only 334 numbers right in French, where it had 495, and the old weights are gone. For GLM-5.4 it would also mean training 743 billion weights, far too many for one card.

A [LoRA](https://arxiv.org/abs/2106.09685) (low-rank adaptation) leaves the model alone. It puts two thin tables beside a big one and trains only those, as in [](#fig-lora).

<figure class="figure" id="fig-lora" data-draw="colab/lora">
<figcaption>What a LoRA adds beside one matrix. The 6,144 numbers on the left go both ways, and the two results are added to give 2,048. The LoRA is drawn too thick: next to 2,048 rows, 16 would be a hairline. Sizes are from GLM-5.4’s settings in <a href="https://github.com/huggingface/transformers/pull/52355">Transformers</a>.</figcaption>
</figure>

The big table in the drawing is one of GLM-5.4’s own. It turns a token’s 6,144 numbers into 2,048, so it holds 2,048 × 6,144 = 12.6 million weights. The detour first squeezes the 6,144 numbers into 16, and then spreads those 16 out to 2,048. That takes 16 × 6,144 + 2,048 × 16 = 131,072 numbers, about 1% as many.

```python
class LoRA(nn.Module):
    def __init__(self, frozen, rank=4):
        super().__init__()
        out, into = frozen.weight.shape
        self.frozen, self.on = frozen, True
        self.A = nn.Parameter(torch.randn(rank, into) / into**0.5)
        self.B = nn.Parameter(torch.zeros(out, rank))   # no effect yet
    def forward(self, x):
        y = self.frozen(x)                              # the old road
        detour = (x @ self.A.T) @ self.B.T              # the thin one
        return y + detour if self.on else y
```

`B` starts at zero, so at first the detour adds nothing and the model is exactly the old one. We put one beside each of the four attention tables in both layers of the toy, with 4 numbers in the narrow middle, and trained on the same 1,000 Swiss examples.

```text
4,096 new numbers beside 174,976 frozen ones
Swiss before: 341 of 500
Swiss after:  473 of 500
French after: 333 of 500
quatre cent septante et un
mille neuf cent huitante
six mille noiseptante sept
switched off, the same answers as before: True
no frozen number moved: True
```

The third number went wrong: *noiseptante* is not a word in either country. But 473 of 500 is about as good as training everything, with 2% as many numbers to train.

A LoRA can forget too. With the detour on, the toy reads only 333 numbers right in French. But not one weight of the old model moved. Switch the detour off, and the French is back, letter for letter. (Two other random starts gave much the same.)

Why is so little enough? Everything the detour does has to pass through those 4 numbers. That is far too little to hold a language. Beside a toy with random weights, the same detour got 0 of 500, and training all the weights for as long got 410. But it is enough to change one habit of a model that already speaks French.

**Say it:** a LoRA freezes the model and trains a thin detour beside it. Switch it off, and the old model is back.

## The layers take turns on the card <span id="what-a-lora-adds"></span>

We did the same beside four attention tables in each of GLM-5.4’s 78 layers. That makes 69.7 million numbers to train, one for every 10,000 or so in the model. We used [Unsloth](https://github.com/unslothai/unsloth), a free training tool, and wrote a small add-on for it, because it did not know GLM-5.4 yet.

In training there is always a crowd: whole messages, eight at a time. So this time the experts come to the card. That means the cut now goes between layers, as in [](#fig-visit). The middle 28 layers stay on the card, because they run twice and the tool that copies layers expects to see each one only once. The other 47 with experts wait in RAM, and each is copied over when it is its turn.

<figure class="figure" id="fig-visit" data-draw="colab/visit">
<figcaption>Where the 78 layers sat on the Colab G4 while we trained, with one column for each layer, as in <a href="#fig-split"></a>. The output layer is always on the card too.</figcaption>
</figure>

The card held 75 GiB after loading and 89 at its peak. The waiting layers take 107 GiB of RAM, and the whole run about 125. Training took 43 minutes, and the whole run 80, with loading and scoring.

**Say it:** to write one word, the token visits the weights. To train, whole layers visit the card.

<details class="numbers">
<summary>Load the model and add the LoRA</summary>

`glm54_unsloth` is our add-on, 196 lines, based on the open pull requests in [Transformers](https://github.com/huggingface/transformers/pull/52355) and [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35707). All of it is in the LoRA notebook linked at the end.

```python
import os
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"     # see the next fold
from unsloth import FastLanguageModel
import torch, glm54_unsloth                    # our add-on

HOST = [i for i in range(3, 78) if not 26 <= i < 54]   # the 47 layers that wait in RAM

model, tok = FastLanguageModel.from_pretrained(
    "/content/glm54",
    gguf_file="GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf",
    gguf_packed=True, dtype=torch.bfloat16, max_seq_length=2048,
    load_in_4bit=False, attn_implementation="sdpa",
    offload_layers=glm54_unsloth.swap_only(HOST))

model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, random_state=0,
    target_modules=["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"],
    use_gradient_checkpointing="unsloth")
```

The trained LoRA also works in llama.cpp, with `--lora`. There it got 271 of the 308 messages of the test below right, and 238 with the LoRA off. Keep thinking off there too, because that is how it was trained.

</details>

<details class="numbers">
<summary>If the GPU sits at 0% and nothing happens</summary>

Our first real run loaded the model for 11 minutes, then did nothing for almost five more, until we stopped it. A trace showed PyTorch’s compiler, stuck in GLM-5.4’s sparse attention, the part that picks which earlier tokens to look back at. Our check on a tiny model had missed this, because all its texts had the same length. With compiling switched off, the run went through:

```python
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"   # set before importing unsloth
```

![Stack trace from the stalled run, ending in GlmLoopIndexer.forward and GlmLoopAttention_forward](./743b-model-one-colab-gpu/stalled-compiler.png)

</details>

## A gradient that went missing <span id="gradients-that-were-quietly-wrong"></span>

Before that run, we found a mistake that gave no error message.

Training measures how wrong the model was. Then it walks backward through the model and works out, for each weight, how much the error would change if that weight moved a little. This is the weight’s **gradient**, and it is all that training goes by. The walk back needs the results of the walk forward, and a big model often has no room to keep them. So training throws them away and works them out again on the way back. This is called **checkpointing**.

Here is a model with one weight, `w = 3`, and an input of 2. The first round gives 3 × 2 = 6. It hands the 6 on, and leaves a copy on the side. The second round takes the 6 and adds ten times the copy: 66. So the answer is 11 × 2 × `w`. If `w` goes up by 1, the answer goes up by 22, and 22 is the right gradient.

```python
from torch.utils.checkpoint import checkpoint
w = torch.tensor(3., requires_grad=True)
x = torch.tensor(2., requires_grad=True)     # the old way needs this here too
notes = {}

def first(x):
    notes['side'] = w * x                    # left on the side for later
    return w * x                             # handed on

def second(h):
    return h + 10 * notes['side']            # reads both

for how in 'keep everything', 'redo, old way', 'redo, new way':
    w.grad = None
    redo = lambda f, *x: checkpoint(f, *x, use_reentrant='old' in how)
    y = redo(second, redo(first, x)) if 'redo' in how else second(first(x))
    y.backward()
    print(f'{how:15}{y.item():4.0f}, gradient{w.grad.item():3.0f}')
```

```text
keep everything  66, gradient 22
redo, old way    66, gradient  2
redo, new way    66, gradient 22
```

The old way says 2. The answer is still 66 and nothing complains, but 20 of the 22 are gone. In the old way, the first walk forward keeps no record of where numbers come from. On the way back each function runs again with a record, but only the number it hands on is tied to it. The copy on the side stays a plain 6 that came from nowhere, so no gradient can travel back through it.

GLM-5.4 has such a side road. When it runs layers 26 to 53 for the second time, it looks things up in the notes on earlier tokens (keys and values) that the first round left behind. [](#fig-gradient) shows the two ways back.

<figure class="figure" id="fig-gradient" data-draw="colab/gradient">
<figcaption>The two rounds through layers 26 to 53. The arrow over the boxes is the link through the first round’s results. The default way loses it on the way back, so the first round gets only part of its gradient.</figcaption>
</figure>

We caught it on a tiny random model of the same shape. There we could keep everything, so we knew the right gradients, and the ones from Unsloth’s default didn’t match. The fix is to ask for the other method. With that, they were within 0.3% of the right ones:

```python
from unsloth.models import vision
vision._NON_REENTRANT_GC_MODEL_TYPES += ("glm_loop",)
```

(We didn’t note how far off the default was. It need not be as far as in our example.)

**Say it:** a shortcut can lose part of a gradient without a word, so check it against the slow way on a tiny model.

## Did it learn, or was it luck? <span id="before-and-after"></span>

The job was to read a customer’s message and pick what they want from a list of 77 names. The messages come from a public dataset, [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets). Before training, the model saw only the names. Then it trained on 1,232 messages with their right answers. Both times we tested it on the same 308 others. Only the exact name counted as right, and the model had to answer without thinking first. To see if training did any harm, we also asked 200 general-knowledge questions from [MMLU](https://huggingface.co/datasets/cais/mmlu).

“Fine-tuning worked” can mean three things that are easy to mix up: training changed something, it took training to get there, or it took a model this big. Each needs its own fair rival. First, the model against itself.

We set the **pass mark** before the run. The score on messages had to rise by at least 5 points, and by more than luck would usually give. General knowledge could fall by no more than 3. [](#fig-score) shows that it passed both.

<figure class="figure" id="fig-score" data-glm="score">
<p class="chart-title">Trained on 1,232 solved messages, GLM-5.4 got 11 points more than with none</p>
<p class="key"><span>Share answered correctly.</span> <span><i class="open"></i>GLM-5.4 before training</span> <span><i class="gradient"></i>After</span> <span><i class="dash"></i>Pass mark or lowest allowed</span></p>
<ul class="dots">
<li class="hot"><p>Customer messages <span class="small">235 of 308 from the names alone, 269 after 1,232 examples. Both without thinking</span></p><p class="says">pass mark 81.3%</p><div class="scale"><s style="left:45.19%"></s><u style="left:25.19%;width:44.16%"></u><i class="from" style="left:25.19%"><em>76.3%</em></i><i style="left:69.35%"><em>87.3%</em></i></div></li>
<li><p>General knowledge <span class="small">170 of 200 before, 180 of 200 after</span></p><p class="says">lowest allowed 82.0%</p><div class="scale"><s style="left:48%"></s><u style="left:60%;width:20%"></u><i class="from" style="left:60%"><em>85.0%</em></i><i style="left:80%"><em>90.0%</em></i></div></li>
</ul>
<p class="axis" aria-hidden="true"><span>70%</span><span>75%</span><span>80%</span><span>85%</span><span>90%</span><span>95%</span></p>
<figcaption>The same questions before and after training, 24 December 2026. The next section gives the untrained model solved messages too.</figcaption>
</figure>

Could eleven points be chance? Most of the 308 messages can’t tell us, because they were right both times or wrong both times. Look only at those that changed, in [](#fig-messages): training fixed 40 and broke 6.

<figure class="figure" id="fig-messages" data-draw="colab/messages">
<figcaption>The 308 test messages, one square each, sorted by what training did to the answer.</figcaption>
</figure>

Now suppose that training did nothing, and answers just wobble. Then each change is a coin toss, as likely to be a fix as a break. How often do 46 coins split 40 to 6, or more unevenly? This is the **sign test** (here the same as the exact McNemar test), and you can count it out.

```python
from math import comb
def luck(fixed, broken):                     # chance of a split this uneven
    n = fixed + broken
    return 2 * sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n

print(f'messages, 40 to 6: {luck(40, 6):.7f}')
print(f'general knowledge, 13 to 3: {luck(13, 3):.2f}')
```

```text
messages, 40 to 6: 0.0000003
general knowledge, 13 to 3: 0.02
```

That is about 3 times in 10 million, so luck is not the explanation. For this training run, the real gain over the names alone is probably between 7 and 15 points (a 95% range).

We can’t explain the rise in general knowledge. We only asked to check for harm, so we don’t count it as a gain.

**Say it:** ignore the answers that stayed the same. Count the ones that changed, and ask how often coins would fall that unevenly.

## An open book scored about the same <span id="open-book"></span>

The race so far wasn’t fair, because before training the model had seen no solved message.

Think of an exam. Training is studying first and then answering from memory. In an **open-book exam** you haven’t studied, but solved cases lie on your desk. So for each question, we put the 16 most similar of the 1,232 solved messages into the untrained model’s prompt. (A simple search found them, by counting words and groups of letters.)

[](#fig-book) shows this later run, planned in writing beforehand. It used llama.cpp, where GLM-5.4 scores up to two points higher than in the training program: 78% from the names alone, and 88% after training.

<figure class="figure" id="fig-book" data-glm="book">
<p class="chart-title">Similar solved messages in the prompt got 87%, training 88%. Too close to call</p>
<p class="key"><span>Share answered correctly.</span> <span><i class="open"></i>Untrained</span> <span><i class="gradient"></i>Trained</span> <span><i class="vote"></i>No model</span> <span><i class="likely"></i>Probable range (95%)</span></p>
<ul class="dots">
<li><p>Names only <span class="small">no solved message</span></p><p class="says">241 of 308</p><div class="scale"><u style="left:27.69%;width:30.62%"></u><i class="from" style="left:44.16%"><em>78.2%</em></i></div></li>
<li><p>16 random solved messages <span class="small">open book, wrong pages</span></p><p class="says">227 of 308</p><div class="scale"><u style="left:11.71%;width:32.63%"></u><i class="from" style="left:29.00%"><em>73.7%</em></i></div></li>
<li class="hot"><p>16 similar solved messages <span class="small">open book, right pages</span></p><p class="says">267 of 308</p><div class="scale"><u style="left:58.13%;width:25.32%"></u><i class="from" style="left:72.29%"><em>86.7%</em></i></div></li>
<li class="hot"><p>Trained on all 1,232 <span class="small">studied first, then a closed book</span></p><p class="says">271 of 308</p><div class="scale"><u style="left:62.93%;width:24.26%"></u><i style="left:76.62%"><em>88.0%</em></i></div></li>
<li><p>The 16 similar ones vote <span class="small">no model at all</span></p><p class="says">233 of 308</p><div class="scale"><u style="left:18.53%;width:31.83%"></u><i class="vote" style="left:35.50%"><em>75.6%</em></i></div></li>
</ul>
<p class="axis" aria-hidden="true"><span>65%</span><span>70%</span><span>75%</span><span>80%</span><span>85%</span><span>90%</span><span>95%</span></p>
<figcaption>GLM-5.4 at 2 bits in llama.cpp, the same 308 messages in every row. Only the exact name counts. With extra words allowed, the random row has 236 and the similar one 271. The scale starts at 65%.</figcaption>
</figure>

The open book helped: 36 messages were right only with it and 10 only without, which coins do about once in 6,000 tries. Against training, 13 were right only with the open book and 17 only after training, and coins often fall like that. So we can’t tell those two apart. Training may be up to 5 points better, or the open book up to 2.

The model did more than copy, because a plain vote of the 16 similar messages gets only 76%. And they have to be similar: 16 random ones didn’t help.

So the gain was real, but we can’t give training the credit. Looking things up got about as far without it. (We didn’t try both together.)

The price differs. Studying took 43 minutes, once. The open book needs all 1,232 solved messages at hand, and for every question a search and a longer prompt. An answer took 3.4 seconds, against 0.8 with the names alone, which is all the trained model gets to read. So we would train when there are many questions, and look things up when the examples keep changing.

**Say it:** before you credit the training, let the untrained model look things up in the same examples.

### Nine right answers, marked wrong <span id="marked-wrong"></span>

The random messages even seemed to do harm, with 227 right against 241 with none. 10 answers got better and 24 got worse.

```python
print(f'exact name only, 10 to 24: {luck(10, 24):.2f}')
print(f'one extra word is fine, 10 to 15: {luck(10, 15):.2f}')
```

```text
exact name only, 10 to 24: 0.02
one extra word is fine, 10 to 15: 0.42
```

Coins do the first about once in 40 tries, so a story comes easily: random examples confuse the model. But each example ended in “Intent:” and a name. In 9 of the 24, the answer was the right name with that word “Intent:” in front. The model had copied the form too. Only the exact name counts, so they were marked wrong. It is like an exam where “Answer: Paris” gets no point, because the key says “Paris”. Forgive that, and 236 are right. The drop that is left could easily be luck.

The coin test says how often luck alone would do this. It can’t say what the difference is made of.

**Say it:** before you explain a drop, read the answers that were marked wrong.

<details class="numbers">
<summary>How sure we are, brief thinking, and the same open book for smaller models</summary>

The open-book run used the same file and the same kind of machine. We did not train again, so the trained score is from 24 December. With the names only, 291 of the 308 answers were the same as then, and 241 were right instead of 238.

In points, the open book was 8 ahead of the names alone (probably between 4 and 13), 11 ahead of the vote (6 to 16) and 13 ahead of the random messages (8 to 18). The right name was among the 16 similar ones for 299 of the 308 messages.

We also let the untrained model think briefly, with no examples. It got 243, against 241 without thinking, and that can be luck. It thought at all on only 125 of the 308 messages.

The 8B model of the next section got 237 with the same 16 messages in its prompt, 10 points behind GLM-5.4 (probably between 5 and 14). The vote got 233, but on a longer test the model was 9 points ahead of it. The 4B model got 262, too close to GLM-5.4 to call. It was ahead of the 8B model on the longer test too, but our plan had asked only about the 8B one.

</details>

## A tie that told the wrong story <span id="small-rival"></span>

The third question is whether it took a model this big. We gave the same 1,232 examples to [RoBERTa](https://github.com/facebookresearch/fairseq/tree/main/examples/roberta), a language model from 2019 with 125 million weights. It got 269 of 308 in the middle one of three runs, as many as GLM-5.4. (Three later runs averaged 273.)

An earlier version of this post concluded that size adds nothing. That doesn’t follow. RoBERTa had gone over the examples twelve times and trained all its layers. GLM-5.4 had gone over them once, with thin detours. A beginner with twelve lessons can match an expert with one.

So in a later run, we gave two other rivals the same lesson. Qwen3 with 8 and with 4 billion weights, two smaller chat models, got the same prompt, the same examples and the same kind of LoRA as GLM-5.4, for one pass. [](#fig-passes) also shows them after three.

<figure class="figure" id="fig-passes" data-draw="colab/passes">
<figcaption>Up and down, the models had the same lesson. Sideways, it gets longer. The small models’ dots after one pass are the average of three training runs, and all others are one run. The dashed line marks GLM-5.4 after its one pass. The scale starts at 55%.</figcaption>
</figure>

- **After the same lesson, the big model was ahead,** by 7 points, and probably by between 3 and 11. (We trained GLM-5.4 only once, so its own luck is not in that range.) It had also started higher. With the same open book it was 10 points ahead of the 8B model, but we can’t tell it from the 4B one. We don’t know why the smaller one did better.
- **A longer lesson closed the gap.** After three passes, both small models were level with GLM-5.4 after one. Whether three would lift GLM-5.4 above them, we don’t know.

So the big model had a head start. How much of that is size, we can’t say, because the makers differ too, and only GLM-5.4 was squeezed to 2 bits. But this job doesn’t need it. In [](#table-rival), each rival gets a lesson that suits it, and small models reach the same 87% for far less.

| Model and its weights | Right, of 308 | Its lesson from the 1,232 examples | Time, on a Colab A100 |
| --- | --- | --- | --- |
| GLM-5.4 at 2 bits, 743 billion | 269 (87%) | one pass, LoRA | 43 min, on a bigger card |
| RoBERTa, 125 million | 273 (89%) | twelve passes, all its layers | 34 s |
| Qwen3, 8 billion | 272 (88%) | three passes, LoRA | 10 min |
| Qwen3, 4 billion | 270 (88%) | three passes, LoRA | 7 min |
| Sentence encoder, 109 million | 279 (91%) | only a plain classifier on top of it | 68 s, nearly all off the GPU |
| Counting words and letters, no language model | 259 (84%) | the same plain classifier | 5 s, no GPU |

*Table: RoBERTa’s score is the average of three runs. Four percentage points either way, about 12 messages, can be luck, so this is no ranking. {#table-rival}*

The **sentence encoder** turns a message into a list of numbers, so that similar messages get similar lists. We trained only a plain classifier (logistic regression) on the lists of [a ready-made one](https://huggingface.co/sentence-transformers/all-mpnet-base-v2).

**Say it:** to see which model is better, give both the same lesson. To see which one you need, give each its own best lesson.

<details class="numbers">
<summary>How sure we are, and the longer test</summary>

The run with the small models used another card. It first repeated four old numbers exactly, all from methods without a language model. So the messages and the scoring are the same. GLM-5.4 was not run again.

The coin test agrees about the 7 points. In the first of the 8B model’s three runs, 27 messages were right only with GLM-5.4 and 7 only with the 8B model. Coins do that about once in 1,200 tries. The other two runs were as clear. RoBERTa’s three runs gave 18 to 22, 20 to 19 and 13 to 21, and coins do that easily. On average it was 1 point ahead, probably between 3 behind and 5 ahead.

We also tested the small models on all 3,080 test messages of the dataset, without 89 that are nearly the same as a training message. We did not run GLM-5.4 on those.

| Right, in % of 2,991 | Names only | One pass | Three passes |
| --- | --- | --- | --- |
| Qwen3 8B | 62.6 | 81.3 | 87.4 |
| Qwen3 4B | 58.3 | 80.6 | 87.5 |

With three passes instead of one, they gained 6 and 7 points, clearly more than luck. These two models have the same maker and differ in little but size. Before training the bigger one was 4 points ahead. After it, we can’t tell them apart. On the same test RoBERTa got 88.0%, the sentence encoder 89.1% (90.4% when we trained its layers too), and counting words and letters 80.7%.

From the names alone, other small models may do better. In [one study](https://arxiv.org/abs/2607.27421), the best of 41 got 71%, with another prompt and other messages.

RoBERTa’s three new runs got 273, 268 and 277, from its original weights. Three earlier ones, on one core of a server processor, got 269, 270 and 267, from [a copy](https://github.com/explosion/spacy-models/releases/tag/en_core_web_trf-3.8.0) that somebody had already trained further on grammar. In all runs its table of words stayed frozen, and we tested only after the last pass. The 68 seconds for the sentence encoder include trying three settings of the classifier, on training examples only.

None of the 308 messages is among the training examples, but 17 are more than 85% the same as one, letter by letter. Without them, RoBERTa’s middle run on the processor has 253 right and GLM-5.4 with its LoRA 252, of 291.

</details>

## Would you do it? <span id="what-it-would-cost-to-host"></span>

For a demo that you switch on for an hour or two, yes. For a product, probably not.

A LoRA only works on top of its full model, so you would have to host all 185 GB. [](#table-hosts) has three places to rent a 96 GB card like ours. We have not tried them. You also need 85 to 162 GiB of RAM, depending on how you fill the card.

| Host | Price per hour | Left on all month |
| --- | --- | --- |
| [Vast.ai](https://computeprices.com/providers/vast/gpus/rtx-pro-6000), a marketplace (check the RAM of each offer) | $1.00 to $1.59 | $730 to $1,160 |
| [RunPod](https://www.runpod.io/pricing), with 188 GB of RAM | $2.69 | about $1,960 |
| [Modal](https://modal.com/pricing), billed only while it runs | about $5.40 with 16 cores and 162 GiB of RAM | about $4,000 |

*Table: Prices for one 96 GB card, from 24 December 2026. {#table-hosts}*

Loading the model takes around 10 minutes, so it can’t start up fresh for each request.

If you only want to sort messages, start with the sentence encoder and a plain classifier. It took 68 seconds, nearly all off the GPU, and nothing in [](#table-rival) scored higher. If the model also has to write, first try the open book in a model you already use, because there is nothing to train. It is no safe bet: on our messages, the 4B model got 85% with it and the 8B one 77%. If that isn’t enough, or too slow, train a LoRA on a model that fits on your card, and try more than one pass.

## Explain it to someone

Try each of these out loud before you open it.

<details class="qa"><summary>How can a model of 185 GB run on a card with 16?</summary><p>Most of it isn’t on the card. Only the parts that every token uses are, about 14 GiB. The rest are experts, small networks of which each token needs only a few. They wait in ordinary RAM, and the processor runs them there.</p></details>
<details class="qa"><summary>How do I guess the speed on my own computer?</summary><p>Take the weights that each token reads from RAM, times the bits, divided by eight. Here those are 8 experts in each of 75 layers, and the 28 layers that run twice count twice. That makes 7.2 GB. Divide the speed of your RAM by it, and a desktop with 90 GB per second can’t get past 12 tokens per second. Expect half of that or less, because the processor has to keep up too.</p></details>
<details class="qa"><summary>Two bits per weight sounds absurd. Why isn’t the model ruined?</summary><p>A weight never works alone. It is part of a long sum, and when some weights are rounded up and others down, much of the error cancels. Small groups of weights also share a step that fits them. There is a price all the same, and we did not measure it for GLM-5.4.</p></details>
<details class="qa"><summary>What does a LoRA change, and does the model forget?</summary><p>Nothing in the model itself. It adds a second, very thin path beside some of the big tables, and only that path is trained. While it is switched on, the model can forget old things: our toy lost a third of its French. Switch it off and you have the old model back, to the last digit.</p></details>
<details class="qa"><summary>How can a number look fine and be wrong?</summary><p>Two of ours did. A shortcut lost part of a gradient, and a wrong gradient looks like a right one. Only the slow way on a tiny model showed it. And random examples seemed to make the model worse, even by the coin test. But nine of its wrong answers were the right name with “Intent:” in front, copied from our examples. So we had marked the form and not the knowledge.</p></details>
<details class="qa"><summary>The score went from 76% to 87%. How do you know it wasn’t luck?</summary><p>Look at the answers that changed. Forty became right and six became wrong. If training did nothing, that would be like 46 coin tosses, and a split that uneven comes up about 3 times in 10 million. So training changed something.</p></details>
<details class="qa"><summary>But did it take training?</summary><p>Not that we can see. Before training, the model had seen no solved message. So we let it look at the 16 most similar ones before each answer, like an open-book exam. It got 87%, and the trained one 88%. On 308 messages that is too close to tell apart. Either way you need the solved messages.</p></details>
<details class="qa"><summary>RoBERTa did as well. So does size make no difference?</summary><p>That doesn’t follow. RoBERTa had twelve passes and trained all its layers. After the same single pass, GLM-5.4 was 7 points ahead of a model with 8 billion weights. How much of that is size, we can’t say, because the maker and the bits differ too. But small models caught up with more passes.</p></details>
<details class="qa"><summary>Should we do this at work?</summary><p>Not for a job like this one. To sort messages, take a ready-made sentence encoder and train a plain classifier on top: 68 seconds, and nothing in our table scored higher. If the model also has to write, first put similar solved examples into the prompt of one you already use. For the big one you would rent a large card and up to 162 GiB of RAM around the clock.</p></details>

## What we can’t say yet

- **We never used a real 16 GB card.** A real one usually has a little less memory free, and is slower. Automatic fitting checks first, so it should adapt. The hand-tuned command had only 0.2 GiB to spare, so it may not start.
- **The low-RAM test was simulated too,** on Colab’s slow disk. A fast SSD should do better.
- **The sum for the speed is a ceiling.** We checked it on four setups of one machine, and we did not measure the speed of its RAM.
- **The GLM-5.4 code wasn’t final.** The support in llama.cpp and Transformers was still waiting to be merged, so results may change. llama.cpp has since merged it.
- **GLM-5.4 had one training run, with one pass.** Another run, or a longer one, might beat the open book.
- **We tried one kind of open book.** More examples, a better search or long thinking might do better. Brief thinking made no clear difference.
- **It was one job, in one language, with public messages.** Any of the models may have seen some of them before.

## Run it yourself

Start with [a small notebook](/notebooks/743b-model-one-colab-gpu-small.ipynb). It has the code for every idea in this post, needs no GPU and takes about five minutes. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/743b-model-one-colab-gpu-small.ipynb). Three things to change, each with a guess before you run it:

- Make the detour as thin as it gets, with 1 number in the middle instead of 4. How much Swiss does the toy still learn?
- Squeeze its experts to 1 bit. Which two levels are left? And how much does the careful way save?
- Let the first round hand on its copy instead of leaving it on the side. Is the gradient still lost?

[The RoBERTa script](/notebooks/743b-model-one-colab-gpu-roberta.py) needs no GPU either. It takes 20 to 30 minutes on a recent server processor, and longer on a laptop.

For the big model you need a Colab G4 machine. Allow about 25 minutes to build, download and load the model, then about 80 minutes for the LoRA run. Colab showed us about 12 compute units an hour, so the whole run takes about 22. [Colab sells them](https://colab.research.google.com/signup) in hundreds, for about $10 in the US, so that is a little over $2.

- [The notebook as we ran it](https://colab.research.google.com/drive/18xJjKlvZFNuMjSAylKUVpUrA7CKV4glj), with its output. Cells 1 to 11 are the 16 GB test, and the LoRA section follows.
- [A LoRA-only notebook](https://colab.research.google.com/drive/1836LZJ0vuU5j1Xzv6Pj4pnTMUBt2q9Bt) with the same training code, including the add-on. It leaves out the llama.cpp check, and we have not run this copy from start to finish.
- Plan, code and results of [the run with the smaller models](https://github.com/arunslb123/arunprakashai/tree/main/experiments/743b-model-one-colab-gpu), 72 minutes on a Colab A100, and of [the one with the open book](https://github.com/arunslb123/arunprakashai/tree/main/experiments/743b-model-one-colab-gpu/glm-prompt), 43 minutes on a G4.
