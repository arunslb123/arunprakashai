---
title: "Can one Colab GPU run a 743B model, and fine-tune it?"
description: "Yes to both. It wrote about 7 tokens per second on a card cut down to 16 GiB, and fine-tuning raised its score on customer messages from 76% to 87%."
date: 2026-12-24T05:30:00Z
updated: 2026-12-25
topic: models
cover:
  idea: "The experts wait in RAM"
  motif: slots
  ground: deep
tags: ["GLM-5.4", "mixture of experts", "llama.cpp", "GGUF", "LoRA", "fine-tuning", "Unsloth", "Google Colab", "GPU memory", "quantization", "text classification", "hosting cost"]
---

**Yes to both.** We ran a 185 GB copy of GLM-5.4 on one Google Colab GPU, first with the card cut down to 16 GiB of memory and then with all of it. Then we fine-tuned the model on the same machine.

- **On 16 GiB, it is usable for short chats.** It wrote about 7 tokens per second on automatic settings and almost 10 after we tuned it by hand. The question and the answer together were limited to 4,096 tokens, or very roughly 3,000 words. We simulated the small card, so a real one may differ.
- **The catch is ordinary RAM.** Most of the model sits there, so about 162 GiB has to be free. With only 64 GiB free and a slow disk, each token took about 14 seconds.
- **Fine-tuning worked, but it took a 96 GB card.** It also needed a small add-on we wrote for Unsloth, a free training tool. After 43 minutes of training, the model sorted customer messages correctly 87% of the time, up from 76%.

## What was claimed

The [Atomic Chat post](https://x.com/atomic_chat_hq/status/2135871422903824740) is about [a compressed copy of GLM-5.4](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF) that was also changed to refuse fewer requests. It says the model’s 743 billion weights, the numbers it is made of, now fit in 185 GB. It also says a graphics card with 16 GB of memory can run it, with most of the file in RAM or on an SSD.

If that holds, a model this big doesn’t need a rack of graphics cards. It needs one, and a lot of ordinary RAM.

The next section explains why that could work at all. After it we fit the model on a card cut down to 16 GiB, time it and check its answers. The second half is the fine-tuning, on the whole card, and what it changed.

## Why a 16 GB card can be enough

GLM-5.4 is a stack of 78 layers. Each one has an **attention** part, which relates every word to the ones before it. GLM-5.4 is also a **mixture-of-experts** model. In 75 of its layers, most of the work is split between 256 small networks called **experts**. Each **token**, which is a word or a piece of one, uses only 8 of them.

The experts are 97% of the weights and 91% of the file. So [llama.cpp](https://github.com/ggml-org/llama.cpp), the free program we ran the model with, can leave them in ordinary RAM and let the processor run the few it needs. The graphics card does almost everything else. [](#fig-split) shows the cut. It goes through the layers, not between them.

Memory in this post is in GiB, which are about 7% bigger than GB. The 185 GB file takes up 172 GiB.

<figure class="figure" id="fig-split" data-draw="colab/split">
<figcaption>The split the Atomic Chat post describes. The heights are to scale: 9% of the file is on the card. That includes the output layer and all of the first three layers, which have no experts. The table of input tokens, 0.9 GiB, is in RAM. Sizes are from llama.cpp’s own loading log. The amber picks are only an example.</figcaption>
</figure>

### What one token needs

While the model writes, the experts stay where they are and the token goes to them, as [](#fig-token) shows. That is the cheap way round. A token is only 6,144 numbers, and the 8 experts it needs in one layer take about 67 MiB. The part that picks the 8 is called the **router**. It runs on the card, and so does one shared expert that every token uses.

<figure class="figure" id="fig-token" data-draw="colab/token">
<figcaption>One token’s way through one of the 75 layers with experts. The shared expert’s answer and the 8 others are added up on the card, and the token moves on to the next layer.</figcaption>
</figure>

A short sum shows what the RAM has to deliver:

- The 19,200 experts take 156.5 GiB, so one expert is about 8.3 MiB.
- A token uses 8 in each of 75 layers. GLM-5.4 runs 28 of those layers twice for every token, so we count them twice: 103 × 8 = 824 experts.
- That is roughly 7 GiB of experts to read for every token.

Fast server RAM can deliver that several times a second. A slow disk can’t, as the last bar of [](#fig-speed) shows.

llama.cpp needs a few more GiB of its own on both sides. In RAM that brings the total to about 162 GiB. On the card, it is what makes 16 GiB so tight.

[](#table-claims) goes through the claims one by one. The tests behind it are in the next two sections.

<figure class="figure tabular" id="table-claims">
<table class="verdicts">
<thead><tr><th>Claim</th><th>What we found</th></tr></thead>
<tbody>
<tr><th scope="row">743B weights in 185 GB</th><td data-label="What we found"><span class="yes">Holds</span><b>.</b> The weights in the file add up to 743 billion, at just under 2 bits each.</td></tr>
<tr><th scope="row">A 16 GB card can run it</th><td data-label="What we found"><span class="yes">Holds</span><b>, on a bigger card we cut down to 16 GiB.</b> It wrote about 7 tokens per second on automatic settings and almost 10 after we tuned it by hand.</td></tr>
<tr><th scope="row">The attention weights fit in 16 GB of GPU memory</th><td data-label="What we found"><span class="part">Only</span><b> if you tune it by hand.</b> With the other parts that belong on the card, they take 14.9 GiB. That ran out of memory until we moved the output layer to the processor. On automatic settings, about a quarter of the layers stayed off the card.</td></tr>
<tr><th scope="row">The experts can sit in RAM</th><td data-label="What we found"><span class="yes">Holds</span>, if about 162 GiB of RAM is free.</td></tr>
<tr><th scope="row">The experts can sit on an SSD</th><td data-label="What we found"><span class="part">It runs</span><b>, but far too slowly on Colab’s disk.</b> Each token took about 14 seconds. We did not test a fast SSD.</td></tr>
<tr><th scope="row">Refusals drop to almost zero</th><td data-label="What we found"><span class="part">Not tested.</span></td></tr>
</tbody>
</table>
<figcaption>What the Atomic Chat post claims and what we found on a Colab machine. A half-filled circle marks a claim that holds only in part, or that we did not test.</figcaption>
</figure>

## Fitting it into 16 GB

### Getting it running

Google Colab rents out notebooks with a GPU attached. We used its G4 machine, which has an RTX PRO 6000 card with 96 GB of memory, 24 processor cores, 176 GiB of RAM and enough disk for the file.

When we ran this, no llama.cpp release supported GLM-5.4. We built it from [a pull request](https://github.com/ggml-org/llama.cpp/pull/35707) that was still open, which means its code was waiting to be accepted. We used one exact version of it, so the result can be repeated:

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

### Making a 16 GB card

We didn’t have a 16 GB card, so we made one. This short program fills the 96 GB card until only 16 GiB is free:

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

### Letting llama.cpp do it

By default, llama.cpp looks at how much GPU memory is free and fits the model to it. With the program above running in the background, that worked the first time:

```bash
/content/llama.cpp/build/bin/llama-server \
  -m /content/glm54/GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf \
  -np 1 -cram 0 -lm none
```

It cut the context, which is how much text the model can handle at once, from about a million tokens to 4,096. It moved all the experts to RAM. Then it put 59 of the 79 layers on the card and left 20 to the processor. (llama.cpp counts the output as a layer, so its total is 79.) [](#fig-log) is its own account of this.

![llama.cpp log: context reduced from 1048576 to 4096, expert tensors moved to system memory, 59 of 79 layers put on the GPU](./743b-model-one-colab-gpu/auto-fit-log.png)

*llama.cpp’s log as it fitted the model. At full size it would have asked for 276,284 MiB of GPU memory, and 15,828 MiB was free. {#fig-log}*

The first two flags limit it to one user and stop it saving old prompts in RAM. The one that matters is `-lm none`, which copies the experts into RAM for good.

Without it, llama.cpp only borrows spare RAM for the file. The file takes 172 GiB and we had 169 GiB free, so some parts were probably dropped and had to be read from disk again. The first answer crawled along at 1.3 tokens per second. Asking the same question again was fast, at almost 8. But the next new prompt sent it back to the disk.

### Tuning it by hand

The Atomic Chat post describes something stricter, with every layer on the card and only the experts in RAM. That is a squeeze. Those weights take 14.9 GiB, and llama.cpp also needs room for the context and for its own working memory. We had to give up more at each step, as [](#fig-memory) shows.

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

llama.cpp really used about 1 GiB more than its own estimate. That is why the third setup crashed, even though its estimate was under 16. Moving the output layer to the processor freed a little more, and that was just enough:

```bash
/content/llama.cpp/build/bin/llama-server \
  -m /content/glm54/GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf \
  -np 1 -cram 0 -fit off -ngl 999 -cmoe -c 4096 -t 24 \
  -ub 128 --no-op-offload -lm none -ot ^output.weight=CPU
```

[](#table-flags) says what the flags do. The last three are there to save memory on the card.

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

*Table: The flags of the hand-tuned setup. {#table-flags}*

<details class="numbers">
<summary>Show the Colab output: the crash, then the setup that worked</summary>

![Colab output: the first setup fails with out of memory, the next one loads and runs at 9.65, 9.76 and 9.81 tokens per second](./743b-model-one-colab-gpu/out-of-memory-then-fits.png)

</details>

## How fast it runs

At 7 to 10 tokens per second, the 16 GiB card writes very roughly 5 to 7 words a second. [](#fig-speed) compares every setup we timed.

<figure class="figure" id="fig-speed" data-glm="speed">
<p class="chart-title">On 16 GiB: about 7 tokens a second on automatic, almost 10 tuned by hand</p>
<p class="key"><span>Tokens written per second.</span> <span><i class="gradient"></i>The two setups for a 16 GiB card</span> <span><i class="others"></i>Other runs</span> <span><i class="open ink"></i>Each answer</span></p>
<ul class="bars">
<li><p>Whole 96 GB card <span class="small">busiest experts copied to the card</span></p><p class="value">22.5</p><div class="track"><i style="width:93.71%"></i><b style="left:86.33%"></b><b style="left:93.71%"></b><b style="left:95.12%"></b></div></li>
<li><p>Whole 96 GB card <span class="small">experts of layers 26 to 60 on the card</span></p><p class="value">17.2</p><div class="track"><i style="width:71.58%"></i><b style="left:71.58%"></b><b style="left:71.25%"></b><b style="left:72.67%"></b></div></li>
<li class="hot"><p>16 GiB, tuned by hand <span class="small">experts in RAM, 24 processor threads</span></p><p class="value">9.8</p><div class="track"><i class="gradient" style="width:40.67%"></i><b style="left:40.21%"></b><b style="left:40.67%"></b><b style="left:40.88%"></b></div></li>
<li class="hot"><p>16 GiB, automatic fit <span class="small">experts copied into RAM first</span></p><p class="value">7.1</p><div class="track"><i class="gradient" style="width:29.67%"></i><b style="left:25.63%"></b><b style="left:32.96%"></b><b style="left:29.67%"></b></div></li>
<li><p>16 GiB, automatic fit <span class="small">file only in spare RAM. First answer 1.3, then the same question again</span></p><p class="value">7.7</p><div class="track"><i style="width:32.21%"></i><b style="left:5.46%"></b><b style="left:32.21%"></b><b style="left:33.12%"></b></div></li>
<li><p>16 GiB, tuned by hand <span class="small">experts in RAM, 8 processor threads</span></p><p class="value">4.1</p><div class="track"><i style="width:16.96%"></i><b style="left:16.96%"></b><b style="left:15.5%"></b><b style="left:19.04%"></b></div></li>
<li><p>16 GiB, only 64 GiB of RAM <span class="small">the rest read from Colab disk. One answer, about 14 seconds for each token</span></p><p class="value">0.07</p><div class="track"><i style="width:0.29%"></i></div></li>
</ul>
<figcaption>Our Colab run, 24 December 2026. A bar shows the middle one of three answers. Each answer was 128 tokens long, except in the disk run, where it was 32. The whole-card runs had an 8,192-token context and the others 4,096. The disk run used the hand-tuned settings without <code>-lm none</code>.</figcaption>
</figure>

[](#table-setups) also shows how long each setup takes to read a long prompt before it starts to answer, and how much RAM it needs.

| Setup | Tokens written per second | Seconds to read 1,589 tokens | RAM it needs, in GiB |
| --- | --- | --- | --- |
| 16 GiB, automatic fit | 7.1 | 20 | 162 |
| 16 GiB, tuned by hand | 9.8 | 62 | 161 |
| Whole card, busiest experts copied to it | 22.5 | 7 | 162 |
| Whole card, experts of layers 26 to 60 on it | 17.2 | 11 | 85 |

*Table: The four setups worth choosing from, all with the experts copied into RAM first. {#table-setups}*

Tuning by hand made answers about 40% faster. But it took three times as long to work through a long prompt, probably because it uses small batches and never copies experts to the card. So we would start with the automatic one.

The processor matters a lot, because it runs the experts. Cutting the hand-tuned setup from 24 threads to 8 more than halved its speed.

Even with all 96 GB in use, much of the model has to stay in RAM. We tried two ways to fill the card. The faster one keeps copies of the busiest experts on it. It was about three times as fast as automatic fitting on 16 GiB, both at writing and at long prompts. The other moves the experts of layers 26 to 60 there for good, which saves RAM. That range includes the layers that run twice.

With only 64 GiB of RAM free, the experts that didn’t fit had to come from Colab’s disk, which delivers 334 MB per second. At that rate, 7 GiB takes more than 20 seconds. Part of it was still in RAM, so each token took about 14 seconds. The model needed more than 6 minutes to get through a 41-token question, and another 7 to write 32 tokens.

## At 2 bits it still answers easy questions <span id="does-it-still-answer-well-at-2-bits"></span>

The file stores each weight in just under 2 bits, so we checked that the model still makes sense. We set a pass mark of 17 out of 20 before the run, and it got all 20 right ([](#fig-questions)). It also wrote a short Python function that passed our five tests.

![Colab output listing 20 short questions, each marked ok, ending in 20/20 correct and code tests pass](./743b-model-one-colab-gpu/20-of-20-questions.png)

*The 20 questions in our Colab notebook, with the number of tokens each answer took. {#fig-questions}*

That check ran on the whole card. On 16 GiB with automatic fitting, the model also found the busiest day in a shuffled 60-day visitor log.

These questions only show that the model is not broken. We did not compare it with the full-size GLM-5.4.

## Fine-tuning it on the same machine

Retraining all 743 billion weights is far beyond one card. A **LoRA** is the cheap route. The model stays frozen, and we train a small set of extra numbers beside its attention layers.

### What a LoRA adds

The weights of a model sit in tables of numbers called matrices. One of the attention matrices, `q_a_proj`, turns a token’s 6,144 numbers into 2,048, so it holds 2,048 × 6,144 = 12.6 million weights. We leave it as it is and put two thin matrices beside it, as [](#fig-lora) shows. Together they hold 16 × (6,144 + 2,048) = 131,072 numbers, about 1% as many.

<figure class="figure" id="fig-lora" data-draw="colab/lora">
<figcaption>What a LoRA adds beside one matrix. The 6,144 numbers on the left go both ways, and the two results are added to give 2,048. The LoRA is drawn too thick: next to 2,048 rows, 16 would be a hairline. Sizes are from GLM-5.4’s settings in <a href="https://github.com/huggingface/transformers/pull/52355">Transformers</a>.</figcaption>
</figure>

We did this beside four matrices in each of the 78 layers. That makes 69.7 million numbers to train, one for every 10,000 or so in the model.

### The task and the pass mark

The job was to read a customer’s message and pick what they want from 77 names, called intents. The messages come from a public dataset, [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets). We trained on 1,232 messages and tested on 308 others. We also asked 200 general-knowledge questions from [MMLU](https://huggingface.co/datasets/cais/mmlu), to see if training did any harm.

Every message was sent with the list of all 77 names and one rule: reply with exactly one name from the list and nothing else. The full prompt is in the notebooks linked at the end.

GLM-5.4 can think before it answers. We turned that off, both before and after training, so it had to answer straight away. Only the exact name counted as right.

**Pass mark, set before the run:** the score on customer messages rises by at least 5 points, and by more than luck would usually give (p below 0.05). The general-knowledge score falls by no more than 3 points.

### 47 layers take turns on the card

Training has to split the model in another way. llama.cpp let the processor run the experts in RAM. Here the GPU does all the work, so whole layers wait in RAM and are copied over when needed. This time the cut goes between layers, as [](#fig-visit) shows.

<figure class="figure" id="fig-visit" data-draw="colab/visit">
<figcaption>Where the 78 layers sat on the Colab G4 while we trained, with one column for each layer, as in <a href="#fig-split"></a>. The output layer is always on the card too.</figcaption>
</figure>

The middle layers stay on the GPU. GLM-5.4 runs them twice in each pass, and the tool that copies layers over expects to see each one only once.

## Teaching Unsloth a new model

[Unsloth](https://github.com/unslothai/unsloth) can train a LoRA straight on a compressed file in GGUF, the format llama.cpp uses. But it did not know GLM-5.4. We wrote a 196-line add-on for it, based on two pull requests, one in [Transformers](https://github.com/huggingface/transformers/pull/52355) and one in [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35707). The full add-on is in the LoRA notebook linked at the end.

Much of it is a list that matches the names in the file to the names in the model:

```python
R(r"\.attn_q_a\.", ".self_attn.q_a_proj."),
R(r"\.attn_kv_a_mqa\.", ".self_attn.kv_a_proj_with_mqa."),
R(r"\.ffn_down_exps\.weight", ".mlp.experts.down_proj"),
```

Two problems were harder to spot.

### Gradients that came out wrong <span id="gradients-that-were-quietly-wrong"></span>

Training runs the model forward, measures the error, and then works backward from it. What it carries back are the **gradients**, which tell training what to change.

When GLM-5.4 runs layers 26 to 53 for the second time, it reads results from the first time. So there are two ways back from the second pass to the first: straight back, and through those results ([](#fig-gradient)). To save memory, Unsloth throws results away and works them out again later. Its default way of doing that lost the link through the first pass’s results.

<figure class="figure" id="fig-gradient" data-draw="colab/gradient">
<figcaption>The two passes over layers 26 to 53. The arrow over the boxes is the link through the first pass’s results. The default way loses it on the way back, so the first pass gets only part of its gradient.</figcaption>
</figure>

Nothing crashed. But on a tiny test model, the gradients came out wrong. The fix is to ask for PyTorch’s other method, which keeps the link:

```python
from unsloth.models import vision
vision._NON_REENTRANT_GC_MODEL_TYPES += ("glm_loop",)
```

With that line in, they were within 0.3% of the right ones.

### A compiler that got stuck

Our first real run loaded the model for 11 minutes, then did nothing. The GPU sat at 0% for almost five minutes before we stopped it. A trace of the stuck program showed PyTorch’s compiler working on GLM-5.4’s sparse attention, the part that picks which earlier tokens to look back at.

<details class="numbers">
<summary>Show the trace: PyTorch’s compiler, stuck inside GLM-5.4’s GlmLoopIndexer</summary>

![Stack trace from the stalled run, ending in GlmLoopIndexer.forward and GlmLoopAttention_forward](./743b-model-one-colab-gpu/stalled-compiler.png)

</details>

Our GPU check on the tiny model had missed this, because all its texts had the same length. With compiling switched off, the run went through:

```python
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"   # set before importing unsloth
```

### Loading the model and adding the LoRA

With the add-on in place, this part looks like any other Unsloth run:

```python
import os
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"     # the fix from above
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

<details class="numbers">
<summary>Show the log: the memory in use once the model is loaded, then three timed training steps</summary>

![Terminal log: a test batch of 32 prompts takes 12.9 seconds with 74.91 GiB of GPU memory in use, then three try-out training steps take 16.8, 17.8 and 14.6 seconds](./743b-model-one-colab-gpu/model-loaded.png)

</details>

## The score rose from 76% to 87% <span id="before-and-after"></span>

It passed on both counts ([](#fig-score)). The score on customer messages had to rise by 5 points and rose by 11. General knowledge did not drop.

<figure class="figure" id="fig-score" data-glm="score">
<p class="chart-title">The customer-message score rose 11 points and general knowledge did not fall</p>
<p class="key"><span>Share answered correctly.</span> <span><i class="open"></i>Before training</span> <span><i class="gradient"></i>After</span> <span><i class="dash"></i>Pass mark or lowest allowed</span></p>
<ul class="dots">
<li class="hot"><p>Customer messages <span class="small">235 of 308 before, 269 of 308 after</span></p><p class="says">pass mark 81.3%</p><div class="scale"><s style="left:45.19%"></s><u style="left:25.19%;width:44.16%"></u><i class="from" style="left:25.19%"><em>76.3%</em></i><i style="left:69.35%"><em>87.3%</em></i></div></li>
<li><p>General knowledge <span class="small">170 of 200 before, 180 of 200 after</span></p><p class="says">lowest allowed 82.0%</p><div class="scale"><s style="left:48%"></s><u style="left:60%;width:20%"></u><i class="from" style="left:60%"><em>85.0%</em></i><i style="left:80%"><em>90.0%</em></i></div></li>
</ul>
<p class="axis" aria-hidden="true"><span>70%</span><span>75%</span><span>80%</span><span>85%</span><span>90%</span><span>95%</span></p>
<figcaption>The same questions before and after training, 24 December 2026.</figcaption>
</figure>

[](#fig-messages) shows what happened to each of the 308 customer messages. Training fixed 40 and broke 6.

<figure class="figure" id="fig-messages" data-draw="colab/messages">
<figcaption>The 308 test messages, one square each, sorted by what training did to the answer.</figcaption>
</figure>

A gap that lopsided would almost never happen by chance (p = 0.0000003). The real gain is probably between 7 and 15 points.

The general-knowledge score rose too (p = 0.02). We did not expect that and can’t explain it. Those questions were only there to check for harm, so we don’t count the rise as an improvement.

Mostly, the model learned where this dataset draws its lines. Its old answer was usually a neighbouring intent, not a wild guess.

Training took 43 minutes, at about 17 seconds a step. With loading and scoring, the whole run took 80 minutes. The card had up to 89 GiB in use. [](#fig-loss) shows how far the model’s answers were from the right ones along the way.

<details class="numbers">
<summary>Show the log: the first 60 of 154 training steps, with the GPU at 100%</summary>

![Terminal log of training steps 5 to 60 of 154 with loss and seconds per step, and the GPU at 100 percent](./743b-model-one-colab-gpu/training-steps.png)

</details>

<figure class="figure" id="fig-loss" data-glm="loss">
<p class="chart-title">Loss on 77 messages kept out of training fell from 0.35 to 0.12</p>
<p class="key"><span><i class="gradient"></i>Those 77 messages</span> <span><i class="batch"></i>Each training batch of 8</span> <span><i class="line"></i>Average of the last 20 batches</span></p>
<div class="loss" role="img" aria-label="Loss on the 77 messages was 0.347 before the first step and 0.118 after step 154. The average over 20 training batches fell from 0.22 to 0.11.">
<svg viewBox="0 0 154 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 0H154M0 33.33H154M0 66.67H154M0 100H154"/><path class="batches" d="M1 75.73h0M2 94.78h0M3 45.57h0M4 54.77h0M5 94.5h0M6 28.43h0M7 68.08h0M8 16.05h0M9 92.86h0M10 52.33h0M11 40.4h0M12 32.97h0M13 7.29h0M14 47.99h0M15 78.47h0M16 83.0h0M17 72.6h0M18 82.48h0M19 91.82h0M20 94.43h0M21 70.01h0M22 78.88h0M23 94.76h0M24 54.16h0M25 96.03h0M26 29.41h0M27 80.44h0M28 53.1h0M29 75.75h0M30 78.55h0M31 96.26h0M32 66.8h0M33 94.11h0M34 84.26h0M35 88.03h0M36 51.92h0M37 84.89h0M38 88.46h0M39 64.43h0M40 35.02h0M41 64.6h0M42 85.71h0M43 73.48h0M44 97.13h0M45 79.76h0M46 94.37h0M47 95.56h0M48 23.69h0M49 94.26h0M50 94.9h0M51 80.43h0M52 62.12h0M53 87.65h0M54 94.48h0M55 77.9h0M56 86.94h0M57 90.95h0M58 69.87h0M59 97.47h0M60 77.05h0M61 87.54h0M62 79.24h0M63 82.87h0M64 93.59h0M65 66.43h0M66 79.49h0M67 88.98h0M68 73.98h0M69 87.15h0M70 96.95h0M71 95.68h0M72 98.79h0M73 88.73h0M74 91.03h0M75 74.68h0M76 97.85h0M77 94.73h0M78 89.57h0M79 66.39h0M80 52.65h0M81 89.56h0M82 2.33h0M83 62.87h0M84 92.48h0M85 96.46h0M86 73.61h0M87 94.15h0M88 86.56h0M89 92.74h0M90 49.98h0M91 29.84h0M92 82.7h0M93 76.49h0M94 91.1h0M95 96.9h0M96 81.87h0M97 96.62h0M98 84.67h0M99 95.02h0M100 93.57h0M101 68.58h0M102 91.73h0M103 67.39h0M104 74.74h0M105 90.92h0M106 91.93h0M107 93.24h0M108 55.53h0M109 72.21h0M110 91.74h0M111 93.43h0M112 85.31h0M113 91.39h0M114 73.8h0M115 86.85h0M116 81.93h0M117 93.66h0M118 97.16h0M119 93.59h0M120 98.75h0M121 89.22h0M122 89.55h0M123 88.29h0M124 94.69h0M125 71.93h0M126 83.72h0M127 94.16h0M128 83.59h0M129 77.26h0M130 79.43h0M131 70.73h0M132 85.73h0M133 84.14h0M134 95.01h0M135 54.65h0M136 82.46h0M137 35.7h0M138 65.32h0M139 69.53h0M140 92.11h0M141 92.69h0M142 99.06h0M143 83.89h0M144 87.45h0M145 94.22h0M146 91.84h0M147 89.77h0M148 80.07h0M149 76.34h0M150 73.74h0M151 92.8h0M152 87.96h0M153 93.44h0M154 86.1h0"/><path class="average" d="M20 62.73 21 62.44 22 61.65 23 64.1 24 64.07 25 64.15 26 64.2 27 64.82 28 66.67 29 65.82 30 67.13 31 69.92 32 71.61 33 75.95 34 77.77 35 78.24 36 76.69 37 77.3 38 77.6 39 76.23 40 73.26 41 72.99 42 73.33 43 72.27 44 74.42 45 73.6 46 76.85 47 77.61 48 76.14 49 77.06 50 77.88 51 77.09 52 76.86 53 76.53 54 77.04 55 76.54 56 78.29 57 78.59 58 77.66 59 79.31 60 81.42 61 82.56 62 82.24 63 82.71 64 82.53 65 81.87 66 81.12 67 80.79 68 83.31 69 82.95 70 83.05 71 83.82 72 85.65 73 85.7 74 85.53 75 85.37 76 85.92 77 86.1 78 87.09 79 85.54 80 84.32 81 84.42 82 80.57 83 79.57 84 79.51 85 81.02 86 80.72 87 80.98 88 81.61 89 81.89 90 79.54 91 76.25 92 75.45 93 74.83 94 74.84 95 75.95 96 75.15 97 75.24 98 75.0 99 76.43 100 78.48 101 77.43 102 81.9 103 82.12 104 81.24 105 80.96 106 81.88 107 81.83 108 80.28 109 79.25 110 81.34 111 84.52 112 84.65 113 85.39 114 84.53 115 84.03 116 84.03 117 83.88 118 84.51 119 84.43 120 84.69 121 85.73 122 85.62 123 86.66 124 87.66 125 86.71 126 86.3 127 86.35 128 87.75 129 88.0 130 87.39 131 86.25 132 86.27 133 85.91 134 86.97 135 85.36 136 85.39 137 82.49 138 80.9 139 79.69 140 79.36 141 79.53 142 80.01 143 79.79 144 79.43 145 80.54 146 80.95 147 80.73 148 80.55 149 80.51 150 80.22 151 81.33 152 81.44 153 81.9 154 81.46"/><path class="kept" d="M0 42.17h0M154 80.33h0"/></svg>
<span class="y" style="top:0">0.6</span><span class="y" style="top:33.33%">0.4</span><span class="y" style="top:66.67%">0.2</span><span class="y" style="top:100%">0</span>
<span class="mark" style="left:0;top:42.17%">0.35</span><span class="mark end" style="left:100%;top:80.33%">0.12</span>
<span class="x" style="left:0">0</span><span class="x" style="left:32.47%">50</span><span class="x" style="left:64.94%">100</span><span class="x" style="left:100%">154</span>
</div>
<p class="under" aria-hidden="true">Training step</p>
<figcaption>Loss measures how far the model is from the right answer, so lower is better. The 77 messages, one for each intent, were used for neither training nor the final score.</figcaption>
</figure>

The original model did not change. With the LoRA switched off, it gave the same 200 general-knowledge answers as before.

### Using the LoRA in llama.cpp

We trained in Unsloth, but you would probably serve the model with llama.cpp. So we exported the LoRA and loaded it there on top of the full model. It takes one more flag:

```bash
--lora /content/glm54_lora/adapter.gguf
```

Then we sent the same 308 customer messages again. The model got 238 right with the LoRA off (77%) and 271 with it on (88%), and almost every answer matched the Unsloth run. Keep thinking off here too, because that is how the LoRA was trained.

<details class="numbers">
<summary>Show the log of the check: “after” is with the LoRA on</summary>

![Colab log of the llama.cpp check: 271 of 308 right with the adapter on, 238 of 308 with it off](./743b-model-one-colab-gpu/llama-cpp-check.png)

</details>

## What it would cost to host

A LoRA only works on top of its full model, so you would have to host all 185 GB. We priced a 96 GB card, because that is what we ran ours on. It also needs 85 to 162 GiB of RAM, depending on how you fill the card. [](#table-hosts) has three places to rent one. We have not tried any of them.

| Host | Price per hour | Left on all month |
| --- | --- | --- |
| [Vast.ai](https://computeprices.com/providers/vast/gpus/rtx-pro-6000), a marketplace (check the RAM of each offer) | $1.00 to $1.59 | $730 to $1,160 |
| [RunPod](https://www.runpod.io/pricing), with 188 GB of RAM | $2.69 | about $1,960 |
| [Modal](https://modal.com/pricing), billed only while it runs | about $5.40 with 16 cores and 162 GiB of RAM | about $4,000 |

*Table: Prices for one 96 GB card, from 24 December 2026. {#table-hosts}*

RunPod’s machine has 16 virtual processor cores. Colab’s 24 real cores count as 48 virtual ones, so we would expect RunPod to be slower than our numbers. Keeping the 185 GB file there costs about $17 a month more.

Loading the model takes around 10 minutes, so it can’t start up fresh for each request. Renting by the hour is fine for a demo you switch on for an hour or two. For a real product, train the same kind of LoRA on a smaller model. Fireworks, for example, [hosts LoRAs with no idle charge](https://docs.fireworks.ai/serverless/specialized-model-inference/overview) on a short list of models. GLM 5.3 Flash is on that list and GLM-5.4 is not.

## What we can’t say yet

- **We never used a real 16 GB card.** We filled a 96 GB card until 16 GiB was free. A real one usually has a little less. Automatic fitting checks first, so it should adapt. The hand-tuned command had only 0.2 GiB to spare, so it may not start. A real card is also slower.
- **We kept the context short.** Every 16 GiB run was limited to 4,096 tokens, for the question and the answer together.
- **The processor was a server chip.** It was an AMD EPYC with 24 cores and fast server memory. A desktop will probably be slower.
- **The low-RAM test was simulated too.** We filled most of the server’s RAM and used Colab’s slow disk. A fast SSD should do better.
- **The quality check was light.** It shows the model works, not how much it lost by being compressed.
- **The GLM-5.4 code wasn’t final.** The llama.cpp and Transformers support we used was still waiting to be merged, so results may change. llama.cpp has since merged it.
- **We turned the model’s thinking off for the before and after test.** With it on, the untrained model might have scored higher.
- **We did one training run on one task.** The dataset is public, so GLM-5.4 may have seen some of it before.
- **We scored the LoRA on the whole 96 GB card only.** We have not tried it with the card cut down to 16 GiB.
- **We didn’t try the cheaper options.** Putting a few examples in the prompt, or training a smaller model, might do the same job. Try both before renting a card this big.

## Run it yourself

You need a Colab G4 machine. Allow about 25 minutes to build, download and load the model, then about 80 minutes for the LoRA run.

- [The notebook as we ran it](https://colab.research.google.com/drive/18xJjKlvZFNuMjSAylKUVpUrA7CKV4glj), with its output. Cells 1 to 11 are the 16 GB test, and the LoRA section follows.
- [A LoRA-only notebook](https://colab.research.google.com/drive/1836LZJ0vuU5j1Xzv6Pj4pnTMUBt2q9Bt) with the same training code, including the add-on. It leaves out the llama.cpp check, and we have not run this copy from start to finish.
