---
title: "Can one Colab GPU run a 743B model, and fine-tune it?"
description: "Yes to both. With the card cut down to 16 GiB it wrote about 7 tokens per second, with 162 GiB of RAM behind it. Fine-tuning took the whole 96 GB card and raised a banking test from 76% to 87%."
date: 2026-12-24T05:30:00Z
topic: models
cover:
  idea: "The experts wait in RAM"
  motif: slots
  ground: deep
tags: ["GLM-5.4", "mixture of experts", "llama.cpp", "GGUF", "LoRA", "fine-tuning", "Unsloth", "Google Colab", "GPU memory", "quantization", "Banking77", "hosting cost"]
---

**Yes to both.** We ran a 185 GB copy of GLM-5.4 on one Google Colab GPU, first with the card cut down to 16 GiB of memory and then with all of it. Then we fine-tuned the model on the same machine.

- **On 16 GiB, it is usable for short chats.** It wrote about 7 tokens per second on automatic settings and almost 10 after we tuned it by hand. The question and the answer together were limited to 4,096 tokens, or very roughly 3,000 words. We simulated the small card, so a real one may differ.
- **The catch is ordinary RAM.** Most of the model sits there, so about 162 GiB has to be free. With only 64 GiB free and a slow disk, each token took about 14 seconds.
- **Fine-tuning worked, but it took a 96 GB card.** It also needed a small add-on we wrote for Unsloth, a free training tool. After 43 minutes of training, the model sorted bank customers’ messages correctly 87% of the time, up from 76%.

## What was claimed

The [Atomic Chat post](https://x.com/atomic_chat_hq/status/2135871422903824740) is about [a compressed copy of GLM-5.4](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF) that was also changed to refuse fewer requests. It says the model’s 743 billion weights, the numbers it is made of, now fit in 185 GB. It also says a graphics card with 16 GB of memory can run it, with most of the file in RAM or on an SSD.

Two terms come up in the table. Attention is the part of a model that relates each word to the ones before it. Experts are the many small networks that hold most of this model’s weights.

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

## Why a 16 GB card can be enough

GLM-5.4 is a mixture-of-experts model. In 75 of its 78 layers, most of the work is split between 256 small networks called experts. Each token, which is a word or a piece of one, uses only 8 of them.

The experts are 97% of the weights and 91% of the file. So [llama.cpp](https://github.com/ggml-org/llama.cpp), the free program we ran the model with, can leave them in ordinary RAM and let the processor run the few it needs. The graphics card does almost everything else.

Memory in this post is in GiB, which are about 7% bigger than GB. The 185 GB file takes up 172 GiB.

<figure class="figure wide" data-glm="split">
<p class="chart-title">The GPU holds 9% of the file and the RAM holds the experts</p>
<p class="share" aria-hidden="true"><i class="gradient" style="width:8.65%"></i><i></i></p>
<div class="two">
<div>
<p class="key"><span><i class="gradient"></i>GPU memory</span></p>
<p class="amount">14.9 GiB</p>
<ul class="rows">
<li>Attention in all 78 layers</li>
<li>The routers that pick experts</li>
<li>One shared expert per layer</li>
<li>The 3 layers with no experts</li>
<li>The output layer</li>
</ul>
<p class="small">Used in full for every token.</p>
</div>
<div>
<p class="key"><span><i class="waits"></i>Computer RAM</span></p>
<p class="amount">157.4 GiB</p>
<ul class="rows">
<li>19,200 experts, 256 in each of 75 layers</li>
<li>Plus the table of input tokens, 0.9 GiB</li>
</ul>
<svg class="experts" viewBox="0 0 318 78" role="img" aria-label="The 256 experts of one layer, with 8 of them picked out"><path d="M0 0h8v8h-8zM10 0h8v8h-8zM20 0h8v8h-8zM30 0h8v8h-8zM40 0h8v8h-8zM50 0h8v8h-8zM60 0h8v8h-8zM70 0h8v8h-8zM80 0h8v8h-8zM90 0h8v8h-8zM100 0h8v8h-8zM110 0h8v8h-8zM120 0h8v8h-8zM130 0h8v8h-8zM140 0h8v8h-8zM150 0h8v8h-8zM160 0h8v8h-8zM170 0h8v8h-8zM180 0h8v8h-8zM200 0h8v8h-8zM210 0h8v8h-8zM220 0h8v8h-8zM230 0h8v8h-8zM240 0h8v8h-8zM250 0h8v8h-8zM260 0h8v8h-8zM270 0h8v8h-8zM280 0h8v8h-8zM290 0h8v8h-8zM300 0h8v8h-8zM310 0h8v8h-8zM0 10h8v8h-8zM10 10h8v8h-8zM20 10h8v8h-8zM30 10h8v8h-8zM40 10h8v8h-8zM50 10h8v8h-8zM60 10h8v8h-8zM70 10h8v8h-8zM80 10h8v8h-8zM90 10h8v8h-8zM100 10h8v8h-8zM110 10h8v8h-8zM120 10h8v8h-8zM130 10h8v8h-8zM140 10h8v8h-8zM160 10h8v8h-8zM170 10h8v8h-8zM180 10h8v8h-8zM190 10h8v8h-8zM200 10h8v8h-8zM210 10h8v8h-8zM220 10h8v8h-8zM230 10h8v8h-8zM240 10h8v8h-8zM250 10h8v8h-8zM260 10h8v8h-8zM270 10h8v8h-8zM280 10h8v8h-8zM290 10h8v8h-8zM300 10h8v8h-8zM310 10h8v8h-8zM0 20h8v8h-8zM10 20h8v8h-8zM20 20h8v8h-8zM30 20h8v8h-8zM40 20h8v8h-8zM50 20h8v8h-8zM60 20h8v8h-8zM70 20h8v8h-8zM80 20h8v8h-8zM90 20h8v8h-8zM100 20h8v8h-8zM110 20h8v8h-8zM120 20h8v8h-8zM130 20h8v8h-8zM150 20h8v8h-8zM160 20h8v8h-8zM170 20h8v8h-8zM180 20h8v8h-8zM190 20h8v8h-8zM200 20h8v8h-8zM210 20h8v8h-8zM220 20h8v8h-8zM230 20h8v8h-8zM240 20h8v8h-8zM250 20h8v8h-8zM260 20h8v8h-8zM270 20h8v8h-8zM280 20h8v8h-8zM290 20h8v8h-8zM300 20h8v8h-8zM310 20h8v8h-8zM0 30h8v8h-8zM10 30h8v8h-8zM20 30h8v8h-8zM30 30h8v8h-8zM40 30h8v8h-8zM60 30h8v8h-8zM70 30h8v8h-8zM80 30h8v8h-8zM90 30h8v8h-8zM100 30h8v8h-8zM110 30h8v8h-8zM120 30h8v8h-8zM130 30h8v8h-8zM140 30h8v8h-8zM150 30h8v8h-8zM160 30h8v8h-8zM170 30h8v8h-8zM180 30h8v8h-8zM190 30h8v8h-8zM200 30h8v8h-8zM210 30h8v8h-8zM220 30h8v8h-8zM230 30h8v8h-8zM240 30h8v8h-8zM250 30h8v8h-8zM260 30h8v8h-8zM270 30h8v8h-8zM280 30h8v8h-8zM290 30h8v8h-8zM300 30h8v8h-8zM310 30h8v8h-8zM0 40h8v8h-8zM10 40h8v8h-8zM20 40h8v8h-8zM30 40h8v8h-8zM40 40h8v8h-8zM50 40h8v8h-8zM60 40h8v8h-8zM70 40h8v8h-8zM80 40h8v8h-8zM90 40h8v8h-8zM100 40h8v8h-8zM110 40h8v8h-8zM130 40h8v8h-8zM140 40h8v8h-8zM150 40h8v8h-8zM160 40h8v8h-8zM170 40h8v8h-8zM180 40h8v8h-8zM190 40h8v8h-8zM200 40h8v8h-8zM210 40h8v8h-8zM220 40h8v8h-8zM230 40h8v8h-8zM240 40h8v8h-8zM250 40h8v8h-8zM260 40h8v8h-8zM270 40h8v8h-8zM280 40h8v8h-8zM290 40h8v8h-8zM300 40h8v8h-8zM310 40h8v8h-8zM0 50h8v8h-8zM10 50h8v8h-8zM20 50h8v8h-8zM30 50h8v8h-8zM40 50h8v8h-8zM60 50h8v8h-8zM70 50h8v8h-8zM80 50h8v8h-8zM90 50h8v8h-8zM100 50h8v8h-8zM110 50h8v8h-8zM120 50h8v8h-8zM130 50h8v8h-8zM140 50h8v8h-8zM150 50h8v8h-8zM160 50h8v8h-8zM170 50h8v8h-8zM180 50h8v8h-8zM190 50h8v8h-8zM200 50h8v8h-8zM210 50h8v8h-8zM220 50h8v8h-8zM230 50h8v8h-8zM240 50h8v8h-8zM250 50h8v8h-8zM260 50h8v8h-8zM270 50h8v8h-8zM280 50h8v8h-8zM290 50h8v8h-8zM300 50h8v8h-8zM310 50h8v8h-8zM0 60h8v8h-8zM10 60h8v8h-8zM20 60h8v8h-8zM30 60h8v8h-8zM40 60h8v8h-8zM50 60h8v8h-8zM60 60h8v8h-8zM70 60h8v8h-8zM80 60h8v8h-8zM90 60h8v8h-8zM100 60h8v8h-8zM110 60h8v8h-8zM120 60h8v8h-8zM130 60h8v8h-8zM140 60h8v8h-8zM150 60h8v8h-8zM160 60h8v8h-8zM170 60h8v8h-8zM180 60h8v8h-8zM190 60h8v8h-8zM200 60h8v8h-8zM210 60h8v8h-8zM230 60h8v8h-8zM240 60h8v8h-8zM250 60h8v8h-8zM260 60h8v8h-8zM270 60h8v8h-8zM280 60h8v8h-8zM290 60h8v8h-8zM300 60h8v8h-8zM310 60h8v8h-8zM0 70h8v8h-8zM10 70h8v8h-8zM20 70h8v8h-8zM30 70h8v8h-8zM40 70h8v8h-8zM50 70h8v8h-8zM60 70h8v8h-8zM70 70h8v8h-8zM80 70h8v8h-8zM90 70h8v8h-8zM100 70h8v8h-8zM110 70h8v8h-8zM120 70h8v8h-8zM130 70h8v8h-8zM140 70h8v8h-8zM150 70h8v8h-8zM160 70h8v8h-8zM170 70h8v8h-8zM180 70h8v8h-8zM200 70h8v8h-8zM210 70h8v8h-8zM220 70h8v8h-8zM230 70h8v8h-8zM240 70h8v8h-8zM250 70h8v8h-8zM260 70h8v8h-8zM270 70h8v8h-8zM280 70h8v8h-8zM290 70h8v8h-8zM300 70h8v8h-8zM310 70h8v8h-8z"/><path class="used" d="M190 0h8v8h-8zM150 10h8v8h-8zM140 20h8v8h-8zM50 30h8v8h-8zM120 40h8v8h-8zM50 50h8v8h-8zM220 60h8v8h-8zM190 70h8v8h-8z"/></svg>
<p class="small">The 256 experts of one layer. Yellow: the 8 it uses for a token, about 3%.</p>
</div>
</div>
<ol class="trip">
<li><b>GPU</b> <span>tells the processor which 8 experts to use</span></li>
<li><b>Processor</b> <span>runs those experts where they sit, in RAM</span></li>
<li><b>GPU</b> <span>gets their results back and carries on</span></li>
</ol>
<figcaption>The split the Atomic Chat post describes, with every layer on the card and only the experts and the input table in RAM. Sizes are from llama.cpp’s own loading log.</figcaption>
</figure>

llama.cpp needs a few more GiB of its own on both sides. In RAM that brings the total to about 162 GiB. On the card, it is what makes 16 GiB so tight.

## Getting it running

Google Colab rents out notebooks with a GPU attached. We used its G4 machine, which has an RTX PRO 6000 card with 96 GB of memory, 24 processor cores, 176 GiB of RAM and enough disk for the file.

llama.cpp does not support GLM-5.4 in a release yet. We built it from [an open pull request](https://github.com/ggml-org/llama.cpp/pull/35707), which is code still waiting to be accepted. We used one exact version of it, so the result can be repeated:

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

## Fitting it into 16 GB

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

It cut the context, which is how much text the model can handle at once, from about a million tokens to 4,096. It moved all the experts to RAM. Then it put 59 of the 79 layers on the card and left 20 to the processor. (llama.cpp counts the output as a layer, so its total is 79.)

![llama.cpp log: context reduced from 1048576 to 4096, expert tensors moved to system memory, 59 of 79 layers put on the GPU](./743b-model-one-colab-gpu/auto-fit-log.png)

*llama.cpp’s own log as it fitted the model. At full size it would have asked for 276,284 MiB of GPU memory, and 15,828 MiB was free.*

The first two flags limit it to one user and stop it saving old prompts in RAM. The one that matters is `-lm none`, which copies the experts into RAM for good.

Without it, llama.cpp only borrows spare RAM for the file. The file takes 172 GiB and we had 169 GiB free, so some parts were probably dropped and had to be read from disk again. The first answer crawled along at 1.3 tokens per second. Asking the same question again was fast, at almost 8. But the next new prompt sent it back to the disk.

### Tuning it by hand

The Atomic Chat post describes something stricter, with every layer on the card and only the experts in RAM. That is a squeeze, and we had to give up more at each step:

<figure class="figure wide" data-glm="memory">
<p class="chart-title">By hand, only one setup stayed under 16 GiB</p>
<p class="key"><span><i class="open"></i>llama.cpp’s estimate</span> <span><i class="gradient"></i>The most it really used</span> <span><i class="dash"></i>16 GiB limit</span></p>
<ul class="dots">
<li class="hot"><p>Automatic fit <span class="small">20 of 79 layers stay on the CPU</span></p><p class="says">fits</p><div class="scale"><s style="left:50%"></s><u style="left:8.45%;width:28.59%"></u><i class="from" style="left:8.45%"><em>14.3</em></i><i style="left:37.04%"><em>15.5</em></i></div></li>
<li><p>By hand: every layer on the card <span class="small">only the experts in RAM</span></p><p class="says">too big</p><div class="scale"><s style="left:50%"></s><u style="left:58.42%;width:20.41%"></u><i class="from" style="left:58.42%"><em>16.3</em></i><i style="left:78.83%"><em>17.2</em></i></div></li>
<li><p>Then smaller batches <span class="small">and experts never copied to the card</span></p><p class="says">out of memory</p><div class="scale"><s style="left:50%"></s><i class="from" style="left:33.84%"><em>15.4</em></i></div></li>
<li class="hot"><p>Then the output layer on the CPU <span class="small">the setup we call tuned by hand</span></p><p class="says">fits, barely</p><div class="scale"><s style="left:50%"></s><u style="left:18.6%;width:25.46%"></u><i class="from" style="left:18.6%"><em>14.7</em></i><i style="left:44.07%"><em>15.8</em></i></div></li>
<li><p>The same with a 32K context <span class="small">eight times as much text at once</span></p><p class="says">too big, not tried</p><div class="scale"><s style="left:50%"></s><i class="from" style="left:83.35%"><em>17.3</em></i></div></li>
</ul>
<p class="axis" aria-hidden="true"><span>14 GiB</span><span>15</span><span>16</span><span>17</span><span>18 GiB</span></p>
<figcaption>Every setup but the last has a 4,096-token context. The second one was measured on the whole 96 GB card. Colab, 24 December 2026.</figcaption>
</figure>

llama.cpp really used about 1 GiB more than its own estimate. That is why the third setup crashed, even though its estimate was under 16. Moving the output layer to the processor freed a little more, and that was just enough:

```bash
/content/llama.cpp/build/bin/llama-server \
  -m /content/glm54/GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf \
  -np 1 -cram 0 -fit off -ngl 999 -cmoe -c 4096 -t 24 \
  -ub 128 --no-op-offload -lm none -ot ^output.weight=CPU
```

Here `-fit off` turns automatic fitting off, `-ngl 999` puts every layer on the card, and `-cmoe` keeps the experts in RAM. Three more flags save memory. `-ub 128` makes the batches small. `--no-op-offload` stops llama.cpp copying experts to the card to speed up long prompts. `-ot` moves the output layer to the processor.

![Colab output: the first setup fails with out of memory, the next one loads and runs at 9.65, 9.76 and 9.81 tokens per second](./743b-model-one-colab-gpu/out-of-memory-then-fits.png)

*The crash at the top, then the setup that worked, with its three speeds in tokens per second.*

## How fast it runs

<figure class="figure wide" data-glm="speed">
<p class="chart-title">On 16 GiB: about 7 tokens a second on automatic, almost 10 tuned by hand</p>
<p class="key"><span>Tokens written per second.</span> <span><i class="waits"></i>Bar: middle of three answers</span> <span><i class="open ink"></i>Dots: each answer</span></p>
<ul class="bars">
<li><p>Whole 96 GB card <span class="small">busiest experts copied to the card</span></p><p class="value">22.5</p><div class="track"><i style="width:93.71%"></i><b style="left:86.33%"></b><b style="left:93.71%"></b><b style="left:95.12%"></b></div></li>
<li><p>Whole 96 GB card <span class="small">experts of layers 26 to 60 on the card</span></p><p class="value">17.2</p><div class="track"><i style="width:71.58%"></i><b style="left:71.58%"></b><b style="left:71.25%"></b><b style="left:72.67%"></b></div></li>
<li class="hot"><p>16 GiB, tuned by hand <span class="small">experts in RAM, 24 CPU threads</span></p><p class="value">9.8</p><div class="track"><i class="gradient" style="width:40.67%"></i><b style="left:40.21%"></b><b style="left:40.67%"></b><b style="left:40.88%"></b></div></li>
<li class="hot"><p>16 GiB, automatic fit <span class="small">experts copied into RAM first</span></p><p class="value">7.1</p><div class="track"><i class="gradient" style="width:29.67%"></i><b style="left:25.63%"></b><b style="left:32.96%"></b><b style="left:29.67%"></b></div></li>
<li><p>16 GiB, automatic fit <span class="small">file only in spare RAM. First answer 1.3, then the same question again</span></p><p class="value">7.7</p><div class="track"><i style="width:32.21%"></i><b style="left:5.46%"></b><b style="left:32.21%"></b><b style="left:33.12%"></b></div></li>
<li><p>16 GiB, tuned by hand <span class="small">experts in RAM, 8 CPU threads</span></p><p class="value">4.1</p><div class="track"><i style="width:16.96%"></i><b style="left:16.96%"></b><b style="left:15.5%"></b><b style="left:19.04%"></b></div></li>
<li><p>16 GiB, only 64 GiB of RAM <span class="small">the rest read from Colab disk. One answer, about 14 seconds for each token</span></p><p class="value">0.07</p><div class="track"><i style="width:0.29%"></i></div></li>
</ul>
<figcaption>Our Colab run, 24 December 2026. Each answer was 128 tokens long, except in the disk run, where it was 32. The whole-card runs had an 8,192-token context and the others 4,096. The disk run used the hand-tuned settings without <code>-lm none</code>.</figcaption>
</figure>

Tuning by hand made answers about 40% faster. But it took three times as long to work through a long prompt, probably because it uses small batches and never copies experts to the card. A prompt of 1,589 tokens took 62 seconds, against 20 with automatic fitting. So we would start with the automatic one.

The processor matters a lot, because it runs the experts. Cutting the hand-tuned setup from 24 threads to 8 more than halved its speed.

Even with all 96 GB in use, much of the model has to stay in RAM. We tried two ways to fill the card. The faster one keeps copies of the busiest experts on it, and still needs 162 GiB of RAM. The other moves the experts of layers 26 to 60 there for good, which cuts the RAM to 85 GiB. That range includes layers 26 to 53, which GLM-5.4 runs twice for every token.

With the busiest experts on it, the whole card was about three times as fast as automatic fitting on 16 GiB, both at writing and at long prompts. Those 1,589 tokens took 7 seconds.

With only 64 GiB of RAM free, the experts had to come from Colab’s disk, which delivers 334 MB per second. The model took more than 6 minutes to get through a 41-token question, and another 7 to write 32 tokens.

## Does it still answer well at 2 bits?

On easy questions, yes. We set a pass mark of 17 out of 20 before the run, and it got all 20 right. It also wrote a short Python function that passed our five tests.

![Colab output listing 20 short questions, each marked ok, ending in 20/20 correct and code tests pass](./743b-model-one-colab-gpu/20-of-20-questions.png)

*The 20 questions in our Colab notebook, with the number of tokens each answer took.*

That check ran on the whole card. On 16 GiB with automatic fitting, the model also found the busiest day in a shuffled 60-day visitor log.

These questions only show that the model is not broken. We did not compare it with the full-size GLM-5.4.

## Fine-tuning it on the same machine

Retraining all 743 billion weights is far beyond one card. A LoRA is the cheap route. The model stays frozen, and we train a small set of extra numbers beside its attention layers. Ours had 69.7 million of them, one for every 10,000 or so in the model.

The job came from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets): read a bank customer’s message and pick what they want from 77 names, called intents. We trained on 1,232 messages and tested on 308 others. We also asked 200 general-knowledge questions from [MMLU](https://huggingface.co/datasets/cais/mmlu), to see if training did any harm.

Every message was sent like this, with all 77 names in the list:

```text
Which banking intent does this customer message express? Reply with
exactly one intent name from the list and nothing else.

Intents:
- card_arrival
- card_linking
- exchange_rate
  ... 74 more

Message: What do i have to do to change my name?
```

GLM-5.4 can think before it answers. We turned that off, both before and after training, so it had to answer straight away. Only the exact name counted as right.

**Pass mark, set before the run:** the banking score rises by at least 5 points, and by more than luck would usually give (p below 0.05). The general-knowledge score falls by no more than 3 points.

Training has to split the model in another way. llama.cpp let the processor run the experts in RAM. Here the GPU does all the work, so whole layers wait in RAM and are copied over when needed.

<figure class="figure wide" data-glm="layers">
<p class="chart-title">47 of the 78 layers wait in RAM and visit the GPU in turn</p>
<p class="key"><span><i class="gradient"></i>Always on the GPU</span> <span><i class="forecaster"></i>Always on the GPU, run twice</span> <span><i class="waits"></i>Waits in RAM, visits the GPU</span></p>
<p class="strip" aria-hidden="true"><i class="stays"></i><i class="stays"></i><i class="stays"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="twice"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i><i class="visits"></i></p>
<p class="ends" aria-hidden="true"><span>Layer 0</span><span>Layer 77</span></p>
<div class="two">
<div>
<p class="chart-title">GPU, 96 GB card</p>
<p class="small">75 GiB in use once loaded</p>
<ul class="rows">
<li><span>Layers 0–2</span> <span>always here</span></li>
<li><span>Layers 3–25</span> <span>visiting</span></li>
<li><span>Layers 26–53</span> <span>always here, run twice</span></li>
<li><span>Layers 54–77</span> <span>visiting</span></li>
<li><span>Output</span> <span>always here</span></li>
</ul>
</div>
<div>
<p class="chart-title">Computer RAM, 176 GiB</p>
<p class="small">107 GiB holds these layers</p>
<ul class="rows">
<li><span>Layers 3–25</span> <span>23 layers</span></li>
<li><span>Layers 54–77</span> <span>24 layers</span></li>
</ul>
<p class="small">Each layer is copied in when its turn comes.</p>
</div>
</div>
<figcaption>Where the 78 layers sat on the Colab G4 while we trained.</figcaption>
</figure>

The middle layers stay on the GPU. GLM-5.4 runs them twice in each pass, and the tool that copies layers over expects to see each one only once.

## Teaching Unsloth a new model

[Unsloth](https://github.com/unslothai/unsloth) can train a LoRA straight on a compressed file in GGUF, the format llama.cpp uses. But it did not know GLM-5.4. We wrote a 196-line add-on for it, based on two open pull requests, one in [Transformers](https://github.com/huggingface/transformers/pull/52355) and one in [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35707). The full add-on is in the LoRA notebook linked at the end.

Much of it is a list that matches the names in the file to the names in the model:

```python
R(r"\.attn_q_a\.", ".self_attn.q_a_proj."),
R(r"\.attn_kv_a_mqa\.", ".self_attn.kv_a_proj_with_mqa."),
R(r"\.ffn_down_exps\.weight", ".mlp.experts.down_proj"),
```

Two problems were harder to spot.

### Gradients that were quietly wrong

When GLM-5.4 runs layers 26 to 53 for the second time, it reads results from the first time. To save memory, Unsloth throws results away and works them out again later. Its default way of doing that lost the link between the two passes.

Nothing crashed. But on a tiny test model, the gradients, which tell training what to change, came out wrong. The fix is to ask for PyTorch’s other method, which keeps the link:

```python
from unsloth.models import vision
vision._NON_REENTRANT_GC_MODEL_TYPES += ("glm_loop",)
```

With that line in, they were within 0.3% of the right ones.

### A compiler that got stuck

Our first real run loaded the model for 11 minutes, then did nothing. The GPU sat at 0% for almost five minutes before we stopped it. A trace of the stuck program showed PyTorch’s compiler working on GLM-5.4’s sparse attention.

![Stack trace from the stalled run, ending in GlmLoopIndexer.forward and GlmLoopAttention_forward](./743b-model-one-colab-gpu/stalled-compiler.png)

*Where the first run was stuck: PyTorch’s compiler, inside GLM-5.4’s GlmLoopIndexer.*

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

![Terminal log: the loaded model answers five short prompts, then three try-out training steps take 14.6 to 17.8 seconds each](./743b-model-one-colab-gpu/model-loaded.png)

*The real model, loaded on Colab. It answers a few prompts, then does three timed training steps before the real run starts.*

## Before and after

It passed. The banking score went from 76% to 87%, and general knowledge did not drop.

<figure class="figure wide" data-glm="score">
<p class="chart-title">The banking score rose 11 points and general knowledge did not fall</p>
<p class="key"><span>Share answered correctly.</span> <span><i class="open"></i>Before training</span> <span><i class="gradient"></i>After</span> <span><i class="dash"></i>Pass mark or lowest allowed</span></p>
<ul class="dots">
<li class="hot"><p>Bank messages <span class="small">235 of 308 before, 269 of 308 after</span></p><p class="says">pass mark 81.3%</p><div class="scale"><s style="left:45.19%"></s><u style="left:25.19%;width:44.16%"></u><i class="from" style="left:25.19%"><em>76.3%</em></i><i style="left:69.35%"><em>87.3%</em></i></div></li>
<li><p>General knowledge <span class="small">170 of 200 before, 180 of 200 after</span></p><p class="says">lowest allowed 82.0%</p><div class="scale"><s style="left:48%"></s><u style="left:60%;width:20%"></u><i class="from" style="left:60%"><em>85.0%</em></i><i style="left:80%"><em>90.0%</em></i></div></li>
</ul>
<p class="axis" aria-hidden="true"><span>70%</span><span>75%</span><span>80%</span><span>85%</span><span>90%</span><span>95%</span></p>
<figcaption>The same questions before and after training, 24 December 2026.</figcaption>
</figure>

Of the 308 bank messages, training fixed 40 and broke 6. A gap that lopsided would almost never happen by chance (p = 0.0000003). The real gain is probably between 7 and 15 points.

The general-knowledge score rose too (p = 0.02). We did not expect that and can’t explain it. Those questions were only there to check for harm, so we don’t count the rise as an improvement.

Mostly, the model learned where this dataset draws its lines. Its old answer was usually a neighbouring intent, not a wild guess. The last row is one that training broke.

| Message | Right answer | Before | After |
| --- | --- | --- | --- |
| Can I get paid in another currency? | `receiving_money` | `fiat_currency_support` | right |
| What do you need to verify my identity? | `verify_my_identity` | `why_verify_identity` | right |
| I broke my card | `card_not_working` | `lost_or_stolen_card` | right |
| I want to order a card. Where do you deliver to? | `order_physical_card` | right | `card_arrival` |

Training took 43 minutes, at about 17 seconds a step. With loading and scoring, the whole run took 80 minutes. The card had up to 89 GiB in use.

![Terminal log of training steps 5 to 60 of 154 with loss and seconds per step, and the GPU at 100 percent](./743b-model-one-colab-gpu/training-steps.png)

*The score before training (235 of 308), then the first 60 of 154 training steps.*

<figure class="figure wide" data-glm="loss">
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

Then we sent the same 308 bank messages again. The model got 77% right with the LoRA off and 88% with it on, and almost every answer matched the Unsloth run. Keep thinking off here too, because that is how the LoRA was trained.

![Colab log of the llama.cpp check: 271 of 308 right with the adapter on, 238 of 308 with it off](./743b-model-one-colab-gpu/llama-cpp-check.png)

*The llama.cpp check on Colab. “After” is with the LoRA on, with 271 of 308 right. “Before” is with it off, with 238.*

## What it would cost to host

A LoRA only works on top of its full model, so you would have to host all 185 GB. We priced a 96 GB card, because that is what we ran ours on. It also needs 85 to 162 GiB of RAM, depending on how you fill the card. We have not tried any of these hosts. Prices are from 24 December 2026.

| Host | Price per hour | Left on all month |
| --- | --- | --- |
| [Vast.ai](https://computeprices.com/providers/vast/gpus/rtx-pro-6000), a marketplace (check the RAM of each offer) | $1.00 to $1.59 | $730 to $1,160 |
| [RunPod](https://www.runpod.io/pricing), with 188 GB of RAM | $2.69 | about $1,960 |
| [Modal](https://modal.com/pricing), billed only while it runs | about $5.40 with 16 cores and 162 GiB of RAM | about $4,000 |

RunPod’s machine has 16 virtual processor cores. Colab’s 24 real cores count as 48 virtual ones, so we would expect RunPod to be slower than our numbers. Keeping the 185 GB file there costs about $17 a month more.

Loading the model takes around 10 minutes, so it can’t start up fresh for each request. Renting by the hour is fine for a demo you switch on for an hour or two. For a real product, train the same kind of LoRA on a smaller model. Fireworks, for example, [hosts LoRAs with no idle charge](https://docs.fireworks.ai/serverless/specialized-model-inference/overview) on a short list of models. GLM 5.3 Flash is on that list and GLM-5.4 is not.

## What we can’t say yet

- **We never used a real 16 GB card.** We filled a 96 GB card until 16 GiB was free. A real one usually has a little less. Automatic fitting checks first, so it should adapt. The hand-tuned command had only 0.2 GiB to spare, so it may not start. A real card is also slower.
- **We kept the context short.** Every 16 GiB run was limited to 4,096 tokens, for the question and the answer together.
- **The processor was a server chip.** It was an AMD EPYC with 24 cores and fast server memory. A desktop will probably be slower.
- **The low-RAM test was simulated too.** We filled most of the server’s RAM and used Colab’s slow disk. A fast SSD should do better.
- **The quality check was light.** It shows the model works, not how much it lost by being compressed.
- **The GLM-5.4 code isn’t final.** The llama.cpp and Transformers support we used was still waiting to be merged, so results may change.
- **We turned the model’s thinking off for the before and after test.** With it on, the untrained model might have scored higher.
- **We did one training run on one task.** Banking77 is public, so GLM-5.4 may have seen some of it before.
- **We scored the LoRA on the whole 96 GB card only.** We have not tried it with the card cut down to 16 GiB.
- **We didn’t try the cheaper options.** Putting a few examples in the prompt, or training a smaller model, might do the same job. Try both before renting a card this big.

## Run it yourself

You need a Colab G4 machine. Allow about 25 minutes to build, download and load the model, then about 80 minutes for the LoRA run.

- [The notebook as we ran it](https://colab.research.google.com/drive/18xJjKlvZFNuMjSAylKUVpUrA7CKV4glj), with its output. Cells 1 to 11 are the 16 GB test, and the LoRA section follows.
- [A LoRA-only notebook](https://colab.research.google.com/drive/1836LZJ0vuU5j1Xzv6Pj4pnTMUBt2q9Bt) with the same training code, including the add-on. It leaves out the llama.cpp check, and we have not run this copy from start to finish.
