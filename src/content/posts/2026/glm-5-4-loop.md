---
title: "What does the loop in GLM-5.4 actually do?"
searchTitle: "GLM-5.4’s looped transformer: what the loop really does"
description: "GLM-5.4 runs 28 of its layers twice. More passes helped a compressed copy with short work in its head, not with facts. One win held at one exact setting."
date: 2026-12-25T03:30:00Z
updated: 2026-12-27
topic: models
cover:
  idea: "Run the same layers again"
  motif: again
  ground: deep
tags: ["GLM-5.4", "looped transformer", "recurrent depth", "chain of thought", "Elon Musk", "mixture of experts", "PyTorch", "Google Colab", "interpretability", "implicit reasoning", "llama.cpp"]
---

**We sent a heavily compressed copy of GLM-5.4 round its loop four times instead of two. It got better at short problems that it solves in its head. It knew no more facts.** GLM-5.4 is a language model from Z.ai, a stack of 78 layers that text goes through one after another. It sends the text through the middle 28 twice, and each trip through those 28 is a **pass**. We took passes away and added some. We also changed the **gates**, which decide how much of each pass to keep. Our copy squeezes the model to about 2 bits per number, which does some damage. An extra pass may partly repair it, so the full model may gain less, or nothing. We ran it three times: the main questions, then other gate settings, then a close look at the best one.

- **Four passes instead of two.** It gets 95% of one-step sums right in its head, up from 64%, and does better on short trails like “h = k, k = 7, what is h?”, new ones included. On facts, exam questions and ordinary text, almost nothing changed. You get a third to a half of the gain on sums without an extra pass, by giving every token the same gates.
- **A win at one exact spot.** Let every **token** (a word or a piece of one) keep exactly 5% of the first pass, and two passes nearly match three: 91% against 94%, in a later run with more one-step sums. It came back every time we asked. But at 4% the score is 24%, and on two-step sums 5% does harm.
- **One pass instead of two.** With a wider gate it still gets about two thirds of our facts right, against 84% with two. With the gate still set for two passes it gets only 29%, so most of that drop comes from the gate, not the missing pass. One-step sums are lost at every setting. It was trained with two passes, so this says nothing about a model built without a loop.
- **Two passes, and room to write.** On sums with eight steps, extra passes did nothing: it gets 3 of 40 right with two and with four. When it writes the steps down, it gets 39.

[](#fig-try) holds the answers that our copy gave to 360 of our questions. Set the passes to one, raise them to four, and watch the squares. The bar for facts stops growing after two.

<figure class="figure" id="fig-try" data-demo="loop">
<p class="sentence">Start with 8. Multiply by 9.</p>
<p class="small">Only the last digit of the result counts, so the answer is 2.</p>
<table>
<thead><tr><th scope="col">Passes</th><th scope="col">1</th><th scope="col">2</th><th scope="col">3</th><th scope="col">4</th></tr></thead>
<tbody>
<tr><th scope="row">It said</th><td>8</td><td>8</td><td>2</td><td>2</td></tr>
<tr><th scope="row">One-step sums right</th><td>5%</td><td>64%</td><td>88%</td><td>95%</td></tr>
<tr><th scope="row">Facts right</th><td>29%</td><td>84%</td><td>84%</td><td>84%</td></tr>
</tbody>
</table>
<figcaption>Recorded answers of our compressed copy, which had to answer with one digit and write nothing first. With one pass, the gate is still set for two; a wider one gets about two thirds of the facts. Only 86 of the sums are different, and a repeated one can get another answer, probably because of rounding. So trust the totals.</figcaption>
</figure>

<h2 class="bare">If you have two minutes</h2>

[](#table-short) has the whole story.

| Idea | The question | The short answer |
| --- | --- | --- |
| **Layer** | What does one layer do to a token? | It adds a change to a long list of numbers. The list keeps its length, so any layer can follow any other |
| **Loop** | How do you run more layers without storing more? | Use the same 28 again. GLM-5.4 stores 78 layers and makes 106 layer runs |
| **Gate** | How much of a pass should be kept? | One share for each token, set before the pass runs. On average 10% of the first pass and 53% of the second. The first still counts: it asks for a change 12 times the token’s size, so even a tenth outweighs the token |
| **Step** | What does one more pass buy? | In our toy, one more look-up for each of the two passes it trained with. A third works only some of the time, a fourth adds nothing. In GLM-5.4 it isn’t simply one more step: extra passes help most with one-step sums, and not with eight-step ones |
| **A pass less** | Does GLM-5.4 need its second pass? | For sums, yes: without it they are lost at every gate setting. Cutting 14 of the layers after the loop loses them too, so the loop doesn’t do them alone. With a wider gate, one pass still gets about two thirds of the facts, against 84%. A model built without a loop is another matter |
| **A pass more** | Do a third and a fourth help? | At one-step sums, a lot: 64%, 88%, 95% for two, three and four passes. At short trails too. At facts, no: the second pass finishes bringing them out, and a third finds nothing more in the same weights. The full model may gain less than our compressed copy, or nothing |
| **Frozen gates** | Does every token need its own setting? | On ordinary text, hardly: the same two settings for all of them cost 0.2 points. On one-step sums they even lift the score from 64% to 76% (four passes: 95%), though that may hang on the exact setting |
| **A lucky spot** | Can a better gate replace the extra pass? | It looked like it, every time we asked: with 5% of the first pass, two passes got 91% of the one-step sums, and three got 94%. But 4% got 24%, and on two-step sums 5% cost 27 points. With the same gates on both sides, four passes still beat two on one-step sums and trails |
| **Writing** | What if it may write the steps down? | 39 of 40 long sums right, against 3 in its head. Every written token is a new trip through all the layers |

*Table: What the loop is, and what happened when we changed it. {#table-short}*

If you know a part, read the **Say it** line at its end and move on.

## <span id="how-the-loop-works"></span>A layer edits a list of numbers

Inside a language model, a token is a list of numbers. In GLM-5.4 the list has 6,144 of them. A **layer** reads the list, works out a change and adds it. After the last layer, the model compares the list with one list for each word it knows, and the best match is its guess for the next word.

Here is all of that with three numbers. The text is “the cat sat on the”, and the next word is either “mat” or “moon”.

```python
def says(x, words={'mat': [0., 2., 1.], 'moon': [1., 0., 1.]}):
    return {w: (x @ torch.tensor(v)).item() for w, v in words.items()}

x = torch.tensor([2., -1., 4.])              # one token
print(x.tolist(), says(x))
for change in ([1., 0., -2.], [0., 3., 0.]):     # what two layers want to add
    x = x + torch.tensor(change)
    print(x.tolist(), says(x))
```

```text
[2.0, -1.0, 4.0] {'mat': 2.0, 'moon': 6.0}
[3.0, -1.0, 2.0] {'mat': 0.0, 'moon': 5.0}
[3.0, 2.0, 2.0] {'mat': 6.0, 'moon': 5.0}
```

`@` multiplies two lists number by number and adds up. At first the token fits “moon” better, 6 against 2. Two small changes later it fits “mat”, 6 against 5. We made these numbers up, but a real layer works the same way.

(To find its change, a layer also looks back at the tokens before this one. That is **attention**, and [another post builds it from scratch](/posts/2026/rnn-to-moe.html#attention-keeps-every-note).)

Three numbers go in, and three come out. So any layer can follow any other. A layer can even follow itself.

**Say it:** a layer reads a list of numbers and adds a change to it. What comes out has the same shape as what went in.

## <span id="why-look-at-this-now"></span>A loop runs the same layers again

Harder questions take more steps of work, and the plain way to get more steps is a taller stack. But each new layer brings its own weights, the numbers a model learns in training, and they all have to sit in memory. The text part of GLM-5.4 already has 743 billion.

The other way is to use some of the layers again. These are GLM-5.4’s layers, by number:

```python
first, middle, last = range(0, 26), range(26, 54), range(54, 78)
run = [*first, *middle, *middle, *last]
print(len(set(run)), 'layers stored,', len(run), 'layer runs')
```

```text
78 layers stored, 106 layer runs
```

A model with such a loop is called a **looped transformer**. [](#fig-trip) follows one token through this one.

<figure class="figure" id="fig-trip" data-draw="loop/trip">
<figcaption>One token’s trip through GLM-5.4. The gates are averages over 102,200 tokens of text. The next section explains them.</figcaption>
</figure>

The loop saves memory, not time. The weights are stored once, but the second pass is as much work as 28 more layers.

The idea is from 2018, and [our post on RNNs tells where it came from](/posts/2026/rnn-to-moe.html#a-looped-transformer-goes-round-again). Large models have now picked it up. On 22 December, Elon Musk [wrote on X](https://x.com/elonmusk/status/2135246488980639990) that a looped model with 1.8 trillion weights would finish training that week. GLM-5.4’s weights came out a day later, so its loop is one we can open up.

**Say it:** a loop gives a model more layers to run without more layers to store. It pays in time.

## A gate says how much to keep

Should the token keep everything a pass comes up with? In GLM-5.4 the first pass works out a change about 12 times the size of the token’s own numbers, and the second about 7 times. Added in full, either would drown what was there. So each pass has a gate: one number between 0% and 100% for each token, which says how much of the change to keep.

```python
x      = torch.tensor([2., -1., 4.])         # the token before the pass
change = torch.tensor([10., 20., -30.])      # what the layers want to add
for share in (0.10, 0.53, 1.00):
    print(share, [round(v, 1) for v in (x + share * change).tolist()])
```

```text
0.1 [3.0, 1.0, 1.0]
0.53 [7.3, 9.6, -11.9]
1.0 [12.0, 19.0, -26.0]
```

At 10% the change is about as big as the token itself, so both still count. At 100% hardly anything of 2, −1, 4 is left. [](#fig-gate) shows the same step in GLM-5.4.

<figure class="figure" id="fig-gate" data-draw="loop/gate">
<figcaption>What a gate does on the first pass: a share of the layers’ change is added to the numbers the token came in with. Even a tenth of that change is slightly bigger than the token.</figcaption>
</figure>

Where does the share come from? The gate multiplies the token’s 6,144 numbers by 6,144 weights of its own, adds them up with one more number, and squeezes the total to between 0 and 1. That makes 6,145 numbers for a gate and 12,290 for both. It is all that the loop adds to a model of 743 billion.

The gate reads the token *before* the pass, and never sees what the layers came up with. It is like a volume knob that you set before the music starts. It can turn a pass down, but it can’t hear that this one went wrong and throw it away.

**Say it:** a gate decides how much of a pass a token keeps. It decides before the pass has run.

## <span id="one-pass-one-more-step"></span>Each step waits for the one before

What can a second trip through the same layers do that the first couldn’t?

Look up cars in the index of an old book. It says “see Vehicles”. Under Vehicles it says “see Transport”, and under Transport there is a page number. That is three look-ups. You can’t do them at the same time, because you don’t know where the second one goes until the first is done. Now look up something the book doesn’t have. [](#fig-index) puts the two side by side.

<figure class="figure" id="fig-index" data-draw="loop/index">
<figcaption>One look per pass, always in the same index. Cars needs three looks. Zeppelins gets the same answer however often you look.</figcaption>
</figure>

A token in a model is in the same position. Give it a page with the lines h = H, H = S and S = 7, and ask what h is. Within one layer it can search all the lines at once, but only for something it already has. It has h, so it finds the first line. It can’t search for H before it has read that line. So every step needs another layer that comes after, or another pass.

The 28 layers in one pass of GLM-5.4 have room for many steps. Yet with two passes, it follows three links only half the time, and we don’t know why.

### <span id="a-loop-for-a-laptop"></span>A loop you can train on a laptop

We built a model small enough to see this happen. Its loop is a single layer, which it runs twice, with a gate for each pass. In all it has 45,000 weights. This is its core:

```python
for p in range(passes):
    gate = self.gates[min(p, 1)]          # there are only two
    share = gate(x).sigmoid()             # set before the pass
    if fixed: share = fixed[min(p, 1)]    # for later: the same for every token
    change = self.block(x) - x            # the same block every time
    x = x + share * change
```

`self.block` is that one layer, of the usual transformer kind, and `sigmoid` does the squeezing to between 0 and 1. Every pass after the second uses the second gate again. The toy learns to answer two kinds of question.

- **Links.** A page has 15 lines in random order, such as h = k and k = 7. They form three trails, and each ends in a digit. Which digit does h lead to? In training we only ask about letters that are one or two links from their digit.
- **Books.** 250 books stand on ten shelves, numbered 0 to 9. Which shelf is book 37 on? The page doesn’t say. In training we tell it the shelf of 200 books, again and again. The other 50 never come up.

Like GLM-5.4, it is trained with two passes. Then we change the number of passes and ask 2,000 new questions of each kind. [](#fig-toy) has the scores.

<figure class="figure" id="fig-toy" data-loop="toy">
<p class="chart-title">What the toy gets right, in %, by how many passes it makes</p>
<div class="strips" style="--n:6;--name:9.5rem">
<div class="head"><p></p><div class="cells"><i>1 link</i><i>2 links</i><i>3 links</i><i>4 links</i><i>books told</i><i>other books</i></div></div>
<div><p>One pass</p><div class="cells" role="img" aria-label="One pass. 1 link: 100%, 2 links: 12%, 3 links: 11%, 4 links: 11%, books it was told: 100%, books it was never told: 13%"><i style="--v:1.00">100</i><i style="--v:0.12">12</i><i style="--v:0.11">11</i><i style="--v:0.11">11</i><i style="--v:1.00">100</i><i style="--v:0.13">13</i></div></div>
<div><p>Two passes, as trained</p><div class="cells" role="img" aria-label="Two passes, as trained. 1 link: 100%, 2 links: 100%, 3 links: 21%, 4 links: 19%, books it was told: 100%, books it was never told: 12%"><i style="--v:1.00">100</i><i style="--v:1.00">100</i><i style="--v:0.21">21</i><i style="--v:0.19">19</i><i style="--v:1.00">100</i><i style="--v:0.12">12</i></div></div>
<div><p>Three passes</p><div class="cells" role="img" aria-label="Three passes. 1 link: 100%, 2 links: 100%, 3 links: 55%, 4 links: 25%, books it was told: 100%, books it was never told: 10%"><i style="--v:1.00">100</i><i style="--v:1.00">100</i><i style="--v:0.55">55</i><i style="--v:0.25">25</i><i style="--v:1.00">100</i><i style="--v:0.10">10</i></div></div>
<div><p>Four passes</p><div class="cells" role="img" aria-label="Four passes. 1 link: 98%, 2 links: 99%, 3 links: 50%, 4 links: 25%, books it was told: 99%, books it was never told: 9%"><i style="--v:0.98">98</i><i style="--v:0.99">99</i><i style="--v:0.50">50</i><i style="--v:0.25">25</i><i style="--v:0.99">99</i><i style="--v:0.09">9</i></div></div>
<div><p>Eight passes</p><div class="cells" role="img" aria-label="Eight passes. 1 link: 73%, 2 links: 79%, 3 links: 36%, 4 links: 21%, books it was told: 81%, books it was never told: 8%"><i style="--v:0.73">73</i><i style="--v:0.79">79</i><i style="--v:0.36">36</i><i style="--v:0.21">21</i><i style="--v:0.81">81</i><i style="--v:0.08">8</i></div></div>
</div>
<figcaption>2,000 questions of each kind, the average of five toys with different random starts. A page has only three digits on it, so a lucky guess is right 33% of the time for the links. For the books it is 10%. On trails too long for it, the toy often names a digit that isn’t on the page, so it can score below that.</figcaption>
</figure>

Read the columns for links first. With one pass the toy follows one link. With two it follows two. The third pass is one it never made in training, on trails longer than any it was trained on, and it still gets 55% of them right (51% to 62% in the five runs), where a lucky guess gets 33%. The fourth pass adds nothing. By the eighth even the easy questions suffer, because every pass changes the token and nothing tells the loop that it is done.

Now the books. The ones it was told, it knows after a single pass. The ones it was never told stay at a blind guess, which is 10%. A shelf number is either in the weights or it isn’t, and every pass reads the same weights.

[](#fig-look) runs this toy in your browser. Each pass marks the line it looks at. It starts with three links and two passes, one too few. Add the third pass. Then ask about a book it never saw.

<figure class="figure" id="fig-look" data-demo="loop:toy">
<p class="sentence">What digit is h?</p>
<ol class="page"><li>q = m</li><li>p = 9</li><li>c = a</li><li>o = c</li><li class="seen" style="--share:0.97">h = d<span>pass 1</span></li><li>m = u</li><li>u = b</li><li>w = h</li><li>y = 4</li><li>a = x</li><li>n = 0</li><li class="seen" style="--share:0.93">d = n<span>pass 2</span></li><li>b = y</li><li>i = w</li><li>x = p</li></ol>
<p class="path">Looked at: h = d, d = n.</p>
<p class="verdict">It says 1. The answer is 0, one more link away.</p>
<figcaption>The toy itself, with one of the five sets of weights behind the scores above. A line is marked when a pass gives it at least 40% of its attention. The score under it is worked out in your browser, on 200 pages the toy has never seen.</figcaption>
</figure>

The toy shows how a loop can work. It doesn’t show that GLM-5.4 works that way, and in two places we know that it doesn’t.

- **The toy keeps its facts when a pass goes missing.** It reads a shelf straight off its weights, so the first pass finishes the job. GLM-5.4 loses some of its facts at every gate setting we tried.
- **The toy’s gates look closely.** Its first gate goes from 5% to 94%, depending on the token. With both frozen at their averages, three passes get only 39% of the trails of three links, close to a lucky guess. In GLM-5.4 the first gate hardly moves.

**Say it:** some questions need the result of one step before the next can start. In our toy, each of the two passes it trained with makes one more such step. A pass reads the same weights, so it brings no new facts.

## <span id="what-happens-without-the-second-pass"></span><span id="glm-54-cant-do-without-its-second-pass"></span>Without its second pass it can’t do sums

First we took the second pass away. We gave the model 200 texts: encyclopedia articles in English and Chinese, new research abstracts, Python code and worked maths. At every token we checked whether its first guess for the next one was right. [](#fig-changes) compares the versions of the loop.

<figure class="figure" id="fig-changes" data-loop="changes">
<p class="chart-title">How often the first guess for the next token is right</p>
<p class="key"><span><i class="gradient"></i>as built</span> <span><i class="change"></i>loop changed</span></p>
<ul class="bars ">
<li><p>Two passes, as built</p><p class="value">64.3%</p><div class="track"><s style="left:80.34%"></s><i class="gradient" style="left:0.00%;width:80.34%"></i></div></li>
<li><p>Only one pass</p><p class="value">50.5%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:63.09%"></i></div></li>
<li><p>One pass, with its gate fully open</p><p class="value">56.7%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:70.85%"></i></div></li>
<li><p>Second pass can’t see its own notes</p><p class="value">62.0%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:77.47%"></i></div></li>
<li><p>Same two gate settings for every token</p><p class="value">64.1%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:80.07%"></i></div></li>
<li><p>A third pass added</p><p class="value">64.6%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:80.75%"></i></div></li>
<li><p>A fourth pass added</p><p class="value">64.3%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:80.42%"></i></div></li>
</ul>
<figcaption>200 texts of 512 tokens, 102,200 guesses for each bar. The dashed line marks two passes, as GLM-5.4 is built.</figcaption>
</figure>

One pass instead of two costs 14 points, and every one of the 200 texts got worse. But part of that is our own doing. We left the gate as it was, and it lets only about a tenth of that one pass through, because the model expects another. In the second run, the one about gates, we tried five other settings. The best on ordinary text keeps 40%, and wins back about half of the loss: 57% of first guesses right, against 50% as built and 64% with two passes.

Then we asked it questions, all to be answered with a single letter or digit. [](#table-damage) sets the missing pass beside another kind of damage that costs about as much on ordinary text: leaving out 14 of the 24 layers that come after the loop (15 points, against 14).

<figure class="figure tabular" id="table-damage" data-loop="damage">
<table class="full">
<thead><tr><th scope="col">Share right</th><th scope="col">Two passes, as built</th><th scope="col">Blind guess</th><th scope="col">One pass, gate fully open</th><th scope="col">One pass, gate as built</th><th scope="col">14 later layers cut</th></tr></thead>
<tbody>
<tr><th scope="row">Facts</th><td>84%</td><td>10%</td><td>67%</td><td>29%</td><td>80%</td></tr>
<tr><th scope="row">Exam questions, knowledge</th><td>76%</td><td>about 10%</td><td>53%</td><td>31%</td><td>69%</td></tr>
<tr><th scope="row">Exam questions, calculation</th><td>53%</td><td>about 10%</td><td>31%</td><td>21%</td><td>40%</td></tr>
<tr><th scope="row">One link</th><td>99%</td><td>20%</td><td>92%</td><td>69%</td><td>99%</td></tr>
<tr><th scope="row">Two links</th><td>85%</td><td>20%</td><td>72%</td><td>22%</td><td>78%</td></tr>
<tr><th scope="row">Three links</th><td>51%</td><td>20%</td><td>38%</td><td>13%</td><td>43%</td></tr>
<tr><th scope="row">One-step sums</th><td>64%</td><td>10%</td><td>4%</td><td>5%</td><td>8%</td></tr>
</tbody>
</table>
<figcaption>What is left after each kind of damage. 500 facts from PopQA, 1,210 exam questions from MMLU-Pro, and 120 questions in each of the last four rows. We took the likeliest letter or digit, even when the model hardly wanted to write one. For the links, a blind guess picks one of the five digits on the page.</figcaption>
</figure>

Without the later layers, the model still knows most of its facts and still follows links, but it can no longer do sums. So the loop isn’t the only part that sums need.

Now the missing pass. With the gate as built, 29% of the facts are left. With the gate open it is 67%, and in the second run every setting from 40% up gave 66 to 69%. So most of that drop comes from the gate, not from the missing pass. The sums stay lost: 3 to 6% at all six settings, where a blind guess gets 10%.

The lost facts are still in the weights, because we changed none. But GLM-5.4 learned to hand over a half-finished result after the first pass, and we cut it off there. So this shows how much it relies on its second pass, not that a looped model beats a normal one of the same size.

**Say it:** the first pass leaves the work half done, because the model has always had a second one. A gate set for two passes makes one pass look worse than it is.

## <span id="what-happens-with-extra-passes"></span><span id="extra-passes-help-with-one-step-sums"></span>Extra passes help with short work

The loop can also run three, four or eight times. The model has only two gates, so like the toy it uses the second one again for every extra pass. That gate opens less each time: 53% on the second pass, about 20% on the third and 19% on the fourth. So an added pass changes a token far less than the second one does.

We asked our copy 3,630 questions. It couldn’t write anything first, so any working had to happen inside the layers. The simplest ones need a single step:

> Start with 8. Multiply by 9. What digit do you end with?

Only the last digit counts, so the answer is 2. With two passes, our 2-bit copy gets 77 of 120 such sums right. When it is wrong, it usually hands back the number it started with, here 8, as if it had read the question and never done the sum. [](#fig-stopped) shows what more passes do about that.

<figure class="figure" id="fig-stopped" data-loop="stopped">
<p class="chart-title">One-step sums: does the model do the step, or hand back the number it started with?</p>
<p class="key"><span><i class="gradient"></i>right</span> <span><i class="lost"></i>gives back the starting number</span> <span><i class="other"></i>another wrong digit</span></p>
<ul class="bars">
<li><p>One pass</p><p class="value">6 right</p><div class="track split" role="img" aria-label="6 right, 90 gave back the starting number, 24 another wrong digit"><i class="gradient" style="left:0.00%;width:5.00%"></i><i class="lost" style="left:5.00%;width:75.00%"></i><i class="other" style="left:80.00%;width:20.00%"></i></div></li>
<li><p>Two passes <span class="small">as built</span></p><p class="value">77 right</p><div class="track split" role="img" aria-label="77 right, 33 gave back the starting number, 10 another wrong digit"><i class="gradient" style="left:0.00%;width:64.17%"></i><i class="lost" style="left:64.17%;width:27.50%"></i><i class="other" style="left:91.67%;width:8.33%"></i></div></li>
<li><p>Three passes</p><p class="value">106 right</p><div class="track split" role="img" aria-label="106 right, 7 gave back the starting number, 7 another wrong digit"><i class="gradient" style="left:0.00%;width:88.33%"></i><i class="lost" style="left:88.33%;width:5.83%"></i><i class="other" style="left:94.17%;width:5.83%"></i></div></li>
<li><p>Four passes</p><p class="value">114 right</p><div class="track split" role="img" aria-label="114 right, 2 gave back the starting number, 4 another wrong digit"><i class="gradient" style="left:0.00%;width:95.00%"></i><i class="lost" style="left:95.00%;width:1.67%"></i><i class="other" style="left:96.67%;width:3.33%"></i></div></li>
<li><p>Six passes</p><p class="value">116 right</p><div class="track split" role="img" aria-label="116 right, 2 gave back the starting number, 2 another wrong digit"><i class="gradient" style="left:0.00%;width:96.67%"></i><i class="lost" style="left:96.67%;width:1.67%"></i><i class="other" style="left:98.33%;width:1.67%"></i></div></li>
<li><p>Eight passes</p><p class="value">118 right</p><div class="track split" role="img" aria-label="118 right, 2 gave back the starting number, 0 another wrong digit"><i class="gradient" style="left:0.00%;width:98.33%"></i><i class="lost" style="left:98.33%;width:1.67%"></i></div></li>
</ul>
<figcaption>120 questions like the one above, 86 of them different. No written working allowed. With two passes and frozen gates it gets 91.</figcaption>
</figure>

Going from two passes to four turned 37 wrong answers into right ones, and lost none. A third to a half of that gain needs no extra pass, as the next section shows.

Links are harder. Each question shows 40 lines in random order, as in [](#fig-trail).

<figure class="figure" id="fig-trail" data-draw="loop/trail">
<figcaption>A question of the kind we asked. The three lines that matter are marked here; the model has to find them itself. The other lines belong to the rest of this trail and to four others.</figcaption>
</figure>

With four passes instead of two, the model gets better at trails of two links (85% to 97.5%) and of three (51% to 66%), and new trails in both later runs gained about as much. With four links or more it hardly moves (129 and 136 of 600). Two-step sums are about as easy for it as one-step sums, and gain less: from 73% to 82%, and only 4 and 6 points in the later runs, which luck could explain. Sums of five steps or more stay close to guessing.

So here a pass isn’t simply one more step. If it were, longer problems would gain too, and one-step sums wouldn’t gain most. An extra pass seems to help it finish short work, and we don’t know how.

### <span id="what-it-knows-doesnt-move"></span>What it knows hardly moves

[](#fig-passes) puts the questions about knowledge next to the ones that need steps.

<figure class="figure" id="fig-passes" data-loop="passes">
<p class="chart-title">What each extra pass changes</p>
<div class="two">
<div>
<p class="chart-title">What it knows</p>
<p class="small">Facts, and exam questions that need knowledge</p>
<div class="lines named" role="img" aria-label="What it knows: share right with one to eight passes">
<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100M0 75.00H100M0 50.00H100M0 25.00H100M0 0.00H100"/><path class="c" d="M14.29 0V100"/><path class="a" d="M0.00 70.80L14.29 15.80L28.57 15.60L42.86 16.00L57.14 18.00L71.43 19.00L100.00 20.00"/><path class="b" d="M0.00 69.09L14.29 24.24L28.57 25.00L42.86 24.85L57.14 24.39L71.43 24.70L100.00 26.67"/></svg>
<i class="a" style="left:0.00%;top:70.80%"></i><i class="a" style="left:14.29%;top:15.80%"></i><i class="a" style="left:28.57%;top:15.60%"></i><i class="a" style="left:42.86%;top:16.00%"></i><i class="a" style="left:57.14%;top:18.00%"></i><i class="a" style="left:71.43%;top:19.00%"></i><i class="a" style="left:100.00%;top:20.00%"></i><i class="b" style="left:0.00%;top:69.09%"></i><i class="b" style="left:14.29%;top:24.24%"></i><i class="b" style="left:28.57%;top:25.00%"></i><i class="b" style="left:42.86%;top:24.85%"></i><i class="b" style="left:57.14%;top:24.39%"></i><i class="b" style="left:71.43%;top:24.70%"></i><i class="b" style="left:100.00%;top:26.67%"></i><span class="y" style="top:100.00%">0%</span><span class="y" style="top:75.00%">25%</span><span class="y" style="top:50.00%">50%</span><span class="y" style="top:25.00%">75%</span><span class="y" style="top:0.00%">100%</span><span class="x" style="left:0.00%">1</span><span class="x" style="left:14.29%">2</span><span class="x" style="left:28.57%">3</span><span class="x" style="left:42.86%">4</span><span class="x" style="left:57.14%">5</span><span class="x" style="left:71.43%">6</span><span class="x" style="left:85.71%">7</span><span class="x" style="left:100.00%">8</span><span class="end" style="top:17.00%">Facts</span><span class="end" style="top:29.67%">Exam</span>
</div>
<p class="under" aria-hidden="true">passes</p>
</div>
<div>
<p class="chart-title">Working in steps</p>
<p class="small">Sums, links and calculation exams</p>
<div class="lines named" role="img" aria-label="Working in steps: share right with one to eight passes">
<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100M0 75.00H100M0 50.00H100M0 25.00H100M0 0.00H100"/><path class="c" d="M14.29 0V100"/><path class="a" d="M0.00 95.00L14.29 35.83L28.57 11.67L42.86 5.00L57.14 3.33L71.43 3.33L100.00 1.67"/><path class="b" d="M0.00 79.45L14.29 47.09L28.57 47.82L42.86 46.55L57.14 47.45L71.43 50.18L100.00 56.73"/><path class="d" d="M0.00 89.58L14.29 73.54L28.57 68.96L42.86 65.83L57.14 64.79L71.43 64.69L100.00 66.46"/><path class="e" d="M0.00 82.29L14.29 57.19L28.57 53.96L42.86 52.92L57.14 52.19L71.43 53.12L100.00 54.17"/></svg>
<i class="a" style="left:0.00%;top:95.00%"></i><i class="a" style="left:14.29%;top:35.83%"></i><i class="a" style="left:28.57%;top:11.67%"></i><i class="a" style="left:42.86%;top:5.00%"></i><i class="a" style="left:57.14%;top:3.33%"></i><i class="a" style="left:71.43%;top:3.33%"></i><i class="a" style="left:100.00%;top:1.67%"></i><i class="b" style="left:0.00%;top:79.45%"></i><i class="b" style="left:14.29%;top:47.09%"></i><i class="b" style="left:28.57%;top:47.82%"></i><i class="b" style="left:42.86%;top:46.55%"></i><i class="b" style="left:57.14%;top:47.45%"></i><i class="b" style="left:71.43%;top:50.18%"></i><i class="b" style="left:100.00%;top:56.73%"></i><i class="d" style="left:0.00%;top:89.58%"></i><i class="d" style="left:14.29%;top:73.54%"></i><i class="d" style="left:28.57%;top:68.96%"></i><i class="d" style="left:42.86%;top:65.83%"></i><i class="d" style="left:57.14%;top:64.79%"></i><i class="d" style="left:71.43%;top:64.69%"></i><i class="d" style="left:100.00%;top:66.46%"></i><i class="e" style="left:0.00%;top:82.29%"></i><i class="e" style="left:14.29%;top:57.19%"></i><i class="e" style="left:28.57%;top:53.96%"></i><i class="e" style="left:42.86%;top:52.92%"></i><i class="e" style="left:57.14%;top:52.19%"></i><i class="e" style="left:71.43%;top:53.12%"></i><i class="e" style="left:100.00%;top:54.17%"></i><span class="y" style="top:100.00%">0%</span><span class="y" style="top:75.00%">25%</span><span class="y" style="top:50.00%">50%</span><span class="y" style="top:25.00%">75%</span><span class="y" style="top:0.00%">100%</span><span class="x" style="left:0.00%">1</span><span class="x" style="left:14.29%">2</span><span class="x" style="left:28.57%">3</span><span class="x" style="left:42.86%">4</span><span class="x" style="left:57.14%">5</span><span class="x" style="left:71.43%">6</span><span class="x" style="left:85.71%">7</span><span class="x" style="left:100.00%">8</span><span class="end" style="top:1.67%">One-step sums</span><span class="end" style="top:51.57%">All links</span><span class="end" style="top:58.33%">Exam, calculation</span><span class="end" style="top:67.06%">All sums</span>
</div>
<p class="under" aria-hidden="true">passes</p>
</div>
</div>
<details class="numbers"><summary>See the numbers</summary>
<table>
<thead><tr><th scope="col"></th><th scope="col">Questions</th><th scope="col">One pass</th><th scope="col">Two</th><th scope="col">Three</th><th scope="col">Four</th><th scope="col">Five</th><th scope="col">Six</th><th scope="col">Eight</th></tr></thead>
<tbody>
<tr><th scope="row">Facts</th><td>500</td><td>29.2%</td><td>84.2%</td><td>84.4%</td><td>84.0%</td><td>82.0%</td><td>81.0%</td><td>80.0%</td></tr>
<tr><th scope="row">Exam questions, knowledge</th><td>660</td><td>30.9%</td><td>75.8%</td><td>75.0%</td><td>75.2%</td><td>75.6%</td><td>75.3%</td><td>73.3%</td></tr>
<tr><th scope="row">Exam questions, calculation</th><td>550</td><td>20.5%</td><td>52.9%</td><td>52.2%</td><td>53.5%</td><td>52.5%</td><td>49.8%</td><td>43.3%</td></tr>
<tr><th scope="row">One-step sums</th><td>120</td><td>5.0%</td><td>64.2%</td><td>88.3%</td><td>95.0%</td><td>96.7%</td><td>96.7%</td><td>98.3%</td></tr>
<tr><th scope="row">All sums</th><td>960</td><td>10.4%</td><td>26.5%</td><td>31.0%</td><td>34.2%</td><td>35.2%</td><td>35.3%</td><td>33.5%</td></tr>
<tr><th scope="row">All links</th><td>960</td><td>17.7%</td><td>42.8%</td><td>46.0%</td><td>47.1%</td><td>47.8%</td><td>46.9%</td><td>45.8%</td></tr>
</tbody>
</table>
<p>With the wider second gate we picked in the second run, two passes get 2.4 points more of the facts (95% range 0.6 to 4.2).</p>
</details>
<figcaption>The dashed line marks two passes, as GLM-5.4 is built. “All” means one to eight steps together. Nothing here could be written down first.</figcaption>
</figure>

Facts stay at 84% with two, three and four passes. So do the exam questions that need knowledge, at about 75%. First guesses on ordinary text hardly move either. A wider second gate did bring out a few more facts, 8 to 15 of the 500.

*Knowing* and *working out* are different jobs. You can work out that 8 times 9 ends in 2. Where a poet was born, you know or you don’t, and reading the same weights again won’t tell you. The second pass does bring facts out, because the model learned to finish its work there. A third comes when that work is done.

The help is narrow, too. Exam questions that lean on calculation stayed within a point of 53% up to five passes. After that, only the one-step sums still creep up, to 118 of 120 at eight. The rest gets worse: 80% of the facts, 43% of the calculation questions, and 3 points less on ordinary text.

Thinking Machines, another AI company, [saw the same pattern](https://thinkingmachines.ai/news/inkling-2-mini/) in a research model trained to run one to five passes: more steps, but no more facts.

<details class="numbers"><summary>The same questions in a second program, llama.cpp</summary>
<table>
<thead><tr><th scope="col">Right answers</th><th scope="col">One pass</th><th scope="col">Two</th><th scope="col">Three</th><th scope="col">Four</th></tr></thead>
<tbody>
<tr><th scope="row">One-step sums</th><td>8 (6)</td><td>83 (77)</td><td>104 (106)</td><td>116 (114)</td></tr>
<tr><th scope="row">Two-step sums</th><td>20 (24)</td><td>84 (88)</td><td>96 (90)</td><td>98 (98)</td></tr>
<tr><th scope="row">Trails of two links</th><td>27 (26)</td><td>103 (102)</td><td>113 (110)</td><td>116 (117)</td></tr>
<tr><th scope="row">Facts</th><td>29 (28)</td><td>81 (81)</td><td>84 (82)</td><td>82 (82)</td></tr>
</tbody>
</table>
<p>Right answers out of 120 questions in each row, or 100 for the facts. In brackets: our first run, which used Transformers. llama.cpp loads the same compressed file, so this checks our code and not the compression. Single answers differ more than the totals.</p>
</details>

<details class="numbers"><summary>Links and sums, by the number of steps</summary>
<table>
<thead><tr><th scope="col"></th><th scope="col">Steps</th><th scope="col">One pass</th><th scope="col">Two</th><th scope="col">Three</th><th scope="col">Four</th></tr></thead>
<tbody>
<tr><th scope="row">Links</th><td>1</td><td>69.2%</td><td>99.2%</td><td>100.0%</td><td>100.0%</td></tr>
<tr><th scope="row"></th><td>2</td><td>21.7%</td><td>85.0%</td><td>91.7%</td><td>97.5%</td></tr>
<tr><th scope="row"></th><td>3</td><td>12.5%</td><td>50.8%</td><td>65.0%</td><td>65.8%</td></tr>
<tr><th scope="row"></th><td>4</td><td>9.2%</td><td>30.8%</td><td>32.5%</td><td>35.8%</td></tr>
<tr><th scope="row"></th><td>5</td><td>7.5%</td><td>23.3%</td><td>25.0%</td><td>27.5%</td></tr>
<tr><th scope="row"></th><td>6</td><td>8.3%</td><td>20.0%</td><td>22.5%</td><td>19.2%</td></tr>
<tr><th scope="row"></th><td>7</td><td>7.5%</td><td>17.5%</td><td>17.5%</td><td>16.7%</td></tr>
<tr><th scope="row"></th><td>8</td><td>5.8%</td><td>15.8%</td><td>14.2%</td><td>14.2%</td></tr>
<tr><th scope="row">Sums</th><td>1</td><td>5.0%</td><td>64.2%</td><td>88.3%</td><td>95.0%</td></tr>
<tr><th scope="row"></th><td>2</td><td>20.0%</td><td>73.3%</td><td>75.0%</td><td>81.7%</td></tr>
<tr><th scope="row"></th><td>3</td><td>11.7%</td><td>30.0%</td><td>31.7%</td><td>33.3%</td></tr>
<tr><th scope="row"></th><td>4</td><td>9.2%</td><td>13.3%</td><td>15.8%</td><td>18.3%</td></tr>
<tr><th scope="row"></th><td>5</td><td>10.8%</td><td>10.8%</td><td>11.7%</td><td>11.7%</td></tr>
<tr><th scope="row"></th><td>6</td><td>7.5%</td><td>7.5%</td><td>7.5%</td><td>12.5%</td></tr>
<tr><th scope="row"></th><td>7</td><td>8.3%</td><td>5.0%</td><td>10.8%</td><td>10.8%</td></tr>
<tr><th scope="row"></th><td>8</td><td>10.8%</td><td>7.5%</td><td>7.5%</td><td>10.0%</td></tr>
</tbody>
</table>
<p>120 questions for each number of steps. A blind guess is right 10% of the time on the sums, and 20% on the links if it picks a digit from the page. Just repeating the starting number is right on 22% of the two-step sums and 4% of the one-step sums. All 24 two-step sums that one pass gets right are of that kind. Averaged over the 86 different one-step sums, two, three and four passes get 70%, 91% and 96%.</p>
<p>Which sums does it miss? When the result is a single digit, as in 2 + 3, two passes get 49 of 52. The other 68 need a last touch: 72 has to be cut to 2, and when a result falls below zero, the question says to add 10. Of those, two passes get 28 and four passes get 62. It rarely stops just before the last touch, with 7 for 72 or 3 for −3: that is 4 of its 40 wrong answers. In 30 it hands back the starting number.</p>
</details>

**Say it:** extra passes helped our compressed copy with short work in its head. They didn’t help it know things.

## <span id="part-of-the-gain-needs-no-extra-pass"></span>A win that one notch undid

From 64% to 95% looks like the work of the extra passes. But does the score also go up without them?

It does, part of the way. Keep two passes, freeze both gates at their averages, 10% and 53%, and 64% becomes 76%. In all three runs that gave between a third and a half of the gain from four passes, and we don’t know why. That gain may hang on the exact setting: in the third run, with only the first gate frozen, 10% gets 84%, but 8% gets 75%, no better than as built. On new trails we saw no clear gain in either later run. Trails need the passes: the best two-pass setting of the second run got 71% of them right, four passes 83%.

Could a better setting do the whole job? In the second run we tried 13, all with two passes, and one stood out: let every token keep 5% of the first pass. One-step sums went from 73% to 91%, about level with three passes at 93%. We had even asked all the sums twice, picked it on one round and scored it on the other.

The third run, planned after we had seen that win, looked at the settings around it. [](#fig-knob) opens on the win. Move the knob by one, and then ask for two-step sums.

<figure class="figure" id="fig-knob" data-demo="loop:knob">
<p class="sentence">Two passes, nearly as good as three. Would you publish it?</p>
<p class="small detail">With 5% of the first pass it gets 91% right. As built it gets 77%, and with three passes 94%.</p>
<p class="chart-title notch-title">One-step sums: right answers</p>
<p class="key"><span><i class="change"></i>the same share for every token</span> <span><i class="gradient"></i>as built</span> <span><i class="rival"></i>three passes</span></p>
<ul class="notches">
<li><p>0%</p><div class="track"><s style="left:93.81%"></s><i style="width:2.86%"></i></div><p class="value">3%</p></li>
<li><p>1%</p><div class="track"><s style="left:93.81%"></s><i style="width:3.57%"></i></div><p class="value">4%</p></li>
<li><p>2%</p><div class="track"><s style="left:93.81%"></s><i style="width:12.38%"></i></div><p class="value">12%</p></li>
<li><p>3%</p><div class="track"><s style="left:93.81%"></s><i style="width:4.29%"></i></div><p class="value">4%</p></li>
<li><p>4%</p><div class="track"><s style="left:93.81%"></s><i style="width:24.29%"></i></div><p class="value">24%</p></li>
<li class="seen now"><p>5%</p><div class="track"><s style="left:93.81%"></s><i style="width:90.95%"></i></div><p class="value">91%</p></li>
<li><p>6%</p><div class="track"><s style="left:93.81%"></s><i style="width:75.71%"></i></div><p class="value">76%</p></li>
<li><p>8%</p><div class="track"><s style="left:93.81%"></s><i style="width:75.24%"></i></div><p class="value">75%</p></li>
<li><p>10%</p><div class="track"><s style="left:93.81%"></s><i style="width:84.05%"></i></div><p class="value">84%</p></li>
<li class="seen own"><p>as built</p><div class="track"><s style="left:93.81%"></s><i class="gradient" style="width:76.67%"></i></div><p class="value">77%</p></li>
</ul>
<figcaption>Third run, two passes each time. As built, the model sets the gate for each token, on ordinary text to about 10%. One-step sums: all 210 there are, asked twice. Two-step sums (120) and trails of two and three links (240) are new. Ordinary text: 50 texts. “About the same” means within 5 points, or within 0.3 on ordinary text.</figcaption>
</figure>

<details class="numbers"><summary>See the numbers of the third run</summary>
<table>
<thead><tr><th scope="col">First gate</th><th scope="col">1 step</th><th scope="col">2 steps</th><th scope="col">Trails</th><th scope="col">Facts</th><th scope="col">Text</th></tr></thead>
<tbody>
<tr><th scope="rowgroup" colspan="6">Two passes</th></tr>
<tr><th scope="row">as built</th><td>76.7</td><td>71.7</td><td>71.2</td><td>83.8</td><td>63.8</td></tr>
<tr><th scope="row">0%</th><td>2.9</td><td>5.8</td><td>39.6</td><td>67.4</td><td>58.2</td></tr>
<tr><th scope="row">1%</th><td>3.6</td><td>6.7</td><td>58.3</td><td>68.0</td><td>58.9</td></tr>
<tr><th scope="row">2%</th><td>12.4</td><td>6.7</td><td>64.2</td><td>71.4</td><td>60.1</td></tr>
<tr><th scope="row">3%</th><td>4.3</td><td>7.5</td><td>69.6</td><td>77.8</td><td>62.0</td></tr>
<tr><th scope="row">4%</th><td>24.3</td><td>26.7</td><td>72.5</td><td>82.4</td><td>62.9</td></tr>
<tr><th scope="row">5%</th><td>91.0</td><td>45.0</td><td>69.6</td><td>84.0</td><td>63.2</td></tr>
<tr><th scope="row">6%</th><td>75.7</td><td>63.3</td><td>70.0</td><td>84.6</td><td>63.2</td></tr>
<tr><th scope="row">8%</th><td>75.2</td><td>73.3</td><td>68.3</td><td>83.8</td><td>63.4</td></tr>
<tr><th scope="row">10%</th><td>84.0</td><td>72.5</td><td>66.7</td><td>83.8</td><td>63.6</td></tr>
<tr><th scope="row">own, halved</th><td>70.0</td><td>64.2</td><td>67.9</td><td>84.6</td><td>63.4</td></tr>
<tr><th scope="row">both gates frozen</th><td>86.7</td><td>73.3</td><td>70.4</td><td>83.8</td><td>63.6</td></tr>
<tr><th scope="row">5%, second frozen</th><td>92.6</td><td>54.2</td><td>63.8</td><td>85.0</td><td>63.4</td></tr>
<tr><th scope="row">5%, second 80%</th><td>94.0</td><td>58.3</td><td>65.0</td><td>85.2</td><td>64.0</td></tr>
<tr><th scope="rowgroup" colspan="6">Three passes</th></tr>
<tr><th scope="row">as built</th><td>93.8</td><td>74.2</td><td>81.2</td><td>84.6</td><td>64.1</td></tr>
<tr><th scope="row">5%</th><td>97.9</td><td>66.7</td><td>80.0</td><td>83.8</td><td>63.8</td></tr>
<tr><th scope="rowgroup" colspan="6">Four passes</th></tr>
<tr><th scope="row">as built</th><td>97.6</td><td>77.5</td><td>83.8</td><td>84.6</td><td>63.8</td></tr>
<tr><th scope="row">5%</th><td>97.1</td><td>66.7</td><td>77.9</td><td>84.4</td><td>63.7</td></tr>
<tr><th scope="row">all gates frozen</th><td>98.8</td><td>79.2</td><td>80.4</td><td>85.4</td><td>63.5</td></tr>
<tr><th scope="row">5%, others frozen</th><td>97.6</td><td>65.8</td><td>74.6</td><td>84.6</td><td>63.4</td></tr>
<tr><th scope="rowgroup" colspan="6">One pass</th></tr>
<tr><th scope="row">as built</th><td>5.0</td><td>9.2</td><td>17.9</td><td>28.2</td><td>51.3</td></tr>
<tr><th scope="row">100%</th><td>4.0</td><td>7.5</td><td>50.8</td><td>66.6</td><td>56.7</td></tr>
</tbody>
</table>
<p>Right answers in %, for sums of one and two steps, trails, facts and text. Changing the second gate doesn’t undo the win on one-step sums, and two-step sums still fall.</p>
<p>The 95% ranges reach up to 6 points to either side for one-step sums, 9 for two-step sums, 8 for trails and 4 for facts. Halving the model’s own gate, token by token, gets only 70% on one-step sums. So it isn’t simply that less of the first pass helps.</p>
</details>

The 91% is no accident: we asked all 210 sums three separate times, and the 5% setting got 189 to 193 of them. But at 4% it gets 24%, and at 6% it is back at the level of the gate as built. On two-step sums the 5% takes the model from 72% down to 45%. It also costs 0.7 points on ordinary text, and makes no clear difference on new trails. The second run had shown the drop on two-step sums too (72% to 61%), but we were looking at the win.

On an old radio there may be one exact spot on the dial where a far station comes in clearly, with noise a hair to either side. Finding it doesn’t make it a better radio. Our 5% is such a lucky spot: really there, and only there. Asking the same sums twice, as we had done, catches luck in the answers. It doesn’t catch a setting that suits only one kind of question.

Three checks work on anything you tune:

1. **Nudge the knob.** A real reason usually survives a small change. This win didn’t: 24%, 91%, 76%.
2. **Ask a second kind of question,** one that had no part in finding the setting. Here it cost 27 points.
3. **Give the rival the same setting.** We had tried 5% only with two passes. [](#table-rival) gives both sides the same gates.

<figure class="figure tabular" id="table-rival" data-loop="rival">
<table class="full">
<thead><tr><th scope="col">Two passes → four</th><th scope="col">Gates as built</th><th scope="col">All gates frozen</th><th scope="col">First gate at 5%</th></tr></thead>
<tbody>
<tr><th scope="row">One-step sums</th><td>77% → 98%</td><td>87% → 99%</td><td>91% → 97%</td></tr>
<tr><th scope="row">Trails, new ones</th><td>71% → 84%</td><td>70% → 80%</td><td>70% → 78%</td></tr>
<tr><th scope="row">Two-step sums, new ones</th><td>72% → 78%</td><td>73% → 79%</td><td>45% → 67%</td></tr>
<tr><th scope="row">Facts</th><td>84% → 85%</td><td>84% → 85%</td><td>84% → 84%</td></tr>
</tbody>
</table>
<figcaption>Right answers in the third run, the same questions in every column. Frozen: each pass keeps its own average, the same for every token.</figcaption>
</figure>

On one-step sums and on trails, four passes win in every column, by more than luck would give. On two-step sums that is sure only in the last one, and on facts in none. We didn’t look for the best gate for four passes.

**Say it:** one notch to the side our win was gone, and on the next kind of sum the same setting did harm. Before you believe a win, nudge the knob, ask a second kind of question, and give the rival the same setting.

## <span id="fixed-gates-work-almost-as-well"></span><span id="the-gates-hardly-need-to-look"></span>For ordinary text, one setting fits all

A gate reads each token and sets a share for it. Is all that reading needed? [](#fig-gates) shows where the two gates end up.

<figure class="figure" id="fig-gates" data-loop="gates">
<p class="chart-title">Where the two gates sit</p>
<div class="two">
<div>
<p class="chart-title">First pass</p>
<p class="small">Average 10%. 98% of tokens fall between 7% and 14%.</p>
<div class="hist " aria-hidden="true"><i></i><i></i><i style="height:0.3%"></i><i style="height:23.7%"></i><i style="height:100.0%"></i><i style="height:87.9%"></i><i style="height:22.8%"></i><i style="height:2.1%"></i><i style="height:0.2%"></i><i style="height:0.0%"></i><i style="height:0.1%"></i><i style="height:0.1%"></i><i style="height:0.2%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i></i><i></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i></i><i></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i></i><i></i><i style="height:0.5%"></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<p class="axis" aria-hidden="true"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></p>
</div>
<div>
<p class="chart-title">Second pass</p>
<p class="small">Average 53%. 98% of tokens fall between 37% and 74%.</p>
<div class="hist gradient" aria-hidden="true"><i></i><i></i><i></i><i></i><i style="height:0.0%"></i><i></i><i></i><i style="height:0.0%"></i><i style="height:1.0%"></i><i style="height:0.5%"></i><i style="height:0.2%"></i><i style="height:0.1%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.1%"></i><i style="height:0.3%"></i><i style="height:0.8%"></i><i style="height:2.3%"></i><i style="height:5.8%"></i><i style="height:13.2%"></i><i style="height:27.6%"></i><i style="height:47.6%"></i><i style="height:73.2%"></i><i style="height:91.3%"></i><i style="height:100.0%"></i><i style="height:100.0%"></i><i style="height:92.8%"></i><i style="height:79.6%"></i><i style="height:63.1%"></i><i style="height:49.3%"></i><i style="height:39.7%"></i><i style="height:30.2%"></i><i style="height:23.1%"></i><i style="height:18.0%"></i><i style="height:12.2%"></i><i style="height:8.7%"></i><i style="height:5.6%"></i><i style="height:4.1%"></i><i style="height:2.3%"></i><i style="height:1.3%"></i><i style="height:0.7%"></i><i style="height:0.4%"></i><i style="height:0.2%"></i><i style="height:0.1%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i style="height:0.0%"></i><i></i><i></i><i></i></div>
<p class="axis" aria-hidden="true"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></p>
</div>
</div>
<figcaption>How often each gate setting turned up over 102,200 tokens. The first token of each text is left out: it gets its own settings, about 49% and 8%.</figcaption>
</figure>

The first gate is nearly always between 7% and 14%. Does even that matter? [](#fig-sweep) has the scores when every token gets the same setting.

<figure class="figure" id="fig-sweep" data-loop="sweep">
<p class="chart-title">The same setting for every token</p>
<div class="two">
<div>
<p class="chart-title">First gate fixed</p>
<p class="small">The second gate works as usual.</p>
<div class="lines" role="img" aria-label="Share right for each fixed gate setting: 0% gives 57.5%, 2% gives 59.8%, 5% gives 63.1%, 10% gives 63.6%, 15% gives 63.7%, 20% gives 63.7%, 30% gives 63.5%, 50% gives 62.9%, 75% gives 61.8%, 100% gives 60.8%">
<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100M0 76.19H100M0 52.38H100M0 28.57H100M0 4.76H100"/><path class="c" d="M0 10.38H100"/><path class="b" d="M0.00 40.48L2.00 29.38L5.00 13.76L10.00 11.24L15.00 11.10L20.00 10.71L30.00 11.76L50.00 14.71L75.00 19.90L100.00 25.00"/></svg>
<i class="b" style="left:0.00%;top:40.48%"></i><i class="b" style="left:2.00%;top:29.38%"></i><i class="b" style="left:5.00%;top:13.76%"></i><i class="b" style="left:10.00%;top:11.24%"></i><i class="b" style="left:15.00%;top:11.10%"></i><i class="b" style="left:20.00%;top:10.71%"></i><i class="b" style="left:30.00%;top:11.76%"></i><i class="b" style="left:50.00%;top:14.71%"></i><i class="b" style="left:75.00%;top:19.90%"></i><i class="b" style="left:100.00%;top:25.00%"></i><span class="y" style="top:100.00%">45%</span><span class="y" style="top:76.19%">50%</span><span class="y" style="top:52.38%">55%</span><span class="y" style="top:28.57%">60%</span><span class="y" style="top:4.76%">65%</span><span class="x" style="left:0%">0%</span><span class="x" style="left:25%">25%</span><span class="x" style="left:50%">50%</span><span class="x" style="left:75%">75%</span><span class="x" style="left:100%">100%</span><b class="own" style="left:10.2%" aria-hidden="true"></b>
</div>
<p class="under" aria-hidden="true">gate setting</p>
</div>
<div>
<p class="chart-title">Second gate fixed</p>
<p class="small">The first gate works as usual.</p>
<div class="lines" role="img" aria-label="Share right for each fixed gate setting: 5% gives 57.0%, 10% gives 59.6%, 20% gives 61.8%, 30% gives 62.7%, 40% gives 63.2%, 50% gives 63.7%, 60% gives 63.9%, 80% gives 64.1%, 100% gives 63.8%">
<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100M0 76.19H100M0 52.38H100M0 28.57H100M0 4.76H100"/><path class="c" d="M0 10.38H100"/><path class="a" d="M5.00 43.05L10.00 30.52L20.00 19.90L30.00 15.81L40.00 13.48L50.00 10.90L60.00 9.90L80.00 9.05L100.00 10.33"/></svg>
<i class="a" style="left:5.00%;top:43.05%"></i><i class="a" style="left:10.00%;top:30.52%"></i><i class="a" style="left:20.00%;top:19.90%"></i><i class="a" style="left:30.00%;top:15.81%"></i><i class="a" style="left:40.00%;top:13.48%"></i><i class="a" style="left:50.00%;top:10.90%"></i><i class="a" style="left:60.00%;top:9.90%"></i><i class="a" style="left:80.00%;top:9.05%"></i><i class="a" style="left:100.00%;top:10.33%"></i><span class="y" style="top:100.00%">45%</span><span class="y" style="top:76.19%">50%</span><span class="y" style="top:52.38%">55%</span><span class="y" style="top:28.57%">60%</span><span class="y" style="top:4.76%">65%</span><span class="x" style="left:0%">0%</span><span class="x" style="left:25%">25%</span><span class="x" style="left:50%">50%</span><span class="x" style="left:75%">75%</span><span class="x" style="left:100%">100%</span><b class="own" style="left:52.5%" aria-hidden="true"></b>
</div>
<p class="under" aria-hidden="true">gate setting</p>
</div>
</div>
<figcaption>Share of first guesses that are right, on 100 of the 200 texts. The scale starts at 45%. The dashed line is the model choosing its own gates; the small arrow marks the average it chooses.</figcaption>
</figure>

The rough level matters. On ordinary text the first gate can sit anywhere from about 10% to 30%, and the second anywhere from about 50% up. Within that it can be the same for every token. Freeze both at their averages and the model loses 0.2 points on ordinary text. On facts and exam questions the difference was too small to measure.

But this chart would never have shown the lucky spot. In the second run, going from 5% to 30% on the first gate changed ordinary text by less than a point, and took one-step sums from 91% to 57%. An average hides that.

**Say it:** on ordinary text and facts, the loop needs its volume at about the right level, and hardly a different one for each token.

## <span id="the-second-pass-does-different-work"></span>The second pass picks some new experts

Do the same layers just do the same thing twice? Each looped layer holds 256 **experts**, small networks that each do part of the work, and a **router** picks 8 of them for each token. (This is a [mixture of experts](/posts/2026/rnn-to-moe.html#many-experts-few-at-work).) By the second pass the token’s numbers have changed, so the router picks again, as in [](#fig-experts).

<figure class="figure" id="fig-experts" data-draw="loop/experts">
<figcaption>One looped layer and one token, as an example. Four of the eight experts are the same on both passes here. The average over the 28 looped layers and 40 texts is 57%.</figcaption>
</figure>

On average 57% of the experts stay the same, so 4 or 5 of the 8.

The new ones are worth little. When we forced the second pass to use the first pass’s experts, the model lost 0.7 points, against 14 for losing the whole pass.

### It borrows the first pass’s notes

A model keeps notes on every token it has read, so that later tokens can look back at them. These notes are the [KV cache](/posts/2026/rnn-to-moe.html#the-kv-cache-saves-the-old-work), and they take a lot of memory in a long text. A second pass that kept its own would need a second set for the 28 looped layers. GLM-5.4 avoids most of that, as [](#fig-notes) shows. On its second pass, a token looks back at the first pass’s notes. The second pass keeps notes of its own only for the last 128 tokens.

<figure class="figure" id="fig-notes" data-draw="loop/notes">
<figcaption>What a token can look back at on its second pass. The strips are shortened: 128 tokens are a small part of a long text.</figcaption>
</figure>

About three quarters of the second pass’s attention goes to the first pass’s notes. Its own still matter: without them the model loses 2.3 points.

**Say it:** the second pass is the same layers on a changed token. Almost half of the experts are new, but that is a small part of what the pass is worth.

## <span id="writing-the-steps-down-helps-far-more"></span>Writing is the bigger loop

So far the model had to answer at once. Normally GLM-5.4 writes its reasoning down first, and that is a loop as well: it writes a token, reads it, and goes through all its layers again for the next one ([](#fig-written)).

<figure class="figure" id="fig-written" data-draw="loop/written">
<figcaption>The same sum done in two ways. The steps are the first three of the example below.</figcaption>
</figure>

We took 40 sums and 40 trails with eight steps each, and let it write, with its reasoning effort set to low. This is all it wrote for one of the sums:

> 9-4=5, +3=8, +3=11→1, ×7=7, +4=11→1, -2=-1→9, ×9=81→1, -5=-4→6.

(The arrow keeps the last digit, or adds 10 below zero.) [](#fig-scores) has the scores.

<figure class="figure" id="fig-scores" data-loop="written">
<p class="chart-title">Eighty problems with eight steps: in its head or written down</p>
<div class="two">
<div>
<p class="chart-title">Sums</p>
<ul class="bars">
<li><p>In its head, two passes</p><p class="value">3 right</p><div class="track split" role="img" aria-label="3 right"><i class="" style="left:0.00%;width:7.50%"></i></div></li>
<li><p>In its head, four passes</p><p class="value">3 right</p><div class="track split" role="img" aria-label="3 right"><i class="" style="left:0.00%;width:7.50%"></i></div></li>
<li><p>Written down, two passes</p><p class="value">39 right</p><div class="track split" role="img" aria-label="39 right"><i class="gradient" style="left:0.00%;width:97.50%"></i></div></li>
</ul>
</div>
<div>
<p class="chart-title">Links</p>
<ul class="bars">
<li><p>In its head, two passes</p><p class="value">6 right</p><div class="track split" role="img" aria-label="6 right"><i class="" style="left:0.00%;width:15.00%"></i></div></li>
<li><p>In its head, four passes</p><p class="value">6 right</p><div class="track split" role="img" aria-label="6 right"><i class="" style="left:0.00%;width:15.00%"></i></div></li>
<li><p>Written down, two passes</p><p class="value">40 right</p><div class="track split" role="img" aria-label="40 right"><i class="gradient" style="left:0.00%;width:100.00%"></i></div></li>
</ul>
</div>
</div>
<figcaption>The same 40 sums and 40 trails of links each time.</figcaption>
</figure>

In its head, the model does no better here than a blind guess, with two passes or with four. (Eight steps is the only length we let it write out.) Two things are different when it writes, and we didn’t test which matters more.

**It buys far more trips.** An answer in its head takes 106 layer runs, and with four passes 162. A written sum took about 50 tokens. That is 50 trips of 106 runs each, or 5,300.

**What is written is clean.** Think of a message that goes down a line of people. If they whisper it, each one passes on the last one’s small mistakes. If they pass a note, it arrives as it was written. From one pass to the next, a model hands on a list of numbers, small errors included. A written digit is one digit or another, with nothing in between. Here both ways make the same slip of 0.01 at each step:

```python
truth, head, paper = 4, 4.0, 4
for step in range(1, 9):
    truth = truth * 3 % 10
    head  = (head * 3 + 0.01) % 10             # the slip is carried along
    paper = round(paper * 3 + 0.01) % 10       # a whole digit is written down
    print(step, truth, f'{head:.2f}', paper)
```

```text
1 2 2.01 2
2 6 6.04 6
3 8 8.13 8
4 4 4.40 4
5 2 3.21 2
6 6 9.64 6
7 8 8.93 8
8 4 6.80 4
```

By step 5 the head has 3.21 where 2 is right. The paper is right to the end. This is only arithmetic, but [the loop we trained in the other post](/posts/2026/rnn-to-moe.html#fig-far) did the same. In its head it got lost more often after seven or eight clues. In writing it followed all twelve.

Writing has a condition. Each small step still has to come out right, and for that GLM-5.4 needs its second pass. With one pass it got 3 of the 40 sums right even in writing. It made slips such as “9, then subtract 4 => 6”, and 33 of its 40 answers ran into our limit of 250 tokens.

### What an extra pass costs

On our Colab machine, one answer at a time, a token took 49 milliseconds with two passes, 60 with three and 69 with four. So each extra pass adds about a fifth, for a quarter more layer runs. An extra pass is paid for on every token, needed or not. Writing is paid for only where there is something to work out.

**Say it:** thinking on paper is also a loop. It makes far more trips, and it hands on clean words and not a blur of numbers.

## What Z.ai says, and what we found

[Z.ai’s launch post](https://z.ai/blog/glm-5.4) explains what the loop is for. [](#table-claims) sets four of its claims beside our tests.

<figure class="figure tabular" id="table-claims">
<table class="verdicts">
<thead><tr><th>What Z.ai says</th><th>What we found</th></tr></thead>
<tbody>
<tr><th scope="row">The first pass writes carefully, the second opens up</th><td data-label="What we found"><span class="yes">Holds</span><b>.</b> The first gate opens to 10% on average, the second to 53%.</td></tr>
<tr><th scope="row">On harder tokens, the first pass writes more</th><td data-label="What we found"><span class="no">We didn’t see it</span><b>.</b> By four of our five measures of “hard”, the first pass writes no more on hard tokens. The fifth says it does, but we trust that one least.</td></tr>
<tr><th scope="row">The second pass can reuse the first one’s choice of what to read</th><td data-label="What we found"><span class="yes">Holds</span><b> on nine long texts.</b> Letting the second pass choose for itself changed almost nothing.</td></tr>
<tr><th scope="row">Some reasoning moves out of the written answer and into the loop</th><td data-label="What we found"><span class="part">Fits</span><b>, but we can’t prove it.</b> Extra passes made our copy better at short problems it solves in its head. Z.ai compared a smaller model, with 30 billion weights, with and without the loop, and reports answers 10 to 14% shorter. GLM-5.4 has no version without the loop to compare with.</td></tr>
</tbody>
</table>
<figcaption>The tests are in the sections above and in the notes below.</figcaption>
</figure>

<details class="numbers"><summary>How we tested two of them</summary>
<p><b>Harder tokens.</b> We measured how hard a token is in five ways: how surprising the token itself was, how badly the model guessed the next one with two passes and with one, and how unsure it was before the loop and at the end. By all five, the average first gate stays between 9% and 12%. By one, how unsure the model is before the loop, the first pass still writes almost twice as much on the hardest tokens, because the change itself is bigger. But a guess read off there is right only 1.2% of the time.</p>
<p><b>What to read.</b> In a long text GLM-5.4 doesn’t look back at everything. A small part of the model picks 2,048 earlier tokens to look at, and the second pass uses the same ones as the first.</p>
</details>

## Explain it to someone

Try each of these out loud before you open it.

<details class="qa"><summary>What is the loop in GLM-5.4?</summary><p>It has 78 layers and sends every token through the middle 28 twice. The second trip uses the same weights as the first. So it does the work of 106 layers and stores 78. That saves memory, not time.</p></details>
<details class="qa"><summary>If the weights are the same, how can a second pass do anything new?</summary><p>Because the token has changed. After looking up “cars” you hold “vehicles”, so looking in the same index again gives you something new. In GLM-5.4 the second pass even picks partly other experts for the same token.</p></details>
<details class="qa"><summary>Why do more passes help with sums and not with facts?</summary><p>A sum is worked out from what is in the question, so more passes give the model more chances to do the work. That isn’t simply one more step each: one-step sums gain most, eight-step sums nothing. (Frozen gates alone give a third to a half of that gain.) A fact has to be in the weights already. The second pass finishes bringing it out, and a third reads the same weights again.</p></details>
<details class="qa"><summary>You found a gate that does it without extra passes. Why don’t you believe it?</summary><p>The 91% on one-step sums came back every time we asked. But it works at one exact spot, on one kind of question. At 4% the model gets 24%. On two-step sums 5% costs 27 points. And when both sides get that gate, four passes still beat two.</p></details>
<details class="qa"><summary>Without its second pass it gets much worse. Doesn’t that prove that loops are better?</summary><p>No. It learned to finish its work in the second pass, and we stopped it halfway. About half of the damage on ordinary text even came from the gate, which was still set for two passes. A fair test needs a second model of the same size, trained without a loop, and there is none.</p></details>
<details class="qa"><summary>If frozen gates work about as well, what are the gates for?</summary><p>They set the level. The first pass asks for a change 12 times the token’s size, so even a tenth of it is a lot. Keep all of it, or almost none, and the model gets clearly worse. On ordinary text and facts, which token gets a little more hardly matters now. While the model was being trained, it may have.</p></details>
<details class="qa"><summary>Should I switch on a third pass in a looped model? Or a hundred?</summary><p>Test a third on your own task first. It helped our copy of GLM-5.4 with one-step sums and short links, and did nothing for facts or exam questions. After about five, nearly everything gets worse, because nothing in the loop tells the model that the work is done. Thinking Machines’ looped model, Inkling 2 Mini, is built for three passes, and in <a href="https://huggingface.co/Ex0bit/Inkblot-2-mini">one outside test</a> it got stuck repeating itself with a fourth.</p></details>
<details class="qa"><summary>You tested a squeezed copy. Why should I believe any of it?</summary><p>Believe it for the copy: the effects are large, they came back on new questions, and a second program gave close totals. But both programs loaded the same squeezed file. Squeezing adds errors, and an extra pass may partly be repairing them, so the full model may gain less, or nothing.</p></details>

## What we can’t say yet

- **Our copy is compressed.** The gates are identical to Z.ai’s originals, but the layers around them are rougher. Only the full model can show whether extra passes help it too, and whether it has the lucky spot.
- **We don’t know what a pass does inside GLM-5.4.** It isn’t simply one more step: even with four passes, it gets only 36% of the trails of four links. We didn’t trace a single sum through the layers, and we don’t know why 5% suits the one-step sums.
- **A cleverer gate could do better.** Nearly all of ours give every token the same share.
- **The questions were simple on purpose.** Links and sums are easy to score, but they are not everyday work.
- **The long texts were few.** We used nine, each 8,192 tokens long. The shorter texts never reach the point where the model has to pick what to read.
- **Single guesses are noisy.** Reading the same text in a different batch changes about 6% of the model’s first guesses, probably because of rounding. Totals move too: of the same 120 trails of three links, the model as built got 61 in the first run and 50 in the second. So we compare settings inside one run.
- **The code is days old.** GLM-5.4 support was merged into llama.cpp on 24 December and was still waiting in Transformers, so we used the versions from the pull requests ([Transformers](https://github.com/huggingface/transformers/pull/52355), [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35707)), plus our own code to load the compressed file. The written answers, the speeds and the check in a second program come from llama.cpp, everything else from Transformers.

## Run it yourself

**Start with the toy.** [A small notebook](/notebooks/glm-5-4-loop-small.ipynb) has all the code of this post. It runs on a laptop without a GPU in a few minutes, or you can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/glm-5-4-loop-small.ipynb). Change one thing, and guess what will happen before you run it. Three to start with:

- Train it with three passes, on trails of up to three links. How far does a fourth pass get now?
- Open both gates fully. Does the third pass still find the third link?
- Tell it the shelf of all 250 books. Which column of the table changes?

**Then the real one.** [One notebook](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/glm54_loop_study.ipynb) has the code that changes GLM-5.4’s loop, the questions, the measurements and our logs. It is a tidied copy of what we ran, and we haven’t run that copy from top to bottom. It needs a Colab G4, which has an RTX PRO 6000 with 96 GB, and four to five hours. The model file is a 185 GB download, [the IQ1_M copy by Atomic Chat](https://huggingface.co/AtomicChat/GLM-5.4-GSQ-RCO-GGUF).

**The two later runs** took 65 and 45 minutes on the same kind of machine. Both first gave six scores of the first run again, exactly. Their [plans, written before each run, and the code and results](https://github.com/arunslb123/arunprakashai/tree/main/experiments/glm-5-4-loop) are on GitHub.
