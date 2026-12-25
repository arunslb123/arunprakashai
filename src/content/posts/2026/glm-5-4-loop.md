---
title: "What does the loop in GLM-5.4 actually do?"
searchTitle: "GLM-5.4’s looped transformer: what the loop really does"
description: "GLM-5.4 runs 28 of its layers twice. We switched off the second pass, fixed the gates and added passes. More passes help with sums, not with facts."
date: 2026-12-25T03:30:00Z
topic: models
cover:
  idea: "Run the same layers again"
  motif: again
  ground: deep
tags: ["GLM-5.4", "looped transformer", "recurrent depth", "Grok", "Elon Musk", "mixture of experts", "Google Colab", "interpretability", "implicit reasoning", "llama.cpp"]
---

**Running the loop more times helps GLM-5.4 do a step or two in its head more reliably. It doesn’t help it know more facts.** GLM-5.4 is a language model from Z.ai. It is a stack of 78 layers that text goes through one after another, and it sends the text through the middle 28 twice. Each trip through those 28 is a **pass**. We ran the model on Google Colab, changed the loop in dozens of ways and measured what each change did.

- **The model can’t do without its second pass.** With only one, its first guess for the next token (a word or a piece of one) is right 50% of the time, down from 64%.
- **A third and a fourth pass help it do sums in its head.** With four, it got 95% of one-step sums right with no written working, up from 64%. On questions about facts, they made no difference.
- **Fixed gates work almost as well as the model’s own.** A gate decides how much of each pass to keep. The model sets it separately for every token. On ordinary text, giving every token the same two settings, one for each pass, makes almost no difference.
- **The first comma or lone space in a text is an exception.** The first gate keeps about 87% of the first pass there, and about 9% at later ones.
- **The second pass does different work from the first.** Each looped layer holds 256 small networks, called experts, and uses 8 of them for each token. On the second pass, almost half of those 8 are different.

We used a compressed copy that stores the model in about 2 bits per number. The full model may behave differently, and may gain less from extra passes.

## Why look at this now

On 22 December, Elon Musk [wrote on X](https://x.com/elonmusk/status/2135246488980639990) that “the 1.8T looped model finishes training this week”, and that a 3.6T one is next. T stands for trillion weights, the numbers a model learns in training. [OfficeChai reports](https://officechai.com/ai/grok-4-8-next-week-grok-4-9-in-a-month-and-a-3-6-trillion-parameter-model-starting-on-christmas-eve-elon-musk-lays-out-spacexais-roadmap/) that the first of them will become Grok 4.9.

GLM-5.4 is a looped model we can already open up. Its weights came out on 23 December, and [Z.ai’s launch post](https://z.ai/blog/glm-5.4) explains what the loop is for. We looked for anyone who had measured how far its gates open on real text, or tested the released model with its loop switched off, and found nobody. So we did both.

We start with how the loop works. Then we take the second pass away, add more passes, fix the gates and look at what the second pass does differently. At the end we let the model write its steps down, and that helps far more than extra passes.

## How the loop works

Inside a language model, each token is a long list of numbers, and every layer changes that list a little. After the last layer, the model reads the next word off it. A looped model sends the token through some of its layers more than once. It does more work without storing more weights.

GLM-5.4 stores 78 layers and runs the 28 in the middle twice, so each token goes through 106 layer runs, as [](#fig-trip) shows.

<figure class="figure" id="fig-trip" data-draw="loop/trip">
<figcaption>One token’s trip through GLM-5.4. The gates are averages over 102,200 tokens of text. The first gate lets through about a tenth of the first pass, the second about half of the second.</figcaption>
</figure>

Each pass has a **gate**. For every token it sets one number between 0% and 100%, which says how much of that pass’s changes to keep. [](#fig-gate) follows one token through the first pass.

<figure class="figure" id="fig-gate" data-draw="loop/gate">
<figcaption>What a gate does on the first pass. The layers work out a change to the token’s numbers. The gate lets a share of that change through, and it is added to the numbers the token came in with.</figcaption>
</figure>

We read the code that adds GLM-5.4 to [Transformers](https://github.com/huggingface/transformers/pull/52355) and [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35707), two programs for running models. This is how the loop works in detail:

- **The gate is set before the pass runs and applied after it.** It looks at the token on the way in and never sees what comes out. So it can’t spot a bad result and throw it away.
- **The second pass reads the first pass’s notes.** A model keeps notes on every token it has read, and later tokens look back at them. This looking back is called **attention**. The second pass can use the first pass’s notes from anywhere in the text, but its own only for the last 128 tokens ([](#fig-notes)). That keeps the extra memory small.
- **The second pass reuses the first pass’s picks.** In a long text GLM-5.4 doesn’t look back at everything. A small part of the model picks 2,048 earlier tokens to look at, and the second pass uses the same ones as the first.
- **The loop adds almost nothing to store.** The two gates are 12,290 numbers in a model with 743 billion in its text part. The rest of the second pass uses the same weights as the first.

<figure class="figure" id="fig-notes" data-draw="loop/notes">
<figcaption>What a token can look back at on its second pass. The strips are shortened: 128 tokens are a small part of a long text.</figcaption>
</figure>

[](#table-claims) compares Z.ai’s account of the loop with what we found.

<figure class="figure tabular" id="table-claims">
<table class="verdicts">
<thead><tr><th>What Z.ai says</th><th>What we found</th></tr></thead>
<tbody>
<tr><th scope="row">The first pass writes carefully, the second opens up</th><td data-label="What we found"><span class="yes">Holds</span><b>.</b> The first gate opens to 10% on average, the second to 53%.</td></tr>
<tr><th scope="row">On harder tokens, the first pass writes more</th><td data-label="What we found"><span class="no">Mostly not</span><b>.</b> We measured how hard a token is in five ways. By four of them, the first pass wrote a little less on the hardest tokens than on the easiest. By none of them did its gate open clearly wider.</td></tr>
<tr><th scope="row">The second pass can reuse the first one’s choice of what to read</th><td data-label="What we found"><span class="yes">Holds</span><b> on nine long texts.</b> Letting the second pass choose for itself changed almost nothing.</td></tr>
<tr><th scope="row">Some reasoning moves out of the written answer and into the loop</th><td data-label="What we found"><span class="part">Fits</span><b>, but we can’t prove it.</b> Extra passes make the model better at short problems it solves in its head. Z.ai compared a smaller model, with 30 billion weights, with and without the loop, and reports answers 10 to 14% shorter. GLM-5.4 has no version without the loop to compare with.</td></tr>
</tbody>
</table>
<figcaption>Four claims about the loop. The sections below have most of the tests behind the last column.</figcaption>
</figure>

So the loop mostly works the way Z.ai describes it. The next question is how much the model needs it.

## What happens without the second pass

We gave the model 200 texts: encyclopedia articles in English and Chinese, new research abstracts, Python code and worked maths. At every token we checked whether its first guess for the next one was right. Then we changed the loop and ran the same texts again. [](#fig-variants) shows the main changes.

<figure class="figure" id="fig-variants" data-draw="loop/variants">
<figcaption>The main versions of the loop we compared. The white tanks are gates, filled as far as they open on average.</figcaption>
</figure>

[](#fig-changes) shows how often each version’s first guess is right.

<figure class="figure" id="fig-changes" data-loop="changes">
<p class="chart-title">How often the first guess for the next token is right</p>
<p class="key"><span><i class="gradient"></i>as released</span> <span><i class="change"></i>loop changed</span></p>
<ul class="bars ">
<li><p>As released: two passes</p><p class="value">64.3%</p><div class="track"><s style="left:80.34%"></s><i class="gradient" style="left:0.00%;width:80.34%"></i></div></li>
<li><p>Only one pass</p><p class="value">50.5%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:63.09%"></i></div></li>
<li><p>One pass, with its gate fully open</p><p class="value">56.7%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:70.85%"></i></div></li>
<li><p>Second pass can’t see its own notes</p><p class="value">62.0%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:77.47%"></i></div></li>
<li><p>Same two gate settings for every token</p><p class="value">64.1%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:80.07%"></i></div></li>
<li><p>A third pass added</p><p class="value">64.6%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:80.75%"></i></div></li>
<li><p>A fourth pass added</p><p class="value">64.3%</p><div class="track"><s style="left:80.34%"></s><i class="" style="left:0.00%;width:80.42%"></i></div></li>
</ul>
<figcaption>200 texts of 512 tokens, 102,200 guesses for each bar. The dashed line marks the model as released.</figcaption>
</figure>

One pass instead of two costs 14 points, and every one of the 200 texts got worse. Part of the reason is the first gate, which still lets only about a tenth of that one pass through. Open it fully and one pass costs 8 points.

To see how bad that is, we compared it with a different kind of damage. Leaving out the first 14 of the 24 layers that come after the loop costs about as much, 15 points against 14. Then we asked every version the same questions ([](#table-damage)): facts about people and places, exam questions, one-step sums, and trails of links such as “h = H, H = S, S = 7: what is h?”. The next section says more about them.

<figure class="figure tabular" id="table-damage" data-loop="damage">
<table class="full">
<thead><tr><th scope="col">Share right</th><th scope="col">As released</th><th scope="col">One pass</th><th scope="col">First 14 later layers left out</th><th scope="col">One pass, gate fully open</th><th scope="col">Blind guess</th></tr></thead>
<tbody>
<tr><th scope="row">Facts</th><td>84%</td><td>29%</td><td>80%</td><td>67%</td><td>10%</td></tr>
<tr><th scope="row">Exam questions, knowledge</th><td>76%</td><td>31%</td><td>69%</td><td>53%</td><td>about 10%</td></tr>
<tr><th scope="row">Exam questions, calculation</th><td>53%</td><td>21%</td><td>40%</td><td>31%</td><td>about 10%</td></tr>
<tr><th scope="row">Following links</th><td>43%</td><td>18%</td><td>40%</td><td>35%</td><td>20%</td></tr>
<tr><th scope="row">One-step sums</th><td>64%</td><td>5%</td><td>8%</td><td>4%</td><td>10%</td></tr>
</tbody>
</table>
<figcaption>What is left after each kind of damage. 500 facts from PopQA, 1,210 exam questions from MMLU-Pro, 960 link questions and 120 one-step sums, each answered with a single letter or digit. For the links, a blind guess means picking one of the five digits on the page.</figcaption>
</figure>

Without the later layers, the model still knows most of its facts and still follows links, but it can no longer do sums. Without the second pass it does badly on everything. Facts fall from 84% to 29%, and its scores on links and sums are no better than guessing. Opening the first gate fully brings back most of the facts, but not the sums.

That isn’t a fair picture of a model built without a loop. GLM-5.4 learned to hand over a half-finished result after the first pass, and we cut it off there. So this shows how much the model relies on its second pass. It doesn’t show that a looped model beats a normal one of the same size.

Taking a pass away breaks the model. What if we add one?

## What happens with extra passes

The loop can also run three, four or eight times, although the model was only built for two. It has just two gates, so we used the second one again for every extra pass. It opens less each time: 53% on the second pass, about 20% on the third and 19% on the fourth. Each extra pass reads the first pass’s notes and its own last 128 tokens, just as the second pass does.

We asked it 3,630 questions. The facts and the exam questions are multiple choice, mostly with ten options, and the rest have a single digit as the answer. The model couldn’t write anything first. We took the letter or digit it rated likeliest, so any working had to happen inside the layers. The sums need nothing but steps, such as this one:

> Start with 8. Multiply by 9. What digit do you end with?

Only the last digit counts, so the answer is 2. As released, GLM-5.4 gets 77 of 120 one-step sums right. When it is wrong, it usually hands back the number it started with, here 8, as if it had read the question and never done the sum. With one pass it does that on 90 of the 120. [](#fig-stopped) shows what more passes do about it.

<figure class="figure" id="fig-stopped" data-loop="stopped">
<p class="chart-title">One-step sums: does the model do the step, or hand back the number it started with?</p>
<p class="key"><span><i class="gradient"></i>right</span> <span><i class="lost"></i>gives back the starting number</span> <span><i class="other"></i>another wrong digit</span></p>
<ul class="bars">
<li><p>One pass</p><p class="value">6 right</p><div class="track split" role="img" aria-label="6 right, 90 gave back the starting number, 24 another wrong digit"><i class="gradient" style="left:0.00%;width:5.00%"></i><i class="lost" style="left:5.00%;width:75.00%"></i><i class="other" style="left:80.00%;width:20.00%"></i></div></li>
<li><p>Two passes <span class="small">as released</span></p><p class="value">77 right</p><div class="track split" role="img" aria-label="77 right, 33 gave back the starting number, 10 another wrong digit"><i class="gradient" style="left:0.00%;width:64.17%"></i><i class="lost" style="left:64.17%;width:27.50%"></i><i class="other" style="left:91.67%;width:8.33%"></i></div></li>
<li><p>Three passes</p><p class="value">106 right</p><div class="track split" role="img" aria-label="106 right, 7 gave back the starting number, 7 another wrong digit"><i class="gradient" style="left:0.00%;width:88.33%"></i><i class="lost" style="left:88.33%;width:5.83%"></i><i class="other" style="left:94.17%;width:5.83%"></i></div></li>
<li><p>Four passes</p><p class="value">114 right</p><div class="track split" role="img" aria-label="114 right, 2 gave back the starting number, 4 another wrong digit"><i class="gradient" style="left:0.00%;width:95.00%"></i><i class="lost" style="left:95.00%;width:1.67%"></i><i class="other" style="left:96.67%;width:3.33%"></i></div></li>
<li><p>Six passes</p><p class="value">116 right</p><div class="track split" role="img" aria-label="116 right, 2 gave back the starting number, 2 another wrong digit"><i class="gradient" style="left:0.00%;width:96.67%"></i><i class="lost" style="left:96.67%;width:1.67%"></i><i class="other" style="left:98.33%;width:1.67%"></i></div></li>
<li><p>Eight passes</p><p class="value">118 right</p><div class="track split" role="img" aria-label="118 right, 2 gave back the starting number, 0 another wrong digit"><i class="gradient" style="left:0.00%;width:98.33%"></i><i class="lost" style="left:98.33%;width:1.67%"></i></div></li>
</ul>
<figcaption>120 questions such as “Start with 8. Multiply by 9. What digit do you end with?”, where only the last digit is kept. No written working allowed.</figcaption>
</figure>

A third and a fourth pass each turn more of those into right answers. They also help the model follow links. Each of those questions shows 40 shuffled lines, such as h = H, H = S and S = 7. The lines form five separate trails that end in five different digits, and the model has to say which digit one letter leads to. [](#fig-trail) has an example with three links.

<figure class="figure" id="fig-trail" data-draw="loop/trail">
<figcaption>A question of the kind we asked. The three lines that matter are marked here; the model has to find them itself. The other lines belong to the rest of this trail and to four others.</figcaption>
</figure>

Extra passes help on trails of two or three links, but hardly on longer ones ([](#fig-hops)).

<figure class="figure" id="fig-hops" data-loop="hops">
<p class="chart-title">Four passes get further than two, up to a point</p>
<p class="key"><span><i class="c"></i>one pass</span> <span><i class="a"></i>two passes, as released</span> <span><i class="b"></i>four passes</span></p>
<div class="two">
<div>
<p class="chart-title">Follow the links</p>
<p class="small">“h = H”, “H = S”, “S = 7”: what is h?</p>
<div class="lines " role="img" aria-label="Follow the links: share right by number of steps, with one, two and four passes">
<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100M0 75.00H100M0 50.00H100M0 25.00H100M0 0.00H100"/><path class="c" d="M0.00 30.83L14.29 78.33L28.57 87.50L42.86 90.83L57.14 92.50L71.43 91.67L85.71 92.50L100.00 94.17"/><path class="a" d="M0.00 0.83L14.29 15.00L28.57 49.17L42.86 69.17L57.14 76.67L71.43 80.00L85.71 82.50L100.00 84.17"/><path class="b" d="M0.00 0.00L14.29 2.50L28.57 34.17L42.86 64.17L57.14 72.50L71.43 80.83L85.71 83.33L100.00 85.83"/></svg>
<i class="c" style="left:0.00%;top:30.83%"></i><i class="c" style="left:14.29%;top:78.33%"></i><i class="c" style="left:28.57%;top:87.50%"></i><i class="c" style="left:42.86%;top:90.83%"></i><i class="c" style="left:57.14%;top:92.50%"></i><i class="c" style="left:71.43%;top:91.67%"></i><i class="c" style="left:85.71%;top:92.50%"></i><i class="c" style="left:100.00%;top:94.17%"></i><i class="a" style="left:0.00%;top:0.83%"></i><i class="a" style="left:14.29%;top:15.00%"></i><i class="a" style="left:28.57%;top:49.17%"></i><i class="a" style="left:42.86%;top:69.17%"></i><i class="a" style="left:57.14%;top:76.67%"></i><i class="a" style="left:71.43%;top:80.00%"></i><i class="a" style="left:85.71%;top:82.50%"></i><i class="a" style="left:100.00%;top:84.17%"></i><i class="b" style="left:0.00%;top:0.00%"></i><i class="b" style="left:14.29%;top:2.50%"></i><i class="b" style="left:28.57%;top:34.17%"></i><i class="b" style="left:42.86%;top:64.17%"></i><i class="b" style="left:57.14%;top:72.50%"></i><i class="b" style="left:71.43%;top:80.83%"></i><i class="b" style="left:85.71%;top:83.33%"></i><i class="b" style="left:100.00%;top:85.83%"></i><span class="y" style="top:100.00%">0%</span><span class="y" style="top:75.00%">25%</span><span class="y" style="top:50.00%">50%</span><span class="y" style="top:25.00%">75%</span><span class="y" style="top:0.00%">100%</span><span class="x" style="left:0.00%">1</span><span class="x" style="left:14.29%">2</span><span class="x" style="left:28.57%">3</span><span class="x" style="left:42.86%">4</span><span class="x" style="left:57.14%">5</span><span class="x" style="left:71.43%">6</span><span class="x" style="left:85.71%">7</span><span class="x" style="left:100.00%">8</span>
</div>
<p class="under" aria-hidden="true">links to follow</p>
</div>
<div>
<p class="chart-title">Do the sums</p>
<p class="small">Start with 4, add 3, times 9: last digit?</p>
<div class="lines " role="img" aria-label="Do the sums: share right by number of steps, with one, two and four passes">
<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100M0 75.00H100M0 50.00H100M0 25.00H100M0 0.00H100"/><path class="c" d="M0.00 95.00L14.29 80.00L28.57 88.33L42.86 90.83L57.14 89.17L71.43 92.50L85.71 91.67L100.00 89.17"/><path class="a" d="M0.00 35.83L14.29 26.67L28.57 70.00L42.86 86.67L57.14 89.17L71.43 92.50L85.71 95.00L100.00 92.50"/><path class="b" d="M0.00 5.00L14.29 18.33L28.57 66.67L42.86 81.67L57.14 88.33L71.43 87.50L85.71 89.17L100.00 90.00"/></svg>
<i class="c" style="left:0.00%;top:95.00%"></i><i class="c" style="left:14.29%;top:80.00%"></i><i class="c" style="left:28.57%;top:88.33%"></i><i class="c" style="left:42.86%;top:90.83%"></i><i class="c" style="left:57.14%;top:89.17%"></i><i class="c" style="left:71.43%;top:92.50%"></i><i class="c" style="left:85.71%;top:91.67%"></i><i class="c" style="left:100.00%;top:89.17%"></i><i class="a" style="left:0.00%;top:35.83%"></i><i class="a" style="left:14.29%;top:26.67%"></i><i class="a" style="left:28.57%;top:70.00%"></i><i class="a" style="left:42.86%;top:86.67%"></i><i class="a" style="left:57.14%;top:89.17%"></i><i class="a" style="left:71.43%;top:92.50%"></i><i class="a" style="left:85.71%;top:95.00%"></i><i class="a" style="left:100.00%;top:92.50%"></i><i class="b" style="left:0.00%;top:5.00%"></i><i class="b" style="left:14.29%;top:18.33%"></i><i class="b" style="left:28.57%;top:66.67%"></i><i class="b" style="left:42.86%;top:81.67%"></i><i class="b" style="left:57.14%;top:88.33%"></i><i class="b" style="left:71.43%;top:87.50%"></i><i class="b" style="left:85.71%;top:89.17%"></i><i class="b" style="left:100.00%;top:90.00%"></i><span class="y" style="top:100.00%">0%</span><span class="y" style="top:75.00%">25%</span><span class="y" style="top:50.00%">50%</span><span class="y" style="top:25.00%">75%</span><span class="y" style="top:0.00%">100%</span><span class="x" style="left:0.00%">1</span><span class="x" style="left:14.29%">2</span><span class="x" style="left:28.57%">3</span><span class="x" style="left:42.86%">4</span><span class="x" style="left:57.14%">5</span><span class="x" style="left:71.43%">6</span><span class="x" style="left:85.71%">7</span><span class="x" style="left:100.00%">8</span>
</div>
<p class="under" aria-hidden="true">steps</p>
</div>
</div>
<details class="numbers"><summary>See the numbers</summary>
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
</details>
<figcaption>120 questions for each point. A blind guess is right 10% of the time on the sums, and 20% on the links if it picks a digit from the page. Just repeating the starting number is right on 22% of the two-step sums and only 4% of the one-step sums, which is part of why two passes do better on two steps than on one.</figcaption>
</figure>

We asked the one-step and two-step sums, the trails of two links and 100 of the facts again in llama.cpp, a separate program that runs the same model. It agreed with our first run, as [](#table-again) shows.

<figure class="figure tabular" id="table-again" data-loop="again">
<table>
<thead><tr><th scope="col">Right answers</th><th scope="col">One pass</th><th scope="col">Two</th><th scope="col">Three</th><th scope="col">Four</th></tr></thead>
<tbody>
<tr><th scope="row">One-step sums</th><td>8 (6)</td><td>83 (77)</td><td>104 (106)</td><td>116 (114)</td></tr>
<tr><th scope="row">Two-step sums</th><td>20 (24)</td><td>84 (88)</td><td>96 (90)</td><td>98 (98)</td></tr>
<tr><th scope="row">Trails of two links</th><td>27 (26)</td><td>103 (102)</td><td>113 (110)</td><td>116 (117)</td></tr>
<tr><th scope="row">Facts</th><td>29 (28)</td><td>81 (81)</td><td>84 (82)</td><td>82 (82)</td></tr>
</tbody>
</table>
<figcaption>The same questions in a second program. Out of 120 questions in each row, or 100 for the facts. In brackets: our first run, which used Transformers.</figcaption>
</figure>

[](#fig-passes) puts all the questions side by side, with up to eight passes.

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
<p class="small">Sums and links with no written working</p>
<div class="lines named" role="img" aria-label="Working in steps: share right with one to eight passes">
<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100M0 75.00H100M0 50.00H100M0 25.00H100M0 0.00H100"/><path class="c" d="M14.29 0V100"/><path class="a" d="M0.00 95.00L14.29 35.83L28.57 11.67L42.86 5.00L57.14 3.33L71.43 3.33L100.00 1.67"/><path class="b" d="M0.00 82.29L14.29 57.19L28.57 53.96L42.86 52.92L57.14 52.19L71.43 53.12L100.00 54.17"/><path class="d" d="M0.00 89.58L14.29 73.54L28.57 68.96L42.86 65.83L57.14 64.79L71.43 64.69L100.00 66.46"/></svg>
<i class="a" style="left:0.00%;top:95.00%"></i><i class="a" style="left:14.29%;top:35.83%"></i><i class="a" style="left:28.57%;top:11.67%"></i><i class="a" style="left:42.86%;top:5.00%"></i><i class="a" style="left:57.14%;top:3.33%"></i><i class="a" style="left:71.43%;top:3.33%"></i><i class="a" style="left:100.00%;top:1.67%"></i><i class="b" style="left:0.00%;top:82.29%"></i><i class="b" style="left:14.29%;top:57.19%"></i><i class="b" style="left:28.57%;top:53.96%"></i><i class="b" style="left:42.86%;top:52.92%"></i><i class="b" style="left:57.14%;top:52.19%"></i><i class="b" style="left:71.43%;top:53.12%"></i><i class="b" style="left:100.00%;top:54.17%"></i><i class="d" style="left:0.00%;top:89.58%"></i><i class="d" style="left:14.29%;top:73.54%"></i><i class="d" style="left:28.57%;top:68.96%"></i><i class="d" style="left:42.86%;top:65.83%"></i><i class="d" style="left:57.14%;top:64.79%"></i><i class="d" style="left:71.43%;top:64.69%"></i><i class="d" style="left:100.00%;top:66.46%"></i><span class="y" style="top:100.00%">0%</span><span class="y" style="top:75.00%">25%</span><span class="y" style="top:50.00%">50%</span><span class="y" style="top:25.00%">75%</span><span class="y" style="top:0.00%">100%</span><span class="x" style="left:0.00%">1</span><span class="x" style="left:14.29%">2</span><span class="x" style="left:28.57%">3</span><span class="x" style="left:42.86%">4</span><span class="x" style="left:57.14%">5</span><span class="x" style="left:71.43%">6</span><span class="x" style="left:85.71%">7</span><span class="x" style="left:100.00%">8</span><span class="end" style="top:1.67%">One-step sums</span><span class="end" style="top:54.17%">All links</span><span class="end" style="top:66.46%">All sums</span>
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
</details>
<figcaption>The dashed line marks the model as released, with two passes. “All” means one to eight steps together. The calculation exam questions are in the table.</figcaption>
</figure>

The gains stop at about five passes, and by then the model has started to pay for them. With eight passes it gets 80% of the facts right instead of 84%, and its first guesses on ordinary text drop by 3 points.

The help is also narrow. Exam questions in subjects that lean on calculation, such as maths, physics and engineering, stayed within a point of 53% up to five passes and fell to 43% with eight. Sums of five steps or more stay close to guessing either way.

Thinking Machines, another AI company, [saw the same pattern](https://thinkingmachines.ai/news/inkling-2-mini/) in November. It trained a research model to run anywhere from one to five passes. More passes let that model work through more steps, but it knew no more facts.

Extra passes can also go wrong. The company’s Inkling 2 Mini is built for three, and in [one outside test](https://huggingface.co/Ex0bit/Inkblot-2-mini) it got stuck repeating itself when it wrote out maths with a fourth.

So how often the loop runs matters. We looked next at the other part of it, the gates.

## Fixed gates work almost as well

Z.ai says the gates adjust to each token, and they do. Across 98% of the tokens, the widest setting of each gate is about twice the narrowest. For the first gate, though, that only means going from 7% to 14% ([](#fig-gates)).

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
<figcaption>How often each gate setting turned up over 102,200 tokens. At 0% the pass is thrown away, at 100% all of it is kept. The first token of each text is left out: it gets its own settings, about 49% and 8%.</figcaption>
</figure>

Z.ai also says the first pass writes more on harder tokens. We looked for that in the gate, and measured how hard a token is in five ways:

- how surprising the token itself was
- how badly the model guessed the next one with two passes
- how badly it guessed the next one with one pass
- how unsure the model was before the loop, if you force a guess out of it that early
- how unsure it was at the end

By all five, the average first gate stays between 9% and 12%, and the hardest tenth of tokens gets about the same as the easiest tenth, or less. How much the pass writes also depends on how big a change its layers ask for, so we measured that too. By four of the five, the first pass writes a little less on the hardest tokens than on the easiest. By the other one, how unsure the model was before the loop, it writes almost twice as much, because the layers ask for a bigger change there.

Two kinds of token do open the first gate wide. The very first token of a text opens it to about 49%. The first comma or lone space opens it to about 87%, in all 199 texts that have one. Later ones get about 9%, close to everything else. Something similar is known from other models. LLaMA2 7B, for example, puts a few [huge internal values](https://arxiv.org/abs/2402.17762) on the first word and on the first full stop or line break of a text.

The second gate follows the kind of token. It opens widest on words like “such”, “value”, “where” and “find”, and least on code symbols and spaces.

To test whether each token needs its own setting, we replaced the settings with fixed ones, the same for every token. [](#fig-sweep) shows how well each setting does.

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

The rough level matters: the first gate can sit anywhere from about 10% to 30%, and the second anywhere from about 50% up. Within that, it can be the same for every token. Fix both gates at their averages and the model loses 0.2 points. Give every token the settings of some other token and it loses 0.2 as well. On the one-step sums, the fixed gates even did better, 76% against 64%.

The gates are also a poor guide to which tokens could skip the second pass. A good one would have been a handy way to save time. Skip it for a random quarter of the tokens and the model loses 2.4 points. Pick the quarter with the narrowest second gate instead, and it still loses 1.7.

A small gate can still mean a big change. The first pass works out a change about 12 times the size of the token’s own numbers. A tenth of that is still bigger than what the token came in with.

That raises the question of what the second pass adds, when the first has already written so much.

## The second pass does different work

Each looped layer holds 256 **experts**, which are small networks that each do part of the work. A **router** picks 8 of them for every token. By the second pass the token’s numbers have changed, so the router picks again ([](#fig-experts)).

<figure class="figure" id="fig-experts" data-draw="loop/experts">
<figcaption>One looped layer and one token, as an example. Four of the eight experts are the same on both passes here, which is close to the average.</figcaption>
</figure>

On average, 4 or 5 of the 8 stay the same. Two different tokens of a text share far fewer, as [](#fig-same) shows.

<figure class="figure" id="fig-same" data-loop="experts">
<p class="chart-title">How often the same experts are picked</p>
<ul class="bars ">
<li><p>The same token, first and second pass</p><p class="value">57%</p><div class="track"><i class="gradient" style="left:0.00%;width:56.66%"></i></div></li>
<li><p>Two different tokens of a text, same pass</p><p class="value">13%</p><div class="track"><i class="" style="left:0.00%;width:12.90%"></i></div></li>
<li><p>Picked blindly</p><p class="value">3%</p><div class="track"><i class="" style="left:0.00%;width:3.12%"></i></div></li>
</ul>
<figcaption>Averages over the 28 looped layers and 40 texts.</figcaption>
</figure>

When we forced the second pass to use the first pass’s experts, the model lost 0.7 points, against 14 for losing the whole pass. So picking new experts helps, but it is a small part of what the second pass does.

When the second pass looks back at earlier tokens, about three quarters of its attention goes to the first pass’s notes and a quarter to its own. Its own notes still matter: without them the model loses 2.3 points. Keeping them for the last 32 tokens is nearly enough, so Z.ai’s 128 leaves plenty of room.

All of this happens inside the model, before it has written a word. That is not how it normally answers.

## Writing the steps down helps far more

GLM-5.4 normally writes its reasoning down before it answers. Every token it writes gets a trip through all 106 layer runs, and later tokens can read what is already there ([](#fig-written)).

<figure class="figure" id="fig-written" data-draw="loop/written">
<figcaption>The same sum done in two ways. The steps are the first three of the example below.</figcaption>
</figure>

So we took 40 of the longest sums and 40 of the longest trails of links, with eight steps each, and let it write, with its reasoning effort set to low. This is all the reasoning it wrote for one of the sums:

> 9-4=5, +3=8, +3=11→1, ×7=7, +4=11→1, -2=-1→9, ×9=81→1, -5=-4→6.

The arrow keeps the last digit. The question also says to add 10 when a result falls below zero, so -1 becomes 9 and -4 becomes 6. [](#fig-scores) has the scores.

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
<figcaption>The same 40 sums and 40 trails of links each time. For the written answers, the model was set to its low reasoning effort.</figcaption>
</figure>

It used about 50 tokens for a sum and 30 for a trail of links.

Writing only helps if each small step comes out right, and for that the model needs its second pass. With one pass, it got 3 of the 40 sums right even in writing. It made slips such as “9, then subtract 4 => 6”, and 33 of its 40 answers ran into our limit of 250 tokens.

Extra passes cost time as well. On our Colab machine, one answer at a time, the model wrote 20 tokens per second with two passes, 17 with three and 14 with four. They are good for a step or two, but they don’t replace writing the steps down.

## What we can’t say yet

- **Our copy is compressed.** The gates are identical to Z.ai’s originals, but the layers around them are rougher. An extra pass may partly be repairing that damage. Only the full model can settle it.
- **The long texts were few.** We used nine, each 8,192 tokens long. The shorter texts never reach the point where the model has to pick what to read.
- **The questions were simple on purpose.** Links and sums are easy to score, but they are not everyday work.
- **Single guesses are noisy.** Reading the same text in a different batch changes about 6% of the model’s first guesses, probably because of rounding. Two programs differ more: with two passes, llama.cpp and Transformers picked the same digit on 91 of the 120 one-step sums. Their totals are close, 83 and 77 right, so we only trust totals and averages.
- **The code is days old.** GLM-5.4 support was merged into llama.cpp on 24 December and was still waiting in Transformers when we ran this. We used the versions from the pull requests, plus our own code to load the compressed file into Transformers. The written answers, the speeds and the second run of the questions come from llama.cpp, everything else from Transformers.

## Run it yourself

Everything is in [one notebook](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/glm54_loop_study.ipynb): the code that changes the loop, the questions, the measurements and our logs. It is a tidied copy of what we ran, and we haven’t run that copy from top to bottom. It needs a Colab G4, which has an RTX PRO 6000 with 96 GB, and four to five hours. The model file is a 185 GB download, [the IQ1_M copy by Atomic Chat](https://huggingface.co/AtomicChat/GLM-5.4-GSQ-RCO-GGUF). The looped layers stay on the GPU, and most of the others wait in the machine’s main memory until they are needed.

If you only want to try one thing, add a third pass. In the notebook that is one number.
