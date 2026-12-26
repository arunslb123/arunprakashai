---
title: "Don’t ask a model to grade its drawing. Ask which one is better."
searchTitle: "Can a small model grade its own drawings? Grades vs “which one is better?”"
description: "A small model draws in SVG and learns from its own verdicts. A grade is part luck and part taste. Comparing two drawings works better, as a test and as a teacher."
date: 2026-12-26T18:00:00Z
topic: models
cover:
  idea: "Which one is better?"
  motif: versus
  ground: deep
tags: ["GLM-4.6V-Flash", "reinforcement learning", "GRPO", "LLM as a judge", "self-verification", "SVG", "LoRA", "Gemma 4", "Qwen3-VL", "Google Colab"]
---

**A small model that learns from its own verdicts draws better when it compares two drawings than when it grades them one at a time.** A grade for a single drawing has two troubles. One is **luck**: ask again, and you get another grade. The other is **taste**: the model reacts to things that have nothing to do with the question, and it does so every time. Each idea in this post takes out some of the one or some of the other.

The model is GLM-4.6V-Flash, which has 9 billion weights. It draws pictures as code, a frozen copy of it judges them, and it learns from the verdicts. We asked for the verdict in five ways and trained the model 15 times on one Colab GPU.

- **As a judge.** We damaged 300 clean drawings a little. Going by the grades it writes, the model prefers the undamaged drawing 51% of the time, which is hardly better than a coin toss. Asked which of the two is better, it gets 86%.
- **As a teacher.** After the training, a bigger model compared the drawings. In 17 of 18 match-ups it preferred the model that had learned from pairs of drawings to the one that had learned from single grades. The last one was a draw.
- **Over time.** Single grades wear out. After 16 of 48 rounds, the models that learned from them drew worse again, and some of them still gave themselves better and better grades.

[](#fig-judge) lets you be the judge first. Pick the better drawing in each pair. Then see what the model said when we asked it in our five ways.

<figure class="figure" id="fig-judge" data-grades-demo="judge">
<p class="chart-title">Pair 1 of 10: manual wheelchair</p>
<p class="say">In the left one, one part is missing. That is 4.1% of the picture. This is one example. Judging the pairs yourself needs scripts.</p>
<div class="pick">
<div class="bad"><span class="frame"><img src="/data/grades/still-bad.svg" alt="Manual wheelchair, damaged"><i class="ring" style="left:41.4%;top:51.0%;width:41.3%;height:41.0%"></i></span><span class="name">damaged</span></div>
<div class="good"><span class="frame"><img src="/data/grades/still-good.svg" alt="Manual wheelchair, undamaged"></span><span class="name">undamaged</span></div>
</div>
<table>
<thead><tr><th scope="col">Judge</th><th scope="col">Left</th><th scope="col">Right</th><th scope="col">All pairs</th></tr></thead>
<tbody>
<tr><th scope="row" class="written">One letter</th><td class="bad">B D C<span class="mark">✗</span></td><td class="even">D B D</td><td class="count">51%</td></tr>
<tr><th scope="row" class="odds">The odds</th><td class="bad">0.839<span class="mark">✗</span></td><td class="even">0.836</td><td class="count">60%</td></tr>
<tr><th scope="row" class="odds4">The odds, four wordings</th><td class="bad">0.858<span class="mark">✗</span></td><td class="even">0.856</td><td class="count">74%</td></tr>
<tr><th scope="row" class="pairs">Two grades</th><td class="bad">0.720<span class="mark">✗</span></td><td class="even">0.621</td><td class="count">67%</td></tr>
<tr><th scope="row" class="choice">Which one is better?</th><td class="even">38%</td><td class="good">62%<span class="mark">✓</span></td><td class="count">86%</td></tr>
</tbody>
</table>
<figcaption>Ten pairs from our test, two for each size of damage, drawn at random. All answers are from GLM-4.6V-Flash. The odds and picks were saved in the test, and the letters are rolled anew on your device from the saved odds. The last column counts all 1,330 pairs. Drawings: <a href="https://github.com/jdecked/twemoji">Twemoji</a>, CC BY 4.0, damaged by us.</figcaption>
</figure>

Some pairs are hard for people too, and ten are too few to rank the judges. That is what the last column is for.

<h2 class="bare">If you have two minutes</h2>

[](#table-short) has the whole story. Each way of asking repairs something in the one before it.

<figure class="figure tabular" id="table-short">
<table class="full">
<thead><tr><th scope="col">What we ask for</th><th scope="col">What was wrong before it</th><th scope="col">What it does about it</th><th scope="col">Finds the damage</th><th scope="col">Drawings after training</th></tr></thead>
<tbody>
<tr><th scope="row">One letter</th><td>Someone has to judge the drawings</td><td>The model looks at one drawing and writes a grade from A to T</td><td>51%</td><td>56%</td></tr>
<tr><th scope="row">The odds</th><td>The letter is a roll of the dice</td><td>Reads the chance of every letter and takes the average</td><td>60%</td><td>69%</td></tr>
<tr><th scope="row">The odds, four wordings</th><td>One wording has whims of its own</td><td>Asks in four wordings and averages again</td><td>74%</td><td>64%</td></tr>
<tr><th scope="row">Two grades</th><td>A drawing on its own has nothing to be measured against</td><td>Shows two drawings side by side and grades both</td><td>67%</td><td>78%</td></tr>
<tr><th scope="row">Which one is better?</th><td>Nearly every drawing gets about the same grade</td><td>Shows two drawings and asks for one pick, in both orders</td><td>86%</td><td>82%</td></tr>
</tbody>
</table>
<figcaption>Five ways to ask the same model for its verdict. “Finds the damage” is how often it prefers the undamaged drawing. “Drawings after training” is how often Gemma 4 31B prefers what the trained model draws to what the untrained one draws. In both, 50% is a coin toss.</figcaption>
</figure>

So comparing beats grading, both as a test and as a teacher. The last two rows are too close in the training to say which of them teaches better.

Every section that explains something ends with one line you can say out loud. If you know a part, read that line and move on.

By the end you’ll be able to read this formula. It is the score behind [a model that taught itself to paint](https://github.com/OpenVerify-AI/Paint-RL#fine-grained-self-verification-rewards), and nearly every sign in it is there to take out luck or taste.

$$
R(x,\tau)=\frac{1}{CK}\sum_{c=1}^{C}\sum_{k=1}^{K}\sum_{g=1}^{G}p_\theta(v_g\mid x,c,\tau)\,\phi(v_g)
$$

## Why look at this now

On 24 December, Jacky Kwok [showed that model](https://x.com/jackyk02/status/2135891090784063877). It writes a small program for each painting. A copy of the same model looks at the result and grades it, and the grades are what it learns from. [The write-up](https://open-verify.com/open-ended-rl) reports that a finer way of grading reached the same quality in fewer training steps. The plain grade needed 1.2 to 1.7 times as many.

We liked it and wanted to know which part of the finer way does the work. It changes four things at once. The model sees two paintings side by side. It grades on 20 levels where the plain way has 10. We read the chances it gives to every level, and ignore the grade it writes. And all of this is done four times. That makes 120 questions for every five paintings, where the plain way asks 15.

So we took a similar problem that fits on one GPU. A small open model that can look at pictures draws in SVG, the code that web pages use for drawings. First we go through the ways of asking, one repair at a time, and test whether each one notices a mistake that we made on purpose. Then we train the model with each of them, and let other models judge what it draws.

## How a model learns from grades

[](#fig-loop) shows how the training works for one request. The model gets a request, such as “a table lamp”, and draws it five times. A **frozen copy** of the model, one that never changes, gives each picture a score. Then the model’s weights move a little, so that it draws more like the lamps that scored high and less like the ones that scored low. One round does this for eight requests. This is **reinforcement learning**, and what the model learns from is called the **reward**.

<figure class="figure" id="fig-loop" data-draw="grades/loop">
<figcaption>One request in the first round of a real run with GLM-4.6V-Flash. Each lamp is compared with the other four. Its score is the average chance the frozen copy gives it of being the better one.</figcaption>
</figure>

Here is the same step in code, with the numbers of these five lamps:

```python
score  = torch.tensor([0.56, 0.90, 0.69, 0.01, 0.34])    # the five lamps
opens  = torch.tensor([1., 1., 1., 1., 1.])              # does the code open?
length = torch.tensor([1., 1., 1., 0., 1.])              # the fourth is too short
reward = 0.05*opens + 0.05*length + 0.90*score           # 0.60 0.91 0.72 0.06 0.41
push   = (reward - reward.mean()) / reward.std(correction=0)   # 0.2 1.3 0.6 -1.7 -0.5
loss   = -(push * logp).sum() / tokens
```

`logp` is the logarithm of the chance that the model gave to the code it wrote. Making the loss smaller makes the drawings with a positive push more likely, and the ones with a negative push less likely. That is all the learning there is.

The line with `push` is the one to remember. It takes the average of the five off each reward, and divides by how far the five are spread out. (The idea comes from [GRPO](https://arxiv.org/abs/2402.03300), which many reasoning models are trained with. Ours is its plainest form.) Two things follow from it.

- **Only differences count.** If all five lamps get the same reward, nothing is learned from them.
- **Small differences push as hard as big ones.** Five scores that lie 0.01 apart are stretched until they push about as hard as five that lie 0.9 apart. So a judge that can hardly tell the five apart still teaches. It teaches whatever small differences it happens to give. The authors of [Pref-GRPO](https://arxiv.org/abs/2508.20751), who train image models, call this an *illusory advantage*.

In [](#fig-group) you can change the judge and see what the model would learn from the same five drawings.

<figure class="figure" id="fig-group" data-grades-demo="group">
<p class="chart-title">“a table lamp”, judged with “which one is better?”</p>
<div class="five">
<p class="label">Drawing</p>
<div class="frame"><img src="/data/grades/lamp-1.svg" alt="Drawing 1"></div>
<div class="frame"><img src="/data/grades/lamp-2.svg" alt="Drawing 2"></div>
<div class="frame"><img src="/data/grades/lamp-3.svg" alt="Drawing 3"></div>
<div class="frame"><img src="/data/grades/lamp-4.svg" alt="Drawing 4"></div>
<div class="frame"><img src="/data/grades/lamp-5.svg" alt="Drawing 5"></div>
<p class="label">Score</p>
<p class="number">0.558</p>
<p class="number">0.903</p>
<p class="number">0.692</p>
<p class="number">0.010</p>
<p class="number">0.337</p>
<p class="label">Reward</p>
<p class="number">0.602</p>
<p class="number">0.912</p>
<p class="number">0.723</p>
<p class="number">0.059</p>
<p class="number">0.403</p>
<p class="label">Push</p>
<div class="push up" style="--size:0.106"><i></i><span>+0.2</span></div>
<div class="push up" style="--size:0.638"><i></i><span>+1.3</span></div>
<div class="push up" style="--size:0.314"><i></i><span>+0.6</span></div>
<div class="push down" style="--size:0.824"><i></i><span>−1.6</span></div>
<div class="push down" style="--size:0.234"><i></i><span>−0.5</span></div>
</div>
<p class="say">The model will draw more like number 2 and less like number 4. Changing the judge needs scripts.</p>
<figcaption>Requests from the first round of one of our trainings. Each was drawn five times by the untrained model and graded by GLM-4.6V-Flash in all five ways. The reward is 0.05 for code that opens, 0.05 for a normal length and 0.90 times the score. The push is how far a reward lies above or below the group’s average, measured in units of the group’s spread.</figcaption>
</figure>

**Say it:** the model draws five times, a judge scores them, and the model moves towards the ones above the group’s average. The judge only has to put five similar drawings in the right order.

## A written grade is a dice roll

The plain way is to ask for a grade. We ask for a letter from A, the best, to T, the worst, on three points: does the drawing show what was asked for, is it drawn well, and does it look good as a whole.

When a model writes a letter, it first gives every letter a chance. Then one is picked at random, the likely ones more often. We call those chances the **odds**. [](#fig-cat) shows them for a cat from Twemoji, a free set of emoji, and for a copy in which the two legs on the far side have slipped forward and up.

<figure class="figure" id="fig-cat" data-draw="grades/cat">
<figcaption>GLM-4.6V-Flash on the two cats, averaged over the three points. The upper chart is about one drawing at a time. The bar below is for both side by side, and we get to it soon.</figcaption>
</figure>

The undamaged cat can get a B or a D, and both are about as likely. Which one it gets is luck. If A counts as 1 and T as 0, the average of its three letters moves by about 0.07 from one try to the next. The slipped legs move it by 0.002.

But why roll the dice at all? The odds are already there, one step before the letter. From them you can work out the average of all the rolls you could make.

```python
scores = model(**question).logits[0, -1]     # one number for every token it knows
odds   = scores[letters].softmax(-1)         # the chance of A, B, C … T
letter = odds.multinomial(1)                 # what it writes: one roll
grade  = odds @ torch.linspace(1, 0, 20)     # the average of all rolls
```

This costs the same as a written letter, and there is no luck left in it. It isn’t new. [G-Eval](https://arxiv.org/abs/2303.16634) graded texts this way in 2023.

How much does it help? [](#fig-luck) compares it with rolling the dice many times. We did this for the 1,330 damaged drawings that we come to below.

<figure class="figure" id="fig-luck" data-draw="grades/luck">
<figcaption>GLM-4.6V-Flash asked again and again, with the average of its answers. For a grade, one time is three letters for each drawing. For “which one is better?”, it is six picks for each pair. The scale starts at 45%.</figcaption>
</figure>

Follow the grey line. After 1,024 tries, the average of the letters is right 57% of the time. The odds get to 60% with one question. That is as far as averaging can go, because no luck is left. Yet the violet line says that the same model can see much more. Something else is holding the grade back.

**Say it:** a written grade is one roll of the dice, and the odds are the average of all rolls. They take out the luck, and only the luck.

## A grade hardly moves

[](#fig-scale) shows what holds it back. These are the grades of 300 drawings with nothing wrong with them.

<figure class="figure" id="fig-scale" data-draw="grades/scale">
<figcaption>Each dot is one undamaged drawing, graded from the odds by GLM-4.6V-Flash. A could be 1.00 and T 0.00, but all 300 lie between 0.82 and 0.92. The lower scale is for one cat.</figcaption>
</figure>

A face with a halo gets 0.911 and an avocado gets 0.825, and neither has a flaw. Of all the variation between the grades in our test, 93% is between one subject and another. So the grade mostly says *what* is drawn. How well it is drawn hardly shows. The damage takes off 0.001 on average.

Even that small signal is hard to trust. We also moved whole drawings by a pixel and a half, which harms nothing. That typically changes the grade by 0.0015, and real damage typically by 0.003.

This is taste. Ask again tomorrow and you get exactly the same, so asking more often is no help. Asking *differently* is, a little. We put the question in four **wordings**. In each one the model is told that it is someone else, such as a strict art teacher or a judge in a drawing contest. Some whims belong to one wording only, and they shrink in the average. A single wording finds the damage between 60% and 77% of the time, 71% on average, and all four together 74%. What the four wordings have in common stays.

**Say it:** luck changes every time you ask, and taste doesn’t. Averaging takes out luck. It can’t take out a taste that is always there.

## Ask which one is better

How many kilos does this bag weigh? That is hard to say. Which of these two bags is heavier? That is easy. Louis Thurstone built a theory on this in 1927, and [exam boards have tried it on school essays](https://www.aqa.org.uk/aqi/comparative-judgement-the-pros-and-cons). Judges see two essays, say which is better, and go on to the next two. A program works out the order.

So we show the model two drawings at once. We do this in two ways. **Two grades** asks for a letter for each, which is the closest to what the painting project does. **Which one is better?** asks for one pick. In both we read the odds.

Look at the bar at the bottom of [](#fig-cat) again. Asked which cat is better, the model gives the undamaged one 65%. It is the same model with the same two pictures, and now it shows that it noticed. This is how we explain it: a grade has to sum up everything about a picture, and nearly everything about these two cats is the same. A pick is only about what differs.

But comparing brings in a taste of its own. This model likes the second picture. It picked the undamaged cat 38% of the time when it came first, and 91% when it came second. The repair is to ask in both orders and take the average.

```python
def better(a, b):                                        # chance that a wins
    first  = ask([a, b], 'Which one is better?')['1']    # a is picture 1
    second = ask([b, a], 'Which one is better?')['2']    # a is picture 2
    return (first + second) / 2

score = [mean(better(a, b) for b in five if b is not a) for a in five]
```

Don’t skip the second line. In our test, the model changes its pick in 59% of the pairs when we swap the pictures. With only one order it is right 41% of the time if the undamaged drawing comes first and 96% if it comes second. That makes 68% on average, against 86% with both. Chatbots that judge other chatbots have [the same weakness](https://arxiv.org/abs/2306.05685), though some prefer the first answer.

The last line of the code turns the picks into scores. Every drawing meets the other four, and its score is how often it wins on average. Pref-GRPO rewards image models in the same way.

**Say it:** a grade needs a scale, and a pick only needs the difference. Ask it both ways round, because the model has a favourite side.

## A test with damaged drawings

That makes five ways to ask, and [](#fig-ways) shows them with their price.

<figure class="figure" id="fig-ways" data-draw="grades/ways">
<figcaption>Each small bar is the chance of one letter. The numbers on the right count the questions for five drawings. Single grades need 5 drawings × 3 points, and four times that with four wordings. Pairs need 10 pairs × 2 orders × 3 points.</figcaption>
</figure>

The first three look at one drawing at a time, so we call them **single grades**. The last two look at two, so we call them **pairs**. The four wordings and both kinds of pairs ask the same number of questions, 60 for a group of five. The pairs look at twice as many pictures, so they still cost more.

How do you find out whether a judge is any good, if there is no right answer for “a good drawing”? You break something yourself. We took 300 Twemoji drawings and made damaged copies of each. In every copy, a program removed, moved or recoloured one part, as in [](#fig-damage). Now we know which one should win.

<figure class="figure" id="fig-damage" data-draw="grades/damage">
<figcaption>The three kinds of damage, with the share of the picture that changed. Drawings: <a href="https://github.com/jdecked/twemoji">Twemoji</a>, CC BY 4.0, damaged by us.</figcaption>
</figure>

[](#fig-ruler) shows how often each way of asking prefers the undamaged drawing. A tie counts as half, and guessing gives 50%.

<figure class="figure" id="fig-ruler">
<p class="chart-title">How often the undamaged drawing is preferred</p>
<ul class="bars">
<li><p>One letter</p><p class="value">51%</p><div class="track"><i class="" style="width:50.8%"></i><u style="left:50.7%;width:0.3%"></u><s style="left:50%"></s></div></li>
<li><p>The odds</p><p class="value">60%</p><div class="track"><i class="forecaster" style="width:59.9%"></i><u style="left:56.8%;width:6.6%"></u><s style="left:50%"></s></div></li>
<li><p>The odds, four wordings</p><p class="value">74%</p><div class="track"><i class="forecaster" style="width:74.3%"></i><u style="left:71.3%;width:5.9%"></u><s style="left:50%"></s></div></li>
<li><p>Two grades</p><p class="value">67%</p><div class="track"><i class="gained" style="width:67.3%"></i><u style="left:64.8%;width:5.1%"></u><s style="left:50%"></s></div></li>
<li><p>Which one is better?</p><p class="value">86%</p><div class="track"><i class="gradient" style="width:85.6%"></i><u style="left:83.7%;width:4.1%"></u><s style="left:50%"></s></div></li>
</ul>
<details class="numbers"><summary>See the numbers</summary>
<table>
<thead><tr><th scope="col"></th><th scope="col">no damage</th><th scope="col">≤0.4%</th><th scope="col">≤1%</th><th scope="col">≤2%</th><th scope="col">≤5%</th><th scope="col">≤10%</th><th scope="col">≤25%</th></tr></thead>
<tbody>
<tr><th scope="row">One letter</th><td>50%</td><td>50%</td><td>51%</td><td>51%</td><td>51%</td><td>51%</td><td>51%</td></tr>
<tr><th scope="row">The odds</th><td>49%</td><td>49%</td><td>59%</td><td>60%</td><td>62%</td><td>60%</td><td>59%</td></tr>
<tr><th scope="row">The odds, four wordings</th><td>50%</td><td>70%</td><td>73%</td><td>71%</td><td>75%</td><td>78%</td><td>74%</td></tr>
<tr><th scope="row">Two grades</th><td>52%</td><td>60%</td><td>56%</td><td>66%</td><td>70%</td><td>72%</td><td>73%</td></tr>
<tr><th scope="row">Which one is better?</th><td>45%</td><td>77%</td><td>82%</td><td>85%</td><td>87%</td><td>88%</td><td>86%</td></tr>
</tbody>
</table>
</details>
<figcaption>GLM-4.6V-Flash on 1,330 damaged copies of 300 drawings, each with more than 0.4% of the picture changed. We sorted the copies into five groups by how much changed, and each group counts the same. The dashed line is guessing, and the thin dark lines are 95% ranges.</figcaption>
</figure>

**A pick finds the damage, and here it is cheap.** With only two drawings to compare, “which one is better?” needs 6 questions, as many as the plain odds and a quarter of what the four wordings need. It is already right 77% of the time for the smallest changes, where at most 0.4% of the picture is different. (We had decided beforehand to leave these 144 pairs out of the bars.)

**Seeing two pictures is not enough.** Two grades side by side are right 67% of the time, but they look at twice as many pictures as the plain odds. Give the odds as many looks, by asking in two wordings, and they reach 68% with one drawing at a time. What helps is to ask for a pick.

**The wording matters for a grade and hardly at all for a pick.** [](#table-words) shows it. The first wording is the weakest for a grade, by 13 points or more. For a pick, all four are within a point of each other.

<figure class="figure tabular" id="table-words">
<table>
<thead><tr><th scope="col">The model is told it is</th><th scope="col">One letter</th><th scope="col">The odds</th><th scope="col">Which one is better?</th></tr></thead>
<tbody>
<tr><th scope="row">a strict art teacher</th><td>51%</td><td>60%</td><td>86%</td></tr>
<tr><th scope="row">an experienced illustrator checking a colleague’s work</th><td>52%</td><td>73%</td><td>85%</td></tr>
<tr><th scope="row">a judge in a drawing contest</th><td>51%</td><td>73%</td><td>85%</td></tr>
<tr><th scope="row">an editor choosing pictures for a children’s book</th><td>53%</td><td>77%</td><td>85%</td></tr>
<tr><th scope="row">all four together</th><td>53%</td><td>74%</td><td>86%</td></tr>
</tbody>
</table>
<figcaption>How often the undamaged drawing is preferred with each wording. Same model and same copies as in <a href="#fig-ruler"></a>. Everywhere else in this post, the ways with one wording use the strict art teacher.</figcaption>
</figure>

**Say it:** to test a judge, break something on purpose and see whether it notices. This one notices when you ask it to choose.

TODO others

## Pairs teach better than single grades

The next question is which way teaches best. We trained GLM-4.6V-Flash 15 times, three times with each way of asking. Every training has 48 rounds of eight requests and starts from the same model. Only the way of grading differs. Afterwards, each model draws 48 things that were not in the training. [](#fig-gallery) shows the first six.

<figure class="figure" id="fig-gallery" data-draw="grades/gallery">
<figcaption>The first six of the 48 requests (three on a phone) and the first drawing that each model made of them. The first request shows training 1, the second training 2, the third training 3, and then again from 1. We didn’t pick the drawings.</figcaption>
</figure>

With single grades, most of these drawings are a few flat shapes. With pairs, more of them look like what was asked for.

To check that this isn’t just our eyes, we asked three judges that had no part in the training:

- **Gemma 4 31B**, a bigger model from Google, compared drawings of the same request, in both orders. We asked it “which one is better?” in the same words as in the training, so it may lean towards the drawings that were trained that way.
- **Claude** compared 306 pairs without knowing which training a drawing came from.
- **SigLIP**, a model that matches pictures with words, had to say which of the 48 requests a drawing shows. It doesn’t judge quality at all.

[](#table-outcome) has what Gemma and SigLIP found.

<figure class="figure tabular" id="table-outcome">
<table>
<thead><tr><th scope="col">Trained with</th><th scope="col">Opens</th><th scope="col">Gemma prefers it</th><th scope="col">SigLIP names it</th></tr></thead>
<tbody>
<tr><th scope="row">nothing (untrained)</th><td>76%</td><td>–</td><td>35%</td></tr>
<tr><th scope="row">one letter</th><td>97%</td><td>56%</td><td>33%</td></tr>
<tr><th scope="row">the odds</th><td>99%</td><td>69%</td><td>44%</td></tr>
<tr><th scope="row">the odds, four wordings</th><td>100%</td><td>64%</td><td>35%</td></tr>
<tr><th scope="row">two grades</th><td>95%</td><td>78%</td><td>55%</td></tr>
<tr><th scope="row">“which one is better?”</th><td>98%</td><td>82%</td><td>60%</td></tr>
</tbody>
</table>
<figcaption>After 48 rounds, average of three trainings. Gemma compares each drawing with one by the untrained model, so 50% means no better. The last two columns leave out drawings that don’t open. A blind guess by SigLIP would be right 2% of the time.</figcaption>
</figure>

**Every training fixes the broken code.** A quarter of the untrained model’s drawings don’t open, because the code gets too long and is cut off. After the training, almost all of them open, whichever way we ask.

**At the end, the pairs are the easiest to recognise.** SigLIP names the request for 60% of the drawings after “which one is better?” and for 55% after two grades, up from 35%. The plain odds reach 44%. The other two single grades are back where the untrained model was.

Next, we let the trainings compete with each other. [](#table-duels) shows who won.

<figure class="figure tabular" id="table-duels">
<table>
<thead><tr><th scope="col">First against second</th><th scope="col">Gemma</th><th scope="col">Each training</th><th scope="col">Claude</th></tr></thead>
<tbody>
<tr><th scope="row">“which one is better?” against one letter</th><td>75%</td><td>94, 62, 69</td><td>–</td></tr>
<tr><th scope="row">“which one is better?” against the odds</th><td>67%</td><td>79, 54, 69</td><td>77%</td></tr>
<tr><th scope="row">“which one is better?” against four wordings</th><td>69%</td><td>67, 66, 73</td><td>89%</td></tr>
<tr><th scope="row">two grades against one letter</th><td>74%</td><td>84, 67, 71</td><td>–</td></tr>
<tr><th scope="row">two grades against the odds</th><td>60%</td><td>63, 56, 61</td><td>–</td></tr>
<tr><th scope="row">two grades against four wordings</th><td>66%</td><td>50, 75, 72</td><td>–</td></tr>
<tr><th scope="row">“which one is better?” against two grades</th><td>56%</td><td>67, 46, 55</td><td>57%</td></tr>
<tr><th scope="row">the odds against one letter</th><td>63%</td><td>74, 62, 54</td><td>72%</td></tr>
<tr><th scope="row">four wordings against the odds</th><td>48%</td><td>66, 37, 42</td><td>34%</td></tr>
</tbody>
</table>
<figcaption>How often the first one is preferred, where 50% means equally good. The third column has Gemma’s number for each of the three trainings. For Gemma, a drawing that doesn’t open loses. Claude saw only drawings that open, 42 or 66 pairs per row.</figcaption>
</figure>

**Pairs beat single grades.** The first six rows hold 18 match-ups. Gemma prefers the pairs in 17 of them, and the last one is a draw. On average, the pairs win 68% of the time. They also cost more. A group of five takes four times as many questions as with the plain odds, and eight times as many pictures.

**We can’t say which kind of pair is the better teacher.** “Which one is better?” wins 56% of the time against two grades, but the three trainings don’t agree. So in the training, seeing two drawings at once seems to matter more than the exact question. In the damage test it was the other way round. There, two pictures alone didn’t help, and the pick did.

**Taking out luck seems to help too.** The odds beat the written letter in all three trainings, once only just.

**Four wordings don’t teach better than one.** They notice more damage than the plain odds, 74% against 60%, at four times the questions. But Gemma sees no clear difference between the drawings, and Claude prefers the ones from the plain odds.

That answers our first question, at least for this model. The part of the finer way that does most of the work is showing two drawings side by side.

**Say it:** drawings got better when the judge compared, whichever question we asked. The damage test ranked the judges a little differently, so a judge that finds more mistakes isn’t always the better teacher.

## Single grades wear out

[](#fig-curve) follows the trainings round by round. In the first chart, all five ways improve the drawings for 16 rounds, even the single letter. Our guess is that five drawings of one request differ much more than a drawing and its damaged copy, so even a rough grade can sort out the worst ones. After that, the single grades lose ground again. The second chart has the grades that the model gives itself, read from the odds. In the trainings with the odds, they creep up to the very end.

<figure class="figure" id="fig-curve" data-draw="grades/curve">
<details class="numbers"><summary>See the numbers</summary>
<table>
<thead><tr><th scope="col"></th><th scope="col">Round</th><th scope="col">8</th><th scope="col">16</th><th scope="col">24</th><th scope="col">32</th><th scope="col">40</th><th scope="col">48</th></tr></thead>
<tbody>
<tr><th scope="row">One letter</th><td>Gemma</td><td>61%</td><td>73%</td><td>67%</td><td>59%</td><td>56%</td><td>56%</td></tr>
<tr><th scope="row"></th><td>own grade</td><td>0.854</td><td>0.860</td><td>0.861</td><td>0.862</td><td>0.863</td><td>0.861</td></tr>
<tr><th scope="row">The odds</th><td>Gemma</td><td>72%</td><td>77%</td><td>64%</td><td>64%</td><td>70%</td><td>69%</td></tr>
<tr><th scope="row"></th><td>own grade</td><td>0.856</td><td>0.867</td><td>0.871</td><td>0.873</td><td>0.874</td><td>0.875</td></tr>
<tr><th scope="row">The odds, four wordings</th><td>Gemma</td><td>73%</td><td>76%</td><td>69%</td><td>68%</td><td>66%</td><td>64%</td></tr>
<tr><th scope="row"></th><td>own grade</td><td>0.856</td><td>0.862</td><td>0.869</td><td>0.869</td><td>0.871</td><td>0.872</td></tr>
<tr><th scope="row">Two grades</th><td>Gemma</td><td>80%</td><td>84%</td><td>80%</td><td>87%</td><td>84%</td><td>78%</td></tr>
<tr><th scope="row"></th><td>own grade</td><td>0.857</td><td>0.859</td><td>0.859</td><td>0.861</td><td>0.861</td><td>0.860</td></tr>
<tr><th scope="row">Which one is better?</th><td>Gemma</td><td>78%</td><td>80%</td><td>76%</td><td>78%</td><td>76%</td><td>82%</td></tr>
<tr><th scope="row"></th><td>own grade</td><td>0.858</td><td>0.859</td><td>0.856</td><td>0.857</td><td>0.858</td><td>0.859</td></tr>
</tbody>
</table>
</details>
<figcaption>The first chart shows how often Gemma prefers a drawing to one by the untrained model, the second the average grade from the odds. Both use only drawings that open and are averages of three trainings. The scales start at 50% and at 0.84.</figcaption>
</figure>

All nine trainings with single grades do worse with Gemma at round 48 than at round 16. Of the six with pairs, three do worse and three do better. SigLIP sees the pairs slip as well. From round 16 to round 48, two grades fall from 69% to 55%, “which one is better?” from 67% to 60%, and the plain odds from 55% to 44%.

Stopping early would help the single grades, then, but the pairs stay ahead. At their best round, the plain odds reach 77% with Gemma, “which one is better?” 82% and two grades 87%. Two grades are even ahead of “which one is better?” in every round we checked except the last.

A grade that rises while the work gets worse has a name, **reward hacking**. The judge never changes, so what it overlooks stays overlooked, and the model can drift that way at no cost. It is known from chatbots too. When [a team at OpenAI](https://arxiv.org/abs/2210.10760) trained models against a fixed judge, the score from a second, better judge first went up and then came down.

There is a second explanation that we can’t rule out. Our training may take steps that are too big. The painting project uses smaller ones, and there the plain grade [went on improving](https://github.com/OpenVerify-AI/Paint-RL#evaluation-results) for hundreds of rounds.

**Say it:** a judge that never changes can be pleased in ways that don’t make better drawings. So have someone else look at the drawings, and stop when they stop getting better.

## A taste for short code

What does a frozen judge overlook? Here we can name one thing. In eight of the nine trainings with single grades, the code gets much shorter ([](#fig-lengths)). In five of the six with pairs, it stays about as long as it was.

<figure class="figure" id="fig-lengths" data-draw="grades/lengths">
<details class="numbers"><summary>See the numbers</summary>
<table>
<thead><tr><th scope="col"></th><th scope="col">Training 1</th><th scope="col">Training 2</th><th scope="col">Training 3</th></tr></thead>
<tbody>
<tr><th scope="row">One letter</th><td>535</td><td>252</td><td>185</td></tr>
<tr><th scope="row">The odds</th><td>194</td><td>398</td><td>179</td></tr>
<tr><th scope="row">The odds, four wordings</th><td>306</td><td>250</td><td>232</td></tr>
<tr><th scope="row">Two grades</th><td>660</td><td>313</td><td>697</td></tr>
<tr><th scope="row">Which one is better?</th><td>627</td><td>641</td><td>545</td></tr>
</tbody>
</table>
</details>
<figcaption>The average length of the code for the 48 requests, in tokens, the pieces of text that a model writes. Each dot is one training. Drawings that were cut off at 1,100 tokens count too.</figcaption>
</figure>

We kept the single grade from the odds for every drawing, also in the trainings that didn’t use it. So we can ask which of two drawings of the same request the grade prefers. In the trainings with “which one is better?”, the drawing with the longer code got the higher single grade only 45% of the time. In the picks, it got the higher score 51% of the time. A judge that doesn’t care about length would be near 50%.

These are the same drawings and the same frozen model. The taste is mild, but it points the same way in all three trainings, and the training repeats it thousands of times. Round by round, the drawings get simpler. When the frozen copy sees two drawings next to each other, the taste is gone.

It also fits with what the four wordings did. They give the longer code the higher grade 46% of the time, almost the same as the plain odds. All four share this taste, so averaging them doesn’t take it out.

It isn’t the whole story, though. One training with a single letter kept long code, 535 tokens, and Gemma liked its drawings least of all 15.

**Say it:** a small taste that is the same every time adds up. Thousands of little pushes towards shorter code gave us drawings made of a few flat shapes.

## Now read the real one

Here is the score of the painting project again, from [its README](https://github.com/OpenVerify-AI/Paint-RL#fine-grained-self-verification-rewards). $x$ is the request and $\tau$ is one painting.

$$
R(x,\tau)=\frac{1}{CK}\sum_{c=1}^{C}\sum_{k=1}^{K}\sum_{g=1}^{G}p_\theta(v_g\mid x,c,\tau)\,\phi(v_g)
$$

Read it from the right. Take every letter, multiply its value by its chance, and add up. That is one line of code from above, `odds @ values`. Then take the average over a few repeats and a few points to grade. [](#table-real) goes through the parts, with the ones that the formula leaves out.

<figure class="figure tabular" id="table-real">
<table class="full">
<thead><tr><th scope="col">In the project</th><th scope="col">In plain words</th><th scope="col">What it takes out</th><th scope="col">What our test says</th></tr></thead>
<tbody>
<tr><th scope="row">Σ over <em>g</em>, <em>p</em> × <em>φ</em></th><td>The odds of 20 letters, times what each is worth</td><td>Luck</td><td>Seems to help: the odds beat the letter in all three trainings</td></tr>
<tr><th scope="row">Σ over <em>k</em>, <em>K</em> = 4</th><td>Ask four times and take the average</td><td>Luck</td><td>We asked in four wordings instead, and it taught no better than one</td></tr>
<tr><th scope="row">Σ over <em>c</em>, <em>C</em> = 3</th><td>Three questions on three points</td><td>–</td><td>Not tested. We always did it</td></tr>
<tr><th scope="row">Every pair of the five paintings</th><td>Each painting is graded next to each of the others</td><td>Part of the taste</td><td>Helps the most</td></tr>
<tr><th scope="row">The order is swapped</th><td>Each painting comes first as often as second</td><td>The taste for one side</td><td>In the damage test, a pick needs it: 68% without, 86% with</td></tr>
<tr><th scope="row">Rewards normalised in each group</th><td>Take off the average of the five, divide by their spread</td><td>What the five have in common</td><td>Not tested. We always did it</td></tr>
<tr><th scope="row"><code>0.05 * compiled + 0.05 * length_ok</code></th><td>A few points if the code runs and has a normal length</td><td>–</td><td>With single grades, these points can outweigh the score</td></tr>
</tbody>
</table>
<figcaption>The reward of the painting project, part by part. Its model also thinks a little before it grades, and ours answers at once.</figcaption>
</figure>

## Where else you meet this

The same two questions come up wherever a model or a person has to judge: how much is luck, and how much is taste? [](#table-family) has six places.

<figure class="figure tabular" id="table-family">
<table class="full">
<thead><tr><th scope="col">Where</th><th scope="col">What they do</th></tr></thead>
<tbody>
<tr><th scope="row"><a href="https://arxiv.org/abs/1706.03741">Learning from people, 2017</a></th><td>People saw two short clips of a simulated robot and picked the better one. About an hour of this taught it to do backflips. Chatbots are still tuned on such picks</td></tr>
<tr><th scope="row"><a href="https://arxiv.org/abs/2306.05685">Chatbots as judges, 2023</a></th><td>A model compares two answers. Because it has a favourite side, an answer wins only if it is preferred in both orders</td></tr>
<tr><th scope="row"><a href="https://arxiv.org/abs/2303.16634">G-Eval, 2023</a></th><td>Grades texts with the odds behind the grade. One number was usually far more likely than the rest, so the written grades often tied</td></tr>
<tr><th scope="row"><a href="https://arxiv.org/abs/2401.10020">Self-rewarding models, 2024</a></th><td>A model grades its own answers with up to 5 points, three times each. The best and the worst answer then become a pair to learn from</td></tr>
<tr><th scope="row"><a href="https://arxiv.org/abs/2508.20751">Pref-GRPO, 2025</a></th><td>An image model learns from how often each of its pictures wins against the others of the group</td></tr>
<tr><th scope="row"><a href="https://www.aqa.org.uk/aqi/comparative-judgement-the-pros-and-cons">School essays</a></th><td>Examiners compare essays two at a time. It gives steady results. It also takes many judgements, and it is hard to explain to a student why an essay got its mark</td></tr>
</tbody>
</table>
<figcaption>Six uses of grades and picks. The findings are theirs, not ours.</figcaption>
</figure>

**Say it:** when you see a grade from a model, ask two things. Would it say the same again? And would it say the same about something that only looks different?

## Explain it to someone

Try each of these out loud before you open it.

<details class="qa"><summary>How can a model learn from its own grades?</summary><p>It draws the same thing several times, and a copy of it that never changes scores the drawings. Then its weights move a little, so that the drawings above the group’s average become more likely and the others less likely. It works if the copy can tell better from worse, even when the model can’t yet draw the better one reliably.</p></details>
<details class="qa"><summary>What is wrong with asking for a grade from A to T?</summary><p>The model gives every letter a chance and then one is picked at random. Ask again and you may get another letter. For our cat, that luck was about 30 times as big as the difference that the damage made.</p></details>
<details class="qa"><summary>What does it mean to read the odds?</summary><p>You skip the roll of the dice. Take the chance of every letter, multiply it by what the letter is worth, and add up. That is the average grade you would get if you asked for ever, and it costs one question.</p></details>
<details class="qa"><summary>If we asked for the grade a thousand times, would it be right?</summary><p>Hardly. With 1,024 tries the average was right 57% of the time, and even the odds only reach 60%. Averaging takes out luck. What is left is taste, and that is the same every time.</p></details>
<details class="qa"><summary>Why is it easier to say which of two is better?</summary><p>A grade sums up everything about a picture on one scale, and most of it is about what is drawn. Two versions of the same thing share all that, so a pick is only about what differs. It is like two bags: you can’t say what each weighs, but you can say which is heavier.</p></details>
<details class="qa"><summary>Why ask in both orders?</summary><p>Because the model has a favourite side. Ours likes the second picture, and in 59% of the pairs its pick changed when we swapped them. If each drawing comes first as often as second, the favourite side helps both equally.</p></details>
<details class="qa"><summary>What happens if the judge can’t tell five drawings apart?</summary><p>It still pushes. The scores are divided by how far they are spread out, so tiny differences are stretched to full size. The model then learns whatever made those tiny differences, such as shorter code.</p></details>
<details class="qa"><summary>The model’s grades keep rising. Is it getting better?</summary><p>You can’t know from the grades. In our trainings with the odds they rose to the end, while the drawings got worse again after round 16. You need a judge that had no part in the training.</p></details>
<details class="qa"><summary>Is the judge that finds the most mistakes the best teacher?</summary><p>Not in our test. Four wordings found the damage more often than two grades side by side, 74% against 67%. But the model that learned from two grades drew better.</p></details>
<details class="qa"><summary>How do I test a judge when nobody knows the right answer?</summary><p>Make a right answer. Take something good, break one detail, and ask the judge about both versions. If it can’t find mistakes that you made yourself, don’t expect it to find others.</p></details>

## What we can’t say yet

- **One model, small drawings.** We trained one model with 9 billion weights, for 48 rounds. A longer training or a stronger judge may change the order.
- **Three trainings per way are few.** The gap between pairs and single grades is clear: on average, the pairs win 73%, 63% and 69% of the time in the three trainings. Most of the single rows in [](#table-duels) are not. In only three of the nine is the gap clearly bigger than the differences between the trainings.
- **The judges are models too.** We didn’t ask any people. Where Claude had a favourite, Gemma picked the same drawing in 78% of 267 pairs.
- **The wording could matter more than we saw.** All trainings except the three with four wordings use only the strict art teacher, the weakest wording for a single grade. A better one might teach more, though all four together didn’t.
- **The points for a normal length may matter.** They are worth 0.05, and the single grades of two drawings of one request are typically less than 0.01 apart. In a quarter of the groups in the trainings with the plain odds, the drawings differed in these points, which then outweigh the grade. With pairs, that almost never happened.
- **We may have picked a model that suits the winner.** We dropped Qwen3-VL-8B before any training, because fewer than half of its drawings opened and it missed too much damage. GLM-4.6V-Flash passed our limit for the damage test only with “which one is better?”, which we had added after seeing it do well with the first model.
- **We changed the plan along the way.** Gemma’s own grades for these drawings were all close to zero in a trial run, so we moved to comparisons before the real trainings. We also picked the learning rate, how big each step of the training is, with the plain odds, which may favour them.
- **Some comparisons came after the results.** Before the training, we had planned four rows of [](#table-duels): “which one is better?” against four wordings and against two grades, and the last two. We looked at the length of the code, and compared round 48 with round 16, only after we had seen the results. Claude first saw 186 pairs. That was too few, so we added 210 after reading its answers. The 306 pairs here leave out 90 against the untrained model.
- **Our damage is simple.** One part of a clean drawing is missing, moved or recoloured. The model’s own drawings go wrong in other ways.

## Run it yourself

The [notebook](/notebooks/drawing_grades.ipynb) runs every step with [our scripts](https://github.com/arunslb123/arunprakashai/tree/main/public/code/drawing-grades) and shows our logs under each one. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/drawing_grades.ipynb). It is a tidied copy, and we haven’t run it from top to bottom. We used a Colab A100 with 40 GB. The 15 trainings ran together and took 5 hours and 21 minutes, and Gemma’s comparisons about 2 hours.

To try the idea on your own model, you don’t need to train anything. Take 50 outputs you like, spoil one detail in each, and ask your judge about both versions: first for a grade, then for a pick, in both orders. If the pick can tell them apart and the grades can’t, start with the pick. This is a cheap first check. It doesn’t tell you how well either of them teaches.

Three things to change, and to guess the result of before you run them:

- Ask for the pick in one order only. How much worse does it get for your model, and which side does it like?
- Use grades from 1 to 100 in place of 20 letters. Do they spread out, or do they still crowd together?
- Damage two parts in place of one. Which way of asking gains the most?
