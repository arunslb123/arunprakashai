---
title: "Don’t ask a model to grade its drawing. Ask which one is better."
searchTitle: "Can a small model grade its own drawings? Grades vs “which one is better?”"
description: "A small model draws in SVG and learns from its own verdicts. It learned more from comparing two drawings than from grading them one at a time."
date: 2026-12-26T14:59:00Z
topic: models
cover:
  idea: "Which one is better?"
  motif: versus
  ground: deep
tags: ["GLM-4.6V-Flash", "reinforcement learning", "GRPO", "LLM as a judge", "self-verification", "SVG", "LoRA", "Gemma 4", "Qwen3.5", "Qwen3-VL", "Google Colab"]
---

**A small model that learns from its own verdicts draws better when it compares two drawings than when it grades them one at a time.** A grade for a single drawing has two troubles. One is **luck**: ask again, and you get another grade. The other is **taste**: the model reacts to things that have nothing to do with the question, and it does so every time. Each idea in this post takes out some of the one or some of the other.

The model is GLM-4.6V-Flash, which has 9 billion weights. It draws pictures as code, a frozen copy of it judges them, and it learns from the verdicts. We asked for the verdict in five ways and trained the model 15 times on one Colab GPU.

- **As a judge.** We damaged 300 clean drawings a little. Going by the grades it writes, the model prefers the undamaged drawing 51% of the time, which is hardly better than a coin toss. Going by its written answers to “which one is better?”, it gets 74%. If we read the chances behind the answers, it is 60% against 86%.
- **As a teacher.** We trained the model three times with each way of asking. Each time, a bigger model preferred the drawings learned from pairs to the ones learned from single grades, 68% of the time on average. We thought of this comparison only after we had seen the results. Pairs ask four times as many questions, and each question shows two drawings. Asking as many about single drawings didn’t help.
- **Over time.** In our trainings, single grades wore out. After 16 of 48 rounds, the models that learned from them drew worse again, and some of them still got better and better grades from the frozen copy. Some of the models that learned from pairs slipped too, but on average less. Our training steps may have been too big.
- **The catch.** The gap from 60% to 86% is smaller than it looks. We worded the questions in four ways, and the 60% is for the weakest of them. With the best one it is 77%, so “which one is better?” is 9 points ahead. With three other models it is ahead by 7, 3 and 3 points, and the 3 can be chance. And we trained only this one model.

[](#fig-judge) lets you be the judge first. Pick the better drawing in each pair. Then see what the model said. Don’t worry about the names in the table yet. In four of the rows the model gives grades, as letters from A, the best, to T, the worst, or as numbers up to 1. In the last row it has to choose.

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
<figcaption>Ten pairs from our test, two for each size of damage, drawn at random. The three letters answer three questions about the drawing. They are rolled on your device from the odds saved in the test, and rolling again doesn’t change the count. A tie counts as half. The last column is how often each judge prefers the undamaged drawing in all 1,330 pairs of the test, where 50% is a coin toss. Drawings: <a href="https://github.com/jdecked/twemoji">Twemoji</a>, CC BY 4.0, damaged by us.</figcaption>
</figure>

Some pairs are hard for people too, and ten are too few to rank the judges. That is what the last column is for.

<h2 class="bare">If you have two minutes</h2>

[](#table-short) has the whole story. After the first row, each one goes after luck or taste. Not every repair helps: four wordings find more damage than one, but the model doesn’t draw better for it.

<figure class="figure tabular" id="table-short">
<table class="full">
<thead><tr><th scope="col">What we ask for</th><th scope="col">Finds damage</th><th scope="col">Draws better</th><th scope="col">The trouble</th><th scope="col">The repair</th></tr></thead>
<tbody>
<tr><th scope="row">One letter</th><td>51%</td><td>56%</td><td>–</td><td>The model gives each one a grade from A to T</td></tr>
<tr><th scope="row">The odds</th><td>60%</td><td>69%</td><td>Luck: the letter is a dice roll</td><td>Average over the chances of all letters</td></tr>
<tr><th scope="row">The odds, four wordings</th><td>74%</td><td>64%</td><td>Taste: every wording has its own</td><td>Average over four wordings</td></tr>
<tr><th scope="row">Two grades</th><td>67%</td><td>78%</td><td>Taste: a grade mostly says what is drawn</td><td>Show two side by side and grade both</td></tr>
<tr><th scope="row">Which one is better?</th><td>86%</td><td>82%</td><td>Taste: a grade still sums up everything at once</td><td>Ask for one pick, in both orders</td></tr>
</tbody>
</table>
<figcaption>Five ways to ask the same model for its verdict. “Finds damage” is how often it prefers the undamaged drawing. “Draws better” is how often Gemma 4 31B, a bigger model, prefers what the trained model draws to what the untrained one draws. In both, 50% is a coin toss. All rows but the third use one wording, the weakest of our four for the odds. With the best one, the odds find 77%.</figcaption>
</figure>

The last two rows are too close in the training to say which of them teaches better.

You can try this on your own model today, without training anything. Take 50 outputs you like, spoil one detail in each, and ask your judge about both versions: first for a grade, then for a pick, in both orders. If the pick can tell them apart and the grades can’t, start with the pick. Do check, because with two of our three other models the gain was small ([](#table-others)). And this doesn’t tell you how well either of them teaches.

Every section that explains something ends with one line you can say out loud. If you know a part, read that line and move on.

## Why look at this now

On 24 December, Jacky Kwok [showed a model that taught itself to paint](https://x.com/jackyk02/status/2135891090784063877). We call it the painting project. The model writes a small program for each painting. A copy of the same model looks at the result and grades it, and the grades are what it learns from. [The write-up](https://open-verify.com/open-ended-rl) reports that a finer way of grading reached the same quality in fewer training steps. The plain grade needed 1.2 to 1.7 times as many.

We liked it and wanted to know which part of the finer way does the work. It changes four things at once:

1. The judge sees two paintings side by side.
2. The score is read from the chances of all the grades, and the one grade that the model writes is ignored.
3. All of this is done four times.
4. There are 20 grades to choose from, where the plain way has 10.

We tested the first two and a variant of the third. All our grades have 20 levels, so we can’t say anything about the fourth.

Our problem is a similar one that fits on one GPU. A small open model that can look at pictures draws in SVG, the code that web pages use for drawings. First we go through the ways of asking, one repair at a time, and test whether each one notices a mistake that we made on purpose. Then we train the model with each of them, and let other models judge what it draws.

## How a model learns from grades

[](#fig-loop) shows how the training works for one request. The model gets a request, such as “a table lamp”, and draws it five times. A **frozen copy** of the model, one that never changes, gives each picture a score. Then the model’s weights move a little, so that it draws more like the lamps that scored high and less like the ones that scored low. One round does this for eight requests. This is **reinforcement learning**, and what the model learns from is called the **reward**.

<figure class="figure" id="fig-loop" data-draw="grades/loop">
<figcaption>One request in the first round of a real run with GLM-4.6V-Flash. Each lamp is compared with the other four. Its score is the average chance the frozen copy gives it of being the better one.</figcaption>
</figure>

How can a copy teach the model anything, if it is no smarter? It doesn’t have to draw a better lamp. The model draws a good one now and then, and the copy only has to notice which one that was.

Here is the same step in code, with the numbers of these five lamps. The reward is mostly the score. A drawing also gets 0.05 if its code opens, and 0.05 if the code has a normal length, from 300 to 4,000 characters.

```python
score  = torch.tensor([.558, .903, .692, .010, .337])  # the five lamps
opens  = torch.tensor([1., 1., 1., 1., 1.])            # does the code open?
length = torch.tensor([1., 1., 1., 0., 1.])            # number 4 is too short
reward = .05*opens + .05*length + .90*score            # .60 .91 .72 .06 .40
spread = reward.std(correction=0) + 1e-4
push   = (reward - reward.mean()) / spread             # .2 1.3 .6 -1.6 -.5
loss   = -(push * logp).sum() / tokens
```

`logp` is the logarithm of the chance that the model gave to the code it wrote, and `tokens` counts the pieces of text in all of it. Making the loss smaller makes the drawings with a positive push more likely, and the ones with a negative push less likely. That is all the learning there is.

The line with `push` is the one to remember. It takes the average of the five off each reward, and divides by how far the five are spread out. (The idea comes from [GRPO](https://arxiv.org/abs/2402.03300), which many reasoning models are trained with. Ours is its plainest form.) Two things follow from it.

- **Only differences count.** If all five lamps get the same reward, nothing is learned from them.
- **Small differences push as hard as big ones.** Five scores that lie 0.01 apart are stretched until they push about as hard as five that lie 0.9 apart. So a judge that can hardly tell the five apart still teaches. It teaches whatever small differences it happens to give. The authors of [Pref-GRPO](https://arxiv.org/abs/2508.20751), who train image models, call this an *illusory advantage*.

[](#fig-group) lets you change the judge for the same five drawings. With “which one is better?” the scores lie far apart. Switch to “the odds”, and the five scores are almost the same, but the pushes are about as big. Number 4 is pushed down so hard mostly because its code is too short, so it misses the 0.05 for length. The next sections explain the five judges.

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
<figcaption>Requests from the first round of one of our trainings, each drawn five times by the untrained model. GLM-4.6V-Flash graded the same drawings in all five ways. The push is how far a reward lies above or below the group’s average, measured in units of the group’s spread.</figcaption>
</figure>

**Say it:** the model draws five times, a judge scores them, and the model moves towards the ones above the group’s average. The judge only has to put five similar drawings in the right order.

## First, test the judge

Before you learn from a judge, you want to know whether it is any good. But nobody knows the right answer for “a good drawing”. So we make one. We took 300 drawings from Twemoji, a free set of emoji, and made damaged copies of each. In every copy, a program removed, moved or recoloured one part, as in [](#fig-damage). That gives us 1,330 pairs in which we know which one should win.

<figure class="figure" id="fig-damage" data-draw="grades/damage">
<figcaption>The three kinds of damage, with the share of the picture that changed. Drawings: <a href="https://github.com/jdecked/twemoji">Twemoji</a>, CC BY 4.0, damaged by us.</figcaption>
</figure>

When we say that a judge is **right**, we mean that it prefers the undamaged one. A tie counts as half, and guessing gives 50%.

**Say it:** to test a judge, break something on purpose and see whether it notices.

## A written grade is a dice roll

The plain way is to ask for a grade. We ask for a letter from A, the best, to T, the worst, and we ask three questions: does the drawing show what was asked for, is it drawn well, and does it look good as a whole.

When a model writes a letter, it first gives every letter a chance. Then one is picked at random, the likely ones more often. We call those chances the **odds**. [](#fig-cat) shows them for a cat, and for a copy in which the two legs on the far side have slipped forward and up.

<figure class="figure" id="fig-cat" data-draw="grades/cat">
<figcaption>GLM-4.6V-Flash on the two cats, averaged over the three questions. The upper chart is about one drawing at a time. The bar below is for both side by side, and we get to it soon.</figcaption>
</figure>

The undamaged cat can get a B or a D, and both are about as likely. Which one it gets is luck. If A counts as 1 and T as 0, the average of its three letters moves by about 0.08 from one try to the next. The slipped legs move it by 0.002.

But why roll the dice at all? The odds are already there, one step before the letter. From them you can work out the average of all the rolls you could make.

```python
scores = model(**question).logits[0, -1]  # a number for every token
odds   = scores[letters].softmax(-1)      # the chance of A, B, C … T
letter = odds.multinomial(1)              # what it writes: one roll
grade  = odds @ torch.linspace(1, 0, 20)  # the average of all rolls
```

This costs the same as a written letter, and there is no luck left in it. It isn’t new. [G-Eval](https://arxiv.org/abs/2303.16634) graded texts this way in 2023.

How much does it help? [](#fig-luck) compares it with rolling the dice many times, on all 1,330 pairs.

<figure class="figure" id="fig-luck" data-draw="grades/luck">
<figcaption>GLM-4.6V-Flash asked again and again, with the average of its answers. For a grade, one time is three letters for each drawing. For “which one is better?”, it is six picks for each pair: three questions in both orders. The scale starts at 45%.</figcaption>
</figure>

Follow the grey line. After 1,024 tries, the average of the letters is right 57% of the time. The odds get to 60% in a single try. That is as far as averaging can go, because no luck is left. (You can also tell a model to always write the likeliest letter. Then there are no dice, but in about 7 of 10 pairs both drawings get the same grade, and it is right only 55% of the time.)

Yet the violet line says that the same model can see much more. Something else is holding the grade back.

**Say it:** a written grade is one roll of the dice, and the odds are the average of all rolls. They take out the luck, and only the luck.

## A grade hardly moves

[](#fig-scale) shows how little a grade moves. These are the grades of 300 drawings with nothing wrong with them.

<figure class="figure" id="fig-scale" data-draw="grades/scale">
<figcaption>Each dot is one undamaged drawing, graded from the odds by GLM-4.6V-Flash. A could be 1.00 and T 0.00, but all 300 lie between 0.82 and 0.92. The lower scale is for one cat.</figcaption>
</figure>

A face with a halo gets 0.911 and an avocado gets 0.825, and neither has a flaw. Of all the variation between the grades in our test, 93% is between one subject and another. So the grade mostly says *what* is drawn, and one damaged part hardly shows.

How little is that? Damage typically moves the grade by 0.003, and not always down. We also moved whole drawings by a pixel and a half, which harms nothing. That alone typically moves it by 0.0015.

So the grade reacts to things that have nothing to do with the question: to what is drawn, and even to a move that harms nothing. This is taste. Ask again tomorrow and you get exactly the same, so asking more often is no help. Asking *differently* is, a little. We put the questions in four **wordings**. In each one the model is told that it is someone else, such as a strict art teacher or a judge in a drawing contest. Some tastes belong to one wording only, and they shrink in the average.

With a single wording, the odds are right between 60% and 77% of the time, 71% on average. All four together get 74%. So averaging adds only a few points. Most of the step from 60% to 74% is there because our first wording happens to be the weakest of the four. What all of them have in common stays.

**Say it:** luck changes every time you ask, and taste doesn’t. Averaging takes out luck. It can’t take out a taste that is always there.

## Ask which one is better

How many kilos does this bag weigh? That is hard to say. Which of these two bags is heavier? That is easy. Louis Thurstone built a theory on this in 1927, and [exam boards have tried it on school essays](https://www.aqa.org.uk/aqi/comparative-judgement-the-pros-and-cons). Judges see two essays, say which is better, and go on to the next two. A program works out the order.

So we show the model two drawings at once. We do this in two ways. **Two grades** asks for a letter for each, which is the closest to what the painting project does. **Which one is better?** asks for one pick. Both go through three questions, as before, and we average the answers. For a pick they are: which one shows better what was asked for, which one is drawn better, and which one looks better as a whole.

In both we read the odds. With two grades some luck stays in, because the second grade depends on the letter that the model has just written for the first. So we read the odds of the first, roll one letter, and then read the odds of the second.

Look at the bar at the bottom of [](#fig-cat) again. Asked which cat is better, the model gives the undamaged one 65%. It is the same model with the same two pictures, and now it shows that it noticed. This is how we explain it: a grade has to sum up everything about a picture, and nearly everything about these two cats is the same. A pick is only about what differs.

But comparing brings in a taste of its own. This model likes the second picture. It picked the undamaged cat 38% of the time when it came first, and 91% when it came second. The repair is to ask in both orders and take the average.

```python
# ask() goes through the three questions and averages the chances
def better(a, b):                                        # chance that a wins
    first  = ask([a, b], 'Which one is better?')['1']    # a is picture 1
    second = ask([b, a], 'Which one is better?')['2']    # a is picture 2
    return (first + second) / 2

# better(b, a) is 1 - better(a, b), so ask about each pair only once
score = [mean(better(a, b) for b in five if b is not a) for a in five]
```

Don’t leave out the line that starts with `second`. In our test, the model changes its pick in 59% of the pairs when we swap the pictures. With only one order it is right 68% of the time, and with both 86%. Chatbots that judge other chatbots have [a favourite side](https://arxiv.org/abs/2306.05685) too, though there it was mostly the first answer.

The last line turns the picks into scores. Every drawing meets the other four, and its score is how often it wins on average. With two grades, the score is the average grade it gets next to each of the other four, in both orders. Pref-GRPO rewards image models in the same way.

That makes five ways to ask, and [](#fig-ways) shows them with their price.

<figure class="figure" id="fig-ways" data-draw="grades/ways">
<figcaption>Each small bar is the chance of one letter. The numbers on the right count the questions for a group of five drawings. Single grades need 5 drawings × 3 questions, and four times that with four wordings. Pairs need 10 pairs × 2 orders × 3 questions.</figcaption>
</figure>

The first three look at one drawing at a time, so we call them **single grades**. The last two look at two, so we call them **pairs**. The four wordings and both kinds of pairs ask the same number of questions, 60 for a group of five. The pairs look at twice as many pictures, so they still cost more.

**Say it:** a grade needs a scale, and a pick only needs the difference. Ask it both ways round, because the model has a favourite side.

## Who notices the damage?

[](#fig-ruler) shows how often each of the five is right.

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
<thead><tr><th scope="col"></th><th scope="col">only moved</th><th scope="col">up to 0.4%</th><th scope="col">0.4–1%</th><th scope="col">1–2%</th><th scope="col">2–5%</th><th scope="col">5–10%</th><th scope="col">10–25%</th></tr></thead>
<tbody>
<tr><th scope="row">One letter</th><td>50%</td><td>50%</td><td>51%</td><td>51%</td><td>51%</td><td>51%</td><td>51%</td></tr>
<tr><th scope="row">The odds</th><td>49%</td><td>49%</td><td>59%</td><td>60%</td><td>62%</td><td>60%</td><td>59%</td></tr>
<tr><th scope="row">The odds, four wordings</th><td>50%</td><td>70%</td><td>73%</td><td>71%</td><td>75%</td><td>78%</td><td>74%</td></tr>
<tr><th scope="row">Two grades</th><td>52%</td><td>60%</td><td>56%</td><td>66%</td><td>70%</td><td>72%</td><td>73%</td></tr>
<tr><th scope="row">Which one is better?</th><td>45%</td><td>77%</td><td>82%</td><td>85%</td><td>87%</td><td>88%</td><td>86%</td></tr>
</tbody>
</table>
</details>
<figcaption>GLM-4.6V-Flash on 1,330 damaged copies of 300 drawings, each with more than 0.4% of the picture changed. We sorted the copies into five groups by how much changed, and each group counts the same. The dashed line is guessing, and the thin dark lines are 95% ranges. In the numbers, the first two columns don’t count in the bars: 300 whole drawings that we moved by a pixel and a half, and the 144 smallest changes.</figcaption>
</figure>

**A pick finds the damage.** It is right 86% of the time, and already 77% for the smallest changes, where at most 0.4% of the picture is different. (We had decided beforehand to leave these 144 pairs out of the bars.)

**Once we read the odds, seeing two pictures is not enough.** Two grades side by side are right 67% of the time, but they look at twice as many pictures as the odds. Give the odds as many looks, by adding our second wording, and they reach 68% with one drawing at a time. What helps is to ask for a pick.

**It also works if you only have the written answers.** Not every model shows its odds. With as many looks for each, written grades for single drawings are right 52% of the time, two written grades side by side 68%, and a written pick 74%. So here most of the gain comes from seeing two pictures, and the pick adds 6 points.

**The wording matters for the odds and hardly at all for a pick.** [](#table-words) shows it. The strict art teacher, which we use everywhere else, is the weakest for the odds by 13 to 17 points. For a pick, all four are within a point of each other. So the fair gap is smaller than the bars make it look. Best wording against best wording, it is 77% against 86%.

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
<figcaption>How often the undamaged drawing is preferred with each wording. Same model and same copies as in <a href="#fig-ruler"></a>.</figcaption>
</figure>

**Say it:** the same model that can’t grade a small mistake can find it when it has to choose.

## It depends on the judge

So far this was one model and one kind of work. Now we give the same damaged drawings to three other models. We also give GLM-4.6V-Flash two other kinds of work: 150 simple web pages, damaged in the same three ways, and 300 short stories for children. In a story we took out a sentence, moved one, or swapped some words for random ones, so that Alex “frog and thought”.

[](#table-others) has the results. The middle column is the best that we could get from the odds, with one wording or with several. We chose it after seeing the results, which favours the odds a little.

<figure class="figure tabular" id="table-others">
<table>
<thead><tr><th scope="col">Judge</th><th scope="col">The odds</th><th scope="col">The odds at their best</th><th scope="col">Which one is better?</th></tr></thead>
<tbody>
<tr><th scope="row">GLM-4.6V-Flash</th><td>60%</td><td>77%</td><td>86%</td></tr>
<tr><th scope="row">Gemma 4 31B</th><td>78%</td><td>79%</td><td>86%</td></tr>
<tr><th scope="row">Qwen3.5-9B</th><td>59%</td><td>60%</td><td>63%</td></tr>
<tr><th scope="row">Qwen3-VL-8B</th><td>66%</td><td>68%</td><td>71%</td></tr>
<tr><th scope="row">GLM-4.6V-Flash, web pages</th><td>73%</td><td>74%</td><td>81%</td></tr>
<tr><th scope="row">GLM-4.6V-Flash, stories</th><td>71%</td><td>72%</td><td>96%</td></tr>
</tbody>
</table>
<details class="numbers"><summary>See the numbers</summary>
<table>
<thead><tr><th scope="col"></th><th scope="col">One letter</th><th scope="col">The odds</th><th scope="col">The odds, two wordings</th><th scope="col">The odds, four wordings</th><th scope="col">Two grades</th><th scope="col">Which one is better?</th><th scope="col">Lead of the pick, 95% range</th></tr></thead>
<tbody>
<tr><th scope="row">GLM-4.6V-Flash</th><td>51%</td><td>60%</td><td>68%</td><td>74%</td><td>67%</td><td>86%</td><td>6 to 12</td></tr>
<tr><th scope="row">Gemma 4 31B</th><td>69%</td><td>78%</td><td>79%</td><td>–</td><td>–</td><td>86%</td><td>1 to 12</td></tr>
<tr><th scope="row">Qwen3.5-9B</th><td>54%</td><td>59%</td><td>60%</td><td>59%</td><td>54%</td><td>63%</td><td>−2 to 7</td></tr>
<tr><th scope="row">Qwen3-VL-8B</th><td>56%</td><td>66%</td><td>67%</td><td>67%</td><td>58%</td><td>71%</td><td>−1 to 7</td></tr>
<tr><th scope="row">GLM-4.6V-Flash, web pages</th><td>52%</td><td>73%</td><td>73%</td><td>74%</td><td>61%</td><td>81%</td><td>1 to 13</td></tr>
<tr><th scope="row">GLM-4.6V-Flash, stories</th><td>53%</td><td>71%</td><td>72%</td><td>70%</td><td>75%</td><td>96%</td><td>21 to 27</td></tr>
</tbody>
</table>
</details>
<figcaption>How often the undamaged one is preferred. The first column and the last use the strict art teacher. For the pages, that is a teacher of web design, and for the stories one of writing. We asked Gemma about 100 of the 300 drawings, in two wordings, and not for two grades.</figcaption>
</figure>

**On average a pick was always ahead, but the gain differs a lot.** On the drawings, it is ahead by 9 points with GLM-4.6V-Flash, by 7 with Gemma 4 31B, and by 3 with each of the two Qwen models, which can be chance. These two miss a lot either way, and a pick can’t bring out what a model hasn’t noticed. For one kind of damage it can even lose. When a part is missing, Qwen3.5-9B is right 65% of the time with the odds in two wordings, and 58% with a pick.

**Our first wording is weak only for this model and these drawings.** It costs GLM-4.6V-Flash 17 points there. With the other models, and with the pages and stories, it is about as good as the best. So don’t trust one wording, and don’t expect a gap like the one in [](#fig-ruler).

**The gain also depends on the work.** With stories, a pick is ahead by 24 points. The clearest case is a missing sentence. Graded one at a time, a story without it does as well as the whole one, so the model is right 49% of the time. With a pick it is 96%. The model may simply like longer stories. But when a sentence has only moved, both are equally long, and a pick still gets 91% against 70%. With web pages, a pick is ahead by 6 points, and most of that comes from the 44 pairs with the most damage.

**Two grades side by side can even be worse.** With as many looks, Qwen3.5-9B finds less damage this way than when it grades one drawing at a time, 54% against 60%. For Qwen3-VL-8B it is 58% against 67%, and for GLM-4.6V-Flash on web pages 61% against 73%.

**A pick always names a winner.** We also gave the model each story next to the same story with one extra space in it. It leaned towards the copy with the space in 92% of the pairs, if only a little. So look at how sure a pick is. And keep asking in both orders, because the favourite side can change: GLM-4.6V-Flash likes the second of two drawings, but the first of two stories.

**Say it:** on average a pick was never worse than a grade in our tests, but how much better it is depends on the judge, the wording and the work. Try it on yours.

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

**At the end, the drawings learned from pairs are the easiest to recognise.** SigLIP names the request for 60% of the drawings after “which one is better?” and for 55% after two grades, up from 35%. The odds reach 44%. The other two single grades are back where the untrained model was.

Next, we let the trainings compete with each other. [](#table-duels) shows who won.

<figure class="figure tabular" id="table-duels">
<table>
<thead><tr><th scope="col">First against second</th><th scope="col">Gemma</th><th scope="col">Each training</th><th scope="col">Claude</th></tr></thead>
<tbody>
<tr><th scope="row">pairs against single grades</th><td>68%</td><td>73, 63, 69</td><td>77%, 89%</td></tr>
<tr><th scope="row">“which one is better?” against two grades</th><td>56%</td><td>67, 46, 55</td><td>57%</td></tr>
<tr><th scope="row">the odds against one letter</th><td>63%</td><td>74, 62, 54</td><td>72%</td></tr>
<tr><th scope="row">four wordings against the odds</th><td>48%</td><td>66, 37, 42</td><td>34%</td></tr>
</tbody>
</table>
<details class="numbers"><summary>See the numbers</summary>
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
</details>
<figcaption>How often the first one is preferred, where 50% means equally good. The third column has Gemma’s number for each training. For Gemma, a drawing that doesn’t open loses. Claude saw only drawings that open, 42 or 66 pairs for each number, and in the first row only “which one is better?” against the odds and against four wordings.</figcaption>
</figure>

**Pairs beat single grades.** Two kinds of pairs against three kinds of single grades, three trainings each, make 18 match-ups. Gemma prefers the pairs in 17 of them, and the other one is a draw. We added this comparison after we had seen the results. Of the four that we had planned, only one is clear: “which one is better?” beats four wordings 69% of the time.

**Asking more often isn’t the reason.** For a group of five, pairs ask 60 questions and the odds ask 15. But four wordings ask 60 as well, and they don’t teach better than one wording, although they notice more damage. Pairs do look at twice as many pictures as four wordings.

**We can’t say which kind of pair is the better teacher.** “Which one is better?” wins 56% of the time against two grades, but the three trainings don’t agree. So in the training, seeing two drawings at once seems to matter more than the exact question. In the damage test it was the other way round. There, two grades did no better than the odds with as many looks, and the pick helped a lot. We don’t know why. Our guess is that a damaged copy differs in one small spot, and only a pick brings that out. Five drawings of one request differ in many ways, and there two grades side by side are enough.

**Taking out luck seems to help too.** The odds beat one letter in all three trainings, once only just. But we had chosen the size of the training steps with the odds, which may favour them.

We had asked which part of the finer way does the work. At least for this model, two parts seem to help: reading the odds, which wins 63% of the time against one letter, and showing two drawings side by side, which wins 60% against the odds. We can’t say which of them does more. Asking in four wordings didn’t help.

**Say it:** the models that learned from comparing drew better than the ones that learned from single grades, whichever question we asked.

## Single grades wear out

[](#fig-curve) follows the trainings round by round. In the first chart, all five ways improve the drawings for 16 rounds, even one letter. Our guess is that five drawings of one request differ much more than a drawing and its damaged copy, so even a rough grade can sort out the worst ones. After that, the single grades lose ground again. The second chart has the grades that the frozen copy gives these drawings, read from the odds. In the trainings with the odds, they creep up to the very end.

<figure class="figure" id="fig-curve" data-draw="grades/curve">
<details class="numbers"><summary>See the numbers</summary>
<table>
<thead><tr><th scope="col"></th><th scope="col">Round</th><th scope="col">8</th><th scope="col">16</th><th scope="col">24</th><th scope="col">32</th><th scope="col">40</th><th scope="col">48</th></tr></thead>
<tbody>
<tr><th scope="row">One letter</th><td>Gemma</td><td>61%</td><td>73%</td><td>67%</td><td>59%</td><td>56%</td><td>56%</td></tr>
<tr><th scope="row"></th><td>frozen copy</td><td>0.854</td><td>0.860</td><td>0.861</td><td>0.862</td><td>0.863</td><td>0.861</td></tr>
<tr><th scope="row">The odds</th><td>Gemma</td><td>72%</td><td>77%</td><td>64%</td><td>64%</td><td>70%</td><td>69%</td></tr>
<tr><th scope="row"></th><td>frozen copy</td><td>0.856</td><td>0.867</td><td>0.871</td><td>0.873</td><td>0.874</td><td>0.875</td></tr>
<tr><th scope="row">The odds, four wordings</th><td>Gemma</td><td>73%</td><td>76%</td><td>69%</td><td>68%</td><td>66%</td><td>64%</td></tr>
<tr><th scope="row"></th><td>frozen copy</td><td>0.856</td><td>0.862</td><td>0.869</td><td>0.869</td><td>0.871</td><td>0.872</td></tr>
<tr><th scope="row">Two grades</th><td>Gemma</td><td>80%</td><td>84%</td><td>80%</td><td>87%</td><td>84%</td><td>78%</td></tr>
<tr><th scope="row"></th><td>frozen copy</td><td>0.857</td><td>0.859</td><td>0.859</td><td>0.861</td><td>0.861</td><td>0.860</td></tr>
<tr><th scope="row">Which one is better?</th><td>Gemma</td><td>78%</td><td>80%</td><td>76%</td><td>78%</td><td>76%</td><td>82%</td></tr>
<tr><th scope="row"></th><td>frozen copy</td><td>0.858</td><td>0.859</td><td>0.856</td><td>0.857</td><td>0.858</td><td>0.859</td></tr>
</tbody>
</table>
</details>
<figcaption>The first chart shows how often Gemma prefers a drawing to one by the untrained model, the second the average grade from the frozen copy, read from the odds. Both use only drawings that open and are averages of three trainings. Up to round 40 there are two drawings per request, and Gemma saw each pair in one random order. At round 48 there are four, seen in both orders. The scales start at 50% and at 0.84.</figcaption>
</figure>

All nine trainings with single grades do worse with Gemma at round 48 than at round 16. Of the six with pairs, three do worse and three do better. SigLIP sees the drawings learned from pairs get worse as well. From round 16 to round 48, two grades fall from 69% to 55%, “which one is better?” from 67% to 60%, and the odds from 55% to 44%.

Stopping early would help the single grades, then. It would also help two grades, which lose 9 points after round 32. But the pairs stay ahead. At their best round, the odds reach 77% with Gemma, “which one is better?” 82% and two grades 87%. Two grades are even ahead of “which one is better?” in every round we checked except the last.

A grade that rises while the work gets worse has a name, **reward hacking**. The judge never changes, so what it overlooks stays overlooked, and the model can drift that way at no cost. It is known from chatbots too. When [a team at OpenAI](https://arxiv.org/abs/2210.10760) trained models against a fixed judge, the score from a second, better judge first went up and then came down.

There is a second explanation that we can’t rule out. Our training may take steps that are too big. The painting project uses smaller ones, and there the plain grade [went on improving](https://github.com/OpenVerify-AI/Paint-RL#evaluation-results) for hundreds of rounds.

**Say it:** a judge that never changes can be pleased in ways that don’t make better drawings. So have someone else look at the drawings, and stop when they stop getting better.

## A taste for simple drawings

What does a frozen judge like that it shouldn’t? Here we can name one thing. It never sees the code, only the picture. But simple pictures need less code, so the length of the code shows us what it likes. In eight of the nine trainings with single grades, the code gets much shorter ([](#fig-lengths)). In five of the six with pairs, it stays about as long as it was.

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

In the trainings with “which one is better?”, we also had the frozen model grade every drawing on its own. So we can take two drawings of the same request and compare the two ways. Graded one at a time, the one with the longer code wins 45% of the time. Next to each other, it wins 51%. If length had nothing to do with quality, a fair judge would be near 50%. We can’t be sure of that, so what counts is the gap between the two.

The taste is mild, but it points the same way in all three trainings, and the training repeats it thousands of times. Four wordings don’t help much. They give the longer code the higher grade 46% of the time, so averaging leaves most of this taste in.

It isn’t the whole story, though. With single grades, the code shrinks from 641 to about 280 tokens in the first 16 rounds, while the drawings still get better, and to 230 by round 24. Then it stops shrinking, and the drawings go on getting worse. One training with one letter even kept long code, 535 tokens, and Gemma liked its drawings least of all 15.

**Say it:** a small taste that is the same every time can add up. Our judge liked simple drawings a little when it graded them one at a time, and most of the models that learned from those grades ended up with a few flat shapes. We think the one led to the other, but we didn’t test it.

## Now read the formula

You now have every part of the score in the painting project. Here it is, from [its README](https://github.com/OpenVerify-AI/Paint-RL#fine-grained-self-verification-rewards):

$$
R(x,\tau)=\frac{1}{CK}\sum_{c=1}^{C}\sum_{k=1}^{K}\sum_{g=1}^{G}p_\theta(v_g\mid x,c,\tau)\,\phi(v_g)
$$

*x* is the request and *τ* is one painting. *v* is a letter, *φ* is what the letter is worth, and *p* is the chance that the model *θ* gives it. *c* counts the three questions, and *k* the repeats.

Read it from the right. Take every letter, multiply its value by its chance, and add up. That is the last line of code in the section about dice. Then take the average over the repeats and the questions. [](#table-real) goes through the parts, with the ones that the formula leaves out.

<figure class="figure tabular" id="table-real">
<table class="full">
<thead><tr><th scope="col">In the project</th><th scope="col">In plain words</th><th scope="col">What it takes out</th><th scope="col">What our test says</th></tr></thead>
<tbody>
<tr><th scope="row">Σ over <em>g</em>, <em>p</em> × <em>φ</em></th><td>The odds of 20 letters, times what each is worth</td><td>Luck</td><td>Seems to help: the odds beat one letter in all three trainings</td></tr>
<tr><th scope="row">Σ over <em>k</em>, <em>K</em> = 4</th><td>Ask four times and take the average</td><td>Luck</td><td>We asked in four wordings instead, and it taught no better than one</td></tr>
<tr><th scope="row">Σ over <em>c</em>, <em>C</em> = 3</th><td>Ask three questions</td><td>–</td><td>Not tested. We always did it</td></tr>
<tr><th scope="row">Every pair of the five paintings</th><td>Each painting is graded next to each of the others</td><td>Part of the taste</td><td>Seems to help: two grades beat the odds in all three trainings</td></tr>
<tr><th scope="row">The order is swapped</th><td>Each painting comes first as often as second</td><td>The taste for one side</td><td>In the damage test, a pick needs it: 68% without, 86% with</td></tr>
<tr><th scope="row">Rewards normalised in each group</th><td>Take off the average of the five, divide by their spread</td><td>What the five have in common</td><td>Not tested. We always did it</td></tr>
<tr><th scope="row"><code>0.05 * compiled + 0.05 * length_ok</code></th><td>A little extra if the code runs and has a normal length</td><td>–</td><td>With single grades, this can outweigh the score</td></tr>
</tbody>
</table>
<figcaption>The reward of the painting project, part by part. Its model also thinks a little before it grades, and ours answers at once.</figcaption>
</figure>

## Where else you meet this

The same two questions come up wherever a model or a person has to judge: how much is luck, and how much is taste?

Chatbots are tuned on picks too. The idea was shown in 2017, when people [taught a simulated robot to do backflips](https://arxiv.org/abs/1706.03741) in about an hour, by choosing the better of two short clips. [Self-rewarding models](https://arxiv.org/abs/2401.10020) grade their own answers with up to 5 points, ask three times against the luck, and then learn from the best and the worst answer as a pair. And when examiners [compare school essays](https://www.aqa.org.uk/aqi/comparative-judgement-the-pros-and-cons) two at a time, they tend to agree well, though the studies behind this have been questioned.

**Say it:** when you see a grade from a model, ask two things. Would it say the same again? And would it say the same if only something unimportant had changed?

## Explain it to someone

Try each of these out loud before you open it.

<details class="qa"><summary>How can a model learn from its own grades?</summary><p>It draws the same thing several times, and a copy of it that never changes scores the drawings. Then its weights move a little, so that the drawings above the group’s average become more likely and the others less likely. This works if telling better from worse is easier than drawing the better one every time.</p></details>
<details class="qa"><summary>What is wrong with asking for a grade from A to T?</summary><p>The model gives every letter a chance and then one is picked at random. Ask again and you may get another letter. For our cat, that luck was about 40 times as big as the difference that the damage made. And without the luck, the grade still mostly says what is drawn. One damaged part hardly shows.</p></details>
<details class="qa"><summary>What does it mean to read the odds?</summary><p>You skip the roll of the dice. Take the chance of every letter, multiply it by what the letter is worth, and add up. That is the average grade you would get if you asked for ever, and it costs one question. The luck is gone, but the taste isn’t: in our test the odds were right only 60% of the time.</p></details>
<details class="qa"><summary>Why is it easier to say which of two is better?</summary><p>A grade sums up everything about a picture on one scale, and most of it is about what is drawn. Two versions of the same thing share all that, so a pick is only about what differs. It is like two bags: you can’t say what each weighs, but you can say which is heavier.</p></details>
<details class="qa"><summary>Why ask in both orders?</summary><p>Because the model has a favourite side. Ours likes the second picture, and in 59% of the pairs its pick changed when we swapped them. If each drawing comes first as often as second, the favourite side helps both equally.</p></details>
<details class="qa"><summary>Is a pick always better than a grade?</summary><p>On average it was, in our damage test. Against the best way we found to read single grades, it was 9 points ahead with the model we trained, 7 with a bigger one, and 3 with two others, which can be chance. For one kind of damage it can even lose, and it names a winner when both are equally good. So try it on your own judge first.</p></details>
<details class="qa"><summary>What happens if the judge can’t tell five drawings apart?</summary><p>It still pushes. The scores are divided by how far they are spread out, so tiny differences are stretched to full size. The model then learns whatever made those tiny differences, such as a liking for simple pictures.</p></details>
<details class="qa"><summary>The judge’s grades keep rising. Is the model getting better?</summary><p>You can’t know from the grades. In our trainings with the odds they rose to the end, while the drawings got worse again after round 16. You need a judge that had no part in the training.</p></details>
<details class="qa"><summary>Does a judge that finds more mistakes always teach better?</summary><p>Not always. In our test the best finder, “which one is better?”, was also one of the two best teachers. But four wordings found the damage more often than two grades side by side, 74% against 67%, and the models that learned from two grades drew better.</p></details>
<details class="qa"><summary>How do I test a judge when nobody knows the right answer?</summary><p>Make a right answer. Take something good, break one detail, and ask the judge about both versions. If it can’t find mistakes that you made yourself, don’t expect it to find others.</p></details>

## What we can’t say yet

- **One model, small drawings.** We trained one model with 9 billion weights, for 48 rounds. In the damage test, two of the three other models gained little from a pick. With another model or a longer training, the order may be different.
- **Three trainings per way are few.** The gap between pairs and single grades is there in all three. Taken one by one, most of the nine rows in “See the numbers” under [](#table-duels) are not clear. In only three of them is the gap clearly bigger than the differences between the trainings.
- **The main comparison came after the results.** We had planned to compare “which one is better?” with four wordings and with two grades, the odds with one letter, and four wordings with one. Counting all pairs against all single grades was an idea we had later. Its 18 match-ups also share 15 trainings, so they are not 18 separate tests.
- **The judges are models too.** We didn’t ask any people. Where Claude had a favourite, Gemma picked the same drawing in 78% of 267 pairs.
- **The wording could matter more than we saw.** All trainings except the three with four wordings use only the strict art teacher, the weakest wording for the odds. A better one might teach more, though all four together didn’t.
- **The 0.05 for a normal length can drown out a single grade.** With the odds, two drawings of one request typically get less than 0.01 apart. In a quarter of the groups where all five drawings opened, only some of the drawings got the 0.05, and then it outweighs the grade. With pairs, that almost never happened. All the drawings that missed it had too little code, so it held the single grades back from even simpler drawings. We didn’t train without it.
- **Our damage is simple.** One part of a clean drawing is missing, moved or recoloured. The model’s own drawings go wrong in other ways.

<details class="numbers"><summary>What we chose, and when</summary><ul>
<li><strong>The model.</strong> We dropped Qwen3-VL-8B before any training, because fewer than half of its drawings opened and it missed too much damage. Of our five ways, GLM-4.6V-Flash passed our limit for the damage test only with “which one is better?”. That question was in the damage test from the start, but we added it to the training only after it had done best with Qwen3-VL-8B. So we may have picked a model that suits the winner.</li>
<li><strong>The big judge.</strong> Gemma’s own grades for these drawings were all close to zero in a trial run, so we moved to comparisons before the real trainings.</li>
<li><strong>The learning rate.</strong> This is how big each step of the training is. We picked it with the odds, which may favour them.</li>
<li><strong>Looked at later.</strong> The length of the code was not in the plan either. We first noticed it in the trial run. We compared round 48 with round 16 only after we had seen the results.</li>
<li><strong>The blind look.</strong> Claude first saw 186 pairs. That was too few, so we added 210 after reading its answers. The 306 pairs here leave out 90 against the untrained model.</li>
</ul></details>

## Run it yourself

The [notebook](/notebooks/drawing_grades.ipynb) runs every step with [our scripts](https://github.com/arunslb123/arunprakashai/tree/main/public/code/drawing-grades) and shows our logs under each one. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/drawing_grades.ipynb). It is a tidied copy, and we haven’t run it from top to bottom. We used a Colab A100 with 40 GB. The 15 trainings ran together and took 5 hours and 21 minutes, and Gemma’s comparisons about 2 hours.

Three things to change, and to guess the result of before you run them:

- Ask for the pick in one order only. How much worse does it get for your model, and which side does it like?
- Use grades from 1 to 100 in place of 20 letters. Do they spread out, or do they still crowd together?
- Damage two parts in place of one. Which way of asking gains the most?
