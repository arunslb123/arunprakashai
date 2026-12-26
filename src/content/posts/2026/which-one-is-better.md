---
title: "Don’t ask a model to grade its drawing. Ask which one is better."
searchTitle: "Can a small model grade its own drawings? Grades vs “which one is better?”"
description: "A small model draws in SVG and learns from its own verdicts. Written grades are a coin toss. Asking which of two drawings is better works, as a test and as a teacher."
date: 2026-12-26T18:00:00Z
topic: models
cover:
  idea: "Which one is better?"
  motif: versus
  ground: deep
tags: ["GLM-4.6V-Flash", "reinforcement learning", "LLM as a judge", "self-verification", "SVG", "LoRA", "Gemma 4", "Qwen3-VL", "Google Colab"]
---

**A small model that grades its own drawings learns more when we ask “which one is better?” than when we ask for a grade.** The model is GLM-4.6V-Flash, which has 9 billion weights. It draws pictures as code, a frozen copy of it judges them, and it learns from the verdicts. We asked for the verdict in five ways and trained the model 15 times on one Colab GPU.

- **The grade it writes is no better than a coin toss.** We damaged 300 clean drawings a little and asked for grades. The undamaged drawing got the better one 51% of the time.
- **Asked which one is better, it notices.** It then picks the undamaged drawing 86% of the time.
- **The choice also teaches better.** Gemma 4 31B, a bigger model, prefers the drawings trained this way about two times out of three over those trained with the best kinds of single grades. Two grades for two drawings side by side are almost as good a teacher.
- **Single grades wear out.** After 16 of the 48 rounds, those drawings got worse again, while the model gave itself better and better grades.
- **A sharper grader isn’t always a better teacher.** Asking for the grade in four wordings finds much more damage, 74% against 60%, but the drawings didn’t get better.

We trained only three times per way, so the smaller gaps could be luck.

## Why look at this now

On 24 December, Jacky Kwok [showed a model that taught itself to paint](https://x.com/jackyk02/status/2135891090784063877). The model, Inkling 2 Mini, writes a small program for each painting. A copy of the same model looks at the result and grades it, and the grades are what it learns from. [The write-up](https://open-verify.com/open-ended-rl) reports that a finer way of grading reached the same quality in fewer training steps. The plain grade needed 1.2 to 1.7 times as many.

We liked it and wanted to know which part of the finer way does the work. It changes four things at once. The model sees two paintings side by side, not one. It grades on 20 levels, not 10. The grade it writes is ignored, and the chance it gave to each level is used in its place. And all of this is done four times. In [their code](https://github.com/OpenVerify-AI/Paint-RL), that is 120 questions for every five paintings, where the plain way asks 15.

So we took a similar problem that fits on one GPU: GLM-4.6V-Flash, a small open model that can look at pictures, draws in SVG, the drawing code of web pages, and grades its own drawings. We asked for its opinion in five ways. First we test whether each way notices a mistake that we made on purpose. Then we train the model with each of them and let a bigger model compare the drawings.

## How a model learns from its own grades

[](#fig-loop) shows one round of the training. The model gets a request, such as “a table lamp”, and draws it five times. A **frozen copy** of the model, one that never changes, compares the five pictures, two at a time, and gives each a score. Then the model’s weights move a little, so that it draws more like the lamps that scored high and less like the ones that scored low. This is **reinforcement learning**, and what the model learns from is called the **reward**. Here it is almost all score, 90%. The rest is for a drawing that opens without an error and for code of a normal length.

<figure class="figure" id="fig-loop" data-draw="grades/loop">
<figcaption>One request in the first round of a real run with GLM-4.6V-Flash. Each lamp is compared with the other four. Its score is the average chance the frozen copy gives it of being the better one.</figcaption>
</figure>

Only the differences inside a group of five count. If all five lamps get the same reward, nothing is learned from them. So the grader doesn’t have to be a good critic in general. It has to tell which of five similar drawings are better than the others.

That is where a plain grade gets into trouble. We also asked the copy to write a grade for each of these lamps. The fourth one, a brown shape without a bulb, got .93 out of 1, the highest of the five. In the comparisons it won almost nothing, .01.

## Five ways to ask

We asked for the frozen copy’s opinion in five ways, shown in [](#fig-ways). Every way asks about three points: does the drawing show what was asked for, is it drawn well, and does it look good as a whole.

<figure class="figure" id="fig-ways" data-draw="grades/ways">
<figcaption>Five ways to ask. Each small bar is the chance of one letter. The numbers on the right count the questions for a group of five drawings. Five drawings and three points make 15. Ten pairs, both orders and three points make 60.</figcaption>
</figure>

The first way takes the grade that the model writes, a letter from A, the best, to T, the worst. The second looks one step behind it. Before the model writes a letter, it gives every letter a chance, and then picks one at random, the likely ones more often. We call those chances the **odds**. If A counts as 1 and T as 0, with the others evenly between, the odds stand for one average grade. It costs the same as a written letter and leaves out the luck of the pick. The third way does this with four wordings of each question.

The last two ways show two drawings at a time. One asks for a grade for each. The other asks only which one is better on each point. In both, we read the odds and not the written answer.

The last three ways ask the same number of questions, 60 for a group of five. The two with pairs look at twice as many pictures, so they still cost more.

These ways cover three of the four changes in the painting project. All our grades use 20 levels, so we can’t say what the levels do, and we use four wordings in place of four repeats.

## One cat, asked about twice

[](#fig-cat) shows a cat from Twemoji, a free set of emoji, and a copy in which the two legs on the far side have slipped forward and up. We gave both to GLM-4.6V-Flash.

<figure class="figure" id="fig-cat" data-draw="grades/cat">
<figcaption>GLM-4.6V-Flash on the two cats, averaged over the three points. For “which one is better?” we also averaged over both orders.</figcaption>
</figure>

Asked for a grade, it gives almost the same odds to both cats, and the average grades are .859 and .857. That gap points the right way, but it is tiny. The model writes three letters per drawing, one for each point. If we ask again, their average moves by about .07. So the letters it writes say nothing about the legs.

Asked which cat is better, it picks the undamaged one 65% of the time. The same model, with the same two pictures, now shows that it noticed.

The order of the pictures matters a lot here. The model likes the second picture. It picked the undamaged cat 38% of the time when it came first and 91% when it came second. Asking in both orders cancels that out, so every pair in this test and in the training is asked twice.

## A choice finds the damage

One cat proves little. So we took 300 Twemoji drawings and made damaged copies of each. In every copy, a program removed, moved or recoloured one part, as in [](#fig-damage).

<figure class="figure" id="fig-damage" data-draw="grades/damage">
<figcaption>The three kinds of damage, with the share of the picture that changed. Drawings: <a href="https://github.com/jdecked/twemoji">Twemoji</a>, CC BY 4.0, damaged by us.</figcaption>
</figure>

Then we counted how often each way of asking preferred the undamaged drawing. For “which one is better?”, a pair counts as right when the undamaged drawing gets more than half of the odds. The cat above, at 65%, counts as right. A tie counts as half, and guessing would give 50%. [](#fig-ruler) puts the five ways next to each other. The first bar hardly gets past the line for guessing.

<figure class="figure" id="fig-ruler">
<p class="chart-title">How often the undamaged drawing is preferred</p>
<ul class="bars">
<li><p>One letter</p><p class="value">51%</p><div class="track"><i class="" style="width:50.8%"></i><u style="left:50.7%;width:0.3%"></u><s style="left:50%"></s></div></li>
<li><p>The odds</p><p class="value">60%</p><div class="track"><i class="forecaster" style="width:59.9%"></i><u style="left:56.8%;width:6.6%"></u><s style="left:50%"></s></div></li>
<li><p>The odds, four wordings</p><p class="value">74%</p><div class="track"><i class="forecaster" style="width:74.3%"></i><u style="left:71.3%;width:5.9%"></u><s style="left:50%"></s></div></li>
<li><p>Two grades</p><p class="value">67%</p><div class="track"><i class="gained" style="width:67.3%"></i><u style="left:64.8%;width:5.1%"></u><s style="left:50%"></s></div></li>
<li><p>Which one is better?</p><p class="value">86%</p><div class="track"><i class="gradient" style="width:85.6%"></i><u style="left:83.7%;width:4.1%"></u><s style="left:50%"></s></div></li>
</ul>
<figcaption>GLM-4.6V-Flash on 1,330 damaged copies of 300 drawings, each with more than 0.4% of the picture changed. Every size of damage counts the same. The dashed line is guessing, and the thin dark lines are 95% ranges.</figcaption>
</figure>

**The letter it writes is a coin toss, at 51%.** Reading the odds behind that letter gives 60%, and doing so with four wordings 74%. Two grades side by side reach 67%. “Which one is better?” finds the undamaged drawing 86% of the time. For a pair of drawings it needs 6 questions, as many as the plain odds and a quarter of what the four wordings need.

More letters don’t rescue the written grade. Even with 64 letters for every point, their average is right only 53% of the time. For half of the pairs, the average grades from the odds are less than .003 apart, and even 64 letters jump around more than that. So the model does see the damage. Its written grade just doesn’t show it.

Seeing two pictures is not enough either. Two grades side by side look at 12 pictures per pair, like the odds with two wordings, and the two are level, at 67% and 68%. What helps is to ask for a choice. And it helps most if we read the odds: with the six written answers, “which one is better?” is right 74% of the time and not 86%.

## The first wording is the weakest

We expected the four wordings to help because their small mistakes cancel out. That is not what happened, as [](#table-words) shows. The first wording, which we also use for the plain odds, is simply the weakest of the four. The best one alone does better than all four together.

<figure class="figure tabular" id="table-words">
<table>
<thead><tr><th scope="col">The model is told it is</th><th scope="col">Written letter</th><th scope="col">The odds</th></tr></thead>
<tbody>
<tr><th scope="row">a strict art teacher</th><td>51%</td><td>60%</td></tr>
<tr><th scope="row">an experienced illustrator checking a colleague’s work</th><td>52%</td><td>73%</td></tr>
<tr><th scope="row">a judge in a drawing contest</th><td>51%</td><td>73%</td></tr>
<tr><th scope="row">an editor choosing pictures for a children’s book</th><td>53%</td><td>77%</td></tr>
<tr><th scope="row">all four together</th><td>53%</td><td>74%</td></tr>
</tbody>
</table>
<figcaption>How often the undamaged drawing is preferred with each wording of the question for a single grade. Same model and same copies as in <a href="#fig-ruler"></a>.</figcaption>
</figure>

The written letter stays near 50% with every wording. “Which one is better?”, asked by the strict art teacher, is still 9 points ahead of the best wording for a single grade.

## Even tiny changes are noticed

[](#fig-sizes) splits the result by the size of the damage. “Which one is better?” is already right 77% of the time when at most 0.4% of the picture changed. These are the 144 smallest changes. We had decided beforehand to leave them out of the numbers above.

<figure class="figure" id="fig-sizes" data-draw="grades/sizes">
<figcaption>How often the undamaged drawing is preferred, by the share of the picture that changed. The scale starts at 40%. The odds with one wording are left out.</figcaption>
</figure>

As a check, we also moved whole drawings by a pixel and a half, which doesn’t make them any worse. There, the five ways land between 45% and 52%, which fits luck with 300 drawings.

TODO others

## Pairs teach better than single grades

Noticing damage is one thing, teaching is another. So we trained GLM-4.6V-Flash 15 times, three times with each way of asking. Every training has 48 rounds of eight requests and starts from the same model. Only the way of grading differs. Afterwards, each model draws 48 things that were not in the training. [](#fig-gallery) shows the first six.

<figure class="figure" id="fig-gallery" data-draw="grades/gallery">
<figcaption>The first six of the 48 requests (three on a phone) and the first drawing that each model made of them. Row by row we go through the three trainings. We didn’t pick the drawings.</figcaption>
</figure>

A single letter leads to simple blobs. The odds lead to a few flat shapes on a plain sky. The two ways with pairs lead to things you can recognise.

To check that this isn’t just our eyes, we asked three judges that had no part in the training. **Gemma 4 31B**, a bigger model from Google, compared drawings of the same request, in both orders. **Claude** compared some of them too, without knowing which training they came from. And **SigLIP**, a model that matches pictures with words, had to say which of the 48 requests a drawing shows. [](#table-outcome) has what Gemma and SigLIP found.

<figure class="figure tabular" id="table-outcome">
<table>
<thead><tr><th scope="col">Trained with</th><th scope="col">Drawings that open</th><th scope="col">Gemma prefers it to the untrained model</th><th scope="col">SigLIP names the request</th></tr></thead>
<tbody>
<tr><th scope="row">nothing (untrained)</th><td>76%</td><td></td><td>35%</td></tr>
<tr><th scope="row">one letter</th><td>97%</td><td>56%</td><td>33%</td></tr>
<tr><th scope="row">the odds</th><td>99%</td><td>69%</td><td>44%</td></tr>
<tr><th scope="row">the odds, four wordings</th><td>100%</td><td>64%</td><td>35%</td></tr>
<tr><th scope="row">two grades</th><td>95%</td><td>78%</td><td>55%</td></tr>
<tr><th scope="row">“which one is better?”</th><td>98%</td><td>82%</td><td>60%</td></tr>
</tbody>
</table>
<figcaption>After 48 rounds, four drawings for each of the 48 requests, average of three trainings. The last two columns leave out drawings that don’t open. With a blind guess, SigLIP would be right 2% of the time.</figcaption>
</figure>

**Every training fixes the broken code.** A quarter of the untrained model’s drawings don’t open, mostly because the code gets too long and is cut off. After the training, almost all of them open, whichever way we ask.

**Only the pairs make the drawings much easier to recognise.** SigLIP names the request for 60% of the drawings after “which one is better?” and for 55% after two grades, up from 35%. The weakest of the three trainings with “which one is better?” is level with the best of the nine with grades for one drawing at a time.

Next, we put the ways against each other. Gemma compared the drawings of two trainings directly, and so did Claude, for 306 pairs. [](#table-duels) shows how often the first of the two won.

<figure class="figure tabular full" id="table-duels">
<table>
<thead><tr><th scope="col">First against second</th><th scope="col">Gemma</th><th scope="col">Claude</th><th scope="col">Gemma, training 1</th><th scope="col">training 2</th><th scope="col">training 3</th></tr></thead>
<tbody>
<tr><th scope="row">“which one is better?” against the odds, four wordings</th><td>69%</td><td>89%</td><td>67%</td><td>66%</td><td>73%</td></tr>
<tr><th scope="row">“which one is better?” against the odds</th><td>67%</td><td>77%</td><td>79%</td><td>54%</td><td>69%</td></tr>
<tr><th scope="row">“which one is better?” against two grades</th><td>56%</td><td>57%</td><td>67%</td><td>46%</td><td>55%</td></tr>
<tr><th scope="row">the odds against one letter</th><td>63%</td><td>72%</td><td>74%</td><td>62%</td><td>54%</td></tr>
<tr><th scope="row">the odds, four wordings against the odds</th><td>48%</td><td>34%</td><td>66%</td><td>37%</td><td>42%</td></tr>
</tbody>
</table>
<figcaption>How often the first one is called better. The columns for Gemma and Claude are averages of the three trainings, and 50% means that both are equally good. For Gemma, a drawing that doesn’t open loses. Claude saw 42 pairs for the second row and 66 for each of the others, and only drawings that open. The second row wasn’t in our plan for Gemma.</figcaption>
</figure>

**“Which one is better?” beats both ways that read the odds of a single grade.** Against two grades side by side it is close to even. So seeing two drawings at once seems to matter more here than the exact question. Reading the odds and not the letter helps as well, in all three trainings.

**The four wordings are a surprise.** They notice far more damage than the plain odds, 74% against 60%, at four times the questions. As a teacher they are no better. Gemma sees no clear difference, and Claude prefers the drawings from the plain odds.

So the damage test gets the best way and the worst way right, but not the ones in between. Something else must decide how well a grade teaches.

## The grades rise, the drawings don’t

[](#fig-curve) shows what happens round by round. In the first chart, all five ways make the drawings better for the first 16 rounds. After that, the ways that look at one drawing at a time lose ground again. The second chart has the grades that the model gives itself, read from the odds of the first wording. In the trainings with the odds, they go up all the way to the end.

<figure class="figure" id="fig-curve" data-draw="grades/curve">
<figcaption>The first chart shows how often Gemma prefers a drawing to the untrained model’s drawing of the same request, the second the average grade from the odds. Both use only drawings that open and are averages of three trainings.</figcaption>
</figure>

A frozen grader has fixed blind spots, and a model that trains against it finds them. With the odds, the grade keeps rising while the drawings get worse. All nine trainings with grades for one drawing do worse with Gemma at round 48 than at round 16. Of the six with pairs, three do worse and three do better.

Stopping early helps, then, but it doesn’t change the order. At their best round, the odds reach 77% and “which one is better?” 82%. SigLIP finds some loss after round 16 in the trainings with pairs too, though they stay ahead.

## Single grades like short code

The length of the code shows one of these blind spots. The three ways that look at one drawing at a time make the code shorter ([](#fig-lengths)). The two ways that look at pairs keep it about as long as it was, with one exception.

<figure class="figure" id="fig-lengths" data-draw="grades/lengths">
<figcaption>The average length of the code for the 48 requests, in tokens, the pieces of text that a model writes. Each dot is one training. Drawings that were cut off at 1,100 tokens count too.</figcaption>
</figure>

We can see where this comes from, because we kept the odds of a single grade for every drawing, also in the trainings that didn’t use them. Take two of the five drawings of a request. In the trainings with “which one is better?”, the drawing with the longer code got the better odds 45% of the time, and it was picked 51% of the time. These are the same drawings, graded by the same frozen model. The difference is small, but it points the same way in all three trainings, and a training repeats it thousands of times.

So a grade for one drawing has a mild taste for simple ones. Round by round, the model learns to draw a dot on a plain sky. When the frozen copy sees two drawings next to each other, this taste is gone.

This may also be why the four wordings don’t teach better. They give the longer code the better grade 46% of the time, about as rarely as the plain odds do. Averaging removes luck, but not a taste that the wordings share.

## What we can’t say yet

- **One model, small drawings.** We trained one model with 9 billion weights, for 48 rounds. A longer training or a stronger grader may change the order.
- **Three trainings per way are few.** The first row of [](#table-duels) is the only one where the gap is clearly bigger than the differences between the three trainings. In the row with two grades, one of the three even points the other way.
- **The judges are models too.** Nobody asked people. Gemma and Claude pick the same drawing in 77% of the 249 pairs that both looked at.
- **The wording could matter more than we saw.** All trainings except the one with four wordings use the strict art teacher, the weakest wording for a single grade. A better one might teach more, though all four together didn’t.
- **We changed the plan along the way.** Gemma’s own grades for these drawings were all close to zero in a trial run, so we moved to comparisons before the real trainings. “Which one is better?” joined the plan after it did well in the damage test. We also picked the learning rate, how big each step of the training is, with the plain odds, which may favour them. We looked at the length of the code, and compared round 48 with round 16, only after we had seen the results.
- **Our damage is simple.** One part of a clean drawing is missing, moved or recoloured. The model’s own drawings go wrong in other ways.

## Run it yourself

The [notebook](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/drawing_grades.ipynb) runs every step with [our scripts](https://github.com/arunslb123/arunprakashai/tree/main/public/code/drawing-grades) and shows our logs under each one. It is a tidied copy, and we haven’t run it from top to bottom. We used a Colab A100 with 40 GB. The 15 trainings ran together and took 5 hours and 21 minutes, and Gemma’s comparisons about 2 hours.

To try the idea on your own model, you don’t need to train anything. Take 50 outputs you like, spoil one detail in each, and ask your grader about both versions: first for a grade, then for a choice, in both orders. If the grades can’t tell them apart, they won’t teach a model much either.
