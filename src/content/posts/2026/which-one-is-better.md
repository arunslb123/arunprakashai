---
title: "Don’t ask a model to grade its drawing. Ask which one is better."
searchTitle: "Can a small model grade its own drawings? Grades vs “which one is better?”"
description: "A small model draws in SVG and learns from its own verdicts. The grades it writes are close to a coin toss. Comparing two drawings works better, as a test and as a teacher."
date: 2026-12-26T18:00:00Z
topic: models
cover:
  idea: "Which one is better?"
  motif: versus
  ground: deep
tags: ["GLM-4.6V-Flash", "reinforcement learning", "LLM as a judge", "self-verification", "SVG", "LoRA", "Gemma 4", "Qwen3-VL", "Google Colab"]
---

**A small model that learns from its own verdicts draws better when it compares two drawings than when it grades them one at a time.** The model is GLM-4.6V-Flash, which has 9 billion weights. It draws pictures as code, a frozen copy of it judges them, and it learns from the verdicts. We asked for the verdict in five ways and trained the model 15 times on one Colab GPU.

- **The grade it writes is hardly better than a coin toss.** We damaged 300 clean drawings a little and asked for grades. The undamaged drawing got the better one 51% of the time.
- **Asked which of the two is better, it notices.** It then favours the undamaged drawing 86% of the time.
- **Comparing also teaches better.** Gemma 4 31B, a bigger model, judged the drawings after the training. In 17 of 18 match-ups it preferred the model that had learned from comparisons to the one that had learned from single grades. The last one was a draw.
- **Single grades wear out.** A training has 48 rounds. After round 16, the models that learned from single grades drew worse again.
- **The sharper grader wasn’t the better teacher.** Asking for the grade in four different wordings finds more damage than asking in one, but the drawings came out no better.

We trained only three times per way. That is enough to see that comparing wins, and too few to say which of our two ways to compare teaches better.

## Why look at this now

On 24 December, Jacky Kwok [showed a model that taught itself to paint](https://x.com/jackyk02/status/2135891090784063877). The model writes a small program for each painting. A copy of the same model looks at the result and grades it, and the grades are what it learns from. [The write-up](https://open-verify.com/open-ended-rl) reports that a finer way of grading reached the same quality in fewer training steps. The plain grade needed 1.2 to 1.7 times as many.

We liked it and wanted to know which part of the finer way does the work. It changes four things at once. The model sees two paintings side by side. It grades on 20 levels where the plain way has 10. Before it writes a grade, it gives every level a chance, and the finer way uses these chances and ignores the grade itself. And all of this is done four times. In [their code](https://github.com/OpenVerify-AI/Paint-RL), that is 120 questions for every five paintings, where the plain way asks 15.

So we took a similar problem that fits on one GPU. GLM-4.6V-Flash, a small open model that can look at pictures, draws in SVG, the code that web pages use for drawings. Then a copy of it judges the drawings, in one of five ways. First we test whether each way notices a mistake that we made on purpose. Then we train the model with each of them and let other models judge what it draws.

## How a model learns from grades

[](#fig-loop) shows how the training works for one request. The model gets a request, such as “a table lamp”, and draws it five times. A **frozen copy** of the model, one that never changes, compares the five pictures, two at a time, and gives each a score. Then the model’s weights move a little, so that it draws more like the lamps that scored high and less like the ones that scored low. One round does this for eight requests. This is **reinforcement learning**, and what the model learns from is called the **reward**. Here 90% of the reward is the score. The rest is for drawings that open without an error and for code of a normal length.

<figure class="figure" id="fig-loop" data-draw="grades/loop">
<figcaption>One request in the first round of a real run with GLM-4.6V-Flash. Each lamp is compared with the other four. Its score is the average chance the frozen copy gives it of being the better one.</figcaption>
</figure>

Only the differences inside a group of five count. If all five lamps get the same reward, nothing is learned from them. So the grader only has to tell which of five similar drawings are better than the others.

A written grade can get this wrong. We also asked the copy to grade each of these lamps with letters, which we turn into numbers from 0 to 1. The fourth lamp, a brown shape without a bulb, got 0.93, the highest of the five. In the comparisons it got 0.01, the lowest.

## Five ways to ask

[](#fig-ways) shows our five ways. Every way asks about three points: does the drawing show what was asked for, is it drawn well, and does it look good as a whole. A grade is one of 20 letters, from A, the best, to T, the worst.

<figure class="figure" id="fig-ways" data-draw="grades/ways">
<figcaption>Each small bar is the chance of one letter. The numbers on the right count the questions for five drawings. Single grades need 5 drawings × 3 points, and four times that with four wordings. Pairs need 10 pairs × 2 orders × 3 points.</figcaption>
</figure>

The first three ways show the model one drawing at a time, so we call them **single grades**. The first takes the letter that the model writes. The second looks one step behind it. Before the model writes a letter, it gives every letter a chance, and then picks one at random, the likely ones more often. We call those chances the **odds**. If A counts as 1 and T as 0, with the others evenly between, the odds stand for one average grade. It costs the same as a written letter and leaves out the luck of the pick.

The third way does this with four **wordings** of each question. In each one, the model is told that it is someone else, such as a strict art teacher or a judge in a drawing contest. The other four ways use only the art teacher.

The last two ways show two drawings at a time, so we call them **pairs**. One asks for a grade for each. The other asks only which one is better on each point. In both, we read the odds and ignore the written answer.

The four wordings and both kinds of pairs ask the same number of questions, 60 for a group of five. The pairs look at twice as many pictures, so they still cost more.

“Two grades” is the closest to what the painting project does, and “which one is better?” is our own addition. We can’t test everything. All our grades use 20 levels, we ask in four wordings where the project repeats the question four times, and our model answers at once, while theirs thinks a little first. A written grade may do better that way.

## One cat, asked about twice

[](#fig-cat) shows a cat from Twemoji, a free set of emoji, and a copy in which the two legs on the far side have slipped forward and up. We gave both to GLM-4.6V-Flash.

<figure class="figure" id="fig-cat" data-draw="grades/cat">
<figcaption>GLM-4.6V-Flash on the two cats, averaged over the three points. For “which one is better?” we also averaged over both orders.</figcaption>
</figure>

Asked for a grade, it gives almost the same odds to both cats, and the average grades are 0.859 and 0.857. That gap points the right way, but it is tiny. The model writes three letters per drawing, one for each point. If we ask again, their average moves by about 0.07. So the letters it writes say nothing about the legs.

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
<figcaption>GLM-4.6V-Flash on 1,330 damaged copies of 300 drawings, each with more than 0.4% of the picture changed. We sorted the copies into five groups by how much changed, and each group counts the same. The dashed line is guessing, and the thin dark lines are 95% ranges.</figcaption>
</figure>

**Asking which one is better works best, and here it is cheap.** With only two drawings to compare, it needs 6 questions, as many as the plain odds and a quarter of what the four wordings need.

**More letters don’t rescue the written grade.** Even with 64 letters for every point, their average is right only 53% of the time. The plain odds do favour the undamaged drawing, but by very little. For half of the pairs, the two average grades are less than 0.003 apart, and even the average of 64 letters jumps around more than that.

**Seeing two pictures is not enough either.** Two grades side by side are right 67% of the time, but they look at twice as many pictures as the plain odds. If we give the odds as many looks, by asking in two wordings, they reach 68% with one drawing at a time. What helps is to ask for a choice, and to read the odds of the answer. With the six written answers, “which one is better?” gets 74%. They often end in a tie, which counts as half.

## The first wording is the weakest

We expected the four wordings to help because their small mistakes cancel out. But [](#table-words) shows that the first wording, which we also use for the plain odds, is the weakest of the four. The best one alone does better than all four together.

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

The written letter stays near 50% with every wording. “Which one is better?” uses the strict art teacher, the weakest wording, and is still 9 points ahead of the best wording for a single grade.

## Even tiny changes are noticed

[](#fig-sizes) splits the result by the size of the damage. “Which one is better?” is already right 77% of the time when at most 0.4% of the picture changed. These are the 144 smallest changes. We had decided beforehand to leave them out of the numbers above.

<figure class="figure" id="fig-sizes" data-draw="grades/sizes">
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
<figcaption>The same test, by the share of the picture that changed. The dots on the left are drawings that we only moved by a pixel and a half. The scale starts at 40%, and the odds with one wording are left out.</figcaption>
</figure>

As a check, we also moved whole drawings by a pixel and a half, which doesn’t make them any worse. There, the five ways land between 45% and 52%, which fits luck with 300 drawings.

TODO others

## Pairs teach better than single grades

The next question is which way teaches best. So we trained GLM-4.6V-Flash 15 times, three times with each way of asking. Every training has 48 rounds of eight requests and starts from the same model. Only the way of grading differs. Afterwards, each model draws 48 things that were not in the training. [](#fig-gallery) shows the first six.

<figure class="figure" id="fig-gallery" data-draw="grades/gallery">
<figcaption>The first six of the 48 requests (three on a phone) and the first drawing that each model made of them. The first request shows training 1, the second training 2, the third training 3, and then again from 1. We didn’t pick the drawings.</figcaption>
</figure>

With single grades, most of these drawings are a few flat shapes. With pairs, more of them look like what was asked for.

To check that this isn’t just our eyes, we asked three judges that never graded anything during the training:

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

**We can’t say which kind of pair is the better teacher.** “Which one is better?” wins 56% of the time against two grades, but the three trainings don’t agree. So in the training, seeing two drawings at once seems to matter more than the exact question. In the damage test it was the other way round. There, two pictures alone didn’t help, and the choice did.

**Reading the odds seems to help too.** The plain odds beat the written letter in all three trainings, once only just.

**Four wordings don’t teach better than one.** They notice more damage than the plain odds, 74% against 60%, at four times the questions. But Gemma sees no clear difference between the drawings, and Claude prefers the ones from the plain odds.

That answers our first question, at least for this model. The part of the finer way that does most of the work is showing two drawings side by side. Reading the odds seems to add something. Asking four times, in our case in four wordings, adds nothing that we can see.

The damage test would have told us only part of this. It puts the written letter last, as the training does, but it ranks the four wordings above two grades. To see why the wordings don’t help, we looked at how the drawings change during the training.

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

One explanation is that the grader is frozen. What it overlooks stays the same, and the model can learn to use it. Another is that our training takes steps that are too big. The painting project uses smaller steps, and there the plain grade [went on improving](https://github.com/OpenVerify-AI/Paint-RL#evaluation-results) for hundreds of rounds.

## Single grades favour short code

The length of the code shows one thing that a frozen grader can overlook. In eight of the nine trainings with single grades, the code gets much shorter ([](#fig-lengths)). In five of the six with pairs, it stays about as long as it was.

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

We can see where this comes from, because we kept the single grade from the odds for every drawing, also in the trainings that didn’t use it. Take two of the five drawings of a request. In the trainings with “which one is better?”, the one with the longer code got the higher single grade only 45% of the time. From the comparisons, it got the higher score 51% of the time. A grader that doesn’t care about length would be near 50%. These are the same drawings, judged by the same frozen model. The difference is small, but it points the same way in all three trainings, and a training repeats it thousands of times.

So a single grade has a mild taste for short code, and round by round the drawings get simpler. When the frozen copy sees two drawings next to each other, the taste is gone. This may also be why four wordings don’t teach better than one. They give the longer code the higher grade 46% of the time, almost the same as the plain odds.

It isn’t the whole story, though. One training with a single letter kept long code, 535 tokens, and Gemma liked its drawings least of all 15.

## What we can’t say yet

- **One model, small drawings.** We trained one model with 9 billion weights, for 48 rounds. A longer training or a stronger grader may change the order.
- **Three trainings per way are few.** The gap between pairs and single grades is clear: on average, the pairs win 73%, 63% and 69% of the time in the three trainings. Most of the single rows in [](#table-duels) are not. In only three of the nine is the gap clearly bigger than the differences between the trainings.
- **The judges are models too.** We didn’t ask any people. Where Claude had a favourite, Gemma picked the same drawing in 78% of 267 pairs.
- **The wording could matter more than we saw.** All trainings except the three with four wordings use only the strict art teacher, the weakest wording for a single grade. A better one might teach more, though all four together didn’t.
- **The points for a normal length may matter.** They are worth 0.05, and the odds of two drawings of one request are typically less than 0.01 apart. In a quarter of the groups in the trainings with the plain odds, the drawings differed in these points, which then outweigh the grade. With pairs, that almost never happened.
- **We may have picked a model that suits the winner.** We dropped Qwen3-VL-8B before any training, because fewer than half of its drawings opened and it missed too much damage. GLM-4.6V-Flash passed our limit for the damage test only with “which one is better?”, which we had added after seeing it do well with the first model.
- **We changed the plan along the way.** Gemma’s own grades for these drawings were all close to zero in a trial run, so we moved to comparisons before the real trainings. We also picked the learning rate, how big each step of the training is, with the plain odds, which may favour them.
- **Some comparisons came after the results.** Before the training, we had planned four rows of [](#table-duels): “which one is better?” against four wordings and against two grades, and the last two. We looked at the length of the code, and compared round 48 with round 16, only after we had seen the results. Claude first saw 186 pairs. That was too few, so we added 210 after reading its answers. The 306 pairs here leave out 90 against the untrained model.
- **Our damage is simple.** One part of a clean drawing is missing, moved or recoloured. The model’s own drawings go wrong in other ways.

## Run it yourself

The [notebook](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/drawing_grades.ipynb) runs every step with [our scripts](https://github.com/arunslb123/arunprakashai/tree/main/public/code/drawing-grades) and shows our logs under each one. It is a tidied copy, and we haven’t run it from top to bottom. We used a Colab A100 with 40 GB. The 15 trainings ran together and took 5 hours and 21 minutes, and Gemma’s comparisons about 2 hours.

To try the idea on your own model, you don’t need to train anything. Take 50 outputs you like, spoil one detail in each, and ask your grader about both versions: first for a grade, then for a choice, in both orders. If the choice can tell them apart and the grades can’t, start with the choice. This is a cheap first check. It doesn’t tell you how well either of them teaches.
