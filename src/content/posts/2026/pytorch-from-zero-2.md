---
title: "PyTorch from zero, 2: how a model decides"
description: "How a model says yes or no, why networks have layers, and how they pick one answer of ten. Then you draw a digit, and a network you understand reads it."
date: 2026-12-31T15:10:00Z
topic: models
cover:
  idea: "Turn scores into a choice"
  motif: network
  ground: deep
tags: ["PyTorch", "beginner", "machine learning", "logistic regression", "sigmoid", "cross-entropy", "neural network", "ReLU", "vanishing gradient", "overfitting", "matrix multiplication", "DataLoader", "softmax", "MNIST", "Python", "video"]
---

**By the end you can explain to a friend how a model says yes or no, why networks have layers, and how they pick one answer out of ten. Then you draw a digit, and a network that you understand reads it.**

First a game. There are avocados on the kitchen counter. Once a day you press one, and you write down whether it is ready to eat:

> Day 1 no, day 2 no, day 3 no, day 4 yes, day 5 yes, day 6 yes

(We made them up.) Now three and a half days have gone by. Is it ready?

You said something like “maybe, about even”. The question was yes or no, and you said how sure you are. That is also the best answer that anyone can give here.

In [the first post](/posts/2026/pytorch-from-zero-1.html) the answer was always an amount, such as 23 seconds for seven floors in an elevator. Now the model has to learn your kind of answer. At the end it chooses between ten, and a chat model picks its next word in the same way.

If you haven’t read it, these five points are enough:

- A **model** is a program that learns its job from examples. It multiplies what goes in by numbers of its own, its **weights**, and what comes out is its **guess**. One of the weights, the **bias**, is only added at the end.
- The **loss** is one number for how wrong the guesses are.
- The **slope** of a weight says how the loss moves when that weight goes up. We find the slopes by going back from the loss through the model, and what travels back is the **blame**.
- Training nudges every weight a little against its slope, again and again. The **learning rate** sets how big the nudges are.
- In PyTorch that takes three steps. Make the model. Choose a loss, and an optimizer, the part that nudges. Then run five lines: guess, measure, empty the old slopes, go back to find the new ones, nudge.

[](#table-parts) says what we change in these three steps.

| Part | The question | What changes in the program | Minutes |
| --- | --- | --- | --- |
| 1 | How does a model say “maybe”? | The loss | 15 |
| 2 | What if one sum isn’t enough? | The model, and the optimizer | 25 |
| 3 | What if there are too many examples to look at in one go? | How the data comes in | 10 |
| 4 | What if there are ten answers, not two? | The last layer, and the loss once more | 25 |

*Table: The four parts, with a place to stop after each one. That makes 75 minutes with the videos and a try at every figure, and about 45 if you only read. {#table-parts}*

You can skip the code and still follow. [](#table-short) at the end has it all on one page.

<h2 class="bare part">Part 1: Yes or no</h2>

Can the model from the first post give such an answer?

## A straight line can’t say maybe

That model is a straight line: a weight times the day, plus a bias. We write 1 for yes and 0 for no, and train it on the six days. This is the best line it can find:

**answer = 0.257 × day − 0.4**

1. Day 3.5 gives 0.257 × 3.5 − 0.4 = 0.5. That is halfway between no and yes, so “about even”, as you said.
2. Day 6 gives 1.14.
3. Day 10 gives 2.17.
4. Day 1 gives −0.14.

We would like to read these numbers as “how sure is it that this one is ready?”. Then 0.5 means 50%. But on day 10 it would be 217% sure, and on day 1 minus 14%.

What we want is a **share**: a number from 0 to 1, or from 0% to 100%. In [](#fig-line) that is the white band, and the line runs out of it at both ends.

<figure class="figure" id="fig-line" data-draw="torch2/lineFails">
<figcaption>The six days as dots, 0% for “no” and 100% for “yes”, and the best straight line through them. Where the line is red, its answer makes no sense as a share.</figcaption>
</figure>

Here is the same in code. Three lines come first, once for the whole post. They fetch PyTorch and its ready-made parts, and set how decimals are printed.

```python
import torch
from torch import nn
torch.set_printoptions(precision=3, sci_mode=False)
```

The rest is the program from the first post, with other numbers. `days` and `ready` are tables with one column, one row for each day.

```python
days = torch.tensor([[1.], [2.], [3.], [4.], [5.], [6.]])
ready = torch.tensor([[0.], [0.], [0.], [1.], [1.], [1.]])

torch.manual_seed(0)
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
for step in range(2000):
    guess = model(days)
    loss = loss_fn(guess, ready)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

Then we print the two weights, and what the model says for days 1, 3.5 and 10. (Where a block prints more than its lines say, the missing lines are in the notebook.)

```text printed
w 0.257  b -0.400
tensor([[-0.143],
        [ 0.500],
        [ 2.171]])
```

The line isn’t useless. Call everything over 0.5 a yes, and all six days come out right.

**Say it:** nobody can be 217% sure. A straight line never stops climbing, so it can’t say how sure it is.

## Squash the score

So we keep the line, and stop asking it for a share. It gives a **score**, which may be any number. High means yes, low means no, and 0 is right in the middle. Then one more step turns the score into a share.

Here it is with a weight of 2 and a bias of −7. (We chose these two. Training finds its own in a moment.)

1. **Day 3 goes in.** The score is 2 × 3 − 7 = −1. That is a little below 0, so “rather no”.
2. **Squash.** A fixed rule turns −1 into 0.27. The model is 27% sure that the avocado is ready.
3. **Day 3.5** gets the score 0, and the share 50%.
4. **Day 4** gets the score 1, and the share 73%.

The rule is the same for every score. It bends the whole line into the band between 0 and 1:

| The score | The share it becomes |
| --- | --- |
| −4 | 2% |
| −2 | 12% |
| 0 | 50% |
| 2 | 88% |
| 4 | 98% |

This bend is called the **sigmoid**: it squashes any number to between 0 and 1. A score far below 0 lands near 0%, one far above 0 lands near 100%, and neither ever quite gets there. [](#fig-squash) shows our three days on their way from the score to the share.

<figure class="figure" id="fig-squash" data-draw="torch2/squash">
<figcaption>From score to share, with the weight 2 and the bias −7. Follow a yellow line down: day 3 has the score −1 and gets 27%.</figcaption>
</figure>

Inside, the rule is one short formula:

**share = 1 ÷ (1 + e<sup>−score</sup>)**

The *e* is a fixed number, about 2.718. Take a score of 2. Then e<sup>−2</sup> means 1 ÷ (2.718 × 2.718), which is 0.135. So the share is 1 ÷ 1.135 = 0.88, as in the table.

```python
def sigmoid(score):
    return 1 / (1 + torch.exp(-score))

scores = torch.tensor([-4., -2., 0., 2., 4.])
print(sigmoid(scores))
print(torch.sigmoid(scores))

three_days = torch.tensor([3.0, 3.5, 4.0])
print(sigmoid(2 * three_days - 7))
print(sigmoid(6 * three_days - 21))
```

`torch.exp` raises *e* to a power, for all five scores at once. PyTorch has the whole rule ready as `torch.sigmoid`. The last two lines try days 3, 3.5 and 4 with two settings of the weights.

```text printed
tensor([0.018, 0.119, 0.500, 0.881, 0.982])
tensor([0.018, 0.119, 0.500, 0.881, 0.982])
tensor([0.269, 0.500, 0.731])
tensor([0.047, 0.500, 0.953])
```

The last two rows show what each weight does now. The answer turns from no to yes where the score is 0, and that is day 3.5 both times. But with a weight of 6 the turn is much more sudden: day 3 falls from 27% to 5%, and day 4 rises from 73% to 95%. So the weight sets how sudden the turn is, and the bias moves it to an earlier or a later day.

This little model is a **weighted sum** (multiply, add up, add the bias) and then a squash. Its long name is **logistic regression**. The name misleads, because regression usually means that a model gives an amount. This one decides.

**Say it:** first the model adds up a score, which can be any number. Then it squashes the score to between 0% and 100%, and that is how sure it is.

## A fairer penalty

The model can now say how sure it is. To train it, we need a loss that judges such an answer.

Two people forecast the weather. One is 60% sure that it will rain, the other is 99% sure. The day stays dry. Who should be more ashamed?

The second one, by far. The first had left some room for a dry day. So the penalty should ask: **how surprised were you by what happened?**

1. Take the share that each one gave to what really happened. Dry got 40% from the first and 1% from the second.
2. Turn that share into a surprise. The smaller the share, the larger the surprise. 40% makes 0.92, and 1% makes 4.61, five times as much.

The step from share to surprise is a **logarithm**, with a minus in front so that it comes out above 0. In code it is <code style="white-space: nowrap">-torch.log(share)</code>. (On a calculator it is the key `ln`, not `log`. For 0.4 it gives −0.92.) You need to know one thing about it: each time you cut the share in half, the surprise grows by the same 0.69. A share of 100% is no surprise, so 0. Then 50% makes 0.69, 25% makes 1.39, and 12.5% makes 2.08. A share of 0% would be a surprise without end.

The average surprise over all the examples is our new loss. Its name is **binary cross-entropy**, and binary says that there are two answers.

[](#table-penalty) puts it beside the loss of the first post, the squared error. The second forecaster gave the truth 1%, so the miss is 0.99, and squared that is 0.98.

| The share that went to the right answer | The surprise | The squared error |
| --- | --- | --- |
| 99% | 0.01 | 0.00 |
| 90% | 0.11 | 0.01 |
| 50% | 0.69 | 0.25 |
| 10% | 2.30 | 0.81 |
| 1% | 4.61 | 0.98 |

*Table: Two penalties for the same answers. {#table-penalty}*

The squared error can’t go over 1, however wrong the model is. There is a worse problem, and the table doesn’t show it.

A share of 1% belongs to a score of −4.6. Move the score up by 0.1. The surprise falls by 0.099, from 4.610 to 4.511. The squared error falls by only 0.002, from 0.980 to 0.978. That is about fifty times less, exactly where the model is most wrong.

At this rate, a whole step of the score would make 0.99 against 0.02. These two numbers are the slopes, and a slope says how hard a penalty pushes the score up.

The reason is the curve in [](#fig-squash). At both ends it is nearly flat. If the score moves a little there, the share hardly moves, and neither does the squared error. The surprise makes up for that: its push is always 1 minus the share that the right answer got.

In [](#fig-penalty) the model gives the right answer only 1%. Which penalty gets it out of there? Guess, then let both learn.

<figure class="figure" id="fig-penalty" data-demo="torch2:penalty">
<div class="room"></div>
<div class="sketch" role="img" aria-label="Two penalties for every score of the right answer. The surprise climbs without end as the score falls. The squared error stays under 1 and goes flat.">
<svg class="wide" width="678" height="294" viewBox="0 0 678 294"><path class="axis" d="M22 230L672 230"></path><text x="14" y="234" class="end">0</text><path class="rule" d="M22 188.4L672 188.4"></path><text x="14" y="192.4" class="end">1</text><path class="rule" d="M22 146.8L672 146.8"></path><text x="14" y="150.8" class="end">2</text><path class="rule" d="M22 105.2L672 105.2"></path><text x="14" y="109.2" class="end">3</text><path class="rule" d="M22 63.6L672 63.6"></path><text x="14" y="67.6" class="end">4</text><path class="rule" d="M22 22L672 22"></path><text x="14" y="26" class="end">5</text><text x="0" y="11">penalty</text><path class="axis" d="M81.7 230L81.7 235"></path><text x="81.7" y="250" class="mid strong">−4</text><text x="81.7" y="267" class="mid">2%</text><path class="axis" d="M214.3 230L214.3 235"></path><text x="214.3" y="250" class="mid strong">−2</text><text x="214.3" y="267" class="mid">12%</text><path class="axis" d="M347 230L347 235"></path><text x="347" y="250" class="mid strong">0</text><text x="347" y="267" class="mid">50%</text><path class="axis" d="M479.7 230L479.7 235"></path><text x="479.7" y="250" class="mid strong">2</text><text x="479.7" y="267" class="mid">88%</text><path class="axis" d="M612.3 230L612.3 235"></path><text x="612.3" y="250" class="mid strong">4</text><text x="612.3" y="267" class="mid">98%</text><text x="0" y="250" class="strong">score</text><text x="0" y="267">share</text><text x="347" y="288" class="mid">score of the right answer, and under it the share that the squash makes of it</text><path class="curve squared" d="M22 189L28.6 189.1L35.3 189.1L41.9 189.2L48.5 189.3L55.2 189.4L61.8 189.5L68.4 189.6L75.1 189.7L81.7 189.9L88.3 190L95 190.2L101.6 190.4L108.2 190.6L114.9 190.8L121.5 191L128.1 191.3L134.8 191.6L141.4 191.9L148 192.3L154.7 192.6L161.3 193L167.9 193.5L174.6 194L181.2 194.5L187.8 195L194.4 195.6L201.1 196.3L207.7 197L214.3 197.7L221 198.5L227.6 199.4L234.2 200.3L240.9 201.2L247.5 202.2L254.1 203.2L260.8 204.3L267.4 205.4L274 206.6L280.7 207.8L287.3 209L293.9 210.2L300.6 211.4L307.2 212.7L313.8 213.9L320.5 215.1L327.1 216.3L333.7 217.4L340.4 218.5L347 219.6L353.6 220.6L360.3 221.6L366.9 222.5L373.5 223.3L380.2 224.1L386.8 224.8L393.4 225.4L400.1 226L406.7 226.5L413.3 227L420 227.4L426.6 227.8L433.2 228.1L439.9 228.4L446.5 228.6L453.1 228.8L459.8 229L466.4 229.2L473 229.3L479.7 229.4L486.3 229.5L492.9 229.6L499.6 229.7L506.2 229.7L512.8 229.8L519.4 229.8L526.1 229.8L532.7 229.9L539.3 229.9L546 229.9L552.6 229.9L559.2 229.9L565.9 229.9L572.5 230L579.1 230L585.8 230L592.4 230L599 230L605.7 230L612.3 230L618.9 230L625.6 230L632.2 230L638.8 230L645.5 230L652.1 230L658.7 230L665.4 230L672 230"></path><path class="curve surprise" d="M22 25.9L28.6 30L35.3 34.1L41.9 38.2L48.5 42.3L55.2 46.5L61.8 50.6L68.4 54.7L75.1 58.8L81.7 62.8L88.3 66.9L95 71L101.6 75.1L108.2 79.1L114.9 83.2L121.5 87.2L128.1 91.2L134.8 95.2L141.4 99.2L148 103.2L154.7 107.1L161.3 111.1L167.9 115L174.6 118.9L181.2 122.7L187.8 126.5L194.4 130.3L201.1 134.1L207.7 137.8L214.3 141.5L221 145.2L227.6 148.8L234.2 152.3L240.9 155.8L247.5 159.2L254.1 162.6L260.8 165.9L267.4 169.1L274 172.3L280.7 175.4L287.3 178.4L293.9 181.3L300.6 184.1L307.2 186.8L313.8 189.5L320.5 192L327.1 194.5L333.7 196.8L340.4 199L347 201.2L353.6 203.2L360.3 205.1L366.9 206.9L373.5 208.7L380.2 210.3L386.8 211.8L393.4 213.2L400.1 214.6L406.7 215.8L413.3 217L420 218L426.6 219L433.2 220L439.9 220.8L446.5 221.6L453.1 222.3L459.8 223L466.4 223.6L473 224.2L479.7 224.7L486.3 225.2L492.9 225.6L499.6 226L506.2 226.4L512.8 226.7L519.4 227L526.1 227.3L532.7 227.5L539.3 227.8L546 228L552.6 228.2L559.2 228.3L565.9 228.5L572.5 228.6L579.1 228.8L585.8 228.9L592.4 229L599 229.1L605.7 229.2L612.3 229.2L618.9 229.3L625.6 229.4L632.2 229.4L638.8 229.5L645.5 229.5L652.1 229.6L658.7 229.6L665.4 229.7L672 229.7"></path><text x="158" y="126" class="surprise end">surprise</text><text x="134.8" y="215" class="squared mid">squared error</text><path class="past squared" d="M42.2 189.2h0M43.5 189.2h0M44.8 189.3h0M46.2 189.3h0M47.6 189.3h0M49.0 189.3h0M50.4 189.3h0M51.9 189.4h0M53.4 189.4h0M54.9 189.4h0M56.5 189.4h0M58.1 189.4h0M59.7 189.5h0M61.4 189.5h0M63.1 189.5h0M64.9 189.6h0M66.7 189.6h0M68.5 189.6h0M70.4 189.7h0M72.4 189.7h0M74.4 189.7h0M76.5 189.8h0M78.6 189.8h0M80.8 189.9h0M83.1 189.9h0M85.4 190.0h0M87.9 190.0h0M90.4 190.1h0M93.0 190.1h0M95.7 190.2h0M98.5 190.3h0M101.4 190.4h0M104.4 190.5h0M107.6 190.6h0M110.9 190.7h0M114.4 190.8h0M118.0 190.9h0M121.9 191.1h0M125.9 191.2h0M130.2 191.4h0M134.7 191.6h0M139.5 191.8h0M144.6 192.1h0M150.0 192.4h0M155.9 192.7h0M162.2 193.1h0M169.0 193.6h0M176.5 194.1h0M184.6 194.8h0M193.5 195.6h0M203.4 196.5h0M214.4 197.7h0M226.7 199.2h0M240.4 201.1h0M255.8 203.5h0M272.9 206.4h0M291.4 209.7h0M311.0 213.4h0M330.5 216.9h0M348.8 219.9h0"></path><circle cx="365.2" cy="222.2" r="8" class="ball squared"></circle><path class="past surprise" d="M42.2 38.4h0M107.9 78.9h0M172.5 117.6h0M234.3 152.3h0M290.4 179.7h0M336.9 197.9h0M372.6 208.4h0M399.4 214.4h0M420.1 218.1h0M436.7 220.4h0M450.3 222.0h0M461.8 223.2h0M471.8 224.1h0M480.6 224.8h0M488.4 225.3h0M495.4 225.8h0M501.8 226.2h0M507.7 226.5h0M513.1 226.7h0M518.1 227.0h0M522.8 227.2h0M527.1 227.3h0M531.3 227.5h0M535.1 227.6h0M538.8 227.8h0M542.3 227.9h0M545.6 228.0h0M548.8 228.1h0M551.8 228.1h0M554.7 228.2h0M557.5 228.3h0M560.1 228.4h0M562.7 228.4h0M565.2 228.5h0M567.6 228.5h0M569.9 228.6h0M572.1 228.6h0M574.2 228.7h0M576.3 228.7h0M578.4 228.7h0M580.3 228.8h0M582.2 228.8h0M584.1 228.9h0M585.9 228.9h0M587.7 228.9h0M589.4 228.9h0M591.0 229.0h0M592.7 229.0h0M594.3 229.0h0M595.8 229.0h0M597.4 229.1h0M598.8 229.1h0M600.3 229.1h0M601.7 229.1h0M603.1 229.1h0M604.5 229.2h0M605.8 229.2h0M607.1 229.2h0M608.4 229.2h0M609.7 229.2h0"></path><circle cx="610.9" cy="229.2" r="8" class="ball surprise"></circle></svg>
<svg class="narrow" width="316" height="262" viewBox="0 0 316 262"><path class="axis" d="M22 200L310 200"></path><text x="14" y="204" class="end">0</text><path class="rule" d="M22 164.4L310 164.4"></path><text x="14" y="168.4" class="end">1</text><path class="rule" d="M22 128.8L310 128.8"></path><text x="14" y="132.8" class="end">2</text><path class="rule" d="M22 93.2L310 93.2"></path><text x="14" y="97.2" class="end">3</text><path class="rule" d="M22 57.6L310 57.6"></path><text x="14" y="61.6" class="end">4</text><path class="rule" d="M22 22L310 22"></path><text x="14" y="26" class="end">5</text><text x="0" y="11">penalty</text><path class="axis" d="M48.4 200L48.4 205"></path><text x="48.4" y="220" class="mid strong">−4</text><text x="48.4" y="237" class="mid">2%</text><path class="axis" d="M107.2 200L107.2 205"></path><text x="107.2" y="220" class="mid strong">−2</text><text x="107.2" y="237" class="mid">12%</text><path class="axis" d="M166 200L166 205"></path><text x="166" y="220" class="mid strong">0</text><text x="166" y="237" class="mid">50%</text><path class="axis" d="M224.8 200L224.8 205"></path><text x="224.8" y="220" class="mid strong">2</text><text x="224.8" y="237" class="mid">88%</text><path class="axis" d="M283.6 200L283.6 205"></path><text x="283.6" y="220" class="mid strong">4</text><text x="283.6" y="237" class="mid">98%</text><text x="0" y="220" class="strong"></text><text x="0" y="237"></text><text x="166" y="257" class="mid">score of the right answer, and its share</text><path class="curve squared" d="M22 164.9L24.9 165L27.9 165L30.8 165.1L33.8 165.2L36.7 165.3L39.6 165.3L42.6 165.4L45.5 165.6L48.4 165.7L51.4 165.8L54.3 165.9L57.3 166.1L60.2 166.3L63.1 166.5L66.1 166.7L69 166.9L72 167.1L74.9 167.4L77.8 167.7L80.8 168L83.7 168.4L86.7 168.7L89.6 169.2L92.5 169.6L95.5 170.1L98.4 170.6L101.3 171.1L104.3 171.7L107.2 172.4L110.2 173.1L113.1 173.8L116 174.5L119 175.4L121.9 176.2L124.9 177.1L127.8 178L130.7 179L133.7 180L136.6 181L139.6 182L142.5 183.1L145.4 184.1L148.4 185.2L151.3 186.2L154.2 187.2L157.2 188.3L160.1 189.2L163.1 190.2L166 191.1L168.9 192L171.9 192.8L174.8 193.6L177.8 194.3L180.7 194.9L183.6 195.5L186.6 196.1L189.5 196.6L192.4 197L195.4 197.4L198.3 197.8L201.3 198.1L204.2 198.4L207.1 198.6L210.1 198.8L213 199L216 199.2L218.9 199.3L221.8 199.4L224.8 199.5L227.7 199.6L230.7 199.6L233.6 199.7L236.5 199.8L239.5 199.8L242.4 199.8L245.3 199.9L248.3 199.9L251.2 199.9L254.2 199.9L257.1 199.9L260 199.9L263 200L265.9 200L268.9 200L271.8 200L274.7 200L277.7 200L280.6 200L283.6 200L286.5 200L289.4 200L292.4 200L295.3 200L298.2 200L301.2 200L304.1 200L307.1 200L310 200"></path><path class="curve surprise" d="M22 25.3L24.9 28.8L27.9 32.4L30.8 35.9L33.8 39.4L36.7 42.9L39.6 46.4L42.6 50L45.5 53.5L48.4 57L51.4 60.4L54.3 63.9L57.3 67.4L60.2 70.9L63.1 74.3L66.1 77.8L69 81.2L72 84.7L74.9 88.1L77.8 91.5L80.8 94.9L83.7 98.2L86.7 101.6L89.6 104.9L92.5 108.2L95.5 111.5L98.4 114.7L101.3 117.9L104.3 121.1L107.2 124.3L110.2 127.4L113.1 130.5L116 133.5L119 136.5L121.9 139.4L124.9 142.3L127.8 145.1L130.7 147.9L133.7 150.6L136.6 153.2L139.6 155.8L142.5 158.3L145.4 160.7L148.4 163.1L151.3 165.3L154.2 167.5L157.2 169.6L160.1 171.6L163.1 173.5L166 175.3L168.9 177.1L171.9 178.7L174.8 180.3L177.8 181.7L180.7 183.1L183.6 184.4L186.6 185.6L189.5 186.8L192.4 187.9L195.4 188.8L198.3 189.8L201.3 190.6L204.2 191.4L207.1 192.2L210.1 192.8L213 193.5L216 194L218.9 194.6L221.8 195L224.8 195.5L227.7 195.9L230.7 196.3L233.6 196.6L236.5 196.9L239.5 197.2L242.4 197.4L245.3 197.7L248.3 197.9L251.2 198.1L254.2 198.3L257.1 198.4L260 198.6L263 198.7L265.9 198.8L268.9 198.9L271.8 199L274.7 199.1L277.7 199.2L280.6 199.3L283.6 199.4L286.5 199.4L289.4 199.5L292.4 199.5L295.3 199.6L298.2 199.6L301.2 199.6L304.1 199.7L307.1 199.7L310 199.7"></path><text x="79.3" y="113.8" class="surprise end">surprise</text><text x="66.7" y="189.3" class="squared mid">squared error</text><path class="past squared" d="M31.0 165.1h0M31.5 165.1h0M32.1 165.1h0M32.7 165.2h0M33.3 165.2h0M34.0 165.2h0M34.6 165.2h0M35.2 165.2h0M35.9 165.2h0M36.6 165.3h0M37.3 165.3h0M38.0 165.3h0M38.7 165.3h0M39.5 165.3h0M40.2 165.4h0M41.0 165.4h0M41.8 165.4h0M42.6 165.4h0M43.5 165.5h0M44.3 165.5h0M45.2 165.5h0M46.1 165.6h0M47.1 165.6h0M48.1 165.7h0M49.1 165.7h0M50.1 165.7h0M51.2 165.8h0M52.3 165.8h0M53.4 165.9h0M54.6 166.0h0M55.9 166.0h0M57.2 166.1h0M58.5 166.2h0M59.9 166.3h0M61.4 166.3h0M62.9 166.4h0M64.6 166.6h0M66.2 166.7h0M68.0 166.8h0M69.9 167.0h0M71.9 167.1h0M74.0 167.3h0M76.3 167.5h0M78.7 167.8h0M81.3 168.1h0M84.1 168.4h0M87.1 168.8h0M90.4 169.3h0M94.0 169.8h0M98.0 170.5h0M102.4 171.4h0M107.3 172.4h0M112.7 173.7h0M118.8 175.3h0M125.6 177.3h0M133.2 179.8h0M141.4 182.7h0M150.0 185.8h0M158.7 188.8h0M166.8 191.3h0"></path><circle cx="174" cy="193.4" r="7" class="ball squared"></circle><path class="past surprise" d="M31.0 36.1h0M60.1 70.7h0M88.7 103.8h0M116.1 133.5h0M140.9 157.0h0M161.5 172.5h0M177.3 181.5h0M189.2 186.7h0M198.4 189.8h0M205.7 191.8h0M211.8 193.2h0M216.9 194.2h0M221.3 195.0h0M225.2 195.5h0M228.6 196.0h0M231.8 196.4h0M234.6 196.7h0M237.2 197.0h0M239.6 197.2h0M241.8 197.4h0M243.9 197.6h0M245.8 197.7h0M247.6 197.9h0M249.4 198.0h0M251.0 198.1h0M252.5 198.2h0M254.0 198.3h0M255.4 198.3h0M256.7 198.4h0M258.0 198.5h0M259.3 198.5h0M260.4 198.6h0M261.6 198.6h0M262.7 198.7h0M263.7 198.7h0M264.7 198.8h0M265.7 198.8h0M266.7 198.9h0M267.6 198.9h0M268.5 198.9h0M269.4 199.0h0M270.2 199.0h0M271.0 199.0h0M271.8 199.0h0M272.6 199.1h0M273.4 199.1h0M274.1 199.1h0M274.9 199.1h0M275.6 199.2h0M276.3 199.2h0M276.9 199.2h0M277.6 199.2h0M278.2 199.2h0M278.9 199.2h0M279.5 199.3h0M280.1 199.3h0M280.7 199.3h0M281.3 199.3h0M281.8 199.3h0M282.4 199.3h0"></path><circle cx="282.9" cy="199.3" r="7" class="ball surprise"></circle></svg>
</div>
<div class="pushes"><span class="title"></span><span class="title">share</span><span class="title">penalty</span><span class="title">push on the score</span><span class="who surprise">Surprise</span><b>98%</b><b>0.02</b><span class="push"><b>0.02</b><span class="track"><i class="surprise" style="width: 1.83577%;"></i></span></span><span class="who squared">Squared error</span><b>57%</b><b>0.19</b><span class="push"><b>0.21</b><span class="track"><i class="squared" style="width: 21.199%;"></i></span></span></div>
<p class="told">In 60 nudges the surprise took the model from 1% to 98%, the squared error to 57%. They passed 50% after 6 and after 59 nudges.</p>
<figcaption>Two penalties for the same right answer. The push says how fast the penalty falls when the score goes up. With a learning rate of 1 it is also how far the next nudge moves the score. At 1% stands the forecaster who said 99% rain on a day that stayed dry, at 40% the one who said 60%.</figcaption>
</figure>

Does this matter when our little model trains? From a normal start, not much. PyTorch begins with small random weights. From 100 such starts, at a rate of 0.5, all six days were right for good after 47 steps on average with the surprise, and after 69 with the squared error.

It matters when a model is sure and wrong. We started ours with weights that made it at least 99% sure of the wrong answer on all six days, and on four of them far surer than in [](#fig-penalty). The surprise put all six right at nine of ten rates, at 0.5 after 285 steps. The squared error did it at none of them, not even in 10,000 steps. From a milder wrong start, 73% to 99% sure, it got there, but at 0.5 it took 1,304 steps and the surprise 104.

**Say it:** the penalty is how surprised the model is by the truth. Being unsure is a small mistake. Being sure and wrong is a big one.

## Yes or no in PyTorch

Now all of it together. In the five lines nothing has changed since the elevator. Only the loss is another one.

[](#video-yesno) runs these lines with real numbers. Look at the red bars. They show how far each day is from the truth, and they shrink while the curve bends.

<figure class="figure video" id="video-yesno" data-video="pytorch-from-zero-2/yesno">
<figcaption>The six days are made up, the training is real: every number is what the code gives. Round 1 is slow so that you can follow it, and the other 999 rounds run by.</figcaption>
</figure>

```python numbered
torch.manual_seed(0)
model = nn.Linear(1, 1)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.5)
for step in range(1000):
    scores = model(days)
    loss = loss_fn(scores, ready)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
with torch.inference_mode():
    shares = torch.sigmoid(model(days))
```

Lines 6 to 11 are the loop from the first post. Here are the others:

1. Fix the random start, so that you get the same numbers as we do. The number in it, here 0, is called the **seed**. Another seed gives another start.
2. The model. It has no squash, so what comes out is one score for each day.
3. The loss. BCE stands for binary cross-entropy. **Logits** is PyTorch’s word for raw scores. So the name says: give me the scores, I squash them myself.
4. The optimizer, the part that nudges, as in the first post.
5. `lr` is the learning rate.

<!-- -->

12. We only want answers now, so PyTorch needn’t keep track of slopes.
13. Squash the scores, because a person wants to read them.

```text printed
tensor([[0.000],
        [0.009],
        [0.193],
        [0.856],
        [0.993],
        [1.000]])
w 3.215  b -11.080  turns on day 3.45
```

The score is 0 where 3.215 × day = 11.08, so on day 3.45. A share over 50% counts as yes, so all six days are right. Now ask it about day three and a half, which it has never seen. It says 54%. The model has learned to say “about even”.

### Why the loss wants raw scores

Couldn’t we squash first, and take the logarithm ourselves? Say the model says yes with a score of 200, and the truth is no. The share is so close to 1 that the computer stores exactly 1. Then “no” gets 0, and the surprise is infinite. One step with that, and both weights are `nan`, “not a number”, for good. `BCEWithLogitsLoss` does the squash and the logarithm in one formula and gets the right answer, 200. (When a model is this wrong, the surprise is about as large as the score.)

It wants the right answers as decimals (`0.` and `1.`), in a table of the same shape as the scores, here `[6, 1]`. With any other shape it stops with an error.

<details class="numbers"><summary>Why this model never stops getting surer</summary><p>Our six days are too tidy: first all the days with a no, then all with a yes. So a larger weight always makes the answers a bit surer and the loss a bit smaller, and the weight never stops growing. After 1,000 steps it is 3.2 and day 3 gets 19%, after 10,000 steps it is 6.9 and day 3 gets 3%. After six avocados, nobody should be that sure.</p><p>Messier examples stop it. Add a second avocado that was ready on day 3, not on day 4, and again on days 5 and 6. Now no weight fits all twelve answers. It comes to rest at 1.9, and day 3 stays at 28%. Another way to stop it is <strong>weight decay</strong>, which pulls every weight a little towards 0 at each step.</p></details>

**Say it:** inside, the model keeps a raw score. It turns into a percentage only when a person wants to read it.

<h2 class="bare">First stop</h2>

You can now explain how a model says “maybe”, and why being sure and wrong is the worst it can do. Try these three out loud before you open them. Then stop here for today if you like.

<details class="qa"><summary>What is the difference between a score and a share?</summary><p>A score is what the weighted sum gives, and it can be any number. The squash turns it into a share between 0 and 1, which you can read as “how sure”. A score of 0 becomes 50%.</p></details>
<details class="qa"><summary>Two models are wrong about the same avocado. One gave the truth 40%, the other 1%. How do their penalties compare?</summary><p>0.92 against 4.61, so the second is five times as large. The closer the share for the truth gets to 0, the more the surprise grows, without end.</p></details>
<details class="qa"><summary>Why is there no squash inside the model when we train with <code>BCEWithLogitsLoss</code>?</summary><p>This loss does the squash itself, together with the logarithm. So even a score of 200 in the wrong direction gives a large number, and not infinity.</p></details>

<h2 class="bare part">Part 2: Wide and deep</h2>

One sum and one squash can turn from no to yes, once. What if the truth turns twice?

## The avocado gets too old

We leave the avocados on the counter for three days more. Day 7 no, day 8 no, day 9 no: they have gone brown inside. So now there are nine days:

> no, no, no, yes, yes, yes, no, no, no

We take the same model and train it on all nine. The optimizer is Adam this time, the one from the first post that finds a step size for each weight. (On these days the plain one jumps to and fro at our rate of 0.5, and doesn’t settle.) Guess what it says about day 5, the best day of all.

It says 33%. It says the same about day 1, and about every other day. Why?

As the days go by, the score can only go up or only go down, and the share goes with it. If it goes up, the last three days are wrong. If it goes down, the first three are. Either way the model is sure and wrong on three days, and being sure and wrong is what this loss punishes hardest. The penalty is smaller if it stays unsure on every day. So training settles on a flat line, the third picture in [](#fig-flat). Three of the nine days are ready, so it says one third, always.

<figure class="figure" id="fig-flat" data-draw="torch2/flat">
<figcaption>The nine days. A tick is a day the model gets right, with “yes” for a share over 50%. The first two curves are ours, the third is what training found.</figcaption>
</figure>

It still gets six of the nine right, and 67% sounds as if it had learned something. But it says no to everything, and six of the nine days happen to be a no. A sign in the kitchen that says “not ready” gets 67% too. So when you see a percentage, ask first what the simplest rival gets.

**Say it:** one sum with one squash can turn once, from no to yes or from yes to no. For “yes, but only in the middle” it isn’t enough.

## Two neurons make a bump

What do you do yourself with an avocado? You ask two questions. Is it soft? And has it gone brown? It is ready when it is soft and not yet brown.

Each question is a switch. A turns on at day 3.5, for “soft”. B turns on at day 6.5, for “brown”. And “soft but not brown” is A minus B:

| Day | A: is it soft? | B: is it brown? | A − B: is it ready? |
| --- | --- | --- | --- |
| 2 | 0 | 0 | 0, no |
| 5 | 1 | 0 | 1, yes |
| 8 | 1 | 1 | 0, no |

We already have such a switch. A weighted sum with a bend after it is called a **neuron**. Here is day 5, with weights that we chose:

1. **Neuron A** works out 2 × 5 − 7 = 3, and the squash makes 0.95 of it. Soft: yes.
2. **Neuron B** works out 2 × 5 − 13 = −3, and the squash makes 0.05 of it. Brown: no.
3. **The last sum** takes A minus B, 0.95 − 0.05 = 0.90. That is over a half, so it is ready. (We round A and B first and subtract then, here and in the figures.)

[](#fig-switches) shows day 5 on its way, and under it the result for all nine days.

<figure class="figure" id="fig-switches" data-draw="torch2/switches">
<figcaption>Day 5 on its way through two neurons and the last sum, and below it all nine days. We chose the weights 2, −7 and −13. The last sum takes A times 1 and B times −1, which is A minus B. The dashed line is a half.</figcaption>
</figure>

Now the other names. Neurons side by side, which all get the same input, are a **layer**. A layer between the input and the answer is a **hidden layer**, because nobody outside sees what it gives. The last sum counts as a layer too, the **output layer**, although no bend follows it here. So our network has two layers. A network with many neurons in a layer is **wide**, and one with many layers is **deep**. All of it together is a **neural network**.

Try it in [](#fig-bump). B starts far too late, so the bump never comes down. Move it. Then make the switches softer or more sudden, and see when the bump falls apart.

<figure class="figure" id="fig-bump" data-demo="torch2:bump">
<div class="room"></div>
<div class="sketch" role="img" aria-label="Three curves over nine days: neuron A, neuron B, and A minus B, which is the answer. Under them the nine avocados and whether the answer was right.">
<svg class="wide" width="678" height="350" viewBox="0 0 678 350"><text x="22" y="28" class="strong">A: is it soft?</text><text x="22" y="47">squash(2 × day − 7)</text><rect x="186" y="6" width="492" height="58" class="band"></rect><path class="rule" d="M240.7 6L240.7 64"></path><path class="rule" d="M295.3 6L295.3 64"></path><path class="rule" d="M350 6L350 64"></path><path class="rule" d="M404.7 6L404.7 64"></path><path class="rule" d="M459.3 6L459.3 64"></path><path class="rule" d="M514 6L514 64"></path><path class="rule" d="M568.7 6L568.7 64"></path><path class="rule" d="M623.3 6L623.3 64"></path><text x="178" y="68" class="end">0</text><path class="turn" d="M350 6L350 64"></path><path class="under model" d="M186 64L186.0 63.9L190.6 63.8L199.7 63.8L204.2 63.7L208.8 63.7L213.3 63.6L217.9 63.5L222.4 63.5L227.0 63.4L231.6 63.2L236.1 63.1L240.7 63.0L245.2 62.8L249.8 62.6L254.3 62.3L258.9 62.0L263.4 61.7L268.0 61.2L272.6 60.8L277.1 60.2L281.7 59.6L286.2 58.9L290.8 58.0L295.3 57.1L299.9 56.0L304.4 54.8L309.0 53.4L313.6 51.9L318.1 50.2L322.7 48.4L327.2 46.4L331.8 44.3L336.3 42.1L340.9 39.8L345.4 37.4L350.0 35.0L354.6 32.6L359.1 30.2L363.7 27.9L368.2 25.7L372.8 23.6L377.3 21.6L381.9 19.8L386.4 18.1L391.0 16.6L395.6 15.2L400.1 14.0L404.7 12.9L409.2 12.0L413.8 11.1L418.3 10.4L422.9 9.8L427.4 9.2L432.0 8.8L436.6 8.3L441.1 8.0L445.7 7.7L450.2 7.4L454.8 7.2L459.3 7.0L463.9 6.9L468.4 6.8L473.0 6.6L477.6 6.5L482.1 6.5L486.7 6.4L491.2 6.3L495.8 6.3L500.3 6.2L509.4 6.2L514.0 6.1L541.3 6.1L545.9 6.0L678.0 6.0L678 64Z"></path><path class="curve model" d="M186 63.9L190.6 63.8L199.7 63.8L204.2 63.7L208.8 63.7L213.3 63.6L217.9 63.5L222.4 63.5L227 63.4L231.6 63.2L236.1 63.1L240.7 63L245.2 62.8L249.8 62.6L254.3 62.3L258.9 62L263.4 61.7L268 61.2L272.6 60.8L277.1 60.2L281.7 59.6L286.2 58.9L290.8 58L295.3 57.1L299.9 56L304.4 54.8L309 53.4L313.6 51.9L318.1 50.2L322.7 48.4L327.2 46.4L331.8 44.3L336.3 42.1L340.9 39.8L345.4 37.4L350 35L354.6 32.6L359.1 30.2L363.7 27.9L368.2 25.7L372.8 23.6L377.3 21.6L381.9 19.8L386.4 18.1L391 16.6L395.6 15.2L400.1 14L404.7 12.9L409.2 12L413.8 11.1L418.3 10.4L422.9 9.8L427.4 9.2L432 8.8L436.6 8.3L441.1 8L445.7 7.7L450.2 7.4L454.8 7.2L459.3 7L463.9 6.9L468.4 6.8L473 6.6L477.6 6.5L482.1 6.5L486.7 6.4L491.2 6.3L495.8 6.3L500.3 6.2L509.4 6.2L514 6.1L541.3 6.1L545.9 6L678 6"></path><circle cx="213.3" cy="63.4" r="4" class="point "></circle><text x="213.3" y="80" class="mid value">0.01</text><circle cx="268" cy="61.1" r="4" class="point "></circle><text x="268" y="80" class="mid value">0.05</text><circle cx="322.7" cy="48.3" r="4" class="point "></circle><text x="322.7" y="80" class="mid value">0.27</text><circle cx="377.3" cy="21.7" r="4" class="point "></circle><text x="377.3" y="80" class="mid value">0.73</text><circle cx="432" cy="8.9" r="4" class="point "></circle><text x="432" y="80" class="mid value">0.95</text><circle cx="486.7" cy="6.6" r="4" class="point "></circle><text x="486.7" y="80" class="mid value">0.99</text><circle cx="541.3" cy="6" r="4" class="point "></circle><text x="541.3" y="80" class="mid value">1.00</text><circle cx="596" cy="6" r="4" class="point "></circle><text x="596" y="80" class="mid value">1.00</text><circle cx="650.7" cy="6" r="4" class="point "></circle><text x="650.7" y="80" class="mid value">1.00</text><text x="22" y="118" class="strong">B: is it brown?</text><text x="22" y="137">squash(2 × day − 13)</text><text x="0" y="119" class="sign">−</text><rect x="186" y="96" width="492" height="58" class="band"></rect><path class="rule" d="M240.7 96L240.7 154"></path><path class="rule" d="M295.3 96L295.3 154"></path><path class="rule" d="M350 96L350 154"></path><path class="rule" d="M404.7 96L404.7 154"></path><path class="rule" d="M459.3 96L459.3 154"></path><path class="rule" d="M514 96L514 154"></path><path class="rule" d="M568.7 96L568.7 154"></path><path class="rule" d="M623.3 96L623.3 154"></path><text x="178" y="158" class="end">0</text><path class="turn" d="M514 96L514 154"></path><path class="under model" d="M186 154L186.0 154.0L318.1 154.0L322.7 153.9L350.0 153.9L354.6 153.8L363.7 153.8L368.2 153.7L372.8 153.7L377.3 153.6L381.9 153.5L386.4 153.5L391.0 153.4L395.6 153.2L400.1 153.1L404.7 153.0L409.2 152.8L413.8 152.6L418.3 152.3L422.9 152.0L427.4 151.7L432.0 151.2L436.6 150.8L441.1 150.2L445.7 149.6L450.2 148.9L454.8 148.0L459.3 147.1L463.9 146.0L468.4 144.8L473.0 143.4L477.6 141.9L482.1 140.2L486.7 138.4L491.2 136.4L495.8 134.3L500.3 132.1L504.9 129.8L509.4 127.4L514.0 125.0L518.6 122.6L523.1 120.2L527.7 117.9L532.2 115.7L536.8 113.6L541.3 111.6L545.9 109.8L550.4 108.1L555.0 106.6L559.6 105.2L564.1 104.0L568.7 102.9L573.2 102.0L577.8 101.1L582.3 100.4L586.9 99.8L591.4 99.2L596.0 98.8L600.6 98.3L605.1 98.0L609.7 97.7L614.2 97.4L618.8 97.2L623.3 97.0L627.9 96.9L632.4 96.8L637.0 96.6L641.6 96.5L646.1 96.5L650.7 96.4L655.2 96.3L659.8 96.3L664.3 96.2L673.4 96.2L678.0 96.1L678 154Z"></path><path class="curve model" d="M186 154L318.1 154L322.7 153.9L350 153.9L354.6 153.8L363.7 153.8L368.2 153.7L372.8 153.7L377.3 153.6L381.9 153.5L386.4 153.5L391 153.4L395.6 153.2L400.1 153.1L404.7 153L409.2 152.8L413.8 152.6L418.3 152.3L422.9 152L427.4 151.7L432 151.2L436.6 150.8L441.1 150.2L445.7 149.6L450.2 148.9L454.8 148L459.3 147.1L463.9 146L468.4 144.8L473 143.4L477.6 141.9L482.1 140.2L486.7 138.4L491.2 136.4L495.8 134.3L500.3 132.1L504.9 129.8L509.4 127.4L514 125L518.6 122.6L523.1 120.2L527.7 117.9L532.2 115.7L536.8 113.6L541.3 111.6L545.9 109.8L550.4 108.1L555 106.6L559.6 105.2L564.1 104L568.7 102.9L573.2 102L577.8 101.1L582.3 100.4L586.9 99.8L591.4 99.2L596 98.8L600.6 98.3L605.1 98L609.7 97.7L614.2 97.4L618.8 97.2L623.3 97L627.9 96.9L632.4 96.8L637 96.6L641.6 96.5L646.1 96.5L650.7 96.4L655.2 96.3L659.8 96.3L664.3 96.2L673.4 96.2L678 96.1"></path><circle cx="213.3" cy="154" r="4" class="point "></circle><text x="213.3" y="170" class="mid value">0.00</text><circle cx="268" cy="154" r="4" class="point "></circle><text x="268" y="170" class="mid value">0.00</text><circle cx="322.7" cy="154" r="4" class="point "></circle><text x="322.7" y="170" class="mid value">0.00</text><circle cx="377.3" cy="153.4" r="4" class="point "></circle><text x="377.3" y="170" class="mid value">0.01</text><circle cx="432" cy="151.1" r="4" class="point "></circle><text x="432" y="170" class="mid value">0.05</text><circle cx="486.7" cy="138.3" r="4" class="point "></circle><text x="486.7" y="170" class="mid value">0.27</text><circle cx="541.3" cy="111.7" r="4" class="point "></circle><text x="541.3" y="170" class="mid value">0.73</text><circle cx="596" cy="98.9" r="4" class="point "></circle><text x="596" y="170" class="mid value">0.95</text><circle cx="650.7" cy="96.6" r="4" class="point "></circle><text x="650.7" y="170" class="mid value">0.99</text><text x="22" y="208" class="strong">A − B: is it ready?</text><text x="22" y="227">yes if it is over 0.5</text><text x="0" y="209" class="sign">=</text><rect x="186" y="186" width="492" height="58" class="band"></rect><path class="rule" d="M240.7 186L240.7 244"></path><path class="rule" d="M295.3 186L295.3 244"></path><path class="rule" d="M350 186L350 244"></path><path class="rule" d="M404.7 186L404.7 244"></path><path class="rule" d="M459.3 186L459.3 244"></path><path class="rule" d="M514 186L514 244"></path><path class="rule" d="M568.7 186L568.7 244"></path><path class="rule" d="M623.3 186L623.3 244"></path><path class="half" d="M186 215L678 215"></path><text x="178" y="248" class="end">0</text><path class="under answer" d="M186 244L186.0 243.9L190.6 243.8L199.7 243.8L204.2 243.7L208.8 243.7L213.3 243.6L217.9 243.5L222.4 243.5L227.0 243.4L231.6 243.3L236.1 243.1L240.7 243.0L245.2 242.8L249.8 242.6L254.3 242.3L258.9 242.0L263.4 241.7L268.0 241.3L272.6 240.8L277.1 240.2L281.7 239.6L286.2 238.9L290.8 238.1L295.3 237.1L299.9 236.0L304.4 234.8L309.0 233.5L313.6 231.9L318.1 230.3L322.7 228.5L327.2 226.5L331.8 224.4L336.3 222.2L340.9 219.9L345.4 217.5L350.0 215.1L354.6 212.8L359.1 210.4L363.7 208.1L368.2 206.0L372.8 203.9L377.3 202.0L381.9 200.2L386.4 198.6L391.0 197.2L395.6 196.0L400.1 194.9L404.7 194.0L409.2 193.2L413.8 192.6L418.3 192.1L422.9 191.8L427.4 191.6L432.0 191.5L436.6 191.6L441.1 191.8L445.7 192.1L450.2 192.6L454.8 193.2L459.3 194.0L463.9 194.9L468.4 196.0L473.0 197.2L477.6 198.6L482.1 200.2L486.7 202.0L491.2 203.9L495.8 206.0L500.3 208.1L504.9 210.4L509.4 212.8L514.0 215.1L518.6 217.5L523.1 219.9L527.7 222.2L532.2 224.4L536.8 226.5L541.3 228.5L545.9 230.3L550.4 231.9L555.0 233.5L559.6 234.8L564.1 236.0L568.7 237.1L573.2 238.1L577.8 238.9L582.3 239.6L586.9 240.2L591.4 240.8L596.0 241.3L600.6 241.7L605.1 242.0L609.7 242.3L614.2 242.6L618.8 242.8L623.3 243.0L627.9 243.1L632.4 243.3L637.0 243.4L641.6 243.5L646.1 243.5L650.7 243.6L655.2 243.7L659.8 243.7L664.3 243.8L673.4 243.8L678.0 243.9L678 244Z"></path><path class="curve answer" d="M186 243.9L190.6 243.8L199.7 243.8L204.2 243.7L208.8 243.7L213.3 243.6L217.9 243.5L222.4 243.5L227 243.4L231.6 243.3L236.1 243.1L240.7 243L245.2 242.8L249.8 242.6L254.3 242.3L258.9 242L263.4 241.7L268 241.3L272.6 240.8L277.1 240.2L281.7 239.6L286.2 238.9L290.8 238.1L295.3 237.1L299.9 236L304.4 234.8L309 233.5L313.6 231.9L318.1 230.3L322.7 228.5L327.2 226.5L331.8 224.4L336.3 222.2L340.9 219.9L345.4 217.5L350 215.1L354.6 212.8L359.1 210.4L363.7 208.1L368.2 206L372.8 203.9L377.3 202L381.9 200.2L386.4 198.6L391 197.2L395.6 196L400.1 194.9L404.7 194L409.2 193.2L413.8 192.6L418.3 192.1L422.9 191.8L427.4 191.6L432 191.5L436.6 191.6L441.1 191.8L445.7 192.1L450.2 192.6L454.8 193.2L459.3 194L463.9 194.9L468.4 196L473 197.2L477.6 198.6L482.1 200.2L486.7 202L491.2 203.9L495.8 206L500.3 208.1L504.9 210.4L509.4 212.8L514 215.1L518.6 217.5L523.1 219.9L527.7 222.2L532.2 224.4L536.8 226.5L541.3 228.5L545.9 230.3L550.4 231.9L555 233.5L559.6 234.8L564.1 236L568.7 237.1L573.2 238.1L577.8 238.9L582.3 239.6L586.9 240.2L591.4 240.8L596 241.3L600.6 241.7L605.1 242L609.7 242.3L614.2 242.6L618.8 242.8L623.3 243L627.9 243.1L632.4 243.3L637 243.4L641.6 243.5L646.1 243.5L650.7 243.6L655.2 243.7L659.8 243.7L664.3 243.8L673.4 243.8L678 243.9"></path><circle cx="213.3" cy="243.4" r="4" class="point right"></circle><text x="213.3" y="260" class="mid value strong">0.01</text><circle cx="268" cy="241.1" r="4" class="point right"></circle><text x="268" y="260" class="mid value strong">0.05</text><circle cx="322.7" cy="228.3" r="4" class="point right"></circle><text x="322.7" y="260" class="mid value strong">0.27</text><circle cx="377.3" cy="202.2" r="4" class="point right"></circle><text x="377.3" y="260" class="mid value strong">0.72</text><circle cx="432" cy="191.8" r="4" class="point right"></circle><text x="432" y="260" class="mid value strong">0.90</text><circle cx="486.7" cy="202.2" r="4" class="point right"></circle><text x="486.7" y="260" class="mid value strong">0.72</text><circle cx="541.3" cy="228.3" r="4" class="point right"></circle><text x="541.3" y="260" class="mid value strong">0.27</text><circle cx="596" cy="241.1" r="4" class="point right"></circle><text x="596" y="260" class="mid value strong">0.05</text><circle cx="650.7" cy="243.4" r="4" class="point right"></circle><text x="650.7" y="260" class="mid value strong">0.01</text><text x="22" y="291" class="strong">What it really was</text><text x="22" y="310">green means ready</text><g transform="translate(213.3 293)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="213.3" y="324" class="mid">day 1</text><path class="mark right" d="M208.3 341L211.8 345L219.3 336"></path><g transform="translate(268.0 293)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="268" y="324" class="mid">day 2</text><path class="mark right" d="M263 341L266.5 345L274 336"></path><g transform="translate(322.7 293)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="322.7" y="324" class="mid">day 3</text><path class="mark right" d="M317.7 341L321.2 345L328.7 336"></path><g transform="translate(377.3 293)"><path class="avocado ripe" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="377.3" y="324" class="mid">day 4</text><path class="mark right" d="M372.3 341L375.8 345L383.3 336"></path><g transform="translate(432.0 293)"><path class="avocado ripe" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="432" y="324" class="mid">day 5</text><path class="mark right" d="M427 341L430.5 345L438 336"></path><g transform="translate(486.7 293)"><path class="avocado ripe" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="486.7" y="324" class="mid">day 6</text><path class="mark right" d="M481.7 341L485.2 345L492.7 336"></path><g transform="translate(541.3 293)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="541.3" y="324" class="mid">day 7</text><path class="mark right" d="M536.3 341L539.8 345L547.3 336"></path><g transform="translate(596.0 293)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="596" y="324" class="mid">day 8</text><path class="mark right" d="M591 341L594.5 345L602 336"></path><g transform="translate(650.7 293)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="650.7" y="324" class="mid">day 9</text><path class="mark right" d="M645.7 341L649.2 345L656.7 336"></path><text x="22" y="345" class="strong">Is the answer right?</text></svg>
<svg class="narrow" width="316" height="383" viewBox="0 0 316 383"><text x="0" y="15" class="strong">A: is it soft?</text><text x="316" y="15" class="end">squash(2 × day − 7)</text><rect x="0" y="24" width="316" height="46" class="band"></rect><path class="rule" d="M35.1 24L35.1 70"></path><path class="rule" d="M70.2 24L70.2 70"></path><path class="rule" d="M105.3 24L105.3 70"></path><path class="rule" d="M140.4 24L140.4 70"></path><path class="rule" d="M175.6 24L175.6 70"></path><path class="rule" d="M210.7 24L210.7 70"></path><path class="rule" d="M245.8 24L245.8 70"></path><path class="rule" d="M280.9 24L280.9 70"></path><text x="3" y="66">0</text><path class="turn" d="M105.3 24L105.3 70"></path><path class="under model" d="M0 70L0.0 69.9L2.9 69.9L5.9 69.8L11.7 69.8L14.6 69.7L17.6 69.7L20.5 69.6L23.4 69.6L26.3 69.5L29.3 69.4L32.2 69.3L35.1 69.2L38.0 69.0L41.0 68.9L43.9 68.7L46.8 68.4L49.7 68.1L52.7 67.8L55.6 67.4L58.5 67.0L61.4 66.5L64.4 65.9L67.3 65.3L70.2 64.5L73.1 63.7L76.1 62.7L79.0 61.6L81.9 60.4L84.9 59.1L87.8 57.6L90.7 56.1L93.6 54.4L96.6 52.6L99.5 50.8L102.4 48.9L105.3 47.0L108.3 45.1L111.2 43.2L114.1 41.4L117.0 39.6L120.0 37.9L122.9 36.4L125.8 34.9L128.7 33.6L131.7 32.4L134.6 31.3L137.5 30.3L140.4 29.5L143.4 28.7L146.3 28.1L149.2 27.5L152.1 27.0L155.1 26.6L158.0 26.2L160.9 25.9L163.9 25.6L166.8 25.3L169.7 25.1L172.6 25.0L175.6 24.8L178.5 24.7L181.4 24.6L184.3 24.5L187.3 24.4L190.2 24.4L193.1 24.3L196.0 24.3L199.0 24.2L204.8 24.2L207.7 24.1L222.4 24.1L225.3 24.0L316.0 24.0L316 70Z"></path><path class="curve model" d="M0 69.9L2.9 69.9L5.9 69.8L11.7 69.8L14.6 69.7L17.6 69.7L20.5 69.6L23.4 69.6L26.3 69.5L29.3 69.4L32.2 69.3L35.1 69.2L38 69L41 68.9L43.9 68.7L46.8 68.4L49.7 68.1L52.7 67.8L55.6 67.4L58.5 67L61.4 66.5L64.4 65.9L67.3 65.3L70.2 64.5L73.1 63.7L76.1 62.7L79 61.6L81.9 60.4L84.9 59.1L87.8 57.6L90.7 56.1L93.6 54.4L96.6 52.6L99.5 50.8L102.4 48.9L105.3 47L108.3 45.1L111.2 43.2L114.1 41.4L117 39.6L120 37.9L122.9 36.4L125.8 34.9L128.7 33.6L131.7 32.4L134.6 31.3L137.5 30.3L140.4 29.5L143.4 28.7L146.3 28.1L149.2 27.5L152.1 27L155.1 26.6L158 26.2L160.9 25.9L163.9 25.6L166.8 25.3L169.7 25.1L172.6 25L175.6 24.8L178.5 24.7L181.4 24.6L184.3 24.5L187.3 24.4L190.2 24.4L193.1 24.3L196 24.3L199 24.2L204.8 24.2L207.7 24.1L222.4 24.1L225.3 24L316 24"></path><circle cx="17.6" cy="69.5" r="4" class="point "></circle><text x="17.6" y="86" class="mid value">0.01</text><circle cx="52.7" cy="67.7" r="4" class="point "></circle><text x="52.7" y="86" class="mid value">0.05</text><circle cx="87.8" cy="57.6" r="4" class="point "></circle><text x="87.8" y="86" class="mid value">0.27</text><circle cx="122.9" cy="36.4" r="4" class="point "></circle><text x="122.9" y="86" class="mid value">0.73</text><circle cx="158" cy="26.3" r="4" class="point "></circle><text x="158" y="86" class="mid value">0.95</text><circle cx="193.1" cy="24.5" r="4" class="point "></circle><text x="193.1" y="86" class="mid value">0.99</text><circle cx="228.2" cy="24" r="4" class="point "></circle><text x="228.2" y="86" class="mid value">1.00</text><circle cx="263.3" cy="24" r="4" class="point "></circle><text x="263.3" y="86" class="mid value">1.00</text><circle cx="298.4" cy="24" r="4" class="point "></circle><text x="298.4" y="86" class="mid value">1.00</text><text x="0" y="110" class="strong">B: is it brown?</text><text x="316" y="110" class="end">squash(2 × day − 13)</text><rect x="0" y="119" width="316" height="46" class="band"></rect><path class="rule" d="M35.1 119L35.1 165"></path><path class="rule" d="M70.2 119L70.2 165"></path><path class="rule" d="M105.3 119L105.3 165"></path><path class="rule" d="M140.4 119L140.4 165"></path><path class="rule" d="M175.6 119L175.6 165"></path><path class="rule" d="M210.7 119L210.7 165"></path><path class="rule" d="M245.8 119L245.8 165"></path><path class="rule" d="M280.9 119L280.9 165"></path><text x="3" y="161">0</text><path class="turn" d="M210.7 119L210.7 165"></path><path class="under model" d="M0 165L0.0 165.0L90.7 165.0L93.6 164.9L108.3 164.9L111.2 164.8L117.0 164.8L120.0 164.7L122.9 164.7L125.8 164.6L128.7 164.6L131.7 164.5L134.6 164.4L137.5 164.3L140.4 164.2L143.4 164.0L146.3 163.9L149.2 163.7L152.1 163.4L155.1 163.1L158.0 162.8L160.9 162.4L163.9 162.0L166.8 161.5L169.7 160.9L172.6 160.3L175.6 159.5L178.5 158.7L181.4 157.7L184.3 156.6L187.3 155.4L190.2 154.1L193.1 152.6L196.0 151.1L199.0 149.4L201.9 147.6L204.8 145.8L207.7 143.9L210.7 142.0L213.6 140.1L216.5 138.2L219.4 136.4L222.4 134.6L225.3 132.9L228.2 131.4L231.1 129.9L234.1 128.6L237.0 127.4L239.9 126.3L242.9 125.3L245.8 124.5L248.7 123.7L251.6 123.1L254.6 122.5L257.5 122.0L260.4 121.6L263.3 121.2L266.3 120.9L269.2 120.6L272.1 120.3L275.0 120.1L278.0 120.0L280.9 119.8L283.8 119.7L286.7 119.6L289.7 119.5L292.6 119.4L295.5 119.4L298.4 119.3L301.4 119.3L304.3 119.2L310.1 119.2L313.1 119.1L316.0 119.1L316 165Z"></path><path class="curve model" d="M0 165L90.7 165L93.6 164.9L108.3 164.9L111.2 164.8L117 164.8L120 164.7L122.9 164.7L125.8 164.6L128.7 164.6L131.7 164.5L134.6 164.4L137.5 164.3L140.4 164.2L143.4 164L146.3 163.9L149.2 163.7L152.1 163.4L155.1 163.1L158 162.8L160.9 162.4L163.9 162L166.8 161.5L169.7 160.9L172.6 160.3L175.6 159.5L178.5 158.7L181.4 157.7L184.3 156.6L187.3 155.4L190.2 154.1L193.1 152.6L196 151.1L199 149.4L201.9 147.6L204.8 145.8L207.7 143.9L210.7 142L213.6 140.1L216.5 138.2L219.4 136.4L222.4 134.6L225.3 132.9L228.2 131.4L231.1 129.9L234.1 128.6L237 127.4L239.9 126.3L242.9 125.3L245.8 124.5L248.7 123.7L251.6 123.1L254.6 122.5L257.5 122L260.4 121.6L263.3 121.2L266.3 120.9L269.2 120.6L272.1 120.3L275 120.1L278 120L280.9 119.8L283.8 119.7L286.7 119.6L289.7 119.5L292.6 119.4L295.5 119.4L298.4 119.3L301.4 119.3L304.3 119.2L310.1 119.2L313.1 119.1L316 119.1"></path><circle cx="17.6" cy="165" r="4" class="point "></circle><text x="17.6" y="181" class="mid value">0.00</text><circle cx="52.7" cy="165" r="4" class="point "></circle><text x="52.7" y="181" class="mid value">0.00</text><circle cx="87.8" cy="165" r="4" class="point "></circle><text x="87.8" y="181" class="mid value">0.00</text><circle cx="122.9" cy="164.5" r="4" class="point "></circle><text x="122.9" y="181" class="mid value">0.01</text><circle cx="158" cy="162.7" r="4" class="point "></circle><text x="158" y="181" class="mid value">0.05</text><circle cx="193.1" cy="152.6" r="4" class="point "></circle><text x="193.1" y="181" class="mid value">0.27</text><circle cx="228.2" cy="131.4" r="4" class="point "></circle><text x="228.2" y="181" class="mid value">0.73</text><circle cx="263.3" cy="121.3" r="4" class="point "></circle><text x="263.3" y="181" class="mid value">0.95</text><circle cx="298.4" cy="119.5" r="4" class="point "></circle><text x="298.4" y="181" class="mid value">0.99</text><text x="0" y="205" class="strong">A − B: is it ready?</text><text x="316" y="205" class="end">yes if it is over 0.5</text><rect x="0" y="214" width="316" height="46" class="band"></rect><path class="rule" d="M35.1 214L35.1 260"></path><path class="rule" d="M70.2 214L70.2 260"></path><path class="rule" d="M105.3 214L105.3 260"></path><path class="rule" d="M140.4 214L140.4 260"></path><path class="rule" d="M175.6 214L175.6 260"></path><path class="rule" d="M210.7 214L210.7 260"></path><path class="rule" d="M245.8 214L245.8 260"></path><path class="rule" d="M280.9 214L280.9 260"></path><path class="half" d="M0 237L316 237"></path><text x="3" y="256">0</text><path class="under answer" d="M0 260L0.0 259.9L2.9 259.9L5.9 259.8L11.7 259.8L14.6 259.7L17.6 259.7L20.5 259.6L23.4 259.6L26.3 259.5L29.3 259.4L32.2 259.3L35.1 259.2L38.0 259.0L41.0 258.9L43.9 258.7L46.8 258.4L49.7 258.1L52.7 257.8L55.6 257.5L58.5 257.0L61.4 256.5L64.4 255.9L67.3 255.3L70.2 254.5L73.1 253.7L76.1 252.7L79.0 251.6L81.9 250.4L84.9 249.1L87.8 247.7L90.7 246.1L93.6 244.5L96.6 242.7L99.5 240.9L102.4 239.0L105.3 237.1L108.3 235.2L111.2 233.4L114.1 231.6L117.0 229.8L120.0 228.2L122.9 226.7L125.8 225.3L128.7 224.0L131.7 222.9L134.6 221.9L137.5 221.0L140.4 220.3L143.4 219.7L146.3 219.2L149.2 218.8L152.1 218.6L155.1 218.4L160.9 218.4L163.9 218.6L166.8 218.8L169.7 219.2L172.6 219.7L175.6 220.3L178.5 221.0L181.4 221.9L184.3 222.9L187.3 224.0L190.2 225.3L193.1 226.7L196.0 228.2L199.0 229.8L201.9 231.6L204.8 233.4L207.7 235.2L210.7 237.1L213.6 239.0L216.5 240.9L219.4 242.7L222.4 244.5L225.3 246.1L228.2 247.7L231.1 249.1L234.1 250.4L237.0 251.6L239.9 252.7L242.9 253.7L245.8 254.5L248.7 255.3L251.6 255.9L254.6 256.5L257.5 257.0L260.4 257.5L263.3 257.8L266.3 258.1L269.2 258.4L272.1 258.7L275.0 258.9L278.0 259.0L280.9 259.2L283.8 259.3L286.7 259.4L289.7 259.5L292.6 259.6L295.5 259.6L298.4 259.7L301.4 259.7L304.3 259.8L310.1 259.8L313.1 259.9L316.0 259.9L316 260Z"></path><path class="curve answer" d="M0 259.9L2.9 259.9L5.9 259.8L11.7 259.8L14.6 259.7L17.6 259.7L20.5 259.6L23.4 259.6L26.3 259.5L29.3 259.4L32.2 259.3L35.1 259.2L38 259L41 258.9L43.9 258.7L46.8 258.4L49.7 258.1L52.7 257.8L55.6 257.5L58.5 257L61.4 256.5L64.4 255.9L67.3 255.3L70.2 254.5L73.1 253.7L76.1 252.7L79 251.6L81.9 250.4L84.9 249.1L87.8 247.7L90.7 246.1L93.6 244.5L96.6 242.7L99.5 240.9L102.4 239L105.3 237.1L108.3 235.2L111.2 233.4L114.1 231.6L117 229.8L120 228.2L122.9 226.7L125.8 225.3L128.7 224L131.7 222.9L134.6 221.9L137.5 221L140.4 220.3L143.4 219.7L146.3 219.2L149.2 218.8L152.1 218.6L155.1 218.4L160.9 218.4L163.9 218.6L166.8 218.8L169.7 219.2L172.6 219.7L175.6 220.3L178.5 221L181.4 221.9L184.3 222.9L187.3 224L190.2 225.3L193.1 226.7L196 228.2L199 229.8L201.9 231.6L204.8 233.4L207.7 235.2L210.7 237.1L213.6 239L216.5 240.9L219.4 242.7L222.4 244.5L225.3 246.1L228.2 247.7L231.1 249.1L234.1 250.4L237 251.6L239.9 252.7L242.9 253.7L245.8 254.5L248.7 255.3L251.6 255.9L254.6 256.5L257.5 257L260.4 257.5L263.3 257.8L266.3 258.1L269.2 258.4L272.1 258.7L275 258.9L278 259L280.9 259.2L283.8 259.3L286.7 259.4L289.7 259.5L292.6 259.6L295.5 259.6L298.4 259.7L301.4 259.7L304.3 259.8L310.1 259.8L313.1 259.9L316 259.9"></path><circle cx="17.6" cy="259.5" r="4" class="point right"></circle><text x="17.6" y="276" class="mid value strong">0.01</text><circle cx="52.7" cy="257.7" r="4" class="point right"></circle><text x="52.7" y="276" class="mid value strong">0.05</text><circle cx="87.8" cy="247.6" r="4" class="point right"></circle><text x="87.8" y="276" class="mid value strong">0.27</text><circle cx="122.9" cy="226.9" r="4" class="point right"></circle><text x="122.9" y="276" class="mid value strong">0.72</text><circle cx="158" cy="218.6" r="4" class="point right"></circle><text x="158" y="276" class="mid value strong">0.90</text><circle cx="193.1" cy="226.9" r="4" class="point right"></circle><text x="193.1" y="276" class="mid value strong">0.72</text><circle cx="228.2" cy="247.6" r="4" class="point right"></circle><text x="228.2" y="276" class="mid value strong">0.27</text><circle cx="263.3" cy="257.7" r="4" class="point right"></circle><text x="263.3" y="276" class="mid value strong">0.05</text><circle cx="298.4" cy="259.5" r="4" class="point right"></circle><text x="298.4" y="276" class="mid value strong">0.01</text><text x="0" y="300" class="strong">What it really was. Green means ready.</text><g transform="translate(17.6 326)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="17.6" y="357" class="mid">1</text><path class="mark right" d="M12.6 374L16.1 378L23.6 369"></path><g transform="translate(52.7 326)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="52.7" y="357" class="mid">2</text><path class="mark right" d="M47.7 374L51.2 378L58.7 369"></path><g transform="translate(87.8 326)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="87.8" y="357" class="mid">3</text><path class="mark right" d="M82.8 374L86.3 378L93.8 369"></path><g transform="translate(122.9 326)"><path class="avocado ripe" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="122.9" y="357" class="mid">4</text><path class="mark right" d="M117.9 374L121.4 378L128.9 369"></path><g transform="translate(158.0 326)"><path class="avocado ripe" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="158" y="357" class="mid">5</text><path class="mark right" d="M153 374L156.5 378L164 369"></path><g transform="translate(193.1 326)"><path class="avocado ripe" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="193.1" y="357" class="mid">6</text><path class="mark right" d="M188.1 374L191.6 378L199.1 369"></path><g transform="translate(228.2 326)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="228.2" y="357" class="mid">7</text><path class="mark right" d="M223.2 374L226.7 378L234.2 369"></path><g transform="translate(263.3 326)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="263.3" y="357" class="mid">8</text><path class="mark right" d="M258.3 374L261.8 378L269.3 369"></path><g transform="translate(298.4 326)"><path class="avocado" d="M0-13C5-13 5.5-6 8 0C11 7 7 13 0 13C-7 13-11 7-8 0C-5.5-6-5-13 0-13Z"></path><circle cy="4.5" r="3.8" class="pit"></circle></g><text x="298.4" y="357" class="mid">9</text><path class="mark right" d="M293.4 374L296.9 378L304.4 369"></path></svg>
</div>
<p class="sentence all">9 of 9 days right</p>
<p class="told">A says it is soft, B says it isn’t brown yet. On day 5, A is 0.95 and B is 0.05, so the answer is 0.90. That is a bump: up, then down again.</p>
<figcaption>Two neurons and one subtraction, on our nine made-up days. Each neuron passes one half on its dashed day. A and B are rounded to two decimals first, so you can check every column yourself.</figcaption>
</figure>

Here is the same in PyTorch, with eight neurons and not two. We will need the five lines often from here on, so we put them into a tool of our own. A second one counts the right answers.

```python
def train(model, loss_fn, x, y, lr, steps):
    optimizer = torch.optim.Adam(model.parameters(), lr)
    for step in range(steps):
        scores = model(x)
        loss = loss_fn(scores, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def count_right(model, x, y):
    says_yes = model(x) > 0     # above 0: a share over 50%
    is_yes = y == 1
    return (says_yes == is_yes).sum().item()
```

The optimizer is Adam again. (The single neuron on the nine days was trained with this same tool, so from there to here only the model changes.) `x` is what goes in, and `y` holds the right answers. (`==` asks whether two things are the same.)

Now the network. First the nine days, with a row for each:

```python
days = torch.arange(1., 10.).reshape(9, 1)
ready = torch.tensor(
    [0., 0., 0., 1., 1., 1., 0., 0., 0.])
ready = ready.reshape(9, 1)
```

`arange(1., 10.)` counts from 1 to 9, and `reshape(9, 1)` turns a list into a table with one column.

[](#video-bump) first lets one neuron try, then our two switches, and then it trains the eight. Look at the eight curves during the training: they slide along the days until they fit.

<figure class="figure video" id="video-bump" data-video="pytorch-from-zero-2/bump">
<figcaption>We set the switches A and B by hand. The eight neurons after them are the real training of this code, step by step. The stronger a curve is drawn, the more it counts in the last sum.</figcaption>
</figure>

```python numbered
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(1, 8),
    nn.Sigmoid(),
    nn.Linear(8, 1),
)
train(model, loss_fn, days, ready,
      lr=0.05, steps=1000)
with torch.inference_mode():
    shares = torch.sigmoid(model(days))
print(shares.reshape(3, 3))
```

New are lines 2 to 5 and line 11:

2. `nn.Sequential` puts parts in a row. What comes out of one goes into the next.
3. Eight sums side by side. The day goes in, and eight numbers come out. Each sum has a weight and a bias of its own.
4. Squash each of the eight. Sums and squash together are the hidden layer.
5. The output layer, the last sum: eight numbers go in, and one score comes out.

<!-- -->

11. Print the nine shares in three rows, days 1 to 3 in the first one.

```text printed
tensor([[0.000, 0.000, 0.001],
        [0.999, 1.000, 0.993],
        [0.007, 0.000, 0.000]])
9 of 9 right
[9, 1] [9, 8] [9, 1]
```

Nine of nine. The last row shows the shapes on the way: nine days with one number each, then with eight numbers each, then with one again.

We looked at the day on which each of the eight neurons turns. Three of them turn at about day 3.3, and two at day 6.5. Those are our two switches, and training found them by itself. So this is what a hidden layer is for: it finds the questions in between. “Soft” and “brown” are our words. The network has no names for them.

<details class="numbers"><summary>Why the last sum isn’t A − B here</summary><p>A yes is now a score over 0, and on day 8, A − B is 0.05, which is over 0 too. So the last sum has to pull it down. Take 10 × A − 10 × B − 5. Day 8 gets 10 − 9.5 − 5 = −4.5, a clear no. Day 5 gets 9.5 − 0.5 − 5 = 4, and that is 98%. Training finds such numbers by itself.</p><p>The three neurons at day 3.3 turn off where our A turns on. The last sum puts a minus in front of them, and that comes to the same. The other three of the eight turn before the first day, and the last sum hardly listens to them.</p></details>

### Why eight, if two are enough?

On paper two are enough. But training starts with random weights, and two neurons have to find both edges from wherever they happen to stand. We tried 200 random starts for each size, with the same training. Two neurons got all nine days right 63 times, four neurons 149 times, and eight 195 times. The likely reason: with more switches there is a better chance that some of them begin near a useful place.

**Say it:** a neuron is a soft switch that turns once. Put two together, and they can turn on and off again. That is a bump.

## Without a bend, layers are wasted

The squash between the two layers looks like a detail. Could we leave it out, and stack only sums?

1. The first layer is 2x + 1, where x is whatever goes in. A 1 goes in, and 3 comes out.
2. The second layer is 3x + 4. The 3 goes in, and 13 comes out.
3. Now one single layer, 6x + 7. The 1 goes in, and 13 comes out.

Is that luck? Try 2. The two layers make 5 and then 19, and 6 × 2 + 7 is 19 too. It has to be so, because 3 × (2x + 1) + 4 is the same as 6x + 7. [](#fig-collapse) shows it, and what a bend in between changes. A hundred layers without a bend can do no more than one.

<figure class="figure" id="fig-collapse" data-draw="torch2/collapse">
<figcaption>The numbers 0, 1 and 2 go in at the left (on a phone at the top). Each small chart has its own scale, so look only at the shape: two straight lines and a curve.</figcaption>
</figure>

We tried it on our nine days. Three layers without a bend, with eight neurons in the first two, give every avocado 33% again.

The usual name for the bend is **activation function**. Its job is to keep two layers from melting into one.

**Say it:** a sum of sums is only another sum. The bend between two layers is what makes the second one worth having.

## Which bend?

So far our bend was the sigmoid. In deep networks it has a weakness, and it shows on the way back.

There the blame travels from the loss to the first layer, and every step on the way multiplies it by a slope of its own. How steep is the squash? Move a score from 0 to 0.1, and the share goes from 0.500 to 0.525. That is a quarter as far. Move it from 4 to 4.1, and the share goes from 0.982 to 0.984, only about 2% as far. The squash is steepest at 0, so its slope is never more than 0.25. (As a rule, the slope is share × (1 − share).)

Now take ten layers, nine hidden ones and the output layer, with a bend after each hidden one. Multiply nine of these slopes, 0.25 × 0.25 × 0.25 and so on, and 0.000004 is left. That is 4 parts in a million, and it is all that the sigmoids let through, even in the best case. The first layers hardly hear that anything was wrong, so they hardly learn. This is the **vanishing gradient**. (Gradient is the usual name for the slope.)

The repair is another bend: **keep what is above 0, and turn everything else into 0**. It is called **ReLU**, short for rectified linear unit. −2 becomes 0, and 3 stays 3. Above 0 its slope is 1, so the blame goes through whole. Below 0 nothing goes through.

[](#fig-depth) compares the two in a network with ten layers. Start at the right, at layer 10, and follow the lines to the left, the way the blame goes.

<figure class="figure" id="fig-depth" data-draw="torch2/depth">
<figcaption>Average size of the blame at the weights of each layer, before any training: nine avocado days, 32 neurons in each layer, ten random starts. The dashed line is ReLU with <a href="https://arxiv.org/abs/1502.01852">starting weights</a> that were made for it. Each line on the scale is a thousand times less than the one above it.</figcaption>
</figure>

With the sigmoid, layer 1 gets 1 part in 130 million of what layer 10 gets. (That is far less than 4 in a million, because on its way the blame is multiplied by the weights too, and at the start they are small.) With ReLU it is 1 in 340. That line falls as well, because of the same small weights, and because some neurons stand at 0.

It matters. We let ten such layers learn to read the handwritten digits of Part 4. After the same short training they read 21% of new digits right with the sigmoid, and about 90% with ReLU. (With one hidden layer in place of nine, the sigmoid got 93%. So it isn’t a bad bend. It is many of them in a row that hurt.)

[](#table-bends) has the bends that you will meet. In code each one is a single line, `nn.ReLU()` in place of `nn.Sigmoid()`.

| Bend | What it makes of −2, 0 and 2 | Where you will meet it |
| --- | --- | --- |
| **Sigmoid** | 0.12, 0.5 and 0.88 | At the end of a yes-or-no model, and wherever a part of a model has to decide “how much”, from 0 to 1 |
| **Tanh** | −0.96, 0 and 0.96 | Inside an RNN, a network that reads one letter after another. The third post builds one |
| **ReLU** | 0, 0 and 2 | In networks for pictures, and as the first thing to try |
| **GELU** | −0.05, 0 and 1.95 | In GPT-2. It is a ReLU with a rounded corner |
| **SiLU** | −0.24, 0 and 1.76 | In newer chat models, such as Llama. Its corner is rounded too |

*Table: Five bends. {#table-bends .stack}*

**Say it:** the first layers learn from what went wrong at the end. A sigmoid passes on a quarter of that message at most. ReLU passes on all of it, or nothing.

**A good place to rest.** You have both ideas of this part now, layers and the bend between them. What follows puts them to work on real birds, and it will still be here tomorrow.

## Many inputs: the matrix

An avocado had one number, its day. Each of the 333 penguins from the first post has four: how long its bill is, how deep the bill is, how long a flipper is, and how heavy the bird is. Is it a male or a female?

One neuron can take four numbers. It needs a weight for each of them, and one bias. Take a bird with a bill 38.2 mm long and 20.0 mm deep, a flipper of 190 mm and a body of 3,900 g.

We standardise each number as in the first post: take away the average, then divide by the spread, which says how far a typical bird is from that average. The average bill is 43.8 mm long and the spread is 5.5 mm, so this one becomes (38.2 − 43.8) ÷ 5.5 = −1.0. The other three become 1.5, −0.7 and −0.3. So the bill is shorter than average, but much deeper. We chose the weights 1, 3, −1 and 4, and the bias 0.1.

1. **Multiply in pairs:** −1.0 × 1 = −1.0, then 1.5 × 3 = 4.5, then −0.7 × −1 = 0.7, then −0.3 × 4 = −1.2.
2. **Add up, with the bias:** −1.0 + 4.5 + 0.7 − 1.2 + 0.1 = 3.1.
3. **Decide:** 3.1 is over 0, so it says male, and it is 96% sure. He is a male.

Now for all 333 at once. The birds stand in a table with one row for each bird and four columns. Its shape is 333 × 4, rows first. The weights stand in one column, 4 × 1. Every row meets that column: multiply in pairs, add up, write one number down. (The bias is added at the end.) Out come 333 scores, a table of 333 × 1.

This is **matrix multiplication**. A **matrix** is a table of numbers, and in code the sign for it is `@`. **The inner numbers must match, and the outer ones remain:** 333 × **4** and **4** × 1 make 333 × 1. The inner ones match because every number of a bird needs a weight of its own.

In [](#fig-matrix) our bird is number 4. Under the table, bird 1 is worked out in the same way.

<figure class="figure" id="fig-matrix" data-draw="torch2/matrix">
<figcaption>Four real birds. Each number says how far a bird is from the average, and 0 is average. We chose the weights and the bias ourselves, and they are the same for every bird.</figcaption>
</figure>

First the birds have to get out of their file and into tensors.

```python
birds = pd.read_csv(HOME + "penguins.csv")
birds = birds.sample(frac=1, random_state=0)  # mix the rows
columns = ["bill_length_mm", "bill_depth_mm",
           "flipper_length_mm", "body_mass_g"]
measures = birds[columns].to_numpy()
male = (birds[["sex"]] == "male").to_numpy()
x = torch.tensor(measures, dtype=torch.float32)
y = torch.tensor(male, dtype=torch.float32)

mean, spread = x[:267].mean(0), x[:267].std(0)
x = (x - mean) / spread
x_train, x_test = x.split([267, 66])
y_train, y_test = y.split([267, 66])
```

- `pd` is pandas, ready-made code for tables, and `HOME` is the address of our data. The notebook has both.
- `== "male"` makes a true or false of each row. As a decimal number that becomes 1 or 0.
- `mean(0)` is the average of each column. Averages and spreads come from the 267 birds that the model learns from.
- The other 66 are the **test birds**, the same ones that we hid in the first post. The model never sees them while it learns.

Here is our bird as it goes into the model, then the shapes.

```text printed
tensor([-1.019,  1.467, -0.749, -0.346])
tensor([1.])
[267, 4] [267, 1]
[66, 4] [66, 1]
```

[](#video-matrix) does the multiplication, first for four birds and then for all 333. Look at the first bird: its row stands up beside the weights, and one number comes out.

<figure class="figure video" id="video-matrix" data-video="pytorch-from-zero-2/matrix">
<figcaption>Four real penguins, then all 333. The striped tables show every bird as one thin row, and darker means larger. We chose the four weights and the bias ourselves. The 16 columns at the end are a random start, not a trained layer.</figcaption>
</figure>

```python
w = torch.tensor([[1.], [3.], [-1.], [4.]])
b = 0.1
four = x[:4].round(decimals=1)
print(four)
print(four @ w + b)

scores = x @ w + b
print(x.shape, w.shape)
print(scores.shape)
layer = nn.Linear(4, 16)
print(layer(x).shape)
```

`x[:4]` takes the first four birds. We round them so that you can check the sums.

```text printed
tensor([[-1.100, -0.100, -1.100, -0.700],
        [-1.500, -0.100, -1.100, -1.200],
        [ 1.900, -0.700,  2.100,  1.800],
        [-1.000,  1.500, -0.700, -0.300]])
tensor([[-3.000],
        [-5.400],
        [ 5.000],
        [ 3.100]])
torch.Size([333, 4]) torch.Size([4, 1])
torch.Size([333, 1])
torch.Size([333, 16])
```

The last line is the step to a whole layer. `nn.Linear(4, 16)` holds 16 neurons. Their weights stand side by side in 16 columns, a table of 4 × 16. Every bird’s row meets every column, so 333 × **4** and **4** × 16 make 333 × 16: sixteen numbers for each bird. A whole layer is one matrix multiplication, and then the biases are added.

(If you print `layer.weight.shape`, you see [16, 4]. PyTorch keeps one row for each neuron, and turns the table when it multiplies.)

These four weights were ours. Which ones does training find?

```python
torch.manual_seed(0)
model = nn.Linear(4, 1)
train(model, loss_fn, x_train, y_train, lr=0.01, steps=1000)
print(count_right(model, x_train, y_train), "of 267 right")
print(count_right(model, x_test, y_test), "of 66 new ones")
```

```text printed
238 of 267 right
60 of 66 new ones
weights [0.66, 3.08, 0.29, 2.81]
bias 0.09
```

The two large weights, 3.08 and 2.81, belong to the depth of the bill and the mass of the body. So a deep bill and a heavy body speak for a male. Only the flipper differs from our own four, with 0.29 where we said −1. Our four get 301 of all 333 birds right, and the trained ones get 298.

**Say it:** lay each bird’s numbers beside the weights, multiply in pairs and add up. A matrix multiplication does that for every bird at once.

## Learning by heart

Hidden layers saved the avocados. Will they help with the penguins? Guess first.

```python
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(4, 16), nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 1),
)
train(model, loss_fn, x_train, y_train, lr=0.01, steps=1000)
print(count_right(model, x_train, y_train), "of 267 right")
print(count_right(model, x_test, y_test), "of 66 new ones")
```

```text printed
267 of 267 right
56 of 66 new ones
```

All 267 are right. That looks perfect. But of the new birds it gets 56, and one single neuron got 60.

Perhaps we were unlucky with these 66. So we split the birds in 50 different ways and trained every model on each split. [](#fig-overfit) has the averages.

<figure class="figure" id="fig-overfit" data-draw="torch2/overfit">
<figcaption>The pink gap between the two lines is what the network knows by heart. Male or female, average of 50 random splits of the birds. The scale starts at 84%. Always saying “male” gets 51% of new birds right. Calling every bird above about 3.7 kg a male gets 72%.</figcaption>
</figure>

With more layers, the birds that the model learned from go up to 99.7%. The new birds don’t go up at all. The single neuron gets 89.7% of them right, and one hidden layer 88.7%. That gap is smaller than what luck does from split to split. Two hidden layers get 87.3%. In 50 splits they were worse than the single neuron 31 times, better 13 times and equal 6 times.

What happened? The larger network has 369 weights for 267 birds. That is enough to remember single birds. One male, for example, weighs only 3,725 g, where the average bird weighs 4,188 g, and his bill is no deeper than average. The single neuron gives him 9%, and that is wrong but sensible. The larger network gives him 100%. It hasn’t understood males any better. It knows this bird.

This is **overfitting**: learning the examples by heart, and not what they have in common. The usual cure is more examples, or an earlier stop. After 50 steps, the larger network got 90% of the new birds right, and then it lost some of them again. Another cure is **dropout**: in each step of the training, neurons picked at random are switched off, so the network can’t lean on any single one.

So never judge a model by the examples it learned from. And if you try three models and keep the one that does best on the new birds, those birds have helped you to choose. They aren’t quite new any more. So people hide two piles: a **validation set** to choose with, and a **test set** that stays closed until the end.

**Say it:** a big network can learn its examples by heart. Only new examples show whether it has understood anything.

<h2 class="bare">Second stop</h2>

You can now explain what a neural network is, and why it needs both layers and bends. Three questions before you go on:

<details class="qa"><summary>Why can’t one neuron learn “ready only from day 4 to day 6”?</summary><p>As the days go by, its score only goes up or only goes down. So it can turn once. A yes in the middle has to turn twice, and that takes two neurons.</p></details>
<details class="qa"><summary>Someone stacks fifty layers of <code>nn.Linear</code> with nothing between them. What have they built?</summary><p>One layer, only much slower. Without a bend in between, the whole stack can do no more than one weighted sum.</p></details>
<details class="qa"><summary>A model gets 100% of its training examples right, and 85% of new ones. A smaller one gets 91% and 90%. Which one do you take?</summary><p>The smaller one. The first has learned its examples by heart. What counts is what it does with new ones.</p></details>

<h2 class="bare part">Part 3: Feeding the model</h2>

So far every nudge looked at all the birds. What if there are a million?

## One hand at a time

Picture a deck of cards with one training bird on each, 267 in all. How many of them do you look at before each nudge?

You could look at the whole deck. That is careful, but you get only one nudge out of 267 birds. Or you look at one card, nudge, and take the next. That gives 267 nudges, but each of them believes a single bird, and that bird may be an odd one. The usual way lies in between: you deal 32 cards at a time. (In a card game, the cards you get at one time are called a hand.)

1. **Shuffle** the deck.
2. **Deal** 32 birds. Run the five lines for these 32 only: guess, measure, empty, go back, nudge.
3. **Deal the next 32**, and do it again. After eight hands, 8 × 32 = 256 birds are gone, and 11 are left. They make a ninth, smaller hand.
4. **The deck is empty.** Collect the cards, shuffle them and start over.

So once through the deck gives nine nudges, and ten times give 90. [](#fig-deal) shows it once.

<figure class="figure" id="fig-deal" data-draw="torch2/deal">
<figcaption>Once through the deck. Each card is a bird. Here the deck starts sorted, so you can see what the shuffle does. It is shuffled again and dealt again for every epoch.</figcaption>
</figure>

Three words for this are easy to mix up. [](#table-words) has them side by side.

| The word | With cards | With our birds |
| --- | --- | --- |
| **Batch** | One hand | 32 birds, and 11 in the last one |
| **Step**, or **iteration** | One nudge, after one hand | 9 in each epoch |
| **Epoch** | Once through the whole deck | 267 birds, each seen once |

*Table: Batch, step and epoch. {#table-words}*

Is a small hand better than the whole deck? We trained a network with 16 hidden neurons on hands of three sizes, each with the learning rate that suited it best, out of seven. [](#table-hands) has the result.

| Size of a hand | Nudges in one epoch | Loss after 1 epoch | Loss after 20 epochs | Seconds for 20 epochs |
| --- | --- | --- | --- | --- |
| **1 bird** | 267 | 0.26 | 0.20 | 2.82 |
| **32 birds** | 9 | 0.28 | 0.19 | 0.11 |
| **All 267 birds** | 1 | 0.52 | 0.20 | 0.03 |

*Table: The same birds in hands of three sizes. The loss is over all 267 training birds, and it was 0.69 before training. The learning rates were 0.01, 0.1 and 0.3. Average of ten splits. {#table-hands .stack}*

Look at the loss after 1 epoch first. The small hands are far ahead, because they have made more nudges by then. After 20 epochs all three are about level. Now the seconds: hands of 1 take 26 times as long as hands of 32, because one nudge takes nearly as long with a single bird (0.5 milliseconds) as with 32 (0.6).

The whole deck is even the fastest here, with 0.03 seconds. With 267 birds you can do it that way. With a million examples, one look at the whole deck takes long, may not fit into the memory, and gives you a single nudge. In the same time, hands of 32 give you thousands. So nearly every model is trained in hands.

**Say it:** don’t wait for the whole deck. Look at a small hand of examples, correct the model a little, and take the next hand. Once through the deck is one epoch.

## Dataset and DataLoader

PyTorch splits this work between two helpers. The first one keeps the cards. It is a **Dataset**, and it can answer two questions: how many cards are there, and what is on card number *i*? The second one is the dealer, a **DataLoader**. It shuffles, asks for the cards one by one, and hands them over in batches.

Both are fetched once, with `from torch.utils.data import Dataset, DataLoader`. Then we write the plan for our cards. (A `class` is a plan from which you can build things. [The first post](/posts/2026/pytorch-from-zero-1.html#your-own-model-as-a-class) explains every line of one.)

```python
class Penguins(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]
```

- `__init__` runs once, when the set is built. It keeps the two tables.
- `__len__` answers the first question: as many cards as there are rows.
- `__getitem__` answers the second one. It gives row `i` of both tables: the four numbers, and male or not.

We build it, ask how many it has, and ask for card number 3:

```text printed
267
tensor([-1.019,  1.467, -0.749, -0.346])
tensor([1.])
```

That is our bird from the matrix. (Counting starts at 0, so number 3 is the fourth.) Now the dealer.

[](#video-loader) shows who asks whom. Look at the bar inside the loader. It is the list of all 267 card numbers. The loader mixes this list, and the deck stays as it is.

<figure class="figure video" id="video-loader" data-video="pytorch-from-zero-2/loader">
<figcaption>The 267 real training birds, one thin row for each. The list of numbers is the shuffle that this code really makes. A darker blue means a larger number. The video leaves out <code>__init__</code>, which only keeps the two tables.</figcaption>
</figure>

```python
torch.manual_seed(0)
loader = DataLoader(
    Penguins(x_train, y_train),
    batch_size=32, shuffle=True)
for x, y in loader:
    print(x.shape, y.shape)
```

`batch_size` is how many cards make a hand, and `shuffle=True` mixes the list of card numbers before every epoch. The `for` line gives us one hand after another, until the list is empty. The 32 cards of a hand are already stacked into one table. Nine lines come out. The first eight are all the same, so here are the last two:

```text printed
torch.Size([32, 4]) torch.Size([32, 1])
torch.Size([11, 4]) torch.Size([11, 1])
```

Now training needs two loops, one inside the other. The outer one counts the epochs. The inner one goes through the hands, and in it are the five lines, with the first two written as one.

```python
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(10):
    for x, y in loader:
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    all_birds = loss_fn(model(x_train), y_train)
    print(f"epoch {epoch + 1}: loss {all_birds:.3f}")
```

After each epoch we measure the loss over all 267 birds. (The loss of a single hand jumps up and down, because every hand is different.)

```text printed
epoch 1: loss 0.569
epoch 2: loss 0.481
epoch 3: loss 0.402
epoch 4: loss 0.336
epoch 5: loss 0.297
epoch 6: loss 0.275
epoch 7: loss 0.262
epoch 8: loss 0.255
epoch 9: loss 0.250
epoch 10: loss 0.251
60 of 66 new ones
```

That is the same 60 of 66 that the single neuron got. (In [](#table-hands) the loss was 0.28 after one epoch. There the learning rate was 0.1, the best of the seven. Here it is 0.01, so each nudge is smaller.)

(In other people’s code you will often see `TensorDataset(x_train, y_train)`. It does the same as our class, in one line. And with `num_workers=2`, two helpers fetch the cards while the model learns. Small data doesn’t need them.)

### What if you forget to shuffle?

`shuffle` is off unless you turn it on. Suppose that the file is sorted, all females first and then all males. Then the last nudges of every epoch all push the same way.

With the penguins that only took longer. After 20 epochs both decks were at about 90%. With handwritten digits, all the 0s first and all the 9s last, it was far worse. After one epoch the network read 27% of new digits right, and after five 31%. It said “9” to half of them, because the 9s were the last thing that it had seen. With the shuffle it was 93% and 96%.

**Say it:** one helper knows the cards, the other shuffles and deals them, and the model learns one hand at a time.

<h2 class="bare">Third stop</h2>

You can now read the loop in which nearly every model is trained. Three questions:

<details class="qa"><summary>You have 600 examples and hands of 50. How many nudges do you make in three epochs?</summary><p>36. One epoch is twelve hands, and each hand gives one nudge.</p></details>
<details class="qa"><summary>What does the Dataset do, and what does the DataLoader do?</summary><p>The Dataset says how many examples there are, and hands over number <em>i</em>. The DataLoader decides on the order, asks for the examples and stacks them into batches.</p></details>
<details class="qa"><summary>After one epoch, hands of 32 have a much lower loss than one big hand of 267. Do small hands learn better?</summary><p>Not from that alone. They made nine nudges where the big hand made one. After 20 epochs the two were about level.</p></details>

<h2 class="bare part">Part 4: Ten answers</h2>

Yes or no is a choice between two. Most questions have more answers than that.

## Three scores, one choice

There are three kinds among our penguins: Adelie, Chinstrap and Gentoo. Which kind is this one?

We could train three yes-or-no neurons, one for each kind. But they don’t know about each other. For the same bird they might say 80%, 70% and 60%. Together that is 210%, and a bird can only be one kind. We want three shares that add up to 100%. (Sometimes several answers are right at once: a photo can show a dog and a ball. Then yes-or-no neurons are the right choice, one for each answer, with the loss from Part 1.)

So the model gives three scores, one for each kind. Say they are 3, 1 and 0. Then we do three things with them:

1. **Raise.** Take *e* to the power of each score. *e*<sup>3</sup> is 2.718 × 2.718 × 2.718 = 20.1. *e*<sup>1</sup> is 2.7. *e*<sup>0</sup> is 1, as it is for every number.
2. **Add up.** 20.1 + 2.7 + 1 = 23.8.
3. **Divide** each one by the sum. 20.1 ÷ 23.8 = 84.4%, then 11.4%, then 4.2%. (We round only what we show, so your calculator may end up 0.1 away.)

This is the **softmax**: it turns any scores into shares that add up to 100%. The highest score gets the largest share, and the others keep a little. [](#fig-softmax) has the three steps one after another.

<figure class="figure" id="fig-softmax" data-draw="torch2/softmax">
<figcaption>Three made-up scores for one bird. A lead of 2 points makes the first share more than seven times the second, because e<sup>2</sup> is 7.4.</figcaption>
</figure>

<details class="numbers"><summary>Why the detour through e? And where is the squash of Part 1?</summary><p>Couldn’t we divide the scores by their sum? Try it with 3, 1 and −4. They add up to 0, and nobody can divide by 0. But <i>e</i> to any power is above 0, also when the score isn’t. And a higher score always makes a larger number, so the order stays.</p><p>With only two scores, 3 and 1, the first gets 88.1%. The gap between them is 2, and the sigmoid of 2 is 88.1% as well. So the squash of Part 1 is a softmax for two answers, in which “no” always has the score 0.</p></details>

A chat model ends in the same way. It has a score for every word and piece of a word that it knows, and in [Llama 3](https://arxiv.org/pdf/2407.21783) there are about 128,000 of them (section 3.2). A softmax turns the scores into shares, and from those it picks the next word.

**Say it:** a softmax turns scores into shares that add up to 100%. The best score gets the most, and only the gaps between the scores count.

## The same penalty, for any number of answers

How wrong are the shares? We ask the question from Part 1 again: how surprised was the model by the truth?

1. The bird is an Adelie. The model gave Adelie 84.4%. The surprise is 0.17.
2. If it had been a Gentoo, the truth would have got 4.2%, and the surprise would be 3.17.

The other two shares don’t enter at all. They don’t have to, because whatever they get is missing from the right one. The average over all birds is the **cross-entropy**. It is the same penalty as before, without the “binary”.

Set the scores yourself in [](#fig-scores). Guess first: what happens to the shares if you add 1 to all three? Then try to bring the loss over 5.

<figure class="figure" id="fig-scores" data-demo="torch2:scores">
<div class="room"></div>
<div class="race"><span class="title">kind</span><span class="title">score, any number</span><span class="title">power, e to the score</span><span class="title">share of the sum</span><span class="who true"><svg class="bird" viewBox="4 2 48 46" width="42" height="40" aria-hidden="true"><path class="dark" d="M9 48C7 40 9 34 9 25C9 12 17 5 26 5C35 5 41 11 42 19C43 27 37 31 36 37C35.4 41 36.5 45 37.5 48Z"></path><path class="white" d="M35.6 36C29 38 25 43 24.5 48H37.5C36.5 45 35.2 41 35.6 36Z"></path><path class="dark" d="M40.5 14.5L50 19.5C47 22 44 23 41.5 23Z"></path><circle class="white" cx="32" cy="16.5" r="4"></circle><circle class="dark" cx="32" cy="16.5" r="2.1"></circle></svg><span>Adelie</span></span><span class="set">score <b>3</b></span><span class="amount"><span>e<sup>3</sup> = <b>20.1</b></span><span class="track"><i class="power" style="width: 36.7879%;"></i></span></span><span class="amount"><span><span class="lead-in">share </span><b>84.4%</b></span><span class="track"><i class="share true" style="width: 84.3795%;"></i></span></span><span class="who"><svg class="bird" viewBox="4 2 48 46" width="42" height="40" aria-hidden="true"><path class="white" d="M9 48C7 40 9 34 9 25C9 12 17 5 26 5C35 5 41 11 42 19C43 27 37 31 36 37C35.4 41 36.5 45 37.5 48Z"></path><path class="dark" d="M9 48C7 40 9 34 9 25C9 12 17 5 26 5C34 5 39.5 9 41.5 15C36 12.5 29 13 24 17C18.5 21.5 17.5 33 19 48Z"></path><path class="thin" d="M20 24C24 32 32 32.5 38.5 29.5"></path><path class="dark" d="M41 15L50 19.5C47 22 44 23 42 23Z"></path><circle class="dark" cx="32" cy="18.5" r="2.2"></circle><path class="outline" d="M9 48C7 40 9 34 9 25C9 12 17 5 26 5C35 5 41 11 42 19C43 27 37 31 36 37C35.4 41 36.5 45 37.5 48Z"></path></svg><span>Chinstrap</span></span><span class="set">score <b>1</b></span><span class="amount"><span>e<sup>1</sup> = <b>2.7</b></span><span class="track"><i class="power" style="width: 4.97871%;"></i></span></span><span class="amount"><span><span class="lead-in">share </span><b>11.4%</b></span><span class="track"><i class="share" style="width: 11.4195%;"></i></span></span><span class="who"><svg class="bird" viewBox="4 2 48 46" width="42" height="40" aria-hidden="true"><path class="dark" d="M9 48C7 40 9 34 9 25C9 12 17 5 26 5C35 5 41 11 42 19C43 27 37 31 36 37C35.4 41 36.5 45 37.5 48Z"></path><path class="white" d="M35.6 36C29 38 25 43 24.5 48H37.5C36.5 45 35.2 41 35.6 36Z"></path><path class="white" d="M20 6.3C25 4.5 31.5 5.5 34 9.5C35.5 12 34.5 14.5 31.5 14.5C28 14.5 24.5 12 20 6.3Z"></path><path class="bill" d="M40.5 14.5L50.5 19.5C47 22 44 23 41.5 23Z"></path><circle class="white" cx="32" cy="17.5" r="2.6"></circle><circle class="dark" cx="32" cy="17.5" r="1.7"></circle></svg><span>Gentoo</span></span><span class="set">score <b>0</b></span><span class="amount"><span>e<sup>0</sup> = <b>1.0</b></span><span class="track"><i class="power" style="width: 1.83156%;"></i></span></span><span class="amount"><span><span class="lead-in">share </span><b>4.2%</b></span><span class="track"><i class="share" style="width: 4.20101%;"></i></span></span><span class="none"></span><span class="none"></span><span class="total">together <b>23.8</b></span><span class="total">together <b>100%</b></span></div>
<div class="loss"><p class="sentence">The loss is 0.17</p><div class="track"><i class="lost" style="width: 1.88718%;"></i><s style="left: 12.2068%;"></s></div><p class="small">The dashed line is 1.10, the loss of a model that gives each kind a third.</p></div>
<p class="told">It is an Adelie, which has 20.1 of the 23.8. That is 84.4%, and −log 0.844 = 0.17. It is the largest share, so the model is right.</p>
<figcaption>We made the three scores up. Green is the kind that the bird really is. A wrong kind with the largest share turns red. On a calculator, the key for this log is <code>ln</code>.</figcaption>
</figure>

(Nothing happens. Each power grows 2.7 times, and so does their sum.)

Here is the whole way in code, from the scores to the loss. The last two lines work out the loss by hand, and then as PyTorch does it, in one go. In [](#video-softmax), look at the curve while the score moves to the right. Every step makes the power 2.7 times as large.

<figure class="figure video" id="video-softmax" data-video="pytorch-from-zero-2/softmax">
<figcaption>The scores 3, 1 and 0 are made up. Everything after them is worked out by the code.</figcaption>
</figure>

```python
scores = torch.tensor([3., 1., 0.])
powers = torch.exp(scores)
shares = powers / powers.sum()
print(powers)
print(shares)
print(torch.softmax(scores, dim=0))

truth = torch.tensor(0)
print(-torch.log(shares[truth]))
print(nn.CrossEntropyLoss()(scores, truth))
```

The truth is `0`. That isn’t a score. It is the place of the right answer in the list of kinds, counted from 0, so 0 means Adelie. `dim=0` says in which direction the shares should add up to 1. A list has only one. In a table with a row for each bird it is `dim=1`, along the row.

```text printed
tensor([20.086,  2.718,  1.000])
tensor([0.844, 0.114, 0.042])
tensor([0.844, 0.114, 0.042])
tensor(0.170)
tensor(0.170)
```

`nn.CrossEntropyLoss` takes the raw scores, like the loss in Part 1, and does the softmax itself. But it wants the right answers in another form, as [](#table-two) shows.

| What you need | For yes or no | For one answer out of several |
| --- | --- | --- |
| **The last layer** | One score for each bird | One score for each kind, so three for each bird |
| **The right answers** | A table of decimals, `0.` or `1.`, with the same shape as the scores: `[267, 1]` | A list of whole numbers, here 0, 1 or 2, one for each bird: `[267]` |
| **The loss** | `nn.BCEWithLogitsLoss()` | `nn.CrossEntropyLoss()` |
| **The shares, for a person** | `torch.sigmoid(scores)` | `torch.softmax(scores, dim=1)` |
| **The answer itself** | Yes if the score is over 0 | The place of the highest score, `argmax(dim=1)` |

*Table: Two kinds of decisions, and what each one needs. {#table-two .stack}*

Now the penguins and their kinds. The layer has three outputs, the right answers are places in a list, and the loss is the new one.

```python
kinds = ["Adelie", "Chinstrap", "Gentoo"]
k = torch.tensor([kinds.index(s) for s in birds["species"]])
k_train, k_test = k.split([267, 66])

torch.manual_seed(0)
model = nn.Linear(4, 3)
train(model, nn.CrossEntropyLoss(), x_train, k_train,
      lr=0.01, steps=1000)
with torch.inference_mode():
    scores = model(x_test)
guess = scores.argmax(dim=1)
print((guess == k_test).sum().item(), "of 66 new ones")
```

`kinds.index` looks up the place of a word in the list. `argmax` finds the place of the highest score in each row. Under the result you see the first new bird: its three scores, its three shares, and the truth.

```text printed
66 of 66 new ones
tensor([ 1.022,  3.810, -2.391])
tensor([0.058, 0.940, 0.002])
tensor(1)
```

That was a lucky split. Over 50 splits it is 98.7%, about one bird wrong in 66. Always saying Adelie gets 45%.

### What does a model get that knows nothing?

It gives every answer the same share. With three answers that is a third, and the loss is 1.10. With ten answers it is 2.30. So measure the loss once before the first nudge. (The digit reader further down starts at 2.31.) If it is far above that, look for a mistake before you go on.

<details class="numbers"><summary>And if the loss is below 0?</summary><p>The surprise is never below 0, so something is missing. It happens with <code>nn.NLLLoss</code>, which you will meet in older code. That loss wants the logarithms of the shares, so the model has to end with <code>log_softmax</code>. Give it our raw scores 3, 1 and 0, and it says −3. The two together make 0.170, the same as <code>nn.CrossEntropyLoss</code> with raw scores.</p></details>

**Say it:** look at the share that the right answer got, and at nothing else. The smaller it is, the larger the loss.

**A good place to rest.** You know how a model picks one answer of many, and what its loss looks at. What is left is the network that reads handwriting, and then your turn to draw.

## Reading handwritten digits

Now we build that network. It learns from [MNIST](https://en.wikipedia.org/wiki/MNIST_database), a collection of digits that people wrote by hand: 60,000 to learn from, and 10,000 new ones for the test. Nobody could write down the rule for what makes a 7 a 7. So we let the examples do it.

Every picture has 28 rows of 28 small squares, and each square has a grey value from 0 to 255. We divide by 255, so 0 is empty paper and 1 is full ink. [](#fig-samples) shows some digits, and a small piece of one of them the way the network gets it.

<figure class="figure" id="fig-samples" data-draw="torch2/samples">
<figcaption>Real digits from the test set. The numbers in the large part are rounded.</figcaption>
</figure>

Our layers take a row of numbers, not a picture. So we cut the picture into its 28 rows and lay them end to end: 28 × 28 = 784 numbers in one long list. Look at the two yellow squares in [](#fig-flatten). In the picture they touch. In the list they are 28 places apart. Remember them for the end of this part.

<figure class="figure" id="fig-flatten" data-draw="torch2/flatten">
<figcaption>A real 7 from the test set. Each thin line in the long list is one square of the picture, and darker means a larger number.</figcaption>
</figure>

That fixes both ends of the network. 784 numbers go in, and ten scores come out, one for each digit. What stands in between is our choice. We take one hidden layer with 32 neurons.

The pictures come with `torchvision`, PyTorch’s companion for pictures. (The two lines that fetch it are in the notebook.)

```python
digits = datasets.MNIST("data", train=True,
    download=True, transform=ToTensor())
new_digits = datasets.MNIST("data", train=False,
    transform=ToTensor())
digit_loader = DataLoader(
    digits, batch_size=64, shuffle=True)
new_loader = DataLoader(
    new_digits, batch_size=1000)

picture, answer = new_digits[0]
print(len(digits), len(new_digits))
print(picture.shape, answer)
```

`datasets.MNIST` is a ready-made Dataset, and the first time it downloads the pictures. `ToTensor` turns each one into a tensor and divides by 255. (Newer code takes two steps for it, `v2.ToImage()` and `v2.ToDtype(torch.float32, scale=True)`. In other people’s code `Normalize((0.1307,), (0.3081,))` often comes next: that is the standardising from the first post, with the average and the spread of all the squares.) The new digits don’t need a shuffle, because nothing is learned from them.

```text printed
60000 10000
torch.Size([1, 28, 28]) 7
```

The first new digit is a 7. Its shape says 1 × 28 × 28, because a colour picture has three such tables, one each for red, green and blue, and a grey one needs only one.

```python
torch.manual_seed(0)
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 32),
    nn.ReLU(),
    nn.Linear(32, 10),
)
```

`nn.Flatten()` lays the rows of each picture end to end. In the hidden layer, each of the 32 neurons has a weight for every one of the 784 squares. The last layer makes ten sums, one score for each digit. There is no softmax at the end, because the loss does that.

The hidden layer has 784 × 32 weights and 32 biases, so 25,120. The last layer has 32 × 10 and 10, so 330. Together that is 25,450.

Training is the double loop from Part 3, with the loss for several answers.

```python
digit_loss = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001)

for epoch in range(5):
    model.train()
    total = 0
    for pictures, answers in digit_loader:
        loss = digit_loss(model(pictures), answers)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    mean = total / len(digit_loader)
    print(f"epoch {epoch + 1}: loss {mean:.3f}")
```

60,000 pictures in hands of 64 are 938 nudges in each epoch. We print the average loss over them.

```text printed
epoch 1: loss 0.474
epoch 2: loss 0.245
epoch 3: loss 0.197
epoch 4: loss 0.165
epoch 5: loss 0.144
```

And now the 10,000 digits that it has never seen.

```python
model.eval()
right = 0
with torch.inference_mode():
    for pictures, answers in new_loader:
        guess = model(pictures).argmax(dim=1)
        right += (guess == answers).sum().item()
print(right, "of 10,000 new digits")
```

```text printed
9568 of 10,000 new digits
```

About 96%, after less than a minute of training on an ordinary processor.

(`model.train()` doesn’t do the training. It flips a switch to “we are learning now”, and `model.eval()` flips it back. Our network doesn’t care, but some layers do, such as dropout. You will meet another in the third post.)

What happens inside when the first 7 goes through? A neuron here has 784 weights, one for each square, so its weights can be drawn as a picture too. [](#video-digit) follows the 7 on its way. Look at the picture of one neuron’s weights. Where the 7 lies on violet the sum goes up, and where it lies on red the sum goes down.

<figure class="figure video" id="video-digit" data-video="pytorch-from-zero-2/digit">
<figcaption>The first test digit and the trained network of this post. All weights and sums are real. The pictures of weights use the same squares as the digit, so you can lay one over the other. The training that comes between line 6 and line 7 is left out.</figcaption>
</figure>

The highest of the ten scores is 7.24, and it belongs to the 7. The next one is 2.53, for the 3. That lead of 4.7 is enough for 99.1%.

A graphics card does such sums much faster, but here it would hardly help. About four fifths of the time goes into fetching the pictures and turning them into tensors. With a much larger network nearly all of it goes into the sums, and there a card helps. The notebook shows how to send a model and a picture to a graphics card.

**Say it:** the picture becomes one long list of grey values. Two layers turn it into ten scores, and the highest one is the answer.

## The softmax you add twice

Our network ends with raw scores. We want shares in the end, so it would feel natural to finish it with a softmax. But the loss does one too, and then there are two. No error appears. The loss goes down, and the model learns. So what is wrong?

Take a perfect answer. The picture is a 7, and the model puts all of its share there: a 1 for the 7, and 0 for the other nine. The loss doesn’t know that these are shares. It takes them for scores:

1. *e*<sup>1</sup> is 2.72, and *e*<sup>0</sup> is 1, nine times.
2. Together that is 11.72.
3. The 7 gets 2.72 ÷ 11.72 = 23%.

A perfect answer has shrunk to 23%, and its loss is 1.46. It can’t go any lower, however good the model gets.

Then we did it for real. We trained our digit reader both ways, from the same starts and on the same pictures in the same order. [](#table-twice) has the result.

| How the model ends | Loss in the last epoch | New digits read right | Wrong ones, of 10,000 |
| --- | --- | --- | --- |
| With its scores | 0.14 | 95.7% | 430 |
| With a softmax of its own | 1.52 | 94.3% | 575 |

*Table: One softmax or two, after 5 epochs. Average of ten random starts. The loss is the average of three of them. {#table-twice}*

Look at the 94.3%. **This is the number that could fool you.** If it is the only one you see, you are pleased with it. But the network is wrong 575 times where it could be 430. The loss gives it away. It stops at about 1.5 and never comes near 0.

The habit to take away: know the lowest loss that you can reach, and ask why you aren’t near it. With raw scores it can come close to 0, as long as the examples don’t contradict each other.

**Say it:** the loss wants raw scores. If the model squashes them first, they are squashed twice, and even a perfect answer looks doubtful.

## Is 96% good?

First the simple rivals. The most common digit is the 1, and always saying “1” gets 11%. A better rival makes one average picture for each digit, from all the training pictures. For a new digit it picks the average picture that is closest. That gets 82%, and there is no slope and no nudge in it. [](#table-digits) has both, and five networks.

| Model | Weights | New digits read right | Wrong ones, of 10,000 |
| --- | --- | --- | --- |
| Always says “1” | 0 | 11.4% | 8,865 |
| Closest average picture | 7,840 | 82.0% | 1,797 |
| No hidden layer | 7,850 | 92.5% | 748 |
| One hidden layer of 32 | 25,450 | 95.9% | 409 |
| One hidden layer of 128 | 101,770 | 97.4% | 264 |
| Four hidden layers of 32 | 28,618 | 96.0% | 397 |
| Four hidden layers of 128 | 151,306 | 97.5% | 255 |

*Table: The same 60,000 digits for everyone. The five networks were trained for 5 epochs, three times each, and we show the average. Other starts of the network with 32 neurons give slightly other counts: 430 on average in [](#table-twice), and 432 for the one that we trained above. {#table-digits}*

With one hidden layer of 32, 409 are wrong. With four times as many neurons it is 264. Four hidden layers in place of one bring almost nothing: 397 against 409, and 255 against 264, and two runs of the same network can differ by more than that. So for these digits it helped to be wide, and it didn’t help to be deep. Depth helps with harder pictures, such as photos of a thousand kinds of things. The third post shows what goes wrong when a network gets very deep, and how it is repaired.

So is 96% good? It is far better than the 82% of the average pictures. But take a number of five digits, and let each of them go wrong on its own. 0.96 × 0.96 × 0.96 × 0.96 × 0.96 = 0.82, so about one number in five has a wrong digit in it.

[](#fig-mistakes) has eight digits that our network gets wrong. A person can read all of them, and the network is surprisingly sure of itself.

<figure class="figure" id="fig-mistakes" data-draw="torch2/mistakes">
<figcaption>Eight new digits that our network with 32 hidden neurons reads wrong, and how sure it is. We picked ones that a person can read. Most of its mistakes are less sure: only 77 of all 438 were over 90%. These numbers belong to the network of <a href="#fig-draw"></a>, whose weights are rounded. The full one can differ by a point or two.</figcaption>
</figure>

So a share isn’t a promise. When the network gives an answer over 90%, only about 1 in 110 of those answers is wrong. But the 3 got 99.1% for being a 7. The network has to give away all of its 100%. It has no way to say “this looks like nothing I have ever seen”.

**Say it:** a percentage means little by itself. Say what a simple rival gets, and count the mistakes.

## Draw one yourself

In [](#fig-draw) you get the network, with the weights that we trained. Draw a digit, and it reads along. Then do this:

1. Draw a clear 7 and look at the shares.
2. Turn “Put it in the middle for me” off.
3. Take the last ready-made digit. It is the first ready-made 7 again, pushed into the corner.

<figure class="figure" id="fig-draw" data-demo="torch2:draw">
<div class="room"></div>
<div class="stage"><div class="step"><p class="what"><b>1</b> Your drawing</p><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAYAAAByDd+UAAABtUlEQVR4AexULUzDQBR+qSYZEsOPmIQMNAMsGUkRgCAkCDALZJgphmYoBCwkmAkWsoWAoQkbArMMHKID3DCbAQkJvtz3mjYg1t71Ktfsu/e6vO997dd3Zzjiur1rOf1wUW04WztFHysbBc7tl45gqv+M5pNN27tHfZEvlMiqP/pAPe7zByWKchkToyM+b2F2moDUVJIjcsDMpOm4mGOMj7n1X98/Pk8lMdCgY18RcHN5SMCDdcIROVA+26fN9UXGcGKI+y+Lh+BEcTFQjyYA8iDAyvbrO5fMp2c4qi4sKEuqVBtcCldgNd8oLtKC3d4nYWDQP6qd4EoLnp5fo55hZuY4RlmkBdtv7reDnZjiKGLgSAliUAAQsD0Qo0JK0Kq3uD8m+e++5T8VFylBb1gSYg/CUkWNf+VSgh5D9+3QJ1QQRxiAYnMp+nSCD4QKYv8BKE5NJhG0ECpYqbmnCwYG0FIT5FBBb2BMcVjrDozQo0DBSu2ePDvj+H6hgt3eB2oIVsbx/dAs8A1NcWbCxlx2jUVB0EWgIM7M52aZ9rKrujo+P1DQr4oxGQjGaKbbamCp60OM6y8AAAD//9RLrCgAAAAGSURBVAMAB9LbySXM1EkAAAAASUVORK5CYII=" alt="A 7 pushed into the top left corner of the square" height="28" width="28" class="seen drawn"></div><div class="inside"><div class="step"><p class="what"><b>2</b> What it gets</p><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAYAAAByDd+UAAABtUlEQVR4AexULUzDQBR+qSYZEsOPmIQMNAMsGUkRgCAkCDALZJgphmYoBCwkmAkWsoWAoQkbArMMHKID3DCbAQkJvtz3mjYg1t71Ktfsu/e6vO997dd3Zzjiur1rOf1wUW04WztFHysbBc7tl45gqv+M5pNN27tHfZEvlMiqP/pAPe7zByWKchkToyM+b2F2moDUVJIjcsDMpOm4mGOMj7n1X98/Pk8lMdCgY18RcHN5SMCDdcIROVA+26fN9UXGcGKI+y+Lh+BEcTFQjyYA8iDAyvbrO5fMp2c4qi4sKEuqVBtcCldgNd8oLtKC3d4nYWDQP6qd4EoLnp5fo55hZuY4RlmkBdtv7reDnZjiKGLgSAliUAAQsD0Qo0JK0Kq3uD8m+e++5T8VFylBb1gSYg/CUkWNf+VSgh5D9+3QJ1QQRxiAYnMp+nSCD4QKYv8BKE5NJhG0ECpYqbmnCwYG0FIT5FBBb2BMcVjrDozQo0DBSu2ePDvj+H6hgt3eB2oIVsbx/dAs8A1NcWbCxlx2jUVB0EWgIM7M52aZ9rKrujo+P1DQr4oxGQjGaKbbamCp60OM6y8AAAD//9RLrCgAAAAGSURBVAMAB9LbySXM1EkAAAAASUVORK5CYII=" alt="The same 7 as 28 rows of 28 grey values" height="28" width="28" class="seen"></div><div class="step"><p class="what"><b>3</b> Its 32 neurons</p><div class="neurons" aria-hidden="true"><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0.9494367615776936;"></i><i style="--v: 0.42981704098362195;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0.3996704032690919;"></i><i style="--v: 0.6431328169512006;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0.3992329348731679;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0.14687833112413592;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0.46550286835911225;"></i><i style="--v: 0;"></i><i style="--v: 0.48408854966491227;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0.4277358964216814;"></i><i style="--v: 0;"></i><i style="--v: 0;"></i><i style="--v: 0.247230320803465;"></i><i style="--v: 0;"></i><i style="--v: 0.3575688051905998;"></i><i style="--v: 0;"></i><i style="--v: 0.8318107329917042;"></i></div><p class="small on">12 are on</p></div></div><div class="step"><p class="what"><b>4</b> Its ten shares</p><p class="sentence">It says 6</p><ol class="ten"><li class=""><b>0</b><span class="track"><i style="width: 0.0058073%;"></i></span><span class="value">0%</span></li><li class=""><b>1</b><span class="track"><i style="width: 2.68e-05%;"></i></span><span class="value">0%</span></li><li class=""><b>2</b><span class="track"><i style="width: 0.000128%;"></i></span><span class="value">0%</span></li><li class=""><b>3</b><span class="track"><i style="width: 5.38e-05%;"></i></span><span class="value">0%</span></li><li class=""><b>4</b><span class="track"><i style="width: 5.06e-05%;"></i></span><span class="value">0%</span></li><li class=""><b>5</b><span class="track"><i style="width: 0.0264346%;"></i></span><span class="value">0%</span></li><li class="wrong"><b>6</b><span class="track"><i style="width: 99.9662%;"></i></span><span class="value">&gt;99.9%</span></li><li class="truth"><b>7</b><span class="track"><i style="width: 0.0003586%;"></i></span><span class="value">0%</span></li><li class=""><b>8</b><span class="track"><i style="width: 0.0006331%;"></i></span><span class="value">0%</span></li><li class=""><b>9</b><span class="track"><i style="width: 0.0002804%;"></i></span><span class="value">0%</span></li></ol></div></div>
<p class="told">A real 7 from the test set, pushed into the corner. The network says 6 and is over 99.9% sure. In the middle it says 7, and is over 99.9% sure too.</p>
<figcaption>The network of this post with the weights that we trained, running in your browser. The weights are rounded so that they load faster, and it still gets 9,562 of the 10,000 test digits right. The darker a circle, the more that neuron gives, and white means 0.</figcaption>
</figure>

The ready-made 7 is a 7 for the network as long as it stands in the middle. In the corner it is a 6, and both times the network is over 99.9% sure. You can read a 7 wherever it stands. The network can’t.

In [](#fig-moved) another 7, the one from [](#video-digit), moves to the right by two squares at a time. After four it has become a 0, and after six a 5. With every new digit moved by two squares, 73% are read right. With four squares it is 28%, and with six 12%.

<figure class="figure" id="fig-moved" data-draw="torch2/moved">
<figcaption>The same 7, moved to the right. The bars: how many of the 10,000 new digits the network of this post reads right when every one is moved like this.</figcaption>
</figure>

Why? Each neuron has one weight for each place in the long list. The weight for place 237 has learned what ink at place 237 means. Move the 7 by four squares, and its ink lands on other places with other weights. For us it is the same 7. For the network it is another list. And it has never seen a digit anywhere else, because in MNIST they all stand in the middle, at about the same size. That is why the switch in [](#fig-draw) helps so much.

Something else is missing. Remember the two yellow squares in [](#fig-flatten)? They touch, but in the list they are 28 places apart. To this network they have no more to do with each other than two squares in opposite corners.

**Say it:** the network has learned where ink belongs, square by square. It hasn’t learned what a 7 looks like.

<h2 class="bare">The last stop</h2>

You can now explain how a model decides, from “maybe” to one digit out of ten. Three questions to finish:

<details class="qa"><summary>A model gives the scores 5, 5 and 5. What are the shares, and what is the loss?</summary><p>A third each. Only the gaps count, and there are none. The loss is 1.10 whatever the truth is.</p></details>
<details class="qa"><summary>Your network with ten answers trains well, but its loss stops at about 1.5. What do you look for?</summary><p>A softmax at the end of the model. The loss does one itself, and with two of them even a perfect answer has a loss of 1.46.</p></details>
<details class="qa"><summary>The network reads 96% of new digits right. Why does it fail on a clear 7 in the corner?</summary><p>It has a weight for each square, and it only ever saw digits in the middle. In the corner the ink falls on other squares, whose weights have learned something else.</p></details>

<h2 class="bare">The whole post on one page</h2>

Read a question in [](#table-short), look away, and try to answer it yourself.

| Idea | The question it answers | What it does |
| --- | --- | --- |
| **Sigmoid** | How sure is the model? | Squashes a score of any size to a share from 0 to 1 |
| **Cross-entropy** | How wrong was that? | Measures how surprised the model is by the truth. Sure and wrong is the worst |
| **Neuron** | What can one small part decide? | A weighted sum with a bend: one soft switch |
| **Hidden layer** | What if one switch isn’t enough? | Many neurons side by side find the questions in between |
| **Bend** (activation function) | Why not only sums? | Without it, a hundred layers can do no more than one |
| **ReLU** | How does the blame get back to the first layers? | Lets the blame through whole, where a sigmoid passes on a quarter at most |
| **Matrix multiplication** | How do all the birds get through at once? | Every row meets every column. The inner numbers must match |
| **Overfitting** | Why isn’t 100% good news? | It can mean that the examples were learned by heart. Test on new ones |
| **Batch, step, epoch** | How much do we look at before a nudge? | A hand, the nudge after it, and once through the whole deck |
| **Dataset** and **DataLoader** | Who brings the data? | One knows every card, the other shuffles and deals |
| **Softmax** | Which one of many? | Turns scores into shares that add up to 100% |

*Table: Eleven ideas, and the question behind each. {#table-short .stack}*

## Run it yourself

[The notebook](/notebooks/pytorch-from-zero-2.ipynb) has every piece of code from this post, and a few more. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/pytorch-from-zero-2.ipynb), which runs in your browser with a Google account. It needs no graphics card. Your last digits may differ a little from ours, because computers round in different ways. We got 9,568 digits right on one processor core and 9,567 on two. The penguins were measured by Kristen Gorman and her colleagues. The digits come from Yann LeCun, Corinna Cortes and Christopher Burges, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), as the [Keras documentation](https://keras.io/api/datasets/mnist/) says.

Then change something. Guess what will happen before you run it. After a change, run the cells of that section again from its first one. Then put the old line back before you try the next.

<details class="qa"><summary>In “Two neurons make a bump”, take 2 neurons: change both <code>8</code> to <code>2</code>. Does it still find the bump? Then change the seed from 0 to 1.</summary><p>With seed 0 it gets stuck at 6 of 9. With seed 1 it finds all nine. Whether two neurons get there depends on where they start.</p></details>
<details class="qa"><summary>In “Dataset and DataLoader”, deal all 267 birds in one hand, with <code>batch_size=267</code>. What is the loss after ten epochs?</summary><p>0.533, where it was 0.251. Ten epochs are only ten nudges now, not 90. More epochs would help, or a larger learning rate.</p></details>
<details class="qa"><summary>In “Reading handwritten digits”, take 128 hidden neurons: change both <code>32</code> to <code>128</code>, and run every cell from there to the end. Does that help with new digits? And with digits that are moved by four squares?</summary><p>It reads 9,729 of the new ones right, where it was 9,568. Moved by four squares it gets 3,812, where it was 2,847. That is better too, and still bad. More neurons don’t tell the network which squares are neighbours.</p></details>

A network that loses a 7 when it moves by four squares: that is where [the third post](/posts/2026/pytorch-from-zero-3.html) begins. There it gets a small window that slides over the picture, so it finds the same stroke wherever it is. That helps a lot, and a 7 in the corner needs one more step. Then it learns to read, letter by letter.
