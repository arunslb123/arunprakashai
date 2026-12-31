---
title: "PyTorch from zero, 1: how a model learns"
description: "How a model learns, from one number to billions: guess, measure, nudge. First by hand, then in pictures, then in the five lines of PyTorch that do it."
date: 2026-12-31T15:20:00Z
topic: models
cover:
  idea: "Guess, measure, nudge, repeat"
  motif: valley
  ground: light
tags: ["PyTorch", "beginner", "machine learning", "loss", "gradient descent", "backpropagation", "autograd", "optimizer", "linear regression", "Adam", "Python", "video"]
---

**By the end you can explain to a friend how a model learns, from one number to billions of them, and read the five lines of PyTorch that make it happen.**

First a game. You are in an elevator with a stopwatch, and you write down three rides:

> 1 floor in 3 seconds, 2 floors in 6 seconds, 4 floors in 12 seconds

How long will 7 floors take? (We made the rides up, so that the sums stay easy.)

You said 21. How did you get there? You looked for one number that fits all three rides, found 3, and used it on a ride you have never taken. Nobody told you the 3. It was hidden in the examples.

A **model** is a program that does the same: it learns its job from examples. But it can’t see the 3 at a glance, as you did. So it starts with a wrong number and repeats three moves:

1. **Guess.** It uses its number on a ride with a known answer.
2. **Measure.** It finds out how far off the guess was.
3. **Nudge.** It turns the number a little, so that the next guess is less wrong.

Repeating these three moves until the guesses are good is called **training**. That is the whole post. A chat model was trained with the same three moves, with billions of numbers in place of one.

For an elevator nobody needs this. You could write the rule yourself: “times 3”. Now try to write down the rule for “is there a dog in this photo?”, or for “which word comes next?”. Nobody can. What we do have is a great many examples, so we let the examples set the numbers. That is **machine learning**, and [](#fig-who) shows who does which part of the work.

<figure class="figure" id="fig-who" data-draw="torch1/who">
<figcaption>Three ways to get from a question to an answer. <code>w</code> is a number that nobody has typed in: training finds it.</figcaption>
</figure>

In the first row a person writes the whole rule. In the second a person decides what to look at, here the number of floors, and training sets the numbers. That is this post. In the third nobody says what to look at in a picture of a 7. Training finds that out as well. That is **deep learning**, and the next two posts get there. It is one kind of machine learning, which is one kind of **AI**.

There are five parts, each with a place to stop. Reading alone takes about 40 minutes. With the videos, the figures to try and the code, count 10 to 15 minutes for each part. Every idea comes first by hand, then as a picture, then as a few lines of code that do the same sums. You can skip the code and still follow. If you want to read it and never have, [this short section](/posts/2026/rnn-to-moe-code.html#how-to-read-a-line-of-code) of an earlier post is all you need. [](#table-short) at the end has it all on one page.

<h2 class="bare part">Part 1: One dial</h2>

How small can a model be, and how do we tell that it is wrong?

## A model with one dial

Picture a box with a dial on it. Floors go in. The box multiplies them by whatever the dial says, and seconds come out. Somebody has left the dial at 2:

1. A ride of 1 floor goes in. 1 × 2 = 2, so the box says 2 seconds. The stopwatch said 3.
2. A ride of 2 floors goes in. 2 × 2 = 4 seconds. The stopwatch said 6.
3. A ride of 4 floors goes in. 4 × 2 = 8 seconds. The stopwatch said 12.

[](#fig-dial) shows the box at work. All three guesses are too low, so the dial has to go up.

<figure class="figure" id="fig-dial" data-draw="torch1/dial">
<figcaption>One dial, three rides. What comes out should match the last column.</figcaption>
</figure>

This box is a complete model. The number on the dial is its **weight**: a number inside the model that decides what comes out. Training means finding a good weight. The examples for it, with the right answer beside each one, are the **training set**. Ours has three rides. (In most code the right answers are called **labels** or **targets**. Learning from examples that have them is **supervised learning**.) The 7 floors are a **test**: a question that the model hasn’t seen before.

Here is the same box in code. It uses **PyTorch**, a free collection of ready-made code for building models.

```python numbered
import torch

floors = torch.tensor([1., 2., 4.])
seconds = torch.tensor([3., 6., 12.])

w = 2.0
guess = w * floors
print(guess)
```

1. Fetch PyTorch. In code it is called `torch`.

<!-- -->

3. Put the floors of the three rides into a list, and call it `floors`. `torch.tensor` packs the list so that PyTorch can work with it. The dot in `1.` makes it a decimal number, 1.0.
4. Do the same with the seconds from the stopwatch, in the same order.

<!-- -->

6. Set the dial to 2. We call it `w`, for weight.
7. Multiply. `floors` holds three numbers, so PyTorch does three sums at once.
8. Show the guesses.

Lines 2 and 5 are empty. They are there for our eyes, and from now on we leave such lines out of the list.

```text printed
tensor([2., 4., 8.])
```

The same three guesses as by hand. With three million rides, line 7 would look exactly the same.

### What a tensor looks like

PyTorch keeps numbers in containers of its own, called **tensors**. Everything that goes into a model or comes out of it is one. [](#fig-tensors) has the four kinds that you will meet again and again: one number, a list, a table, and a stack of tables. The **shape** of a tensor says how many numbers there are in each direction.

<figure class="figure" id="fig-tensors" data-draw="torch1/tensors">
<figcaption>Read a shape from left to right, from the outside in. The second table of the stack stands behind the first.</figcaption>
</figure>

Many of the errors that you will see in PyTorch say that two shapes don’t fit together. So when something goes wrong, print the shapes first.

<details class="numbers"><summary>For the curious: the same four in code, and why there is a dot in <code>1.</code></summary>

```python
one = torch.tensor(3.)
floors = torch.tensor([1., 2., 4.])
rides = torch.tensor([[1., 3.],
                      [2., 6.],
                      [4., 12.]])
days = torch.stack([rides, rides])

for thing in [one, floors, rides, days]:
    print(thing.shape)
```

One pair of square brackets makes a list. Lists inside a list make a table, one row for each ride. `stack` lays tables on top of each other, here one for each day. (We use the same table twice.) The last two lines take the four one after another and print the shape of each.

```text printed
torch.Size([])
torch.Size([3])
torch.Size([3, 2])
torch.Size([2, 3, 2])
```

Read the last one aloud: 2 days, with 3 rides on each, and 2 facts about each ride.

The dots matter as well. A weight has to be able to stand at 2.7, so it is a decimal number, and what goes in has to be of the same kind. That is why we write `[1., 2., 4.]`. Without the dots they are whole numbers, and the ready-made models of Part 4 stop with an error. (The kind of number is called the **dtype**.)

</details>

**Say it:** a model is a box with a number inside that we can turn. What goes in is multiplied by that number, and what comes out is the model’s guess.

## How wrong is it?

“Too low” isn’t enough. To tell whether one setting of the dial is better than another, we need one number for how wrong the model is. With the dial at 2 we get it like this:

1. **Subtract.** For each ride, take the guess minus what the stopwatch said: 2 − 3 = −1, then 4 − 6 = −2, then 8 − 12 = −4. These are the **errors**. The minus says that the guess was too low.
2. **Square.** Multiply each error by itself: 1, 4 and 16. The minus signs are gone.
3. **Average.** 1 + 4 + 16 = 21, and shared out over three rides that makes 7.

The 7 is the **loss**: one number for how wrong the whole model is. A loss of 0 would mean that every guess is right. (Mean is another word for average, so this recipe is called the mean squared error, or **MSE**.)

Why the squares? Without them, a guess that is 5 too high and one that is 5 too low would add up to 0, and a bad model would look perfect. Squares can’t cancel. They also make a big miss count for more than a few small ones. In [](#fig-squares) the ride of 4 floors brings 16 of the 21 squares.

<figure class="figure" id="fig-squares" data-draw="torch1/squares">
<figcaption>The dial is at 2. Each square is as wide as the guess is off.</figcaption>
</figure>

In code it is one line for each step. [](#video-loss) runs them. Look at how 21 small squares become one number.

<figure class="figure video" id="video-loss" data-video="pytorch-from-zero-1/loss">
<figcaption>The three elevator rides, with the dial at 2. One small square is 1 second wide and 1 second high.</figcaption>
</figure>

```python numbered
guess = w * floors
error = guess - seconds
square = error ** 2
loss = square.mean()

print(error)
print(square)
print(loss)
```

1. The three guesses, as before.
2. Guess minus stopwatch, for all three rides at once.
3. `** 2` means: multiply each number by itself.
4. `.mean()` adds the three squares up and divides by three.

<!-- -->

6. The errors,
7. their squares,
8. and the loss.

```text printed
tensor([-1., -2., -4.])
tensor([ 1.,  4., 16.])
tensor(7.)
```

**Say it:** the loss is one number for how wrong the model is. We square each miss, so that misses can’t cancel out and the big ones count the most.

## Turn it yourself

Now you are the training. Turn the dial in [](#fig-turn) until the loss is 0. Every setting that you visit leaves a dot in the picture of the loss.

<figure class="figure" id="fig-turn" data-demo="torch1:dial">
<div class="turn"><div class="knob" aria-hidden="true"><svg viewBox="-50 -50 100 100"><path transform="rotate(-135)" d="M0-43V-48"></path><text x="-41.0" y="41">0</text><path transform="rotate(-90)" d="M0-43V-48"></path><text x="-58.0" y="0">1</text><path transform="rotate(-45)" d="M0-43V-48"></path><text x="-41.0" y="-41">2</text><path transform="rotate(0)" d="M0-43V-48"></path><text x="0.0" y="-58">3</text><path transform="rotate(45)" d="M0-43V-48"></path><text x="41.0" y="-41">4</text><path transform="rotate(90)" d="M0-43V-48"></path><text x="58.0" y="0">5</text><path transform="rotate(135)" d="M0-43V-48"></path><text x="41.0" y="41">6</text><circle r="37"></circle><path class="hand" d="M0-4V-31" transform="rotate(-45)"></path></svg></div>
<div><p class="task">The dial stands at 2. We also tried 1, 3, 4 and 5.</p>
<p class="small">The model: guess = <b>2</b> × floors</p>
</div>
</div>
<div class="two"><div><p class="chart-title">Three rides, three guesses</p>
<p class="key"><span><i class="blue"></i>stopwatch</span><span><i class="green"></i>guess</span><span><i class="coral"></i>error, squared</span></p>
<div class="graph rides" aria-hidden="true"><span class="tick x" style="left:0%">0</span><span class="tick x" style="left:21.28%">1</span><span class="tick x" style="left:42.55%">2</span><span class="tick x" style="left:63.83%">3</span><span class="tick x" style="left:85.11%">4</span><u style="bottom:0%"></u><span class="tick y" style="bottom:0%">0</span><u style="bottom:24%"></u><span class="tick y" style="bottom:24%">6</span><u style="bottom:48%"></u><span class="tick y" style="bottom:48%">12</span><u style="bottom:72%"></u><span class="tick y" style="bottom:72%">18</span><u style="bottom:96%"></u><span class="tick y" style="bottom:96%">24</span><svg viewBox="0 0 100 100" preserveAspectRatio="none"><path class="model" d="M0 100L100 62.4"></path></svg><span class="off" style="left:21.28%;bottom:8%;height:4%"></span><span class="off" style="left:42.55%;bottom:16%;height:8%"></span><span class="off" style="left:85.11%;bottom:32%;height:16%"></span><span class="miss" style="left:21.28%;bottom:12%">−1</span><span class="miss" style="left:42.55%;bottom:24%">−2</span><span class="miss" style="left:85.11%;bottom:48%">−4</span><span class="side">seconds</span><span class="side under end">floors</span><span class="dot green" style="left:21.28%;bottom:8%"></span><span class="dot green" style="left:42.55%;bottom:16%"></span><span class="dot green" style="left:85.11%;bottom:32%"></span><span class="dot blue" style="left:21.28%;bottom:12%"></span><span class="dot blue" style="left:42.55%;bottom:24%"></span><span class="dot blue" style="left:85.11%;bottom:48%"></span></div>
</div>
<div><p class="chart-title">The loss at each setting you tried</p>
<p class="small">5 settings tried</p>
<div class="graph bowl" aria-hidden="true"><u style="bottom:0%"></u><span class="tick y" style="bottom:0%">0</span><u style="bottom:30.3%"></u><span class="tick y" style="bottom:30.3%">20</span><u style="bottom:60.61%"></u><span class="tick y" style="bottom:60.61%">40</span><u style="bottom:90.91%"></u><span class="tick y" style="bottom:90.91%">60</span><svg viewBox="0 0 100 100" preserveAspectRatio="none"><path class="drop" d="M33.33 100L33.33 89.39"></path><path class="dots tried" d="M16.67 57.58h.01M33.33 89.39h.01M50 100h.01M66.67 89.39h.01M83.33 57.58h.01"></path></svg><span class="dot now" style="left:33.33%;bottom:10.61%"></span><span class="value" style="left:33.33%;bottom:10.61%">7</span><span class="side">loss</span><span class="value old" style="left:16.67%;bottom:42.42%">28</span><span class="value old above" style="left:50.00%;bottom:0.00%">0</span><span class="value old" style="left:66.67%;bottom:10.61%">7</span><span class="value old" style="left:83.33%;bottom:42.42%">28</span></div>
<div class="scale"><span class="side under">dial</span><div class="numbers-under" aria-hidden="true"><span>0</span><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span><span>6</span></div>
</div>
</div>
</div>
<p class="look">Dial at 2: the loss is 7. At 1 and at 5 it is 28, at 4 it is 7 again, and at 3 it is 0. The dots lie in a bowl.</p>
<div class="table"><table><thead><tr><th scope="col">Floors</th><th scope="col">Guess</th><th scope="col">Stopwatch</th><th scope="col">Error</th><th scope="col">Squared</th></tr>
</thead>
<tbody><tr><th scope="row">1</th><td class="guess"><span>2 × 1 = </span>2 s</td><td>3 s</td><td class="wrong">−1 s</td><td class="wrong">1</td></tr>
<tr><th scope="row">2</th><td class="guess"><span>2 × 2 = </span>4 s</td><td>6 s</td><td class="wrong">−2 s</td><td class="wrong">4</td></tr>
<tr><th scope="row">4</th><td class="guess"><span>2 × 4 = </span>8 s</td><td>12 s</td><td class="wrong">−4 s</td><td class="wrong">16</td></tr>
</tbody>
<tfoot><tr><th colspan="2" scope="row">Their mean is the loss</th><td class="loss" colspan="3"><span>(1 + 4 + 16) ÷ 3 = </span>7</td></tr>
</tfoot>
</table></div>
<figcaption>Each ride is a pair of dots, and the pale square beside it is the error, squared. The loss is the mean of the three squares. In the second picture, every dot is a setting of the dial that somebody tried.</figcaption>
</figure>

What did you do? You turned the dial, looked at the loss, and turned again. When the loss went up, you went back. Your dots lie on a bowl, because the dial can be wrong in two ways, too low and too high. Its one lowest place is at 3, where the loss is 0.

Could the computer do it that way, too, and try every setting?

```python numbered
for w in range(7):
    guess = w * floors
    error = guess - seconds
    loss = (error ** 2).mean()
    print(w, loss.item())
```

1. `range(7)` counts from 0 to 6. Each number goes into `w`, and the four pushed-in lines run with it.
2. Guess.
3. Compare.
4. Square and average, this time in one line.
5. Print the dial and its loss. `.item()` takes a single number out of its tensor.

```text printed
0 63.0
1 28.0
2 7.0
3 0.0
4 7.0
5 28.0
6 63.0
```

The dial at 3 wins, after seven tries. But a second dial would make it 49 tries, because each setting of the first has to meet each setting of the second. Ten dials make 282 million. The small model that reads handwritten digits in the next post has about 25,000 dials, and a large chat model has hundreds of billions. We can’t try our way there. We need something that says which way to turn, and how far.

**Say it:** with one dial you can try every setting. With thousands of dials you can’t, so the model has to feel its way.

<h2 class="bare">First stop</h2>

You can now say what a model is, what training changes in it, and how we measure how wrong it is. Stop here for today if you like. Try these out loud before you open them.

<details class="qa"><summary>What is a weight?</summary><p>A number inside the model that decides what comes out, like the setting of a dial. Training turns it. Nobody types in the right value.</p></details>
<details class="qa"><summary>Why do we square the errors before we average them?</summary><p>So that a guess that is too high can’t cancel out one that is too low. And so that one big miss counts for more than several small ones.</p></details>
<details class="qa"><summary>What is the difference between an error and the loss?</summary><p>An error belongs to one ride, and it can be below 0. The loss belongs to the whole model, and this one can’t, because squares are never below 0.</p></details>

<h2 class="bare part">Part 2: Downhill</h2>

You could see the whole bowl. A model can’t. How does it know which way to turn?

## Which way is down?

You stand on a hillside with your eyes covered, and you want to get down into the valley. You can’t see it. But you can put one foot a little way ahead and feel whether the ground there is lower. That is enough to know which way to go.

We do the same with the dial. It stands at 2, where the loss is 7.

1. **Turn it by a tiny bit**, from 2 to 2.01.
2. **Measure again.** The guesses are 2.01, 4.02 and 8.04 now, so each is a little less wrong. The loss is 6.861.
3. **Compare.** It fell by 0.139.
4. **Divide by how far you turned:** 0.139 ÷ 0.01 = 13.9. If the ground went on like this, the loss would fall by about 14 for one whole mark on the dial. (It can’t, because the loss is only 7. The bowl gets flatter on the way down. The 14 says how steep it is here, at 2.)

It fell, so we write it with a minus: −13.9. This number is the **slope**: how much the loss moves when the weight moves.

We call these four steps a **test turn**. It only feels the ground, and then the dial goes back to 2. The nudge, the move that really changes the model, comes in the next section.

The slope tells us two things, and [](#fig-slope) shows both. Its sign says which way to turn. At 2 it is minus, so the loss falls when the dial goes up: turn it up. At 4 it is plus, so the loss grows when the dial goes up: turn it down. Its size says how steep it is here. At 3 it is 0. The ground is flat, and we have arrived.

<figure class="figure" id="fig-slope" data-draw="torch1/slope">
<figcaption>The loss for each setting of the dial, and somebody who feels the ground in three places. The red lines show how steep it is there.</figcaption>
</figure>

The usual name for the slope is **gradient**. We keep saying slope, but PyTorch says `grad`.

```python numbered
def loss_at(w):
    error = w * floors - seconds
    return (error ** 2).mean()

before = loss_at(2.0)
after = loss_at(2.01)
print(before, after)
print((after - before) / 0.01)
```

1. `def` makes a small tool of our own. We call it `loss_at`, and it needs to be told a setting of the dial.
2. It works out the three errors for that setting,
3. and hands back the loss.

<!-- -->

5. The loss where we stand.
6. The loss a tiny bit further on.
7. Show both.
8. How much it changed, divided by how far we turned.

```text printed
tensor(7.) tensor(6.8607)
tensor(-13.9300)
```

There is also a way to get the slope without a test turn, and it is exact. For each ride, take **twice the error, times what went in**:

1. 1 floor, error −1: 2 × (−1) × 1 = −2
2. 2 floors, error −2: 2 × (−2) × 2 = −8
3. 4 floors, error −4: 2 × (−4) × 4 = −32

The average of −2, −8 and −32 is −14. Why does it matter what went in? Because the dial multiplies it. Turn the dial by the same bit, and the guess for 4 floors moves four times as far as the guess for 1 floor.

<details class="numbers"><summary>For the curious: where the 2 and the floors come from</summary>

Take the ride of 4 floors, whose error is −4. Turn the dial up by a tiny bit that we call *h*. The guess grows by 4 × *h*, and so does the error. The new square is

(−4 + 4*h*)²<br>= (−4)² + 2 × (−4) × 4*h* + (4*h*)²

The first piece is the old square. The rest is the change. Divide it by *h*, because the slope is the change for each bit of turning:

2 × (−4) × 4 + 16*h*

When *h* gets tiny, the second piece vanishes, and twice the error times the floors is left: −32. With *h* at 0.01, a little of it is still there. That is why the test turn gave −13.93 and not −14.

</details>

**Say it:** the slope says what happens to the loss if I turn the dial up a little. Minus means it gets better, so I turn up. Plus means I turn down.

## One step, and then another

How far do we turn? We take a small part of the slope, here 0.05 of it. The slope says which way the loss grows, and we want the other way, so we subtract:

**new dial = dial − 0.05 × slope**

1. The dial is at 2 and the slope is −14. 0.05 of it is −0.7, and taking away a minus means adding. The new dial is 2 + 0.7 = 2.7.
2. At 2.7 we feel again. The errors are only −0.3, −0.6 and −1.2 now, so the slope is −4.2. The new dial is 2.7 + 0.21 = 2.91.
3. At 2.91 the slope is −1.26. The new dial is 2.973.
4. The next step brings it to 2.992,
5. and the one after that to 2.998.

This is **gradient descent**: feel the slope, take a small step downhill, and do it again. The 0.05 is the **learning rate**: it says how big the nudges are.

[](#fig-steps) has the five steps one under the other. They get shorter by themselves, although the 0.05 never changes. Closer to the bottom the bowl is flatter, so the slope is smaller, and so is the nudge.

<figure class="figure" id="fig-steps" data-draw="torch1/steps">
<figcaption>Five steps from 2. The violet bars show how far the dial moves each time.</figcaption>
</figure>

[](#video-descent) runs the same five steps in code. Look at line 7, the nudge. You have done every sum in it by hand.

<figure class="figure video" id="video-descent" data-video="pytorch-from-zero-1/descent">
<figcaption>The three elevator rides again. The dial starts at 2 and the learning rate is 0.05. From round three on, a magnifying glass shows the last bit of the way. It makes everything bigger, but not steeper.</figcaption>
</figure>

```python numbered
w = 2.0
for step in range(5):
    guess = w * floors
    error = guess - seconds
    loss = (error ** 2).mean()
    slope = (2 * error * floors).mean()
    w = w - 0.05 * slope
    print(f"loss {loss:.4f} new w {w:.4f}")
```

1. Start with a wrong dial.
2. Do the pushed-in lines five times. Each round is one step.
3. Guess.
4. Compare with the stopwatch,
5. and boil the errors down to one number, the loss.
6. Work out the slope: twice the error times what went in, then the average.
7. Nudge. The old `w` is used on the right, and the new one goes back into `w`.
8. Print both. The `f` lets us put numbers into the text, and `:.4f` means four places after the point.

```text printed
loss 7.0000 new w 2.7000
loss 0.6300 new w 2.9100
loss 0.0567 new w 2.9730
loss 0.0051 new w 2.9919
loss 0.0005 new w 2.9976
```

(In each row the loss is from before the nudge, and the dial from after it.) After five steps the dial is almost exactly at 3, and nobody told it that number. Now the test: 7 floors × 2.9976 = 20.98 seconds. You said 21.

Going through all the examples once is called an **epoch**. Here each step looks at all three rides, so five steps are five epochs.

**Say it:** feel which way is down, take a small step, and feel again. Near the bottom the steps get small by themselves.

## How big should a step be?

We picked 0.05. What if we had picked something else? Guess first: does a learning rate three times as large get there three times as fast?

In [](#fig-roll) press “One step” a few times and watch the jumps, then press “Twenty steps”. After that, choose another learning rate and do the same.

<figure class="figure" id="fig-roll" data-demo="torch1:roll">
<p class="task">Three of the six learning rates bring the dial to 3.</p>
<div class="settings"><span class="name">Learning rate<span>and the dial after 20 steps</span></span><div class="rates"><div><b>0.002</b><span>?</span></div>
<div><b>0.02</b><span>?</span></div>
<div aria-current="true"><b>0.05</b><span>?</span></div>
<div><b>0.1</b><span>?</span></div>
<div><b>0.14</b><span>?</span></div>
<div><b>0.15</b><span>?</span></div>
</div>
</div>
<div class="board"><div class="graph slopes" aria-hidden="true"><span class="tick x" style="left:10%">2</span><span class="tick x" style="left:30%">2.5</span><span class="tick x" style="left:50%">3</span><span class="tick x" style="left:70%">3.5</span><span class="tick x" style="left:90%">4</span><u style="bottom:0%"></u><span class="tick y" style="bottom:0%">0</span><u style="bottom:45.71%"></u><span class="tick y" style="bottom:45.71%">5</span><u style="bottom:91.43%"></u><span class="tick y" style="bottom:91.43%">10</span><svg viewBox="0 0 100 100" preserveAspectRatio="none"><path class="curve" d="M0 0L2.08 8.16L4.17 15.97L6.25 23.44L8.33 30.56L10.42 37.33L12.5 43.75L14.58 49.83L16.67 55.56L18.75 60.94L20.83 65.97L22.92 70.66L25 75L27.08 78.99L29.17 82.64L31.25 85.94L33.33 88.89L35.42 91.49L37.5 93.75L39.58 95.66L41.67 97.22L43.75 98.44L45.83 99.31L47.92 99.83L50 100L52.08 99.83L54.17 99.31L56.25 98.44L58.33 97.22L60.42 95.66L62.5 93.75L64.58 91.49L66.67 88.89L68.75 85.94L70.83 82.64L72.92 78.99L75 75L77.08 70.66L79.17 65.97L81.25 60.94L83.33 55.56L85.42 49.83L87.5 43.75L89.58 37.33L91.67 30.56L93.75 23.44L95.83 15.97L97.92 8.16L100 0"></path><path class="goal" d="M50 100L50 0"></path><path class="tangent" d="M43.5 99.95L56.3 100.05"></path><path class="trail" d="M10 36L38 94.24L46.4 99.48L48.92 99.95L49.68 100L49.9 100L49.9 100"></path><path class="dots tried" d="M10 36h.01M38 94.24h.01M46.4 99.48h.01M48.92 99.95h.01M49.68 100h.01M49.9 100h.01"></path></svg><span class="dot now" style="left:49.9%;bottom:0%"></span><span class="side">loss</span><span class="side under">dial</span><span class="goal-at">goal: 3</span></div>
<ol class="after" aria-label="The dial after each step"><li style="--near:0.00;--far:0.00"><span>start</span><b>2.000</b></li>
<li style="--near:0.50;--far:0.00"><span>1</span><b>2.700</b></li>
<li style="--near:0.85;--far:0.00"><span>2</span><b>2.910</b></li>
<li style="--near:0.95;--far:0.00"><span>3</span><b>2.973</b></li>
<li style="--near:0.99;--far:0.00"><span>4</span><b>2.992</b></li>
<li class="now" style="--near:1.00;--far:0.00"><span>5</span><b>2.998</b></li>
<li class="later" aria-hidden="true"><span>6</span></li>
<li class="later" aria-hidden="true"><span>7</span></li>
<li class="later" aria-hidden="true"><span>8</span></li>
<li class="later" aria-hidden="true"><span>9</span></li>
<li class="later" aria-hidden="true"><span>10</span></li>
<li class="later" aria-hidden="true"><span>11</span></li>
<li class="later" aria-hidden="true"><span>12</span></li>
<li class="later" aria-hidden="true"><span>13</span></li>
<li class="later" aria-hidden="true"><span>14</span></li>
<li class="later" aria-hidden="true"><span>15</span></li>
<li class="later" aria-hidden="true"><span>16</span></li>
<li class="later" aria-hidden="true"><span>17</span></li>
<li class="later" aria-hidden="true"><span>18</span></li>
<li class="later" aria-hidden="true"><span>19</span></li>
<li class="later" aria-hidden="true"><span>20</span></li>
</ol>
</div>
<p class="sum"><span class="violet"><b>2.992</b><span>dial</span></span><i>−</i><span class="amber"><b>0.05</b><span>learning rate</span></span><i>×</i><span class="coral"><b>(−0.113)</b><span>slope</span></span><i>=</i><span class="violet"><b>2.998</b><span>new dial</span></span></p>
<p class="look">With 0.05, the first five steps take the dial from 2 to 2.998. The steps get smaller by themselves, because the bowl gets flatter.</p>
<figcaption>The ball starts with the dial at 2. The short dark line on it is the slope. The table holds the dial after each step, greener the closer it is to 3 and redder the further away.</figcaption>
</figure>

At 0.002 the dial creeps. It would need 163 steps to come within 0.01 of the goal, where 0.05 needs four. At 0.1 it steps over the goal to 3.4, then back to 2.84, and settles. At 0.14 it jumps from side to side and comes only a little closer each time.

And three times 0.05? That is 0.15, and it never arrives. At 2 the slope is −14, and 0.15 × 14 is 2.1, so the dial lands on 4.1. That is further from the goal than before, and the bowl is steeper there. So the next jump is longer and lands on 1.79, further away still. For this bowl the edge is at 0.143. There the first step is 0.143 × 14 = 2, twice the way to the goal, so the dial would jump between 2 and 4 forever.

One day you will train something and the loss will climb, or turn into `nan`. That is short for “not a number”. The computer writes it when a sum has no answer, mostly because the numbers have grown too large. Suspect the learning rate first. Make it ten times smaller and try again.

**Say it:** small steps take forever. Big steps jump over the goal, and if they are too big, each jump makes the next one worse.

## The doors take time too

So far you started the stopwatch when the elevator began to move. The next day you start it when you press the button, so the doors count as well. 1 floor now takes 5 seconds, 2 floors take 8, and 4 floors take 14. Compare with the day before: 5 is 3 + 2, 8 is 6 + 2, and 14 is 12 + 2. Every ride takes 2 seconds longer, and those are the doors. Can our model learn this?

It can’t. The dial comes to rest at 3.67, and the loss stays at 0.89 however long we train. The model says 3.7, 7.3 and 14.7 seconds: too little for the short rides and too much for the long one. For a ride of 0 floors it says 0 seconds, and no dial can change that, because 0 times anything is 0. But the doors take 2 seconds even then.

So we give the box a second dial. It isn’t multiplied with anything, only added at the end:

**guess = w × floors + b**

With `w` at 3 and `b` at 2, a ride of 4 floors takes 3 × 4 + 2 = 14 seconds, which is right, and so are the others. The added number is called the **bias**. It is a weight too, because training sets it. [](#fig-lines) compares the two models.

<figure class="figure" id="fig-lines" data-draw="torch1/twoLines">
<figcaption>The dots are the three rides, timed from the button. Each line is everything that one model can say, and red marks what it misses.</figcaption>
</figure>

How do we train two dials? Each one gets its own slope. We ask what the loss does when this one turns and the other stands still. Both start at 0, so all three guesses are 0, and the errors are −5, −8 and −14.

- **The slope for `w`** is twice the error times the floors, as before: −10, −32 and −112. The average is −51.3.
- **The slope for `b`** is twice the error, and that is all, because `b` isn’t multiplied with anything: −10, −16 and −28. The average is −18.

Then both are nudged at the same moment. `w` goes to 0.05 × 51.3 = 2.57, and `b` to 0.05 × 18 = 0.9. That one step brings the loss from 95 down to 4.7.

The loop from before gets one more line for the slope of `b` and one for its nudge. `range(1, 201)` counts from 1 to 200, and the last three lines print six of these steps.

```python
seconds = torch.tensor([5., 8., 14.])
w, b = 0.0, 0.0
for step in range(1, 201):
    guess = w * floors + b
    error = guess - seconds
    loss = (error ** 2).mean()
    slope_w = (2 * error * floors).mean()
    slope_b = (2 * error).mean()
    w = w - 0.05 * slope_w
    b = b - 0.05 * slope_b
    if step in [1, 2, 10, 50, 100, 200]:
        print(step, f"loss {loss:.4f}",
              f"w {w:.2f} b {b:.2f}")
```

```text printed
1 loss 95.0000 w 2.57 b 0.90
2 loss 4.7489 w 3.13 b 1.11
10 loss 0.1170 w 3.24 b 1.29
50 loss 0.0233 w 3.11 b 1.68
100 loss 0.0031 w 3.04 b 1.88
200 loss 0.0001 w 3.01 b 1.98
```

It works, but look at the pace. After two steps `w` is close, and then it takes nearly 200 more to bring `b` from 1.1 to 2. [](#fig-valley) shows why. With two dials the loss is a landscape. Each spot in it is one setting of the two, and the height is the loss. The second picture shows the same landscape from above, like a hiking map. Each thin line joins spots with the same loss, so where the lines are close together, the ground is steep.

<figure class="figure" id="fig-valley" data-draw="torch1/valley">
<figcaption>The real path of the 200 steps in violet, from both dials at 0. The numbers on the thin lines are the loss there.</figcaption>
</figure>

The first steps go straight down the steep side. Then the path turns and follows the floor of a long valley. There `w` is a little too high and `b` a little too low, and each makes up for most of the other. So the floor is nearly level, the slopes are small, and so are the steps.

A model with a billion weights has a landscape with a billion directions. Nobody can draw it, and it has more than one valley. Training finds a good place there, not always the best one.

**Say it:** every dial has a slope of its own: what the loss does when only this dial turns. Work out all the slopes, then turn all the dials a little. It is the same for two dials and for a billion.

<h2 class="bare">Second stop</h2>

You can now explain **gradient descent**, the way every chat model has learned. Three questions before you go on:

<details class="qa"><summary>The slope at a weight is +6. Should the weight go up or down?</summary><p>Down. Plus means that the loss grows when the weight goes up. So we go the other way.</p></details>
<details class="qa"><summary>You train a model and the loss goes 5, 9, 40, 700. What is the first thing to change?</summary><p>The learning rate. It is too big: each step jumps over the goal and lands further away. Make it ten times smaller.</p></details>
<details class="qa"><summary>Weight and slope are both numbers, and there is one of each for every dial. What is the difference?</summary><p>The weight is part of the model. It stays when training is over, and the model uses it for every guess. The slope only says which way to turn the weight next. After the nudge it has done its job.</p></details>

<h2 class="bare part">Part 3: Who is to blame?</h2>

We found two slopes by thinking. What if a number goes through a thousand sums before it becomes a guess?

## A chain of small steps

Three cogwheels stand in a row. When the first turns once, the second turns 2 times. When the second turns once, the third turns 5 times. You turn the first one once. How many times does the third one turn?

Ten. You multiplied along the chain, 2 × 5. You only had to know how each wheel moves the next.

A model is a chain of the same kind. Take one ride of 4 floors that took 14 seconds, with `w` at 2 and `b` at 1. Picture each small sum as a box of its own. **Forward**, from box to box:

1. **Times:** 2 × 4 = 8.
2. **Plus:** 8 + 1 = 9. This is the guess.
3. **Minus:** 9 − 14 = −5. This is the error.
4. **Square:** (−5) × (−5) = 25. This is the loss.

The loss is 25. What would it do if we turned `w` a little? And `b`? To find out, we go **back** through the same four boxes, from the last to the first.

The number that we carry back is called **blame**. It isn’t a share of the 25. It says how far the loss moves when this part moves. A blame of −10 means: if this part goes up by 0.01, the loss goes down by 0.1, which is 10 times as far.

At each box we ask only one thing: if the number that came in moves by a tiny bit, how many times as far does the result move? That is the slope of the box.

1. **Start** at the loss with a 1. (If the loss moves by 1, the loss moves by 1.)
2. **Square:** −5 came into this box. Try −4.99. Its square is 24.9, so the number moved up by 0.01 and the loss fell by 0.1. The slope of this box is −10, twice what came in. (It is the “twice the error” from Part 2.) So 1 × (−10) = −10 goes on.
3. **Minus:** if the guess moves, the error moves exactly as far. The slope of this box is 1, so the −10 is passed on as it is.
4. **Plus:** the same is true for both numbers that came in, the 8 and `b`. So `b` gets −10, and another −10 goes on to the times.
5. **Times:** `w` was multiplied by 4, so when `w` moves, the result moves 4 times as far. `w` gets −10 × 4 = −40.

What arrives at a weight is its slope: −40 for `w` and −10 for `b`. Both are below 0, so both dials should go up, and `w` counts four times as much. The rule is the same at every box:

**blame that comes in × the slope of the box = blame that goes out**

This way of finding all the slopes is **backpropagation**, and multiplying along a chain is the **chain rule**. [](#fig-blame) has the whole trip, there and back.

<figure class="figure" id="fig-blame" data-draw="torch1/blame">
<figcaption>One ride: 4 floors in 14 seconds. The red arrows are the way back. The red number under each dial is its slope.</figcaption>
</figure>

Is it right? A test turn agrees, as in Part 2. With `w` at 2.01 the loss is 24.602, so it fell by 0.398. And 0.398 ÷ 0.01 = 39.8, very close to 40.

[](#fig-chain) lets you set the four numbers yourself. First go through the chain once. Then try to find a setting where `w` gets no blame at all. (The answer is folded up under the figure.)

<figure class="figure" id="fig-chain" data-demo="torch1:chain">
<p class="task">Forward to the loss, and back to the weights: w has the blame −40, b has −10.</p>
<p class="key"><span><i class="green"></i>guess</span><span><i class="coral"></i>error, loss and blame</span><span><i class="amber"></i>slope of a box</span></p>
<div class="road" role="img" aria-label="A chain of four boxes: times, plus, minus, square. Forward: 2 × 4 = 8, 8 + 1 = 9, 9 − 14 = −5, the square of −5 is 25. Back: the error has the blame −10, the guess −10, the weight b −10, the weight w −40."><div class="node data x there" style="--i:1"><span class="front"><small>floors</small><b>4</b></span><span class="back"><b></b></span></div>
<div class="wires along" style="--i:2"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="node step times back now" style="--i:3"><span class="front"><small>times</small><b class="sign">×</b></span><span class="back"><b>× 4</b></span></div>
<div class="node aside weight w there back" style="--i:3"><span class="front"><small>weight w</small><b>2</b></span><span class="back"><b>−40</b></span></div>
<div class="wires across" style="--i:3"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="wires along" style="--i:4"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="node made product there back" style="--i:5"><span class="front"><small>w × floors</small><b>8</b></span><span class="back"><b>−10</b></span></div>
<div class="wires along" style="--i:6"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="node step plus back" style="--i:7"><span class="front"><small>plus</small><b class="sign">+</b></span><span class="back"><b>× 1</b></span></div>
<div class="node aside weight b there back" style="--i:7"><span class="front"><small>weight b</small><b>1</b></span><span class="back"><b>−10</b></span></div>
<div class="wires across" style="--i:7"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="wires along" style="--i:8"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="node made guess there back" style="--i:9"><span class="front"><small>guess</small><b>9</b></span><span class="back"><b>−10</b></span></div>
<div class="wires along" style="--i:10"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="node step minus back" style="--i:11"><span class="front"><small>minus</small><b class="sign">−</b></span><span class="back"><b>× 1</b></span></div>
<div class="node aside clock y there" style="--i:11"><span class="front"><small>stopwatch</small><b>14</b></span><span class="back"><b></b></span></div>
<div class="wires across" style="--i:11"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="wires along" style="--i:12"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="node made wrong error there back" style="--i:13"><span class="front"><small>error</small><b>−5</b></span><span class="back"><b>−10</b></span></div>
<div class="wires along" style="--i:14"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="node step square back" style="--i:15"><span class="front"><small>square</small><b class="sign">( )²</b></span><span class="back"><b>× −10</b></span></div>
<div class="wires along" style="--i:16"><i class="front on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i><i class="back on"><svg viewBox="0 0 20 10"><path d="M1 5h17M13.5 1l4.5 4-4.5 4"></path></svg></i></div>
<div class="node made wrong loss there back" style="--i:17"><span class="front"><small>loss</small><b>25</b></span><span class="back"><b>1</b></span></div>
</div>
<p class="sum"><span class="coral"><b>−10</b><span>blame that comes in</span></span><i>×</i><span class="amber"><b>4</b><span>slope of the box: the floors</span></span><i>=</i><span class="coral"><b>−40</b><span>blame of w</span></span></p>
<p class="look"><b>Back through “times”.</b> If w goes up by 0.01, the result goes up by 0.04, because 4 floors come in. So the slope is 4, and w has its blame: −40. The floors get none: they are data, and nobody turns them.</p>
<figcaption>One ride of 4 floors in 14 seconds. The first half of each box is the way forward, the second half the way back. The way back starts with a 1 at the loss.</figcaption>
</figure>

<details class="qa"><summary>Where does <code>w</code> get no blame?</summary><p>Wherever the guess is exactly right, such as <code>w</code> at 3 and <code>b</code> at 2 for our ride. Then the error is 0, the square sends back twice 0, and nothing is left to pass on.</p></details>

**Why go backwards, if test turns work too?** Because each weight needs a test turn of its own, and each test turn is a full run of the model. We tried it on the small model that reads digits in the next post. It has 25,450 weights, still untrained, and we gave it 64 made-up pictures. One test turn for each weight took 25,451 runs, one of them to compare with, and about two seconds. One trip forward and back gave the same slopes in less than a thousandth of a second. In our tests that trip took two to four times as long as the way forward alone.

**What if a number is used twice?** Then it gets blame from both places, and the two are added up. The smallest case is `w × w` with `w` at 3, in [](#fig-twice). The first `w` was multiplied by 3, so it gets 3. The second gets 3 as well, and that makes 6.

<figure class="figure" id="fig-twice" data-draw="torch1/twice">
<figcaption>One dial, used in two places. Both send blame back to it.</figcaption>
</figure>

**Say it:** start at the loss and walk back through the sums. At each one, ask how much it moves the next, and multiply. One walk back tells every dial which way to turn, and how much it counts.

## PyTorch keeps track for you

You will never have to do that by hand again. While PyTorch computes, it keeps a sheet of paper beside it and writes down each step: what was done, and with which numbers. When you call `backward()`, it walks through that list from the end to the start and carries the blame back. This is **autograd**, short for automatic gradient.

[](#video-autograd) runs the same ride with the same numbers. The chain is written down as the code runs, and then it is walked back. PyTorch keeps the slope of each weight beside it, in a place called `.grad`, and the video draws that place as a bucket.

<figure class="figure video" id="video-autograd" data-video="pytorch-from-zero-1/autograd">
<figcaption>One ride of 4 floors in 14 seconds, with <code>w</code> at 2 and <code>b</code> at 1.</figcaption>
</figure>

```python numbered
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

guess = w * 4 + b
error = guess - 14
loss = error ** 2
print(loss)

loss.backward()
print(w.grad, b.grad)
```

1. The dial `w`, at 2. `requires_grad=True` means: watch this number, I will want its slope.
2. The dial `b`, at 1, watched as well.

<!-- -->

4. Two steps, a times and a plus. Both go onto the paper.
5. The minus.
6. The square.
7. Print the loss. The word behind it, `PowBackward0`, is the last entry on the paper: a power, here the square.

<!-- -->

9. Walk back from the loss to the start. Each watched number gets its slope, in its `.grad`.
10. Print the two slopes.

```text printed
tensor(25., grad_fn=<PowBackward0>)
tensor(-40.) tensor(-10.)
```

−40 and −10, as by hand.

The paper takes memory, because the way back needs numbers from the way forward: here the 4 that `w` was multiplied by, and the −5 that was squared. When you only want an answer from a finished model, you write `with torch.inference_mode():` above the lines. Then PyTorch puts the paper away and keeps nothing.

**Say it:** PyTorch writes down every step while it computes. Then it reads the list backwards and tells every weight its slope.

<details class="numbers"><summary>For the curious: build your own autograd in 21 lines</summary>

This is a number that remembers where it came from. It can only add and multiply, but that is enough for our ride.

```python
class Value:
    def __init__(self, number, paper=()):
        self.number = number
        self.grad = 0.0
        self.paper = paper

    def __add__(self, other):
        total = self.number + other.number
        paper = [(self, 1.0), (other, 1.0)]
        return Value(total, paper)

    def __mul__(self, other):
        total = self.number * other.number
        paper = [(self, other.number),
                 (other, self.number)]
        return Value(total, paper)

    def backward(self, blame=1.0):
        self.grad += blame
        for value, slope in self.paper:
            value.backward(blame * slope)
```

`__init__` runs when a new number is made. It keeps the number, a slope that starts at 0, and the sheet of paper: a list of the numbers it was made from. Python runs `__add__` when it sees a `+`, and `__mul__` when it sees a `*`. Both do the sum, and write each of the two numbers with its slope on the paper. For a plus that slope is 1, for a times it is the other number. `backward` collects the blame that comes in, multiplies it by each slope on the paper, and passes it on until the paper is empty.

Now our ride. There is no minus, so we add −14. There is no square, so we multiply the error by itself.

```python
w, b = Value(2.0), Value(1.0)
error = w * Value(4.0) + b + Value(-14.0)
loss = error * error
loss.backward()
print(loss.number, w.grad, b.grad)
```

```text printed
25.0 -40.0 -10.0
```

The error is used twice here, and each use sends −5 back. Together that is the −10 of the square. The notebook compares this small class with PyTorch on 100 random chains, and all the slopes agree. But ours works harder. It ran `backward` twice for the error, and twice for everything before it. With 20 sums in a row that each use the last result twice, that makes two million runs. PyTorch waits until all the blame for a number has come in, and passes it on once.

</details>

## The slope that piles up

PyTorch can now find the slopes in our training loop, too. This is the loop with the doors again. Keep an eye on line 6. It looks harmless, and in a moment we leave it out.

```python numbered
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
for step in range(200):
    guess = w * floors + b
    loss = ((guess - seconds) ** 2).mean()
    w.grad, b.grad = None, None
    loss.backward()
    with torch.no_grad():
        w -= 0.05 * w.grad
        b -= 0.05 * b.grad
```

1. The dial `w`, watched.
2. The dial `b`, watched.
3. 200 rounds.
4. Guess.
5. Measure.
6. Throw away the slopes of the last round. `None` means “nothing here”.
7. Go back and find the new slopes.
8. Put the paper away for a moment. The nudge is a sum too, but it isn’t part of the model. Without this line, PyTorch stops with an error. (`no_grad` is for a short break in the middle of training. `inference_mode`, from the last section, is for a finished model.)
9. Nudge `w`. `w -= …` changes the dial itself, so it stays watched. (`w = w - …` would put a new number in its place, and nobody watches that one.)
10. Nudge `b`.

After the loop, the two dials stand here (the line that prints them is in the notebook):

```text printed
w 3.01 b 1.98
```

The same two numbers as before. And what does line 6 protect us from? First the smallest case, without any training: our one ride of 4 floors, with `b` written in as 1. We go back twice, and `w` doesn’t move in between. Guess first: what is the second number?

```python
w = torch.tensor(2.0, requires_grad=True)

for turn in range(2):
    loss = (w * 4 + 1 - 14) ** 2
    loss.backward()
    print(w.grad)
```

```text printed
tensor(-40.)
tensor(-80.)
```

The slope is still −40. But `backward()` doesn’t replace what is in `.grad`. It adds to it, like water into a bucket that nobody empties.

Now with training. To see it clearly we go back to the first three rides and their one dial, which belongs at 3. [](#video-pile) runs that loop without the line that empties the bucket. Look at the bucket, and at the dial.

<figure class="figure video" id="video-pile" data-video="pytorch-from-zero-1/pile">
<figcaption>The dial belongs at 3. The learning rate is 0.05.</figcaption>
</figure>

<details class="numbers"><summary>The code of this video, and what it prints</summary>

First put the old times back: `seconds = torch.tensor([3., 6., 12.])`.

```python
w = torch.tensor(2.0, requires_grad=True)
for step in range(12):
    guess = w * floors
    loss = ((guess - seconds) ** 2).mean()
    # w.grad = None is missing here
    loss.backward()
    with torch.no_grad():
        w -= 0.05 * w.grad
    print(f"{w:.2f}", end="  ")
```

```text printed
2.70  3.61  4.09  3.81  2.96  2.14  1.92  2.46  3.37  4.03  3.97  3.22
```

`end="  "` keeps the numbers on one line.

</details>

**This is the number that could fool you.** No error appears. After five steps the dial stands at 2.96 and the loss is 0.01. If you look at that moment, everything seems fine. But the dial doesn’t stay there. It swings between 1.9 and 4.1, and it was still swinging after 10,000 steps.

[](#fig-pile) has the first 30 steps. Look at the third one, marked in yellow. It starts with the dial at 3.61, already past the goal. The new slope of +8.5 says turn back. But −14 and −4.2 are still in the bucket, so the sum is −9.7, and the dial is pushed further up.

<figure class="figure" id="fig-pile" data-draw="torch1/pile">
<figcaption>The first three rides, 30 steps from 2 with a learning rate of 0.05. Above, the dial with and without emptying the bucket. Below, what is in the bucket when nobody empties it.</figcaption>
</figure>

The loop with the doors does the same. Without its line 6, `w` swings between about −1 and 7. So the habit to take away is: look at the whole curve of the loss, not at one good moment.

Why does PyTorch add at all? It is the rule from before: blame from two places is added up. That holds for two trips back as well, for example when your examples don’t fit into memory and you send them through in two halves. PyTorch can’t know when you are done collecting, so you have to say it.

**Say it:** PyTorch collects the slopes in a bucket and never empties it by itself. So empty it before every trip back, or the old slopes keep pushing.

<h2 class="bare">Third stop</h2>

You can now explain **backpropagation**, the way back through the sums that makes large models possible. Three questions:

<details class="qa"><summary>Why does PyTorch find the slopes from back to front, and not with a test turn for each weight?</summary><p>Each test turn needs a full run of the model, and there would be one for each weight. One trip back gives the slopes of all the weights together, in about the time of a few runs.</p></details>
<details class="qa"><summary>Your loss goes down, then up, then down again, and no error appears. What did you probably forget?</summary><p>To empty <code>.grad</code>. The old slopes are still in it, so the weight is pushed on when it should rest. (A learning rate that is too big can look similar.)</p></details>
<details class="qa"><summary>A weight has the blame −10. What does that tell you?</summary><p>If the weight goes up a little, the loss goes down, about ten times as far. So the weight should go up.</p></details>

<h2 class="bare part">Part 4: The PyTorch way</h2>

You have written a model, a loss and a nudge yourself. From now on PyTorch brings them ready-made.

## Three ready-made parts

[](#table-parts) puts our own lines beside the parts that take their place.

| What we wrote by hand | The part from PyTorch | What it keeps inside |
| --- | --- | --- |
| `w * floors + b` | `nn.Linear(1, 1)` | The weight and the bias. They start at random |
| `((guess - seconds) ** 2).mean()` | `nn.MSELoss()` | Nothing. It only compares |
| `w -= 0.05 * w.grad`, the same for `b`, and emptying `.grad` | `torch.optim.SGD(…)` | Which weights to nudge, and the learning rate |

*Table: Three parts that every training program needs. {#table-parts .stack}*

The last one is the **optimizer**: the part that nudges the weights. (SGD is short for stochastic gradient descent. Stochastic means that chance plays a part: often each step looks at only a few examples, picked at random.)

```python numbered
from torch import nn

floors = torch.tensor([[1.], [2.], [4.]])
seconds = torch.tensor([[5.], [8.], [14.]])

torch.manual_seed(0)
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.05)
```

1. `nn` is PyTorch’s shelf of ready-made parts. (The letters stand for **neural network**, the usual name for a model that is made of many such small sums.)

<!-- -->

3. The floors again, with more brackets. It is a table now: one row for each ride, and one column for each thing we know about it. We know only one thing, the floors, so the shape is `[3, 1]`.
4. The seconds in the same form, timed from the button.

<!-- -->

6. The weights start at random. This line makes the random numbers come out the same every time, so you get what we got.
7. The model: one number in, one number out. So it has one weight and one bias. (It is called linear because all its guesses lie on one straight line, as in [](#fig-lines).)
8. The loss.
9. The optimizer. It goes over two lines only because it is long.
10. `model.parameters()` hands it all the weights of the model. `lr` is the learning rate.

From here on, every training program in this series has the same three steps: **1. the model, 2. the loss and the optimizer, 3. the five lines** that come in the next section.

### The shape that fools you

Why all those brackets, and not a plain list of answers? Let’s try it, with three perfect guesses. The loss should be 0.

```python
guess = torch.tensor([[5.], [8.], [14.]])
answers = torch.tensor([5., 8., 14.])
error = guess - answers

print(guess.shape, answers.shape)
print(error)
print((error ** 2).mean())
```

```text printed
torch.Size([3, 1]) torch.Size([3])
tensor([[ 0., -3., -9.],
        [ 3.,  0., -6.],
        [ 9.,  6.,  0.]])
tensor(28.)
```

A table met a list, and PyTorch compared every guess with every answer, as [](#fig-trap) shows. That makes nine errors where there should be three. Six of them compare a guess with the answer for another ride, and they turn a perfect loss into 28. `nn.MSELoss` says 28 too, and adds a warning that is easy to miss. So print both shapes once before you train. (Stretching a tensor to fit another one is called **broadcasting**. It is handy when you mean it.)

<figure class="figure" id="fig-trap" data-draw="torch1/trap">
<figcaption>The same three perfect guesses, compared in two ways. Red marks the errors that nobody made.</figcaption>
</figure>

**Say it:** the model guesses, the loss says how wrong it is, and the optimizer turns the weights. PyTorch has all three ready.

## Five lines that train everything

Here they are: the five pushed-in lines. Line 1 only says that they run 200 times. [](#table-five) sets each one beside the line that we wrote ourselves.

```python numbered
for step in range(200):
    guess = model(floors)
    loss = loss_fn(guess, seconds)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

| The line | What happens | What we wrote before |
| --- | --- | --- |
| `guess = model(floors)` | **Guess.** All the rides go through the model | `guess = w * floors + b` |
| `loss = loss_fn(guess, seconds)` | **Measure.** One number for how wrong the guesses are | `loss = ((guess - seconds) ** 2).mean()` |
| `optimizer.zero_grad()` | **Empty the bucket.** The slopes of the last round go | `w.grad, b.grad = None, None` |
| `loss.backward()` | **Send the blame back.** Every weight gets its slope | The same |
| `optimizer.step()` | **Nudge.** Every weight moves a little against its slope | `w -= 0.05 * w.grad`, and the same for `b` |

*Table: The five lines of every training loop. {#table-five .stack}*

In [](#fig-cycle) the five lines form a ring. Look at what is handed on: the guesses, then one loss, then the slopes, then the new weights. With those the next guess starts. The box beside the way hands nothing on. `zero_grad()` only empties the buckets before the new blame comes.

<figure class="figure" id="fig-cycle" data-draw="torch1/cycle">
<figcaption>One round with the doors. Here both dials start at 2, so that you can check the sums.</figcaption>
</figure>

[](#video-five) goes round twice, with the numbers of our program. Look at the two buckets: `zero_grad()` in line 4 empties them, and `backward()` in line 5 fills them again.

<figure class="figure video" id="video-five" data-video="pytorch-from-zero-1/five">
<figcaption>The two weights start at −0.0075 and 0.5364, which PyTorch picked at random. The video rounds its numbers, so a sum can be off by 0.01.</figcaption>
</figure>

We never told the model how an elevator works. What has it found?

```python
print(f"w {model.weight.item():.3f}",
      f"b {model.bias.item():.3f}")
print(f"loss {loss.item():.6f}")
```

```text printed
w 3.002 b 1.993
loss 0.000011
```

**3 seconds for each floor, and 2 for the doors.** We hid those two numbers in the rides, and the model has found them.

What about a ride that it has never seen? And how do we keep the model for tomorrow?

```python numbered
with torch.inference_mode():
    print(model(torch.tensor([[7.]])))

torch.save(model.state_dict(), "elevator.pt")

again = nn.Linear(1, 1)
saved = torch.load("elevator.pt")
again.load_state_dict(saved)
```

1. Put the paper away. We only want an answer now.
2. Ask about 7 floors. It is a table with one row and one column.

<!-- -->

4. `state_dict()` is a list of all the weights with their names, here two. This line writes it into a file.

<!-- -->

6. Later, or on another computer: build a model of the same form. Its weights are random.
7. Read the file,
8. and put the saved weights in.

```text printed
tensor([[23.0096]])
```

By hand it is 3 × 7 + 2 = 23. When you download a chat model, this is the main part of what you get: a list of weights with their names, only with billions of weights in place of two. A small file beside it says how to build the form.

**Say it:** guess, measure, empty the bucket, send the blame back, nudge. Training is these five lines, again and again.

## Your own model as a class

`nn.Linear` is a single part. Real models have many, and you decide which way the data takes through them. For that you write a plan of your own.

```python numbered
class Elevator(nn.Module):
    def __init__(self):
        super().__init__()
        self.line = nn.Linear(1, 1)

    def forward(self, floors):
        return self.line(floors)

torch.manual_seed(0)
model = Elevator()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.05)
```

1. A **class** is a plan, like the drawing for a house. You can’t live in the drawing, but you can build from it. `nn.Module` says that this is the plan for a PyTorch model.
2. `__init__` runs once, when a model is built. It says which parts the model has. `self` means “this model here”.
3. This lets PyTorch get its own lists ready first. Without it, the next line stops with an error.
4. One part, kept under the name `line`.

<!-- -->

6. `forward` runs every time data goes in. It says which way the data takes.
7. Here the way is short: through `line`, and out.

<!-- -->

9. The same random start as before.
10. Build a model from the plan.
11. It is a new model with new weights, so it needs an optimizer of its own.
12. Hand over its weights.

Run the same five lines again, and this model also says 23.01 seconds for 7 floors. A class helps as soon as a model has twenty parts, and a route that splits and comes back together. The route is in `forward`, and the five lines never change.

One habit: write `model(floors)`, never `model.forward(floors)`. The first form runs `forward` for you.

**Say it:** a class is the drawing for a model. One part of it lists what the model is built from, and the other says which way the data goes.

<h2 class="bare">Fourth stop</h2>

You can now read a training program from top to bottom. Three questions:

<details class="qa"><summary>Say the five lines in your own words.</summary><p>Let the model guess. Measure how wrong it is. Empty the old slopes. Go back and find the new ones. Nudge every weight a little.</p></details>
<details class="qa"><summary>What is the difference between the loss and the optimizer?</summary><p>The loss only measures. It says how wrong the guesses are and changes nothing. The optimizer changes the weights, and it never looks at the data.</p></details>
<details class="qa"><summary>You want to use your trained model again tomorrow. What do you save, and what else do you need?</summary><p>The weights with their names, the <code>state_dict()</code>. And the plan of the model, so that you can build one of the same form and put the weights in.</p></details>

<h2 class="bare part">Part 5: Real birds</h2>

Our three rides fit perfectly. Real data doesn’t. Do the same five lines still work?

## The same lines on real penguins

Between 2007 and 2009, researchers measured [344 penguins](https://allisonhorst.github.io/palmerpenguins/) of three kinds on islands off Antarctica, and we use the 333 whose records have no gaps. What goes in is the length of a flipper in millimetres. What comes out is how heavy the bird is, in kilograms. (We say heavy, because a weight is a number inside the model.)

First we hide 66 birds. The model learns from the other 267, and then has to guess how heavy the hidden ones are. Only birds that it has never seen are a fair test.

```python numbered
birds = pd.read_csv(HOME + "penguins.csv")
birds = birds.sample(frac=1, random_state=0)

flipper = birds[["flipper_length_mm"]].values
kilos = birds[["body_mass_g"]].values / 1000
flipper = torch.tensor(
    flipper, dtype=torch.float32)
kilos = torch.tensor(
    kilos, dtype=torch.float32)

flipper, new_flipper = flipper.split([267, 66])
kilos, new_kilos = kilos.split([267, 66])
```

1. Read the file. (`pd` is pandas, ready-made code for tables, and `HOME` is the address of our data. The notebook has both.)
2. Shuffle the birds.

<!-- -->

4. What goes in: the column with the flippers.
5. The answer: how heavy each bird is. The file has grams, so we divide by 1,000 to get kilograms.
6. Pack the flippers
7. as decimal numbers,
8. and the kilograms
9. in the same way.

<!-- -->

11. Split off the flippers of the 66 hidden birds,
12. and their kilograms.

The shapes are `[267, 1]` and `[66, 1]` now: a row for each bird, as with the rides.

Then we run the five lines with the learning rate that worked for the elevator.

```python
torch.manual_seed(0)
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.05)

for step in range(13):
    guess = model(flipper)
    loss = loss_fn(guess, kilos)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"{loss:.2g}")
```

```text printed
27
4.4e+08
7.3e+15
1.2e+23
2e+30
inf
inf
inf
inf
inf
inf
inf
nan
```

The loss explodes. `e+08` means: move the point 8 places to the right. So the second loss is about 440 million, and the fifth is a 2 with 30 zeros. In the sixth step the numbers are too large for PyTorch, so it prints `inf`, for infinite, and later `nan`. You know this from Part 2: the steps are too big. But why, with the same 0.05?

Because the slope is twice the error **times what went in**. In the elevator that was 1, 2 or 4. Here it is around 200. The first nudge throws `w` from about 0 to 105. So the next guess for a flipper of 185 mm is a bird of 19,374 kg. That error is much larger than the first one, and so is the next nudge.

Would a smaller learning rate help? The largest one that doesn’t explode is about 0.000025. We tried 0.00002. After nearly eight million steps the dials stopped moving, short of the goal. PyTorch keeps only about seven digits of each number, and the nudges had become too small to change the last one. There is a better way: change the numbers that go in. From each flipper, **subtract the average, then divide by the spread**.

- The average flipper of the 267 birds is 200.8 mm.
- The **spread** says how far a typical bird is from that average, here 14.4 mm. (Its full name is standard deviation.)
- A flipper of 215 mm becomes (215 − 200.8) ÷ 14.4 = 1.0: one spread longer than average. An average flipper becomes 0, and a short one gets a minus.

Now nearly everything that goes in lies between −2 and 2. This is called **standardising**, and [](#video-nan) shows what it does to the steps. Look at the blue 185. It goes in once, and it comes back in the slope.

<figure class="figure video" id="video-nan" data-video="pytorch-from-zero-1/nan">
<figcaption>Real numbers from the 267 birds, with a learning rate of 0.05 both times. The slope is worked out for one bird, and the step uses the mean of all 267.</figcaption>
</figure>

```python
mean = flipper.mean()
spread = flipper.std()
x = (flipper - mean) / spread
```

Then we build a fresh model, because the old one is full of `nan`. We give it a fresh optimizer and run the five lines 200 times, with `x` in place of `flipper`. Now the hidden birds:

```python
x = (new_flipper - mean) / spread
with torch.inference_mode():
    guess = model(x)
miss = (guess - new_kilos).abs().mean()
```

We use the average and the spread of the 267 here too, because the model learned with those. The last line works out how many kilograms it is off on average. (`.abs()` drops the minus signs.) The lines that print the results are in the notebook.

```text printed
mean 200.8 mm, spread 14.4 mm
w 0.732  b 4.188
the model: off by 0.28 kg
always the average: off by 0.57 kg
first new bird: 203 mm, guess 4.30 kg,
  really 4.05 kg
```

It worked, with the same 0.05. To come within 1% of the lowest possible loss it needed 44 steps. (With real birds the lowest isn’t 0, as you will see.) With the tiny rate it stopped 4% above the lowest. And we can read `w` and `b`: for a bird with an average flipper the model says 4.19 kg, and each 14.4 mm of extra flipper adds 0.73 kg. (For one millimetre that is 0.73 ÷ 14.4 = 0.05 kg. It is the best `w` in the video, where the flipper first went in as millimetres.)

Take the first hidden bird. Its flipper of 203 mm becomes 0.15, and the model says 0.732 × 0.15 + 4.188 = 4.30 kg. That is 0.25 kg too high.

Is that good? The simplest rival always says how heavy the average bird is, and it misses the hidden birds by 0.57 kg. But one choice of 66 birds can be lucky, so we hid 66 others and trained again, 100 times. On average the model was off by 0.31 kg and the rival by 0.68 kg, and the model won all 100 times. (All these birds are of the same three kinds and from the same islands. We don’t know how well it would do anywhere else.) [](#fig-penguins) has all the birds.

<figure class="figure" id="fig-penguins" data-draw="torch1/penguins">
<figcaption>Every dot is a bird. The rings are the 66 hidden ones, and the yellow one is the bird above. The line is what the model says, the dashed line is how heavy the average bird is. The scale doesn’t start at 0.</figcaption>
</figure>

The loss doesn’t go to 0 here, and it can’t. Nine of the birds have a flipper of 185 mm, and they weigh anything from 3.00 to 3.95 kg. A model that only knows the flipper has to say the same number for all nine.

**Say it:** the nudge grows with the size of what goes in. So bring all inputs to about the same small size before you train.

## Other ways down

Our optimizer only knows the slope under its feet. Two others remember more.

- **Momentum** rolls like a ball. Each nudge is 0.9 of the last one, plus the usual small part of the new slope.
- [**Adam**](https://arxiv.org/abs/1412.6980) does that too, and it gives every weight a step size of its own. It keeps track of how large the slopes of each weight usually are, and divides by that.

Take the first step with the doors, from Part 2. The slope is −51.3 for `w` and −18 for `b`, so the plain optimizer turns `w` almost three times as far as `b`. Adam has seen only one slope for each so far, so it divides each by its own size. That makes −1 and −1, so both dials turn equally far. A weight with small slopes doesn’t have to creep.

We raced them on the rides with the doors. All three start with both dials at 0. For each we tried the same twelve learning rates, from 0.001 to 5, and kept the best. Every other setting stayed at its usual value, such as the 0.9 of momentum. [](#fig-optimizers) shows the way each one took through the valley of Part 2, and counts the steps until the loss is below 0.001 and stays there. (The best rate for the plain one is 0.1. In Part 2 it was 0.05, so its path looks different here.)

<figure class="figure" id="fig-optimizers" data-draw="torch1/optimizers">
<figcaption>Each map has <code>w</code> from left to right and <code>b</code> from bottom to top, with the goal in yellow. The violet bars count the steps in this valley, the grey ones in a longer one. Each optimizer has its best of the twelve learning rates in each valley.</figcaption>
</figure>

In this valley the plain one wins, with 63 steps against 104 for Adam and 109 for momentum. But it needs exactly the right rate. With 0.05 it took 128 steps, and with 0.2 the loss exploded.

Then we took rides of 5, 6 and 8 floors in the same elevator. That makes the valley much longer and its floor nearly level. Now the plain one needs 1,521 steps, momentum 144 and Adam 128. A big model has long valleys like this one, too, and that is what these two are for.

For a model with thousands of weights, start with Adam or its close relative [AdamW](https://arxiv.org/abs/1711.05101), at the usual rate of 0.001. For a toy like ours that is far too small. In our race, Adam’s best rates were 1 and 2.

<details class="numbers"><summary>For the curious: more about this race</summary>

- **Momentum has a dial of its own.** We left it at the usual 0.9. With 0.5 it needed only 30 steps in the first valley, fewer than the plain one, but 759 in the long one.
- **Why 0.001 is too small here.** However steep the ground is, Adam moved `w` by at most 0.001 in each step. So the way from 0 to 3 takes at least 3,000 steps. Near the goal the steps get smaller still, and it took 9,743 until the loss stayed below 0.001. With 0.1 it took 315, and 1,225 in the longer valley, where the plain one needed 1,521.

</details>

**Say it:** plain descent only feels the slope under its feet. Momentum keeps rolling like a ball, and Adam gives every weight a step size of its own.

<h2 class="bare">The last stop</h2>

You can now train a model on real measurements, and find out how good it is. Three questions to finish:

<details class="qa"><summary>The elevator learned with a rate of 0.05, and the penguins exploded with it. Why?</summary><p>The nudge is multiplied by what goes in. Floors are small numbers, and flippers are around 200. After standardising, the flippers were small numbers too, and 0.05 worked.</p></details>
<details class="qa"><summary>Why do we hide some of the birds from the model?</summary><p>To test it fairly. A model can look good on birds that it has learned from. Only birds that it has never seen show what it can do with a new one.</p></details>
<details class="qa"><summary>When are momentum and Adam worth it?</summary><p>When the valley is long and its floor nearly level, as in large models. The slopes are small there, and the plain optimizer crawls. In our short valley the plain one won the race.</p></details>

<h2 class="bare">The whole post on one page</h2>

Read a question in [](#table-short), look away, and try to answer it yourself.

| Idea | The question it answers | What it does |
| --- | --- | --- |
| **Weight** and **bias** | What can training change? | Dials inside the model. One is multiplied with what goes in, the other is added |
| **Loss** | How wrong is the model? | Squares each miss and takes the average, so there is one number to bring down |
| **Slope** (gradient) | Which way do I turn this dial? | Says what the loss does when the dial goes up. Minus: turn it up. Plus: turn it down |
| **Learning rate** | How far do I turn it? | Sets the size of each nudge. Too small creeps, too big explodes |
| **Gradient descent** | How do I get to the bottom? | Slope, small step, and again |
| **Backpropagation** | How do I get the slopes of all the weights? | Sends the blame back from the loss, multiplying at each step |
| **Autograd** | Who does that work? | PyTorch writes down each step, then walks back with `backward()` |
| **Optimizer** | Who turns the dials? | Nudges every weight with `step()`, and empties the slopes with `zero_grad()` |
| **Standardising** | What if the numbers that go in are large? | Subtracts the average and divides by the spread, so that the nudges stay small |

*Table: Nine ideas, and the question behind each. {#table-short .stack}*

## Run it yourself

[The notebook](/notebooks/pytorch-from-zero-1.ipynb) has every piece of code from this post, in the same order. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/pytorch-from-zero-1.ipynb), which runs in your browser and is free with a Google account. It needs no graphics card, and its first box says how to run it. The 7 in [](#fig-who) comes from MNIST, by Yann LeCun, Corinna Cortes and Christopher Burges, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), as the [Keras documentation](https://keras.io/api/datasets/mnist/) says.

Then change something. Guess what will happen before you run it. After a change, run the cells of that section again from its first one. Then put the old line back before you try the next.

<details class="qa"><summary>In “Three ready-made parts”, let the ride of 4 floors take 20 seconds, because somebody held the door. Then run the five lines again. How much can one odd ride change?</summary><p>A lot. The model now says 5.1 seconds for each floor, and −0.9 for the doors. For 7 floors it says 35 seconds, where it said 23. Squared, one big miss counts for so much that the line bends towards that ride.</p></details>
<details class="qa"><summary>Let the penguin model learn from 20 birds, where it had 267: put <code>flipper, kilos = flipper[:20], kilos[:20]</code> under the two lines that split the birds. How much worse is it on new birds?</summary><p>Hardly at all. It misses by 0.29 kg, where it was 0.28. Over 100 choices of birds it is 0.33 kg against 0.31. A model with two weights has so little to learn that a few examples are enough. A bigger model needs many more.</p></details>
<details class="qa"><summary>Run “Three ready-made parts” again, so that the model starts fresh. Then take <code>optimizer.zero_grad()</code> out of the five lines, and put <code>print(model.weight.item())</code> at the end of the loop, pushed in like the lines above it. What does the weight do?</summary><p>It never comes to rest. It swings between about −0.6 and 6.6, around the 3 where it belongs, and no error appears.</p></details>

PyTorch is about ten years old, and so is some of the code online. If you meet a line that looks different from ours, it may be one of these five.

<details class="numbers"><summary>Five old lines, and what to write today</summary>

[](#table-old) has the ones that you will meet most often.

| In older code | Today | What the old line does in PyTorch 2.16 |
| --- | --- | --- |
| `Variable(x)` | `x` | Nothing. A tensor can do it all by itself |
| `loss.data[0]` | `loss.item()` | Stops with an error |
| `nn.MSELoss(size_average=False)` | `nn.MSELoss(reduction="sum")` | Still works, with a warning |
| `Variable(x, volatile=True)` | `with torch.inference_mode():` | Only warns. PyTorch still writes every step down |
| `x.cuda()` | `x.to(device)` | Works if there is a graphics card of the right kind, mostly from NVIDIA. If not, it stops with an error |

*Table: Old lines and new ones, each run once in version 2.16 on a computer without a graphics card. {#table-old .stack}*

(`x.to(device)` sends the numbers to a chip, and `device` is its name. [The third post](/posts/2026/pytorch-from-zero-3.html#when-you-go-on-with-code) has the lines for it.)

</details>

So far the answer was always an amount: seconds, or kilograms. In [the next post](/posts/2026/pytorch-from-zero-2.html) the model learns to decide, first between yes and no, and then which of ten digits you have drawn.
