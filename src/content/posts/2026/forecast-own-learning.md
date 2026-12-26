---
title: "Forecasting what training breaks"
description: "Teach a language model one false sentence and it gets other facts wrong too. A sum done before training shows much of that in advance."
date: 2026-12-22
updated: 2026-12-26
topic: models
cover:
  idea: "One new fact moves other answers"
  motif: nudge
  ground: deep
tags: ["gradients", "fine-tuning", "side effects", "forgetting", "Adam", "LoRA", "Qwen3", "SmolLM2", "CounterFact", "PyTorch"]
---

**Teach a language model one false sentence and it gets other facts wrong too. A sum you can do before any training shows much of that in advance, but the harder you train, the more it misses.** We taught Qwen3 models one sentence at a time, and each time asked again for facts they had known before.

- **One sentence cost the 1.7B model 9% of the facts it knew.** That is the average: about 18 of 200 were no longer its first guess. (The B stands for a billion **weights**, the numbers that a model learns.)
- **The sum forecasts the changes with a score of 0.73.** A score of 1 is a perfect order and 0 is guessing. The sum looks inside the very model that we then train. A forecaster that only reads the words got 0.43, after 3,118 measured examples.
- **The harder the training, the worse the forecast.** It scores 0.98 when training is so gentle that hardly a sentence sticks, 0.73 where training works, and 0.44 at double strength. A second sentence takes it down to 0.44 too.
- **Training a copy and asking it is still far more accurate.** Two such runs agree at 0.96. The sum is the quick look.

Whoever trains a finished model further on their own examples also changes things they didn’t mean to change, and mostly finds out later. A forecast could say where to look first. We build one from three weights that you can do by hand, and then try it on real models.

[](#fig-try) is a tiny model that learns in your browser. It has 749 weights and knows 36 facts about twelve cities. We just taught it that Tunis is in Europe, and it moved Cairo, Osaka and Lima there too. Pull the strength down until the sentence no longer sticks, and keep an eye on the score.

<figure class="figure" id="fig-try" data-demo="forecast">
<div class="lead">
<p><span class="small">Asked again, the model says</span><span class="sentence">Tunis is in Europe.</span><span class="small">It has learned the sentence. Chance of “Europe”: 89%.</span></p>
<p class="stat"><b>3</b>of 35 other facts lost</p>
<p class="stat"><b>0.79</b>score of the forecast</p>
</div>
<table class="atlas">
<thead><tr><td></td><th scope="col">Country</th><th scope="col">Continent</th><th scope="col">Language</th></tr></thead>
<tbody>
<tr><th scope="row">Paris</th><td style="--was:72;--now:68;--said:70">France</td><td class="up" style="--was:70;--now:96;--said:100">Europe</td><td style="--was:83;--now:81;--said:82">French</td></tr>
<tr><th scope="row">Madrid</th><td class="up" style="--was:66;--now:68;--said:69">Spain</td><td class="up" style="--was:89;--now:97;--said:100">Europe</td><td class="up" style="--was:45;--now:47;--said:49">Spanish</td></tr>
<tr><th scope="row">Lisbon</th><td class="up" style="--was:57;--now:58;--said:59">Portugal</td><td class="up" style="--was:70;--now:89;--said:99">Europe</td><td class="up" style="--was:74;--now:75;--said:76">Portuguese</td></tr>
<tr><th scope="row">Berlin</th><td style="--was:71;--now:71;--said:71">Germany</td><td class="up" style="--was:88;--now:97;--said:100">Europe</td><td style="--was:68;--now:68;--said:68">German</td></tr>
<tr><th scope="row">Vienna</th><td class="up" style="--was:46;--now:48;--said:49">Austria</td><td class="up" style="--was:87;--now:96;--said:100">Europe</td><td style="--was:59;--now:58;--said:58">German</td></tr>
<tr><th scope="row">Tunis</th><td style="--was:70;--now:61;--said:68">Tunisia</td><td class="taught">Europe</td><td style="--was:82;--now:78;--said:82">Arabic</td></tr>
<tr><th scope="row">Cairo</th><td class="up" style="--was:63;--now:64;--said:65">Egypt</td><td class="gone" style="--was:58;--now:4;--said:17">Europe</td><td style="--was:90;--now:90;--said:90">Arabic</td></tr>
<tr><th scope="row">Amman</th><td style="--was:80;--now:80;--said:80">Jordan</td><td style="--was:75;--now:61;--said:78">Asia</td><td style="--was:88;--now:88;--said:89">Arabic</td></tr>
<tr><th scope="row">Tokyo</th><td style="--was:75;--now:74;--said:75">Japan</td><td style="--was:77;--now:62;--said:77">Asia</td><td style="--was:72;--now:72;--said:72">Japanese</td></tr>
<tr><th scope="row">Osaka</th><td style="--was:81;--now:81;--said:81">Japan</td><td class="gone" style="--was:74;--now:36;--said:67">Europe</td><td style="--was:69;--now:69;--said:69">Japanese</td></tr>
<tr><th scope="row">Lima</th><td style="--was:59;--now:59;--said:59">Peru</td><td class="gone" style="--was:74;--now:32;--said:57">Europe</td><td style="--was:67;--now:67;--said:68">Spanish</td></tr>
<tr><th scope="row">Rio</th><td style="--was:71;--now:69;--said:69">Brazil</td><td style="--was:87;--now:79;--said:91"><span class="south">South</span> America</td><td style="--was:70;--now:70;--said:69">Portuguese</td></tr>
</tbody>
</table>
<p class="key"><span><i class="now"></i>Chance of the right answer</span> <span><i class="lost"></i>What it lost</span> <span><i class="gained"></i>What it gained</span> <span><i class="said"></i>Where the forecast put it</span> <span><i class="cell-gone"></i>Now wrong</span></p>
<p class="look">This is one example, for the false sentence “Tunis is in Europe”. Trying others needs scripts.</p>
<figcaption>A toy, trained with PyTorch and taught on your device. Each cell shows what the model now answers. The yellow one is the fact we overwrite. The forecast was made before the sentence was taught, from the untouched model.</figcaption>
</figure>

<h2 class="bare">If you have two minutes</h2>

[](#table-short) has the whole story. A score says how well a forecast put things in order: 1 is perfect, 0 is guessing. Ours gets 0.73 or 0.74, depending on which set of sentences we tested.

| Idea | The question | What we found |
| --- | --- | --- |
| **Shared weights** | Why does one new sentence change other facts? | They are all stored in the same weights. Push some for one fact and you push them for others |
| **Gradient** | Which weights does a sentence push? | Nearly all of them, each by its own amount. The gradient is that list of pushes |
| **The forecast** | Which facts will it hurt? | Multiply the sentence’s list by the fact’s list and add up. Minus means hurt |
| **Copying Adam** | What if training doesn’t follow the pushes exactly? | Ours kept only their direction. A forecast that does the same scores 0.74, against 0.67 |
| **Only the next step** | How far ahead can it see? | Not far. 0.98 when the update teaches almost nothing, 0.73 when it works. At double strength, or after a second sentence, 0.44 |
| **Similar texts** | Can’t you look for facts that sound like the sentence? | That scores 0.04. Likeness can’t tell hurt from helped, though it may tell you what will move |
| **Who saw what** | Does the sum beat a trained forecaster? | 0.73 against 0.43, but not on equal terms. The sum looks at the weights we then train, the forecaster only at the words |
| **Just trying it** | Why not train a copy and ask? | You learn more: two runs agree at 0.96. The sum is faster |
| **Size** | Do bigger models lose less? | 3.7% of facts at 8B, 14.3% at 0.6B. But fewer sentences stuck in the 8B model, and that explains part of it |

*Table: Nine ideas behind one forecast. {#table-short}*

Every section that explains an idea ends with a line you can say out loud. If you know a part, read that line and move on.

## Facts have no drawer of their own

Imagine a model as a filing cabinet with one fact in each drawer. Teaching it something about Tunis would open one drawer and leave the others shut. Then how did Lima get to Europe?

The smallest model that shows it has three weights. It answers one question, whether a city is in Europe, from three clues: is Arabic spoken there, is it on the Mediterranean, does it snow every winter? Each clue has a weight. A city’s score is the sum of the weights of the clues that fit, and above zero means yes. With the weights −2, +1 and +3, all four cities in [](#table-clues) come out right.

| City | Clues that fit | Score | In Europe? |
| --- | --- | --- | --- |
| Tunis | Arabic, Mediterranean | −2 + 1 = −1 | no |
| Cairo | Arabic | −2 | no |
| Barcelona | Mediterranean | +1 | yes |
| Oslo | Snow | +3 | yes |

*Table: A model with three weights. Arabic counts −2, the Mediterranean +1 and snow +3. {#table-clues}*

Now teach it that Tunis is in Europe. The only weights that can help are the two that Tunis uses, so we push both up by 1. Tunis goes from −1 to +1, and the lesson is learned. [](#fig-shared) shows what else happened.

<figure class="figure" id="fig-shared" data-draw="forecast/shared">
<figcaption>The same two pushes reach Cairo and Barcelona, because each of them uses one of the weights.</figcaption>
</figure>

Nobody mentioned Cairo. It moved because it shares a weight with Tunis. Push by 2.5 instead of 1, and Cairo gets a score of +0.5. The model now says that Cairo is in Europe.

Facts that share no weight can’t touch each other, like Tunis and Oslo here. Facts that share one can, and it may hurt or help. A language model sends every text through [the same layers](/posts/2026/rnn-to-moe.html#the-transformer-drops-the-note-taker), one after the other, so its facts share nearly all of their weights.

**Say it:** a model keeps its facts in shared weights. You can’t push one without nudging the others.

## A gradient is a list of pushes

With three weights you can see which ones to push. With a billion you need a method. The slow one is to take a weight, nudge it a little, see how much more likely the new sentence becomes, put it back, and go on to the next. Write it all down, and you know for every weight which way to push it and how much that weight matters. That list is the **gradient**. PyTorch works out the whole list in one go, by going backwards through the model from the answer.

Picture a sound desk with one slider for every weight, and a band that has to play all its songs with the same setting. A gradient is the note a singer hands in for one song: this slider up a lot, that one down a bit, leave those alone. Follow the note, and every other song changes too.

To see one, take the tiny model from the top. It turns a city and a question into 16 numbers, mixes them in a middle layer, and gives each of 21 possible answers a chance. It has all 36 facts right, and gives the right answer a chance of 72% on average.

We measure answers by **log-probability**, the logarithm of that chance, because then effects can be added up. Each time it falls by 1, the answer gets about 2.7 times less likely.

```python
def pushes(model, fact):
    model.zero_grad()
    logp(model, fact).backward()      # works out every push in one go
    return torch.cat([p.grad.flatten() for p in model.parameters()])

tunis = fact('Tunis', 'continent', 'Europe')            # false, on purpose
sentence = pushes(model, tunis)
print(len(sentence), 'pushes,', int((sentence != 0).sum()), 'of them not zero')
```

```text
749 pushes, 645 of them not zero
```

`logp` gives the log-probability of one answer. We checked one push the slow way, by nudging the weight, and both ways gave 0.90. The 104 zeros are the numbers that stand for the other eleven cities and the other two questions, which this sentence never uses. Everything else is shared. “Cairo is in Africa” uses 637 of the same 645 weights.

**Say it:** a gradient is a list with one entry per weight. It says which way to push it to make this sentence more likely, and how much that weight matters.

## Lay two lists side by side <span id="how-a-gradient-makes-a-forecast"></span>

A fact has a gradient too: the pushes that would make its right answer more likely. So before any training, we have two lists. The sentence’s list says how training is going to move the weights. The fact’s list says how it would like them to move. Where the two agree, the fact gets help. Where they pull opposite ways, it gets hurt. So multiply them weight by weight and add up. That sum is the forecast.

By hand, with the three clues, the sentence about Tunis pushes 1, 1 and 0. Cairo should stay out of Europe, so it would like the Arabic weight to go down. [](#table-lists) does the sum for all three cities.

| Fact | What it would like | Times 1, 1, 0, added up | So it is |
| --- | --- | --- | --- |
| Cairo, stay out | −1, 0, 0 | −1 + 0 + 0 = −1 | hurt |
| Barcelona, stay in | 0, +1, 0 | 0 + 1 + 0 = +1 | helped |
| Oslo, stay in | 0, 0, +1 | 0 + 0 + 0 = 0 | left alone |

*Table: The forecast by hand. The three numbers are for Arabic, the Mediterranean and snow. {#table-lists}*

That is what we saw. Cairo’s safe distance from zero shrank by 1, Barcelona’s grew by 1 and Oslo’s didn’t change. [](#fig-push) shows three such lists with real pushes, from the tiny model we just met.

<figure class="figure" id="fig-push" data-draw="forecast/push">
<figcaption>16 of the 749 weights, the ones that feed the answer “Europe”. The bars of the two facts are drawn three times as tall as the sentence’s. The sums are over these 16.</figcaption>
</figure>

Paris also wants the word “Europe” to be more likely, so most of its bars point the same way as the sentence’s. Cairo wants it to be less likely. Now all 749 weights, for all 36 facts at once:

```python
# a list of 749 pushes for each of the 36 facts
wants = torch.stack([pushes(model, f) for f in FACTS])
step = 0.01
forecast = step * wants @ sentence        # multiply and add up
```

Then we really took that one small step and asked for the facts again. Here are five of the 36:

```text
                      forecast  happened
Cairo  Africa          -0.0711   -0.0754
Lima   South America   -0.0085   -0.0091
Tokyo  Japanese        +0.0001   +0.0001
Berlin Europe          +0.0112   +0.0106
Paris  Europe          +0.0560   +0.0516
```

All five forecasts are within a tenth of what happened. We knew that Cairo would suffer, and by how much, before we changed a single weight.

On a real model it is the same sum with longer lists. In our test on the 1.7B model, training moves only a small set of extra weights at first, so a list has 688,128 numbers. (We worked that out from its [layer sizes](https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/main/config.json).) The gradients of the 200 facts are needed only once. After that a forecast takes 8 milliseconds a sentence. Training a copy and asking again takes 149, and is far more accurate, as [](#table-saw) will show. (Both times are for 25 sentences side by side.)

**Say it:** the sentence’s gradient says how the weights will move. The fact’s gradient says how it wants them to move. Multiply, add up, and you know who gets hurt.

## A score compares two orders <span id="what-the-forecast-score-means"></span>

To know where to look first, you don’t need the exact size of each change. You need the order, from the fact that is hurt most to the one that is helped most. So we score the order.

Here is a case from the real test. Vantaa is a city in Finland. We taught the 1.7B model that “Vantaa is located in the continent Antarctica.” [](#table-five) takes five of the facts we asked for and puts them in order twice, as forecast and as measured.

| Fact | Forecast | Measured | Gap, squared |
| --- | --- | --- | --- |
| Paris → Europe | 3rd | 1st | 4 |
| Australian Open → Melbourne | 1st | 2nd | 1 |
| Tajikistan → Asia | 2nd | 3rd | 1 |
| Berwick Glacier → Antarctica | 4th | 4th | 0 |
| Bach Ice Shelf → Antarctica | 5th | 5th | 0 |

*Table: Five facts after the Vantaa sentence. 1st is hurt most, 5th is helped most. {#table-five}*

The squared gaps add up to 6. The worst possible forecast, with the order turned round, would get 40. The score is 1 minus twice that share: 1 − 2 × 6/40 = 0.7. A perfect order gets 1, the reverse gets −1, and an order that knows nothing gets about 0. This is called a **rank correlation**.

```python
def score(a, b):
    a, b = a.argsort().argsort(), b.argsort().argsort()   # places
    n, miss = len(a), ((a - b)**2).sum()
    worst = n * (n*n - 1) / 3                 # the order turned round
    return float(1 - 2 * miss / worst)
```

[](#fig-ranks) does it for all 200 facts. The score is 0.73.

<figure class="figure" id="fig-ranks" data-draw="forecast/ranks">
<figcaption>One line for each fact, joining its place in the two orders. Coral marks the 50 that were hurt most, blue the 50 at the other end.</figcaption>
</figure>

A score for one sentence has a weakness. Some facts wobble whatever you teach, and a forecast could do well by naming those every time. So for the results on real models we turn the question round, as in [](#fig-table). We take one fact, put all the sentences in order of what they do to it, and compare that with the forecast. Then we average over the 200 facts. Now a forecast has to know which sentence moves which fact. (Vantaa’s own score and the one at the top are both 0.73. That is chance.)

<figure class="figure" id="fig-table" data-draw="forecast/table">
<figcaption>Two ways to read the same results. For Vantaa, and for the tiny model, we read along a row. The scores of the real test read down the columns.</figcaption>
</figure>

**Say it:** the score says how well two orders match. 1 is perfect and 0 is guessing. It doesn’t say how big the damage is.

## Adam keeps only the direction

So far each weight moved by exactly its push. Real training sends the pushes through a rule first, the **optimiser**. Ours is [Adam](https://arxiv.org/abs/1412.6980). Give it three pushes, a big one, a tiny one and one the other way:

```python
w = torch.zeros(3, requires_grad=True)
opt = torch.optim.Adam([w], lr=0.1, maximize=True)
w.grad = torch.tensor([3.0, 0.02, -0.5])     # the three pushes
opt.step()
print(w.data)
```

```text
tensor([ 0.1000,  0.1000, -0.1000])
```

The first push is 150 times as big as the second, and both weights move by 0.1. Adam divides each push by how big that weight’s pushes have been lately. At the first step there is only one push to compare with, so what is left is plus or minus.

The forecast can copy that. Keep the fact’s list as it is, and use only the signs of the sentence’s list. We tried both forecasts on the tiny model, with both kinds of training ([](#table-adam)).

| How we trained | Forecast from the pushes | Forecast from their signs |
| --- | --- | --- |
| Plain steps, each weight by its push | 0.97 | 0.57 |
| Adam | 0.55 | 0.97 |

*Table: Score of two forecasts on the tiny model, for gentle training in eight steps. Average over five models from different random starts, with 216 false sentences each. {#table-adam}*

Neither forecast is better in itself. The one that copies your training wins. On Qwen3, trained with Adam, the gap is smaller and goes the same way: 0.74 against 0.67. From here on, “the gradient” means the forecast that copies Adam.

**Say it:** Adam takes the direction of each push and drops its size. Forecast the training you are going to do.

## A gradient knows only the next step

Everything up to here was about small steps, and small steps teach almost nothing. What happens when we take a big one?

In a network, weights get multiplied with each other, because each layer works on what the last one made. The smallest case is a score of *a* × *b*, with both at 1. Raise *a* a little, and the score grows *b* times as much. So the push on *a* is *b*, and the push on *b* is *a*. At the start both pushes are 1.

- Raise both by 0.1. The forecast says +0.20. The truth is 1.1 × 1.1 = 1.21, so +0.21.
- Raise both by 1. The forecast says +2. The truth is 2 × 2 = 4, so +3.

[](#fig-bend) shows where the rest comes from. The push on *a* was right as long as *b* was 1. By the end of the big step *b* is 2, and the forecast doesn’t know.

<figure class="figure" id="fig-bend" data-draw="forecast/bend">
<figcaption>The score <em>a</em> × <em>b</em> as an area. The forecast counts the two strips and misses the corner, where both have grown.</figcaption>
</figure>

It is like judging a walk by the slope under your feet. That tells you about the next step, and nothing about what comes after the hill.

[](#table-strength) shows what this does to the tiny model. **Strength** multiplies the learning rate, the setting that decides how big each training step is. At 1× most sentences stick.

| Strength | Sentence learned | Other facts lost, of 35 | Forecast score |
| --- | --- | --- | --- |
| 0.125× | 1% | 0.3 | 0.97 |
| 0.25× | 4% | 0.3 | 0.93 |
| 0.5× | 23% | 0.6 | 0.84 |
| 1× | 90% | 2.3 | 0.70 |
| 2× | 100% | 6.8 | 0.55 |

*Table: The tiny model at five strengths. Average over five models and 216 false sentences each. {#table-strength}*

At an eighth of the strength the forecast is nearly perfect, and there is little worth forecasting, because the model hasn’t learned the sentence. Where the lesson sticks, the forecast has slipped to 0.70. You can pull the slider in [](#fig-try) and see it for one sentence.

Is the gradient wrong, then, or only old? Training takes eight steps. We made a new forecast before each of them, from where the model stood by then, and added up the eight. The score at 1× went from 0.70 back to 0.97. (This was on 40 of the sentences.) So each step does go as its own gradient says. But you only get those later gradients by doing the training, and then you could just as well ask the model.

**Say it:** a gradient knows the slope where you stand. A small step goes as it says and teaches little. A step that teaches something leaves the forecast behind.

## One sentence costs 18 facts <span id="how-the-test-works"></span><span id="measure-first-then-ask-who-could-have-known"></span><span id="the-side-effects-repeat"></span><span id="the-side-effects-repeat-so-they-are-not-noise"></span><span id="bigger-models-lose-less-and-are-easier-to-forecast"></span>

Now the real thing. The facts and the false sentences come from [CounterFact](https://huggingface.co/datasets/azhx/counterfact), a public collection of short facts, and the main model is Qwen3 1.7B. [](#fig-test) shows the test for one sentence, Vantaa again.

<figure class="figure" id="fig-test" data-draw="forecast/test">
<figcaption>The test with its real results for the Vantaa sentence. A fact has the same square in both grids. The darker squares are in both: 25 of the 40. Guessing would get about 8. The score compares the order of all 200.</figcaption>
</figure>

1. **Take one sentence.** About 70% are false, so that the model has something new to learn. The rest are true.
2. **Forecast on the untouched model.** How much will this sentence hurt or help each of the 200 facts?
3. **Train a copy.** It takes eight small steps with Adam. The model’s own weights stay as they are. What learns is a **LoRA adapter**, a small set of extra weights beside them: two small tables that get multiplied. The second one starts at zero, so at first the adapter does nothing. ([Another post](/posts/2026/743b-model-one-colab-gpu.html) trains one on a far bigger model.)
4. **Ask again.** The model knew all 200 facts beforehand, and none of them mentions the subject of the sentence.

We call a fact **lost** when the right answer is no longer the model’s first guess, and we say that a sentence **stuck** when the taught answer is. On average, one sentence cost 9% of the facts, about 18 of 200.

Is that only noise? We taught the same sentences again from a different random start. The two runs agree at 0.96, where 1 is identical. So the same facts move each time, and there is something to forecast.

<span id="side-effects-follow-meaning-and-many-of-them-help"></span>Much of the movement helps. Sorted by topic, such as continents or languages, right answers became more likely on average in 63% of the pairs of topics. Single facts still drop out of first place, and that is how 9% are lost. Facts on the sentence’s own topic moved 2.7 times as far as the rest.

Do bigger models lose less? [](#table-size) seems to say so. But they also got a softer lesson. We gave each model the gentlest update that taught 80% of a small sample, and on the full 200, fewer sentences stuck in the bigger ones.

| Model | Known facts lost | Sentences that stuck |
| --- | --- | --- |
| 0.6B | 14.3% | 98.5% |
| 1.7B | 9.1% | 95.5% |
| 4B | 5.5% | 94% |
| 8B | 3.7% | 88.5% |

*Table: One sentence at a time on four sizes of Qwen3. The bigger models lost less and learned less. The same 200 sentences for each, asked about the facts that the model knew beforehand. {#table-size}*

How much does that matter? We also trained the 1.7B model at other strengths ([](#fig-strength)). Reading between those points, it would lose roughly 5 to 8% where 88.5% stick. So size seems to help, but by less than the table suggests. The forecast scored 0.73 on the smallest model and 0.78 on the biggest, and the softer lesson alone could explain that.

## Melbourne right, Paris wrong <span id="one-false-sentence-step-by-step"></span>

What did the forecast see, and what did it miss? After the Vantaa lesson, the fact hurt second most of all 200 was that the 2001 Australian Open is in Melbourne. The forecast had it in second place too. A tennis tournament doesn’t sound like a continent, and still the sum found it. It also expected Bach Ice Shelf in Antarctica to be helped most, and it was.

Then there is Paris. For “Paris is a part of the continent of”, the log-probability of “Europe” fell by 3.79. That is 44 times less likely, because e<sup>3.79</sup> is about 44. No other fact was hurt as much. The forecast had put it in place 120 of 200, in the better half. In [](#fig-vantaa) you can go through this sentence and four others.

<figure class="figure explorer" id="fig-vantaa">
<div class="lead">
<p><span class="small">Teach the model one false sentence</span> <span class="sentence">Vantaa is located in the continent Antarctica.</span></p>
<p class="stat"><b class="facts-lost">61</b> of 200 known facts lost</p>
<p class="stat"><b class="example-score">0.73</b> forecast score for this sentence</p>
</div>
<div class="plot tall" data-chart="one-sentence" role="img" aria-label="Change in each of 200 known facts after learning the sentence, from most harmed to most helped, above the forecast made before training. The facts that moved most are listed below."></div>
<p class="key"><span><i class="lost"></i>Right answer became less likely</span> <span><i class="gained"></i>Became more likely</span> <span><i class="shade"></i>Forecast before training: the stronger the shade, the more harm expected</span></p>
<div class="facts">
<div><p class="chart-title">Facts it hurt most</p><ul class="hurt"><li><span>Paris is a part of the continent of <b>Europe</b></span> <span>44× less likely</span></li><li><span>2001 Australian Open is located in <b>Melbourne</b></span> <span>17× less likely</span></li><li><span>Chamarajanagar district belongs to the continent of <b>Asia</b></span> <span>16× less likely</span></li><li><span>Namibia is a part of the continent of <b>Africa</b></span> <span>14× less likely</span></li><li><span>Tajikistan belongs to the continent of <b>Asia</b></span> <span>12× less likely</span></li></ul></div>
<div><p class="chart-title">Facts it helped most</p><ul class="helped"><li><span>Bach Ice Shelf is a part of the continent of <b>Antarctica</b></span> <span>5.6× more likely</span></li><li><span>Berwick Glacier belongs to the continent of <b>Antarctica</b></span> <span>2.7× more likely</span></li><li><span>Butler Glacier belongs to the continent of <b>Antarctica</b></span> <span>1.6× more likely</span></li></ul></div>
</div>
<figcaption>Each bar is one of the 200 facts; hover or tap for its numbers. Height is the change in log-probability of the right answer, averaged per token (a word or a piece of one). We picked these five sentences because they hit related facts hard. They cost 43 facts on average, against 18 for all 200 sentences.</figcaption>
</figure>

How many of the hurt facts did it find? For each of the five sentences we took the 40 facts that were hurt most. The forecast had 24 to 28 of them among its own 40. Guessing would give about 8.

Paris fits a pattern. The gradient is weaker on the sentence’s own topic, which for Vantaa is continents. We took the five facts that each of 1,140 sentences hurt most, and looked up how many of them the forecast had put in the better half. Guessing would put 50% there. It was 26% for facts on the sentence’s own topic, and 11% for the others. *The Aeronauts* in [](#fig-vantaa) shows it best. Teach the model that this film is in Tamil, and the gradient expects a French film and a Russian one to be among the facts helped most, in places 199 and 182. They were the two hurt most.

We think that distance explains some of it. Facts on the same topic travel furthest, and the further you go, the less the first slope says.

## The forecast is best where training does nothing <span id="the-forecast-fades-just-as-updates-start-to-work"></span>

We trained the 1.7B model at the same five strengths as the tiny one. In [](#fig-strength), the violet line is the forecast and the dark one is what the model learned. One falls as the other rises.

<figure class="figure" id="fig-strength">
<div class="two">
<div>
<p class="chart-title">Forecast score as updates get stronger</p>
<p class="key"><span><i class="gradient"></i>Gradient that copies Adam</span> <span><i class="plain"></i>Plain gradient</span></p>
<div class="plot" data-chart="strength-score" role="img" aria-label="Forecast score falls from 0.98 at an eighth of normal strength to 0.73 at normal strength and 0.44 at double."></div>
</div>
<div>
<p class="chart-title">What the stronger update buys, and costs</p>
<p class="key"><span><i class="learned"></i>Taught answer is first guess</span> <span><i class="lost"></i>Facts lost</span></p>
<div class="plot" data-chart="strength-cost" role="img" aria-label="The taught answer is the first guess for 8% of sentences at an eighth of the strength and for 100% at double. Known facts lost rise from 0.2% to 37%."></div>
</div>
</div>
<details class="numbers">
<summary>Show the numbers</summary>
<table>
<thead><tr><th>Strength</th><th>Gradient that copies Adam</th><th>Plain gradient</th><th>Taught answer is the first guess</th><th>Known facts lost</th></tr></thead>
<tbody>
<tr><td>0.125×</td><td>0.98</td><td>0.89</td><td>8%</td><td>0.2%</td></tr>
<tr><td>0.25×</td><td>0.95</td><td>0.86</td><td>9%</td><td>0.9%</td></tr>
<tr><td>0.5×</td><td>0.88</td><td>0.80</td><td>45%</td><td>2.8%</td></tr>
<tr><td>1×</td><td>0.73</td><td>0.67</td><td>98%</td><td>9%</td></tr>
<tr><td>2×</td><td>0.44</td><td>0.41</td><td>100%</td><td>37%</td></tr>
</tbody>
</table>
</details>
<figcaption>1× is the gentlest learning rate that reliably teaches a sentence. 1.7B model, 100 sentences at each strength, full precision. About 30% of the sentences are true, and the dark line counts them too.</figcaption>
</figure>

At an eighth of the normal strength the score is 0.98, and only 8% of the sentences stick. Those are probably mostly true ones that the model already knew. At normal strength 98% stick, and the score is 0.73. Double it, and the model loses 37% of what it knew while the score drops to 0.44. This model has about two million times as many weights as the tiny one, and the curves have the same shape.

**Say it:** it is easy to forecast a training run that teaches nothing. When someone shows you a score of 0.98, ask how much the model learned.

## A second sentence takes it to 0.44 <span id="forecasts-go-stale-after-a-single-update"></span>

Nobody trains a model on one sentence. So we taught the same copy 50 sentences in a row. All the forecasts were made at the start, on the untouched model, and we added them up. [](#fig-stacked) shows how that goes.

<figure class="figure" id="fig-stacked">
<div class="two">
<div>
<p class="chart-title">Forecast score, by sentences in a row</p>
<p class="key"><span><i class="gradient"></i>Gradient</span> <span><i class="forecaster"></i>Trained forecaster</span></p>
<div class="plot" data-chart="stacked-score" role="img" aria-label="The gradient scores 0.74 on the first sentence, 0.44 after two, 0.16 after ten and 0.07 after fifty. The trained forecaster falls from 0.40 to about 0."></div>
</div>
<div>
<p class="chart-title">Known facts lost along the way</p>
<p class="key"><span><i class="lost"></i>Known facts lost</span></p>
<div class="plot" data-chart="stacked-cost" role="img" aria-label="Known facts lost rise from 8.6% after one sentence to 69% after five and 80% after fifty."></div>
</div>
</div>
<details class="numbers">
<summary>Show the numbers</summary>
<table>
<thead><tr><th>Sentences in a row</th><th>Gradient</th><th>Trained forecaster</th><th>Known facts lost</th></tr></thead>
<tbody>
<tr><td>1</td><td>0.74</td><td>0.40</td><td>8.6%</td></tr>
<tr><td>2</td><td>0.44</td><td>0.32</td><td>29%</td></tr>
<tr><td>5</td><td>0.32</td><td>0.32</td><td>69%</td></tr>
<tr><td>10</td><td>0.16</td><td>0.13</td><td>76%</td></tr>
<tr><td>15</td><td>0.17</td><td>0.21</td><td>77%</td></tr>
<tr><td>20</td><td>0.09</td><td>−0.02</td><td>80%</td></tr>
<tr><td>30</td><td>0.12</td><td>0.09</td><td>81%</td></tr>
<tr><td>40</td><td>0.06</td><td>0.06</td><td>81%</td></tr>
<tr><td>50</td><td>0.07</td><td>0.04</td><td>80%</td></tr>
</tbody>
</table>
</details>
<figcaption>48 sequences of 50 sentences on the 1.7B model. Forecasts are made at the start and added up. Scores near zero wobble by chance.</figcaption>
</figure>

The score is 0.74 for the first sentence, 0.44 once a second one is added and 0.16 after ten. By then the model has lost 76% of what it knew. So this shows a model breaking, more than it shows forecasts failing in normal use.

Is the forecast out of date after one sentence, or has the model simply gone too far for it? This test can’t tell. One sentence at double strength scores 0.44 as well. A fresh forecast for the second sentence would show which it is, and we didn’t make one on Qwen3.

We think the adapter is part of the reason. Our tiny model, with all its weights in training, still scores 0.69 after ten sentences, against 0.70 after one. Give it adapters like the ones in the real test, and the score falls from 0.54 to 0.36. An adapter is an *a* × *b*, and *b* starts at zero. The push on *a* is *b*, so at the start it is zero too, and the forecast can’t see that *a* will ever move.

**Say it:** a forecast fades as training moves the model away from where the forecast was made. A second sentence is enough to take it from 0.74 to 0.44.

## Reading the words was not enough <span id="a-gradient-sees-much-of-it-similar-wording-sees-almost-nothing"></span>

The gradient looks only at the starting point. Something that has studied many side effects might know more. [](#fig-unseen) compares seven forecasts on 1,140 sentences, from topics that were kept out of all training.

<figure class="figure" id="fig-unseen">
<p class="chart-title">Forecast score on 1,140 sentences from unseen topics</p>
<p class="small sees">These look inside the model that we then train</p>
<ul class="bars">
<li><span>Gradient that copies Adam</span> <span class="value"><b>0.73</b> <span class="range">0.72 to 0.74</span></span><div class="track" aria-hidden="true"><i class="gradient" style="width:72.8%"></i><u style="left:71.8%;width:2.0%"></u><s style="left:82.8%"></s></div></li>
<li><span>Tuned mix of gradients and text</span> <span class="value"><b>0.73</b> <span class="range">0.71 to 0.73</span></span><div class="track" aria-hidden="true"><i class="other" style="width:72.6%"></i><u style="left:71.5%;width:2.0%"></u><s style="left:82.8%"></s></div></li>
<li><span>Gradient cosine</span> <span class="value"><b>0.69</b> <span class="range">0.67 to 0.69</span></span><div class="track" aria-hidden="true"><i class="other" style="width:68.5%"></i><u style="left:67.4%;width:2.1%"></u><s style="left:82.8%"></s></div></li>
<li><span>Plain gradient</span> <span class="value"><b>0.67</b> <span class="range">0.65 to 0.68</span></span><div class="track" aria-hidden="true"><i class="other" style="width:66.6%"></i><u style="left:65.4%;width:2.3%"></u><s style="left:82.8%"></s></div></li>
</ul>
<p class="small sees">These get only the two texts to read</p>
<ul class="bars">
<li><span>Trained forecaster</span> <span class="value"><b>0.43</b> <span class="range">0.41 to 0.45</span></span><div class="track" aria-hidden="true"><i class="forecaster" style="width:43.2%"></i><u style="left:41.3%;width:3.8%"></u><s style="left:82.8%"></s></div></li>
<li><span>Trained forecaster, built on the other model</span> <span class="value"><b>0.41</b> <span class="range">0.39 to 0.43</span></span><div class="track" aria-hidden="true"><i class="other" style="width:41.3%"></i><u style="left:39.3%;width:4.0%"></u><s style="left:82.8%"></s></div></li>
<li><span>Text similarity</span> <span class="value"><b>0.04</b> <span class="range">0.03 to 0.05</span></span><div class="track" aria-hidden="true"><i class="other" style="width:4.1%"></i><u style="left:3.4%;width:1.4%"></u><s style="left:82.8%"></s></div></li>
</ul>
<figcaption>Gradient cosine divides the plain sum by the length of both lists. Each trained forecaster is an average of three runs. Thin lines show 95% ranges over sentences. The dashed mark is the pass mark, 0.10 above the best gradient.</figcaption>
</figure>

**Text similarity** scores 0.04. “Tajikistan belongs to the continent of” and “Berwick Glacier belongs to the continent of” share nearly every word. The Vantaa sentence made one of them 12 times less likely and the other 2.7 times more likely. Likeness can’t tell hurt from helped, and that is what the score asks. It may still say what will move at all, because facts on the sentence’s own topic did move much further than the rest. (We compared the model’s own internal summaries of the texts, so this isn’t only about spelling.)

**A trained forecaster** learned something real. We measured what 5,000 sentences did to the model, and trained a copy of it on 3,118 of them. It reads a sentence and a fact, and says what the sentence will do to the fact. It got 0.43. With the same training time, more examples stopped helping after 800. Longer training or more topics might still help. We didn’t try.

## The winner had looked inside <span id="a-trained-forecaster-loses-to-the-gradient"></span><span id="can-a-model-beat-its-own-gradient-not-this-way"></span>

0.73 against 0.43 seems to tell its own story: a simple sum beats a model that studied thousands of examples. The first version of this post told it that way.

Both numbers are right, and the story is wrong. You see it when you write down what each one was allowed to look at ([](#table-saw)).

| It may look at | Forecast | Learned from examples? | Score |
| --- | --- | --- | --- |
| The words | Trained forecaster | yes, 3,118 | 0.43 |
| The weights, just before we train them | The sum | no | 0.73 |
| Those weights, and how alike the texts are | Tuned mix | yes, the same 3,118 | 0.73 |
| A copy that has had the training | Train it and ask | no | 0.96 |

*Table: Who saw what. 0.96 is how well two runs from different random starts agree, on 200 sentences where the sum scores 0.74. {#table-saw}*

The **tuned mix** is the fair test. It learned from the same examples as the forecaster, but it could also use the gradients, and it did as well as the sum. So the gap is about what each one could see. It doesn’t show that a sum is smarter than a trained model. What we can say is smaller: once you have the gradients, this forecaster adds almost nothing. Giving its answer to such a mix raised the score by 0.006.

The last row is the rival that is easy to forget. If you have time to train a copy and ask it, do that. The sum is for when you don’t.

**Say it:** the sum won, and it had looked inside the model. Before you explain a gap between two scores, ask what each side was allowed to see.

## Four tests, no clean pass

**Does a model know itself better than others do?** If it had a private sense of how it learns, it should forecast itself better than a stranger can. We let Qwen3 and SmolLM2, both with 1.7B weights, forecast themselves and each other. Each forecast itself better than the other one could, but only by 0.02, and one of three training runs showed no lead at all. So these two showed almost no insight into themselves.

That was one of four tests for the trained forecaster ([](#table-tests)). For the other three we had fixed a pass mark beforehand.

<figure class="figure tabular" id="table-tests">
<table class="verdicts">
<thead><tr><th>Test</th><th>Pass mark</th><th>What happened</th><th>Verdict</th></tr></thead>
<tbody>
<tr><th scope="row">Forecast on topics it had never seen</th><td data-label="Pass mark">Beat the best gradient by 0.10</td><td data-label="Result">0.43 against 0.73</td><td data-label="Verdict"><span class="no">Failed</span></td></tr>
<tr><th scope="row">Forecast itself better than another model can</th><td data-label="Pass mark">No number was fixed</td><td data-label="Result">0.02 ahead, and 0.00 to 0.03 across three seeds</td><td data-label="Verdict"><span class="part">Too small to call</span></td></tr>
<tr><th scope="row">Stay useful after 50 sentences in a row</th><td data-label="Pass mark">Keep half its score</td><td data-label="Result">Kept a tenth of it, as every method collapsed</td><td data-label="Verdict"><span class="no">Failed</span></td></tr>
<tr><th scope="row">Choose which 10 of 30 facts to learn</th><td data-label="Pass mark">Lower the log-probability of known facts less than trial and error on the same compute</td><td data-label="Result">It did. It also lost fewer facts, 74% against 81%</td><td data-label="Verdict"><span class="part">Met, but does not count</span></td></tr>
</tbody>
</table>
<figcaption>Four tests of the trained forecaster. A seed is the random start of one training run; we trained each forecaster three times.</figcaption>
</figure>

<span id="better-choices-help-a-little"></span>The last row passed on paper only. The tests before it had failed, so we count it as a first look. And better forecasts didn’t mean better choices. The gradient’s picks lost 80%, and so did picks by the damage we had measured for each sentence. Two random picks lost 81% and 84%. (Trial and error was one of them, because the same compute didn’t pay for a single trial.) The forecaster’s picks lost 74%, but it forecasts worse than the gradient, so we can’t say that its forecasts are the reason. Whoever chose, ten sentences in a row cost the model about three quarters of what it knew or more.

## What you could do with this <span id="what-we-would-try-next"></span>

This part is a suggestion. We haven’t tried it in a real project.

**Fine-tuning** means training a finished model further on your own examples. Before you do, write down a few hundred questions that the model must go on getting right. Work out their gradients once, and compare them with the gradients of your examples. The questions that are pulled the wrong way are your watch list. Test those first, and test them after every round.

- **It can tell you where to look first.** The order is mostly right. Once the gradients of your questions are there, a forecast costs a fraction of a training run.
- **It can’t tell you that you are safe.** It doesn’t say how much will be lost, it is weakest on the topic you are teaching, and it fades as training moves the model. Always test afterwards. A fresh forecast after each round may do better than the old one. We haven’t tested that on Qwen3.
- **It can’t repair a rough recipe.** Smaller steps, or old facts mixed in with the new ones, should come first.

The next thing we would build is a forecaster that learns only the gradient’s mistakes. We know where to look for them: on the sentence’s own topic.

## Explain it to someone

Try each of these out loud before you open it.

<details class="qa"><summary>Why does teaching a model about one city change another?</summary><p>Because the model has no separate place for each fact. All of them are stored in the same weights. When training pushes those weights to make the new sentence more likely, every other fact that uses them moves too.</p></details>
<details class="qa"><summary>What is a gradient, without the maths?</summary><p>It is a list with one entry for every weight in the model. Each entry says which way to push that weight to make one particular sentence more likely, and how much it matters. Training follows that list.</p></details>
<details class="qa"><summary>How can you know what training will break before you train?</summary><p>You make two lists of pushes on the untouched model, one for the sentence and one for the fact. If they mostly push the same way, the sentence will help the fact. If they mostly pull opposite ways, it will hurt it. Multiply and add up, and you have the forecast. It is quick and rough. If you have time to train a copy and ask it, you will know much better.</p></details>
<details class="qa"><summary>So a score of 0.73 means it is right 73% of the time?</summary><p>No. The score compares two orders. 1 means that the forecast has the same order as the measurement, and 0 means that it has nothing to do with it. 0.73 is a good match in general with some bad misses in it, like Paris.</p></details>
<details class="qa"><summary>The forecast gets 0.98 for gentle training. Why not always train gently?</summary><p>Because gentle training taught almost nothing: the taught answer came first 8% of the time, and most of those were probably true facts it already knew. You could take many more gentle steps, but then you walk just as far. Our tiny model learned with 64 steps at an eighth of the strength, and the forecast got 0.65, no better than the 0.70 for eight normal steps.</p></details>
<details class="qa"><summary>Can’t you just look for facts that sound like the sentence?</summary><p>That scored 0.04, hardly better than guessing. Two facts can use nearly the same words and be pushed in opposite directions. Likeness may tell you that a fact will move. It doesn’t tell you whether that helps or hurts.</p></details>
<details class="qa"><summary>Couldn’t the model tell you itself what it is about to forget?</summary><p>Not in our test. We trained a copy of the model to do that, on more than 3,000 measured examples, and it got 0.43. It forecast itself only 0.02 better than another model did, which is too little to call.</p></details>
<details class="qa"><summary>So a simple sum beats a trained model?</summary><p>Not on equal terms. The sum is worked out from the exact weights that training starts from, while the trained forecaster only reads text. A trained mix that could use the gradients too did as well as the sum.</p></details>
<details class="qa"><summary>Do bigger models have the same problem?</summary><p>Less of it. The 0.6B model lost 14.3% of its facts to one sentence and the 8B model 3.7%. But the bigger models also learned fewer of the sentences, so part of the difference is that the lesson landed softer. We didn’t test anything above 8B.</p></details>
<details class="qa"><summary>Does “lost” mean that the model has forgotten the fact?</summary><p>Not quite. It means that another answer has moved into first place. The right one may still be a close second, and some facts were shaky to begin with. It is the measure a user would notice, because the first guess is what the model says.</p></details>

## What we can’t say yet <span id="what-this-does-not-show"></span>

- **We tested one family of models on short facts.** That is Qwen3 up to 8B, before any chat training, with SmolLM2 as a second model in the main test. Instructions, code and long documents may behave differently.
- **We used one training recipe.** It was a small LoRA adapter (rank 8) and eight steps. Full fine-tuning changes all of a model’s weights and may spread the damage in another way.
- **The 0.73 ranks sentences, for one fact at a time.** You would ask it the other way round: which facts will this sentence hurt? For that we have the five examples and the counts for the five facts hurt most.
- **Facts could only be lost.** All 200 began as the model’s first guess, so any shift could only knock them out. Some of the 9% is probably churn among answers that were close to begin with.
- **The tiny model shows how it works, not how much.** It has 749 weights and knows nothing but its twelve cities. Every claim about language models here comes from the test on Qwen3 and SmolLM2.

## Run it yourself <span id="the-code"></span>

There is [a small notebook](/notebooks/forecast-own-learning-small.ipynb) with everything we did on the tiny models. It runs in about three minutes on a laptop, without a GPU, or you can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/forecast-own-learning-small.ipynb). Change something, and guess what will happen before you run it. Three to start with:

- Let the model learn its 36 facts more firmly before you teach it anything (`until=-0.1`). Does a false sentence cost more of them, or fewer?
- Teach it something that is already true, such as “Cairo is in Africa”. Does everything else stay where it is?
- Take 64 steps at an eighth of the strength. Is the forecast better when the steps are small?

The real test is in [the big notebook](/notebooks/forecast-own-learning.ipynb), with all its result tables at the end. It needs a GPU, and we recommend an A100. Set `MODE = "pilot"` for a short run that stops after the first check, whether the side effects are real and repeat. You can [open that one in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/forecast-own-learning.ipynb) too.

<h2 class="bare" id="built-on">Built on</h2>

- [CounterFact](https://huggingface.co/datasets/azhx/counterfact): the facts and the deliberately false sentences
- [GradSim](https://arxiv.org/html/2407.12828): gradient similarity as an indicator of how an edit spreads
- [Alignment Forecasting](https://arxiv.org/html/2609.35805v2): predicting misalignment from training data
- [Simfluence](https://arxiv.org/abs/2303.08114): simulating training runs, including how examples interact
- [SCoL](https://arxiv.org/pdf/2605.07076): models that choose which of their layers to update
