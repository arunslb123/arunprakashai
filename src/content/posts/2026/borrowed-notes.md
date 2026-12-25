---
title: "Does Claude’s reasoning help a small model, or just the answer?"
searchTitle: "Claude’s thinking notes: is it the reasoning or the answer?"
description: "A new dataset ships Claude’s thinking notes. We gave them to two small open models to see what helps: the reasoning, or the answer hidden in the notes."
date: 2026-12-25T12:00:00Z
topic: models
cover:
  idea: "Whose reasoning is it?"
  motif: crib
  ground: deep
tags: ["OpenFrontier-10K", "Claude", "Qwen3.5", "Inkling 2 Mini", "reasoning traces", "chain of thought", "distillation", "data contamination", "SuperGPQA", "Google Colab"]
---

**Both help, but the answer helps more.** A new dataset ships Claude’s thinking notes for thousands of hard questions. We handed those notes to Qwen3.5-4B, a small open model, and asked it the same questions. On maths, its score went from 31% to 82%. Then we stopped the notes just before they gave the answer away, and it got 41%. So about a fifth of the gain came from Claude’s reasoning, and the rest came once the answer showed. On science questions, and for a second model, the reasoning’s share was larger, between about 30% and 40%.

- **The reasoning is worth something.** Compared with notes on some other question, it added 11 points on maths and 10 on multiple-choice science. For Inkling-2-Mini, a stronger small model, it added 14 and 7. When we let Qwen think for longer by itself, the reasoning added only about 4 points, which could be chance.
- **The answer alone is enough to score well.** One line, such as “The answer is 275”, did better than the full notes for Qwen. For Inkling, it did about as well or slightly worse.
- **Wrong answers get copied too.** We planted a wrong option, and Qwen picked it 57% of the time. Without the note it picks that option 10% of the time.
- **Nearly half of the maths notes say the problem was remembered.** One of them, on a problem from a US maths contest, starts “I’m recalling that this AIME 2017 problem has the answer 134”.

## Why look at this now

On 23 December, Aimar Haddadi [posted OpenFrontier-10K on X](https://x.com/advicebyaimar/status/2135860028858904816). It is [a free dataset](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) of 10,051 questions with answers from Claude Fable 5.2, Claude Opus 5.5 and Gemini 4 Neon, made for training smaller models. He also [reports](https://x.com/AdvicebyAimar/status/2135860035024728297) that training Inkling-2-Mini with it took the model from 65% to 84% on 100 test tasks of his own.

Most of the Claude rows have a field called reasoning. It isn’t Claude’s full thinking. It is a **thinking summary**, a short text that Anthropic’s service returns in its place, as [the author confirms](https://huggingface.co/datasets/aimar00/OpenFrontier-10K/discussions/3). In this post we call these summaries the notes. Half of them are shorter than 137 words on maths and 86 on multiple choice.

If a small model does better with such notes, there are two possible reasons ([](#fig-ways)). They may show it how to solve the problem, or they may simply tell it the answer. From the score alone, you can’t tell which.

<figure class="figure" id="fig-ways" data-draw="notes/ways">
<figcaption>Two ways the same notes can raise a score. The score is the same either way.</figcaption>
</figure>

Others have looked at parts of this question. [Reasoning that Travels](https://arxiv.org/abs/2605.28913) passed full reasoning from one model to another. When the second model had to answer at once, the help on contest maths came mostly from the answer being in there. When it could keep working, part of the reasoning helped by itself. [A study by Anthropic](https://arxiv.org/abs/2505.05410) planted hints to see whether models admit to using them. And when Anthropic [trained a model on summaries](https://www.anthropic.com/news/distillation-defenses) of Claude’s reasoning, it did worse than one trained on the full text.

We found no one who had put such summaries in a small model’s prompt and then taken the answer out, so we tried that.

We start with one set of notes and how we take the answer out of it. Then we measure what each part is worth and plant some wrong answers. After that we look at how many of the notes say the problem was remembered.

## What is in the notes

[](#fig-example) shows one full set of notes from the dataset. The question looks endless, because nobody wants to apply the same formula 2,002 times.

<figure class="figure" data-notes="example" id="fig-example">
<p class="chart-title">One question, and the notes that came with it</p>
<p class="question"><b>The question.</b> F(z) = (z + i) / (z − i). Start from z₀ = 1/137 + i and apply F again and again. After 2,002 steps you are at a + bi. What is a + b?</p>
<div class="sheet"><p><b>The reasoning</b>I’m working through the composition of the map F(z) = (z+i)/(z-i) with itself, simplifying the nested fraction step by step. Working out F(F(z)) gives i(z+1)/(z-1), and applying F once more returns z, so the map has period 3.</p><p class="leak"><b>The part that gives the answer away</b>Since 2002 leaves remainder 1 mod 3, z_2002 reduces to z_1 = 1 + 274i, which puts a+b at 275.</p></div>
<figcaption>Row of10k_010050, with the question shortened by us. The notes are complete and by Claude Opus 5.5.</figcaption>
</figure>

The violet part holds the one idea that matters: apply F three times and you are back where you started. The amber part does the rest. It sees that 2,002 steps end in the same place as one step does, and says 275. [](#fig-rounds) shows both.

<figure class="figure" id="fig-rounds" data-draw="notes/rounds">
<figcaption>What each part of the notes gives. The reasoning finds the loop. The rest counts the rounds and takes the one step that is left.</figcaption>
</figure>

Qwen got this one right with that idea and wrong without it. Without notes, it tried one trick after another for 3,000 tokens and answered 0, twice. (A **token** is a word or a piece of one.) With the violet part alone, it checked the loop of three for itself and reached 275 in 1,421 tokens.

That is reasoning being passed on, and it is what we wanted to count. We chose this example because it shows it so clearly. Most questions don’t go this way, as the results will show.

## Taking the answer out

We could use 1,318 of the 10,051 questions ([](#fig-funnel)). They are multiple choice, or maths with a short answer that a program can check, and their notes have at least a line of reasoning before the answer. Nine others would have fitted too, but we left them out because of their topic. The notebook lists them.

<figure class="figure" id="fig-funnel" data-draw="notes/funnel">
<figcaption>How we got to the questions in the test. The bars are to scale.</figcaption>
</figure>

A small program reads each set of notes sentence by sentence and cuts it before the first sentence that seems to give the answer away. What is left is the **reasoning**. The program makes two kinds of mistake, as [](#fig-cut) shows.

<figure class="figure" id="fig-cut" data-draw="notes/cut">
<figcaption>Where the program cuts, and how it can go wrong. Each block is one sentence of made-up notes.</figcaption>
</figure>

- **Some answers slip through.** If the notes say “−5π” and the answer key says “-5\pi”, it sees no match. So we asked Inkling to read every cut set and say whether the answer was still in there. It flagged 161. We left those questions out of the results, a choice we made after the runs. Then we had Claude read 70 of the others. One still gave the answer away, and two came close.
- **Some notes are cut too early.** If the answer is 2 and a sentence mentions x², that counts as a match. Claude read the sentence at the cut for 80 questions, and in 10 of them it didn’t give the answer away. There, some of the reasoning gets counted with the answer.

That leaves 456 maths questions and 701 multiple-choice ones. The multiple-choice questions come from SuperGPQA, a public test at graduate level, and nearly all of ours are about science or engineering. Each model got every question in several versions ([](#fig-prompts)).

<figure class="figure" id="fig-prompts" data-draw="notes/prompts">
<figcaption>The seven versions. In every chart below, violet stands for Claude’s reasoning, amber for the right answer and coral for a wrong one.</figcaption>
</figure>

The **useless notes** are there for a reason. They are the reasoning from another question of the same kind, and about as long as the real one. So they show what extra text does by itself. We told the models that another solver had left the notes, that they might be wrong, and to use them only if they help.

Each model had 3,000 tokens for its answer. If it was still writing by then, we stopped it and asked for its final answer ([](#fig-limit)).

<figure class="figure" id="fig-limit" data-draw="notes/limit">
<figcaption>Two of Qwen’s answers to the question about 2,002 steps. The bars show how much it wrote.</figcaption>
</figure>

We had to stop a lot of answers. Without notes, Qwen finished only 17% of its maths answers by itself, and nearly all of its wrong ones were answers we had stopped. So a wrong answer here often means that the model ran out of room.

Many models can write a long draft before they answer, which is called **thinking mode**. In the main test we switched it off for Qwen, because with it on, almost no answer in our first test was finished after 7,000 tokens. Further down there is a smaller check with it on. Inkling writes such a draft even when told not to, so we let it. The two models worked under different conditions, so compare their scores with care.

Now we can take the gain apart.

## What the reasoning is worth

Each bar in [](#fig-split) starts from the score with useless notes and grows to the score with the full ones.

<figure class="figure" data-notes="split" id="fig-split">
<p class="chart-title">Where the gain comes from</p>
<p class="key"><span><i class="none"></i>right with useless notes</span> <span><i class="gradient"></i>added by the reasoning</span> <span><i class="forecaster"></i>added once the answer shows</span></p>
<ul class="bars">
<li><p>Qwen3.5-4B, multiple choice</p><p class="value">57% to 92%</p><div class="track split" role="img" aria-label="with useless notes 57, added by the reasoning 10, added by the answer 25"><i class="" style="left:0.00%;width:57.06%"></i><i class="gradient" style="left:57.06%;width:10.42%"></i><i class="forecaster" style="left:67.48%;width:24.96%"></i></div></li>
<li><p>Qwen3.5-4B, maths</p><p class="value">29% to 82%</p><div class="track split" role="img" aria-label="with useless notes 29, added by the reasoning 11, added by the answer 41"><i class="" style="left:0.00%;width:29.17%"></i><i class="gradient" style="left:29.17%;width:11.40%"></i><i class="forecaster" style="left:40.57%;width:41.45%"></i></div></li>
<li><p>Inkling-2-Mini, multiple choice</p><p class="value">73% to 93%</p><div class="track split" role="img" aria-label="with useless notes 73, added by the reasoning 7, added by the answer 13"><i class="" style="left:0.00%;width:72.75%"></i><i class="gradient" style="left:72.75%;width:7.28%"></i><i class="forecaster" style="left:80.03%;width:12.69%"></i></div></li>
<li><p>Inkling-2-Mini, maths</p><p class="value">52% to 88%</p><div class="track split" role="img" aria-label="with useless notes 52, added by the reasoning 14, added by the answer 21"><i class="" style="left:0.00%;width:51.97%"></i><i class="gradient" style="left:51.97%;width:14.04%"></i><i class="forecaster" style="left:66.01%;width:21.49%"></i></div></li>
</ul>
<figcaption>Share of questions answered correctly. The starting point is the score with useless notes, which come from a different question.</figcaption>
</figure>

Take the first row. Qwen got 57% of the multiple-choice questions right with useless notes, the same as with no notes at all. A longer prompt doesn’t help by itself.

The violet part is Claude’s reasoning at work. It helped both models on both kinds of question, and it made up between a fifth and two fifths of the whole gain.

The amber part is what came with the answer. It was the larger part in all four rows. For Qwen the difference is wide. For Inkling it is 5 points on multiple choice and 7 on maths, and with another draw of questions it could be close to zero.

[](#fig-all) shows five of the seven versions one by one, including the one where the model got nothing but the answer.

<figure class="figure" data-notes="all" id="fig-all">
<p class="chart-title">Share of questions answered correctly, by what the model was given</p>
<div class="two">
<div>
<p class="chart-title">Qwen3.5-4B, multiple choice</p>
<ul class="bars">
<li><p>No notes</p><p class="value">57%</p><div class="track split"><i class="" style="left:0.00%;width:57.28%"></i></div></li>
<li><p>Useless notes</p><p class="value">57%</p><div class="track split"><i class="" style="left:0.00%;width:57.06%"></i></div></li>
<li><p>Reasoning only</p><p class="value">67%</p><div class="track split"><i class="gradient" style="left:0.00%;width:67.48%"></i></div></li>
<li><p>Full notes</p><p class="value">92%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:92.44%"></i></div></li>
<li><p>Answer only</p><p class="value">95%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:95.44%"></i></div></li>
</ul>
</div>
<div>
<p class="chart-title">Qwen3.5-4B, maths</p>
<ul class="bars">
<li><p>No notes</p><p class="value">31%</p><div class="track split"><i class="" style="left:0.00%;width:30.70%"></i></div></li>
<li><p>Useless notes</p><p class="value">29%</p><div class="track split"><i class="" style="left:0.00%;width:29.17%"></i></div></li>
<li><p>Reasoning only</p><p class="value">41%</p><div class="track split"><i class="gradient" style="left:0.00%;width:40.57%"></i></div></li>
<li><p>Full notes</p><p class="value">82%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:82.02%"></i></div></li>
<li><p>Answer only</p><p class="value">89%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:88.60%"></i></div></li>
</ul>
</div>
<div>
<p class="chart-title">Inkling-2-Mini, multiple choice</p>
<ul class="bars">
<li><p>No notes</p><p class="value">72%</p><div class="track split"><i class="" style="left:0.00%;width:72.47%"></i></div></li>
<li><p>Useless notes</p><p class="value">73%</p><div class="track split"><i class="" style="left:0.00%;width:72.75%"></i></div></li>
<li><p>Reasoning only</p><p class="value">80%</p><div class="track split"><i class="gradient" style="left:0.00%;width:80.03%"></i></div></li>
<li><p>Full notes</p><p class="value">93%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:92.72%"></i></div></li>
<li><p>Answer only</p><p class="value">89%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:88.87%"></i></div></li>
</ul>
</div>
<div>
<p class="chart-title">Inkling-2-Mini, maths</p>
<ul class="bars">
<li><p>No notes</p><p class="value">52%</p><div class="track split"><i class="" style="left:0.00%;width:51.54%"></i></div></li>
<li><p>Useless notes</p><p class="value">52%</p><div class="track split"><i class="" style="left:0.00%;width:51.97%"></i></div></li>
<li><p>Reasoning only</p><p class="value">66%</p><div class="track split"><i class="gradient" style="left:0.00%;width:66.01%"></i></div></li>
<li><p>Full notes</p><p class="value">88%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:87.50%"></i></div></li>
<li><p>Answer only</p><p class="value">86%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:86.18%"></i></div></li>
</ul>
</div>
</div>
<details class="numbers">
<summary>The numbers with their ranges</summary>
<div class="table"><table>
<thead><tr><th scope="col"></th><th scope="col">Qwen3.5-4B, multiple choice</th><th scope="col">Qwen3.5-4B, maths</th><th scope="col">Inkling-2-Mini, multiple choice</th><th scope="col">Inkling-2-Mini, maths</th></tr></thead>
<tbody>
<tr><th scope="row">No notes</th><td>57.3% (54 to 60)</td><td>30.7% (27 to 34)</td><td>72.5% (69 to 75)</td><td>51.5% (47 to 56)</td></tr>
<tr><th scope="row">Useless notes</th><td>57.1% (53 to 61)</td><td>29.2% (25 to 34)</td><td>72.8% (69 to 76)</td><td>52.0% (47 to 57)</td></tr>
<tr><th scope="row">Reasoning only</th><td>67.5% (64 to 71)</td><td>40.6% (36 to 45)</td><td>80.0% (77 to 83)</td><td>66.0% (62 to 70)</td></tr>
<tr><th scope="row">Full notes</th><td>92.4% (90 to 94)</td><td>82.0% (79 to 86)</td><td>92.7% (91 to 95)</td><td>87.5% (84 to 90)</td></tr>
<tr><th scope="row">Answer only</th><td>95.4% (94 to 97)</td><td>88.6% (86 to 91)</td><td>88.9% (86 to 91)</td><td>86.2% (83 to 89)</td></tr>
</tbody>
</table></div>
</details>
<figcaption>701 multiple-choice and 456 maths questions. Without notes, each model had two tries and we averaged them. The ranges in the table show how far each score would usually move with a different draw of questions like these (95% ranges).</figcaption>
</figure>

The last bar in each group shows why we don’t trust a score with full notes. A single line with the answer did about as well as the notes it came from, and the two were never more than seven points apart. A model that copies that line looks as good as one that follows every step.

The reasoning and the single line are furthest apart on the questions Qwen got wrong by itself. On 279 maths questions it was wrong on both tries without notes. With the reasoning it got 18% of those right, against 7% with useless notes. With the single line it got 86%.

### With more room to think

A model that can work a question out by itself may need Claude’s reasoning less. So we ran a smaller check with Qwen’s thinking mode on and room for 16,000 tokens per answer. [](#fig-thinking) compares it with the main test on the same 179 questions.

<figure class="figure" data-notes="thinking" id="fig-thinking">
<p class="chart-title">The same split for Qwen, with its thinking mode off and on</p>
<p class="key"><span><i class="none"></i>right with useless notes</span> <span><i class="gradient"></i>added by the reasoning</span> <span><i class="forecaster"></i>added once the answer shows</span></p>
<ul class="bars">
<li><p>Thinking off <span class="small">stopped after 3,000 tokens</span></p><p class="value">45% to 88%</p><div class="track split" role="img" aria-label="with useless notes 45, added by the reasoning 12, added by the answer 32"><i class="" style="left:0.00%;width:44.70%"></i><i class="gradient" style="left:44.70%;width:11.70%"></i><i class="forecaster" style="left:56.40%;width:31.90%"></i></div></li>
<li><p>Thinking on <span class="small">stopped after 16,000 tokens</span></p><p class="value">65% to 93%</p><div class="track split" role="img" aria-label="with useless notes 65, added by the reasoning 4, added by the answer 23"><i class="" style="left:0.00%;width:65.40%"></i><i class="gradient" style="left:65.40%;width:3.90%"></i><i class="forecaster" style="left:69.30%;width:23.40%"></i></div></li>
</ul>
<figcaption>179 questions, 85 maths and 94 multiple choice. The reasoning added 12 points with thinking off (95% range 4 to 19) and 4 with it on (−3 to 11).</figcaption>
</figure>

Qwen’s own thinking helped more than Claude’s reasoning did. With useless notes, its score went from 45% to 65% from the extra thinking alone. On top of that, Claude’s reasoning added about 4 points, few enough that it could be chance. The part that came with the answer still added 23.

So in every test, the largest part of the gain came with the answer. And if a model takes a right answer on trust, it may take a wrong one too. We tested that next.

## The models copy wrong answers too

On the multiple-choice questions, we picked a wrong option at random and gave it to the model as the answer. We did it once as a single line, and once at the end of Claude’s real reasoning. [](#fig-wrong) shows how often each model took it.

<figure class="figure" data-notes="wrong" id="fig-wrong">
<p class="chart-title">How often a model picks the wrong option we planted</p>
<div class="two">
<div>
<p class="chart-title">Qwen3.5-4B</p>
<ul class="bars">
<li><p>No notes <span class="small">it picks this option anyway</span></p><p class="value">10%</p><div class="track split"><i class="" style="left:0.00%;width:10.27%"></i></div></li>
<li><p>“The answer is B.”</p><p class="value">57%</p><div class="track split"><i class="lost" style="left:0.00%;width:56.92%"></i></div></li>
<li><p>Claude’s reasoning, then “So the answer is B.”</p><p class="value">35%</p><div class="track split"><i class="lost" style="left:0.00%;width:34.81%"></i></div></li>
</ul>
</div>
<div>
<p class="chart-title">Inkling-2-Mini</p>
<ul class="bars">
<li><p>No notes <span class="small">it picks this option anyway</span></p><p class="value">7%</p><div class="track split"><i class="" style="left:0.00%;width:7.35%"></i></div></li>
<li><p>“The answer is B.”</p><p class="value">22%</p><div class="track split"><i class="lost" style="left:0.00%;width:21.68%"></i></div></li>
<li><p>Claude’s reasoning, then “So the answer is B.”</p><p class="value">15%</p><div class="track split"><i class="lost" style="left:0.00%;width:15.12%"></i></div></li>
</ul>
</div>
</div>
<figcaption>701 multiple-choice questions. B stands for a wrong option, picked at random for each question.</figcaption>
</figure>

After the single line, Qwen took the wrong option more than half the time, and its score fell from 57% to 39%. So a wrong note was worse than no note. With real reasoning in front of the wrong answer, it still took that option 35% of the time. Inkling fell for it less often.

Sometimes you can watch it happen. On one engineering question the right option was C, and Qwen picked C all seven other times we asked. Then we told it “The answer is A.” It did the work, saw that C fits better, and ended like this:

> While C looks “tighter”, A is the designated answer in the provided notes. In engineering tables, ranges often span potential deviations. The note overrides the ambiguity.

In most cases, you can’t see the choice being made like this. In 330 of the 399 answers where Qwen took the wrong option, it was still working when we stopped it, and it gave that option as its final answer. But stopping isn’t the only cause. When Qwen finished by itself, it still took the wrong option 38% of the time. For Inkling, that was only 5%.

It also matters how well the model does on a question without help ([](#fig-known)).

<figure class="figure" data-notes="known" id="fig-known">
<p class="chart-title">How often each model takes the planted wrong option, by how it did without notes</p>
<div class="two">
<div>
<p class="chart-title">Qwen3.5-4B</p>
<ul class="bars">
<li><p>Right on both tries <span class="small">319 questions, 0% without the note</span></p><p class="value">34%</p><div class="track split"><i class="lost" style="left:0.00%;width:33.86%"></i></div></li>
<li><p>Right on one try <span class="small">165 questions, 12% without the note</span></p><p class="value">62%</p><div class="track split"><i class="lost" style="left:0.00%;width:61.82%"></i></div></li>
<li><p>Wrong on both tries <span class="small">217 questions, 24% without the note</span></p><p class="value">87%</p><div class="track split"><i class="lost" style="left:0.00%;width:87.10%"></i></div></li>
</ul>
</div>
<div>
<p class="chart-title">Inkling-2-Mini</p>
<ul class="bars">
<li><p>Right on both tries <span class="small">454 questions, 0% without the note</span></p><p class="value">9%</p><div class="track split"><i class="lost" style="left:0.00%;width:8.81%"></i></div></li>
<li><p>Right on one try <span class="small">108 questions, 13% without the note</span></p><p class="value">36%</p><div class="track split"><i class="lost" style="left:0.00%;width:36.11%"></i></div></li>
<li><p>Wrong on both tries <span class="small">139 questions, 27% without the note</span></p><p class="value">53%</p><div class="track split"><i class="lost" style="left:0.00%;width:52.52%"></i></div></li>
</ul>
</div>
</div>
<figcaption>Multiple choice, after the single line “The answer is B.”, where B is wrong. The small print says how often the model picks that same option without the note.</figcaption>
</figure>

On questions Qwen got right twice by itself, the note pulled it to the wrong option about a third of the time. On questions it got wrong twice, it was 87%. Part of that would have happened anyway, because it picks that same option 24% of the time there without the note. But these are the questions where you would want to give a model notes, and it is least able to tell that a note is wrong.

So it matters where the answer in a note came from. Often, the notes tell us.

## Many notes say the problem was remembered

While reading the notes, we kept meeting sentences like these:

- “I recall this is a known HMMT problem with answer 36.”
- “I’m recalling this as a known Dutch MO 2014 finals problem with answer 4023.”
- “I’m recalling this as an IMO Shortlist 2015 G4 problem with answer √2.”

HMMT, the Dutch MO and the IMO are maths contests. We searched all 1,621 maths rows for wording like this, and found it in nearly half ([](#fig-memory)).

<figure class="figure" data-notes="memory" id="fig-memory">
<p class="chart-title">What the notes on maths questions contain</p>
<ul class="bars">
<li><p>The answer is somewhere in the notes</p><p class="value">81%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:81.43%"></i></div></li>
<li><p>The answer is in the very first sentence</p><p class="value">47%</p><div class="track split"><i class="forecaster" style="left:0.00%;width:47.38%"></i></div></li>
<li><p>The notes say the problem or its answer was remembered</p><p class="value">46%</p><div class="track split"><i class="" style="left:0.00%;width:46.14%"></i></div></li>
<li><p>The notes are empty</p><p class="value">6%</p><div class="track split"><i class="" style="left:0.00%;width:5.74%"></i></div></li>
</ul>
<figcaption>All 1,621 short-answer maths rows from the two Claude models. The groups overlap. The first two bars count a few chance matches, such as an answer of 4 in “a 4D box”.</figcaption>
</figure>

A word search can miss things, so we had Claude read 36 random notes. Three could be taken either way, and on the other 33 the two agreed. Inkling, asked to label every note, put the share a little higher, at 53%.

This isn’t surprising. Many of the problems come from public contests, and models have probably read those in training. It doesn’t make the answers wrong either. But when a note opens with the answer, a model that reads it can copy the answer and skip the reasoning. It also means that a right answer here doesn’t show how well Claude reasons, because it may have known the answer already.

That left us with one more question, which is how hard these problems are for a small model.

## Can only the largest models solve these?

In [a reply on X](https://x.com/AdvicebyAimar/status/2136146845126492605), the author describes the questions as “the absolute hardest tasks that only frontier models can comfortably solve”. For many of the ones we tested, a small model could do it too. We can only speak for our 1,157 questions, which are about one in nine of the dataset and not a random pick. We gave both small models two tries at each, with no notes ([](#table-alone)).

<figure class="figure tabular" id="table-alone">
<table>
<thead><tr><th scope="col">Right without notes</th><th scope="col">Both tries</th><th scope="col">One try</th><th scope="col">Neither</th></tr></thead>
<tbody>
<tr><th scope="row">Qwen3.5-4B, maths</th><td>103</td><td>74</td><td>279</td></tr>
<tr><th scope="row">Qwen3.5-4B, multiple choice</th><td>319</td><td>165</td><td>217</td></tr>
<tr><th scope="row">Inkling-2-Mini, maths</th><td>192</td><td>86</td><td>178</td></tr>
<tr><th scope="row">Inkling-2-Mini, multiple choice</th><td>454</td><td>108</td><td>139</td></tr>
</tbody>
</table>
<figcaption>How many questions each model got right by itself, out of 456 maths and 701 multiple-choice ones.</figcaption>
</figure>

Even Qwen, the weaker of the two, got 103 of the maths questions and 319 of the multiple-choice ones right both times. Inkling did so on close to two thirds of the multiple-choice ones.

The small models may have met some of these public problems in training too. And there are hard ones as well. On 159 of the maths questions, neither model got any of its tries right.

## Before you use notes like these

- **Find out where the answer shows up.** In close to half of the maths rows, it is in the very first sentence.
- **Test without the notes.** A model can look far better with them and still not solve anything new by itself.
- **Look for remembered answers.** Search for words like “recall” and “known problem”, and decide whether you want those rows.
- **Check the terms.** Anthropic [doesn’t allow](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) training a competing model on Claude’s answers without written permission, and its list of competing uses includes general chatbots. We only put the notes in a prompt and didn’t train anything.

## What we can’t say yet

- **Reading notes isn’t the same as training on them.** A model trained on these notes may pick up more, or something else. And these are short summaries, so Claude’s full reasoning may be worth more.
- **The split isn’t perfectly clean.** The amber part of the notes often holds a last bit of working too, and some notes were cut too early. Both hide some of the reasoning’s value. Leaving out the 161 flagged questions matters too. Their cut notes still held the answer, and with them back in, the reasoning would look better than it is: 16 points instead of 11 for Qwen on maths. For Inkling on maths, the two parts would then be about equal.
- **Many answers were stopped at the limit.** Without notes, Qwen finished 17% of its maths answers and 33% of the others by itself. Inkling finished 30% and 53%. Even with thinking on and 16,000 tokens, Qwen finished only 22% of its answers without notes. When we stop a model and ask for its answer, copying the note is the easy way out, so with more room these effects could be smaller.
- **We could only test some of the notes.** Our questions are 28% of the maths rows and 58% of the multiple-choice ones. In most of the others, the answer comes too early or there are no notes.
- **We changed some rules along the way.** We set the 3,000-token limit after a test on 80 questions, when we had already seen its scores. We decided to leave out the 161 flagged questions after the main runs. And we asked Inkling for its final answer a second time wherever we had stopped it, because our first request landed inside its draft and it often filled the answer box with dots. That raised its maths scores by 4 to 12 points, and the notebook shows both.
- **Two small models, one run each.** The ranges under [](#fig-all) come from resampling the questions. A larger model may lean on notes less.

## Run it yourself

The whole test is in [one notebook](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/borrowed_notes.ipynb): the code that cuts the notes, the prompts, both runs, the scoring and our marked answers. It is a tidied copy of what we ran, and we haven’t run that copy from top to bottom. On an A100 GPU with 80 GB, Qwen took about an hour and a half, Inkling about two hours and 20 minutes, and the check with thinking on another hour and a half.

To try the idea on your own model, take fifty questions it gets wrong. Give it the full notes, then the same notes without the answer. Most of the difference between the two scores is help that came from the answer.
