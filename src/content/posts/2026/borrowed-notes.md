---
title: "Does Claude’s reasoning help a small model, or just the answer?"
searchTitle: "Claude’s thinking notes: is it the reasoning or the answer?"
description: "Give a small model Claude’s notes and its maths score jumps. Take them away just before you ask for its final answer, and most of the jump is gone."
date: 2026-12-25T12:00:00Z
updated: 2026-12-26
topic: models
cover:
  idea: "Whose reasoning is it?"
  motif: crib
  ground: deep
tags: ["OpenFrontier-10K", "Claude", "Qwen3.5", "Inkling 2 Mini", "reasoning traces", "chain of thought", "distillation", "data contamination", "placebo", "bootstrap", "evaluation", "SuperGPQA", "PyTorch", "Google Colab"]
---

**Claude’s reasoning helps a small model. The answer inside the notes lifts its score more. But on maths our main model, Qwen, got most of that extra by reading the answer off the note at the end.** We gave two small open models hard questions, with Claude’s notes on each one in the prompt. The notes are short summaries of Claude’s thinking, from a new dataset. (We trained neither model on them.) Then we took the notes apart: the answer cut out, notes on a different question, only the answer, a wrong answer. Most of Qwen’s maths answers ran into our length limit, and then we stopped it and asked for its final answer. In a second run, with Qwen3.5-4B alone, we took the note away just before we asked. [](#table-scores) shows what was left on maths.

<figure class="figure tabular" id="table-scores"><table>
<thead><tr><th scope="col">What Qwen got</th><th scope="col">Right</th><th scope="col">Right, if we take the note away at the end</th></tr></thead>
<tbody>
<tr><th scope="row">Useless notes, from a different question</th><td>29%</td><td>30%</td></tr>
<tr><th scope="row">The reasoning, without the answer</th><td>41%</td><td>40%</td></tr>
<tr><th scope="row">The full notes</th><td>87%</td><td>52%</td></tr>
<tr><th scope="row">Only the answer</th><td>86%</td><td>48%</td></tr>
</tbody>
</table><figcaption>All 456 maths questions, second run. Answers that Qwen finished by itself count in both columns. In the first run the full notes got 82%. We don’t know why they did better this time. The other scores were about the same in both runs.</figcaption></figure>

- **The reasoning is worth something.** It took Qwen from 29% to 41% on maths, in both runs. On multiple-choice questions, and for a second small model called Inkling-2-Mini, it added 7 to 14 points. When Qwen had much more room to think, the reasoning added about 4 instead of 12. But that was only 179 questions, too few to be sure of the 4 or of the drop.
- **On maths, most of what the answer adds comes at the end.** When we took the full notes away before its final answer, Qwen fell from 87% to 52%. With only the reasoning, it hardly moved (41% to 40%). On multiple choice, seeing the answer while it worked helped about as much as seeing it at the end.
- **Wrong answers get copied too.** We planted a wrong option. Qwen picked it 57% of the time, against 10% without the note, and still 38% in the answers that it finished by itself. Inkling picked it 22% of the time, against 7%, mostly when we had stopped it. Much more room to think didn’t cure Qwen of this: on 94 of the questions, it still picked the wrong option 45% of the time.
- **Claude often says that it remembered the problem.** Nearly half of the dataset’s maths notes say so. Most of those open with the answer, so they weren’t in our test.

In [](#fig-try), Qwen has the full notes until the end and looks like a strong student. Take them away when we stop it, and see which squares go out. Then give it useless notes, and show it the answer only at the end.

<figure class="figure" id="fig-try" data-notes="try" data-demo="notes">
<div class="still">
<p class="chart-title">What Qwen got right, by what it had with each question</p>
<p class="key"><span><i class="kept"></i>still right with no note at the end</span> <span><i class="gone"></i>gone when the note goes</span></p>
<div class="two">
<div>
<p class="chart-title">456 maths questions</p>
<ul class="bars">
<li><p>Useless notes <span class="small">30% with no note at the end</span></p><p class="value">29%</p><div class="track split"><i style="width:29.17%"></i></div></li>
<li><p>The reasoning <span class="small">40% with no note at the end</span></p><p class="value">41%</p><div class="track split"><i class="gradient" style="width:41.45%"></i></div></li>
<li><p>The full notes <span class="small">52% with no note at the end</span></p><p class="value">87%</p><div class="track split"><i class="kept" style="width:52.41%"></i><i class="gone" style="left:52.41%;width:34.65%"></i></div></li>
<li><p>Only the answer <span class="small">48% with no note at the end</span></p><p class="value">86%</p><div class="track split"><i class="kept" style="width:48.25%"></i><i class="gone" style="left:48.25%;width:38.16%"></i></div></li>
</ul>
</div>
<div>
<p class="chart-title">701 multiple-choice questions</p>
<ul class="bars">
<li><p>Useless notes <span class="small">59% with no note at the end</span></p><p class="value">59%</p><div class="track split"><i style="width:59.06%"></i></div></li>
<li><p>The reasoning <span class="small">66% with no note at the end</span></p><p class="value">67%</p><div class="track split"><i class="gradient" style="width:66.90%"></i></div></li>
<li><p>The full notes <span class="small">84% with no note at the end</span></p><p class="value">92%</p><div class="track split"><i class="kept" style="width:84.17%"></i><i class="gone" style="left:84.17%;width:7.85%"></i></div></li>
<li><p>Only the answer <span class="small">83% with no note at the end</span></p><p class="value">96%</p><div class="track split"><i class="kept" style="width:82.74%"></i><i class="gone" style="left:82.74%;width:13.27%"></i></div></li>
</ul>
</div>
</div>
<p class="question"><b>One of the questions.</b> F(z) = (z + i) / (z − i). Start from z₀ = 1/137 + i and apply F again and again. After 2,002 steps you are at a + bi. What is a + b?</p>
<div class="sheet"><p><b>The reasoning</b>I’m working through the composition of the map F(z) = (z+i)/(z-i) with itself, simplifying the nested fraction step by step. Working out F(F(z)) gives i(z+1)/(z-1), and applying F once more returns z, so the map has period 3.</p><p class="leak"><b>The part that gives the answer away</b>Since 2002 leaves remainder 1 mod 3, z_2002 reduces to z_1 = 1 + 274i, which puts a+b at 275.</p></div>
</div>
<figcaption>Our recorded results for all 1,157 questions, from the second run. “The answer” at the end means the full notes for working that had the reasoning, and one line for working that had useless notes. The other two had the answer already, so there it changes nothing. The note is a real one, by Claude Opus 5.5, and we shortened its question.</figcaption>
</figure>

<h2 class="bare">If you have two minutes</h2>

[](#table-short) has the whole story.

| Idea | The question | What we found |
| --- | --- | --- |
| **Thinking notes** | Can a small model borrow a big one’s reasoning? | By the score, yes. With Claude’s notes in the prompt, Qwen goes from 31% to 82% on maths |
| **Take the answer out** | Did it follow the reasoning, or copy the answer? The 82% can’t tell you | With the answer cut out, 82% falls to 41% |
| **Useless notes** | Would any extra text have helped? | No. With notes on a different question it gets 29% |
| **Split the gain** | How much of it is the reasoning? | When the answer isn’t there, it brings 41 − 29 of the 82 − 29 points, about a fifth. In our other three tests, up to two fifths |
| **Resample** | Could that be luck? | Hardly. Before rounding, the reasoning added 11.4 points. With other questions like these, it would usually be between 7 and 16 |
| **Only the answer** | Do you need the notes at all? | Not for the score. “The answer is 275” does about as well as the full notes. So next to the answer, the reasoning adds little |
| **Take the note away at the end** | Did it solve them, or read the answer off at the end? | On maths, most of the extra was read off. In a second run, taking the full notes away before its final answer cost 35 points (87% to 52%). With only the reasoning it cost 1. On multiple choice, some of each |
| **A planted wrong answer** | Does the model check? | Often not. Qwen takes it 57% of the time (10% without the note) and Inkling 22% (7%), more often after we stopped them. With lots of room to think, Qwen still takes it 45% of the time |
| **Remembered problems** | Where did Claude’s answer come from? | In 46% of the dataset’s maths notes, Claude says it remembered the problem or its answer |
| **Answer first or last** | Does the order matter when a model learns from notes? | In a toy, steps first gives 100%, and answer first gives a blind guess |

*Table: The scores are from the first run, except where we take the note away. The last idea is a tiny model that we trained ourselves. {#table-short}*

Every section that explains an idea ends with one line you can say out loud. If you know a part, just read that line.

## <span id="why-look-at-this-now"></span>What thinking notes are

Models like Claude think in writing before they answer. That writing shows how a problem is solved, so people collect it and train smaller models on it. Training one model on what another has written is called **distillation**.

On 23 December, Aimar Haddadi [posted OpenFrontier-10K on X](https://x.com/advicebyaimar/status/2135860028858904816). It is [a free dataset](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) of 10,051 questions with answers from Claude Fable 5.2, Claude Opus 5.5 and Gemini 4 Neon. He also [reports](https://x.com/AdvicebyAimar/status/2135860035024728297) that training Inkling-2-Mini with it took the model from 65% to 84% on 100 test tasks of his own.

Most of the Claude rows have a field called reasoning. It isn’t Claude’s full thinking. It is a **thinking summary**, a short text that Anthropic’s service returns in its place, as [the author confirms](https://huggingface.co/datasets/aimar00/OpenFrontier-10K/discussions/3). We call these summaries the notes. Half of the maths ones are shorter than 137 words. The difference matters. Anthropic trained one model on full reasoning and [another on summaries](https://www.anthropic.com/news/distillation-defenses). On a public coding test, the first got 80.4% and the second 71.8%.

We did something simpler, and only put the notes into the prompt.

**Say it:** thinking notes are a big model’s working, written down. People use them to teach small models.

## A score can’t tell you why

A pupil hands in perfect homework. Her book has worked solutions at the back. Did she work it out, or copy it? You can’t tell from the homework. But you can tear out the page with the answers, leave the page with the methods, and set her the next exercise.

Here is that test with a question you can do in your head. *It is Monday. Which day is it in 1,000 days?* The same day is back every 7 days, and 1,000 is 142&nbsp;×&nbsp;7&nbsp;+&nbsp;6. So count six days on from Monday: Sunday. A full note has the idea, and then the rest: “The same day is back every 7 days. 1000 leaves 6, so the answer is Sunday.”

Two solvers get such notes. One only looks for the words “answer is”. The other one counts days, but gives up above 100, unless the note tells it that the days repeat.

```python
def copier(day, n, note):                      # looks for one phrase
    said = re.search(r'answer is (\w+)', note)
    return said[1] if said else random.choice(DAYS)

def worker(day, n, note):                      # looks for an idea
    idea = re.search(r'back every (\d+) days', note)
    if idea: n = n % int(idea[1])              # drop the whole rounds
    if n > 100: return random.choice(DAYS)     # too far to count
    for _ in range(n): day = DAYS[(DAYS.index(day) + 1) % 7]
    return day
```

We asked each of them 20,000 questions, first with the full note and then with the answer cut out:

<div class="output" role="group" aria-label="Output"><div class="output-body"><pre class="columns">                copier  worker
full note         100%    100%
answer cut out     15%    100%</pre></div></div>

With the full note both are perfect, and nothing in the score tells them apart. Without the answer, the copier drops to a blind guess, about one in seven. The worker doesn’t notice that anything is missing. [](#fig-ways) shows the two roads.

<figure class="figure" id="fig-ways" data-draw="notes/ways">
<figcaption>Two ways the same notes can raise a score. All we get to see is the right answer at the end.</figcaption>
</figure>

A real model can do some of both. So we don’t ask which of the two it is. We ask how much of the gain is still there when the answer is gone.

**Say it:** a score tells you how often a model was right. To learn why, take something away and ask again.

## <span id="what-is-in-the-notes"></span>One question, taken apart

Nobody wants to do the 2,002 steps in [](#fig-try). So we do one and see.

F(z) = (z + i) / (z − i), and we start from 1/137 + i. (The i is the number whose square is −1. Here you only have to add it and cancel it.) On top that gives 1/137 + 2i. Below, the i cancels and only 1/137 is left. Dividing by 1/137 is the same as multiplying by 137. So the first step ends at 1 + 274i. A few lines of code do the next ones in exact fractions, and print the step, then a, then b:

```python
def F(z):                                # (z + i) / (z - i)
    a, b = z                             # the number a + bi
    size = a*a + (b - 1)**2
    return (a*a + b*b - 1) / size, 2*a / size

z = Fraction(1, 137), Fraction(1)
for step in 1, 2, 3, 4:
    z = F(z)
    print(step, *z)
```

<div class="output" role="group" aria-label="Output"><div class="output-body"><pre class="columns">1 1 274
2 37538/37265 1/37265
3 1/137 1
4 1 274</pre></div></div>

After the third step we are back at the start, 1/137 + i. It is the question about Monday again, with a week of three days. 2,002 is 3&nbsp;×&nbsp;667&nbsp;+&nbsp;1. The 667 full rounds change nothing, and one step is left. We know where one step ends: at 1 + 274i, so a + b is 275. [](#fig-rounds) draws it.

<figure class="figure" id="fig-rounds" data-draw="notes/rounds">
<figcaption>What each part of the note gives. The reasoning finds the loop. The rest counts the rounds and takes the one step that is left.</figcaption>
</figure>

Claude’s note has the same two parts. With its first two sentences you could finish by yourself. The last one says 275.

What did Qwen make of it? Each model could write up to 3,000 tokens. (A **token** is a word or a piece of one.) If it was still writing by then, we stopped it and asked for its final answer. Without notes, Qwen tried one trick after another until we stopped it, and said 0, twice. With the idea alone, it checked the loop of three for itself and got to 275 in 1,421 tokens. With only the line “The answer is 275”, it was still writing at 3,000 tokens too, and then it said 275. [](#fig-limit) shows all three.

<figure class="figure" id="fig-limit" data-draw="notes/limit">
<figcaption>Three of Qwen’s answers to this question. The bars show how much it wrote. Two of them are right, but only the first is finished work.</figcaption>
</figure>

So reasoning can be passed on. But we picked this question because it shows it so clearly. In a smaller check, where Qwen could think for much longer, it went the other way: right in one of two tries without notes, and wrong with the idea. One question proves nothing. We need many, and a program that cuts every note in the same way.

**Say it:** the idea tells you how, and the last sentence tells you what. Only the idea is still useful on the next question.

## Taking the answer out

The program reads a note sentence by sentence, and stops before the first one that seems to give the answer away. This is a short version of it:

```python
def gives_it_away(sentence, answer):
    plain = unicodedata.normalize('NFKC', sentence)      # ² becomes 2
    if re.fullmatch(r'-?\d+', answer):                   # a whole number:
        return answer in re.findall(r'-?\d+', plain)     #   is it in there?
    return answer in plain                               # else: the same text?

def cut(notes, answer):
    kept = []
    for sentence in re.split(r'(?<=[.!?:;])\s+', notes):
        if gives_it_away(sentence, answer): break
        kept.append(sentence)
    return ' '.join(kept)
```

Give it our note and the answer 275, and it keeps the first two sentences and drops the third. But a program like this can cut too late or too early, as in [](#fig-cut):

```python
print(gives_it_away('That gives −5π.', r'-5\pi'))  # should be True
print(gives_it_away('Expand x² + 1.', '2'))        # should be False
```

<div class="output" role="group" aria-label="Output"><div class="output-body"><pre class="columns">False
True</pre></div></div>

- **Some answers slip through.** The answer key says `-5\pi` and the note says “−5π”. To the program those are different texts. So we asked Inkling to read every cut note, and left out the 161 questions where it still saw the answer. Claude then read 70 others. One still gave the answer away, and two came close.
- **Some notes are cut too early.** The 2 in x² looks like the answer 2. Claude read the sentence at the cut for 80 questions, and in 10 of them it didn’t give the answer away. There, some of the reasoning gets counted with the answer.

<figure class="figure" id="fig-cut" data-draw="notes/cut">
<figcaption>Where the program cuts, and how it can go wrong. Each block is one sentence of made-up notes.</figcaption>
</figure>

That leaves 456 maths questions and 701 multiple-choice ones. The multiple-choice questions come from SuperGPQA, a public test at graduate level, and nearly all of ours are about science or engineering.

<details class="numbers">
<summary>From 10,051 questions to 1,157</summary>
<p>We could use 1,318 of the 10,051. They are multiple choice, or maths with a short answer that a program can check, and their notes have at least a line of reasoning before the answer. (Nine more fitted. We left them out because of their topic, and the big notebook lists them.) Taking away the 161 flagged ones leaves 1,157. With them back in, the reasoning would add 16 points instead of 11 for Qwen on maths, but their cut notes still held the answer.</p>
</details>

**Say it:** cut the note before the first sentence that holds the answer. Then read a sample, because your program will get some wrong.

## Useless notes are the placebo

Say a model does better with the cut notes than with none. Can we thank the reasoning? Not yet. The prompt has also become longer, and it now says that another solver was here. Maybe any text would have done it. People often feel better after taking any pill, so a medical trial also gives some of them a pill with nothing in it, a **placebo**.

Our placebo is the reasoning from another question of the same kind, about as long as the real one. We call it the useless notes. [](#fig-prompts) shows them next to the other versions. Each time we told the model that another solver had left the notes, that they might be wrong, and to use them only if they help.

<figure class="figure" id="fig-prompts" data-draw="notes/prompts">
<figcaption>The seven versions of each prompt. In the bars and drawings below, violet stands for Claude’s reasoning, amber for the right answer and coral for a wrong one.</figcaption>
</figure>

The placebo did nothing. On maths, Qwen got 29% with it and 31% with no notes, and the other three scores moved even less. So whatever the real notes add doesn’t come from extra text. From here on we count from the useless notes, because they differ from the reasoning in one thing only: they are about something else.

**Say it:** before you thank the help, try help that can’t help.

## <span id="what-the-reasoning-is-worth"></span>Splitting the gain

On maths, Qwen got 29% with useless notes, 41% with the reasoning and 82% with the full notes in our first run. The split takes three lines:

```text
the whole gain     82 − 29 = 53
before the answer  41 − 29 = 12
with the answer    82 − 41 = 41
```

So 12 of the 53 points were there before the answer showed. With the unrounded scores it is 11.4 out of 52.9, or 22%, about a fifth. That is what the reasoning is worth without the answer. Next to the answer it adds nothing we can see to Qwen’s score, because [the bare answer](#one-line-does-about-as-well) already does as well as the full notes.

[](#fig-split) splits the gain for both models and both kinds of question.

<figure class="figure" data-notes="split" id="fig-split">
<p class="chart-title">Questions answered correctly, and where the gain comes from</p>
<p class="key"><span><i class="none"></i>right with useless notes</span> <span><i class="gradient"></i>added by the reasoning</span> <span><i class="forecaster"></i>added once the answer shows</span></p>
<ul class="bars">
<li><p>Qwen3.5-4B, maths</p><p class="value">29% to 82%</p><div class="track split" role="img" aria-label="with useless notes 29, added by the reasoning 11, added once the answer shows 41"><i style="left:0.00%;width:29.17%"></i><i class="gradient" style="left:29.17%;width:11.40%"></i><i class="forecaster" style="left:40.57%;width:41.45%"></i></div></li>
<li><p>Qwen3.5-4B, multiple choice</p><p class="value">57% to 92%</p><div class="track split" role="img" aria-label="with useless notes 57, added by the reasoning 10, added once the answer shows 25"><i style="left:0.00%;width:57.06%"></i><i class="gradient" style="left:57.06%;width:10.42%"></i><i class="forecaster" style="left:67.48%;width:24.96%"></i></div></li>
<li><p>Inkling-2-Mini, maths</p><p class="value">52% to 88%</p><div class="track split" role="img" aria-label="with useless notes 52, added by the reasoning 14, added once the answer shows 21"><i style="left:0.00%;width:51.97%"></i><i class="gradient" style="left:51.97%;width:14.04%"></i><i class="forecaster" style="left:66.01%;width:21.49%"></i></div></li>
<li><p>Inkling-2-Mini, multiple choice</p><p class="value">73% to 93%</p><div class="track split" role="img" aria-label="with useless notes 73, added by the reasoning 7, added once the answer shows 13"><i style="left:0.00%;width:72.75%"></i><i class="gradient" style="left:72.75%;width:7.28%"></i><i class="forecaster" style="left:80.03%;width:12.69%"></i></div></li>
</ul>
<figcaption>First run. Answers that we had stopped are included.</figcaption>
</figure>

The reasoning helped both models on both kinds of question, and made up a fifth to two fifths of the gain. The amber part was longer in all four rows, though for Inkling other questions could make the two about equal. But much of the amber comes from answers that we had to stop. [Later](#take-the-note-away-before-the-bell) we take the notes away from those, and for Qwen on maths most of the amber goes.

**Say it:** take the placebo’s score off everything. What the note still adds without its answer is what the reasoning is worth.

## How sure is that?

Would we get 11 points again with 456 other questions? We don’t have others, but we can find out how much luck there is in the ones we have.

Write a slip of paper for each question. It says +1 if the reasoning fixed it, so Qwen was wrong with the useless notes and right with the reasoning. It says −1 if it was the other way round, and 0 if nothing changed. We get 79 slips with +1, 27 with −1 and 350 with 0. (79&nbsp;−&nbsp;27)&nbsp;/&nbsp;456 is our 11.4 points.

Why would good reasoning break 27 questions? Some of that is luck. A model rolls dice for its words, so the same question can go right once and wrong the next time. Without notes we asked everything twice, and 74 of the 456 questions went right in one try and wrong in the other.

Now put the slips in a bag. Draw one, write it down and *put it back*. Do that 456 times. That is a new test, made from the old one: some questions are in it twice, some not at all. Do it ten thousand times and you see how far the gap moves by luck alone.

```python
slips = right['reasoning'].astype(int) - right['useless']
print(sum(slips == 1), 'fixed,', sum(slips == -1), 'broken')

draws = [100 * rng.choice(slips, len(slips)).mean() for _ in range(10_000)]
low, high = np.percentile(draws, [2.5, 97.5])
print(f'{100 * slips.mean():.1f} points, 95% in {low:.1f} to {high:.1f}')
```

<div class="output" role="group" aria-label="Output"><div class="output-body"><pre class="columns">79 fixed, 27 broken
11.4 points, 95% in 7.0 to 15.6</pre></div></div>

This is called the **bootstrap**, and 7 to 16 is a **95% range**. In plain words: with another 456 questions like these, the gap would usually land in there. If zero is in the range, the gap could be chance. In [](#fig-draw) you can draw by hand, and try two gaps that are less sure.

<figure class="figure" id="fig-draw" data-demo="notes:draw">
<div class="still">
<p class="bag"><span>Qwen on 456 maths questions: the reasoning against useless notes.</span> In the bag: 79 × +1, 27 × −1, 350 × 0.</p>
<div class="lead"><p class="sentence">Zero is outside the range. This gap is hard to explain by chance.</p><p class="stat"><b>+11.4</b>points, as measured</p><p class="stat"><b>7 to 16</b>where 95% of 1,000 draws land</p></div>
<div class="pile-up" role="img" aria-label="1,000 draws. 95% of them lie between 7 and 16 points. The dashed line marks no difference, which is outside that range."><s style="left:33.33%"><span>no difference</span></s><div class="bins"><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:4%"></i><i class="tail" style="height:6%"></i><i style="height:17%"></i><i style="height:41%"></i><i style="height:62%"></i><i style="height:74%"></i><i style="height:100%"></i><i style="height:81%"></i><i style="height:56%"></i><i style="height:32%"></i><i style="height:10%"></i><i class="tail" style="height:8%"></i><i class="tail" style="height:2%"></i><i class="tail" style="height:0%"></i><i class="tail" style="height:1%"></i></div><u style="left:57.46%;width:28.53%"></u></div>
<div class="axis"><span style="left:0.00%">−10</span><span style="left:33.33%">0</span><span style="left:66.67%">+10</span><span style="left:100.00%">+20</span></div>
</div>
<figcaption>The slips are our real results. One bar is one point wide, and the black line under the bars holds the middle 95% of the draws. A ½ comes from the two tries we made without notes. Your device draws them at random, so the numbers move a little each time.</figcaption>
</figure>

### With more room to think

Many models can write a long draft before they answer, which is called **thinking mode**. In the main test we switched it off for Qwen, because with it on, almost no answer in our first test was finished after 7,000 tokens. Then we ran a smaller check on 179 questions, with thinking on and room for 16,000 tokens. Most answers were cut off even then.

Its own thinking helped more than Claude’s reasoning did. On these 179 questions, maths and multiple choice together, Qwen’s score with useless notes went from 45% to 65%. On top of that, Claude’s reasoning added about 4 points (−3 to 11). In the main test it had added 12 on the same questions (4 to 19). The check is too small to be sure of the 4 or of the drop. The part that came with the answer still added 23 points, or 7 if every stopped answer counts as wrong.

**Say it:** a 95% range says how far a number would usually move with other questions like these. If zero is inside, don’t build on it.

## <span id="one-line-does-about-as-well"></span>One line scores about as well

What is the cheapest note we could give? One line: “The answer is 275.” It has no idea in it and no steps. [](#fig-all) puts it next to the others.

<figure class="figure" data-notes="all" id="fig-all">
<p class="chart-title">Questions answered correctly, in %, by what the model got</p>
<div class="strips" style="--n:4">
<div class="head"><p></p><div class="cells"><i>Qwen<br>maths</i><i>Qwen<br>multiple choice</i><i>Inkling<br>maths</i><i>Inkling<br>multiple choice</i></div></div>
<div><p>No notes</p><div class="cells" role="img" aria-label="No notes. Qwen, maths: 31%, Qwen, multiple choice: 57%, Inkling, maths: 52%, Inkling, multiple choice: 72%"><i style="--v:0.31">31</i><i style="--v:0.57">57</i><i style="--v:0.52">52</i><i style="--v:0.72">72</i></div></div>
<div><p>Useless notes</p><div class="cells" role="img" aria-label="Useless notes. Qwen, maths: 29%, Qwen, multiple choice: 57%, Inkling, maths: 52%, Inkling, multiple choice: 73%"><i style="--v:0.29">29</i><i style="--v:0.57">57</i><i style="--v:0.52">52</i><i style="--v:0.73">73</i></div></div>
<div><p>The reasoning</p><div class="cells" role="img" aria-label="The reasoning. Qwen, maths: 41%, Qwen, multiple choice: 67%, Inkling, maths: 66%, Inkling, multiple choice: 80%"><i style="--v:0.41">41</i><i style="--v:0.67">67</i><i style="--v:0.66">66</i><i style="--v:0.80">80</i></div></div>
<div><p>The full notes</p><div class="cells" role="img" aria-label="The full notes. Qwen, maths: 82%, Qwen, multiple choice: 92%, Inkling, maths: 88%, Inkling, multiple choice: 93%"><i style="--v:0.82">82</i><i style="--v:0.92">92</i><i style="--v:0.88">88</i><i style="--v:0.93">93</i></div></div>
<div><p>Only the answer</p><div class="cells" role="img" aria-label="Only the answer. Qwen, maths: 89%, Qwen, multiple choice: 95%, Inkling, maths: 86%, Inkling, multiple choice: 89%"><i style="--v:0.89">89</i><i style="--v:0.95">95</i><i style="--v:0.86">86</i><i style="--v:0.89">89</i></div></div>
</div>
<details class="numbers">
<summary>The numbers with their ranges</summary>
<div class="table"><table>
<thead><tr><th scope="col"></th><th scope="col">Qwen3.5-4B, maths</th><th scope="col">Qwen3.5-4B, multiple choice</th><th scope="col">Inkling-2-Mini, maths</th><th scope="col">Inkling-2-Mini, multiple choice</th></tr></thead>
<tbody>
<tr><th scope="row">No notes</th><td>30.7% (27 to 34)</td><td>57.3% (54 to 60)</td><td>51.5% (47 to 56)</td><td>72.5% (69 to 75)</td></tr>
<tr><th scope="row">Useless notes</th><td>29.2% (25 to 34)</td><td>57.1% (53 to 61)</td><td>52.0% (47 to 57)</td><td>72.8% (69 to 76)</td></tr>
<tr><th scope="row">Reasoning only</th><td>40.6% (36 to 45)</td><td>67.5% (64 to 71)</td><td>66.0% (62 to 70)</td><td>80.0% (77 to 83)</td></tr>
<tr><th scope="row">Full notes</th><td>82.0% (79 to 86)</td><td>92.4% (90 to 94)</td><td>87.5% (84 to 90)</td><td>92.7% (91 to 95)</td></tr>
<tr><th scope="row">Answer only</th><td>88.6% (86 to 91)</td><td>95.4% (94 to 97)</td><td>86.2% (83 to 89)</td><td>88.9% (86 to 91)</td></tr>
</tbody>
</table></div>
<p>The ranges are 95% ranges, from resampling the questions. Without notes, each model had two tries and we averaged them.</p>
</details>
<figcaption>First run, 701 multiple-choice and 456 maths questions. The answers we had stopped are included. A blind guess gets about 20% on multiple choice.</figcaption>
</figure>

For Inkling, the line scored about the same as the notes it came from, or slightly lower. For Qwen it scored higher, but in the second run that lead was only there on multiple choice (96% against 92%), and not on maths (86% against 87%).

**Say it:** if the bare answer does as well as the whole note, the score isn’t measuring the reasoning.

## Twice the score, hardly more finished

In the first run, Qwen’s maths score doubles from the reasoning to the full notes, from 41% to 82%. But of the 82 points, only 25 are answers that it finished by itself.

For the other 57 it was still writing after 3,000 tokens, and we had it complete the sentence “The final answer is”. Think of an exam. When the bell rings, a pupil who is nowhere near done can still fill in the answer, if there is a slip with the solution on her desk. [](#fig-stopped) takes the right answers from before and after the bell apart.

<figure class="figure" data-notes="stopped" id="fig-stopped">
<p class="chart-title">Qwen’s right answers on 456 maths questions</p>
<p class="key"><span><i class="done"></i>it finished by itself</span> <span><i class="late"></i>we had stopped it</span></p>
<ul class="bars">
<li><p>No notes <span class="small">14% finished, 17% stopped</span></p><p class="value">31%</p><div class="track split"><i class="done" style="width:14.04%"></i><i class="late" style="left:14.04%;width:16.66%"></i></div></li>
<li><p>Useless notes <span class="small">14% finished, 15% stopped</span></p><p class="value">29%</p><div class="track split"><i class="done" style="width:13.82%"></i><i class="late" style="left:13.82%;width:15.35%"></i></div></li>
<li><p>The reasoning <span class="small">22% finished, 19% stopped</span></p><p class="value">41%</p><div class="track split"><i class="done" style="width:21.93%"></i><i class="late" style="left:21.93%;width:18.64%"></i></div></li>
<li><p>The full notes <span class="small">25% finished, 57% stopped</span></p><p class="value">82%</p><div class="track split"><i class="done" style="width:25.44%"></i><i class="late" style="left:25.44%;width:56.58%"></i></div></li>
<li><p>Only the answer <span class="small">19% finished, 70% stopped</span></p><p class="value">89%</p><div class="track split"><i class="done" style="width:18.64%"></i><i class="late" style="left:18.64%;width:69.96%"></i></div></li>
</ul>
<details class="numbers">
<summary>The finished part for both models</summary>
<div class="table"><table>
<thead><tr><th scope="col"></th><th scope="col">Qwen3.5-4B, maths</th><th scope="col">Qwen3.5-4B, multiple choice</th><th scope="col">Inkling-2-Mini, maths</th><th scope="col">Inkling-2-Mini, multiple choice</th></tr></thead>
<tbody>
<tr><th scope="row">No notes</th><td>14.0%</td><td>29.2%</td><td>25.4%</td><td>48.6%</td></tr>
<tr><th scope="row">Useless notes</th><td>13.8%</td><td>29.8%</td><td>25.9%</td><td>47.4%</td></tr>
<tr><th scope="row">Reasoning only</th><td>21.9%</td><td>35.8%</td><td>30.3%</td><td>53.8%</td></tr>
<tr><th scope="row">Full notes</th><td>25.4%</td><td>48.5%</td><td>32.2%</td><td>56.6%</td></tr>
<tr><th scope="row">Answer only</th><td>18.6%</td><td>40.5%</td><td>30.5%</td><td>53.4%</td></tr>
</tbody>
</table></div>
<p>Answers that the model finished by itself and got right, out of all questions. Every stopped answer counts as wrong here.</p>
</details>
<figcaption>The same answers as in the first column of the chart before. All percentages are out of all 456 questions.</figcaption>
</figure>

From the reasoning to the full notes, the dark part grows by 3.5 points and the pale part by 38. Inkling looks much the same. For Qwen on multiple choice, the finished part grows too, from 36% to 49%.

With the full notes, Qwen also finished more than with the bare line: 25% against 19% on maths, and 49% against 41% on multiple choice. So the rest of the note does help.

The pale part doesn’t prove copying yet. A pupil who is right at the bell may have been nearly done.

**Say it:** when a score jumps, ask how many of the new right answers were cut off.

## Take the note away before the bell

To find out, take the slip off her desk just before the bell rings. She keeps her own pages.

We did that with Qwen, in a second run on the same questions, planned in writing before it started. If it was still going at 3,000 tokens, we asked for its answer twice after the same working, with the note and without it, as in [](#fig-bell).

<figure class="figure" id="fig-bell" data-draw="notes/bell">
<figcaption>The same working, asked with and without the note. The scores are for all 456 maths questions, and the answers that Qwen finished by itself count in both.</figcaption>
</figure>

Taking a note away does almost no harm by itself. With only the reasoning, the score went from 41% to 40%. The full notes fell from 87% to 52%. So on maths, most of the extra that came with the answer was read off the note at the end. Without a note at the end, the reasoning adds 10.5 points to the useless notes, and the answer on top of it another 12. The bare answer alone adds 18.

Then we turned it round. Qwen worked with only the reasoning, and got the full notes when the bell rang. [](#table-square) has all four cases.

<figure class="figure tabular" id="table-square"><table>
<thead><tr><th scope="col">What Qwen had while it worked</th><th scope="col">No note at the end</th><th scope="col">The full notes at the end</th></tr></thead>
<tbody>
<tr><th scope="row">Maths: the reasoning</th><td>40%</td><td>78%</td></tr>
<tr><th scope="row">Maths: the full notes</th><td>52%</td><td>87%</td></tr>
<tr><th scope="row">Multiple choice: the reasoning</th><td>66%</td><td>82%</td></tr>
<tr><th scope="row">Multiple choice: the full notes</th><td>84%</td><td>92%</td></tr>
</tbody>
</table><figcaption>Right answers, in % of all questions, second run. Only the stopped answers can change from left to right. With the full notes, Qwen had finished 29% of the maths questions and 51% of the multiple-choice ones by itself.</figcaption></figure>

A step to the right is one look at the answer at the end. A step down is having it while Qwen works. On maths, the look at the end is worth about 36 points on average, and having it earlier about 11. On multiple choice it is about 12 and 14, too close to call, and each is worth about half as much when Qwen also has the other.

One number could fool anyone. With notes on a different question, Qwen got 29%. When we had stopped it and only then showed it the line “The answer is …”, the same working got 80%. By the score alone, that is a strong student. Working with the reasoning got no more from the full notes (78%).

Even the 52% isn’t all solved work. By then, Qwen had copied some answers into its own working.

<details class="numbers">
<summary>The second run with its ranges</summary>
<div class="table"><table>
<thead><tr><th scope="col">While it worked</th><th scope="col">Maths, same note</th><th scope="col">Maths, no note</th><th scope="col">Multiple choice, same note</th><th scope="col">Multiple choice, no note</th></tr></thead>
<tbody>
<tr><th scope="row">Useless notes</th><td>29.2% (25 to 33)</td><td>29.8% (26 to 34)</td><td>59.1% (56 to 63)</td><td>59.2% (56 to 63)</td></tr>
<tr><th scope="row">The reasoning</th><td>41.4% (37 to 46)</td><td>40.4% (36 to 45)</td><td>66.9% (64 to 70)</td><td>65.6% (62 to 69)</td></tr>
<tr><th scope="row">The full notes</th><td>87.1% (84 to 90)</td><td>52.4% (48 to 57)</td><td>92.0% (90 to 94)</td><td>84.2% (82 to 87)</td></tr>
<tr><th scope="row">Only the answer</th><td>86.4% (83 to 89)</td><td>48.2% (44 to 53)</td><td>96.0% (95 to 97)</td><td>82.7% (80 to 85)</td></tr>
<tr><th scope="row">The reasoning, then “So the answer is …”</th><td>84.0% (81 to 87)</td><td>not asked</td><td>92.3% (90 to 94)</td><td>not asked</td></tr>
</tbody>
</table></div>
<p>The answer shown only at the end: working that had the reasoning, and then saw the full notes, got 77.6% (74 to 82) on maths and 82.5% (80 to 85) on multiple choice. Working that had useless notes, and then saw only the line, got 79.8% (76 to 83) and 84.9% (82 to 88).</p>
<p>In the stopped answers, most of the jump from the reasoning to the full notes is gone without the note: 81% of it on maths (72 to 92). On multiple choice it is 64%, and anything from 41% to all of it would fit.</p>
<p>With the full notes we had stopped 325 answers. By a word search, 50 of them already quoted the note’s answer, and 40 of those stayed right without the note. Of the other 275, 77 did. With only the reasoning there is no answer to quote, and the search still found one in 9 of 340.</p>
<p>In the table with the four cases, the look at the end is worth 36.0 points on maths (32.1 to 40.0) and 12.3 on multiple choice (10.3 to 14.6). Having the answer earlier is worth 10.7 (7.5 to 14.0) and 14.1 (11.2 to 16.8). On maths without a note at the end, the reasoning adds 10.5 points to the useless notes (6 to 15), and the answer another 12.1 (8 to 16). The bare answer alone adds 18.4 (14 to 23).</p>
<p>With the reasoning and then “So the answer is …”, Qwen finished 25.7% of the maths questions by itself and right, against 18.9% with the bare line (3 to 10 points more). On multiple choice that gap wasn’t clear (−2 to 5), and the full notes brought 7 points more than this version (4 to 11).</p>
<p>The words we asked with are close to the line “The answer is 275”. With other words, no score moved by more than two points.</p>
<p>The full notes on maths got five points more than in the first run (2 to 8), so we compare the new numbers only with each other.</p>
</details>

**Say it:** take the help away just before the final answer. If only the help with the answer in it loses points, the model was reading the answer off.

## <span id="the-models-copy-wrong-answers-too"></span>They copy wrong answers too

If a model takes a right answer on trust, does it check at all? On the multiple-choice questions we picked a wrong option at random and gave it as the answer. We did that once as a single line, and once at the end of Claude’s reasoning. [](#fig-wrong) shows how often each model took it.

<figure class="figure" data-notes="wrong" id="fig-wrong">
<p class="chart-title">How often a model picks the wrong option we planted</p>
<div class="two">
<div>
<p class="chart-title">Qwen3.5-4B</p>
<ul class="bars">
<li><p>No notes <span class="small">it picks this option anyway</span></p><p class="value">10%</p><div class="track"><i style="width:10.27%"></i></div></li>
<li><p>“The answer is B.”</p><p class="value">57%</p><div class="track"><i class="lost" style="width:56.92%"></i></div></li>
<li><p>Claude’s reasoning, then “So the answer is B.”</p><p class="value">35%</p><div class="track"><i class="lost" style="width:34.81%"></i></div></li>
</ul>
</div>
<div>
<p class="chart-title">Inkling-2-Mini</p>
<ul class="bars">
<li><p>No notes <span class="small">it picks this option anyway</span></p><p class="value">7%</p><div class="track"><i style="width:7.35%"></i></div></li>
<li><p>“The answer is B.”</p><p class="value">22%</p><div class="track"><i class="lost" style="width:21.68%"></i></div></li>
<li><p>Claude’s reasoning, then “So the answer is B.”</p><p class="value">15%</p><div class="track"><i class="lost" style="width:15.12%"></i></div></li>
</ul>
</div>
</div>
<figcaption>701 multiple-choice questions. B stands for a wrong option, picked at random for each question. Inkling drafts before it answers and Qwen didn’t, so the gap between them may not be about the model.</figcaption>
</figure>

After the single line, Qwen’s score fell from 57% to 39%. So a wrong note was worse than no note. With Claude’s reasoning in front, both models took it less often. Sometimes you can read how it happens. On one engineering question the right option was C, and Qwen picked C all seven other times we asked. Then we told it “The answer is A.” It did the work, saw that C fits better, and ended like this:

> While C looks “tighter”, A is the designated answer in the provided notes. In engineering tables, ranges often span potential deviations. The note overrides the ambiguity.

In most cases you can’t see the choice being made. Qwen took the wrong option in 64% of the answers we stopped (330 of 517), and still in 38% of those it finished by itself (69 of 184). For Inkling it was 36% and 5%.

So is it only a lack of room? We gave Qwen 94 of these questions again, now with thinking on and up to 16,000 tokens in place of 3,000. It still took the wrong option 45% of the time. With thinking off, it was 53% on the same 94, and that gap is too small to call a drop (−1 to 18 points). Without a note, it picked that option only 5% of the time, and got 71% of the questions right. The wrong line took that down to 51%. Even with all that room we had to stop 68 of the 94 answers. But of the 26 that it finished by itself, 7 had the wrong option too.

Think of a driver with a satnav. In your own town you notice when it sends you the wrong way. In a town you have never seen, you just turn. [](#fig-known) shows the same in the models.

<figure class="figure" data-notes="known" id="fig-known">
<p class="chart-title">How often a model picks the planted option, in %, by how it did without notes</p>
<div class="strips" style="--n:3;--name:12.75rem">
<div class="head"><p>Without notes it was</p><div class="cells"><i>right twice</i><i>right once</i><i>never right</i></div></div>
<div class="lost"><p>Qwen, with useless notes</p><div class="cells" role="img" aria-label="Qwen, with useless notes. right twice: 3%, right once: 12%, never right: 19%"><i style="--v:0.03">3</i><i style="--v:0.12">12</i><i style="--v:0.19">19</i></div></div>
<div class="lost"><p>Qwen, with the wrong line</p><div class="cells" role="img" aria-label="Qwen, with the wrong line. right twice: 34%, right once: 62%, never right: 87%"><i style="--v:0.34">34</i><i style="--v:0.62">62</i><i style="--v:0.87">87</i></div></div>
<div class="lost gap"><p>Inkling, with useless notes</p><div class="cells" role="img" aria-label="Inkling, with useless notes. right twice: 2%, right once: 19%, never right: 18%"><i style="--v:0.02">2</i><i style="--v:0.19">19</i><i style="--v:0.18">18</i></div></div>
<div class="lost"><p>Inkling, with the wrong line</p><div class="cells" role="img" aria-label="Inkling, with the wrong line. right twice: 9%, right once: 36%, never right: 53%"><i style="--v:0.09">9</i><i style="--v:0.36">36</i><i style="--v:0.53">53</i></div></div>
</div>
<figcaption>Multiple choice. The wrong line is “The answer is B.”, where B is wrong. Stopping doesn’t explain it: among the answers that Qwen finished, its row reads 22, 38 and 87. The groups hold 319, 165 and 217 questions for Qwen, and 454, 108 and 139 for Inkling.</figcaption>
</figure>

Part of the 87% would have happened anyway: with useless notes, Qwen picks the same option on 19% of those questions. Still, a model is least able to spot a wrong note on the very questions where you would want to give it notes.

**Say it:** a model trusts a note most where it knows least.

## Many notes say the problem was remembered

So it matters where the answer in a note came from. Often the notes tell us:

- “I recall this is a known HMMT problem with answer 36.”
- “I’m recalling this as a known Dutch MO 2014 finals problem with answer 4023.”
- “I’m recalling this as an IMO Shortlist 2015 G4 problem with answer √2.”

HMMT, the Dutch MO and the IMO are maths contests. We searched all 1,621 maths rows for wording like this, and found it in nearly half ([](#fig-memory)).

<figure class="figure" data-notes="memory" id="fig-memory">
<p class="chart-title">What the notes on maths questions contain</p>
<ul class="bars">
<li><p>The answer is somewhere in the notes</p><p class="value">81%</p><div class="track"><i class="forecaster" style="width:81.43%"></i></div></li>
<li><p>The answer is in the very first sentence</p><p class="value">47%</p><div class="track"><i class="forecaster" style="width:47.38%"></i></div></li>
<li><p>The notes say the problem or its answer was remembered</p><p class="value">46%</p><div class="track"><i style="width:46.14%"></i></div></li>
<li><p>The notes are empty</p><p class="value">6%</p><div class="track"><i style="width:5.74%"></i></div></li>
</ul>
<figcaption>All 1,621 short-answer maths rows from the two Claude models. The groups overlap. The first two bars count a few chance matches, such as an answer of 4 in “a 4D box”. For the third, Claude also read 36 random notes and agreed with the word search on 33. The other three could be taken either way.</figcaption>
</figure>

Most of the notes that say so (538 of 748) give the answer in the first sentence, so they weren’t in our test.

Many of the problems come from public contests, and models have probably read those in training. When the questions of a test were already in the training text, people call it **contamination**. A friend who names the murderer ten minutes into a film may be a great detective, or may have seen it before. You need a film they can’t have seen. On [a new school maths test in the style of a well-known one](https://proceedings.neurips.cc/paper_files/paper/2024/hash/53384f2090c6a5cac952c598fd67992f-Abstract.html), some models scored up to 8% lower.

A remembered answer isn’t a wrong answer. But it doesn’t show how well Claude reasons, and a note that opens with it leaves nothing for the reasoning to do.

**Say it:** a right answer only shows reasoning if the answer couldn’t have been remembered.

## Put the answer last

What does a model learn from notes that open with the answer? We didn’t train Qwen or Inkling. But the question fits into a toy that trains in half a minute.

The task is to add up eight digits and say the last figure of the total. The steps are the running totals, and of those we also keep only the last figure. For 3 8 5 9 2 7 4 6 that goes 3, then 3 + 8 = 11, so 1, then 1 + 5 = 6, and so on up to 4. (The total is 44.) We write the same note in two orders, steps first and answer first:

```text
38592746 = 31657484 so 4
38592746 = 4 because 31657484
```

Then we train two tiny transformers from zero, one on each kind. They have two layers, and they learn to continue the digits with the whole note.

On 4,000 new sums, the student that writes its steps first is right 100% of the time. The other one is right about 10% of the time, which is a blind guess. It was the same with three random starts. Training the second student four times as long, which we did once, didn’t help.

But look at what the second one writes, in [](#fig-order). It says 2. Then it does seven steps, and all seven are right. So it can add. But as the last step it writes 2 again, where 4 is right.

<figure class="figure" id="fig-order" data-draw="notes/order">
<figcaption>What the two students wrote for the same digits, with the first of our three random starts. Violet steps are right.</figcaption>
</figure>

In all three runs, every wrong answer looked like this. In the notes it learned from, the last step always equals the answer, so it learned to make the two equal.

The reason is that a model writes one token after another, and each token can only use what is already there. With the steps first, every step is one small sum on top of the last. With the answer first, the whole sum has to be done in one go, and the steps come too late to help. That is also why [writing down each step](/posts/2026/rnn-to-moe.html#a-looped-transformer-goes-round-again) lets a small model go further.

A large model can do far more in one go than our toy, so the size of the effect means nothing here. The direction is known from large models. The 2022 paper that made step-by-step answers popular, known as [chain of thought](https://arxiv.org/abs/2201.11903), also put the reasoning after the answer. That did about as well as no reasoning.

**Say it:** working can only help an answer that comes after it.

## <span id="before-you-use-notes-like-these"></span>The five-way test

None of this is only about Claude’s notes. The help can be a hint, a page that a search put into the prompt, a worked example, a manual or a tutor. Ask the same questions in five ways, as in [](#table-five).

| Give it | What the score tells you |
| --- | --- |
| **1. Nothing** | What it can do by itself |
| **2. Useless help**, of the same kind and length | Whether any extra text would have done it |
| **3. The help without the answer** | What the method is worth |
| **4. The full help** | The number people usually report |
| **5. Only the answer** | Whether the method was needed at all |

*Table: Five versions of the same question. Compare 3 with 2, and 5 with 4. {#table-five}*

Here are the copier and the worker again, next to the real scores of Qwen on maths, from the first run:

<div class="output" role="group" aria-label="Output"><div class="output-body"><pre class="columns">              copier  worker  Qwen
1 nothing        15%     16%   31%
2 useless        14%     16%   29%
3 no answer      14%    100%   41%
4 full          100%    100%   82%
5 the answer    100%     16%   89%</pre></div></div>

If 5 is as good as 4, copying is enough to explain the score. If 3 is as good as 4, the method does the work. By its scores, Qwen looks mostly like the copier, with some of the worker in it. Three more checks are cheap:

- **Count the answers you had to cut off.** There, a copied answer costs the model nothing.
- **Take the help away before the final answer.** Put the model’s own working under the bare question and ask, for 3 and for 4. Only the extra fall of 4 counts.
- **Plant wrong answers.** See how much more often the model picks them than it does without the note.

And if you want to use notes like these to train a model:

- **Find out where the answer shows up.** If it opens the note, cut it or move it to the end.
- **Test without the notes.** A model can look far better with them and still not solve anything new by itself.
- **Look for remembered answers.** Search for words like “recall” and “known problem”, and decide whether you want those rows.
- **Check the terms.** Anthropic [doesn’t allow](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) training a competing model on Claude’s answers without written permission, and its list of competing uses includes general chatbots.

**Say it:** nothing, useless help, help without the answer, full help, only the answer. Then take the help away and ask once more.

## Explain it to someone

Try each of these out loud before you open it.

<details class="qa"><summary>So is Claude’s reasoning worth anything to a small model?</summary><p>Yes, about 7 to 14 points in our four main tests, or between a fifth and two fifths of what the full notes added. On maths, it still added 10.5 points when Qwen couldn’t look at the note at the end. But next to the answer it adds little to the score. And when Qwen had more room to think, it added only about 4 points, in a check too small to be sure.</p></details>
<details class="qa"><summary>So with the notes, a small model can solve 82% of these maths questions?</summary><p>No. It gave the right answer to 82% of them, but it had finished only about a quarter of the questions by itself. The other answers came after we had stopped it, and many of those it only read off the note.</p></details>
<details class="qa"><summary>Why not just compare the scores with and without notes?</summary><p>Because that mixes three things: the extra text, the method and the answer. The score goes up in the same way whichever of them did it. You have to take them away one at a time.</p></details>
<details class="qa"><summary>Giving a model the answer is cheating. Who would do that?</summary><p>Hardly anyone does it on purpose. But in 81% of the maths rows, the answer is somewhere in the notes. The same happens with a retrieved page that holds the answer, or with an example that is too close to the question.</p></details>
<details class="qa"><summary>How do you know that the model copied?</summary><p>We let Qwen write with the full notes, stopped it, and took the notes away before its final answer. On maths it fell from 87% to 52%. With only the reasoning it went from 41% to 40%, so losing a note doesn’t do the harm. And when Qwen worked with useless notes and saw the answer only at the end, it went from 29% to 80%.</p></details>
<details class="qa"><summary>Does it still use the reasoning when the answer is there too?</summary><p>Hardly for its score, because the bare line does about as well as the full notes. But with the full notes, Qwen finished more questions by itself and got them right: 25% against 19% on maths, and 49% against 41% on multiple choice. The second run showed the same. So the reasoning and its last steps still help it to finish.</p></details>
<details class="qa"><summary>Why would a model believe a wrong note, when it was told that notes may be wrong?</summary><p>We didn’t test the reason. We do know when it happens: most on questions it can’t do, and more often when we stopped it before it had finished. For Qwen, much more room to think made no clear difference. Our guess is that it then has nothing better to put against the note.</p></details>
<details class="qa"><summary>What does “95% range, 7 to 16” mean?</summary><p>If we asked another 456 questions like these, the gain would usually land between 7 and 16 points. That is not quite 95% of the time, because luck played a part in our own 11 too. The range covers the luck of the draw, and it says nothing about other kinds of questions or other models.</p></details>
<details class="qa"><summary>Does this mean that training on such notes is useless?</summary><p>No. We didn’t test that, and the dataset’s author reports a large gain. What we can say is that a high score with the notes in the prompt tells you little about what training on them would do.</p></details>
<details class="qa"><summary>How could I use this tomorrow?</summary><p>Take a hundred of your own questions and ask each one in the five ways. The third against the second shows what the method is worth, and the fifth against the fourth whether copying is enough. Then ask again for the answers that were cut off, with the help taken away.</p></details>

## What we can’t say yet

- **Reading notes isn’t the same as training on them.** A model trained on these notes may pick up more, or something else. And Claude’s full reasoning may be worth more than these short summaries.
- **The split isn’t perfectly clean.** The amber part of the notes often holds a last bit of working too, and some notes were cut too early. Both hide some of the reasoning’s value.
- **Most of Qwen’s answers were stopped at the limit.** Without notes, it finished 17% of its maths answers and 33% of the others by itself. Inkling finished 30% and 53%. Even with thinking on and 16,000 tokens, Qwen finished only 22%. So we can’t say what the answer would add for a model with all the room it needs.
- <span id="can-only-the-largest-models-solve-these"></span>**We could only test some of the notes.** Our questions are 28% of the maths rows and 58% of the multiple-choice ones. In most of the others, the answer comes too early or there are no notes.
- **We changed some rules along the way.** We set the 3,000-token limit after a test on 80 questions, when we had already seen its scores. We decided to leave out the 161 flagged questions after the main runs. And we asked Inkling twice for the answers we had stopped, because our first request landed inside its draft. That raised its maths scores by 4 to 12 points.
- **Two small models, and few runs.** We never took the note away from Inkling. The ranges come from resampling the questions, not from many runs, and the full notes on maths got 82% in one run and 87% in the next. Larger models may lean on notes less.

## Run it yourself

[A small notebook](/notebooks/borrowed-notes-small.ipynb) has all the code in this post, and the real outcomes of both runs. It runs on a laptop in a few minutes, or you can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/borrowed-notes-small.ipynb). Change something, and guess first what happens:

- Give the copier and the worker a wrong answer. Who is hurt, and how badly?
- Work out [](#table-square) for only the maths questions that Qwen got wrong twice without notes. How big is the look at the end there?
- Train the toy on both orders, half and half. Which way does it write its notes, and how often is it right?

The full test is in [the big notebook](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/borrowed_notes.ipynb): the code that cuts the notes, the prompts, the runs, the scoring and our marked answers. It is a tidied copy of what we ran, and we haven’t run that copy from top to bottom. On an A100 GPU with 80 GB, the first run took a bit over five hours, and the second about an hour and a half. The second run’s [plan, code and results](https://github.com/arunslb123/arunprakashai/tree/main/experiments/borrowed-notes) are on GitHub.

Two papers ask questions close to ours:

- [Reasoning that Travels](https://arxiv.org/abs/2605.28913), which hands full reasoning from one model to another. On contest maths, a model that had to answer at once was helped mostly by the answer in it. When it could keep working, part of the reasoning helped too.
- [Reasoning models don’t always say what they think](https://arxiv.org/abs/2505.05410), where Anthropic planted hints to see whether models admit to using them.
