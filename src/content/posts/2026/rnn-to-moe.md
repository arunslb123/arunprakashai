---
title: "From RNN to mixture of experts, one repair at a time"
searchTitle: "RNN, LSTM, attention, KV cache and MoE on one tiny dataset"
description: "RNN, LSTM, attention, FlashAttention, KV cache and MoE, each built in a few lines of PyTorch on one tiny dataset, and each one fixing the last."
date: 2026-12-26T12:00:00Z
topic: models
cover:
  idea: "What do you keep of the past?"
  motif: lookback
  ground: light
tags: ["RNN", "LSTM", "BiLSTM", "attention", "transformer", "FlashAttention", "KV cache", "speculative decoding", "mixture of experts", "linear attention", "Kimi K3", "PyTorch"]
---

**Every idea between the RNN and a 2026 frontier model repairs one of two things: what a model keeps of the past, or what keeping it costs.** We build them all on one tiny dataset, numbers read aloud, in a few lines of PyTorch each. Every model fails first, where you can see it, and the next one fixes that.

- **Memory.** Five models with about 150,000 weights each learned to read numbers aloud. Of 9,000 numbers they had never seen, the RNN got 24% completely right, the LSTM 61%, the LSTM with attention 98% and the transformer 99.7%.
- **Cost.** On one GPU, plain attention over 16,384 tokens needed 8.6 GB of working memory and FlashAttention needed 17 MB, for the same answer. With a KV cache, our transformer wrote the same words with 14 times less reading.
- **The old ideas came back.** The RNN’s note, the LSTM’s gate, the fixed window and the separate reader and writer are all inside models that came out in 2026.

Here is a test for the end. In July, [a post on X](https://x.com/elliotarledge/status/2072814573753975266) listed what one program on a GPU does to write one word with a new model:

> KDA gated-delta state, MLA absorbed-latent attention with online softmax, MoE router + top-8 experts, RMSNorms, even the KV cache append

If that reads like noise, good. We come back to it at the end and read it piece by piece.

<h2 class="bare">If you have two minutes</h2>

| Idea | What was wrong before it | What it does about it |
| --- | --- | --- |
| **RNN** | A window of a few words can’t see far enough | Carries a note from word to word, and rewrites it each time |
| **LSTM** | Rewriting wears the note out | Edits the note instead. Gates decide what to keep, add and show |
| **BiLSTM** | A reader can’t know what comes later | Adds a second reader that starts from the other end |
| **Attention** | One note has to hold everything, before anyone asks a question | Keeps every note and looks up the one it needs |
| **Transformer** | Notes have to be written one after another | Drops the note-taking. Every word looks back at once |
| **FlashAttention** | The table of who looks at whom is too big for fast memory | Works in small tiles and never stores the table |
| **KV cache** | Each new word redoes all the work of the old ones | Saves two short lists of numbers per word, and reuses them |
| **Speculative decoding** | One word per trip through all the weights | A small model guesses ahead, the big one checks several words in one trip |
| **Mixture of experts** | Every word pays for every weight | Many small networks, and a router that picks a few for each word |
| **Linear attention, KDA** | The cache never stops growing | Goes back to a note of fixed size, with better editing |

*Table: The whole post in ten rows. {#table-short}*

The first half of the post is about memory, the second half about cost. Each section ends with one line you can say out loud. If you know a part, read that line and move on.

## Numbers, read aloud

All of it runs on one task. The model gets the digits of a number one at a time, then a language, and has to write the number in words.

```text
4 2 7 en  four hundred twenty seven .
4 2 7 de  vier hundert sieben und zwanzig .
4 2 7 fr  quatre cent vingt sept .
```

We took the idea from fast.ai, whose [chapter on language models](https://github.com/fastai/fastbook/blob/master/12_nlp_dive.ipynb) teaches RNNs with a file of written-out numbers. We added the digits and two more languages, so it becomes a small translation problem. [](#fig-tape) shows what makes it a good one.

<figure class="figure" id="fig-tape" data-draw="rnn/tape">
<figcaption>Which digit each word comes from. German says the 7 before the 20, so its lines cross. The dot marks the end.</figcaption>
</figure>

To write “seven”, a model has to remember a digit it read several steps ago. To write German, it has to fetch the digits out of order. French is odder still: 97 is *quatre vingt dix sept*, or four twenty ten seven. And the whole vocabulary is only 112 tokens, so everything trains in minutes. (A **token** is one item on the tape: here a digit, a language or a word.)

There are 300,000 numbers of 1 to 12 digits to learn from. One number in ten was set aside, so the test uses only numbers the models have never seen. An answer counts as right only if every word of it is right.

Here is where we are going. [](#fig-try) runs the finished models in your browser. Try 97 in French, then a long number. Then swap the transformer for the RNN.

<figure class="figure" id="fig-try" data-rnn-demo>
<figcaption>The models from this post, running on your device. With attention, tap a word to see which digits the model looked at to write it.</figcaption>
</figure>

Every model below has the same shape. Turn each token into a list of `d` numbers, let a *body* mix in what came before, and turn the result into a score for each possible next token.

```python
class LM(nn.Module):
    def __init__(self, body, d):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d)   # token -> d numbers
        self.body = body                         # the part we will swap
        self.out = nn.Linear(d, len(VOCAB))      # d numbers -> scores
    def forward(self, x):
        return self.out(self.body(self.emb(x)))
```

The data and the training loop stay the same all the way through. From here on we only swap the body.

## A window can’t see far enough

The simplest body looks at the last few tokens and nothing else. Ours sees four.

```python
class Window(nn.Module):
    def __init__(self, d, k=4, wide=256):
        super().__init__(); self.k = k
        self.net = nn.Sequential(nn.Linear(k*d, wide), nn.GELU(),
                                 nn.Linear(wide, d))
    def forward(self, x):                    # x: batch, time, d
        x = F.pad(x, (0, 0, self.k-1, 0))    # blanks before the start
        x = x.unfold(1, self.k, 1)           # the last k tokens at each place
        return self.net(x.flatten(2))        # side by side, through a network
```

It gets 28% of the two-digit numbers right, 2% of the three-digit ones and 0% of the five-digit ones. [](#fig-window) shows why. By the time it has written “four hundred twenty”, the 7 has slid out of view.

<figure class="figure" id="fig-window" data-draw="rnn/window">
<figcaption>What a window of four tokens sees when it has to write the last word of 427.</figcaption>
</figure>

We could make the window longer. That only moves the wall, and every extra place needs its own weights. We want something that doesn’t care how long the text is.

**Say it:** a window remembers perfectly, but only the last few words.

## An RNN carries a note

So let the model carry a note. It reads a token, updates the note, and hands it to itself for the next token. The note has a fixed size, so the text can be as long as you like.

```python
class RNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.inp, self.mem = nn.Linear(d, d), nn.Linear(d, d)
    def forward(self, x):
        h, out = torch.zeros_like(x[:, 0]), []    # h is the note, still blank
        for x_t in x.unbind(1):                   # one token at a time
            h = torch.tanh(self.inp(x_t) + self.mem(h))   # rewrite the note
            out.append(h)
        return torch.stack(out, 1)
```

The `for` loop is the whole idea. The same weights are used at every step, and `h` is all that passes from one step to the next. This is a **recurrent neural network**, and `h` is called its hidden state. (`tanh` squashes every number to between −1 and 1, so that the note can’t blow up.) With the same weights copied in, our loop gives the same numbers as PyTorch’s `nn.RNN`, so from here on we use theirs, which is faster.

<figure class="figure" id="fig-note" data-draw="rnn/note">
<figcaption>An RNN reading 427. The note stays the same size, and each token writes over all of it.</figcaption>
</figure>

[](#fig-note) shows it at work. It gets 100% of two-digit numbers right and 49% of four-digit ones, but only under 1% with eight digits. Where do the digits go?

We can look. We gave the trained network twelve random digits, stopped it, and tried to read each digit back from the note with the simplest reader there is, one straight-line fit. [](#fig-left) shows how many came back.

<figure class="figure" id="fig-left" data-rnn="left">
<p class="chart-title">Digits we could read back from the note, in %</p>
<div class="strips" style="--n:12;--name:9.5rem">
<div class="head"><p>Digit</p><div class="cells"><i>1st</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>last</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 1st: 10%, 2: 10%, 3: 10%, 4: 10%, 5: 12%, 6: 15%, 7: 20%, 8: 30%, 9: 50%, 10: 80%, 11: 100%, last: 100%"><i style="--v:0.100">10</i><i style="--v:0.100">10</i><i style="--v:0.100">10</i><i style="--v:0.100">10</i><i style="--v:0.120">12</i><i style="--v:0.150">15</i><i style="--v:0.200">20</i><i style="--v:0.300">30</i><i style="--v:0.500">50</i><i style="--v:0.800">80</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
<div><p>LSTM</p><div class="cells" role="img" aria-label="LSTM. 1st: 60%, 2: 70%, 3: 70%, 4: 70%, 5: 70%, 6: 80%, 7: 80%, 8: 90%, 9: 90%, 10: 100%, 11: 100%, last: 100%"><i style="--v:0.600">60</i><i style="--v:0.700">70</i><i style="--v:0.700">70</i><i style="--v:0.700">70</i><i style="--v:0.700">70</i><i style="--v:0.800">80</i><i style="--v:0.800">80</i><i style="--v:0.900">90</i><i style="--v:0.900">90</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>20,000 random numbers of 12 digits, read back right after the last digit. A blind guess gets 10%. For the LSTM we read both of its notes.</figcaption>
</figure>

The last few digits are there. The early ones have worn away, although nobody decided to drop them. Look at the line that updates `h`: at every step the whole note goes through the same matrix and gets squashed. Do that often enough and something gets a little smaller each time.

```python
0.9 ** 30, 1.1 ** 30      # 0.042, 17.4
```

Training has the same trouble in reverse. To learn that the first digit mattered for the last word, the blame for a wrong word has to travel back through every step in between, and it shrinks at each one. This is the **vanishing gradient**. (If the numbers grow instead, it explodes. The usual fix for that is to cap it, which our training loop does.)

**Say it:** an RNN is one note of fixed size, rewritten at every word. Rewriting is what wears it out.

## The LSTM edits the note

If rewriting wears the note out, don’t rewrite it. Keep a second note, `c`, that is only ever edited: rub out a little, add a little.

```python
class LSTM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.inp, self.mem = nn.Linear(d, 4*d), nn.Linear(d, 4*d)
    def forward(self, x):
        h = c = torch.zeros_like(x[:, 0]); out = []
        for x_t in x.unbind(1):
            add, keep, new, show = (self.inp(x_t) + self.mem(h)).chunk(4, -1)
            c = keep.sigmoid() * c + add.sigmoid() * new.tanh()   # edit
            h = show.sigmoid() * c.tanh()                         # show part
            out.append(h)
        return torch.stack(out, 1)
```

`sigmoid` turns any number into one between 0 and 1, so `keep`, `add` and `show` act like taps. These are the **gates**. We don’t set them. Each one is a small layer that learns, for every number in the note, when to open and when to shut.

<figure class="figure" id="fig-gates" data-draw="rnn/gates">
<figcaption>One step of an LSTM. The long note goes straight through on top. It is only multiplied by the keep gate and added to.</figcaption>
</figure>

Now look at what happens to `c` when `keep` is 1 and `add` is 0. It comes out exactly as it went in, after one step or after a thousand. There is no matrix and no squashing on that road ([](#fig-gates)). The blame can travel back along it just as easily, so the network can learn from things that happened long ago.

That is an LSTM, short for long short-term memory. The [1997 original](https://deeplearning.cs.cmu.edu/S20/document/readings/LSTM.pdf) could add and show but not forget. The keep gate, usually called the forget gate, came [three years later](https://sonar.ch/global/documents/133388), and a [large comparison](https://proceedings.mlr.press/v37/jozefowicz15.pdf) in 2015 found it to be the most important part. Remember it. It turns up again in a model with 2.8 trillion weights.

On our task the LSTM gets 61% of all numbers right, against 24% for the RNN. In [](#fig-left) you can see why: far more of the early digits are still in its note.

LSTMs were the best language models for years. The recipe behind today’s chatbots, where you train on lots of text first and tune for a task later, was worked out on LSTMs, by [Andrew Dai and Quoc Le](https://arxiv.org/abs/1511.01432) in 2015 and by [Jeremy Howard and Sebastian Ruder](https://arxiv.org/abs/1801.06146) in 2018. And in many voice assistants, a small LSTM still decides [whether anyone is talking](https://www.youtube.com/watch?v=hMlLw1LeIK8&t=346s).

**Say it:** an LSTM is an RNN with a second note that is edited, never rewritten. Gates decide what to keep, what to add and what to show.

## Reading from both ends

Is the 4 in 427 “forty” or “four hundred”? When you have only heard the 4, you can’t know. It depends on how many digits are still to come.

We gave this puzzle to two small LSTMs: for each digit, say whether it is in the ones, tens or hundreds place of its group. One reads from left to right. The other is really two LSTMs, one from each end, and their notes are put side by side. That pair is a **bidirectional LSTM**, or BiLSTM.

```python
nn.LSTM(d, d)                       # 38.5% right
nn.LSTM(d, d, bidirectional=True)   # 100.0% right
```

The first result isn’t bad luck. With numbers of 1 to 12 digits, 38.5% is the best score that anyone can get without knowing how long the number is. No training can fix it, because the answer isn’t on the tape yet. The second reader has it from the start ([](#fig-both)).

<figure class="figure" id="fig-both" data-draw="rnn/both">
<figcaption>What each reader knows when it gets to the 4. Only the one that comes from the right has seen how many digits follow.</figcaption>
</figure>

So why isn’t every model bidirectional? Because a model that writes can’t read what it hasn’t written yet. For a few years, the best translation systems used both kinds: a BiLSTM to read the whole sentence, then an ordinary LSTM to write the translation. The reader is called the **encoder** and the writer the **decoder**. What passed between them was one note.

**Say it:** a BiLSTM is two readers starting from opposite ends. It is for understanding text you already have, not for writing new text.

## Attention keeps every note

One note is the next thing to break. Charlie O’Neill of Baseten [explains it with Harry Potter](https://www.youtube.com/watch?v=dyeea15BcH8&t=907s). For “the cat sat on the …”, a note of fixed size is plenty. Now read the first six Harry Potter books and continue with the seventh, from a note of the same size.

Size is only half of it. The note is also finished before the writer knows what it will need.

Here is a test that shows it. We read out a list of names, each with a one-digit number, and then ask for one of them: `K 4 B 9 T 2 … ? B`. We gave the same LSTM the same lists in two ways. Once the question came first, once it came last.

<figure class="figure" id="fig-book" data-rnn="book">
<p class="chart-title">Right answers, in %, by how many names are on the list</p>
<div class="strips" style="--n:7;--name:11rem">
<div class="head"><p>Names</p><div class="cells"><i>1</i><i>2</i><i>4</i><i>8</i><i>12</i><i>16</i><i>24</i></div></div>
<div><p>LSTM, question first</p><div class="cells" role="img" aria-label="LSTM, question first. 1: 100%, 2: 80%, 4: 48%, 8: 33%, 12: 27%, 16: 24%, 24: 20%"><i style="--v:1.000">100</i><i style="--v:0.796">80</i><i style="--v:0.479">48</i><i style="--v:0.334">33</i><i style="--v:0.274">27</i><i style="--v:0.241">24</i><i style="--v:0.200">20</i></div></div>
<div><p>LSTM, question last</p><div class="cells" role="img" aria-label="LSTM, question last. 1: 100%, 2: 56%, 4: 38%, 8: 31%, 12: 25%, 16: 22%, 24: 20%"><i style="--v:1.000">100</i><i style="--v:0.565">56</i><i style="--v:0.383">38</i><i style="--v:0.306">31</i><i style="--v:0.249">25</i><i style="--v:0.224">22</i><i style="--v:0.197">20</i></div></div>
<div><p>Attention, question last</p><div class="cells" role="img" aria-label="Attention, question last. 1: 100%, 2: 100%, 4: 100%, 8: 100%, 12: 100%, 16: 100%, 24: 98%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.983">98</i></div></div>
</div>
<figcaption>The same LSTM and the same lists. Only the place of the question changes. A blind guess gets 10%. The last row is one layer of the attention we are about to build.</figcaption>
</figure>

When the question comes first, the LSTM gets every one right, even with 24 names ([](#fig-book)). It only has to listen for one name. When the question comes last, it has to remember the whole list, just in case, and with 24 names it does little better than guessing. The network is the same and the list is the same. It just doesn’t know in time what matters.

In real text the question nearly always comes last. You find out which word matters when you need it.

Dzmitry Bahdanau, an intern in 2014, ran into this with a translation model that squeezed each sentence into one note. The way out, says [an email from years later](https://x.com/karpathy/status/1864023344435380613), came from translation exercises at school. When you translate, your eyes go back and forth between the two texts. You don’t memorise the sentence first. So Bahdanau let the model look back too.

That is **attention**: keep the note from every step, and look up the one you need. To look something up you need three things.

- Each note gets a label. It is called the **key**.
- Each note gets its contents. That is the **value**.
- The word being written asks a question, the **query**.

All three are lists of numbers that the model learns to make. Compare the question with every label, turn the scores into shares that add up to 1, and take that much of each value.

```python
def attend(q, k, v, may_look):
    score = q @ k.transpose(-2, -1)             # question against every label
    score = score / q.shape[-1]**0.5            # keep the scores moderate
    score = score.masked_fill(~may_look, -math.inf)       # no looking ahead
    w = score.softmax(-1)                       # shares that add up to 1
    return w @ v, w                             # a weighted average
```

`softmax` raises *e* to each score and divides by the total, so a small lead in score becomes a big share. [](#fig-look) shows one lookup.

<figure class="figure" id="fig-look" data-draw="rnn/look">
<figcaption>One lookup, for the last word of 427. The labels and shares are made up for the drawing. The real ones are in the next figure.</figcaption>
</figure>

We can set the scores by hand and make one attention step read 427:

```python
digits = torch.tensor([4., 2., 7.])
w = torch.tensor([math.log(100), math.log(10), math.log(1)]).softmax(0)
w               # 0.9009, 0.0901, 0.0090
w @ digits      # 3.8468, and times 111 that is 427
```

It is a weighted average and nothing more. Attention can find one digit or blend several, and which one it does depends only on the scores.

Add this to our LSTM and it gets 98% right instead of 61%, with no more weights than before. German gains the most. The plain LSTM read 78% of the English numbers right but only 34% of the German ones, where it has to hold one digit back while it says the next. With attention, German gets to 96%.

We can also see what it does, because the shares are there to look at. [](#fig-looks) shows them for 427. English and French go through the digits from left to right. German jumps to the 7, then back to the 2. Nobody told the model about German word order.

<figure class="figure" id="fig-looks" data-rnn="looks">
<p class="chart-title">Where the LSTM looks before it writes each word of 427, in %</p>
<div class="looks">
<div><p class="chart-title">English</p><div class="grid" role="img" aria-label="English: four looks at 4, 2, 7 with 90, 5, 5%; hundred looks at 4, 2, 7 with 90, 5, 5%; twenty looks at 4, 2, 7 with 90, 5, 5%; seven looks at 4, 2, 7 with 90, 5, 5%"><b></b><span>4</span><span>2</span><span>7</span><b>four</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>hundred</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>twenty</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>seven</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i></div></div>
<div><p class="chart-title">German</p><div class="grid" role="img" aria-label="German: vier looks at 4, 2, 7 with 90, 5, 5%; hundert looks at 4, 2, 7 with 90, 5, 5%; sieben looks at 4, 2, 7 with 90, 5, 5%; und looks at 4, 2, 7 with 90, 5, 5%; zwanzig looks at 4, 2, 7 with 90, 5, 5%"><b></b><span>4</span><span>2</span><span>7</span><b>vier</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>hundert</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>sieben</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>und</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>zwanzig</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i></div></div>
<div><p class="chart-title">French</p><div class="grid" role="img" aria-label="French: quatre looks at 4, 2, 7 with 90, 5, 5%; cent looks at 4, 2, 7 with 90, 5, 5%; vingt looks at 4, 2, 7 with 90, 5, 5%; sept looks at 4, 2, 7 with 90, 5, 5%"><b></b><span>4</span><span>2</span><span>7</span><b>quatre</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>cent</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>vingt</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i><b>sept</b><i style="--v:0.90">90</i><i style="--v:0.05">5</i><i style="--v:0.05">5</i></div></div>
</div>
<figcaption>One row for each word it writes, one column for each digit. What is missing to 100% goes to the language tag and the words it has already written.</figcaption>
</figure>

**Say it:** an RNN has to decide what to remember before it knows the question. Attention keeps everything and decides when it is asked.


## The transformer drops the note-taker

By now every word looks back at every note. So what is the note-taker still for? In 2017 a team at Google took it out and kept only the attention. They called the paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762), and the model the **transformer**.

What you gain is time. An LSTM can’t start on the tenth word before it has finished the ninth. Attention does all the words of a text at once, which is exactly what a GPU is good at.

What you lose is order, and somewhere to think. Each needs a repair.

- **Order.** Attention is an average, and an average doesn’t care what comes first. Without the LSTM, one layer of attention gives exactly the same answer for 427 and 247. So we add a list of numbers to each token that says where it stands. (Newer models turn the keys and queries by an angle that depends on the place. That is called RoPE.)
- **Thinking.** An average can only mix what is already there. So after looking back, each token goes through a small network of its own, the **MLP**.
- **Depth.** One round of looking and thinking is not much, so we stack them. Each block *adds* its result to what came in and never overwrites it.

```python
class Block(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)   # rescale
        self.attn = Attn(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(),
                                 nn.Linear(4*d, d))
    def forward(self, x):
        x = x + self.attn(self.n1(x))      # look back, add what you found
        return x + self.mlp(self.n2(x))    # think, add what you thought
```

`Attn` is our `attend` from the last section, run four times side by side on a quarter of the numbers each. These are the **heads**. They let a word ask four questions at once.

That `x = x + …` is an old friend. It is the LSTM’s long note, a lane that is only ever added to. The LSTM’s lane runs along the words, and this one runs up through the layers ([](#fig-map)). It is called a **residual connection**. Zhilin Yang, founder of the company behind Kimi, [puts it in one line](https://www.youtube.com/watch?v=CwePo4847ho&t=1936s) and credits Ilya Sutskever: an LSTM, rotated by 90 degrees.

<figure class="figure" id="fig-map" data-draw="rnn/map">
<figcaption>One map for the whole post. Words go from left to right, layers from bottom to top. Each idea is a way for something to travel on this grid.</figcaption>
</figure>

One rule stays. During training the whole answer is on the tape, so a word could cheat by looking at the next one. The `may_look` table hides everything to the right. It looks like a restriction. Two sections from now it saves us most of the work.

[](#fig-race) puts all five models side by side. Read it row by row and you see each repair push the wall further out.

<figure class="figure" id="fig-race" data-rnn="race">
<p class="chart-title">Numbers read completely right, in %, by how many digits they have</p>
<div class="strips" style="--n:11;--name:9.5rem">
<div class="head"><p>Digits</p><div class="cells"><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>12</i></div></div>
<div><p>Window of 4 tokens</p><div class="cells" role="img" aria-label="Window of 4 tokens. 2: 28%, 3: 2%, 4: 0%, 5: 0%, 6: 0%, 7: 0%, 8: 0%, 9: 0%, 10: 0%, 11: 0%, 12: 0%"><i style="--v:0.285">28</i><i style="--v:0.024">2</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 2: 100%, 3: 78%, 4: 49%, 5: 13%, 6: 3%, 7: 0%, 8: 0%, 9: 0%, 10: 0%, 11: 0%, 12: 0%"><i style="--v:1.000">100</i><i style="--v:0.777">78</i><i style="--v:0.490">49</i><i style="--v:0.131">13</i><i style="--v:0.032">3</i><i style="--v:0.004">0</i><i style="--v:0.001">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i></div></div>
<div><p>LSTM</p><div class="cells" role="img" aria-label="LSTM. 2: 85%, 3: 98%, 4: 96%, 5: 74%, 6: 82%, 7: 76%, 8: 55%, 9: 59%, 10: 46%, 11: 30%, 12: 17%"><i style="--v:0.848">85</i><i style="--v:0.983">98</i><i style="--v:0.957">96</i><i style="--v:0.739">74</i><i style="--v:0.825">82</i><i style="--v:0.761">76</i><i style="--v:0.547">55</i><i style="--v:0.586">59</i><i style="--v:0.456">46</i><i style="--v:0.304">30</i><i style="--v:0.170">17</i></div></div>
<div><p>LSTM + attention</p><div class="cells" role="img" aria-label="LSTM + attention. 2: 100%, 3: 100%, 4: 100%, 5: 100%, 6: 99%, 7: 98%, 8: 98%, 9: 97%, 10: 96%, 11: 96%, 12: 94%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.995">99</i><i style="--v:0.994">99</i><i style="--v:0.981">98</i><i style="--v:0.985">98</i><i style="--v:0.969">97</i><i style="--v:0.964">96</i><i style="--v:0.959">96</i><i style="--v:0.940">94</i></div></div>
<div><p>Transformer</p><div class="cells" role="img" aria-label="Transformer. 2: 100%, 3: 100%, 4: 100%, 5: 100%, 6: 100%, 7: 100%, 8: 99%, 9: 100%, 10: 100%, 11: 99%, 12: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.998">99</i><i style="--v:0.994">99</i><i style="--v:0.995">99</i><i style="--v:0.999">99</i><i style="--v:0.991">99</i><i style="--v:0.999">99</i></div></div>
</div>
<figcaption>9,000 numbers that no model had seen, among them only 33 with two digits. The whole table is about one thing: how much of the past is left when it is needed.</figcaption>
</figure>

At this size the LSTM with attention comes close to the transformer. The transformer’s real advantage is that it can be made a thousand times bigger, because its work can be shared out.

**Say it:** a transformer is attention with the RNN taken out. Look back, think, add it to what you had, and repeat.

## Fetching is slower than computing

That was the half about memory. From here on, every trick gives the same answer as before, or nearly. What changes is the cost.

One fact explains the rest of this post. A chip has a small workbench where it calculates, and a big store next door where the numbers live. Before it can use a number it has to fetch it, through a narrow door ([](#fig-door)).

<figure class="figure" id="fig-door" data-draw="rnn/door">
<figcaption>The two memories of a GPU, with the sizes and speeds of an Nvidia A100, the card in the FlashAttention paper. The workbench is about 2,000 times smaller and 13 times faster.</figcaption>
</figure>

How narrow is it? Nvidia’s newer B200 can do 2,250 trillion sums a second, but only 4 trillion numbers a second fit through its door ([Stanford’s CS336 has the figures](https://www.youtube.com/watch?v=JuoVZkPBiKk&t=2232s)). That is about 560 sums in the time one number takes to arrive. If a program does two sums with each number it fetches, the chip spends nearly all its time waiting.

You can see it with one line of PyTorch. `W` is a table of 537 MB. We multiplied it with one list of numbers, then with four lists at once, then sixteen.

<figure class="figure" id="fig-fetch" data-rnn="fetch">
<p class="chart-title">Time to multiply one table with several lists of numbers</p>
<ul class="bars">
<li><p>1 list at once</p><p class="value">0.50 ms</p><div class="track"><i class="forecaster" style="left:0;width:49.60%"></i></div></li>
<li><p>4 lists at once</p><p class="value">0.51 ms</p><div class="track"><i class="" style="left:0;width:50.20%"></i></div></li>
<li><p>16 lists at once</p><p class="value">0.53 ms</p><div class="track"><i class="" style="left:0;width:52.57%"></i></div></li>
<li><p>64 lists at once</p><p class="value">0.63 ms</p><div class="track"><i class="" style="left:0;width:62.06%"></i></div></li>
<li><p>256 lists at once</p><p class="value">1.01 ms</p><div class="track"><i class="" style="left:0;width:100.00%"></i></div></li>
</ul>
<figcaption>A table of 16,384 × 16,384 numbers on an A100. The middle one of 30 runs.</figcaption>
</figure>

One list takes 0.50 ms. 16 lists take 0.53 ms: 16 times the work, and hardly any more time. The long part is getting `W` through the door, and that has to happen once, however many lists are waiting for it. That is why AI services **batch**: they let many people’s requests share one trip.

From here on, ask one question about everything: what is the chip waiting for?

**Say it:** [“The math is fast. The fetching is slow.”](https://www.youtube.com/watch?v=ckoi0RTEgcY&t=1840s)

## FlashAttention never stores the table

Attention compares every word with every word. For a text of 16,384 tokens that is a table of 268 million scores, for each head. The plain way writes the whole table to the big store, fetches it again for the softmax, writes it back, fetches it once more to average the values, and then throws it away.

Why not do it in small tiles that fit on the workbench? Because softmax divides by the total of a whole row, it seems you need the whole row first.

You don’t. Say you want the average height of people walking through a door. You don’t need them all in one room. You keep two numbers, the total height and the head count, and divide at the end. Attention is a weighted average, so it can stand at the door too.

There is one snag. The weights are *e* to the score, and that gets too big to write down very quickly. So measure every score from the biggest one seen so far. When a bigger one walks in, shrink the old totals to match. Now there are three numbers to keep. [](#table-online) does it by hand for three words with scores 1, 3 and 2 and contents 10, 20 and 30.

| After word | Biggest score so far | Sum of weights | Weighted sum | What happened |
| --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 10 | *e*⁰ = 1 |
| 2 | 3 | 1.1353 | 21.353 | New biggest. Shrink the old sums by *e*⁻² = 0.1353, then add 1 and 20 |
| 3 | 3 | 1.5032 | 32.390 | Add *e*⁻¹ = 0.3679, and 0.3679 × 30 |

*Table: The softmax average, one word at a time. At the end, 32.390 / 1.5032 = 21.547, the same as with all three at once. {#table-online}*

The same works for a whole tile of words at a time ([](#fig-tiles)).

<figure class="figure" id="fig-tiles" data-draw="rnn/tiles">
<figcaption>The same table of scores, two ways. Rows are the words that ask, columns the words they look at. What is amber is on the workbench only for a moment.</figcaption>
</figure>


```python
def tiled(q, k, v, tile=64):
    N, d = q.shape; out = torch.empty(N, v.shape[1])
    for i in range(0, N, tile):                     # a few questions
        Q = q[i:i+tile]
        big = torch.full((len(Q), 1), -math.inf)    # biggest score so far
        bot, top = torch.zeros(len(Q), 1), torch.zeros(len(Q), v.shape[1])
        for j in range(0, N, tile):                 # walk along the text
            s = Q @ k[j:j+tile].T / d**0.5          # one tile of scores
            new = torch.maximum(big, s.amax(1, keepdim=True))
            shrink, w = (big - new).exp(), (s - new).exp()
            bot = bot * shrink + w.sum(1, keepdim=True)
            top = top * shrink + w @ v[j:j+tile]
            big = new
        out[i:i+tile] = top / bot                   # divide once, at the end
    return out
```

This is the idea of **FlashAttention**. The real one is written for the GPU by hand, so that every tile stays on the workbench. [](#fig-flash) shows what that does to the memory it needs.

<figure class="figure" id="fig-flash" data-rnn="flash">
<p class="chart-title">Working memory for one attention step</p>
<ul class="bars pairs">
<li><p>4,096 tokens, plain</p><p class="value">537 MB</p><div class="track"><i class="lost" style="left:0;width:1.56%"></i></div></li>
<li><p>4,096 tokens, FlashAttention</p><p class="value">4 MB</p><div class="track"><i class="gradient" style="left:0;width:0.01%"></i></div></li>
<li><p>16,384 tokens, plain</p><p class="value">8.6 GB</p><div class="track"><i class="lost" style="left:0;width:25.00%"></i></div></li>
<li><p>16,384 tokens, FlashAttention</p><p class="value">17 MB</p><div class="track"><i class="gradient" style="left:0;width:0.05%"></i></div></li>
<li><p>32,768 tokens, plain</p><p class="value">34.4 GB</p><div class="track"><i class="lost" style="left:0;width:100.00%"></i></div></li>
<li><p>32,768 tokens, FlashAttention</p><p class="value">34 MB</p><div class="track"><i class="gradient" style="left:0;width:0.10%"></i></div></li>
</ul>
<figcaption>Eight heads of 64 numbers each, in 16-bit, on an A100. The FlashAttention bars are there, they are just very short. The biggest difference between the two answers was 0.001, which is rounding.</figcaption>
</figure>

The [2022 paper](https://arxiv.org/abs/2205.14135) counted what happens inside. FlashAttention does 13% *more* arithmetic than the plain way, moves 9 times less data through the door, and is 5.7 times faster. The arithmetic was never what the chip was waiting for.

Look again at the inner loop. It walks along the text with three running totals and updates them at each step. That is a note, and this is an RNN. Unlike the RNN’s note, it loses nothing, because a sum is a sum in any order.

Three things people get wrong about it:

- **It is not an approximation.** The answer is the same up to rounding.
- **It is not linear.** Twice the text still means four times the sums. Only the memory stops growing that way.
- **You may already use it, or not.** PyTorch’s `F.scaled_dot_product_attention` picks a fast version when your inputs allow it. On newer Nvidia chips that is often Nvidia’s own. Give it 16-bit numbers, and `is_causal=True` instead of a mask, or you drop back to a slower one.

And it hardly helps when a model writes. One new word asks one question, so there is a single row and no table to avoid. What hurts then is something else. It “doesn’t help at all on the problem of ‘I still have to load in my KV cache again’”, as [Charlie O’Neill puts it](https://www.youtube.com/watch?v=dyeea15BcH8&t=2759s). That is the next section.

**Say it:** FlashAttention is ordinary attention, done in tiles with three running totals, so the big table never leaves the workbench.

## The KV cache saves the old work

Our transformer writes one word at a time. To write “four” it reads `4 2 7 en`. To write “hundred” it reads `4 2 7 en four`, all of it, from the start. For 427 that adds up to 4 + 5 + 6 + 7 + 8 = 30 positions to work through, for five tokens.

Nearly all of that is work it has done before. A word can only look to its left, so nothing we write later can change what an earlier word worked out. This is where the rule from the transformer section pays off.

So keep it. And we don’t need to keep much. When a new word looks back, all it uses of an old word is its key and its value. Two small additions to `Attn` do it:

```python
    def forward(self, x, notes=None):
        B, T, d = x.shape
        q, k, v = split_heads(self.qkv(x))        # a question, label, contents
        if notes:                                 # new: put the old ones in front
            k = torch.cat([notes['k'], k], 2)
            v = torch.cat([notes['v'], v], 2)
        if notes is not None:                     # new: keep them for next time
            notes['k'], notes['v'] = k, v
        y, _ = attend(q, k, v, past(T, k.shape[2]))
        return self.o(y.transpose(1, 2).reshape(B, T, d))
```

Now each new word is one position of work instead of all of them: 4 + 1 + 1 + 1 + 1 = 8 ([](#fig-cache)).

<figure class="figure" id="fig-cache" data-draw="rnn/cache">
<figcaption>The positions our transformer works through to write 427 in English, without and with a cache. Amber is new work, violet is kept from before.</figcaption>
</figure>

We let it read 300 test numbers both ways. The words were the same every time, and the positions to work through fell from 70,000 to 5,000. With longer texts the gap grows. [](#fig-write) shows it on a bigger transformer.

<figure class="figure" id="fig-write" data-rnn="write">
<p class="chart-title">Time to write one more word, by how long the text already is</p>
<ul class="bars pairs">
<li><p>1,024 tokens, from the start</p><p class="value">10.2 ms</p><div class="track"><i class="lost" style="left:0;width:25.00%"></i></div></li>
<li><p>1,024 tokens, with a cache</p><p class="value">2.0 ms</p><div class="track"><i class="gradient" style="left:0;width:4.88%"></i></div></li>
<li><p>2,048 tokens, from the start</p><p class="value">20.5 ms</p><div class="track"><i class="lost" style="left:0;width:50.00%"></i></div></li>
<li><p>2,048 tokens, with a cache</p><p class="value">2.0 ms</p><div class="track"><i class="gradient" style="left:0;width:4.88%"></i></div></li>
<li><p>4,096 tokens, from the start</p><p class="value">41.0 ms</p><div class="track"><i class="lost" style="left:0;width:100.00%"></i></div></li>
<li><p>4,096 tokens, with a cache</p><p class="value">2.0 ms</p><div class="track"><i class="gradient" style="left:0;width:4.88%"></i></div></li>
</ul>
<figcaption>A transformer with 12 blocks and 1,024 numbers per token (untrained, since only the time matters here), on an A100. At 4,096 tokens its cache takes 201 MB.</figcaption>
</figure>

A few things follow from this, and they explain a lot about how AI services behave.

- **Reading and writing are different jobs.** Reading your prompt is called **prefill**. It handles all the tokens at once, so the chip is busy calculating. Writing is called **decode**. It handles one token at a time, so the chip is mostly fetching. The pause before the first word of an answer is prefill.
- **A shared beginning can be reused.** We put the digits first and the language last. So `4 2 7 en`, `4 2 7 de` and `4 2 7 fr` can all use the same notes for 4, 2 and 7. This is **prompt caching**, and it is why you put the parts that never change at the top of a prompt. Put today’s date there and nothing after it can be reused.
- **It is not a store of words.** What is kept are the keys and values of every layer of this one model. Another model can’t read them.
- **There is no Q in it.** A query is used once, by the word that asks. [“It’s the KV cache, it’s not the KVQ cache.”](https://www.youtube.com/watch?v=AiwCCvFW1uE&t=2075s)

**Say it:** the KV cache keeps the key and value of every past word, so a new word costs one step instead of starting again from the top.

## What the cache costs

An RNN’s note is as big after a million words as after one. The cache is not. [](#fig-state) shows how many numbers each of our models carries along.

<figure class="figure" id="fig-state" data-rnn="state">
<p class="chart-title">How many numbers a model carries along</p>
<div class="lines named"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100"/><path class="grid" d="M0 58.33H100"/><path class="grid" d="M0 16.67H100"/><path class="a" d="M0.00 100.00L100.00 4.00"/><path class="d" d="M0.00 100.00L100.00 74.67"/><path class="b" d="M0.00 97.93L100.00 97.93"/></svg><span class="y" style="top:100.00%">0</span><span class="y" style="top:58.33%">5,000</span><span class="y" style="top:16.67%">10,000</span><span class="x" style="left:0.00%">0</span><span class="x" style="left:25.00%">10</span><span class="x" style="left:50.00%">20</span><span class="x" style="left:75.00%">30</span><span class="x" style="left:100.00%">40</span><span class="end" style="top:4.00%">Transformer</span><span class="end" style="top:74.67%">with shared keys</span><span class="end" style="top:97.93%">LSTM</span></div>
<p class="under">tokens read so far</p>
<figcaption>Worked out from the shapes of our models. The transformer keeps 2 × 72 numbers per token in each of its 2 blocks, so 288 per token. The LSTM has two notes of 124, so 248 in all.</figcaption>
</figure>

After one single token, our transformer already holds more numbers than the LSTM ever will. For a real model you can work it out by hand. Every token leaves one key and one value, for each head, in each layer. [](#table-bill) does that sum for DeepSeek-V3, which has 61 layers, 128 heads of 128 numbers, and 2 bytes per number.

| What is kept for each token | The sum, in bytes | Per token | For a million tokens |
| --- | --- | --- | --- |
| Every head has its own keys and values | 61 × 2 × 128 × 128 × 2 | 3,904 KiB | 4.0 TB |
| Heads share them in 8 groups (**GQA**) | 61 × 2 × 8 × 128 × 2 | 244 KiB | 250 GB |
| All heads share one set (**MQA**) | 61 × 2 × 1 × 128 × 2 | 30.5 KiB | 31 GB |
| One short summary, 512 + 64 numbers (**MLA**) | 61 × 576 × 2 | 68.6 KiB | 70 GB |

*Table: Four ways to keep the past, worked out for the same model. DeepSeek-V3 uses the last one. {#table-bill}*

With plain attention, one chat of a million tokens would fill fifty GPUs with 80 GB each. So nobody does it like that.

- **Share.** The heads still ask their own questions, but look at the same labels and contents. In our small model, one shared set for all four heads gets 50% right, against 99.7% with four, and the cache is a quarter of the size.
- **Squeeze.** DeepSeek’s **multi-head latent attention** (MLA) keeps one short list per token. Every head makes its own keys and values from that list when it needs them. It is like storing the recipe and not the meal.
- **Read less.** The model keeps the cache but looks at only a part of it: the last few hundred words, or the few parts that score best. The first is a sliding window, the second is sparse attention.

The same sum catches wild claims. We once tested a post that said a 7 MB cache can hold 4 million tokens. For the model in it, [7 MB is exactly 256 tokens](/posts/2026/7mb-cache-4m-tokens.html).

**Say it:** the size of a cache is layers × 2 × key-value heads × head size × bytes, for every token. GQA, MQA and MLA each shrink one of those numbers.

## A small model guesses ahead

When a model writes, each word costs a trip: all the weights through the narrow door, for one word. [](#fig-fetch) says that the same trip could carry many words for nearly the same price. If only we knew the next words already.

We can guess them. Remember the window from the start, which couldn’t read a long number? It does know that “seven” often comes with “hundred”, and that a number doesn’t end after “twenty thousand and”. So let it write the next four words, quickly and badly. Then the transformer checks all four in one trip. It keeps them up to the first mistake, and puts its own word there.

```python
def guess_and_check(big, small, ids, k=4):
    while ids[-1] != ID['.']:
        guess = list(ids)
        for _ in range(k):                              # quick and rough
            guess.append(next_words(small, guess)[-1])
        best = next_words(big, guess)[len(ids)-1:]      # one trip checks all
        ok = 0
        while ok < k and guess[len(ids) + ok] == best[ok]: ok += 1
        ids = ids + best[:ok+1]                         # agreed, plus one more
    return ids
```

This is **speculative decoding**. Over 300 numbers, our transformer wrote 4,000 words in 3,000 trips with the window as its guesser. With the LSTM, which guesses better, it took 1,100. The words were the same as without a guesser every time, because the transformer has the last word on every one. [](#fig-guess) shows how it goes for one number.

<figure class="figure" id="fig-guess" data-draw="rnn/guess">
<figcaption>GUESS</figcaption>
</figure>

It works because most words are easy. When a model rolls dice to pick its words, a [slightly cleverer rule](https://arxiv.org/abs/2211.17192) for accepting guesses keeps the odds exactly the same.

**Say it:** a small model guesses a few words, the big one checks them all in one trip. Same words, fewer trips.

## Many experts, few at work

There is one more way to fetch less. So far every word uses every weight. Does it have to?

Most of a transformer’s weights are in the MLPs. So take the one MLP in a block, and put eight in its place. A small **router** looks at each token and picks one of them. This is a **mixture of experts**, or MoE ([](#fig-experts)).

<figure class="figure" id="fig-experts" data-draw="rnn/experts">
<figcaption>A block with eight experts. All eight have to be stored, but each token goes through only one.</figcaption>
</figure>

```python
class MoE(nn.Module):
    def __init__(self, d, n=8, wide=16):
        super().__init__(); self.n = n
        self.router = nn.Linear(d, n, bias=False)
        self.experts = nn.ModuleList(mlp(d, wide) for _ in range(n))
        self.register_buffer('handicap', torch.zeros(n))
    def forward(self, x):                         # x: tokens, d
        p = self.router(x).softmax(-1)
        who = (p + self.handicap).argmax(-1)      # one expert for each token
        out = torch.zeros_like(x)
        for j, expert in enumerate(self.experts):
            mine = who == j                       # the tokens that chose it
            out[mine] = p[mine, j, None] * expert(x[mine])
        if self.training:                         # hold busy experts back
            load = torch.bincount(who, minlength=self.n) / len(who)
            self.handicap += 0.01 * (1/self.n - load).sign()
        return out
```

To see why anyone would want this, the model needs more to know than its MLP can hold. So for this one test we used 29 languages, from Arabic to Welsh, with numbers of up to four digits.

<figure class="figure" id="fig-moe" data-rnn="moe">
<p class="chart-title">Numbers read completely right, in 29 languages</p>
<ul class="bars">
<li><p>One small MLP <span class="small">stores 1,600 weights, uses all</span></p><p class="value">91.4%</p><div class="track"><i class="" style="left:0;width:91.41%"></i></div></li>
<li><p>Eight experts <span class="small">stores 13,184, uses 1,984 for each token</span></p><p class="value">93.7%</p><div class="track"><i class="forecaster" style="left:0;width:93.69%"></i></div></li>
<li><p>One big MLP <span class="small">stores 12,464, uses all</span></p><p class="value">95.0%</p><div class="track"><i class="gradient" style="left:0;width:94.95%"></i></div></li>
</ul>
<figcaption>Two blocks, 48 numbers per token, 6,000 numbers that no model had seen. The counts are for the MLP part of one block.</figcaption>
</figure>

[](#fig-moe) has the result. The eight experts together are as big as the big MLP, and each token uses about as much as the small one. They close 64% of the gap between the two.

Now the line about the handicap. Leave it out and the router plays favourites. An expert that gets picked a little more gets trained a little more, so it gets better, so it gets picked more. In our run without the handicap, one expert ended up with 47% of all tokens in the second block, and the others hardly had anything to do ([](#fig-load)). The handicap is a small number for each expert that goes down when it is too busy and up when it is idle. [DeepSeek-V3](https://arxiv.org/abs/2412.19437) balances its experts this way.

<figure class="figure" id="fig-load" data-rnn="load">
<p class="chart-title">Share of tokens that each expert gets, in %</p>
<div class="strips" style="--n:8;--name:8.5rem">
<div class="head"><p>Expert</p><div class="cells"><i>busiest</i><i>2nd</i><i>3rd</i><i>4th</i><i>5th</i><i>6th</i><i>7th</i><i>idlest</i></div></div>
<div class="busy"><p>With a handicap</p><div class="cells" role="img" aria-label="With a handicap. busiest: 20%, 2nd: 18%, 3rd: 18%, 4th: 12%, 5th: 12%, 6th: 9%, 7th: 6%, idlest: 5%"><i style="--v:0.199">20</i><i style="--v:0.184">18</i><i style="--v:0.180">18</i><i style="--v:0.120">12</i><i style="--v:0.115">12</i><i style="--v:0.087">9</i><i style="--v:0.062">6</i><i style="--v:0.053">5</i></div></div>
<div class="busy"><p>Without</p><div class="cells" role="img" aria-label="Without. busiest: 47%, 2nd: 27%, 3rd: 8%, 4th: 7%, 5th: 6%, 6th: 4%, 7th: 1%, idlest: 0%"><i style="--v:0.474">47</i><i style="--v:0.272">27</i><i style="--v:0.081">8</i><i style="--v:0.068">7</i><i style="--v:0.055">6</i><i style="--v:0.036">4</i><i style="--v:0.013">1</i><i style="--v:0.000">0</i></div></div>
</div>
<figcaption>The second block, experts sorted by how busy they are. An even split would be 12.5% each.</figcaption>
</figure>

Don’t picture a history expert and a biology expert. Our experts didn’t each take a language. For the average language, the favourite expert got only 40% of the words. Studies of large models find the same: experts have [small, odd jobs](https://arxiv.org/abs/2604.02178), such as closing brackets or the endings of chemical names.

And don’t mix up the two sizes. DeepSeek-V3 has 671 billion weights and uses 37 billion for each token. The second number sets the speed. The first sets how much memory you need, because the next token may want any of the experts.

The idea is older than the transformer. It dates [from 1991](https://www.cs.toronto.edu/~hinton/absps/jjnh91.html), and the first giant version, with 137 billion weights, [sat between the layers of an LSTM](https://arxiv.org/abs/1701.06538).

**Say it:** a mixture of experts knows as much as a big model and works about as hard as a small one. You pay for the rest in memory.


## The RNN comes back

A cache grows for as long as the text does. Could we go back to a note of fixed size, and keep what makes attention good?

Here is attention without the softmax. It is only multiplication, so we may move the brackets:

```python
(q @ k.T) @ v        # a table of words x words, then the values
q @ (k.T @ v)        # a table of d x d, however long the text is
```

The first line is what we had. In the second, `k.T @ v` has the same size for ten words and for a million ([](#fig-brackets)). And we can build it one word at a time:

<figure class="figure" id="fig-brackets" data-draw="rnn/brackets">
<figcaption>The same three tables, multiplied in a different order. What has to be kept in between is amber.</figcaption>
</figure>

```python
def lin_note(q, k, v):
    M, out = torch.zeros(k.shape[1], v.shape[1]), []
    for q_t, k_t, v_t in zip(q, k, v):            # one token at a time
        M = M + torch.outer(k_t, v_t)             # write into the note
        out.append(q_t @ M)                       # read from it
    return torch.stack(out)
```

A loop, and a note that is handed from one word to the next. This is an RNN. It gives the same numbers as the table (`allclose` says `True`), and it is called **linear attention**, because the work grows in line with the text and not with its square. A [2020 paper](https://arxiv.org/abs/2006.16236) pointed this out, and gave it the title “Transformers are RNNs”.

With a fixed-size note, the old trouble is back too. This one can only add. Say the note has “hundreds: 4” in it, and then comes “hundreds: 7”. Ask for the hundreds and you get 11. Two repairs help, and you know one of them.

- **Rub out before you write.** First look up what the note says under this label now. Then write only the difference: 7 − 4 = 3. Ask again and you get 7. This is the **delta rule**.
- **Let old things fade.** Multiply the whole note by a number just under 1 at every step, and let the model choose that number. This is the LSTM’s keep gate.

Put both together and you have, in short, **Kimi Delta Attention** (KDA). This is one step of our small version:

```python
M = keep * M                              # the LSTM's gate: let it fade
old = k @ M                               # what does the note say now?
M = M + write * torch.outer(k, v - old)   # rub out and rewrite
answer = q @ M
```

The report on Kimi K3 [calls that first line a forget gate](https://github.com/MoonshotAI/Kimi-K3), in a model with 2.8 trillion weights. In our small reader, this layer in place of attention gets 50% right, against 99.7% for the real thing, and plain linear attention gets 50%.

So why does anyone still use attention? Because a note of fixed size still fills up. [](#table-full) shows a test with no training at all. We write pairs of random names and digits into a note that is 64 wide, and read them all back.

| Pairs written | Only adding: all | Delta rule: all | Delta rule: last 8 | Attention with a cache: all |
| --- | --- | --- | --- | --- |
| 16 | 70% | 50% | 100% | 100% |
| 32 | 70% | 50% | 100% | 100% |
| 64 | 70% | 50% | 100% | 100% |
| 128 | 70% | 50% | 100% | 100% |
| 256 | 70% | 50% | 100% | 100% |

*Table: How many pairs come back right from a note that is 64 wide. The average of 200 tries. {#table-full}*

The delta rule doesn’t make the note bigger. It changes who suffers when it is full: the newest entries are perfect and the old ones pay for it. A cache has none of this trouble, but a cache grows.

There is a second price. You can cut a cache at any word, because each word has its own entry. You can’t take one word back out of a note, just as you can’t take the egg back out of a cake. So to reuse the beginning of a prompt, these models have to save copies of the note along the way.

That is why most new models mix the two. Kimi K3 has 69 layers with a note and 24 with full attention.

**Say it:** take the softmax out of attention and it becomes an RNN again, with a table for a note. The delta rule and the gate keep the note tidy. A few layers of real attention look up what it lost.

## Going round again

An RNN uses the same weights again for the next word. A **looped transformer** uses the same layers again for the same word. It is an RNN too, only it runs up through the layers and not along the text ([](#fig-map)).

We trained a transformer with a single block and let the text go through it once, twice or four times. The weights are the same number each time.

<figure class="figure" id="fig-loops" data-rnn="loops">
<p class="chart-title">One block, used once, twice or four times</p>
<ul class="bars">
<li><p>Once</p><p class="value">50.0%</p><div class="track"><i class="" style="left:0;width:50.00%"></i></div></li>
<li><p>Twice</p><p class="value">50.0%</p><div class="track"><i class="forecaster" style="left:0;width:50.00%"></i></div></li>
<li><p>Four times</p><p class="value">50.0%</p><div class="track"><i class="forecaster" style="left:0;width:50.00%"></i></div></li>
<li><p>Two different blocks <span class="small">twice the weights</span></p><p class="value">99.7%</p><div class="track"><i class="gradient" style="left:0;width:99.74%"></i></div></li>
</ul>
<figcaption>Numbers read completely right. The first three models have exactly the same number of weights.</figcaption>
</figure>

The second round takes it from 50% to 50%, without a single extra weight. GLM-5.4, released in December, sends the text through 28 of its 78 layers twice. We [took that loop apart](/posts/2026/glm-5-4-loop.html) in another post.

Loops save weights, not time. The chip still has to fetch the block once for every round.

**Say it:** an RNN over the words saves memory. An RNN over the layers saves weights.

## Now read a real one

This is part of the [settings file of Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json), one of the largest open models of 2026. You have built every line of it.

| In the file | What it says |
| --- | --- |
| `num_hidden_layers: 93` | 93 blocks: look back, think, add |
| `kda_layers: 1, 2, 3, 5, 6, 7, …` | 69 of them carry a note of fixed size, with an eraser and a forget gate |
| `full_attn_layers: 4, 8, 12, …` | 24 of them use real attention: every fourth, and the very last |
| `kv_lora_rank: 512`, `qk_rope_head_dim: 64` | Those 24 keep 576 numbers per token as their cache (MLA) |
| `num_experts: 896`, `num_experts_per_token: 16` | Each token goes to 16 of 896 experts |
| `num_shared_experts: 2` | Two more experts work on every token |

*Table: Six settings of Kimi K3, translated. {#table-kimi}*

How big is its cache? Only the 24 full layers have one that grows: 24 × 576 numbers × 2 bytes = 27,648 bytes, or **27 KiB per token**. That is [the published figure](https://sebastianraschka.com/llm-architecture-gallery/). DeepSeek-V3, which has a quarter of the weights, needs 68.6 KiB.

And here is the sentence from the start again.

| The sentence | In plain words |
| --- | --- |
| KDA gated-delta state | A note of fixed size. Let it fade a little, rub out the old entry, write the new one |
| MLA absorbed-latent attention | Attention that reads straight from the short list each token left behind, without unpacking it first |
| with online softmax | The three running totals of FlashAttention, so there is no big table |
| MoE router + top-8 experts | Pick 8 small networks for this token and run only those |
| RMSNorms | Rescale the numbers so they don’t grow from layer to layer |
| even the KV cache append | Add this token’s entry to the cache, ready for the next word |

*Table: One program for one GPU, writing one word with a model of the Kimi family. {#table-exam}*

The point of putting all of that into a single program is that the numbers don’t have to leave the workbench in between. You know why that is worth the trouble.

The last thing to notice is how little was thrown away. Every early idea in this post is at work in a model from this year.

| The old idea | Where it is in 2026 |
| --- | --- |
| A window of the last few words | Many layers in [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) also look at only the last 128 tokens |
| The RNN’s note | 69 of 93 layers in Kimi K3, 30 of 40 in [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| The LSTM’s forget gate | Inside those same layers |
| A reader and a writer | DeepSeek-V4.1-Flash: 20 layers read, 20 layers write |
| Using the same weights again | GLM-5.4 runs 28 of its layers twice |

*Table: Nothing was wasted. {#table-back}*

What failed was never the idea by itself. Each one failed alone and came back with a partner.

## Explain it to someone

If you can answer these out loud, you have it. Try each one before you open it.

<details class="qa"><summary>Why do RNNs forget?</summary><p>They have one note of fixed size, and they rewrite all of it at every word. Each time it goes through the same matrix and gets squashed, so old things fade. During training the blame for a mistake fades in the same way on its way back.</p></details>
<details class="qa"><summary>What did the LSTM change?</summary><p>It added a second note that is edited and not rewritten. If the keep gate is open and the add gate is shut, the note passes through a step unchanged. So both the memory and the blame can travel far.</p></details>
<details class="qa"><summary>When would you use a BiLSTM, and when can’t you?</summary><p>When the whole text is there and you want to understand it. You can’t when you are writing, because the second reader would have to start from words that don’t exist yet.</p></details>
<details class="qa"><summary>An LSTM could remember. Why was attention needed?</summary><p>Because the note is finished before the question is known. An LSTM of fixed size has to guess what will matter. Attention keeps every note and decides when it is asked.</p></details>
<details class="qa"><summary>What are the query, the key and the value?</summary><p>The key is a label on each past word, the value is what that word has to offer, and the query is what the current word is looking for. Compare the query with every key, turn the scores into shares, and take that share of each value.</p></details>
<details class="qa"><summary>Does FlashAttention make attention approximate, or linear?</summary><p>Neither. It gives the same answer with slightly more arithmetic. It works in tiles and keeps three running totals, so the big table is never stored. Memory stops growing with the square of the length. Time doesn’t.</p></details>
<details class="qa"><summary>What exactly is in a KV cache, and why is it safe to reuse?</summary><p>The key and the value of every past token, in every layer. It is safe because a token only looks to its left, so later words can’t change it. The query isn’t kept, because nobody needs it again.</p></details>
<details class="qa"><summary>Why should the parts of a prompt that never change come first?</summary><p>A cache can be reused up to the first token that differs. Everything after that token looked back at it, so it has to be worked out again.</p></details>
<details class="qa"><summary>A model has 2 trillion weights but writes quickly. How?</summary><p>It is a mixture of experts. Each token goes through only a few of the small networks, so only their weights have to be fetched. All of them still have to be in memory.</p></details>
<details class="qa"><summary>In what sense is linear attention an RNN?</summary><p>Without the softmax you can multiply keys and values first and add them up in one table of fixed size. That table is carried from word to word and updated at each one. That is a hidden state.</p></details>

## What this small test can’t say

- **It is one task.** Reading numbers aloud is about looking things up. Tasks that need more reasoning may rank these models differently, and with 150,000 weights the gaps say little about models a million times larger.
- **We trained every model with the same recipe.** We didn’t tune each one.  With more training, the LSTM and even the RNN would do better.
- **Our versions are for reading, not for speed.** The real FlashAttention, KDA and MoE code does the same sums with far more care.
- **The numbers for large models are not ours.** They come from the papers and settings files we link to.

## Run it yourself

[The notebook](/notebooks/rnn-to-moe.ipynb) has all the code and every number we measured.  You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/rnn-to-moe.ipynb). To learn the most from it, change something and guess what will happen first. Add a language that says the ones before the tens, such as Danish (`da`), and see whether its lines cross. Take the positions out of the transformer. Give the LSTM twice the note.

If you want to go further, these are the best explanations we found among about 400 talks and 180 posts:

- [Andrej Karpathy on where attention came from](https://x.com/karpathy/status/1864023344435380613), with Bahdanau’s own account.
- [Stanford’s CME 295, lecture 5](https://www.youtube.com/watch?v=25KIyaeI_Fg&t=567s), which builds FlashAttention step by step. The students ask the right questions.
- [Charlie O’Neill on how language models work](https://www.youtube.com/watch?v=dyeea15BcH8&t=907s), and on what it costs to remember everything.
- [Horace He, Making deep learning go brrrr](https://horace.io/brrr_intro.html), on fetching and computing.
- [Reiner Pope at the blackboard](https://www.youtube.com/watch?v=xmkSf5IS-zw&t=1333s), on why serving a model is like running a train timetable.
- [Zhilin Yang on Kimi’s design](https://www.youtube.com/watch?v=CwePo4847ho&t=1936s), including the LSTM turned by 90 degrees.
- [Jeremy Howard on LSTMs, ULMFiT and what is coming back](https://www.youtube.com/watch?v=dHBEQ-Ryo24&t=330s).

Lilian Weng’s [test for having understood something](https://www.youtube.com/watch?v=un-SX0Egcb8&t=1805s) is being able to explain it to another person, with a reason for every step. It is a good test for this post too.
