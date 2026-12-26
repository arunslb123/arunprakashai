---
title: "RNNs, transformers, MoE and loops"
description: "RNN, LSTM, attention, transformers, KV cache, MoE and looped transformers, each built in a few lines of PyTorch, nearly all on one tiny dataset."
date: 2026-12-26T12:00:00Z
topic: models
cover:
  idea: "What do you keep of the past?"
  motif: lookback
  ground: light
tags: ["RNN", "LSTM", "BiLSTM", "attention", "transformer", "FlashAttention", "KV cache", "speculative decoding", "mixture of experts", "linear attention", "looped transformer", "Kimi K3", "PyTorch"]
---

**Every idea between the RNN and a 2026 frontier model repairs one of two things: what a model can remember, or what it costs to run.** We build nearly all of them on one tiny dataset, numbers read aloud, in a few lines of PyTorch each. Most of them fail first, where you can see it, and the next one fixes that.

- **Remembering.** Five models learned to read numbers aloud. Each has about 150,000 **weights**, the numbers inside it that training adjusts. We asked 9,000 questions about numbers they had never seen. The RNN got 10% completely right, the LSTM 59%, the LSTM with attention 98% and the transformer 99.6%. Attention isn’t the only way up from 59%. Without it, an LSTM built into the rest of the transformer gets 95%, and the plain one gets 97% with four times the training.
- **Cost.** On one GPU, plain attention over 16,384 tokens needed 8.6 GB of working memory and FlashAttention needed 17 MB, for the same answer. With a KV cache, our transformer wrote the same words with 10 times less reading.
- **The old ideas came back.** The RNN’s note, the LSTM’s gate and the fixed window are all inside models that came out in 2026. So is the RNN’s other habit, using the same weights again and again. A transformer that does this is called a looped transformer.

[](#fig-try) runs all five in your browser. Write 97 in French, then a long number. Then swap the transformer for the RNN and watch it lose all but the start of the number.

<figure class="figure" id="fig-try" data-rnn-demo>
<p class="small">The model reads</p>
<ol class="tape"><li>4</li><li>2</li><li>7</li><li class="tag">en</li></ol>
<p class="look">This is one example. Trying your own number needs scripts.</p>
<div class="sheet"><p class="small">It writes</p><p class="words"><span class="word">four</span> <span class="word">hundred</span> <span class="word">twenty</span> <span class="word">seven</span> <span class="word">.</span></p></div>
<figcaption>Five models trained with the code in this post, running on your device. A coral word isn’t the right one for its place. The two models with attention also show which digits they looked at for a word.</figcaption>
</figure>

<h2 class="bare">If you have two minutes</h2>

[](#table-short) has the whole story. Its first four rows are about remembering. The rest are about cost, in time and in GPU memory.

| Idea | What was wrong before it | What it does about it |
| --- | --- | --- |
| **RNN** | A window of a few words can’t see far enough | Carries a note from word to word, and rewrites it each time |
| **LSTM** | Rewriting wears the note out | Edits the note instead. Gates decide what to keep, add and show |
| **BiLSTM** | A reader can’t know what comes later | Adds a second reader that starts from the other end |
| **Attention** | One note has to hold everything, before anyone asks a question | Keeps every note and looks up the one it needs |
| **Transformer** | Notes have to be written one after another | Drops the note-taking. All words look back at once, then each goes through a small network, layer after layer |
| **FlashAttention** | The table of who looks at whom is too big for fast memory | Works in small tiles and never stores the table |
| **KV cache** | Each new word redoes all the work of the old ones | Saves two short lists of numbers per word in each layer, and reuses them |
| **Speculative decoding** | One word per trip through all the weights | A small model guesses ahead, the big one checks several words in one trip |
| **Mixture of experts** | Every word pays for every weight | Many small networks, and a router that picks a few for each word |
| **Linear attention, KDA** | The cache never stops growing | Goes back to a note of fixed size, with better editing |
| **Looped transformer** | More steps of thought need more layers, and more weights to store | Sends the text through the same layers again |

*Table: Eleven ideas, and what each one repairs. {#table-short}*

Every section that explains an idea ends with one line you can say out loud. If you know a part, read that line and move on.

By the end you’ll be able to read this. It is [a post on X from July](https://x.com/elliotarledge/status/2072814573753975266) that lists what one program on a GPU does to write one word with a model from the Kimi family:

> KDA gated-delta state, MLA absorbed-latent attention with online softmax, MoE router + top-8 experts, RMSNorms, even the KV cache append

## Numbers, read aloud

Nearly all of it runs on one task. The model gets the digits of a number one at a time, then a language, and has to write the number in words.

```text
4 2 7 en  four hundred twenty seven .
4 2 7 de  vier hundert sieben und zwanzig .
4 2 7 fr  quatre cent vingt sept .
```

We took the idea from fast.ai, whose [chapter on language models](https://github.com/fastai/fastbook/blob/master/12_nlp_dive.ipynb) teaches RNNs with a file of written-out numbers. We added the digits and two more languages, so it becomes a small translation problem. [](#fig-tape) shows what makes it a good one.

<figure class="figure" id="fig-tape" data-draw="rnn/tape">
<figcaption>Which digit each word comes from. German says the 7 before the 20, so its lines cross. The dot marks the end.</figcaption>
</figure>

To write “seven”, a model has to remember a digit it read several steps ago. To write German, it has to fetch the digits out of order. French is odder still: 97 is *quatre vingt dix sept*, or four twenty ten seven. The whole vocabulary is only 112 tokens, so everything trains in minutes. (A **token** is one item on the tape: here a digit, a language or a word.)

There are 300,000 examples to learn from, with numbers of 1 to 12 digits. One number in ten was set aside, so the test uses only numbers the models have never seen. An answer counts as right only if every word of it is right.

Every model below has the same shape. Turn each token into a list of `d` numbers, let a *body* mix in what came before, and turn the result into a score for each possible next token. To write, the model puts the best one on the tape and reads on. In training the right words are already there, and it learns to guess each one from what comes before it.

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

The data and the training loop stay the same unless we say so. From here on we only swap the body.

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
        x = x.unfold(1, self.k, 1)           # the last k tokens at each step
        return self.net(x.flatten(2))        # side by side, into a network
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

The `for` loop is the whole idea. The same weights are used at every step, and `h` is all that passes from one step to the next. This is a **recurrent neural network**, or RNN, and `h` is called its **hidden state**. (`tanh` squashes every number to between −1 and 1, so that the note can’t blow up.) [](#fig-note) shows it at work. From here on we use PyTorch’s `nn.RNN`, which gives the same numbers and is faster.

<figure class="figure" id="fig-note" data-draw="rnn/note">
<figcaption>An RNN reading 427. The note stays the same size, and each token writes over all of it.</figcaption>
</figure>

It gets 94% of the two-digit numbers right, 51% of the four-digit ones and 0% of the eight-digit ones. So where do the digits go?

We gave the trained network twelve random digits and stopped it. Then we fitted one small linear layer that has to guess each digit from the note alone. [](#fig-left) shows how often it was right.

<figure class="figure" id="fig-left" data-rnn="left">
<p class="chart-title">Digits we could read back from the note, in %</p>
<div class="strips" style="--n:12;--name:9.5rem">
<div class="head"><p>Digit</p><div class="cells"><i>1st</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>last</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 1st: 92%, 2: 59%, 3: 32%, 4: 23%, 5: 18%, 6: 16%, 7: 15%, 8: 14%, 9: 16%, 10: 27%, 11: 82%, last: 100%"><i style="--v:0.918">92</i><i style="--v:0.590">59</i><i style="--v:0.322">32</i><i style="--v:0.226">23</i><i style="--v:0.176">18</i><i style="--v:0.155">16</i><i style="--v:0.148">15</i><i style="--v:0.144">14</i><i style="--v:0.155">16</i><i style="--v:0.271">27</i><i style="--v:0.819">82</i><i style="--v:1.000">100</i></div></div>
<div><p>LSTM</p><div class="cells" role="img" aria-label="LSTM. 1st: 100%, 2: 93%, 3: 84%, 4: 70%, 5: 69%, 6: 66%, 7: 64%, 8: 62%, 9: 72%, 10: 89%, 11: 100%, last: 100%"><i style="--v:1.000">100</i><i style="--v:0.933">93</i><i style="--v:0.845">84</i><i style="--v:0.702">70</i><i style="--v:0.686">69</i><i style="--v:0.661">66</i><i style="--v:0.641">64</i><i style="--v:0.621">62</i><i style="--v:0.715">72</i><i style="--v:0.894">89</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>Read back right after the last digit, for 4,000 random numbers of 12 digits. A blind guess gets about 10%. For the LSTM we read both of its notes.</figcaption>
</figure>

The last two digits are there. So is the first. The model needs it for its very first word, so it learned to hold on to it. The ones in between have worn away, and most are close to a blind guess. Look at the line that updates `h`. At every step, the whole note goes through the same matrix and gets squashed, with the new token on top. What the model hasn’t learned to protect wears away. Say each step keeps 90% of what a digit left behind. After 30 steps, 4% is there.

```python
0.9 ** 30      # 0.042
1.1 ** 30      # 17.4, if it grows
```

Training has the same trouble in reverse. To learn that the first digit mattered for the last word, the blame for a wrong word has to travel back through every step in between, and it shrinks at each one. This is the **vanishing gradient**. (If it grows instead, it explodes. That one is easy to fix. You cap it, as our training loop does.)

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

`new` is what this token would like to write. The other three are **gates**. `sigmoid` turns any number into one between 0 and 1, so a gate works like a tap: `keep` for the old contents, `add` for the new, and `show` for the part that the output and the next step get to see. We don’t set the gates. The network learns, for every number in the note, when to open them and when to shut them. [](#fig-gates) shows one step.

<figure class="figure" id="fig-gates" data-draw="rnn/gates">
<figcaption>One step of an LSTM. The long note goes straight through on top. All that happens to it is one multiplication by the keep gate and one addition: the new, times the add gate.</figcaption>
</figure>

With `keep` at 1 and `add` at 0, `c` comes out exactly as it went in, after one step or after a thousand. There is no matrix and no squashing on that road. With `keep` at 0.99, 30 steps still leave 74%, where the RNN’s 0.9 left 4%. The blame for a mistake goes back along the same road, so it lasts just as long. That is why an LSTM can learn from something that happened long ago.

That is an **LSTM**, short for long short-term memory. The [1997 original](https://deeplearning.cs.cmu.edu/S20/document/readings/LSTM.pdf) could add and show but not forget. The keep gate came [three years later](https://sonar.ch/global/documents/133388), and its usual name is the **forget gate**. It turns up again near the end of this post, in a model with 2.8 trillion weights. (You may also meet the [GRU](https://arxiv.org/abs/1406.1078), a lighter version with one note and two gates.)

After the same short training, the LSTM gets 59% of all numbers right, against 10% for the RNN. [](#fig-left) shows why: far more of the digits in the middle are still in its note.

LSTMs were the best language models for years. Today’s recipe for chatbots, where a model first reads lots of text and is tuned for a task later, was worked out on them, by [Andrew Dai and Quoc Le](https://arxiv.org/abs/1511.01432) in 2015 and by [Jeremy Howard and Sebastian Ruder](https://arxiv.org/abs/1801.06146) in 2018.

**Say it:** an LSTM is an RNN with a second note that is edited, never rewritten. Gates decide what to keep, what to add and what to show.

## Reading from both ends

Is the 4 in 427 “forty” or “four hundred”? When you have only heard the 4, you can’t know. It depends on how many digits are still to come.

We gave this puzzle to two small LSTMs. For each digit, they say whether it is read as hundreds, tens or ones. (In 427,000 the 4 still counts as hundreds.) One reads from left to right. The other is really two LSTMs, one from each end, and their notes are put side by side. That pair is a **bidirectional LSTM**, or BiLSTM.

```python
nn.LSTM(d, d, batch_first=True)                       # 38.5% right
nn.LSTM(d, d, batch_first=True, bidirectional=True)   # 100% right
```

The second gets 100% right, the first only 38.5%. That isn’t bad luck. With numbers of 1 to 12 digits, nobody can do better without knowing how long the number is. No training can fix it, because the answer isn’t on the tape yet. The second reader has it from the start, as [](#fig-both) shows.

<figure class="figure" id="fig-both" data-draw="rnn/both">
<figcaption>What each reader knows when it gets to the 4. Only the one that comes from the right has seen how many digits follow.</figcaption>
</figure>

So why isn’t every model bidirectional? Because a model that writes can’t read what it hasn’t written yet. Translation can use both kinds: a BiLSTM to read the whole sentence, then an ordinary LSTM to write the translation. The reader is called the **encoder** and the writer the **decoder**. At first, all that passed between the two was [one note](https://arxiv.org/abs/1409.3215).

**Say it:** a BiLSTM is two readers starting from opposite ends. Use it when the whole text is already there.

## Attention keeps every note

One note is the next thing to break. Charlie O’Neill of Baseten [explains it with Harry Potter](https://www.youtube.com/watch?v=dyeea15BcH8&t=907s). For “the cat sat on the …”, a note of fixed size is plenty. Now read the first six Harry Potter books and continue with the seventh, from a note of the same size.

Size is only half of it. The note is also finished before the writer knows what it will need. To see how much that matters, we read out a list of names, each with a one-digit number, and then asked for one of them: `K 4 B 9 T 2 … ? B`. We trained the same LSTM on this in two ways. Once the question came first, once it came last. [](#fig-book) shows how often it was right.

<figure class="figure" id="fig-book" data-rnn="book">
<p class="chart-title">Right answers, in %, by how many names are on the list</p>
<div class="strips" style="--n:7;--name:11rem">
<div class="head"><p>Names</p><div class="cells"><i>1</i><i>2</i><i>4</i><i>8</i><i>12</i><i>16</i><i>24</i></div></div>
<div><p>LSTM, question first</p><div class="cells" role="img" aria-label="LSTM, question first. 1: 100%, 2: 100%, 4: 100%, 8: 100%, 12: 100%, 16: 100%, 24: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
<div><p>LSTM, question last</p><div class="cells" role="img" aria-label="LSTM, question last. 1: 100%, 2: 56%, 4: 39%, 8: 30%, 12: 25%, 16: 24%, 24: 21%"><i style="--v:1.000">100</i><i style="--v:0.559">56</i><i style="--v:0.388">39</i><i style="--v:0.298">30</i><i style="--v:0.255">25</i><i style="--v:0.237">24</i><i style="--v:0.205">21</i></div></div>
<div><p>LSTM + attention, question last</p><div class="cells" role="img" aria-label="LSTM + attention, question last. 1: 100%, 2: 100%, 4: 100%, 8: 100%, 12: 100%, 16: 100%, 24: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>In the first two rows, only the place of the question changes. The last row adds one layer of the attention we are about to build, with no more weights. A blind guess gets 10%. The average of three runs.</figcaption>
</figure>

When the question comes first, the LSTM is right every time, even with 24 names. It only has to listen for one of them. When the question comes last, it has to remember the whole list, just in case, because it doesn’t know in time what matters. In the same training it never learned to do that. With 24 names it is right 21% of the time, no better than always naming the commonest digit on the list. (A few names do fit in its note: with four times the training, on lists of up to four, it gets 96% with four.)

In real text the question nearly always comes last. You find out which word matters when you need it.

In 2014 Dzmitry Bahdanau, then an intern, had a translation model that squeezed each sentence into one note. When people translate, their eyes go back and forth between the two texts. [So Bahdanau let the model look back too](https://x.com/karpathy/status/1864023344435380613).

That is **attention**: keep the note from every step, and look up the one you need. The list of names shows how. The names are the labels you search by, the **keys**. The digits are what you came for, the **values**. And `? B` is what you want right now, the **query**.

427 works the same way. The note made at the 7 gets a label, something like “third digit”, and contents, “7”. After “twenty” the model asks for the third digit, and that note answers. Nobody writes these labels by hand. They are lists of numbers, and the model learns to make them with three small layers: `q, k, v = Q(h), K(h), V(h)`.

To compare a question with a label, multiply the two lists number by number and add up. A good match gives a high score. Turn the scores into shares that add up to 1, and take that much of each value.

```python
def attend(q, k, v, may_look):
    score = q @ k.transpose(-2, -1)             # question times label
    score = score / q.shape[-1]**0.5            # keep the scores moderate
    score = score.masked_fill(~may_look, -math.inf)       # no looking ahead
    w = score.softmax(-1)                       # shares that add up to 1
    return w @ v, w                             # a weighted average
```

`softmax` raises *e* to each score and divides by the total, so a small lead in score becomes a big share. Long lists add up to big scores. One word would then take nearly everything, and almost no blame would get back through the softmax. Dividing by the square root of the length prevents that. `may_look`, the **causal mask**, hides the words that come later. Without it, a word could copy the answer during training. [](#fig-look) shows one lookup.

<figure class="figure" id="fig-look" data-draw="rnn/look">
<figcaption>One lookup, for the last word of 427. The labels and shares are made up for the drawing. The real shares are in the next figure.</figcaption>
</figure>

Here is the same step by hand, with 1, 2 and 6 as the scores of the three digits:

```python
digits = torch.tensor([4., 2., 7.])
w = torch.tensor([1., 2., 6.]).softmax(0)   # 0.007, 0.018, 0.976
w @ digits                                  # 6.89, nearly the 7
```

The third digit had the best score, so it got 98% of the share, and the answer is 6.89. With three equal scores you would get 4.33, the plain average. Attention can fetch one thing or blend several, and which one it does depends only on the scores.

Now give this to our LSTM. After each step, its note asks a question, looks back at all the notes so far and adds what it finds. It gets 98% right instead of 59%. (We made its note smaller, so that it has no more weights than before.) German gains the most. The plain LSTM read 77% of the English numbers right but only 32% of the German ones, where it has to skip a digit and say the next one first. With attention, German gets to 97%.

The shares also let us watch it work. [](#fig-looks) shows them for 427. English and French go through the digits from left to right. German jumps to the 7, then back to the 2. Nobody told the model about German word order.

<figure class="figure" id="fig-looks" data-rnn="looks">
<p class="chart-title">Where the LSTM looks before it writes each word of 427, in %</p>
<div class="looks">
<div><p class="chart-title">English</p><div class="grid" role="img" aria-label="English: four looks at 4, 2, 7 with 44, 4, 0%; hundred looks at 4, 2, 7 with 2, 0, 0%; twenty looks at 4, 2, 7 with 3, 55, 18%; seven looks at 4, 2, 7 with 0, 12, 57%"><b></b><span>4</span><span>2</span><span>7</span><b>four</b><i style="--v:0.44">44</i><i style="--v:0.04">4</i><i style="--v:0.00">0</i><b>hundred</b><i style="--v:0.02">2</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><b>twenty</b><i style="--v:0.03">3</i><i style="--v:0.55">55</i><i style="--v:0.18">18</i><b>seven</b><i style="--v:0.00">0</i><i style="--v:0.12">12</i><i style="--v:0.57">57</i></div></div>
<div><p class="chart-title">German</p><div class="grid" role="img" aria-label="German: vier looks at 4, 2, 7 with 85, 15, 0%; hundert looks at 4, 2, 7 with 0, 0, 0%; sieben looks at 4, 2, 7 with 0, 14, 79%; und looks at 4, 2, 7 with 0, 0, 0%; zwanzig looks at 4, 2, 7 with 6, 36, 24%"><b></b><span>4</span><span>2</span><span>7</span><b>vier</b><i style="--v:0.85">85</i><i style="--v:0.15">15</i><i style="--v:0.00">0</i><b>hundert</b><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><b>sieben</b><i style="--v:0.00">0</i><i style="--v:0.14">14</i><i style="--v:0.79">79</i><b>und</b><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><b>zwanzig</b><i style="--v:0.06">6</i><i style="--v:0.36">36</i><i style="--v:0.24">24</i></div></div>
<div><p class="chart-title">French</p><div class="grid" role="img" aria-label="French: quatre looks at 4, 2, 7 with 80, 1, 0%; cent looks at 4, 2, 7 with 21, 1, 0%; vingt looks at 4, 2, 7 with 3, 59, 10%; sept looks at 4, 2, 7 with 0, 10, 48%"><b></b><span>4</span><span>2</span><span>7</span><b>quatre</b><i style="--v:0.80">80</i><i style="--v:0.01">1</i><i style="--v:0.00">0</i><b>cent</b><i style="--v:0.21">21</i><i style="--v:0.01">1</i><i style="--v:0.00">0</i><b>vingt</b><i style="--v:0.03">3</i><i style="--v:0.59">59</i><i style="--v:0.10">10</i><b>sept</b><i style="--v:0.00">0</i><i style="--v:0.10">10</i><i style="--v:0.48">48</i></div></div>
</div>
<figcaption>One row for each word it writes, one column for each digit. What is missing to 100% goes to the language tag and the words it has already written.</figcaption>
</figure>

**Say it:** an RNN has to decide what to remember before it knows the question. Attention keeps everything and decides when it is asked.


## The transformer drops the note-taker

By now every word looks back at every note. So what is the note-taker still for? In 2017 a team at Google took it out and kept only the attention. They called the paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762), and the model the **transformer**.

What you gain is time. An LSTM can’t start on the tenth word before it has finished the ninth. In training the whole text is already there, so attention can work on all of its words at once, and that is what a GPU is good at. (Our own texts are too short to show it: the same number of training steps took our LSTM 10 seconds and our transformer 22. And when it writes, a transformer still goes one word at a time.)

Taking the LSTM out leaves three gaps to fill.

- **Order.** Attention is an average, and an average doesn’t care what comes first. Without the LSTM, one layer of attention gives exactly the same answer for 427 and 247. So we add a list of numbers to each token that says where it stands. (Newer models use **RoPE**. It turns the keys and queries by an angle that depends on the place.)
- **Thinking.** An average can only mix what is already there. So after looking back, each token goes alone through the same small network, the **MLP** (multilayer perceptron).
- **Depth.** One round of looking and thinking is not much, so we stack them. Each block, or **layer**, *adds* its result to what came in and never overwrites it.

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

With no notes to look at, every token now makes its question, label and contents from its own list of numbers. The text looks things up in itself, which is called **self-attention**. `Attn` does it with `attend`, four times side by side, on a quarter of the numbers each. These are the **heads**. They let a word ask four questions at once.

`x = x + …` is the LSTM’s long note with the keep gate fixed at 1. So the blame has a straight road back, and a tall stack can still learn. The LSTM’s lane runs along the words, and this one runs up through the layers. It is called a **residual connection**. Zhilin Yang, founder of the company behind Kimi, credits Ilya Sutskever with [the shortest way to say it](https://www.youtube.com/watch?v=CwePo4847ho&t=1936s): an LSTM, rotated by 90 degrees. [](#fig-map) shows both lanes.

<figure class="figure" id="fig-map" data-draw="rnn/map">
<figcaption>One map for the whole post. Words go from left to right, layers from bottom to top. Each idea is a way for something to travel on this grid. The KV cache and the loop come later.</figcaption>
</figure>

Here is the whole model in one piece, with the parts of `LM` built in. In front, each token looks up two lists of numbers, one for the word and one for its place. Then come two of these blocks. At the end, one layer turns the result into scores:

```python
class Transformer(nn.Module):
    def __init__(self, words, d=72, layers=2, longest=64):
        super().__init__()
        self.word = nn.Embedding(words, d)             # which word it is
        self.place = nn.Embedding(longest, d)          # where it stands
        self.blocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, words)
    def forward(self, tokens):
        x = self.word(tokens) + self.place.weight[:tokens.shape[1]]
        for block in self.blocks: x = block(x)         # look, think, add
        return self.out(self.norm(x))                  # a score for each word
```

GPT-3 was nearly this, with [bigger numbers](https://arxiv.org/abs/2005.14165): 96 blocks of 96 heads, and lists of 12,288 numbers where ours have 72. (To save work, some of its layers looked at only a part of the earlier words.)

Why more than one block? Because one look can prepare the next. A model with a single block gets 81% of the numbers right, and with two it’s 99.6%. In the bigger one, the first block mostly prepares. From its result alone we could read more than half of the next words, but fewer than one whole number in a hundred.

One rule stays: a word may only look to its left. It looks like a restriction. Three sections from now it saves us most of the work.

[](#fig-race) puts all five models side by side, and a sixth that we come to below. Read the first five row by row and you see each repair push the wall further out.

<figure class="figure" id="fig-race" data-rnn="race">
<p class="chart-title">Numbers read completely right, in %, by how many digits they have</p>
<div class="strips" style="--n:11;--name:11rem">
<div class="head"><p>Digits</p><div class="cells"><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>12</i></div></div>
<div><p>Window of 4 tokens</p><div class="cells" role="img" aria-label="Window of 4 tokens. 2: 28%, 3: 2%, 4: 0%, 5: 0%, 6: 0%, 7: 0%, 8: 0%, 9: 0%, 10: 0%, 11: 0%, 12: 0%"><i style="--v:0.283">28</i><i style="--v:0.018">2</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 2: 94%, 3: 77%, 4: 51%, 5: 15%, 6: 4%, 7: 0%, 8: 0%, 9: 0%, 10: 0%, 11: 0%, 12: 0%"><i style="--v:0.939">94</i><i style="--v:0.772">77</i><i style="--v:0.505">51</i><i style="--v:0.153">15</i><i style="--v:0.038">4</i><i style="--v:0.003">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i></div></div>
<div><p>LSTM</p><div class="cells" role="img" aria-label="LSTM. 2: 85%, 3: 98%, 4: 95%, 5: 72%, 6: 82%, 7: 73%, 8: 53%, 9: 55%, 10: 41%, 11: 29%, 12: 17%"><i style="--v:0.848">85</i><i style="--v:0.981">98</i><i style="--v:0.951">95</i><i style="--v:0.720">72</i><i style="--v:0.821">82</i><i style="--v:0.730">73</i><i style="--v:0.530">53</i><i style="--v:0.551">55</i><i style="--v:0.414">41</i><i style="--v:0.291">29</i><i style="--v:0.171">17</i></div></div>
<div><p>LSTM + attention</p><div class="cells" role="img" aria-label="LSTM + attention. 2: 100%, 3: 100%, 4: 99%, 5: 99%, 6: 99%, 7: 99%, 8: 98%, 9: 97%, 10: 97%, 11: 96%, 12: 96%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">99</i><i style="--v:0.990">99</i><i style="--v:0.996">99</i><i style="--v:0.991">99</i><i style="--v:0.979">98</i><i style="--v:0.974">97</i><i style="--v:0.970">97</i><i style="--v:0.963">96</i><i style="--v:0.961">96</i></div></div>
<div><p>Transformer</p><div class="cells" role="img" aria-label="Transformer. 2: 100%, 3: 99%, 4: 100%, 5: 99%, 6: 99%, 7: 99%, 8: 99%, 9: 99%, 10: 99%, 11: 99%, 12: 99%"><i style="--v:1.000">100</i><i style="--v:0.999">99</i><i style="--v:1.000">100</i><i style="--v:1.000">99</i><i style="--v:0.998">99</i><i style="--v:0.997">99</i><i style="--v:0.997">99</i><i style="--v:0.992">99</i><i style="--v:0.994">99</i><i style="--v:0.991">99</i><i style="--v:0.995">99</i></div></div>
<div><p>LSTM in the same blocks</p><div class="cells" role="img" aria-label="LSTM in the same blocks. 2: 100%, 3: 100%, 4: 99%, 5: 99%, 6: 99%, 7: 99%, 8: 98%, 9: 97%, 10: 94%, 11: 88%, 12: 76%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.999">99</i><i style="--v:0.997">99</i><i style="--v:0.997">99</i><i style="--v:0.987">99</i><i style="--v:0.976">98</i><i style="--v:0.965">97</i><i style="--v:0.937">94</i><i style="--v:0.879">88</i><i style="--v:0.763">76</i></div></div>
</div>
<figcaption>9,000 questions about numbers that no model had seen, only 33 of them with two digits. Each model had the same short training, three times, and we took the average. We never round up to 100, so 99 can also mean 99.9. The last row has the transformer’s two blocks, with an LSTM in the place of attention.</figcaption>
</figure>

Be careful with one comparison here. From 59% for the LSTM to 99.6% for the transformer looks like a win for attention. But the transformer also has two blocks with an MLP in each, and our LSTM is one bare layer. So we changed one thing at a time, with about as many weights each time:

- **Only the blocks.** With an LSTM in the place of attention, they get 95%. That is the last row.
- **Only attention.** The bare LSTM with attention gets 98%.
- **Only more training.** The bare LSTM gets 97% if it trains four times as long. So its note had room for nearly all of our numbers, and it was mostly slow to learn.

Each of these closes most of the gap by itself. What attention adds inside the blocks shows in the long numbers: with twelve digits the transformer gets 99.5% right, and the LSTM in the same blocks 76%.

The transformer’s real advantage is time. In training it works on all the words of a text at once, so with long texts the same hours buy a far bigger model.

**Say it:** a transformer is attention with the RNN taken out. Look back, think, add it to what you had, and repeat.

## Fetching is slower than computing

That was the half about remembering, though the transformer was about saving time as well. From here on it is about cost. FlashAttention, the KV cache and guessing ahead give the same answers as before. The other tricks give something up, and we measure how much.

A chip has a small workbench where it calculates, and a big store next door where the numbers live. Before it can use a number it has to fetch it, through a narrow door. [](#fig-door) shows the two for one card.

<figure class="figure" id="fig-door" data-draw="rnn/door">
<figcaption>The two memories of a GPU, with the sizes and speeds of a 40 GB Nvidia A100, from the <a href="https://arxiv.org/abs/2205.14135">FlashAttention paper</a>. The workbench is about 2,000 times smaller and 13 times faster.</figcaption>
</figure>

On the newer B200, the chip can do about 560 sums in the time one number takes to arrive ([Stanford’s CS336 has the figures](https://www.youtube.com/watch?v=JuoVZkPBiKk&t=2232s)). A program that does two sums with each number it fetches leaves the chip waiting nearly all the time.

One line of PyTorch is enough to see it: `W @ x`. Here `W` is a table of 537 MB, and `x` is one list of numbers, then four lists at once, then sixteen, and so on up to 256. [](#fig-fetch) has the times.

<figure class="figure" id="fig-fetch" data-rnn="fetch">
<p class="chart-title">Time to multiply one table with several lists of numbers</p>
<ul class="bars">
<li><p>1 list at once</p><p class="value">0.43 ms</p><div class="track"><i class="" style="left:0;width:71.04%"></i></div></li>
<li><p>4 lists at once</p><p class="value">0.48 ms</p><div class="track"><i class="" style="left:0;width:80.44%"></i></div></li>
<li><p>16 lists at once</p><p class="value">0.43 ms</p><div class="track"><i class="" style="left:0;width:71.77%"></i></div></li>
<li><p>64 lists at once</p><p class="value">0.46 ms</p><div class="track"><i class="" style="left:0;width:76.46%"></i></div></li>
<li><p>256 lists at once</p><p class="value">0.60 ms</p><div class="track"><i class="" style="left:0;width:100.00%"></i></div></li>
</ul>
<figcaption>A table of 16,384 × 16,384 numbers on an A100. The middle one of 30 runs. Past 256 lists the sums take over and the time grows with the work: 1,024 lists take 2.2 ms.</figcaption>
</figure>

One list takes 0.43 ms. 64 lists take 0.46 ms: 64 times the work, and hardly any more time. The long part is getting `W` through the door, and that has to happen once, however many lists are waiting for it. That is why AI services **batch**: they let many people’s requests share one trip.

**Say it:** for a chip, the sums are fast and the fetching is slow. So always ask what the chip is waiting for.

## FlashAttention never stores the table

Attention compares every word with every word. For a text of 16,384 tokens that is a table of 268 million scores, for each head. The plain way writes the whole table to the big store, fetches it again for the softmax, writes it back, fetches it once more to average the values, and then throws it away.

Why not do it in small tiles that fit on the workbench? Because softmax divides by the total of a whole row, it seems you need the whole row first.

You don’t. Say you want the average height of everyone getting off a train. You don’t need them all on the platform at once. You keep two numbers, the total height and the number of people, and divide at the end. Attention is a weighted average, so it can keep count the same way. The number of people becomes the sum of *e* to the score. The total height becomes the same sum, each term times its value.

*e* to the score gets too big to write down very quickly. So measure every score from the biggest one seen so far. If a bigger one turns up, shrink both totals by the same factor. The answer is one total divided by the other, so it doesn’t change. Now there are three numbers to keep. [](#table-online) does it by hand for three words with scores 1, 3 and 2 and values 10, 20 and 30.

| Word | Top score | Sum of *e*<sup>score</sup> | Times value | Step |
| --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 10 | *e*⁰ = 1 |
| 2 | 3 | 1.1353 | 21.353 | New biggest. Shrink the old sums by *e*⁻² = 0.1353, then add 1 and 20 |
| 3 | 3 | 1.5032 | 32.390 | Add *e*⁻¹ = 0.3679, and 0.3679 × 30 |

*Table: The softmax average, one word at a time, with every score measured from the biggest so far. At the end, 32.390 / 1.5032 = 21.547, the same as with all three at once. {#table-online}*

The same works for a whole tile of words at a time, as in [](#fig-tiles).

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

(To keep it short, every word here sees the whole text.) This is the idea of **FlashAttention**. The real one is written for the GPU by hand, so that every tile stays on the workbench. [](#fig-flash) shows what that does to the memory it needs.

<figure class="figure" id="fig-flash" data-rnn="flash">
<p class="chart-title">Working memory for one attention step</p>
<ul class="bars pairs">
<li><p>4,096 tokens, plain</p><p class="value">541 MB</p><div class="track"><i class="lost" style="left:0;width:1.57%"></i></div></li>
<li><p>4,096 tokens, FlashAttention</p><p class="value">4 MB</p><div class="track"><i class="gradient" style="left:0;width:0.01%"></i></div></li>
<li><p>16,384 tokens, plain</p><p class="value">8.6 GB</p><div class="track"><i class="lost" style="left:0;width:25.02%"></i></div></li>
<li><p>16,384 tokens, FlashAttention</p><p class="value">17 MB</p><div class="track"><i class="gradient" style="left:0;width:0.05%"></i></div></li>
<li><p>32,768 tokens, plain</p><p class="value">34.4 GB</p><div class="track"><i class="lost" style="left:0;width:100.00%"></i></div></li>
<li><p>32,768 tokens, FlashAttention</p><p class="value">35 MB</p><div class="track"><i class="gradient" style="left:0;width:0.10%"></i></div></li>
</ul>
<figcaption>Eight heads of 64 numbers each, in 16-bit, on an A100. The plain way holds two full tables for a moment. The FlashAttention bars are almost too short to see. At these lengths, the biggest difference between the two answers was 0.002, which is rounding.</figcaption>
</figure>

It is faster too. At 32,768 tokens it took 12 ms and the plain way 82 ms. At 65,536, the plain way ran out of memory.

The [2022 paper](https://arxiv.org/abs/2205.14135) counted what happens inside, for one training pass of GPT-2’s attention. FlashAttention did 13% *more* arithmetic, because on the way back it works out the scores again instead of saving them. It moved 9 times less data through the door, and was 5.7 times faster.

People often get these three things wrong:

- **It is not an approximation.** The answer is the same up to rounding.
- **It is not linear.** Twice the text still means four times the sums. Only the memory stops growing that way.
- **You don’t always get it.** PyTorch’s `F.scaled_dot_product_attention` picks a fast version only when your inputs allow it. Give it 16-bit numbers, and say `is_causal=True` where you can, because FlashAttention itself refuses a mask. The same step on 8,192 tokens took us 9 MB and 0.6 ms with `is_causal=True`, and 143 MB and 3.0 ms with the same rule written as a mask.

It helps most when a model reads a long text. Writing has a different problem, and that comes next.

**Say it:** FlashAttention is ordinary attention, done in tiles with three running totals, so the big table is never stored.

## The KV cache saves the old work

Our transformer writes one word at a time. To write “four” it reads `4 2 7 en`. To write “hundred” it reads `4 2 7 en four`, all of it, from the start. For 427 that adds up to 4 + 5 + 6 + 7 + 8 = 30 positions to work through, for five tokens.

Nearly all of that is work it has done before. A word can only look to its left, so nothing we write later can change what an earlier word worked out. This is where the rule from the transformer section pays off.

So keep it. And there isn’t much to keep. When a new word looks back, all it uses of an old word is its key and its value. The saved keys and values of every past word are the **KV cache**. Two small additions to `Attn` do most of the work:

```python
    def forward(self, x, cache=None):
        B, T, d = x.shape
        q, k, v = split_heads(self.qkv(x), self.heads)
        if cache:                                 # new: old ones in front
            k = torch.cat([cache['k'], k], 2)
            v = torch.cat([cache['v'], v], 2)
        if cache is not None:                     # new: keep for next time
            cache['k'], cache['v'] = k, v
        y, _ = attend(q, k, v, past(T, k.shape[2]))   # past: only look left
        return self.o(y.transpose(1, 2).reshape(B, T, d))
```

(The model also has to hand each block its own `cache`, and tell a new word its true place. Forget the place, and our 427 comes out as “four hundred seventy seven”.)

Now each new word is one position of work instead of all of them: 4 + 1 + 1 + 1 + 1 = 8. [](#fig-cache) compares the two.

<figure class="figure" id="fig-cache" data-draw="rnn/cache">
<figcaption>The positions our transformer works through to write 427 in English, without and with a cache. Amber is new work, violet is kept from before.</figcaption>
</figure>

We let it read 300 test numbers both ways. The words were the same every time, and the positions to work through fell from 64,576 to 6,282. With longer texts the gap grows. [](#fig-write) shows it on a bigger transformer.

<figure class="figure" id="fig-write" data-rnn="write">
<p class="chart-title">Time to write one more word, by how long the text already is</p>
<ul class="bars pairs">
<li><p>1,024 tokens, from the start</p><p class="value">4.8 ms</p><div class="track"><i class="lost" style="left:0;width:42.05%"></i></div></li>
<li><p>1,024 tokens, with a cache</p><p class="value">5.4 ms</p><div class="track"><i class="gradient" style="left:0;width:46.98%"></i></div></li>
<li><p>2,048 tokens, from the start</p><p class="value">6.9 ms</p><div class="track"><i class="lost" style="left:0;width:60.60%"></i></div></li>
<li><p>2,048 tokens, with a cache</p><p class="value">5.2 ms</p><div class="track"><i class="gradient" style="left:0;width:45.82%"></i></div></li>
<li><p>4,096 tokens, from the start</p><p class="value">11.4 ms</p><div class="track"><i class="lost" style="left:0;width:100.00%"></i></div></li>
<li><p>4,096 tokens, with a cache</p><p class="value">5.3 ms</p><div class="track"><i class="gradient" style="left:0;width:46.81%"></i></div></li>
</ul>
<figcaption>A transformer with 12 blocks and 1,024 numbers per token (untrained, since only the time matters here), on an A100. At 4,096 tokens its cache takes 201 MB.</figcaption>
</figure>

With a cache, one more word takes about 5 ms at all three lengths. Without one, the time grows with the text. But look at the first pair: at 1,024 tokens the cache saves nothing yet. This model is small, with 151 million weights, and the GPU hardly has to work. Most of the 5 ms goes into starting more than a hundred small programs on it, one after another, and in that time it can read a thousand tokens again. A chat model is often 50 times bigger or more. There the work itself takes most of the time, so the cache pays off much earlier.

This explains a lot about how AI services behave.

- **Reading and writing are different jobs.** Reading your prompt is called **prefill**. It handles all the tokens at once, so the chip is busy calculating. Writing is called **decode**. It handles one token at a time, so the chip is mostly fetching.
- **A shared beginning can be reused.** We put the digits first and the language last. So `4 2 7 en`, `4 2 7 de` and `4 2 7 fr` can all use the same notes for 4, 2 and 7. This is **prompt caching**, and it is why you put the parts that never change at the top of a prompt. Put the current time there, and nothing after it can be reused.
- **It is not a store of words.** What is kept are the keys and values of every layer of this one model. Another model can’t read them.
- **There is no Q in it.** A query is used once, by the word that asks, so nobody needs to keep it.

**Say it:** the KV cache keeps the key and value of every past word, so a new word costs one step instead of starting again from the top.

## What the cache costs

An RNN’s note is as big after a million words as after one. The cache is not. [](#fig-state) shows how many numbers each of our models carries along.

<figure class="figure" id="fig-state" data-rnn="state">
<p class="chart-title">How many numbers a model carries along</p>
<div class="lines named"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100"/><path class="grid" d="M0 58.33H100"/><path class="grid" d="M0 16.67H100"/><path class="a" d="M0.00 100.00L100.00 4.00"/><path class="d" d="M0.00 100.00L100.00 74.67"/><path class="c" d="M0.00 97.93L100.00 97.93"/></svg><span class="y" style="top:100.00%">0</span><span class="y" style="top:58.33%">5,000</span><span class="y" style="top:16.67%">10,000</span><span class="x" style="left:0.00%">0</span><span class="x" style="left:25.00%">10</span><span class="x" style="left:50.00%">20</span><span class="x" style="left:75.00%">30</span><span class="x" style="left:100.00%">40</span><span class="end" style="top:4.00%">Transformer</span><span class="end" style="top:74.67%">with shared keys</span><span class="end" style="top:97.93%">LSTM</span></div>
<p class="under">tokens read so far</p>
<figcaption>Worked out from the shapes of our models. The transformer keeps 2 × 72 numbers per token in each of its 2 blocks, so 288 per token. The one with shared keys (see below) has heads of 19 numbers, not 18. It keeps one set, 2 × 19 numbers in each block, so 76 per token. The LSTM has two notes of 124, so 248 in all.</figcaption>
</figure>

After one single token, our transformer already holds more numbers than the LSTM ever will. For a real model you can work it out by hand. Every token leaves one key and one value, for each head, in each layer. [](#table-bill) does that sum for [DeepSeek-V3](https://arxiv.org/abs/2412.19437), which has 61 layers and 128 heads of 128 numbers, with 2 bytes per number.

| What is kept for each token | The sum, in bytes | Per token | For a million tokens |
| --- | --- | --- | --- |
| Every head has its own keys and values | 61 × 2 × 128 × 128 × 2 | 3,904&nbsp;KiB | 4.0 TB |
| Heads share them in 8 groups (grouped-query attention, **GQA**) | 61 × 2 × 8 × 128 × 2 | 244&nbsp;KiB | 250 GB |
| All heads share one set (multi-query attention, **MQA**) | 61 × 2 × 1 × 128 × 2 | 30.5&nbsp;KiB | 31 GB |
| One short list, 512 + 64 numbers (multi-head latent attention, **MLA**) | 61 × 576 × 2 | 68.6&nbsp;KiB | 70 GB |

*Table: Four ways to keep the past, worked out for the same model. DeepSeek-V3 uses the last one. {#table-bill}*

With plain attention, one chat of a million tokens would fill fifty GPUs with 80 GB each. Size is not the only price. A new word looks back at every old one, so the whole cache has to come through the narrow door again for each word. Each chat has its own, so a batch can’t share that trip. FlashAttention “doesn’t help at all on the problem of ‘I still have to load in my KV cache again’”, as [Charlie O’Neill puts it](https://www.youtube.com/watch?v=dyeea15BcH8&t=2759s). One new word makes one row of scores, so there is no big table to avoid.

This is one reason why a chat model can only take text up to a certain length, its **context window**. What helps is a smaller cache.

- **Share.** The heads still ask their own questions, but look at the same labels and contents. In our small model, one shared set for all four heads gets 99.5% right, against 99.6% with four, and the cache is a quarter of the size. In large models it costs [some quality](https://arxiv.org/abs/2305.13245), and that is why most share in groups.
- **Squeeze.** DeepSeek’s MLA keeps one short list per token. Every head makes its own keys and values from that list, so each keeps its own view. (In DeepSeek-V3, the extra 64 numbers hold the word’s place.)
- **Read less.** With a **sliding window**, a layer sees only the last few hundred words and can drop the rest. With **sparse attention**, it keeps everything and reads only the parts that score best.
- **Pack.** Nobody knows how long an answer will get, so early systems set aside room for the longest one, and most of it stayed empty. [vLLM](https://arxiv.org/abs/2309.06180) hands out the memory in small pages, as they are needed.

The same sum catches wild claims. A post on X said that a 7 MB cache can hold 4 million tokens. For the model in it, [7 MB is exactly 256 tokens](/posts/2026/7mb-cache-4m-tokens.html).

**Say it:** for every token, a cache holds layers × 2 × heads × head size numbers, and all of it is fetched again for each new word. GQA and MQA let the heads share. MLA keeps one short list.

## A small model guesses ahead

When a model writes, each word costs a trip: all the weights through the narrow door, for one word. [](#fig-fetch) says that the same trip could carry many words for nearly the same price, as long as it isn’t already full of other people’s requests. If only we knew the next words already.

We can guess them. The LSTM gets many numbers wrong, but it gets most *words* right. So let it write the next four. Then the transformer checks all four in one trip, because it picks a next word after every token it reads. (`next_words` returns them all.) It keeps them up to the first mistake, and puts its own word there.

```python
def guess_and_check(big, small, ids, k=4):
    while ids[-1] != ID['.']:
        guess = list(ids)
        for _ in range(k):                              # quick and rough
            guess.append(next_words(small, guess)[-1])
        best = next_words(big, guess)[len(ids)-1:]      # one trip checks all
        ok = 0
        while ok < k and guess[len(ids) + ok] == best[ok]: ok += 1
        new = best[:ok+1]                              # agreed, plus one more
        if ID['.'] in new: new = new[:new.index(ID['.'])+1]      # the end
        ids = ids + new
    return ids
```

This is **speculative decoding**. Over 300 numbers, our transformer wrote 3,906 words and full stops in 980 trips. (That leaves out the guesser’s own. Ours is as big as the transformer, but real ones are far smaller, so their trips cost little.) The words were the same as without a guesser every time, because the transformer has the last word on every one. A bad guesser helps less: with the window from the start of this post it took 2,707 trips. [](#fig-guess) shows how it goes for one number.

<figure class="figure" id="fig-guess" data-draw="rnn/guess">
<figcaption>Writing 3,869,010 in three trips. The LSTM guesses four words. The transformer keeps them up to the first mistake, drops the rest (dashed) and adds one of its own. By itself it would need nine trips, one for each word and one for the full stop.</figcaption>
</figure>

Chatbots don’t always take the likeliest word. They roll dice. A [slightly cleverer rule](https://arxiv.org/abs/2211.17192) for accepting guesses keeps those odds exactly the same.

**Say it:** a small model guesses a few words, the big one checks them all in one trip. Same words, fewer trips.

## Many experts, few at work

There is one more way to do less work. So far every word uses every weight, and it doesn’t have to.

Most of a transformer’s weights are in the MLPs. A **mixture of experts**, or MoE, puts many small MLPs in the place of one. A small **router** looks at each token and picks the ones to use. Ours has eight and picks one, as in [](#fig-experts). Large models usually pick several.

<figure class="figure" id="fig-experts" data-draw="rnn/experts">
<figcaption>A block with eight experts. All eight have to be stored, but each token goes through only one.</figcaption>
</figure>

```python
class MoE(nn.Module):
    def __init__(self, d, n=8, wide=16):
        super().__init__(); self.n = n
        self.router = nn.Linear(d, n, bias=False)
        self.experts = nn.ModuleList(mlp(d, wide) for _ in range(n))
        self.register_buffer('nudge', torch.zeros(n))
    def forward(self, x):                         # x: all tokens in one list
        p = self.router(x).softmax(-1)
        who = (p + self.nudge).argmax(-1)      # one expert for each token
        out = torch.zeros_like(x)
        for j, expert in enumerate(self.experts):
            mine = who == j                       # the tokens that chose it
            out[mine] = p[mine, j, None] * expert(x[mine])
        if self.training:                         # hold busy experts back
            load = torch.bincount(who, minlength=self.n) / len(who)
            self.nudge += 0.01 * (1/self.n - load).sign()
        return out
```

The answer is multiplied by the router’s share, `p`, so that the router learns too. The experts start out random and learn only from their own tokens, so they grow apart.

Experts only make sense when there is more to learn than one small MLP can hold. So for this one test we used 29 languages, from Arabic to Welsh, with numbers of up to four digits. [](#fig-moe) has the result.

<figure class="figure" id="fig-moe" data-rnn="moe">
<p class="chart-title">Numbers read wrong, in 29 languages</p>
<ul class="bars">
<li><p>One small MLP <span class="small">stores 1,988 weights, uses all</span></p><p class="value">1.9%</p><div class="track"><i class="" style="left:0;width:100.00%"></i></div></li>
<li><p>Eight experts <span class="small">stores 13,184, uses 1,984 for each token</span></p><p class="value">1.8%</p><div class="track"><i class="forecaster" style="left:0;width:93.22%"></i></div></li>
<li><p>One big MLP <span class="small">stores 12,464, uses all</span></p><p class="value">1.1%</p><div class="track"><i class="gradient" style="left:0;width:57.71%"></i></div></li>
</ul>
<figcaption>Two blocks, 48 numbers per token, 6,000 questions about numbers that no model had seen. The counts are for the MLP part of one block, with the router. The average of six runs.</figcaption>
</figure>

The eight experts together are as big as the big MLP, but each token uses only as many weights as the small one has. They get 1.8% wrong and the small MLP 1.9%, which is close to a tie. The big one gets 1.1%, but it uses all of its weights for every token. So experts did next to nothing for a model as small as ours. They pay off in large ones. In [Google’s test](https://arxiv.org/abs/2101.03961), a model with experts became as good as a plain one in a seventh of the training time, with the same number of sums per token.

Now the nudge. It is a small number for each expert, added to its share when the router picks. It goes down when the expert is too busy and up when it is idle. Leave it out and the router plays favourites. An expert that gets picked a little more gets trained a little more, so it gets better, so it gets picked more. In one of our runs without it, one expert ended up with 48% of all tokens in the second block, as [](#fig-load) shows. That did our small model no harm: it read 1.6% of the numbers wrong without the nudge, and 1.8% with it. But in a large model the experts sit on different GPUs, and all of them wait for the busiest.

DeepSeek-V3 balances its experts with a nudge like this.

<figure class="figure" id="fig-load" data-rnn="load">
<p class="chart-title">Share of tokens that each expert gets, in&nbsp;%</p>
<div class="strips" style="--n:8;--name:8.5rem">
<div class="head"><p>Expert</p><div class="cells"><i>busiest</i><i>2nd</i><i>3rd</i><i>4th</i><i>5th</i><i>6th</i><i>7th</i><i>idlest</i></div></div>
<div class="busy"><p>With the nudge</p><div class="cells" role="img" aria-label="With the nudge. busiest: 28%, 2nd: 18%, 3rd: 14%, 4th: 12%, 5th: 9%, 6th: 7%, 7th: 6%, idlest: 5%"><i style="--v:0.283">28</i><i style="--v:0.183">18</i><i style="--v:0.141">14</i><i style="--v:0.122">12</i><i style="--v:0.092">9</i><i style="--v:0.069">7</i><i style="--v:0.065">6</i><i style="--v:0.046">5</i></div></div>
<div class="busy"><p>Without it</p><div class="cells" role="img" aria-label="Without it. busiest: 48%, 2nd: 23%, 3rd: 9%, 4th: 6%, 5th: 5%, 6th: 3%, 7th: 3%, idlest: 2%"><i style="--v:0.477">48</i><i style="--v:0.231">23</i><i style="--v:0.090">9</i><i style="--v:0.065">6</i><i style="--v:0.054">5</i><i style="--v:0.034">3</i><i style="--v:0.027">3</i><i style="--v:0.022">2</i></div></div>
</div>
<figcaption>The second block, experts sorted by how busy they are. An even split would be 12.5% each. From three earlier runs of each, the least even one.</figcaption>
</figure>

Don’t picture a history expert and a biology expert. Our experts didn’t each take a language. For the average language, the favourite expert got only 35% of the words. A [study of three larger models](https://arxiv.org/abs/2604.02178) finds the same. Experts have small, odd jobs, such as closing brackets or the endings of chemical names.

And don’t mix up the two sizes. DeepSeek-V3 has 671 billion weights and uses 37 billion for each token. The second number sets how many sums a token takes. The first sets how much memory you need, because the next token may want any of the experts. One chat alone fetches only the experts it picks. When many chats share a trip, nearly every expert is wanted by some chat, so you save the sums but not the fetching.

The idea is older than the transformer. It dates [from 1991](https://www.cs.toronto.edu/~hinton/absps/jjnh91.html), and the first giant version, with 137 billion weights, [sat between the layers of an LSTM](https://arxiv.org/abs/1701.06538).

**Say it:** a mixture of experts has the weights of a big model, all in memory, but does only the sums of a small one. That pays off in large models.


## The RNN comes back

A cache grows for as long as the text does. Could we go back to a note of fixed size, and keep what makes attention good?

Here is attention without the softmax. It is only multiplication, so we may move the brackets:

```python
(q @ k.T) @ v        # a table of words x words, then the values
q @ (k.T @ v)        # a table of d x d, however long the text is
```

The first line is what we had. In the second, `k.T @ v` has the same size for ten words and for a million, as [](#fig-brackets) shows.

<figure class="figure" id="fig-brackets" data-draw="rnn/brackets">
<figcaption>The same three tables, multiplied in a different order. What has to be kept in between is amber.</figcaption>
</figure>

That small table is a sum with one part for each word, so we can build it one word at a time:

```python
def lin_note(q, k, v):
    M, out = torch.zeros(k.shape[1], v.shape[1]), []
    for q_t, k_t, v_t in zip(q, k, v):            # one token at a time
        M = M + torch.outer(k_t, v_t)             # write into the note
        out.append(q_t @ M)                       # read from it
    return torch.stack(out)
```

A loop, and a note that is handed from one word to the next. This is an RNN, and it gives the same numbers as the big table with everything to the right hidden. It is called **linear attention**, because the work grows in line with the text and not with its square. The [2020 paper](https://arxiv.org/abs/2006.16236) that pointed this out is called “Transformers are RNNs”.

One price is a blurrier lookup. Softmax can give one word nearly all of the share, and this can’t. And with a fixed-size note, the old trouble is back too. This one can only add. Say the note has “hundreds: 4” in it, and then comes “hundreds: 7”. Ask for the hundreds and you get 11. Two repairs help, and you know one of them.

- **Rub out before you write.** First look up what the note says under this label now. Then write only the difference: 7 − 4 = 3. Ask again and you get 7. This is the **delta rule**. (The labels need length 1 for this to come out right.)
- **Let old things fade.** At every step, multiply the note by numbers between 0 and 1 that the model chooses. This is the LSTM’s keep gate.

Both together are the heart of **Kimi Delta Attention** (KDA). This is one step of our small version:

```python
q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)     # length 1
M = keep[:, None] * M                     # the LSTM's gate: let it fade
old = k @ M                               # what does the note say now?
M = M + write * torch.outer(k, v - old)   # rub out and rewrite
answer = q @ M
```

`write` works like the LSTM’s add gate. But an LSTM’s gates look at the note, so each word has to wait for the one before. KDA’s gates look only at the word, so [training doesn’t have to go word by word](https://arxiv.org/abs/2510.26692). The report on Kimi K3 [calls `keep` a forget gate](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf), in a model with 2.8 trillion weights.

We put both layers into our small reader, in place of attention. Plain linear attention gets 96.5% right. Our KDA gets 99.7%, a tie with full attention at 99.6%. On this small task it hardly needs the two repairs: with both switched off it still gets 99.5%. Rubbing out keeps the newest entries right when the note gets full, as the next test shows. (What helps here is the rest: the write gate, labels that may also be negative, and no dividing by a total. The plain one keeps its labels positive and divides, so that the shares still add up to 1.)

How can a note of fixed size beat the bare LSTM’s 59% so clearly, with about as many weights? The two blocks around it are enough to close most of that gap: an LSTM inside them gets 95%. What the table adds is room. Each value is filed under a label, so a few weights can run a big note. Our KDA carries 2,592 numbers from word to word, and the LSTM 248. An LSTM with notes as big as KDA’s would need about 25 times as many weights.

So why does anyone still use full attention? Because even a big note fills up. [](#table-full) shows a test with no training at all. We write pairs of random names and digits into a note that is 64 wide, and read them all back.

| Pairs written | Only adding: all | Delta rule: all | Delta rule: last 8 | Attention with a cache: all |
| --- | --- | --- | --- | --- |
| 16 | 100% | 99.8% | 100% | 100% |
| 32 | 98.9% | 96.6% | 100% | 100% |
| 64 | 92.3% | 80.5% | 100% | 100% |
| 128 | 74.5% | 52.9% | 100% | 100% |
| 256 | 53.7% | 32.9% | 99.9% | 100% |

*Table: How many pairs come back right from a note that is 64 wide. The average of 200 tries. For attention, the scores are scaled up so that the best match wins. {#table-full}*

The delta rule doesn’t make the note bigger. It changes who suffers when it is full. With only adding, all entries suffer alike. With the delta rule, the newest are perfect and the old ones pay for it.

There is one more price. You can cut a cache at any word, because each word has its own entry. You can’t take one word back out of a note, any more than the egg out of a cake. So to undo a wrong guess, or to reuse the start of a prompt, the model needs a saved copy.

Because a note fills up, many new models mix the two. Kimi K3 has 69 layers with a note and 24 with full attention.

**Say it:** take the softmax out of attention and it becomes an RNN again, with a table for a note. The delta rule and the gate keep the note tidy. A few layers of real attention look up what it lost.

## A looped transformer goes round again

More steps of thought need more layers, and every new layer adds weights that have to fit in memory. The RNN shows a way out. It has one set of weights and runs it again for every word. Turn that by 90 degrees, and you run one set of weights again for every layer. This is a **looped transformer**. [](#fig-turned) compares it with an RNN and an ordinary transformer. In our class one line changes, and `loops` says how many rounds to make:

```python
# before: each block once
for block in self.blocks: x = block(x)
# now: the same blocks, round after round
for block in list(self.blocks) * loops: x = block(x)
```

<figure class="figure" id="fig-turned" data-draw="rnn/turned">
<figcaption>The same letter means the same weights. The RNN hands its result to the next word. The other two hand it to the next layer.</figcaption>
</figure>

The idea is from 2018, when it was called the [Universal Transformer](https://arxiv.org/abs/1807.03819). This year it is back in large models. GLM-5.4 has 78 layers and sends the text through the middle 28 twice. [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) has 24, and sends it through the middle 12 three times.

Our model with a single block got 81% of the numbers right. Train the same block to go round twice and it gets 99%, with not one weight more. Each trip through the block is called a **pass**. With four passes it’s 99.8%. Four different blocks get 99.9%, and that takes 3.2 times the weights.

[](#fig-rounds) runs the loop that was trained with four passes, and now you choose how many it makes. Each pass works on what the last one left, like the next draft of a text. After two passes, 813502 still ends in “ten”. One more pass, and it’s right.

<figure class="figure" id="fig-rounds" data-rnn-demo="loop">
<p class="small">The model reads</p>
<ol class="tape"><li>8</li><li>1</li><li>3</li><li>5</li><li>0</li><li>2</li><li class="tag">en</li></ol>
<p class="look">This is one example, with two passes. Trying your own number needs scripts.</p>
<div class="sheet"><p class="small">It writes</p><p class="words"><span class="word">eight</span> <span class="word">hundred</span> <span class="word">thirteen</span> <span class="word">thousand</span> <span class="word">five</span> <span class="word">hundred</span> <span class="word wrong">ten</span> <span class="word">.</span></p><p class="truth">The right answer is “eight hundred thirteen thousand five hundred two”.</p></div>
<figcaption>One block with 83,848 weights, trained to make four passes and running on your device. Try one pass, then three, then eight.</figcaption>
</figure>

So when is going round again as good as having more layers? When the work comes in **steps**, and each step needs the result of the one before. Here is a test with nothing but steps. There are sixteen clues, and each one says where to go next: `fox → owl`. If you start at fox and follow three clues, where do you end up? [](#fig-trail) shows it with only six clues.

<figure class="figure" id="fig-trail" data-draw="rnn/trail">
<figcaption>Three clues, one after the other. You can’t look up the second before you have read the first.</figcaption>
</figure>

Each clue goes in as one token that holds both names, so one look back can follow one clue. We trained three models on trails of one to four clues, then gave them longer ones. The first is an ordinary stack of four blocks. It always runs all four, so we also tell it how many clues to follow. The second has four blocks too, but runs one for each clue. The third is the loop: one block, and one pass for each clue. [](#fig-far) shows how far each one gets. We come to its last row below.

<figure class="figure" id="fig-far" data-rnn="far">
<p class="chart-title">Trails followed to the right name, in %, by how many clues they have</p>
<div class="strips upto4" style="--n:12;--name:9.5rem">
<div class="head"><p>Clues</p><div class="cells"><i>1</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>12</i></div></div>
<div><p>Four blocks, always all</p><div class="cells" role="img" aria-label="Four blocks, always all. 1: 100%, 2: 100%, 3: 46%, 4: 13%, 5: 1%, 6: 1%, 7: 1%, 8: 2%, 9: 2%, 10: 0%, 11: 0%, 12: 2%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.460">46</i><i style="--v:0.129">13</i><i style="--v:0.012">1</i><i style="--v:0.006">1</i><i style="--v:0.011">1</i><i style="--v:0.022">2</i><i style="--v:0.016">2</i><i style="--v:0.004">0</i><i style="--v:0.005">0</i><i style="--v:0.022">2</i></div></div>
<div><p>Four blocks, one for each clue</p><div class="cells" role="img" aria-label="Four blocks, one for each clue. 1: 100%, 2: 100%, 3: 70%, 4: 69%, 5: 2%, 6: 2%, 7: 3%, 8: 4%, 9: 4%, 10: 4%, 11: 4%, 12: 5%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.700">70</i><i style="--v:0.693">69</i><i style="--v:0.024">2</i><i style="--v:0.025">2</i><i style="--v:0.034">3</i><i style="--v:0.035">4</i><i style="--v:0.040">4</i><i style="--v:0.039">4</i><i style="--v:0.043">4</i><i style="--v:0.046">5</i></div></div>
<div><p>One block, looped</p><div class="cells" role="img" aria-label="One block, looped. 1: 100%, 2: 100%, 3: 100%, 4: 100%, 5: 99%, 6: 99%, 7: 98%, 8: 92%, 9: 80%, 10: 64%, 11: 47%, 12: 32%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">99</i><i style="--v:0.997">99</i><i style="--v:0.980">98</i><i style="--v:0.924">92</i><i style="--v:0.795">80</i><i style="--v:0.637">64</i><i style="--v:0.471">47</i><i style="--v:0.323">32</i></div></div>
<div><p>One block, writing down each name</p><div class="cells" role="img" aria-label="One block, writing down each name. 1: 100%, 2: 100%, 3: 100%, 4: 100%, 5: 100%, 6: 100%, 7: 100%, 8: 100%, 9: 100%, 10: 100%, 11: 100%, 12: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>Trained on trails of one to four clues. 4,000 trails for each length, sixteen names, so a blind guess gets about 6%. The average of three runs. Four blocks have 198,912 weights, one has 49,728.</figcaption>
</figure>

The two stacks got three times the training of the loop and still did worse. The ordinary one gets lost at the third clue. The second one learned to follow all four in two of its three runs, and in the other it got stuck at two. After four, both are lost. They mostly name a stop they have already passed, so they score below a blind guess. Neither has a fifth block, and the first one was never told a number above four in training. Sending the second stack back to its first block doesn’t help.

Why is the loop easier to train? Probably because a stack has to learn the same move four times, once in each block. In the second stack, the fourth block runs only on the longest trails, and it is no use until the three below it work. The loop learns the move once, from every trail. Then it can make it again.

But the loop isn’t perfect. After seven or eight clues it gets lost more and more often. What it hands from one pass to the next is a list of numbers for every token, for the clues as well as the name, and small errors in them add up. You know that trouble from the RNN’s note. The last row shows the cure. The same block follows one clue, *writes the name down*, and starts again from that name and the clean clues. A name is right or wrong and nothing in between. So no small errors are carried along, and all twelve steps hold. The two stacks manage it too when they write each name down.

That is what a model does when it reasons in writing before it answers. So a **chain of thought** is a loop as well, with [words for a note](https://arxiv.org/abs/2502.17416). We can read those words. What a loop passes along inside is hard to read, and that [worries people who work on safety](https://www.transformernews.ai/p/what-is-neuralese-openai-astra-chain-of-thought-recurrent-depth).

A loop has a price, and it can’t do everything:

- **It saves weights, not time.** The weights are stored once, but they have to come through the narrow door again for every pass. Two passes are twice the work.
- **It doesn’t save cache.** Every pass makes its own keys and values. GLM-5.4 [found a way around that](https://docs.z.ai/guides/llm/glm-5.4). Its second pass looks things up in the first pass’s cache. Of its own, it keeps only [the last 128 tokens](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/).
- **It gives more steps, not more facts.** Reading a page twice doesn’t add a page. GLM-5.4 normally makes two passes, and [we gave a compressed copy of it four](/posts/2026/glm-5-4-loop.html). It then got 95% of simple sums right in its head, up from 64%. Questions about facts stayed at 84%. But not all of that gain comes from the extra passes. With two passes and the loop’s two gates held at fixed settings, it already gets 76%. And the extra passes may partly repair what the compression damaged.

Can you just add passes later? [](#fig-used) shows our loops making fewer or more than they were trained with.

<figure class="figure" id="fig-used" data-rnn="used">
<p class="chart-title">Numbers read completely right, in %, by how many passes the block makes</p>
<div class="strips" style="--n:8;--name:10.5rem">
<div class="head"><p>Passes</p><div class="cells"><i>1</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i></div></div>
<div><p>Trained with one pass</p><div class="cells" role="img" aria-label="Trained with one pass. 1: 81%, 2: 2%, 3: 0%, 4: 0%, 5: 0%, 6: 0%, 7: 0%, 8: 0%"><i style="--v:0.808">81</i><i style="--v:0.025">2</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i></div></div>
<div><p>Trained with two passes</p><div class="cells" role="img" aria-label="Trained with two passes. 1: 0%, 2: 99%, 3: 67%, 4: 12%, 5: 1%, 6: 0%, 7: 0%, 8: 0%"><i style="--v:0.003">0</i><i style="--v:0.994">99</i><i style="--v:0.674">67</i><i style="--v:0.122">12</i><i style="--v:0.014">1</i><i style="--v:0.002">0</i><i style="--v:0.001">0</i><i style="--v:0.000">0</i></div></div>
<div><p>Trained with four passes</p><div class="cells" role="img" aria-label="Trained with four passes. 1: 0%, 2: 24%, 3: 95%, 4: 99%, 5: 99%, 6: 90%, 7: 60%, 8: 28%"><i style="--v:0.001">0</i><i style="--v:0.235">24</i><i style="--v:0.955">95</i><i style="--v:0.998">99</i><i style="--v:0.992">99</i><i style="--v:0.898">90</i><i style="--v:0.599">60</i><i style="--v:0.278">28</i></div></div>
</div>
<figcaption>The same 9,000 questions as before. The average of three runs for each row.</figcaption>
</figure>

Our number readers work best with the number of passes they were trained with. With a third pass, the model trained on two falls from 99% to 67%. Our clue follower did go further, perhaps because it had trained with one, two, three and four passes, or because for it one more pass always means one more clue. In large models it depends on the question as well. With more passes than they were trained for, GLM-5.4 got better at simple sums but not at exam questions in subjects like maths and physics, and [Ouro](https://arxiv.org/abs/2510.25741) got worse at hard maths.

How many should you train with, then? In our test the first extra pass brought the most, from 81% to 99%. NVIDIA’s [Dory2.0](https://research.nvidia.com/labs/nemotron/dory2.0/) is one model that can stop after one to four passes, and its average score goes 43, 55, 58, 59. But every pass also adds to the cost of training. In [one study](https://arxiv.org/abs/2609.01343) that gave each small model the same amount of computing, two passes did better than one, three or four. That may be why GLM-5.4 and others stop at two.

Is a loop better than a plain stack? With the same number of weights, it did better in nearly every test we found. The exception is storing facts, where [the two came out about equal](https://arxiv.org/abs/2510.25741). With the same amount of computing, two studies seem to disagree, but they didn’t compare the same thing. The one that liked two passes best kept the number of weights equal as well, by giving the loop more experts. It estimates that a loop saves 7 to 18% of the computing in training. In [the other](https://arxiv.org/abs/2604.21106) the loop had fewer weights, and the plain stack won.

Maarten Grootendorst has drawn [a visual guide](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers) to all of this.

**Say it:** an RNN uses its weights again for the next word. A looped transformer uses them again for the same word. That buys more steps of thought, but no new knowledge.

## The same repairs, twice

Go back to the map in [](#fig-map). Most of this post went *along the words*: how does the seventh word get at what the first one said? But a model also has layers, and the same question comes up there. How does the tenth layer get at what the first one found? The answers are the same, too, as [](#table-twice) shows.

| The move | Along the words | Up through the layers |
| --- | --- | --- |
| Rewrite everything each time | RNN | Layers without a residual connection |
| Keep a lane you only add to | LSTM, 1997 | [Residual connection](https://arxiv.org/abs/1512.03385), 2015 |
| Let gates decide how much | The LSTM’s forget gate, 2000 | [Highway network](https://arxiv.org/abs/1505.00387), 2015 |
| Keep everything and look back | Attention, 2014 | [Attention residuals](https://arxiv.org/abs/2603.15031), 2026 |
| Use the same weights again | RNN | Looped transformer, 2018 |

*Table: Five moves, each made in two directions. {#table-twice}*

A **highway network** puts gates on the lane between the layers. The residual connection came a few months later and left the gates out. The fourth row on the right is from this year. With **attention residuals**, a layer doesn’t just get the sum of everything below it. It gets a weighted average of what earlier groups of layers wrote, and a softmax sets the shares. Kimi K3 and Inkling 2 Mini both do this. The Kimi team says it is worth about 1.25 times the training. [Another team](https://arxiv.org/pdf/2605.20798) tried it on ordinary models with 1.2 and 3 billion weights, without tuning any setting for it, and there it made them worse.

**Say it:** along the words or up through the layers, a model has the same choices. It can rewrite, add, use a gate, look back, or go round again.

## The rest of the family

We built one kind of transformer. [](#table-family) has the others you will meet, each with the one thing it does differently.

| Kind | What is different | Where you meet it |
| --- | --- | --- |
| **Decoder only** | Nothing: every word looks to its left. This is the one we built | GPT, and nearly every chat model |
| **Encoder only** | Every word looks both ways. Good for reading a text, but not made for writing one | BERT (2018), still downloaded [tens of millions of times a month](https://huggingface.co/google-bert/bert-base-uncased) from Hugging Face |
| **Encoder and decoder** | One stack reads. A second one writes, and looks things up in the first | The transformer of 2017 and T5. [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) also splits its layers like this, but its reader looks only to the left |
| **Looped** | The same layers run more than once | GLM-5.4, Inkling 2 Mini, Ouro |
| **State space model** | No looking back. It carries a note, fades it a little and adds to it. How much it fades and adds depends on the words and not on the note, so training can work on all words at once | [Mamba](https://arxiv.org/abs/2312.00752) (2023) |
| **Hybrid** | Mostly layers with a note, and a few that really look back | Kimi K3, [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B), Nemotron 3 Ultra |
| **Text diffusion** | Starts from a block of random words, and cleans up all of them at once in several passes | [DiffusionGemma](https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/) (2026) |
| **Vision transformer** | The “words” are small squares cut from a picture | [ViT](https://arxiv.org/abs/2010.11929) (2020), and most models that can see |

*Table: Eight members of the family. A mixture of experts can go into any of them. {#table-family}*

Two of these you already know under another name. BERT does for attention what the BiLSTM did for the LSTM. (It is one reader that looks both ways, though, and not two side by side.) And at its core, Mamba-2 is linear attention with a keep gate: [fade the table a little, then add the new word](https://arxiv.org/abs/2412.06464).

**Say it:** ask three questions about any new model. Who may look where? What does it carry along? And does it use the same layers more than once?

## Now read a real one

This is part of the [settings file of Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json), one of the largest open models of 2026. You have met nearly all of it, and [](#table-kimi) translates eight settings.

| In the file | What it says |
| --- | --- |
| `num_hidden_layers: 93` | 93 blocks: look back, think, add |
| `kda_layers: 1, 2, 3, 5, 6, 7, …` | 69 of them carry a note of fixed size, with an eraser and a forget gate |
| `full_attn_layers: 4, 8, 12, …` | 24 of them use real attention: every fourth, and the very last |
| `kv_lora_rank: 512`, `qk_rope_head_dim: 64` | Those 24 keep 576 numbers per token as their cache (MLA) |
| `num_experts: 896`, `num_experts_per_token: 16` | In every block but the first, each token goes to 16 of 896 experts |
| `num_shared_experts: 2` | Two more experts work on every token |

*Table: Eight settings of Kimi K3. They describe a model of 2.8 trillion weights. {#table-kimi}*

How big is its cache? Only the 24 full layers have one that grows: 24 × 576 numbers × 2 bytes = 27,648 bytes, or **27 KiB per token**. That is [the published figure](https://sebastianraschka.com/llm-architecture-gallery/). DeepSeek-V3, which has a quarter of the weights, needs 68.6 KiB. But the notes in the other 69 layers add [about 222 MiB](https://arxiv.org/pdf/2611.40264) to every chat, however short. In chats of less than about 5,500 tokens, DeepSeek-V3 needs less.

[](#table-exam) takes the sentence from the start apart. It is about [Kimi Linear](https://arxiv.org/abs/2510.26692), a smaller model of the same family, so its numbers differ a little.

| The sentence | In plain words |
| --- | --- |
| KDA gated-delta state | A note of fixed size. Let it fade a little, rub out the old entry, write the new one |
| MLA absorbed-latent attention | Attention that reads straight from the short list each token left behind, without unpacking it first |
| with online softmax | The three running totals of FlashAttention, so no score has to be stored |
| MoE router + top-8 experts | Pick 8 small networks for this token and run only those |
| RMSNorms | Rescale the numbers, so that every layer gets them at the same size |
| even the KV cache append | Add this token’s entry to the cache, ready for the next word |

*Table: One program for one GPU, writing one word with a model of the Kimi family. {#table-exam}*

Usually the GPU runs hundreds of small programs for one word, with a short wait before each. One program saves the waits. It still has to fetch the weights.

Even the window from the start is back. The first two layers of [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) see only the last 128 tokens.

## Explain it to someone

Lilian Weng’s [test for having understood something](https://www.youtube.com/watch?v=un-SX0Egcb8&t=1805s) is being able to explain it to another person, with a reason for every step. So try each of these out loud before you open it.

<details class="qa"><summary>Why do RNNs forget?</summary><p>They have one note of fixed size, and they rewrite all of it at every word. Each time it goes through the same matrix and gets squashed, so old things fade. During training the blame for a mistake fades in the same way on its way back.</p></details>
<details class="qa"><summary>What did the LSTM change?</summary><p>It added a second note that is edited and not rewritten. If the keep gate is open and the add gate is shut, the note passes through a step unchanged. So both the memory and the blame can travel far.</p></details>
<details class="qa"><summary>When would you use a BiLSTM, and when can’t you?</summary><p>When the whole text is there and you want to understand it. You can’t when you are writing, because the second reader would have to start from words that don’t exist yet.</p></details>
<details class="qa"><summary>An LSTM could remember. Why was attention needed?</summary><p>Because the note is finished before the question is known. An LSTM of fixed size has to guess what will matter. Attention keeps every note and decides when it is asked.</p></details>
<details class="qa"><summary>What are the query, the key and the value?</summary><p>The key is a label on each past word, the value is what that word has to offer, and the query is what the current word is looking for. Compare the query with every key, turn the scores into shares, and take that share of each value.</p></details>
<details class="qa"><summary>Does FlashAttention make attention approximate, or linear?</summary><p>Neither. It gives the same answer with slightly more arithmetic. It works in tiles and keeps three running totals, so the big table is never stored. Twice the text still takes four times the sums.</p></details>
<details class="qa"><summary>What exactly is in a KV cache, and why is it safe to reuse?</summary><p>The key and the value of every past token, in every layer. It is safe because a token only looks to its left, so later words can’t change it. The query isn’t kept, because nobody needs it again.</p></details>
<details class="qa"><summary>A model has 2 trillion weights but writes quickly. How?</summary><p>It is a mixture of experts. Each token goes through only a few of the small networks, so it takes only a small part of the sums. One chat alone also fetches only their weights. Many chats together fetch nearly all of them, but they share the trip. All of them have to be in memory.</p></details>
<details class="qa"><summary>In what sense is linear attention an RNN?</summary><p>Without the softmax you can multiply keys and values first and add them up in one table of fixed size. That table is carried from word to word and updated at each one. That is a hidden state.</p></details>
<details class="qa"><summary>What does a looped transformer gain, and what does it not?</summary><p>It runs the same layers several times, so it can take more steps without storing more weights. It gains where one step needs the result of the last. It gains no knowledge, no speed and, without a trick, no room in the cache.</p></details>

## What this small test can’t say

- **It is mostly one task.** Reading numbers aloud is about looking things up. Tasks with more steps, like the trail of clues, may rank these models differently. And with 150,000 weights the gaps say little about models a million times larger.
- **We trained all the number readers with the same recipe.** We didn’t tune each one. Our RNN and LSTM are one bare layer, while the transformer has two blocks with an MLP in each. An LSTM put into those same blocks gets 95%, still behind the transformer. Most numbers are the average of three runs with different random starts (two for KDA, six for the experts), and the order of the five models was the same in every run. With four times as many steps, in one run each, the RNN gets 46%, the LSTM 97% and the transformer 99.9%. The smaller tests, such as the digits left in the note, are one run each too.
- **Our versions are for reading, not for speed.** The real FlashAttention, KDA and MoE code does the same sums with far more care.
- **Most numbers for large models are not ours.** They come from the papers and settings files we link to. The exception is GLM-5.4 with four passes. We ran that ourselves, on a copy squeezed to about 2 bits per number, and the full model may gain less.

## Run it yourself

[The notebook](/notebooks/rnn-to-moe.ipynb) has the code and the numbers for everything we measured here, except the test on GLM-5.4. For [](#fig-far) and [](#fig-used) it shows one run of each model, where this post has the average of three. Most of it ran on an A100 in under 40 minutes. Everything from “More checks” on ran on a CPU. The last part, “Is each comparison fair?”, has the runs behind [](#fig-book) and [](#fig-moe). You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/rnn-to-moe.ipynb). To learn the most from it, change something, and guess what will happen before you run it. Three to start with:

- Add Arabic (`ar`), which also says the ones before the tens. Do its lines cross?
- Give the LSTM a note twice as long. How much further does it get?
- Take the positions out of the transformer. Ours still got 56% right. Can you say why? (Think of what the first word is allowed to see, and what the tenth is.)

If you want to go further, these are the best explanations we found among about 400 talks:

- [Stanford’s CME 295, lecture 5](https://www.youtube.com/watch?v=25KIyaeI_Fg&t=567s), which builds FlashAttention step by step. The students ask the right questions.
- [Horace He, Making deep learning go brrrr](https://horace.io/brrr_intro.html), on fetching and computing.
- [Reiner Pope at the blackboard](https://www.youtube.com/watch?v=xmkSf5IS-zw&t=1333s), on why serving a model is like running a train timetable.
- [Jeremy Howard on LSTMs, ULMFiT and what is coming back](https://www.youtube.com/watch?v=dHBEQ-Ryo24&t=330s).
