---
title: "The code behind RNNs, transformers and loops"
description: "The big ideas behind chat models as a few lines of Python each, from the RNN to the mixed models of 2026. With a short video for each, for people who have never written code."
date: 2026-12-29T09:00:00Z
updated: 2026-12-31
topic: models
cover:
  idea: "One line of code at a time"
  motif: program
  ground: deep
tags: ["RNN", "LSTM", "attention", "transformer", "KV cache", "FlashAttention", "speculative decoding", "mixture of experts", "linear attention", "looped transformer", "hybrid attention", "Engram", "PyTorch", "Python", "video", "beginner"]
---

**By the end you can read the code behind the ideas of our main post, line by line, and say what each line does.** You need no experience with code. The main post, [RNNs, transformers, MoE and loops](/posts/2026/rnn-to-moe.html), says why each idea is there.

First a game: you are the computer, with pen and paper. You have a box called `note`, with a 0 in it. Three new numbers come, first 8, then 2, then 6. For each one, add up half of the note and half of the new number (`*` means times). That is the new note. Write it down: that is what `print` asks for.

```python
note = 0
for new in [8, 2, 6]:
    note = 0.5 * note + 0.5 * new
    print(note)
```

<details class="qa"><summary>What did it print?</summary><p>4.0, then 3.0, then 4.5. Half of 0 and half of 8 make 4. Half of that 4 and half of 2 make 3. Half of that 3 and half of 6 make 4.5.</p></details>

You have run a program. It is almost an **RNN**, the first kind of model with a memory in the main post: each new number is mixed into a note. (A **model** is a program that has learned its job from examples.)

**The quick way** is to play the 21 videos and skip the text. That takes 22 minutes. Two words to know first: a **token** is one piece of the text, here a digit, a word or a sign such as `en` for English, and the **tape** is the row of tokens so far. The voice is a computer’s, and all it says is on the screen too, so you can turn the sound off. [](#table-lines), near the end, has every idea in one line.

**The full way** has four parts of 10 to 20 minutes, with a stop after each of the first three. In every section, take a guess, play the video, then read the lines by their numbers.

There is nothing to install. The code is shorter than in [the notebook of the main post](/notebooks/rnn-to-moe.ipynb), with friendlier names. (A notebook is a page with text and boxes of code that you can run.) Both give the same numbers. The lines that start with “In the notebook” are for the day you open it, so skip them for now.

<h2 class="bare part">Part 1: Reading the code</h2>

Six short sections. After them you can read a small program.

## How to read a line of code

A program is a list of lines, and the computer runs them from the top down. These five show most of what you need for this post.

**Guess first.** Two of the lines say `print`, which means: write this on the screen. How many lines will appear there?

[](#video-read) runs the program one line at a time.

<figure class="figure video" id="video-read" data-video="rnn-to-moe-code/read">
<figcaption>We made this example up. Each box is a place where the computer keeps something, with its name on the front.</figcaption>
</figure>

```python numbered
cups = 3
cups = cups + 1
for name in ["Ada", "Bo"]:
    print(name, "has", cups)
print("done")
```

1. Put a 3 into a box called `cups`. Here `=` means “put this in”, and not “is the same as”.
2. The right side goes first: read the 3 in `cups`, and add 1. Then the 4 goes into the box, and the 3 is gone.
3. The square brackets hold a list, here two names. Take them one by one, and run the pushed-in line for each. This is a **loop**. Ada goes into the box `name` first, and Bo in the next round.
4. Print what is in `name`, then the word “has”, then what is in `cups`. In quotes, a word means itself. Without quotes, `name` and `cups` are the names of boxes.
5. This line isn’t pushed in, so it runs once, after the loop.

```text printed
Ada has 4
Bo has 4
done
```

Three lines appear, because line 4 ran twice. Both times it found the 4: reading a box doesn’t empty it.

The next sections use a few more signs. Don’t learn them now, you can come back to this table.

| In the code | In words |
| --- | --- |
| `f(x)` | `f` gets `x`, works on it and gives something back. Often `f` is a machine, one part of a model. |
| `row.append(5)` | The dot means “belongs to”. `append` belongs to `row`, and puts the 5 at its end. |
| `x[-1]` | The last thing in `x`. |
| `x[0:4]` | The first four things in `x`: places 0, 1, 2 and 3. Python, the language of this code, counts from 0. |
| `# say hello` | A remark for people. The computer skips it. |

**In the notebook:** the same signs, often several in one line.

**Say it:** work out the right side, then put the result into the box on the left.

## The whole program in six lines

A chat model writes one word at a time. Here our small model gets 427 as `4 2 7 en` (`en` for English) and writes it in words. The row so far is the **tape**, and each item on it is a **token**.

**Guess first.** It should write “four hundred twenty seven”, and a full stop when it is done. How many times do lines 3 to 6 run?

[](#video-whole) follows the first word slowly, and then goes faster.

<figure class="figure video" id="video-whole" data-video="rnn-to-moe-code/whole">
<figcaption>Real numbers from the trained transformer of the main post. In the lists, violet is above zero and blue is below.</figcaption>
</figure>

```python numbered
ids = [9, 7, 12, 2]          # 4 2 7 en
while ids[-1] != DOT:
    x = emb(torch.tensor(ids))
    x = body(x)
    scores = out(x[-1])
    ids.append(best(scores))
```

1. A computer can’t add up words, so each token gets a number: its place in the list of the 112 tokens the model knows. This number is its **id**, and the box `ids` holds the ids of the tape, here four. The `4` has the id 9.
2. Go round while the last number, `ids[-1]`, is not (`!=`) that of the full stop. `DOT` is 1, the id of the full stop.
3. `emb`, `body`, `out` and `best` are parts that were made before. The first, `emb`, turns each token into a list of 72 numbers. Together these lists are `x`. (`torch` is **PyTorch**, the free library that all our models are built with. `torch.tensor` only packs the numbers for it.)
4. `body` lets each list look back at the ones before it, and gives new lists back.
5. `out` turns the last list into 112 scores, one for each word.
6. `best` finds the word with the highest score. Its id goes onto the end of `ids`. Then back to line 2.

Lines 3 to 6 run five times: for four words and the full stop. This is `ids` at the end, and under it the same tokens in words:

```text printed
[9, 7, 12, 2, 42, 49, 97, 77, 1]
4 2 7 en four hundred twenty seven .
```

`emb` and `out` stay as they are in the whole post. Nearly everything new goes into one line, `x = body(x)`.

**In the notebook:** the loop is in `speak`, and `class LM` holds `emb`, `body` and `out`.

**Say it:** a chat model adds one word to the text, reads the text again, and adds the next.

## Words become numbers

The last section used a trained model. To become one, a model needs questions with the right answers, and all of it in numbers. These lines make that out of one example.

**Guess first.** The model has read only the `4`. Is it fair to ask what comes next?

[](#video-tape) builds the row of tokens and copies it twice.

<figure class="figure video" id="video-tape" data-video="rnn-to-moe-code/tape">
<figcaption>The real numbers, from the list of the 112 tokens our models know.</figcaption>
</figure>

```python numbered
asked = ["4", "2", "7", "en"]
answer = say(427, "en") + ["."]
words = asked + answer
ids = [ID[word] for word in words]
reads = ids[:-1]
wants = ids[1:]
wants[:3] = [-100, -100, -100]
```

1. Make the question, a list of four tokens: three digits and the language.
2. `say` is a small program that writes a number in words by fixed rules. We use it to make the right answers. The model has to find the rules by itself. The full stop behind the words means “done”.
3. Between two lists, `+` puts one behind the other, here and in line 2. That is the whole tape.
4. Look up the id of every word in `ID`, the list of all 112 tokens. (`ID` and `ids` are two boxes: `ids` has only the nine ids of this tape.) The outer brackets make a new list, one number for each word. The `4` becomes 9: its place, not its value. (Place 0 holds an empty token that we don’t need here, so the list in the video starts at 1.)
5. `[:-1]` means all but the last. This is what the model reads.
6. `[1:]` means from place 1 on. Counting starts at 0, so that is all but the first. Everything moves one place to the left, so under each token stands the one that comes next: the right answer.
7. `[:3]` means the first three. They become −100, a sign that says: don’t mark this answer.

```text printed
reads [9, 7, 12, 2, 42, 49, 97, 77]
wants [-100, -100, -100, 42, 49, 97, 77, 1]
```

Look at the fourth place. The model reads 2, which is `en`, and should want 42, which is “four”.

After the `4` it isn’t fair to ask, because any digit could follow, or a language. It is the same after the `2` and the `7`. So the first three don’t count.

**In the notebook:** `tape` does this for all 300,000 examples. There `reads` is `x`, and `wants` is `y`.

**Say it:** a text is its own test, because the right answer is always the next word.

## A machine is a table of numbers

Every model in this post is built mostly from one kind of part, a **machine**: a list of numbers goes in, and another list comes out. The numbers inside it, its **weights**, decide what comes out.

**Guess first.** Two numbers go into a machine. Can three come out?

[](#video-machine) works out every sum, with small numbers.

<figure class="figure video" id="video-machine" data-video="rnn-to-moe-code/machine">
<figcaption>We made these numbers up, to keep the sums easy. Only the random weights near the end are from a real new machine.</figcaption>
</figure>

```python numbered
x = torch.tensor([2., 1.])
w = torch.tensor([3., -1.])
print(x @ w)

layer = nn.Linear(2, 3)
print(layer(x).shape)
```

```text printed
tensor(5.)
torch.Size([3])
```

1. Make a list of two numbers, 2 and 1, and call it `x`. (`tensor` is PyTorch’s word for a list. The dot in `2.` allows decimals.)
2. Make a second list, 3 and −1. These are the weights.
3. `@` puts the two lists in pairs, multiplies each pair and adds up. 2 × 3 is 6, 1 × −1 is −1, and together that is 5. It is printed as `tensor(5.)`.
4. An empty line does nothing.
5. Build a machine and call it `layer`. (`nn` is PyTorch’s shelf of ready-made parts for models, and `Linear` is this kind of machine.) 2 numbers will go in and 3 come out. So it is a table of 3 rows with 2 weights each, all random at first.
6. Give `x` to the machine. Each row does what line 3 did, so three numbers come out. `.shape` tells how many there are: 3.

So yes, three can come out: one for each row. (Each row also adds one more weight of its own at the end, which the video leaves out.) A machine that takes 72 numbers and gives 72 back has 72 rows of 72 weights, so more than 5,000.

**In the notebook:** it is `nn.Linear` there too, in every model.

**Say it:** a machine multiplies what it gets by its weights and adds up, once for each number that it gives back.

## The model in ten lines

A model has three parts: a table that turns tokens into lists of numbers, a body that remembers, and a machine that gives the scores. These lines put them together.

**Guess first.** Four lists go into the body, one for each token. How many come out?

[](#video-model) builds the model, then sends `4 2 7 en` through it.

<figure class="figure video" id="video-model" data-video="rnn-to-moe-code/model">
<figcaption>Real numbers from the trained transformer of the main post: the first 6 of the 72 for each token, and 6 of the 112 scores.</figcaption>
</figure>

```python numbered
class Model(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.emb = nn.Embedding(112, 72)
        self.body = body
        self.out = nn.Linear(72, 112)
    def forward(self, ids):
        x = self.emb(ids)
        x = self.body(x)
        return self.out(x)
```

1. `class` starts a plan, like the plan of a house, and `Model` is its name. (`nn.Module` says that it is a plan for a PyTorch model.) Nothing runs yet.
2. `def` gives the pushed-in lines under it a name, so that they can run later. What goes in stands in the brackets. The lines called `__init__` run once, when we build a model with `Model(body)`. `self` means “this model”.
3. A fixed phrase that PyTorch asks for. Skip it.
4. Make the table: 112 rows, one for each token, with 72 weights in each. Nothing is multiplied here: a token only takes out its own row.
5. Plug in the body that we handed over.
6. Make the machine: 72 numbers go in, 112 scores come out.
7. The lines called `forward` run whenever we use the model. The ids of the tokens go in.
8. Take the row of each token from the table. That makes `x`, four lists of 72.
9. Send `x` through the body. What comes back is the new `x`.
10. Turn each list into 112 scores and hand them back.

Four lists go in and four of the same size come out, so we can swap the body and leave the rest. (One thing has to fit the body: the length of the lists. The RNN has lists of 220 numbers, so there the 72 in lines 4 and 6 is a 220.)

To write a word, we need only the last scores: “four” has 17.7, “forty” 7.8. That is why the six lines sent only the last list to `out`. Here all four go, because training checks many places at once.

**In the notebook:** `class LM`. There `ids` is called `x`, and lines 8 to 10 are one line.

**Say it:** a table on the way in, a machine on the way out, and in between a part that you can change.

## How the weights learn

A new machine has random weights, so its answers are nonsense. Good weights come from trying, missing and repairing. Here is that with one weight. It should turn 3 into 6, so the right weight is 2, but it starts with 1.

**Guess first.** The first round moves the weight from 1 to 1.9. Will the next move be bigger, smaller or the same?

[](#video-learn) goes through all four rounds.

<figure class="figure video" id="video-learn" data-video="rnn-to-moe-code/learn">
<figcaption>A made-up machine with one weight. The numbers are what the code really works out.</figcaption>
</figure>

```python numbered
w = 1.0
for step in range(4):
    out = 3 * w
    miss = out - 6
    blame = 2 * miss * 3
    w = w - 0.05 * blame
    print(round(blame, 3), round(w, 4))
```

1. Start with a wrong weight.
2. Run the pushed-in lines four times. `range(4)` stands for the numbers 0, 1, 2 and 3. They go into the box `step`, and we don’t use them.
3. Try: 3 times the weight comes out.
4. See how far that is from 6. The first time it is 3 − 6 = −3.
5. Work out the **blame**. The first time it is 2 × −3 × 3 = −18. The minus says that the weight is too low, and a large number says that moving the weight helps a lot. (The 3 at the end is there because the weight is multiplied by 3. The 2 comes from a rule of maths. It isn’t the right weight, and you can skip it.)
6. Go against the blame, but only by a small part of it: 0.05 × 18 is 0.9. Taking away a minus means adding, so 1 becomes 1.9.
7. Print the blame and the new weight, rounded to 3 and to 4 places after the point.

```text printed
-18.0 1.9
-1.8 1.99
-0.18 1.999
-0.018 1.9999
```

The moves get smaller, because a smaller miss gives a smaller blame.

A model has far too many weights to do this by hand. PyTorch works out the blame of each one for us.

<details class="numbers"><summary>The same with PyTorch</summary>

```python numbered
w = torch.tensor(1.0, requires_grad=True)
opt = torch.optim.SGD([w], lr=0.05)
for step in range(4):
    loss = (3 * w - 6) ** 2
    opt.zero_grad()
    loss.backward()
    opt.step()
    print(round(w.item(), 4))
```

```text printed
1.9
1.99
1.999
1.9999
```

1. Start with the same wrong weight. `requires_grad=True` asks PyTorch to work out its blame.
2. `opt` is a helper that will turn the weight. It knows the weight and the 0.05, called `lr` here. (`SGD` is the name of this way of turning.)
3. Go round four times.
4. Try, and work out the **loss**: the miss times itself (`** 2`). It is one number for how wrong the answer is.
5. Wipe away the old blame.
6. Work out the new blame for every weight.
7. Turn every weight a little.
8. Print the new weight. `.item()` takes the plain number out of its PyTorch wrapping.

</details>

Our models have about 150,000 weights. Training turns them 3,000 times, each time after 256 examples like our 427.

**In the notebook:** `fit`. There the model gets `reads`, and the miss is big when the right word in `wants` gets a low score.

**Say it:** try, see how far off you are, and turn every weight a little the way that would have helped.

<h2 class="bare">First stop</h2>

You can now read a small program, and you have seen every part of a model except its body. You can stop here today. Try these three out loud before you open them.

<details class="qa"><summary>The <code>4</code> becomes the number 9. Does the model think that a 4 is a 9?</summary><p>No. The 9 is only its place in the list, like a seat number. What the model works with is row 9 of the table, a list of 72 numbers.</p></details>
<details class="qa"><summary>In <code>class Model</code>, what runs once and what runs every time?</summary><p><code>__init__</code> runs once, when the model is built, and sets out its parts. <code>forward</code> runs every time the model is used.</p></details>
<details class="qa"><summary>Who tells the model what its weights should be?</summary><p>Nobody. Training only shows it the right words. Each miss gives every weight its blame, and every weight is turned a little against it, thousands of times.</p></details>

<h2 class="bare part">Part 2: What to keep of the past</h2>

In this part only one line of the program changes: `x = body(x)`. The body decides what the model keeps of the tokens it has read.

## A window keeps four tokens

The simplest way is to look at the last four tokens and forget the rest. We call this `body` the **window**.

**Guess first.** The tape says `4 2 7 en four hundred`, and the next word should be “twenty”. Can a window of four tokens know that?

[](#video-window) slides the window along this tape.

<figure class="figure video" id="video-window" data-video="rnn-to-moe-code/window">
<figcaption>The first 2 of the 96 numbers of each token, from the trained window of the main post. The words that it picks are real too.</figcaption>
</figure>

```python numbered
blank = torch.zeros(3, 96)
x = torch.cat([blank, x])
result = []
for t in range(3, len(x)):
    last4 = x[t-3 : t+1]
    result.append(net(last4.flatten()))
```

1. Make three blanks: 3 lists of 96 zeros. (Here, every token is a list of 96 numbers.)
2. Put them in front of the tokens, so that the first token has three places before it too.
3. Start an empty pile for the results.
4. Go from place 3 to the last one, and call the place `t`. Python counts from 0, so place 3 is the first real token. (`len(x)` counts the places: 9 here. `range` starts at 3 and stops in front of the 9.)
5. Cut out four places: `t` and the three before it. The cut ends in front of `t+1`.
6. `flatten` lays the four lists end to end: 4 × 96 = 384 numbers. `net`, a small network of two machines, turns them into one list of 96. That goes onto the pile.

The last step of the program, `out` and then `best`, makes a word from the last result:

```text printed
seventy
```

No, it can’t know. The 2 is outside the window, and no training can bring it back. The model can only guess. It shares out 100% among all 112 tokens, and “seventy” gets 11.9%, “twenty” 11.2% and “ninety” 10.4%. A longer window would only move the edge.

**In the notebook:** `class Window`. It cuts out all the fours at once.

**Say it:** the window reads through a slot four tokens wide, and what has slid past the slot is lost.

## The RNN writes one note again and again

The window forgets everything but its last four tokens. An **RNN** carries a **note** instead: one list of 220 numbers, written again after every token.

**Guess first.** The note has 220 places. How many does it have after reading ten times as much text?

[](#video-rnn) goes round the loop once for each token.

<figure class="figure video" id="video-rnn" data-video="rnn-to-moe-code/rnn">
<figcaption>These are the first 4 of the 220 numbers, from the trained RNN of the main post.</figcaption>
</figure>

```python numbered
note = torch.zeros(220)
notes = []
for token in x:
    a = from_token(token)
    b = from_note(note)
    note = torch.tanh(a + b)
    notes.append(note)
```

1. Start with a blank note: 220 zeros.
2. Start an empty pile, for a copy of every note.
3. Take the tokens of `x` one by one, and run lines 4 to 7 for each.
4. The first machine turns the token into 220 numbers.
5. The second machine turns the old note into 220 numbers. (Even a blank note gives small numbers, because each row of a machine adds one more weight at the end.)
6. Add the two lists, number by number. `tanh` squashes each sum to between −1 and 1, so the note can’t grow without end. This is the new note, and it takes the place of the old one.
7. Put a copy of it on the pile. The pile is what `body` gives back, one list for each token. The RNN itself never reads it again.

The note still has 220 places, however long the text is. But what came early fades in it. Try the same loop with a note of one number, which reads a 1, then three zeros:

```python
note = 0.0
for token in [1, 0, 0, 0]:
    note = tanh(token + 0.5 * note)
    print(round(note, 2))
```

```text printed
0.76
0.36
0.18
0.09
```

`tanh` squashes the 1 to 0.76. The `0.5` stands in for the second machine: only half of the old note is taken along. So after three more tokens, 0.09 is left. That is how an RNN forgets: each time it writes a new note, the old things in it get weaker.

**In the notebook:** `class RNN`. There the note is called `h`, and the two machines are `self.inp` and `self.mem`.

**Say it:** an RNN works the new word and its old note into one new note, and throws the old one away.

## The LSTM edits its note

The RNN writes its whole note again at every token, so what came early fades. An **LSTM** uses a pencil: it rubs out a little, writes in a little, and leaves the rest alone.

**Guess first.** You rub out one number in your notes, and cover another with your hand. Which one can you still use later?

[](#video-lstm) follows one place of the note through all nine lines.

<figure class="figure video" id="video-lstm" data-video="rnn-to-moe-code/lstm">
<figcaption>One round of the loop, with made-up numbers. The place we follow holds 0.50 and ends at 1.03, as in the main post.</figcaption>
</figure>

```python numbered
note = shown = torch.zeros(124)
for token in x:
    a = from_token(token)
    b = from_shown(shown)
    add, keep, new, show = (a + b).chunk(4)
    add, keep = sigmoid(add), sigmoid(keep)
    new, show = tanh(new), sigmoid(show)
    note = keep * note + add * new
    shown = show * tanh(note)
```

1. Start with two lists of 124 zeros: the `note`, and `shown`, a copy for the rest of the model.
2. Take the tokens one by one, and run lines 3 to 9 for each.
3. The first machine turns the token into 4 × 124 numbers, four for each place of the note.
4. The second machine does the same with the copy from the round before.
5. Add the two lists. `chunk(4)` cuts the sum into four lists of 124: `add`, `keep`, `new` and `show`. (With commas, one line fills several boxes, in this order.)
6. `sigmoid` squashes every number to between 0 and 1. Now `add` and `keep` are **gates**. A gate works like a door: at 0 it is shut, at 1 it is open. In the video, the grey part is the door.
7. `tanh` squashes `new` to between −1 and 1. It is a value, something to write down. `show` becomes the third gate.
8. Edit the note. `keep * note` is what stays of the old, and `add * new` is what is written in. (Between two lists, `*` multiplies place by place and gives a list back. `@` goes one step further: it adds the results up to one number.)
9. Make a new copy. `tanh` squashes it, and `show` covers part of it. The note stays as it is. (`show` is the gate, `shown` is the copy. Each copy also goes onto a pile, as in the RNN. We left that line out.)

Here is line 8 for one place, with the numbers from the video:

```python
note, new = 0.50, 0.90
keep, add = 0.98, 0.6
note = keep * note + add * new
print(round(note, 2))
```

```text printed
1.03
```

That is 0.49 from the old and 0.54 from the new. Line 9 squashes a copy of the 1.03 to 0.77, and with `show` at 0.5, half of it goes out: 0.39. That is what the last step sees when it picks the word.

You can still use the number under your hand. `show` only covers it. What `keep` rubs out is gone.

**In the notebook:** `class LSTM`. There the note is called `c`, the copy is `h`, and the two machines are `self.inp` and `self.mem`.

**Say it:** what an LSTM rubs out is lost, and what it covers can come back.

<details class="numbers"><summary>Two readers, one from each end (BiLSTM)</summary>

A **BiLSTM** has a second reader, who starts at the end of the text. Here `x` is 4, 2, 7, and `read` stands in for an LSTM: its note is the sum of the digits it has seen.

```python numbered
left = read(x)
right = read(x.flip(0)).flip(0)
both = torch.cat([left, right], 1)
```

1. One reader goes from left to right, and leaves a note at every digit.
2. `flip(0)` turns the row round, so the other reader starts at the 7. The second `flip(0)` turns its notes back.
3. Lay the two notes for each digit side by side. (That is what the `1` asks for. Without it, `cat` puts one list behind the other.)

This is `both`, one row for each digit.

```text printed
tensor([[ 4., 13.],
        [ 6.,  9.],
        [13.,  7.]])
```

Take the middle row, at the 2. The left reader has seen 4 and 2, so its note is 6. The right reader has seen 7 and 2, so its note is 9. A last step uses both.

A model that writes can’t work like this, because the end of its text isn’t there yet.

</details>

## Attention looks things up

A note has to choose what to keep before anyone asks. **Attention** keeps a **card** for every token instead, with a **label** to find it by and **contents** to take from it.

The model has written `four hundred twenty`. Now it needs the third digit of 427, and these numbers are ready. (We show only the cards of the three digits.)

```python
request = torch.tensor([1., 3., 7.])
labels = torch.tensor([[1., 0., 0.],
                       [0., 1., 0.],
                       [0., 0., 1.]])
contents = torch.tensor([4., 2., 7.])
```

The **request** says how much it wants the first digit, the second and the third. Each row of `labels` is for one card. `[0., 0., 1.]` means “the third digit”, and that card’s contents are the 7.

**Guess first.** The three cards fit the request with 1, 3 and 7 points. How much of the answer comes from the best one: two thirds, or nearly all?

[](#video-attend) shows the lookup.

<figure class="figure video" id="video-attend" data-video="rnn-to-moe-code/attend">
<figcaption>The request, the labels and the contents are made up, as in the main post.</figcaption>
</figure>

```python numbered
scores = labels @ request
shares = scores.softmax(0)
mix = shares @ contents
```

1. Compare the request with each label. `@` multiplies in pairs and adds up. For the third card that is 1×0 + 3×0 + 7×1 = 7. (This 7 comes from the request. By chance it is the same as the digit on the card.) Out comes one **score** for each card.
2. `softmax` turns the scores into **shares**, which add up to 100%. A higher score gets a much bigger share. (The number in its brackets says which way to go through a table. You can skip it.)
3. Take that share of each card’s contents, and add up.

The three boxes now hold:

```text printed
tensor([1., 3., 7.])
tensor([0.0024, 0.0179, 0.9796])
tensor(6.9030)
```

Nearly all: the third share is 0.9796, which is 98.0%. The mix is 6.90, so close to 7 that the next word is “seven”. (In a real model, contents are a list of numbers that means “this was a 7”.)

A score says how well a label fits, and can be any number. A share says how much we take.

| Our word | Its usual name |
| --- | --- |
| request | query |
| label | key |
| contents | value |

Real models make all three with machines.

**In the notebook:** `def attend`, where the three are called `q`, `k` and `v`.

**Say it:** hold your question against every label, and take most from the card that fits best.

## No looking ahead

When a model learns, the whole answer is already on the tape. At `twenty` it should guess the next word, but attention could look at the `seven` beside it and copy it. So we hide every token that comes later.

**Guess first.** In the last lookup, even a low score of 1 got a small share. Which score gives a share of exactly 0?

[](#video-past) starts with a small table and ends with a real one.

<figure class="figure video" id="video-past" data-video="rnn-to-moe-code/past">
<figcaption>The small table is made up. The large one is real, for 427, from a trained LSTM that also keeps a card for every token. Its shares are rounded, so some rows add up to 99. Some differ by a few points from the chart in the main post.</figcaption>
</figure>

```python numbered
scores = torch.tensor([[2., 1., 3.],
                       [1., 2., 1.],
                       [3., 1., 2.]])
later = torch.ones(3, 3).triu(1).bool()
scores[later] = -torch.inf
shares = scores.softmax(-1)
```

1. The first token asks: its scores for the first, the second and the third token. The highest, 3, is for a token that comes later.
2. The second token asks.
3. The third token asks.
4. Make a table that says where the asked token comes later. `ones(3, 3)` is a table of the same size, full of ones. `triu(1)` keeps the three ones in the top right corner and makes the rest 0. `bool()` turns each 1 into yes and each 0 into no.
5. Wherever `later` says yes, the score becomes minus infinity, which is lower than any number.
6. Turn each row of scores into shares.

Now `shares` holds this:

```text printed
tensor([[1.0000, 0.0000, 0.0000],
        [0.2689, 0.7311, 0.0000],
        [0.6652, 0.0900, 0.2447]])
```

Minus infinity does it. Any ordinary score leaves a trace, even 0 or −5. In the real table, `hundred` takes 55% from the 2, and the model writes `twenty`. Then `twenty` takes 50% from the 7, and it writes `seven`.

**In the notebook:** `def past`. Its table is the other way round, with a yes where a token may look.

**Say it:** cover the words to the right, or the model copies the answer and learns nothing.

## One layer of a transformer

A transformer has no note. A **layer** does two things for every token instead: **look** (the attention of the last two sections) and **think** (a small network).

**Guess first.** Our model has two layers. Would it already say “four” for 427 after the first one?

[](#video-layer) takes the four lists of `4 2 7 en` through both layers.

<figure class="figure video" id="video-layer" data-video="rnn-to-moe-code/layer">
<figcaption>Real numbers from the transformer of the main post: 3 of the 72 in each list, rounded, so two sums near the end are off by 0.1. A thicker line means a bigger share.</figcaption>
</figure>

```python numbered
x = emb(ids) + place[:4]
for norm1, look, norm2, think in layers:
    x = x + look(norm1(x))
    x = x + think(norm2(x))
scores = out(norm(x[-1]))
```

1. `emb` gives each token its list. A 4 gets the same list wherever it stands, so `place[:4]` holds one more list for each of the first four places. Add the two.
2. Take the layers one by one, and give the four parts of each a name.
3. The inner brackets go first: `norm1` brings each list to a common size, so that none has much bigger numbers than the others. In `look`, every token makes its own request, label and contents, and takes a mix from itself and the tokens at its left. What it found is added to `x`.
4. `norm2` does the same as `norm1`. `think` sends each list through the small network, alone. That is added too.
5. `x[-1]` is the last list, the one of `en`. `norm` brings it to the common size once more, and `out` turns it into a score for every word. (`emb` and `out` are the parts around the body, as before.)

No: after the first layer it would say “six”, with a share of 30%. After the second it says “four”, with 100%. (`softmax` has turned the scores of the words into shares here, as it does with cards.)

Each look is really four small looks side by side, called **heads**.

**In the notebook:** `class Block` is one layer (`attn` is our `look`, `mlp` our `think`), and `class GPT` runs them all.

**Say it:** in every layer a token first asks around, then thinks for itself, and both times it adds to what it had.

<h2 class="bare">Second stop</h2>

You have come from a window of four tokens to the layer that today’s chat models are built from. This is a good place to stop. First try these three out loud.

<details class="qa"><summary>The window, the RNN and attention: what does each of them keep?</summary><p>The window keeps the last four tokens. The RNN keeps one note and writes it again at every token, so old things fade. Attention keeps a card for every token. Nothing fades, but the pile grows with the text.</p></details>
<details class="qa"><summary>In the LSTM, what is the difference between <code>keep</code> and <code>show</code>?</summary><p><code>keep</code> works on the note, and what it rubs out is gone. <code>show</code> works on the copy, and what it covers can be shown at a later token.</p></details>
<details class="qa"><summary>In a layer, which part can bring in something from another token: look or think?</summary><p>Only the look. It mixes the list of a token with the lists at its left. The small network that thinks gets one list at a time, and never sees the others.</p></details>

<h2 class="bare part">Part 3: Making it cheaper</h2>

The transformer works. The next four pieces of code save work, memory or waiting.

## The KV cache keeps the cards

To write one word, the model works through the whole tape. For the next word it would do all of that again, although the cards of the old tokens come out the same every time. So we keep the cards, on two piles.

**Guess first.** The model reads `4 2 7 en` and writes `four hundred twenty seven .` Without the piles, 4 tokens go through it for the first word, then 5, 6, 7 and 8. That is 30 in all. How many with them?

[](#video-cache) fills the piles, looks something up in them, and counts.

<figure class="figure video" id="video-cache" data-video="rnn-to-moe-code/cache">
<figcaption>Real numbers from our LSTM with attention: the first 3 of the 102 in each list. The shares are rounded, so here they add up to 99%. The counts at the end are from our transformer.</figcaption>
</figure>

```python numbered
labels, contents = [], []

def look(new):
    request, label, content = make(new)
    labels.append(label)
    contents.append(content)
    scores = torch.stack(labels) @ request
    shares = scores.softmax(0)
    return shares @ torch.stack(contents)
```

1. Start two empty piles, one for labels and one for contents.
2. An empty line.
3. `def` gives the pushed-in lines a name, `look`, so that we can run them whenever we want. What goes in is called `new`: the newest token, as a list of numbers.
4. Three machines, together called `make`, turn it into a request, a label and contents.
5. `append` puts something at the end. The label goes onto its pile.
6. The contents go onto the other pile. (`content` is what one token has, `contents` is the pile.)
7. Compare the request with every label on the pile, old and new. Each label gets a score. (`torch.stack` makes one table of a pile.)
8. Turn the scores into shares that add up to 100%.
9. Take that share of each card’s contents and add up. `return` says what comes back from `look`: this mix.

The answer is 8: the four tokens of the question, then each of the four words, once. Without the piles it is 4 + 5 + 6 + 7 + 8 = 30, and the words come out the same.

This is the **KV cache**: K for key and V for value, the usual names of label and contents. A cache is a store. This one takes memory, because the piles grow with every word.

**In the notebook:** `class Attn`. There the piles are `cache['k']` and `cache['v']`, and `torch.cat` adds the new card.

**Say it:** work each word out once, keep its card, and from then on look the card up.

## FlashAttention keeps two totals

In a long text, every word gives a score to every word before it. For 16,384 tokens, the plain way needs 8.6 GB of memory for all these scores and their shares. And all we wanted was the mix, which is an average.

**Guess first.** People come out of a cinema one by one. You want their average height, and you can’t line them up. What do you have to remember?

[](#video-flash) works out one mix like that. One word looks back at three others.

<figure class="figure video" id="video-flash" data-video="rnn-to-moe-code/flash">
<figcaption>The scores and the heights are made up, and the heights have no unit. A part of a person is fine here, so 2.72 people is no mistake. We calculate with more digits than we show. The 8.6 GB and 17 MB are measured, on one layer of attention.</figcaption>
</figure>

```python numbered
scores = [1, 3, 2]
heights = [10, 20, 30]
top, bottom = 0, 0
for score, height in zip(scores, heights):
    people = exp(score)
    top = top + people * height
    bottom = bottom + people
print(top / bottom)
```

1. The scores that our word gives to three others.
2. The contents of those three, one number each. We call them heights.
3. Start two totals at zero.
4. `zip` pairs the two lists: 1 with 10, 3 with 20, 2 with 30. Take one pair at a time, and run lines 5 to 7 for it.
5. `exp` turns the score into a number of people. It multiplies a fixed number, about 2.7183, by itself, as many times as the score says. So a 3 gives 2.7183 × 2.7183 × 2.7183 = 20.09 people.
6. People times height is what the whole group adds to `top`.
7. Add the people to `bottom`. Now nobody needs this score any more.
8. Divide once, at the end, and print the average.

```text printed
21.546978978844177
```

Two totals are enough. The average is exactly the mix that `softmax` gives, because `softmax` counts people too: a share is the people of one group, divided by all the people.

FlashAttention does this for all words, and each word has its own two totals. It works out a small block of scores, adds it to the totals and forgets it. The memory goes from 8.6 GB down to 17 MB, 500 times less.

<details class="numbers"><summary>What if a score is very high?</summary>

With a score of 1,000, `exp` gives a number too big for a computer. So the real code also remembers the best score so far, and counts every group compared with that one. When a better score comes, it first shrinks both totals.

```python
top, bottom, best = 0, 0, -inf
for score, height in zip(scores, heights):
    new = max(best, score)
    shrink = exp(best - new)
    people = exp(score - new)
    top = top * shrink + people * height
    bottom = bottom * shrink + people
    best = new
print(top / bottom)
```

```text printed
21.54697897884417
```

`-inf` is minus infinity, lower than any score. `max` takes the larger of two numbers, so `new` is the best score with this one counted in. If the best score didn’t change, `shrink` is 1 and the totals stay as they are. Both totals shrink equally, so the average stays the same. (Only the last digit differs, because a computer rounds.)

</details>

Don’t mix this up with the KV cache. The cache **keeps** cards, because every later word needs them. FlashAttention **forgets** scores, because each is needed once.

**In the notebook:** `tiled`. There the totals are `top` and `bot`, and the best score so far is `big`.

**Say it:** for an average you don’t need the crowd, only a sum and a count.

## A small model guesses ahead

The big model has to run once for every word, and each run, a **trip**, takes time. So a small, quick model guesses the next few words, and the big one checks them all in one trip.

**Guess first.** The small model guesses four words, and the third one is wrong. How many new words can we keep?

[](#video-guess) shows a real trip, in the middle of writing 3,869,010. The tape already ends with “three million eight hundred sixty”.

<figure class="figure video" id="video-guess" data-video="rnn-to-moe-code/guess">
<figcaption>Real guesses and real answers. Our LSTM plays the small model and our transformer the big one, though they are about the same size. Real guessers are far smaller.</figcaption>
</figure>

```python numbered
guess = small_writes(ids, 4)
right = big_checks(ids + guess)
ok = 0
while ok < 4 and guess[ok] == right[ok]:
    ok = ok + 1
ids = ids + right[:ok + 1]
```

1. The small model reads the tape, `ids`, and writes four more words.
2. The big model reads the tape and the guesses in one trip. It gives scores after every token, but until now we used only the last ones. Here we take its word after “sixty” and after each guess. So `right` has five words, one more than `guess`.
3. `ok` counts the guesses that were right. It starts at 0.
4. Go on while `ok` is smaller than 4 (that is what `<` means) and the next guess is the same as the big model’s word. (`==` asks if two things are the same. Python counts from 0, so `guess[0]` is the first guess.)
5. That guess was right, so `ok` goes up by 1. Back to line 4.
6. Put the first `ok + 1` words of `right` at the end of the tape. Here `ok` is 2, so that is three words.

```text printed
guessed: nine thousand one hundred
checked: nine thousand ten hundred ten
2 were right. Now it says: three million eight hundred sixty nine thousand ten
```

We keep three: the two right guesses, and “ten” from the big model. “Ten” is safe, because every word before it was right. What the big model said after the wrong “one” isn’t safe, so we throw it away.

To write 300 numbers, our big model alone makes 3,906 trips. With the guesses it makes 980, and every word is the same.

**In the notebook:** `guess_and_check`. There `right` is called `best`. The usual name for the idea is **speculative decoding**.

**Say it:** the small model may guess what it likes, because the big model has the last word on everything.

## Only one expert works

The “think” part, a small network, holds most of a transformer’s weights, and every token uses all of them. A **mixture of experts**, or **MoE**, has many such networks, the **experts**. Ours has eight. A machine called the **router** sends each token to one of them.

**Guess first.** Only one of the eight works for a token. So can we leave the other seven out of memory?

[](#video-experts) follows the 7 through the lines, and then the next token.

<figure class="figure video" id="video-experts" data-video="rnn-to-moe-code/experts">
<figcaption>All numbers are made up. The 40% and the 37% are those of the main post.</figcaption>
</figure>

```python numbered
after = []
for token in x:
    shares = router(token).softmax(0)
    who = shares.argmax()
    found = experts[who](token)
    found = shares[who] * found
    after.append(token + found)
```

1. Start an empty pile for the results.
2. Take the tokens one by one, and run lines 3 to 7 for each.
3. The router turns the token’s list into eight scores, and `softmax` turns those into eight shares that add up to 100%.
4. `argmax` gives the place of the biggest share, not the share. (The experts have the numbers 0 to 7, because Python counts from 0.)
5. `experts[who]` picks the expert at that place, and `(token)` hands it the token’s list. An answer comes out.
6. Multiply the answer by the share of its expert. In the video that is 40%, so every number times 0.40. If the answer helped, training turns the 40% up. That is how the router learns.
7. Add the answer to the token’s own list, and put the sum on the pile.

No, all eight have to stay, because the next token may need any of them. So an MoE stores much more than it uses for a token. That is the gain: more weights can hold more of what training teaches, and the work for each token stays about the same. [DeepSeek-V3](https://arxiv.org/abs/2412.19437) has 256 experts in most of its layers and picks 8 of them for each token. It stores 671 billion weights, and a token uses 37 billion.

**In the notebook:** `class MoE`. There, each expert works on all its tokens at once.

**Say it:** a model with experts owns eight small networks, and each word borrows one.

<h2 class="bare">Third stop</h2>

Those were four ways to save work, memory or waiting: keep the cards, forget the scores, guess ahead, and run only one expert. You can stop here today. First try these three out loud.

<details class="qa"><summary>The KV cache doesn’t work the old words out again. Does a new word still look at them?</summary><p>Yes, at every one of them. Its request is compared with all the labels on the pile, and the mix is made from all the contents. What is saved is the old words’ own work: they don’t make their cards, look back or think again.</p></details>
<details class="qa"><summary>A small model guesses ahead, and most of its guesses are wrong. Do we get worse words?</summary><p>No. The big model checks every guess, and puts its own word in place of the first wrong one. Bad guesses only save fewer trips.</p></details>
<details class="qa"><summary>Three of these four ideas leave the answer as it was. Which one doesn’t?</summary><p>The experts. The cache, the two totals and the checked guesses give what the plain way gives, apart from rounding. A model with experts is another model, with other weights.</p></details>

<h2 class="bare part">Part 4: The old ideas come back</h2>

The newest models go back to old ideas: a memory that never grows, and a piece of code that runs again. Then they mix the old with the new, and look up what they know by heart.

## One sheet that never grows

The pile of cards grows with every token. Could one sheet of a fixed size do its work? Ours has two **pigeonholes**, places for one number each. We read 425, and the sheet already holds the 4 (hundreds) and the 2 (tens).

**Guess first.** Now the 5 arrives, and both places are taken. Can we still write it on the sheet, and get it back later?

[](#video-sheet) first tries it by only adding, which goes wrong. Then it runs our five lines.

<figure class="figure video" id="video-sheet" data-video="rnn-to-moe-code/sheet">
<figcaption>A made-up example, with the same numbers as in the main post.</figcaption>
</figure>

```python numbered
sheet = torch.tensor([4., 2.])
label = torch.tensor([0.6, 0.8])
old = label @ sheet
sheet = sheet + label * (5 - old)
print(sheet, label @ sheet)
```

1. The sheet holds a 4 and a 2. (`torch.tensor` packs them into a list for PyTorch.)
2. The label of the 5 means “ones”, and uses a bit of both places. (Why 0.6 and 0.8? Because 0.6 × 0.6 + 0.8 × 0.8 = 1. So what we add under this label comes back whole.)
3. Ask what the sheet says under this label now. `@` multiplies in pairs and adds up: 0.6 × 4 + 0.8 × 2 = 4. Nobody wrote a 4 under this label. It comes from both older digits together. (That it is the 4 of the hundreds again is chance.)
4. We want 5 there, so `5 - old` is 1. Add 1 × the label. The sheet now holds 4.6 and 2.8.
5. Print the sheet, and ask again: 0.6 × 4.6 + 0.8 × 2.8 = 5.

```text printed
tensor([4.6000, 2.8000]) tensor(5.)
```

Yes, the 5 comes back. But the older digits are now a little off, 4.6 and 2.8 where 4 and 2 were.

One sheet in place of the cards is called **linear attention**. Writing only the difference is the **delta rule**. Together they are the heart of **Kimi Delta Attention** (KDA), a part of Kimi K3, a large chat model of 2026.

**In the notebook:** `class KDA`. There the sheet is called `M`, and all of it also fades a little at each token.

**Say it:** when the sheet is full, look at what it says first, and write only the difference.

## The same layer again

Some questions need one step after the other: the answer to one clue is the question for the next. The first half of this code follows such a trail. In the second half a **looped transformer** does the same with a layer.

**Guess first.** If the text goes through a layer four times, how many layers of weights do we have to store?

[](#video-loop) follows the clues, and then sends four lists round and round.

<figure class="figure video" id="video-loop" data-video="rnn-to-moe-code/loop">
<figcaption>The clues are made up. The lists are real: 3 of the 72 numbers for each token, from the looped model of the main post.</figcaption>
</figure>

```python numbered
clue = {"fox": "owl", "owl": "bee",
        "bee": "cat"}
at = "fox"
for step in range(3):
    at = clue[at]
    print(at)

for layer in layers * 4:
    x = layer(x)
```

1. `clue` is a list of pairs, called a **dict**. Look up the word before the `:` and you get the word after it.
2. The same list goes on here, and `}` ends it.
3. The box `at` says where we are. We start at fox.
4. Run lines 5 and 6 three times. `step` only counts the rounds.
5. Look up the word in `at`, and put the answer back into `at`. The old word is gone.
6. Print what is in the box now: owl, then bee, then cat.
7. An empty line, to keep the two halves apart.
8. `layers` holds one layer. `* 4` puts it in the row four times. It is the same one each time, not four different ones.
9. `x` holds the four lists of `4 2 7 en`. They go into the layer, which looks and then thinks, and what comes out is the new `x`. It is line 5 again, with a layer in place of the clues.

One layer, however often it runs. Our looped model has 83,848 weights, and our transformer with two layers has 146,704.

In the main post, a model that runs its one layer once writes 81% of the numbers completely right. Trained to run it twice, it gets 99%, with twice the work and no extra weights. A loop adds steps to think, but no facts.

**In the notebook:** `class GPT`, built as `GPT(d, 1, 4)`: one layer, four rounds. The main post calls a round a **pass**.

**Say it:** when one step isn’t enough, a looped model asks the same layer again, and starts from its last answer.

## Three sheets, then one pile

A sheet never grows, but it gets blurry. Cards stay exact, but their pile grows. A **hybrid** is a model with both, in different layers. Here is the plan of a real one, Qwen4-35B-A3B from December 2026, and the memory it needs for a text. (35B-A3B stands for 35 billion weights, of which about 3 billion work on each token.)

**Guess first.** For a text of 1,000 tokens, which takes less memory: the hybrid, or the same model with cards in all 40 layers?

[](#video-hybrid) builds the plan, and then tries three texts, from short to very long.

<figure class="figure video" id="video-hybrid" data-video="rnn-to-moe-code/hybrid">
<figcaption>The layers and the sizes are real, worked out from the model’s settings. The shades of the weights are made up, and the 4 that became 4.6 is from our made-up sheet.</figcaption>
</figure>

```python numbered
four = ["sheet", "sheet", "sheet", "cards"]
plan = four * 10
fixed = plan.count("sheet") * 2048
grows = plan.count("cards") * 2
for tokens in [1000, 100000, 1000000]:
    total = fixed + grows * tokens
    all_cards = 40 * 2 * tokens
    print(tokens, total, all_cards)
```

1. `four` is a list of names for four layers: three with a sheet, then one with cards. They are only words. No layer runs here.
2. `* 10` repeats the names, so `plan` has 40. (With `layers * 4` in the last section, the same layer ran again. Here only the names repeat: the real model has 40 different layers, each with its own weights.)
3. Count the word “sheet” in the plan: 30. Each of these layers takes 2,048 KiB, however long the text is. So `fixed` is 61,440. (One **KiB** holds about 1,000 letters of text. To be exact, such a layer has 32 sheets.)
4. Count “cards”: 10. In each of these layers, every token leaves a card of 2 KiB. So `grows` is 20 for each token.
5. Take three lengths of text, and run lines 6 to 8 for each.
6. The hybrid takes the sheets, plus 20 for each token.
7. With cards in all 40 layers, each token would take 40 × 2 = 80.
8. Print the length and the two sizes in KiB.

```text printed
1000 81440 80000
100000 2061440 8000000
1000000 20061440 80000000
```

For 1,000 tokens, cards in all layers take a little less, because the sheets need their room before the first token comes. For 100,000 tokens the hybrid takes only about a quarter, and for a million too.

So why keep any cards? A full sheet gets blurry, and a card stays exact. With sheets alone, the model couldn’t look up a word exactly.

**In the notebook:** the notebook of the main post has no such model. This sum is in the small notebook of this post, linked at the end.

**Say it:** three layers remember the text roughly, and the fourth can look it up word for word.

## A phrase book for two words

“New York” is a city, but neither token says so alone. A model works that out in its layers, each time the name comes up. So some models get a **phrase book**: a table whose rows say what a few words mean together.

**Guess first.** A rule finds the row: 7 × the first token, plus the second, and only the last digit counts. “New” is token 31 and “York” is 4. That makes 221, so row 1. Say “green” is 30 and “boat” is 1. Which row does “green boat” get?

[](#video-book) looks up “New York” first, and then “green boat”.

<figure class="figure video" id="video-book" data-video="rnn-to-moe-code/book">
<figcaption>A made-up table, with the same rule as in the main post. We filled in row 1 by hand, as training would. Qwen4’s 10 million rows, and 16 for each token, are real.</figcaption>
</figure>

Three things are ready: the `table`, `x` with the numbers that “York” holds so far (1, 2, 0), and `gate`, a small machine with the weights 2, −1 and 3.

```python numbered
def find(first, second):
    return (7 * first + second) % 10

row = find(31, 4)
found = table[row]
part = torch.sigmoid(gate(x))
x = x + part * found
print(row, x)
```

1. `def` gives the pushed-in line under it a name, `find`, so that it can run later. Two token numbers go in.
2. Follow the rule, and hand the result back. `% 10` takes away all the tens and keeps the rest: 221 becomes 1.
3. An empty line. Here `find` ends.
4. Run `find` for “New” and “York”. The 1 goes into the box `row`.
5. Take a copy of row 1: 4, −2, 6. Finding it compares nothing and needs no weights.
6. How much of the row is useful? The gate looks at what “York” holds: 1 × 2 + 2 × −1 + 0 × 3 = 0. `sigmoid` squashes any number to between 0 and 1, and turns 0 into 0.5. The door is half open.
7. Add half of the row, 2, −1, 3, to what “York” holds.
8. Print the row and the new list.

```text printed
1 tensor([3., 1., 3.])
```

The row doesn’t give the next word. It says what the two words mean together. Ours might say: a city, in America. (We made that up.)

“Green boat” gets row 1 too: 7 × 30 + 1 = 211. So real tables are huge, and each token fetches several rows, found by different rules. If one is shared, the others probably aren’t. In Qwen4 there are 10 million rows, and each token fetches 16. Such a table is known as **Engram**, or as an n-gram table.

A row is not a card. A card is about this text, and is written while the model reads. A row is the same for every text.

**In the notebook:** the notebook of the main post has no such table. This tiny one is in the small notebook of this post, linked at the end.

**Say it:** what a few words mean together can be looked up, and a gate decides how much of it to use.

## Every idea, one line each

You have read every idea in code, and [](#video-recap) runs through one line from each.

<figure class="figure video" id="video-recap" data-video="rnn-to-moe-code/recap">
<figcaption>Each picture uses the numbers of its own section, some real and some made up.</figcaption>
</figure>

[](#table-lines) has the same thirteen lines. Cover all but the line of code, and say what it does and what it costs.

| Idea and its line | What it does | What it costs |
| --- | --- | --- |
| **Window**<br>`result.append(net(last4.flatten()))` | Works on the last four tokens, laid end to end | Everything before them is gone |
| **RNN**<br>`note = torch.tanh(a + b)` | Makes a new note from the new token and the old note | Old things fade more with every token |
| **LSTM**<br>`note = keep * note + add * new` | Keeps most of the note, and adds a part of the new | One note still has to hold everything |
| **Attention**<br>`mix = shares @ contents` | Takes as much from each card as its share says | A card for every token |
| **Transformer**<br>`x = x + look(norm1(x))` | Adds what each token found to its list | Long texts are slow, because every token looks at all the ones before it |
| **KV cache**<br>`labels.append(label)` | Keeps the new label, so that it is made only once | A pile in memory that grows with every token |
| **FlashAttention**<br>`top = top + people * height` | Adds to a total, so that the score can be forgotten | Nothing: the same sums, the same answer |
| **Guessing ahead**<br>`while ok < 4 and guess[ok] == right[ok]:` | Goes on as long as the guesses are right | A second, small model, and some wasted guesses |
| **Experts**<br>`who = shares.argmax()` | Finds the one expert that will work | All eight have to be stored |
| **One sheet**<br>`sheet = sheet + label * (5 - old)` | Writes only the difference | Older things get a little blurry |
| **Loop**<br>`for layer in layers * 4:` | Runs the same layer four times | As much time as four layers |
| **Hybrid**<br>`total = fixed + grows * tokens` | Adds up the sheets, which stay the same size, and the cards, which don’t | The cards still grow, but in fewer layers |
| **Phrase book**<br>`found = table[row]` | Fetches the row that the last two tokens lead to | A very large table |

*Table: One line from each piece of code. {#table-lines .stack}*

## Run it yourself

[The small notebook](/notebooks/rnn-to-moe-code.ipynb) has every piece of code from this post, in the same order. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/rnn-to-moe-code.ipynb), which runs in your browser and is free with a Google account. Start at the top: click into the first grey box of code, press Shift and Enter, and go on with the next one. At the first box, Colab may warn that Google didn’t write this notebook. That is normal, so press “Run anyway”. It needs no special computer: on an ordinary one without a graphics card, all of it ran in 13 seconds.

Boxes that start with “getting ready” load the trained models and other things that the code needs, so run them too. The notebook also has one box that isn’t in the post: it trains a small LSTM while you watch. It learns from 899 of the numbers from 0 to 999. The other 101 stay hidden, and 427 is one of them.

| Rounds of training | What it writes for 427 | Hidden numbers it gets right |
| --- | --- | --- |
| 0 | elf null nineteen sechzig elf null | 0% |
| 50 | six hundred seventy | 0% |
| 100 | four hundred twenty four | 8% |
| 200 | four hundred twenty seven | 69% |
| 400 | four hundred twenty seven | 97% |

At first the weights are random, so any of the 112 tokens can come out. (The list has German and French words too, because the other models of this post write numbers in three languages.) After 200 rounds it can write a number that it has never seen. Your own run may differ a little.

Then change something. Guess first, then run the box again. If the one above it starts with “getting ready”, run that one first.

<details class="qa"><summary>In “The RNN”, the note of one number: change <code>0.5</code> to <code>0.9</code>. How much of the first token is left at the end?</summary><p>0.41, where it was 0.09. A larger weight for the old note makes it last longer, but it still fades at every token.</p></details>
<details class="qa"><summary>In “How the weights learn”, take bigger moves: change <code>0.05</code> to <code>0.2</code>. Does it get to 2 faster?</summary><p>No, it never gets there. It jumps to 4.6, then to −4.76, then to 19.58. Each move goes too far, and the next one has more to repair.</p></details>
<details class="qa"><summary>In “Attention looks things up”, find the request in the “getting ready” box, and make it <code>[5., 5., 5.]</code>. What is the mix now?</summary><p>4.33, the plain average of 4, 2 and 7. All three cards fit equally well, so each gets a third.</p></details>
<details class="qa"><summary>In “Three sheets, then one pile”, turn the model into River-1-Base, a giant from 31 December 2026: write <code>fixed = 46 * 8192</code> and <code>grows = 16 * 0.5625</code>. What does a text of a million tokens take?</summary><p>Look at the middle number of the last line: 9,376,832 KiB, about 9 GiB. (A GiB is about a million KiB. The last number in each line still belongs to Qwen4.) For Qwen4 it was 19 GiB, although River-1-Base has nearly 50 times as many weights, even if we count Qwen4’s phrase book.</p><p>In 46 of its layers it keeps only the newest 2,048 cards, with 4 KiB each. That makes 8,192 KiB for a layer. In the other 16, each token leaves a short list of 576 bytes, and 576 ÷ 1,024 is 0.5625 KiB. For 1,000 tokens the sum comes out too high, because the 2,048 places aren’t full yet.</p><p>For Qwen4 we counted 2 bytes for each number. With 1 byte, as here, the two need about the same. The main post <a href="/posts/2026/rnn-to-moe.html#now-read-a-giant">reads this model part by part</a>.</p></details>

The next thing to open is [the notebook of the main post](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/rnn-to-moe.ipynb). It opens in Colab too, and you only need to read it. Search it for a name that this post gave you, such as `class LSTM`, and you will know its lines.

The voice in the videos is [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), an open speech model.
