---
title: "RNNs, transformers, MoE and loops"
description: "How a chat model remembers what you wrote, what that costs, and what the newest models do about it. From the RNN to the mixed models of 2026, one step at a time."
date: 2026-12-26T12:00:00Z
updated: 2026-12-31
topic: models
cover:
  idea: "What do you keep of the past?"
  motif: lookback
  ground: light
tags: ["RNN", "LSTM", "BiLSTM", "attention", "transformer", "FlashAttention", "KV cache", "speculative decoding", "mixture of experts", "linear attention", "looped transformer", "hybrid attention", "Engram", "hyper-connections", "Kimi K3", "Qwen4", "River-1", "PyTorch"]
---

**By the end you can explain to a friend how a chat model keeps track of what you wrote, what that costs in memory and time, and what the newest models do about it.**

First a game. Read this list once, as if someone told you over the phone:

> Maya 7, Sam 3, Ida 5, Leo 8, Nina 2, Omar 6

Now look away. Which number did Leo have?

You had to hold on to all six, because you didn’t know yet who would be asked about. With the question first it is easy. You wait for Leo and let the others go by.

Round two. You get one sticky note, with room for three words. Read this once and fill your note:

> Maya left her red bicycle at the station because it had started raining, and she asked her brother Sam to collect it before six.

Cover the sentence. Using only your note, where is the bicycle?

If your note says “bicycle, collect, six”, you can’t tell. You had to choose three words before you knew the question.

What would you change? Perhaps you would keep all the words, and look for the right one when the question comes. That works, but it takes a lot of memory.

The whole post is about this choice. Every model in it has its own answer to two questions: **what do I keep, and what does it cost?**

There are five parts, each fifteen to twenty minutes long, with a place to stop after each one. Every idea ends with a line to say to a friend. The few lines of code repeat what we have just done by hand, so you can skip them. (If you want to read them, [The code behind RNNs, transformers and loops](/posts/2026/rnn-to-moe-code.html) goes through the code line by line, with a short video for each idea.) [](#table-short) at the end has it all on one page.

<h2 class="bare part">Part 1: One note</h2>

How far does a model get if it may carry only one note, like the one you just filled?

## Numbers, read aloud

A **model** is a program that has learned its job from examples. Nearly all of ours learn the same small job. The model reads the digits of a number one at a time, then a language (`en`, `de` or `fr`, for English, German or French), and writes the number in words.

```text
4 2 7 en  four hundred twenty seven .
4 2 7 de  vier hundert sieben und zwanzig .
4 2 7 fr  quatre cent vingt sept .
```

We call such a line the **tape**. Each item on it is a **token**: here a digit, a language, a word, or the full stop that says “done”.

You can check every answer yourself, and the job needs memory. “Seven” comes from a digit that was read several steps earlier. German says “four hundred seven and twenty”, so a model can’t just go through the digits in order, as [](#fig-tape) shows. (The idea grew out of fast.ai’s [chapter on language models](https://github.com/fastai/fastbook/blob/master/12_nlp_dive.ipynb).)

<figure class="figure" id="fig-tape" data-draw="rnn/tape">
<figcaption>Which digit each word comes from. In German the lines cross. The dot marks the end.</figcaption>
</figure>

This is how a model gets from `4 2 7 en` to its first word:

1. **Each token becomes a list of numbers.** The model looks it up in a table with one list for each token. The list for the 7 might be [0.3, −1.2, 0.8, …] (we made these up). It can say several things at once, for example that this is a digit, and which one. In our models a list has 72 to 220 numbers.
2. **The middle part remembers.** It makes one new list from what it remembers of the tokens so far, with what matters for the next word.
3. **The last step picks the word.** The model knows only 112 different tokens, most of them words. The last step turns the new list into a score for each of the 112, say 9.1 for “four”, 6.0 for “forty” and less for the rest (made up too). The best score wins, so it writes “four”.

The word goes onto the end of the tape, and the three steps start again.

| What is on the tape so far | The word the model writes next |
| --- | --- |
| `4 2 7 en` | four |
| `4 2 7 en four` | hundred |
| `4 2 7 en four hundred` | twenty |
| `4 2 7 en four hundred twenty` | seven |
| `4 2 7 en four hundred twenty seven` | the full stop, so it is done |

How does it learn this? The three steps are arithmetic, mostly multiplying and adding, with about 150,000 numbers that sit inside the model, its **weights**. At first they are random, and so is what the model writes. **Training** changes them. It takes 300,000 examples, each a tape with the right words on it, and repeats this:

1. The model guesses the next word.
2. We compare its guess with the right word.
3. We go back through the arithmetic and work out how much each weight had to do with the mistake. That is its **blame**. Then we nudge each weight a little, so that the right word would have scored better.

Then comes the test: 9,000 questions about numbers that the model has never seen, most of them long, with up to 12 digits. An answer counts as right only if every word of it is right. So a model that gets 10% has written 900 answers without a single mistake.

All our models have the same first step, last step and training. They differ only in the middle part, the one that remembers.

**Say it:** the model gives every word it knows a score, writes down the best one, adds it to what it has read, and starts again.

## A window can’t see far enough

The simplest way to handle the past is to look at the last few tokens and forget the rest. Picture a strip of paper with a small window cut in it, laid over the tape. Four tokens show through, and nothing else. That is our first model, and we call it the **window**. With 427 it goes like this:

1. It sees `4 2 7 en`. All three digits are in view. It writes “four”, which is right.
2. The window moves on by one token. Now it sees `2 7 en four` and writes “hundred”, which is right too.
3. The window moves on again, to `7 en four hundred`. It has to say the 2 now, and the 2 is out of view, as [](#fig-window) shows. So it can only guess. The eight words from “twenty” to “ninety” all get nearly the same score. “Seventy” is a little ahead, so that is what it writes.
4. It sees `en four hundred seventy`, with no digit at all, and writes “seven”. That is right, but only by luck. Give it 429 and it guesses “forty”, then “seven” again.

<figure class="figure" id="fig-window" data-draw="rnn/window">
<figcaption>What the window sees when it has to write the third word of 427. “Seventy” is what our model really writes.</figcaption>
</figure>

So 427 becomes “four hundred seventy seven”. So do 457 and 497, because in step 3 all of them look the same. The window gets 2% of the three-digit numbers right, and 0% of the longer ones.

We could make the window longer, but that only moves the edge. A longer text still runs out of view, and every extra place needs weights of its own. We want something that works for a text of any length.

**Say it:** a window sees the last few words perfectly. Everything before them is gone.

## An RNN carries a note

When you can’t look back, you take a note. So we give the model one sticky note, which never gets bigger, however long the text is. After every token it writes the whole note again, with the new token worked in. With 427 it goes like this:

1. It reads **4**. The note was blank. The new note says “4”.
2. It reads **2**. From the old note and the 2 it writes a new note, “4, 2”, and throws the old one away.
3. It reads **7**. The new note says “4, 2, 7”.
4. It reads **en**. The new note says “4, 2, 7, in English”.
5. Now the last step looks at this note and picks “four”.
6. “Four” goes onto the tape, and the model reads it like any other token. The new note says “4 is done, 2 and 7 to come, in English”. The last step picks “hundred”, and so on until the full stop.

The words in quotes are ours. A real note is a list of 220 numbers, and training decides what they stand for. [](#fig-note) draws them as squares.

<figure class="figure" id="fig-note" data-draw="rnn/note">
<figcaption>An RNN reading 427. Every note is made from the new token and the note before it. Six squares stand for the 220 numbers. The colours only show that they change.</figcaption>
</figure>

This is an **RNN**, a recurrent neural network: a model that carries one note from word to word and writes it afresh every time. It uses the same weights at every token, so a longer text needs no extra ones. (The note is often called the **hidden state**.)

The RNN gets 427 right. Longer numbers go wrong: 52,816 becomes “fifty two thousand eight hundred **seventy four**”. What is left in the note after a long number? We can’t read it ourselves, so we train a very small second model to do it, a **tiny reader**. The RNN reads twelve random digits and stops. The tiny reader sees only the note and has to say which digit stood in each place. If it can, that digit is still in the note. If it is right only 10% of the time, it does no better than a blind guess among ten digits. Then the digit is gone, or too blurred for so small a reader.

[](#fig-left) has the result. The tiny reader gets the 5th digit right 18% of the time, so that one is nearly gone. It always gets the last digit, which the RNN has just read. The first is mostly there too. The model needs it for its very first word, so it has learned to hold on to it.

<figure class="figure" id="fig-left" data-rnn="left">
<p class="chart-title">Digits we could read back from the RNN’s note, in %</p>
<div class="strips" style="--n:12;--name:9.5rem">
<div class="head"><p>Digit</p><div class="cells"><i>1st</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>last</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 1st: 92%, 2: 59%, 3: 32%, 4: 23%, 5: 18%, 6: 16%, 7: 15%, 8: 14%, 9: 16%, 10: 27%, 11: 82%, last: 100%"><i style="--v:0.918">92</i><i style="--v:0.590">59</i><i style="--v:0.322">32</i><i style="--v:0.226">23</i><i style="--v:0.176">18</i><i style="--v:0.155">16</i><i style="--v:0.148">15</i><i style="--v:0.144">14</i><i style="--v:0.155">16</i><i style="--v:0.271">27</i><i style="--v:0.819">82</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>Read back right after the last digit, for 4,000 random numbers of 12 digits. A blind guess gets about 10%.</figcaption>
</figure>

The middle wears away because the note is copied out at every token. Each number in the new note is mixed from all the numbers of the old note and all those of the new token. Then it is squashed to between −1 and 1, so that it can’t grow without end. In code that is one line:

```python
# mix the two, then squash
note = torch.tanh(from_token(token) + from_note(note))
```

A little gets lost in each copy. Say each copy keeps 0.9 of what a digit left behind (an example, not something we measured). After two copies, 0.9 × 0.9 = 0.81 is left. After 30 copies it is 0.04, or 4%. Writing wears the note out too. In 52,816, five words come before “sixteen”, and each of them means one more copy.

Training has the same trouble. When a late word is wrong because an early digit was lost, the blame has to travel back from note to note, and it usually shrinks at each one. Little of it arrives, so the model hardly learns to keep what came early. This is the **vanishing gradient**. (Gradient is the technical word for the blame.)

The RNN gets 10% of all the test numbers right. The window, with about as many weights, gets 0.2%. With three digits the RNN gets 77%, with eight 0%.

**Say it:** an RNN carries one small note and writes it out again after every word. Each time, a little of the old gets lost.

## The LSTM edits the note

You wouldn’t copy out your whole packing list just to add “toothbrush”. You take a pencil, rub out one thing, write in another, and leave the rest alone. So we give the model a note in pencil. It is still a list of numbers, and we call each place in it a **slot**. This is what happens to one slot while the model reads one token, with numbers we made up:

1. The slot holds 0.50.
2. **Rub out.** The model keeps 0.98 of it. What stays is 0.50 × 0.98 = 0.49.
3. **Write in.** From the new token the model works out what it could put here: 0.90. It adds only 0.6 of that. What is added is 0.90 × 0.6 = 0.54.
4. The slot now holds 0.49 + 0.54 = 1.03. That goes on to the next word.
5. **Show.** A copy of the slot goes out to the last step, which picks the word. The model sets how much of the copy can be seen, from 0 (hidden) to 1 (all of it). The slot itself stays at 1.03 either way.

The three amounts that the model sets, `keep`, `add` and `show`, are its **gates**, drawn in [](#fig-gates). Each is a number between 0 and 1. The model works them out afresh for every slot at every token, from that token and the copy it showed one step before, with weights that training finds.

<figure class="figure" id="fig-gates" data-draw="rnn/gates">
<figcaption>One slot of the note at one token, with made-up numbers. Every other slot has three gates of its own.</figcaption>
</figure>

This is an **LSTM**, short for long short-term memory: an RNN that edits its note, with gates that decide what is rubbed out, written in and shown. In code it is two lines, for all slots at once:

```python
# rub out a little, write in a little
note = keep * note + add * new
# the copy: squashed, partly hidden
shown = show * torch.tanh(note)
```

The copy is squashed to between −1 and 1. The slot itself isn’t, so it may hold 1.03.

Now each gate by itself, with 427. (A real note is less tidy than this. One digit is spread over many slots.)

**`keep` decides what is rubbed out.** Once “four hundred” has been written, the 4 has done its job. In the slots about the 4, `keep` can go down to 0. In the slots about the 2 and the 7, it stays near 1. (The usual name for `keep` is the **forget gate**.)

This is also why an LSTM remembers for longer. With `keep` at 0.98, as in the drawing, 55% of a slot is left after 30 tokens. With the RNN’s 0.9 it was 4%. Both rates are examples, but an LSTM can learn to leave `keep` near 1 for as long as it needs a slot. The blame travels back along the same road, so it lasts longer too.

**`add` decides what is written in, and where.** The 4 is in the note, and the model reads the 2. In the slots meant for the 2, `add` goes up towards 1. In the slots about the 4, `add` is 0 and `keep` is 1, so they come out exactly as they went in.

**`show` decides what is seen right now.** Think of a hand that covers part of the note. In German, the 7 comes right after *vier hundert*, and the 2 has to wait. The hand can cover the 2, so that the last step sees only the 7. After *und* the hand moves away, and the 2 is still there.

Rubbing out and hiding are easy to mix up:

| What the model does with a digit | Is the digit still in the note? | Can the model use it later? |
| --- | --- | --- |
| **Rubs it out**: `keep` goes to 0 | No | No |
| **Hides it**: `show` goes to 0 | Yes, under the hand | Yes, once the hand moves away |

That is what the gates can do. Trained models are less strict. We looked inside ours while it wrote numbers like 427. `show` stood almost fully open, and no digit was completely hidden or rubbed out.

The LSTM gets 59% of the test numbers right, the RNN 10%, with about as many weights and the same short training. [](#fig-left-lstm) shows why. Take the 5th digit again. The tiny reader gets it right 18% of the time from the RNN’s note, and 69% from the LSTM’s.

<figure class="figure" id="fig-left-lstm" data-rnn="left">
<p class="chart-title">Digits we could read back from the note, in %</p>
<div class="strips" style="--n:12;--name:9.5rem">
<div class="head"><p>Digit</p><div class="cells"><i>1st</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>last</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 1st: 92%, 2: 59%, 3: 32%, 4: 23%, 5: 18%, 6: 16%, 7: 15%, 8: 14%, 9: 16%, 10: 27%, 11: 82%, last: 100%"><i style="--v:0.918">92</i><i style="--v:0.590">59</i><i style="--v:0.322">32</i><i style="--v:0.226">23</i><i style="--v:0.176">18</i><i style="--v:0.155">16</i><i style="--v:0.148">15</i><i style="--v:0.144">14</i><i style="--v:0.155">16</i><i style="--v:0.271">27</i><i style="--v:0.819">82</i><i style="--v:1.000">100</i></div></div>
<div><p>LSTM</p><div class="cells" role="img" aria-label="LSTM. 1st: 100%, 2: 93%, 3: 84%, 4: 70%, 5: 69%, 6: 66%, 7: 64%, 8: 62%, 9: 72%, 10: 89%, 11: 100%, last: 100%"><i style="--v:1.000">100</i><i style="--v:0.933">93</i><i style="--v:0.845">84</i><i style="--v:0.702">70</i><i style="--v:0.686">69</i><i style="--v:0.661">66</i><i style="--v:0.641">64</i><i style="--v:0.621">62</i><i style="--v:0.715">72</i><i style="--v:0.894">89</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>The same test as before, with one trained model of each kind. From the LSTM, the tiny reader got both the note and the copy that is shown.</figcaption>
</figure>

What the tiny reader misses is not always gone. A bigger reader gets every digit from the LSTM’s note at least 87% of the time. From the RNN’s note it gets the 7th digit only 18% of the time. So the RNN has really lost the middle. The LSTM still has it, only blurred.

Which gate matters most? We took away one at a time and trained again. A gate that is taken away always stands at 1, fully open.

| Gate taken away | What the model can’t do any more | Numbers with every word right |
| --- | --- | --- |
| None, a normal LSTM | Nothing is missing | 58% |
| `show` | Hide a part of the note | 57% |
| `add` | Choose how much to write in | 45% |
| `keep` | Rub anything out | 34% |

Without hiding, the LSTM is as good as before. Without rubbing out, it loses the most. (Average of three runs each. We ran these on another computer, so the normal LSTM has 58% here and not 59%.)

**Say it:** an LSTM keeps its note in pencil. At every word it rubs out a little, writes in a little, and leaves the rest alone.

## Reading from both ends

Somebody reads you a number, digit by digit, and so far you have heard “4”. Is it “forty” or “four hundred”? You can’t know. It depends on how many digits are still to come. A better note doesn’t help, but a second reader who starts at the other end does.

We gave this puzzle to two small models. For each digit, they say whether it is read as hundreds, tens or ones, and they have to say it from the note they have at that digit. (In 427,000 the 4 still counts as hundreds.) One model is a single LSTM that reads from the left. The other has two LSTMs, one for each end. This is how those two settle the 4 in 427:

1. The left reader starts at the 4. Its note says “first digit, nothing before it”.
2. The right reader starts at the 7, goes on to the 2 and then gets to the 4. Its note says “two digits come after it”.
3. Both notes are laid end to end, as one long list, and go into one last step. It gives each of the three answers, hundreds, tens and ones, a score. The best score wins: hundreds.

So neither reader decides. The last step does, as [](#fig-both) shows. Training has taught it what to take from which note.

<figure class="figure" id="fig-both" data-draw="rnn/both">
<figcaption>What each reader knows about the 4, in our words, and the last step that decides.</figcaption>
</figure>

This pair is a **bidirectional LSTM**, or **BiLSTM**: two LSTMs that read the same text from opposite ends, and a last step that uses both notes.

The BiLSTM gets 100% of the digits in the puzzle right, the single reader 38.5%. A blind guess among three answers gets 33%. The single reader does a little better, because our numbers stop at 12 digits, so a 12th digit must be ones. Without knowing how many digits follow, nobody can beat 38.5%.

Does a second reader also help when the number has to be written in words? All the digits are there before the first word is written, so both readers can go through them. Their two final notes, laid end to end, become the starting note of another LSTM, and that one writes the words. This model gets 70% of the test numbers right. Built with one reader, at about the same size, it gets 57%.

[](#fig-left-both) shows which digits the tiny reader finds in which note. Compare the last two rows. The left reader has just read the last digit, so it always has it. The right reader started with that digit and has read eleven more since, so it has it only 58% of the time. With the first digit it is the other way round: 83% for the left reader, 100% for the right one. The row “both readers” has the two notes together, so it is clear at both ends.

<figure class="figure" id="fig-left-both" data-rnn="left">
<p class="chart-title">Digits we could read back from the notes, in %</p>
<div class="strips" style="--n:12;--name:11rem">
<div class="head"><p>Digit</p><div class="cells"><i>1st</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>last</i></div></div>
<div><p>LSTM, one reader</p><div class="cells" role="img" aria-label="LSTM, one reader. 1st: 100%, 2: 97%, 3: 82%, 4: 66%, 5: 62%, 6: 63%, 7: 60%, 8: 58%, 9: 69%, 10: 76%, 11: 98%, last: 100%"><i style="--v:1.000">100</i><i style="--v:0.972">97</i><i style="--v:0.823">82</i><i style="--v:0.663">66</i><i style="--v:0.619">62</i><i style="--v:0.632">63</i><i style="--v:0.597">60</i><i style="--v:0.577">58</i><i style="--v:0.688">69</i><i style="--v:0.763">76</i><i style="--v:0.978">98</i><i style="--v:1.000">100</i></div></div>
<div><p>BiLSTM, both readers</p><div class="cells" role="img" aria-label="BiLSTM, both readers. 1st: 100%, 2: 99%, 3: 86%, 4: 67%, 5: 63%, 6: 65%, 7: 59%, 8: 63%, 9: 76%, 10: 79%, 11: 99%, last: 100%"><i style="--v:1.000">100</i><i style="--v:0.992">99</i><i style="--v:0.860">86</i><i style="--v:0.675">67</i><i style="--v:0.627">63</i><i style="--v:0.650">65</i><i style="--v:0.587">59</i><i style="--v:0.630">63</i><i style="--v:0.760">76</i><i style="--v:0.789">79</i><i style="--v:0.988">99</i><i style="--v:1.000">100</i></div></div>
<div class="gap"><p>Its left reader alone</p><div class="cells" role="img" aria-label="The BiLSTM’s left reader alone. 1st: 83%, 2: 78%, 3: 64%, 4: 54%, 5: 50%, 6: 56%, 7: 52%, 8: 49%, 9: 61%, 10: 64%, 11: 91%, last: 100%"><i style="--v:0.827">83</i><i style="--v:0.777">78</i><i style="--v:0.640">64</i><i style="--v:0.543">54</i><i style="--v:0.505">50</i><i style="--v:0.560">56</i><i style="--v:0.516">52</i><i style="--v:0.486">49</i><i style="--v:0.607">61</i><i style="--v:0.643">64</i><i style="--v:0.910">91</i><i style="--v:1.000">100</i></div></div>
<div><p>Its right reader alone</p><div class="cells" role="img" aria-label="The BiLSTM’s right reader alone. 1st: 100%, 2: 98%, 3: 62%, 4: 48%, 5: 42%, 6: 39%, 7: 38%, 8: 40%, 9: 45%, 10: 46%, 11: 39%, last: 58%"><i style="--v:1.000">100</i><i style="--v:0.978">98</i><i style="--v:0.617">62</i><i style="--v:0.483">48</i><i style="--v:0.417">42</i><i style="--v:0.387">39</i><i style="--v:0.385">38</i><i style="--v:0.398">40</i><i style="--v:0.450">45</i><i style="--v:0.463">46</i><i style="--v:0.391">39</i><i style="--v:0.578">58</i></div></div>
</div>
<figcaption>The same reading test, average of three runs. Here one LSTM reads and another writes, so the first row differs a little from the LSTM in <a href="#fig-left-lstm"></a>. Each of the two readers has a note about half as long as the single reader’s.</figcaption>
</figure>

The first two rows differ by only a few points. But one lost digit spoils a whole number, so small gains count. The middle is still blurred. The 8th digit is far from both ends, so each reader has edited its note several times since. It can be read back 49% of the time from the left note, 40% from the right one and 63% from both together.

A chat model can’t be built like this, because nobody can read what isn’t written yet. After `4 2 7 en four hundred`, a second reader would have to start at the last word of the answer, and that word doesn’t exist yet. What works is what we just did: two readers for a text that is already there, and a writer that goes from left to right.

**Say it:** a BiLSTM is two readers who start at opposite ends, and a last step that looks at both notes and decides. It needs the whole text to be there already.

<h2 class="bare">First stop</h2>

You have met four ways to carry the past: a window, a note that is copied out again and again, a note in pencil, and two notes from both ends. You can stop here today. Try these three out loud before you open them.

<details class="qa"><summary>Why does an RNN lose the middle of a long number first?</summary><p>It copies out its whole note at every token, and each time a little gets lost. The last digits were copied only once or twice. The first digit is needed for the very first word, so the model has learned to hold on to it.</p></details>
<details class="qa"><summary>In an LSTM, what is the difference between rubbing a digit out and hiding it?</summary><p>A digit that is rubbed out is gone. A digit that is hidden is still in the note, and the model can use it at a later word.</p></details>
<details class="qa"><summary>A BiLSTM has two readers. Which of them decides?</summary><p>Neither. Both notes go into one last step, and training has taught that step what to take from which note.</p></details>

<h2 class="bare part">Part 2: A card for every word</h2>

Part 1 ended with a note that gets better and better, but long numbers still go wrong. Now we stop choosing what to keep.

## Attention keeps every note

Go back to the game at the start: Maya 7, Sam 3, Ida 5, Leo 8, Nina 2, Omar 6. Which number did Leo have? The question came last, so you had to hold on to everything.

An LSTM has the same trouble. It edits its one note while it reads, before anyone has asked. We trained small LSTMs on lists like this one, with 32 invented names. Some got the question first, the others got it last. [](#fig-book) shows how often they gave the right number.

<figure class="figure" id="fig-book" data-rnn="book">
<p class="chart-title">Right answers, in %, by how many names are on the list</p>
<div class="strips" style="--n:7;--name:11rem">
<div class="head"><p>Names on the list</p><div class="cells"><i>1</i><i>2</i><i>4</i><i>8</i><i>12</i><i>16</i><i>24</i></div></div>
<div><p>LSTM, question first</p><div class="cells" role="img" aria-label="LSTM, question first. 1: 100%, 2: 100%, 4: 100%, 8: 100%, 12: 100%, 16: 100%, 24: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
<div><p>LSTM, question last</p><div class="cells" role="img" aria-label="LSTM, question last. 1: 100%, 2: 56%, 4: 39%, 8: 30%, 12: 25%, 16: 24%, 24: 21%"><i style="--v:1.000">100</i><i style="--v:0.559">56</i><i style="--v:0.388">39</i><i style="--v:0.298">30</i><i style="--v:0.255">25</i><i style="--v:0.237">24</i><i style="--v:0.205">21</i></div></div>
<div><p>LSTM + attention, question last</p><div class="cells" role="img" aria-label="LSTM + attention, question last. 1: 100%, 2: 100%, 4: 100%, 8: 100%, 12: 100%, 16: 100%, 24: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>In the first two rows only the place of the question changes. The last row is the repair that comes next, with no more weights. A blind guess gets 10%. The average of three runs.</figcaption>
</figure>

Look at the last column, with 24 names on the list. With the question first, the LSTM is always right. With the question last, it is right 21% of the time. That is no better than always saying the digit that comes up most often on the list. (A few names do fit. An LSTM that trained four times as long, on short lists, gets 96% with four names.) Real text is mostly like the second row. You find out which word matters only when you need it.

So keep everything. The LSTM still carries its note. But after every token, a digit as well as a word, it also makes a **card** from the note, while that token is still fresh in it. The card never changes, and all cards are kept. A card has a **label**, so that it can be found, and **contents**. The card made at the 8 has the label “Leo”, because that name was just read, and the contents “8”. When the question comes, the model goes through the labels, finds “Leo” and takes the 8. This is the last row of the chart, and it is always right.

### One lookup, step by step

Now 427. The tape says `4 2 7 en four hundred twenty`, so there are seven cards. Which word comes next? We made up tidy numbers for this, and we use only the cards of the three digits. The other four are handled in the same way.

1. **The request.** The LSTM has just read “twenty”, and its note says that two digits are done. From this note it makes a request: “third digit, please”. In numbers that is [1, 3, 7]: how much it wants the first digit, the second and the third. It isn’t quite sure, so the first two get a little as well.
2. **The labels.** The card of the 4 has the label [1, 0, 0], which stands for “first digit”. The 2 has [0, 1, 0], “second”. The 7 has [0, 0, 1], “third”.
3. **The scores.** The model compares the request with each label. It multiplies them number by number and adds up. For the 7 that is 1×0 + 3×0 + 7×1 = 7. The 2 gets 3 and the 4 gets 1. The better a label fits, the higher its score.
4. **The shares.** We want percentages, and we want the best card to win clearly. So the model takes a fixed number called *e*, about 2.718, and multiplies as many copies of it as the score says. A score of 3 gives 2.718 × 2.718 × 2.718, which is 20.1. A score of 1 gives 2.7, and a score of 7 gives 1,096.6. Together that is 1,119.4. Each one divided by this total is a share: 0.2% for the 4, 1.8% for the 2 and 98.0% for the 7.
5. **The mix.** The model takes that share of each card’s contents and adds up. If the contents were just the digits, 0.2% of 4, 1.8% of 2 and 98.0% of 7 would make 6.90. That is only a stand-in. Real contents are a list of numbers that means “it was a 7”, and a mix that is 98% of that list still says so clearly.
6. **The word.** The mix is added to the copy of the note that goes to the last step. The last step gives every token a score, and “seven” gets the highest.
7. **What happens next.** “Seven” goes onto the tape. The LSTM reads it, edits its own note, which the mix didn’t touch, and makes the eighth card. Then the next lookup starts.

[](#fig-look) has one card in each row. Read the bottom one: the label “third” gets a score of 7 and a share of 98%.

<figure class="figure" id="fig-look" data-draw="rnn/look">
<figcaption>One lookup, with made-up labels and rounded shares. Real labels are longer lists of numbers. Training finds them, and nobody writes them by hand.</figcaption>
</figure>

This is **attention**: keep a card for every word, and let a request decide how much to take from each. Turning scores into shares, as in step 4, is called **softmax**. The request, the labels and the contents have usual names too:

| Our word for it | Whose it is in this lookup | Its usual name |
| --- | --- | --- |
| Request | “twenty”, the word that asks | **query** |
| Label | 4, 2 and 7, the cards that are searched | **key** |
| Contents | 4, 2 and 7 again | **value** |

Every token makes all three, because it asks once and is searched by all that come after it. In 2014 Dzmitry Bahdanau, then an intern, [let a translation model look back](https://x.com/karpathy/status/1864023344435380613) like this.

Here are the same steps in code. The `@` multiplies and adds up, as in step 3, for all cards at once. (Real models also divide the scores by a fixed number, to keep them small.)

```python
def attend(query, key, value, may_look):
    score = query @ key.transpose(-2, -1)            # step 3, the scores
    score = score.masked_fill(~may_look, -math.inf)  # no looking ahead
    share = score.softmax(-1)                        # step 4, the shares
    return share @ value                             # step 5, the mix
```

One thing is new: **no looking ahead**. It is there for training, when the whole tape is already filled in: `4 2 7 en four hundred twenty seven .` At “twenty” the model has to guess the next word, and that word stands right beside it. It could look at that card, copy it and learn nothing. So every later card gets a score of minus infinity, which makes its share exactly 0%.

### Where it really looks

[](#fig-looks) shows the real shares of a trained model, for 427 in three languages.

<figure class="figure" id="fig-looks" data-rnn="looks">
<p class="chart-title">Where the LSTM with attention looks before it writes each word of 427, in %</p>
<div class="looks">
<div><p class="chart-title">English</p><div class="grid" role="img" aria-label="English, shares for 4, 2, 7, en and its own words. four: 44, 4, 0, 52 and 0%; hundred: 2, 0, 0, 0 and 98%; twenty: 3, 55, 18, 2 and 22%; seven: 0, 12, 57, 1 and 30%"><b></b><span>4</span><span>2</span><span>7</span><span>en</span><span>own words</span><b>four</b><i style="--v:0.44">44</i><i style="--v:0.04">4</i><i style="--v:0.00">0</i><i style="--v:0.52">52</i><i style="--v:0.00">0</i><b>hundred</b><i style="--v:0.02">2</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.98">98</i><b>twenty</b><i style="--v:0.03">3</i><i style="--v:0.55">55</i><i style="--v:0.18">18</i><i style="--v:0.02">2</i><i style="--v:0.22">22</i><b>seven</b><i style="--v:0.00">0</i><i style="--v:0.12">12</i><i style="--v:0.57">57</i><i style="--v:0.01">1</i><i style="--v:0.30">30</i></div></div>
<div><p class="chart-title">German</p><div class="grid" role="img" aria-label="German, shares for 4, 2, 7, de and its own words. vier: 85, 15, 0, 0 and 0%; hundert: 0, 0, 0, 0 and 100%; sieben: 0, 14, 79, 0 and 7%; und: 0, 0, 0, 0 and 100%; zwanzig: 6, 36, 24, 0 and 33%"><b></b><span>4</span><span>2</span><span>7</span><span>de</span><span>own words</span><b>vier</b><i style="--v:0.85">85</i><i style="--v:0.15">15</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><b>hundert</b><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:1.00">100</i><b>sieben</b><i style="--v:0.00">0</i><i style="--v:0.14">14</i><i style="--v:0.79">79</i><i style="--v:0.00">0</i><i style="--v:0.07">7</i><b>und</b><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:1.00">100</i><b>zwanzig</b><i style="--v:0.06">6</i><i style="--v:0.36">36</i><i style="--v:0.24">24</i><i style="--v:0.00">0</i><i style="--v:0.33">33</i></div></div>
<div><p class="chart-title">French</p><div class="grid" role="img" aria-label="French, shares for 4, 2, 7, fr and its own words. quatre: 80, 1, 0, 20 and 0%; cent: 21, 1, 0, 7 and 72%; vingt: 3, 59, 10, 2 and 26%; sept: 0, 10, 48, 0 and 42%"><b></b><span>4</span><span>2</span><span>7</span><span>fr</span><span>own words</span><b>quatre</b><i style="--v:0.80">80</i><i style="--v:0.01">1</i><i style="--v:0.00">0</i><i style="--v:0.20">20</i><i style="--v:0.00">0</i><b>cent</b><i style="--v:0.21">21</i><i style="--v:0.01">1</i><i style="--v:0.00">0</i><i style="--v:0.07">7</i><i style="--v:0.72">72</i><b>vingt</b><i style="--v:0.03">3</i><i style="--v:0.59">59</i><i style="--v:0.10">10</i><i style="--v:0.02">2</i><i style="--v:0.26">26</i><b>sept</b><i style="--v:0.00">0</i><i style="--v:0.10">10</i><i style="--v:0.48">48</i><i style="--v:0.00">0</i><i style="--v:0.42">42</i></div></div>
</div>
<figcaption>One row for each word it writes. “Own words” are the words it has already written. Rows add up to 100, apart from rounding.</figcaption>
</figure>

Take the row “seven” in English. That is our lookup. 57% goes to the 7, 12% to the 2 and 30% to words the model has written itself. Real labels are less tidy than ours, but the 7 gets the most by far. (Not every share is so easy to explain, such as the 52% that “four” gives to `en`.)

The row “hundred” seems odd. 98% goes to “four”, the word it has just written, and hardly anything to the digits. But “hundred” needs no new digit. It only depends on how many digits there are, and the LSTM’s own note has seen them all.

German says the 7 before the 20. So for “sieben” the model looks at the 7 (79%), and for “zwanzig” it goes back to the 2 (36%, more than it gives to anything else). Nobody told it about German word order.

With attention, the LSTM reads 98% of the numbers completely right. Without it, 59%. Both have about 150,000 weights and had the same short training. (The one with attention has a smaller note, to make room.) German gains the most, from 32% to 97%.

And what does it cost? Every word adds a card, so the longer the text, the more memory it takes.

**Say it:** with one note, you must choose what to remember before you know the question. Attention keeps a card for every word and picks the right ones when the question comes. The cost is memory.

## The transformer drops the note-taker

Every word can now look at all the cards before it. So what is the LSTM, our note-taker, still for? It makes the cards. But it also makes everyone wait. Word 10 can’t get its card before word 9 has been read, because the note goes from word to word.

| The model | How it learns from a text of 1,000 words | How it writes a text of 1,000 words |
| --- | --- | --- |
| With the note-taker | One word after another, in 1,000 turns | One word at a time |
| Without the note-taker | All 1,000 words at once | One word at a time |

When a model learns, the whole text is already there, so nobody needs to wait. In 2017 a team at Google took the note-taker out and kept the attention, in a paper called [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Their model is the **transformer**. (Our own texts, with about 20 words, are too short to win any time.)

Now every word makes its request, label and contents by itself, from the list of numbers that stands for it. That leaves three gaps to fill.

**Order.** The note knew which digit came first. Without it, the card of a 4 says only “a 4”. So 427 and 247 have the same cards, which give the same mix. In our test, one round of attention gave exactly the same answer for both. The repair is a second list of numbers, which stands for the place. It is added to the first. Say “a 4” is [0, 4] and “first place” is [1, 0]. In 427 the 4 becomes [1, 4]. In 247 it comes second, so it becomes [2, 4]. You can still see that it is a 4, and now also where it stands.

**Thinking.** A mix can only blend what is on the cards. To get to “twenty”, say the look brings back a 2, and a 10 for the tens place. Every mix of the two lies between 2 and 10, so it is never 20. That is why, after each look, every word goes alone through a **small network** (often called an MLP). That is a few more sums with weights of their own, and they can turn the 2 and the 10 into 20.

**Stacking.** One round of looking and thinking is a **layer** (others call it a block). One is often not enough, so we stack several. A layer adds what it found to the word’s list and never writes over it. If a word comes in as [2, 0, 1] and the look finds [0, 3, 0], it goes on as [2, 3, 1]. The 2 and the 1 are still there.

The look itself is really four small looks side by side, called **heads**. Each makes its own requests and cards, so each can search for something else. When our model writes “four”, one head in the first layer puts 89% on `en`, and another puts 95% on the 4. One seems to ask for the language, the other for the digit. What the four find is joined into one list again.

### Follow one word through both layers

Our transformer has two layers. The tape says `4 2 7 en four hundred twenty` again. All seven tokens go up through the layers at the same time, and each looks only at itself and to its left. (In training, every token from `en` on guesses its next word. When the model writes, only the last guess counts.) We follow the last one, “twenty”, as in [](#fig-block).

1. **The start.** Its list says only “I am twenty, in seventh place”. It can’t ask for the third digit yet, because it doesn’t know which digits are done.
2. **First layer.** It looks around. 27% goes to the 2 and 25% to “hundred”, but only 6% to the 7. What it finds is added to its list. Then the small network thinks, and that is added too. As we read it, the list now also says: two digits are done.
3. **Second layer.** Every token makes a new request and a new card from its new list. “Twenty” can now ask for the third digit, and 56% goes to the 7. Then add, think and add again.
4. **The last step.** It takes the finished list of “twenty” and gives every token a score. “Seven” gets the highest.

<figure class="figure" id="fig-block" data-draw="rnn/layers">
<figcaption>The words beside each layer are our reading of what it finds out. The shares in the next figure are measured.</figcaption>
</figure>

[](#fig-two-looks) has all the shares. The first look is spread out. The second has found the 7.

<figure class="figure" id="fig-two-looks" data-rnn="two-looks">
<p class="chart-title">Where “twenty” looks before the model writes “seven”, in %</p>
<div class="strips" style="--n:7;--name:7rem">
<div class="head"><p>It looks at</p><div class="cells"><i>4</i><i>2</i><i>7</i><i>en</i><i>four</i><i>hun&shy;dred</i><i>twenty</i></div></div>
<div><p>First layer</p><div class="cells" role="img" aria-label="First layer. 4: 9%, 2: 27%, 7: 6%, en: 19%, four: 7%, hundred: 25%, twenty: 8%"><i style="--v:0.090">9</i><i style="--v:0.270">27</i><i style="--v:0.060">6</i><i style="--v:0.190">19</i><i style="--v:0.070">7</i><i style="--v:0.250">25</i><i style="--v:0.080">8</i></div></div>
<div><p>Second layer</p><div class="cells" role="img" aria-label="Second layer. 4: 2%, 2: 26%, 7: 56%, en: 3%, four: 3%, hundred: 3%, twenty: 7%"><i style="--v:0.020">2</i><i style="--v:0.260">26</i><i style="--v:0.560">56</i><i style="--v:0.030">3</i><i style="--v:0.030">3</i><i style="--v:0.030">3</i><i style="--v:0.070">7</i></div></div>
</div>
<figcaption>Measured in one trained transformer, for the number 427. Each row is the average of four heads, rounded.</figcaption>
</figure>

A transformer with one layer reads 81% of the numbers completely right, and with two it reads 99.6%. (The second layer also brings more weights.)

### Is it the attention, or everything around it?

From 59% for the LSTM to 99.6% for the transformer looks like a win for attention. But the transformer also has two layers, small networks and the adding. So we built another one, with an LSTM in the place of attention. The table says how many of the numbers each model reads completely right, all with about 150,000 weights.

| The part that remembers | One layer, without the transformer’s other parts | Two layers, with the transformer’s other parts |
| --- | --- | --- |
| LSTM | 59% | 95% |
| Attention | 98% (added to an LSTM) | 99.6% (this is the transformer) |

Read the first row. The LSTM goes from 59% to 95% without any attention. So the other parts close most of the gap by themselves. Attention without those parts does so too, with 98%.

For a fair comparison, change only the part that remembers. That is the last column: 95% with an LSTM, 99.6% with attention. With twelve digits the gap is wider, 76% against 99.5%.

<details class="numbers"><summary>For the curious: longer training, sizes and seconds</summary>

The plain LSTM gets 97% if it trains four times as long (one run). So one note can hold our short numbers, if the model has time to learn how. A list of 24 names is too much for it even then.

Our transformer has a list of 72 numbers for each token, and each of its 4 heads works with 18. GPT-3 was nearly the same with [bigger numbers](https://arxiv.org/abs/2005.14165): 96 layers, 96 heads and lists of 12,288. On our short texts, the same number of training steps took the LSTM 10 seconds and the transformer 22.

</details>

### The same number for all

[](#fig-five) gives one long number to the five models that write by themselves. (The BiLSTM is not one of them. It can only read, and needed another LSTM to write for it.)

<figure class="figure" id="fig-five" data-rnn="five">
<p class="chart-title">What each model writes for 904,817,263,544</p>
<dl class="writes">
<div><dt>Window</dt><dd>five hundred <b>fifty</b> <b>six</b></dd></div>
<div><dt>RNN</dt><dd>nine hundred four billion eight hundred <b>forty</b> seven million <b>three</b> hundred sixty <b>two</b> thousand <b>nine</b> hundred <b>seventy</b> <b>three</b></dd></div>
<div><dt>LSTM</dt><dd>nine hundred four billion eight hundred seventeen million two hundred sixty three thousand <b>four</b> hundred <b>fifty</b></dd></div>
<div><dt>LSTM + attention</dt><dd>nine hundred four billion eight hundred seventeen million two hundred sixty three thousand five hundred forty four</dd></div>
<div><dt>Transformer</dt><dd>nine hundred four billion eight hundred seventeen million two hundred sixty three thousand five hundred forty four</dd></div>
</dl>
<figcaption>A marked word says a wrong digit. The window also leaves out the first nine digits, and the LSTM the last one.</figcaption>
</figure>

When the window starts to write, it sees only `5 4 4 en`. So its answer lacks the first nine digits. The RNN keeps the start, “nine hundred four billion eight hundred”. Of the eight digits after that, it gets six wrong. The LSTM gets nine digits right and loses the last three. Right after reading, an LSTM’s note still holds the last digits ([](#fig-left-lstm)). But here 13 words come before them, and the note is edited at every one. With attention, all twelve are right.

[](#fig-race) covers all the test numbers. Look at the column for 8 digits. The window and the RNN get none right, the LSTM 53%, the LSTM with attention 98%, and the transformer nearly all. (The LSTM’s dip at 5 digits comes from German, its weakest language.)

<figure class="figure" id="fig-race" data-rnn="race">
<p class="chart-title">Numbers read completely right, in %, by how many digits they have</p>
<div class="strips" style="--n:10;--name:11rem">
<div class="head"><p>Digits</p><div class="cells"><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>12</i></div></div>
<div><p>Window of 4 tokens</p><div class="cells" role="img" aria-label="Window of 4 tokens. 3: 2%, 4: 0%, 5: 0%, 6: 0%, 7: 0%, 8: 0%, 9: 0%, 10: 0%, 11: 0%, 12: 0%"><i style="--v:0.018">2</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 3: 77%, 4: 51%, 5: 15%, 6: 4%, 7: 0%, 8: 0%, 9: 0%, 10: 0%, 11: 0%, 12: 0%"><i style="--v:0.772">77</i><i style="--v:0.505">51</i><i style="--v:0.153">15</i><i style="--v:0.038">4</i><i style="--v:0.003">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i></div></div>
<div><p>LSTM</p><div class="cells" role="img" aria-label="LSTM. 3: 98%, 4: 95%, 5: 72%, 6: 82%, 7: 73%, 8: 53%, 9: 55%, 10: 41%, 11: 29%, 12: 17%"><i style="--v:0.981">98</i><i style="--v:0.951">95</i><i style="--v:0.720">72</i><i style="--v:0.821">82</i><i style="--v:0.730">73</i><i style="--v:0.530">53</i><i style="--v:0.551">55</i><i style="--v:0.414">41</i><i style="--v:0.291">29</i><i style="--v:0.171">17</i></div></div>
<div><p>LSTM + attention</p><div class="cells" role="img" aria-label="LSTM + attention. 3: 100%, 4: 99+%, 5: 99%, 6: 99+%, 7: 99%, 8: 98%, 9: 97%, 10: 97%, 11: 96%, 12: 96%"><i style="--v:1.000">100</i><i style="--v:1.000">99+</i><i style="--v:0.990">99</i><i style="--v:0.996">99+</i><i style="--v:0.991">99</i><i style="--v:0.979">98</i><i style="--v:0.974">97</i><i style="--v:0.970">97</i><i style="--v:0.963">96</i><i style="--v:0.961">96</i></div></div>
<div><p>Transformer</p><div class="cells" role="img" aria-label="Transformer. 3: 99+%, 4: 100%, 5: 99+%, 6: 99+%, 7: 99+%, 8: 99+%, 9: 99%, 10: 99%, 11: 99%, 12: 99+%"><i style="--v:0.999">99+</i><i style="--v:1.000">100</i><i style="--v:1.000">99+</i><i style="--v:0.998">99+</i><i style="--v:0.997">99+</i><i style="--v:0.997">99+</i><i style="--v:0.992">99</i><i style="--v:0.994">99</i><i style="--v:0.991">99</i><i style="--v:0.995">99+</i></div></div>
</div>
<figcaption>9,000 questions about numbers that no model had seen. Every model has about 150,000 weights and had the same short training. The average of three runs. 99+ means 99.5 or more, but not all of them.</figcaption>
</figure>

[](#fig-try) runs all five in your browser. Three things to try:

- Give 427 to the window, and then 457. The answer is the same.
- Give 904817263544 to the RNN, the LSTM and the transformer. The first coral word comes later with the LSTM, and the transformer has none.
- Give 427 in German to LSTM + attention. Choose “sieben”, then “zwanzig”. The look jumps to the 7 and back to the 2.

<figure class="figure" id="fig-try" data-rnn-demo>
<p class="small">The model reads</p>
<ol class="tape"><li>4</li><li>2</li><li>7</li><li class="tag">en</li></ol>
<p class="look">This is one example. Trying your own number needs scripts.</p>
<div class="sheet"><p class="small">It writes</p><p class="words"><span class="word">four</span> <span class="word">hundred</span> <span class="word">twenty</span> <span class="word">seven</span> <span class="word">.</span></p></div>
<figcaption>All five models, running on your device. A coral word is not the right one for its place, so one word too many turns the rest coral as well. The shares can differ a little from the charts.</figcaption>
</figure>

**Say it:** older models read one word at a time and carried a note along. In a transformer, every word looks at all the words before it at once, thinks, and adds what it found. Then it does that again.

<h2 class="bare">Second stop</h2>

You are halfway, and the hardest step, the lookup, is behind you. You can now tell how models learned to remember. First they carried one note. Then they edited it. Then they kept a card for every word, and in the end they did without the note. Try these out loud before you open them.

<details class="qa"><summary>Why is one note not enough?</summary><p>It is written before anyone asks. An LSTM that heard 24 names and then the question was right 21% of the time. With the question first, it was always right.</p></details>
<details class="qa"><summary>How does attention find the right word?</summary><p>The word that needs something makes a request. It is compared with the label on every card. The cards that fit best give most of the answer.</p></details>
<details class="qa"><summary>What did the transformer take out, and what is that good for?</summary><p>The note that goes from word to word. Nobody has to wait for it any more, so the model can learn from all the words of a text at once.</p></details>

<h2 class="bare part">Part 3: What it costs</h2>

Attention has a cost. A card for every word takes memory, and working through all the words again for every new one takes time. This part makes both smaller.

If you are coming back after a break: a card has a label to search by and contents to use. In every layer, each word makes a request, compares it with the labels of the cards, takes a mix of their contents, and thinks. A **token** is one item on the tape: a digit, a word, the language or the full stop.

## The KV cache saves the old work

Our transformer writes 427 one word at a time, and for each new word it goes through the whole tape again. Look at what the 2 has to do.

1. **To write “four”**, the model reads `4 2 7 en`. The 2 may only look left, so it sees the 4 and itself. In each layer it makes its card, looks at those two, and thinks.
2. **To write “hundred”**, the model reads `4 2 7 en four`, from the start. The 2 does it all again. Everything new stands to its right, so it still sees only the 4 and itself. Its cards come out exactly the same.
3. **That second time was wasted.** Every new word lands to the right of the 2, where the 2 can’t see it. So the cards of the 2 never change.

The same is true of every token, so we keep the cards. Now “hundred” is written like this:

1. The 4, the 2, the 7 and `en` do nothing. Their cards are on a pile, kept from when “four” was written.
2. Only “four” goes through the model. In each layer it puts its own card on the pile, makes a request, compares it with all the labels on the pile, takes its mix, and thinks.
3. From what “four” has found, the last step picks the next word, “hundred”.

The old tokens are still looked at. They are just not worked out again.

This pile of cards kept from before is the **KV cache**. K is for key, the label. V is for value, the contents. There is no Q for query, because a request is used only once, by the word that makes it. In code it is one line for the labels, and the same again for the contents:

```python
# the old labels, then the new one
key = torch.cat([cache['key'], key], dim=2)
```

[](#fig-cache) counts the work. Take the row that ends in “hundred”. Without a cache, five tokens go through the model: 4, 2, 7, en and four. With one, only “four” does. For the whole answer, that adds up to 30 tokens without a cache and 8 with one.

<figure class="figure" id="fig-cache" data-draw="rnn/cache">
<figcaption>Violet tokens don’t go through the model again. The newest token only looks at their cards.</figcaption>
</figure>

We let the model write 300 test numbers both ways. The words were the same every time. In all, the tokens worked out fell from 64,576 to 6,282.

So a chat model has two different jobs. When it reads your question, all the tokens go through in one go, and the pile is built. When it writes the answer, the tokens go through one by one. Each looks through the pile and adds its own cards.

Two texts that begin the same can also use the same pile. `4 2 7 en` and `4 2 7 de` both start with 4, 2, 7, so those cards are made once and serve both. With the language first, `en 4 2 7` and `de 4 2 7`, nothing can be used twice, because every digit has looked at a different first token. That is why, in the text you give a chat model (the **prompt**), the parts that never change belong at the top. If the current time stands there, everything after it has to be worked out again.

<details class="numbers"><summary>For the curious: how much time it saves</summary>

We timed one more word on a bigger transformer (untrained, 151 million weights, on an Nvidia A100). With 4,096 tokens on the tape it takes 11.4 ms (thousandths of a second) without a cache and 5.3 ms with one. With 1,024 tokens a cache saves nothing yet: 4.8 ms without, 5.4 ms with. Most of that goes into starting many little programs on the chip, with or without a cache.

</details>

**Say it:** a chat model writes one word at a time. It keeps its work on the earlier words, so each time it only has to work out the newest one.

## Fetching is slower than computing

You want to cook an omelette. The ingredients are in a store room down the hall, and your worktop has room for one of them at a time. Eggs, butter, onions, cheese, salt: that makes five walks. Now cook twenty omelettes. How many walks? Still five, if you use each ingredient for all twenty before you take it back.

A **GPU**, the chip that models run on, works in the same kind of kitchen.

- The store room is its big **store**, where all the numbers wait.
- The worktop is its small **workbench**, where it does the sums.
- The hall is a **narrow door** between the two. Fetching everything once, all five walks together, is one **trip** through that door.

[](#fig-door) has the sizes. The sums are fast. Getting the numbers to the workbench is slow.

<figure class="figure" id="fig-door" data-draw="rnn/door">
<figcaption>The two memories of a GPU, with the sizes and speeds of a 40 GB Nvidia A100, from the <a href="https://arxiv.org/abs/2205.14135">FlashAttention paper</a>. The workbench is about 2,000 times smaller and 13 times faster. 1.5 TB/s means that 1,500 GB get through in a second.</figcaption>
</figure>

The ingredients are the **weights**, the numbers that training has set. They are the same for everybody. One omelette is one token of one person’s chat. It goes through the model as a list of numbers.

We timed this with 537 MB of weights, as a stand-in for a small part of a model.

1. **One list.** All the weights come through the door. Each is used for one small sum and makes room for the next. That takes 0.43 ms (thousandths of a second).
2. **64 lists**, say one token each from 64 people’s chats. All the weights come through the door, still only once. Each is used for 64 small sums. That takes 0.46 ms.

[](#fig-fetch) shows what this means for a single list. Read the second row: 0.46 ms for 64 lists is 0.007 ms for each, about 60 times less than for a list that travels alone.

<figure class="figure" id="fig-fetch" data-rnn="fetch">
<p class="chart-title">Time for each list, when several use the same trip</p>
<ul class="bars">
<li><p>1 list <span class="small">whole trip: 0.43 ms</span></p><p class="value">0.43 ms</p><div class="track"><i class="" style="left:0;width:100.00%"></i></div></li>
<li><p>64 lists <span class="small">whole trip: 0.46 ms</span></p><p class="value">0.007 ms</p><div class="track"><i class="" style="left:0;width:1.67%"></i></div></li>
<li><p>256 lists <span class="small">whole trip: 0.60 ms</span></p><p class="value">0.002 ms</p><div class="track"><i class="" style="left:0;width:0.55%"></i></div></li>
<li><p>1,024 lists <span class="small">whole trip: 2.2 ms</span></p><p class="value">0.002 ms</p><div class="track"><i class="" style="left:0;width:0.50%"></i></div></li>
</ul>
<figcaption>On an A100, the middle one of 30 runs. From about 256 lists on, the GPU waits for the sums and no longer for the door.</figcaption>
</figure>

When a chat model reads your question, all its tokens can use the same trip. When it writes, your chat brings only one token at a time. So AI services **batch**: they let the tokens of many people’s chats use one trip.

**Say it:** for the chips that run AI, the sums are fast and fetching the numbers is slow. So once the model’s weights are fetched, they are used for many people at once.

## What the cache costs

An RNN’s note is as big after a million words as after one. The pile of cards grows with every word. How much does one token add? In our transformer:

- 2 layers, and every layer keeps its own cards,
- 4 heads in each layer (the looks that run side by side), and every head has its own card,
- 2 lists on each card, the label and the contents,
- 18 numbers in each list.

That is 2 × 4 × 2 × 18 = 288 numbers for each token. Our LSTM carries 248 numbers in all, its note and the copy it shows, however long the text gets. So after the very first token the transformer already keeps more. After 40 tokens it is 11,520 numbers against 248, as [](#fig-state) shows.

<figure class="figure" id="fig-state" data-rnn="state">
<p class="chart-title">How many numbers a model has to keep</p>
<div class="lines named" role="img" aria-label="The transformer’s line rises evenly from 0 to 11,520 numbers after 40 tokens. The LSTM’s line stays flat at 248 numbers."><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100"/><path class="grid" d="M0 58.33H100"/><path class="grid" d="M0 16.67H100"/><path class="a" d="M0.00 100.00L100.00 4.00"/><path class="c" d="M0.00 97.93L100.00 97.93"/></svg><span class="y" style="top:100.00%">0</span><span class="y" style="top:58.33%">5,000</span><span class="y" style="top:16.67%">10,000</span><span class="x" style="left:0.00%">0</span><span class="x" style="left:25.00%">10</span><span class="x" style="left:50.00%">20</span><span class="x" style="left:75.00%">30</span><span class="x" style="left:100.00%">40</span><span class="end" style="top:4.00%">Transformer</span><span class="end" style="top:97.93%">LSTM</span></div>
<p class="under">tokens read so far</p>
<figcaption>Worked out from the sizes of our two models, which have about 150,000 weights each.</figcaption>
</figure>

Now a large model. [DeepSeek-V3](https://arxiv.org/abs/2412.19437) has 61 layers, each with 128 heads, and lists of 128 numbers. If every head had its own card, one token would leave 61 × 128 × 2 × 128 = 2 million numbers. At 2 bytes for each number, that is **4 MB for one single token**.

The cards wait in the store, so they have to come through the narrow door as well. For one new word, the GPU fetches two things:

| What is fetched | Whose is it? | Does it grow? |
| --- | --- | --- |
| All the weights | Everybody’s, so many chats can use one trip | No |
| This chat’s pile of cards | Only this chat’s, so no other chat can use the trip | Yes, with every token |

The growing pile is one reason why a chat model has a **context window**, the longest text it can take in at all. (It isn’t the small model from part 1, but the limit is the same: what doesn’t fit, the model can’t see.)

What helps is to keep less for each token. [](#fig-sharing) shows the plain way and two smaller ones.

<figure class="figure" id="fig-sharing" data-draw="rnn/sharing">
<figcaption>What one token leaves on the pile in one layer. The four heads always make their own requests. Only what is kept changes.</figcaption>
</figure>

1. **Each head keeps its own card.** Four requests, four cards.
2. **All four heads use the same card.** Four requests, one card, a quarter of the size. Our model still gets 99.5% of the numbers completely right this way, against 99.6%. In large models it costs [some quality](https://arxiv.org/abs/2305.13245), so most take a middle way: the heads form groups, and each group has one card.
3. **One short list is kept.** The model has learned to squeeze what a token must keep into one short list. When a later word looks back, each head makes its own card from that list. That is a little extra work, but far less than working the old token out again.

[](#table-bill) works this out for DeepSeek-V3, which uses the short list. With a card for every head, the pile of a chat with a million tokens would fill fifty GPUs of 80 GB each. With the short list, the pile fits on one. One card for all heads would be smaller still, but then all heads have to search the same labels.

| What is kept | For one token | For a million tokens | How many GPUs of 80 GB a million tokens fill |
| --- | --- | --- | --- |
| A card for every head | 4 MB | 4,000 GB | 50 |
| One card for each of 8 groups of 16 heads (**GQA**) | 0.25 MB | 250 GB | just over 3 |
| One card for all heads (**MQA**) | 0.03 MB | 31 GB | less than half |
| One short list of 576 numbers in each layer (**MLA**) | 0.07 MB | 70 GB | nearly 1 |

*Table: Four ways to keep the past, worked out for the same large model. DeepSeek-V3 uses the last one. {#table-bill}*

The short names stand for grouped-query, multi-query and multi-head latent attention.

**Say it:** a long chat is a lot of work because the model keeps something for every word, and fetches all of it again for each new one. So newer models keep less for each word.

## FlashAttention never stores the table

When a chat model reads your text, all the words look back in one go. That makes a **score table**, with a row for each word that looks and a column for each word it could look at. `4 2 7 en` needs a table of 4 × 4 = 16 scores. Eight tokens need 8 × 8 = 64. Twice the text, four times the table. (A word may only look left, so nearly half of the table stays empty. The plain way makes room for all of it anyway.)

For 16,384 tokens the table has 268 million places, for each head. With 8 heads and 2 bytes for each score, that is 4.3 GB. The plain way holds two such tables for a moment, one with the scores and one with the shares. That makes 8.6 GB, and the workbench has room for 20 MB. So the tables go out through the narrow door and come back in, only to be thrown away. All we wanted was the mix.

Small pieces of the table would fit, but working in pieces seems impossible. To turn a score into a share, you divide by the total of its whole row, so you would need the whole row first.

But say you want the average height of the people leaving a cinema. You don’t have to line them all up. You stand at the exit and keep two running totals: how many people so far, and all their heights added up. At the end you divide.

The mix is an average too. The contents are the heights, and a word with a high score counts as many people. As in step 4 of the lookup in part 2, a score of 3 gives *e* × *e* × *e* = 20.09.

Take one row of the table, so one word that looks back at three others (made-up numbers):

| Score of the word it looks at | Counts as this many people | Its contents (their height) | People so far | Heights so far, added up |
| --- | --- | --- | --- | --- |
| 1 | 2.72 | 10 | 2.72 | 27.2 |
| 3 | 20.09 | 20 | 22.80 | 428.9 |
| 2 | 7.39 | 30 | 30.19 | 650.6 |

Read the line with score 3. This word counts as 20.09 people, each 20 tall. So 20.09 × 20 = 401.7 is added to the 27.2, which makes 428.9. (We calculate with more digits than we show.) At the end, 650.6 / 30.19 = 21.55, the same as with all three words at once. And each score could be forgotten once it was counted.

The same works for a small square of scores at a time, a **tile**, which fits on the workbench. Every row has two running totals of its own. In [](#fig-tiles), tile 2 holds the scores that “7” and “en” give to the 4 and the 2. They are worked out, added to the totals of those two rows, and forgotten. Tile 3 adds the rest of the same two rows. After the last tile, every row divides its two totals and has its mix.

<figure class="figure" id="fig-tiles" data-draw="rnn/tiles">
<figcaption>Rows are the words that look, columns the words they look at. The numbers give the order of the tiles.</figcaption>
</figure>

This is **FlashAttention**: ordinary attention, worked out tile by tile with running totals, so that the score table is never stored. [](#fig-flash) shows the memory it needs. At 16,384 tokens that is 17 MB, against 8.6 GB for the plain way.

<figure class="figure" id="fig-flash" data-rnn="flash">
<p class="chart-title">Working memory for one look back over the whole text</p>
<ul class="bars pairs">
<li><p>4,096 tokens, plain</p><p class="value">541 MB</p><div class="track"><i class="lost" style="left:0;width:1.57%"></i></div></li>
<li><p>4,096 tokens, FlashAttention</p><p class="value">4 MB</p><div class="track"><i class="gradient" style="left:0;width:0.01%"></i></div></li>
<li><p>16,384 tokens, plain</p><p class="value">8.6 GB</p><div class="track"><i class="lost" style="left:0;width:25.02%"></i></div></li>
<li><p>16,384 tokens, FlashAttention</p><p class="value">17 MB</p><div class="track"><i class="gradient" style="left:0;width:0.05%"></i></div></li>
<li><p>32,768 tokens, plain</p><p class="value">34.4 GB</p><div class="track"><i class="lost" style="left:0;width:100.00%"></i></div></li>
<li><p>32,768 tokens, FlashAttention</p><p class="value">35 MB</p><div class="track"><i class="gradient" style="left:0;width:0.10%"></i></div></li>
</ul>
<figcaption>One layer with eight heads, on an A100. The bars of FlashAttention are too short to see, or nearly.</figcaption>
</figure>

It is faster too: 12 ms at 32,768 tokens, against 82 ms. Two things are easy to get wrong.

- **It is not an approximation.** At these lengths, no number in the two answers differed by more than 0.002, which is rounding.
- **It doesn’t do fewer sums.** Twice the text is still four times the sums. It is faster because less goes through the narrow door (9 times less in a test in the [2022 paper](https://arxiv.org/abs/2205.14135)).

And don’t mix it up with the KV cache. One forgets, the other keeps:

| | What it is about | What it does with it | When it helps |
| --- | --- | --- | --- |
| **FlashAttention** | Scores: every word against every word | Forgets them. Each is needed only once | Reading a long text |
| **KV cache** | Cards: a label and contents for every word | Keeps them. Every later word needs them | Writing, one word at a time |

**Say it:** the model needs an average over a very long list. It keeps running totals and never stores the list, the way you could work out the average height of a crowd as it walks past.

## A small model guesses ahead

Batching lets many people use one trip. But your own chat still waits for a whole trip, all the weights through the narrow door, to get one word. Several of your words could use the same trip, if only we knew them already.

We can guess them. In our test the LSTM from part 1 plays the small model that guesses, and the transformer the big one that checks. The LSTM gets many whole numbers wrong, but most single words right.

They write 3,869,010, which is “three million eight hundred sixty nine thousand ten”. The first trip has put “three million eight hundred sixty” on the tape. This is the second:

1. The LSTM guesses the next four words: “nine thousand one hundred”.
2. The transformer reads “sixty” and the four guesses, all in one trip. At every word it says which one should come next. (The last step can do that for each word it reads, not only for the last.)
3. After “sixty” it says “nine”. That was the guess, so “nine” stays.
4. After “nine” it says “thousand”. That was the guess too, so “thousand” stays.
5. After “thousand” it says “ten”. The guess was “one”. So “one” is struck out, and “ten” takes its place.
6. The guess “hundred” came after the wrong “one”, so it is thrown away too.

This trip gave three words: “nine thousand ten”. [](#fig-guess) shows all three trips. By itself the transformer would need nine trips, one for each word and one for the full stop.

<figure class="figure" id="fig-guess" data-draw="rnn/guess">
<figcaption>These are the real guesses. In trip 1 all four are right, and the transformer also says what comes after them, “sixty”. In trip 3 only the full stop is left.</figcaption>
</figure>

Why can it check four words at once, when it writes only one at a time? It writes one at a time because the next word is missing. The guesses fill the gap, so it can read them in one go, like a question. As long as they are right, it says exactly what it would have said by itself.

This is **speculative decoding**. [](#fig-trips) has the count for 300 numbers. Alone, the transformer needs 3,906 trips, one for each word and full stop. With the LSTM’s guesses it needs 980. The window model from part 1 is a poor guesser and helps less. The words are the same all three times, because the transformer has the last say on each.

<figure class="figure" id="fig-trips" data-rnn="trips">
<p class="chart-title">Trips of the big model to write 300 numbers (less is better)</p>
<ul class="bars">
<li><p>No guesser</p><p class="value">3,906</p><div class="track"><i class="" style="left:0;width:100.00%"></i></div></li>
<li><p>The window model guesses</p><p class="value">2,707</p><div class="track"><i class="" style="left:0;width:69.30%"></i></div></li>
<li><p>The LSTM guesses</p><p class="value">980</p><div class="track"><i class="gradient" style="left:0;width:25.09%"></i></div></li>
</ul>
<figcaption>The guesser’s own trips are not counted. Our guessers are as big as our transformer. Real ones are far smaller than the model they help, so their trips take little time.</figcaption>
</figure>

**Say it:** a small model guesses the next few words, and the big model checks them all in one go. You get the same words, and the big model has to run far less often.

## Many experts, few at work

After a word has looked back, it thinks: it goes alone through a small network. Most of a transformer’s weights are in these small networks, and so far every word uses all of them.

Picture a help desk with eight people, and someone at the entrance who sends each visitor to one of them. All eight have to be there all day, but each visitor takes up the time of only one.

Now put eight small networks in the place of one, and send the 7 through. (The shares are made up.)

1. The 7 comes in as its list of numbers.
2. A few weights do the job at the entrance. They turn that list into eight shares: 40% for number 5, 37% for number 2, a little for each of the others.
3. Number 5 has the biggest share, so the 7 goes there. The other seven do no sums at all.
4. The answer of number 5 is added to the 7’s list, at 40% strength. That is how the choice is learned: if the answer helped, training turns the 40% up.

The eight small networks are the **experts**, the part at the entrance is the **router**, and the whole thing is a **mixture of experts**, or **MoE**. Our router picks one expert. Large models usually pick several. [](#fig-experts) shows one token on its way.

<figure class="figure" id="fig-experts" data-draw="rnn/experts">
<figcaption>All eight experts have to be stored. For this token, only expert 5 runs.</figcaption>
</figure>

What is the gain? More weights can hold more of what training teaches, and the sums for each token stay the same. In [Google’s test](https://arxiv.org/abs/2101.03961), a model with experts became as good as a plain one in a seventh of the training time, with as many sums for each token. Such a model has two sizes, and people mix them up:

| Size of DeepSeek-V3 | How many weights | What this number decides |
| --- | --- | --- |
| **Stored** | 671 billion | How much memory it needs, because the next token may want any expert |
| **Used for each token** | 37 billion, about 1 in 18 | How many sums a token takes |

The gain comes in large models. One as small as ours hardly notices.

Don’t picture a history expert and a biology expert. The experts start out random, and each learns only from the tokens it gets, so they grow apart. But ours didn’t each take a language. A [study of three larger models](https://arxiv.org/abs/2604.02178) found small, odd jobs, such as closing brackets or the endings of chemical names.

<details class="numbers"><summary>For the curious: experts in a model as small as ours</summary>

[](#fig-moe) is a separate test, with numbers in 29 languages. The eight experts read 1.8% of the numbers wrong. One small network, as big as what each token uses, gets 1.9%. One big network, about as big as all eight together, gets 1.1%.

<figure class="figure" id="fig-moe" data-rnn="moe">
<p class="chart-title">Weights stored and used for each token, and numbers read wrong (less is better)</p>
<ul class="bars pairs">
<li><p>One small network, stored <span class="small">1.9% of the numbers read wrong</span></p><p class="value">1,988</p><div class="track"><i class="" style="left:0;width:15.08%"></i></div></li>
<li><p>One small network, used</p><p class="value">1,988</p><div class="track"><i class="gradient" style="left:0;width:15.08%"></i></div></li>
<li><p>Eight experts, stored <span class="small">1.8% of the numbers read wrong</span></p><p class="value">13,184</p><div class="track"><i class="" style="left:0;width:100.00%"></i></div></li>
<li><p>Eight experts, used</p><p class="value">1,984</p><div class="track"><i class="gradient" style="left:0;width:15.05%"></i></div></li>
<li><p>One big network, stored <span class="small">1.1% of the numbers read wrong</span></p><p class="value">12,464</p><div class="track"><i class="" style="left:0;width:94.54%"></i></div></li>
<li><p>One big network, used</p><p class="value">12,464</p><div class="track"><i class="gradient" style="left:0;width:94.54%"></i></div></li>
</ul>
<figcaption>The weights of the small networks in one layer, with the router. Numbers of up to four digits, 6,000 questions, the average of six runs.</figcaption>
</figure>

</details>

<details class="numbers"><summary>For the curious: what if every token wants the same expert?</summary>

An expert that is picked a little more is trained a little more, gets better, and is picked even more. So the router’s shares get a small **nudge**: a little off for busy experts, a little extra for idle ones. Say number 5 is busy and its 40% counts as 35%, while the 37% of number 2 counts as 39%. Then the 7 goes to number 2.

In our test the busiest expert got 48% of the tokens without the nudge and 28% with it. An even split would be 12.5%. (Both are the worst of three runs, and our small model read no better for it.)

</details>

**Say it:** a mixture of experts is a help desk. All the experts have to be there, but each word goes to only one or a few. So a model can store far more than it uses for any one word.

<h2 class="bare">Third stop</h2>

Three parts done, two to go. You can now say why a chat model is so much work to run, and what helps. The sums are fast, the fetching is slow, and the pile of cards grows with every word.

| Trick | What it saves | Same answer? |
| --- | --- | --- |
| KV cache | Working out old words again | Yes |
| Batching | Trips for the weights | Yes |
| One card for all heads (our model) | Memory, and fetching the pile | No, but as good here: 99.5% right, against 99.6% |
| FlashAttention | Memory for the score table | Yes, up to rounding |
| Guessing ahead | Trips of the big model | Yes |
| Experts (our model) | Sums, but no memory | No. Eight experts read 1.8% of the numbers wrong, one network as big as all eight 1.1% |

Try these three out loud before you open them.

<details class="qa"><summary>FlashAttention throws its scores away, and the KV cache keeps its cards. Why is each of them right?</summary><p>A score is needed once, for one word’s mix. A card is needed by every word that comes later, and it never changes, so it is worth keeping.</p></details>
<details class="qa"><summary>A model writes one word at a time. How can it check four guessed words at once?</summary><p>It writes one at a time only because the next word is missing. The guesses fill the gaps. It keeps them up to the first wrong one, and puts its own word there.</p></details>
<details class="qa"><summary>A model stores 671 billion weights and uses 37 billion for each word. Why can’t you leave the rest out?</summary><p>Because the next word may be sent to any of the experts. They all have to be ready, like the people at a help desk. You save sums, not memory.</p></details>

<h2 class="bare part">Part 4: The old ideas come back</h2>

The RNN had two habits. It carried one note that never grew, and it put its own result through the same weights again and again. The transformer dropped both. In 2026 both are back in large models. We look at why, and then read a real sentence about one of them.

If you are coming back after a break: an RNN carries one **note** from word to word. Attention keeps a **card** for every word, with a label to search by and contents to use. The word that asks makes a **request** and compares it with the labels. And whatever a GPU needs has to come through a slow, **narrow door**.

## The RNN comes back

The pile of cards never stops growing, and for every new word all of it has to come through the narrow door again. The RNN’s note never grew. Could one sheet of fixed size do the work of the pile?

Take a sheet with two **pigeonholes**, places for one number each, like the slots of the LSTM. We read 425 one digit at a time. (Say we know that it has three digits, so the 4 must be hundreds.) As on the cards, each digit has a label and contents. The contents are just the digit. The label says how much of it goes into each pigeonhole. “Hundreds” is [1, 0]: all into the first, nothing into the second. “Tens” is [0, 1].

1. **Write the 4,** under “hundreds”. 4 × [1, 0] = [4, 0], and we add that to the empty sheet.
2. **Write the 2,** under “tens”. 2 × [0, 1] = [0, 2] is added, and the sheet says [4, 2].
3. **Ask for the hundreds.** The request is [1, 0], the same as the label. Take 1 × the first pigeonhole and 0 × the second, and add them up: 1 × 4 + 0 × 2 = 4. Right.

The 4 went onto the sheet the moment we read it, before anyone had asked. After that we could throw it away. The sheet stays the same size, however many digits come.

Attention can’t work ahead like this, because of its shares. A share depends on the scores of all the cards, and there are no scores before the request is there. So every card has to be kept until then. Now leave the shares out, and let the plain score say how much of the contents to take. Only multiplying and adding are left, and then the order is free: (2 × 3) × 4 and 2 × (3 × 4) are both 24. Say the 2 is the request, the 3 a label and the 4 its contents. We can do label × contents when a word is read, and the request can come later.

Attention without the shares is called **linear attention**: twice the text means twice the work, not four times. Look at what we have made: one sheet goes from word to word and is changed at each. That is an RNN. The [2020 paper](https://arxiv.org/abs/2006.16236) that pointed this out is called “Transformers are RNNs”. (Unlike an LSTM, it can learn from many words at a time, because its steps only multiply and add.)

Now the 5 arrives. Both pigeonholes are taken, so its label, “ones”, has to use a bit of each: [0.6, 0.8]. [](#fig-sheet) shows two ways to write it.

**Only adding.** 5 × [0.6, 0.8] = [3, 4], so the sheet goes from [4, 2] to [7, 6]. Ask for the ones: 0.6 × 7 + 0.8 × 6 = 9. Wrong. Ask for the hundreds: 7. Wrong too.

**Rub out first.** We look before we write.

1. Ask what the sheet says under “ones” now: 0.6 × 4 + 0.8 × 2 = 4. Nobody wrote that. It comes from the hundreds and the tens together.
2. Rubbing out this 4 and writing a 5 comes to 5 − 4 = 1.
3. So add only 1 × [0.6, 0.8]. The sheet says [4.6, 2.8].
4. Ask for the ones again: 0.6 × 4.6 + 0.8 × 2.8 = 5. Right. The hundreds now say 4.6 and the tens 2.8, each a little off.

<figure class="figure" id="fig-sheet" data-draw="rnn/sheet">
<figcaption>The same 5, written onto the same sheet in two ways. Why 0.6 and 0.8? Because 0.6 × 0.6 + 0.8 × 0.8 = 1. So on an empty sheet, a 5 written under this label comes back as 5.</figcaption>
</figure>

Writing only the difference is the **delta rule** (“delta” is another word for difference). The newest entry comes out right, and the older ones suffer a little.

Our sheet is **full**: it has three labels and only two pigeonholes, so the labels have to overlap. There are two ways to clear out old things:

| | What it changes | Does it look at the sheet first? |
| --- | --- | --- |
| **Fading** | Everything gets a little weaker, for example × 0.9 | No |
| **Rubbing out first** | What the sheet says under one label | Yes |

Fading works like the LSTM’s `keep` gate, but the new word alone decides how much. **Kimi Delta Attention**, or KDA, does both at every word. It is in [Kimi K3](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf), a model of 2026 with 2.8 trillion weights.

How much fits? We wrote pairs of a name and a digit onto a sheet with 64 pigeonholes, then gave each name and asked for its digit. Each label is 64 random numbers, one for each pigeonhole, so the labels overlap a little from the start. [](#table-full) has the result for 32 pairs and for 128, twice as many as there are pigeonholes.

| How the pairs are kept | 32 pairs: right among all 32 | 128 pairs: right among all 128 | 128 pairs: right among the newest 8 |
| --- | --- | --- | --- |
| A sheet, only adding | 98.9% | 74.5% | 73.6% |
| A sheet, rubbing out first | 96.6% | 52.9% | 100% |
| Attention, a card for each pair | 100% | 100% | 100% |

*Table: Digits that come back right, the average of 200 tries, with no training. A blind guess gets 10%. A pigeonhole holds ten numbers here, one for each digit from 0 to 9, and the highest wins. For attention, the scores are scaled up so that the best match wins. {#table-full}*

Take the 128 pairs. If the sheet only adds, about 74 in 100 digits come back, old or new. If it rubs out first, only 53 in 100 do, which is worse. But the newest 8 all come back. Rubbing out doesn’t make the sheet bigger. It decides who suffers when it is full. That is often what we need. If a text says that we meet on Monday, and later moves it to Friday, you want Friday.

A long text fills the sheet, so many new models use both, sheets and cards. In Kimi K3, three layers with a sheet are followed by one with cards, again and again. In all, 69 have a sheet, and 24 have cards, the very last one included. Nobody chooses between them. Every word goes through all 93, and each layer adds what it found to that word’s own list of numbers. So where a sheet was blurry, a later layer can add the exact answer.

**Say it:** some new models don’t keep something for every word any more. They keep one sheet that never grows. When it is full, old things get blurry, so a few parts of the model still keep everything and look it up.

## A looped transformer goes round again

Here are six clues: `owl → bee`, `hen → fox`, `bee → cat`, `cat → ant`, `fox → owl`, `ant → hen`. Each one says where to go next. Start at fox and follow three clues. Where do you end up?

At cat. And you couldn’t look up the second clue before you had read the first.

Now a transformer gets the puzzle. Each clue is one token, and a last token says where to start. A layer looks back once, so it can follow one clue. But we can send the tokens through the same layer again. Each time through is a **pass**, and [](#fig-trail) shows three.

1. **First pass.** The last token holds “fox”, so its request is “who starts with fox?” The card of `fox → owl` has the label “fox” and the contents “owl”. Now the token holds “owl”.
2. **Second pass.** Same layer, same weights. But the token holds “owl”, so its request is “who starts with owl?” It gets “bee”.
3. **Third pass.** “Who starts with bee?” It gets “cat”, and the last step writes that down.

<figure class="figure" id="fig-trail" data-draw="rnn/trail">
<figcaption>What each pass has to find. The layer stays the same. Only what the token holds changes.</figcaption>
</figure>

An ordinary transformer needs a new layer for each step, with new weights that have to fit in memory. A **looped transformer** uses the same layers again, as in [](#fig-turned).

<figure class="figure" id="fig-turned" data-draw="rnn/turned">
<figcaption>The same letter means the same weights. The RNN hands its result to the next word. The other two hand it up, to the next layer or to the same one again.</figcaption>
</figure>

In code, one line changes. (Code calls a layer a block.)

```python
# before: each layer once
for block in self.blocks: x = block(x)
# now: the same layers, round after round
for block in list(self.blocks) * loops: x = block(x)
```

What goes round, `x`, is a list of numbers for each token, not words. Only after the last pass does the last step pick a word. For the next word, all the passes happen again.

The idea is from 2018, when it was called the [Universal Transformer](https://arxiv.org/abs/1807.03819). Large models do it now. [GLM-5.4](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/) stores 78 layers and sends the text through the middle 28 twice, so 78 + 28 = 106 layers run. [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) stores 24 and sends it through the middle 12 three times, so 24 + 12 + 12 = 48 run.

Back to reading numbers aloud. Our transformer with one layer gets 81% of them completely right. Trained to make two passes, it gets 99%, with twice the work and not one weight more. With four passes it gets 99.8%. Four different layers get 99.9%, with 3.2 times the weights. (Not 4 times, because the first and the last step don’t grow.)

The one trained with four passes can also make fewer, or more. Here it writes 813502:

| How many passes it makes | What it writes (wrong words in bold) |
| --- | --- |
| 1 | eight hundred **twenty** thousand **sept** |
| 2 | eight hundred thirteen thousand five hundred **ten** |
| 3 to 7 | eight hundred thirteen thousand five hundred two (right) |
| 8 | eight hundred **thirty three** thousand five hundred two |

Each row is a new try, with that many passes for every word. With one pass it even slips in a French word, “sept” for seven. With eight it is wrong again, too far from the four it practised with. In [](#fig-rounds) you can try your own numbers.

<figure class="figure" id="fig-rounds" data-rnn-demo="loop">
<p class="small">The model reads</p>
<ol class="tape"><li>8</li><li>1</li><li>3</li><li>5</li><li>0</li><li>2</li><li class="tag">en</li></ol>
<p class="look">This is one example, with two passes. Trying your own number needs scripts.</p>
<div class="sheet"><p class="small">It writes</p><p class="words"><span class="word">eight</span> <span class="word">hundred</span> <span class="word">thirteen</span> <span class="word">thousand</span> <span class="word">five</span> <span class="word">hundred</span> <span class="word wrong">ten</span> <span class="word">.</span></p><p class="truth">The right answer is “eight hundred thirteen thousand five hundred two”.</p></div>
<figcaption>A model with one layer and 83,848 weights in all, running on your device. It was trained to make four passes. Try one, then three, then eight passes. One word too many turns all the rest coral.</figcaption>
</figure>

Now the clues again, this time with sixteen names. We trained two models on trails of one to four clues, then gave them up to twelve. One has four layers. It always runs all four, so we tell it how many clues to follow. The other has a single layer and makes one pass for each clue. [](#fig-far) shows how far they got.

<figure class="figure" id="fig-far" data-rnn="far">
<p class="chart-title">Trails followed to the right name, in %, by how many clues they have</p>
<div class="strips" style="--n:12;--name:9.5rem">
<div class="head"><p>Clues</p><div class="cells"><i>1</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>12</i></div></div>
<div><p>Four layers</p><div class="cells" role="img" aria-label="Four layers. 1: 100%, 2: 100%, 3: 46%, 4: 13%, 5: 1%, 6: 1%, 7: 1%, 8: 2%, 9: 2%, 10: 0%, 11: 0%, 12: 2%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.460">46</i><i style="--v:0.129">13</i><i style="--v:0.012">1</i><i style="--v:0.006">1</i><i style="--v:0.011">1</i><i style="--v:0.022">2</i><i style="--v:0.016">2</i><i style="--v:0.004">0</i><i style="--v:0.005">0</i><i style="--v:0.022">2</i></div></div>
<div><p>One layer, looped</p><div class="cells" role="img" aria-label="One layer, looped. 1: 100%, 2: 100%, 3: 100%, 4: 100%, 5: 99.9%, 6: 99.7%, 7: 98%, 8: 92%, 9: 80%, 10: 64%, 11: 47%, 12: 32%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.999">99+</i><i style="--v:0.997">99+</i><i style="--v:0.980">98</i><i style="--v:0.924">92</i><i style="--v:0.795">80</i><i style="--v:0.637">64</i><i style="--v:0.471">47</i><i style="--v:0.323">32</i></div></div>
<div><p>One layer, writing down each name</p><div class="cells" role="img" aria-label="One layer, writing down each name. 1: 100%, 2: 100%, 3: 100%, 4: 100%, 5: 100%, 6: 100%, 7: 100%, 8: 100%, 9: 100%, 10: 100%, 11: 100%, 12: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>In training no trail had more than four clues. A blind guess among the sixteen names gets about 6%. Past four clues, the four layers score lower still, because they mostly give a name from earlier on the trail. 4,000 trails for each length, the average of three runs.</figcaption>
</figure>

Read the column for three clues. The four layers get 46 in 100 right, although they had three times the training. The loop gets all of them, probably because it learns the move once and four layers have to learn it four times. (The loop also stops after the last clue. If four layers may stop there too, they get 70 in 100.) For longer trails it just makes more passes. After seven or eight it gets lost more and more often. What it hands on is a list of numbers, and small errors in it add up, as in the RNN’s note.

The last row is the same single layer, but after each clue it *writes the name down* and starts afresh from that name. A chatbot does the same when it writes down its thinking before it answers. That is a **chain of thought**, and it is [a loop as well](https://arxiv.org/abs/2502.17416):

| | More passes inside the model | Thinking written down |
| --- | --- | --- |
| What the next step gets | Lists of numbers | Words |
| Can we read it? | Hardly, which [worries people who work on safety](https://www.transformernews.ai/p/what-is-neuralese-openai-astra-chain-of-thought-recurrent-depth) | Yes |
| Do small errors add up? | Yes | No. A name is right or wrong, but a wrong one is carried on |
| What one more step costs | One more pass through the looped layers | At least one more word, so a run through the whole model |
| Our trails with twelve clues | 32% right | 100% right |

A loop can’t do everything:

- **It saves weights, not time.** Every pass is work, and usually leaves its own cards on the pile too.
- **It gives more steps, not more facts.** Reading a page twice doesn’t add a page. [We gave a compressed copy of GLM-5.4 four passes instead of two](/posts/2026/glm-5-4-loop.html). Simple sums in its head went from 64% right to 95%. (A third to a half of that gain needs no extra pass and comes from another change.) Questions about facts stayed at 84%.

<details class="numbers"><summary>For the curious: why can one more pass spoil the answer?</summary>

[](#fig-used) has three models that read numbers aloud, with fewer and more passes than they were trained with. Take the second row. Two passes give 99%, and a third brings it down to 67%. In training, the result of the second pass always went to the last step. So in a third pass the layer gets something it has never seen as input. After only one pass the work is half done, and the last step can’t read it.

The loop that follows clues did go further, perhaps because it had practised with one, two, three and four passes.

<figure class="figure" id="fig-used" data-rnn="used">
<p class="chart-title">Numbers read completely right, in %, by how many passes the layer makes</p>
<div class="strips" style="--n:8;--name:10.5rem">
<div class="head"><p>Passes</p><div class="cells"><i>1</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i></div></div>
<div><p>Trained with one pass</p><div class="cells" role="img" aria-label="Trained with one pass. 1: 81%, 2: 2%, 3: 0%, 4: 0%, 5: 0%, 6: 0%, 7: 0%, 8: 0%"><i style="--v:0.808">81</i><i style="--v:0.025">2</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i><i style="--v:0.000">0</i></div></div>
<div><p>Trained with two passes</p><div class="cells" role="img" aria-label="Trained with two passes. 1: 0%, 2: 99%, 3: 67%, 4: 12%, 5: 1%, 6: 0%, 7: 0%, 8: 0%"><i style="--v:0.003">0</i><i style="--v:0.994">99</i><i style="--v:0.674">67</i><i style="--v:0.122">12</i><i style="--v:0.014">1</i><i style="--v:0.002">0</i><i style="--v:0.001">0</i><i style="--v:0.000">0</i></div></div>
<div><p>Trained with four passes</p><div class="cells" role="img" aria-label="Trained with four passes. 1: 0%, 2: 24%, 3: 95%, 4: 99.8%, 5: 99%, 6: 90%, 7: 60%, 8: 28%"><i style="--v:0.001">0</i><i style="--v:0.235">24</i><i style="--v:0.955">95</i><i style="--v:0.998">99+</i><i style="--v:0.992">99</i><i style="--v:0.898">90</i><i style="--v:0.599">60</i><i style="--v:0.278">28</i></div></div>
</div>
<figcaption>The same 9,000 questions as before. The average of three runs for each row.</figcaption>
</figure>

</details>

**Say it:** some new models send a text through the same part of themselves twice, like reading a page again. That gives them more steps to think, but no new facts.

## Now read a real one

This is [a post on X from July](https://x.com/elliotarledge/status/2072814573753975266). It lists what one program on a GPU does to write one word with a model from the Kimi family:

> KDA gated-delta state, MLA absorbed-latent attention with online softmax, MoE router + top-8 experts, RMSNorms, even the KV cache append

You know nearly all of this by now, some of it under another name. The model is [Kimi Linear](https://arxiv.org/abs/2510.26692), a smaller relative of Kimi K3. Follow one new word through it, in the order of the sentence.

1. **KDA gated-delta state.** The state is the sheet with pigeonholes. In three layers out of four the word first lets the whole sheet fade a little (gated). Then it rubs out what stands under its label and writes its contents there (delta). Then it asks the sheet.
2. **MLA absorbed-latent attention.** In every fourth layer the word looks back. Each old word has left one short list (latent), from which every head could make its own card. For thousands of old words that is a lot of work. So the model changes the new word’s request instead, once, to fit the short lists (absorbed). It is the trick from the sheet: while we only multiply, the order is free.
3. **with online softmax.** Now the scores become shares, and the contents are mixed with running totals, like the average height of the people leaving a cinema. “Online” means counting while the people are still coming out.
4. **MoE router + top-8 experts.** Then the word comes to the help desk. The router at the entrance sends it to the 8 experts with the highest scores, and what they answer is added to the word’s list of numbers.
5. **RMSNorms.** Only this one is new. Between the steps, the numbers in that list are scaled up or down, so that every layer gets them at the same size.
6. **even the KV cache append.** The word’s own short list goes onto the pile, ready for the next word.

After the last layer, the last step picks the next word, and it all starts again.

<details class="numbers"><summary>For the curious: the settings of Kimi K3, line by line</summary>

This is part of [its settings file](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json).

| In the file | What it says |
| --- | --- |
| `num_hidden_layers: 93` | 93 layers of look, think, add |
| `kda_layers: 1, 2, 3, 5, 6, 7, …` | 69 of them carry a sheet |
| `full_attn_layers: 4, 8, 12, …` | 24 look back at cards: every fourth, and the very last |
| `kv_lora_rank: 512`, `qk_rope_head_dim: 64` | In those 24, each token leaves one short list of 512 + 64 = 576 numbers (MLA) |
| `num_experts: 896`, `num_experts_per_token: 16` | In every layer but the first, each token goes to 16 of 896 experts |

The “lora” in the fourth line is the trick you may know from fine-tuning: squeeze a long list into a short one, then stretch it again. Here it is part of the model from the start.

Its cache is now a sum you can do: 24 layers × 576 numbers × 2 bytes = 27,648 bytes for each token. That is 27 KiB, [the published figure](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k3/). (One KiB is 1,024 bytes.)

</details>

<h2 class="bare">Fourth stop</h2>

Four parts done, one to go. You can now say what one sheet of fixed size saves and loses, what a loop is good for, and what each part of that sentence on X does. Try these out loud before you open them.

<details class="qa"><summary>What does one sheet save, compared with a pile of cards, and what does it lose?</summary><p>It stays the same size however long the text gets, so there is less to store and to fetch. But when it is full, things get mixed up. Rubbing out first keeps the newest right, and the older ones suffer.</p></details>
<details class="qa"><summary>A model stores 78 layers, and 106 layers run. How, and what is it good for?</summary><p>It sends the text through 28 of its layers twice. That helps when a question takes several steps, each building on the last. It adds no facts and saves no time.</p></details>
<details class="qa"><summary>In Kimi K3, 69 layers have a sheet and 24 have cards. Who decides where a word goes?</summary><p>Nobody. Every word goes through all 93 layers, and each layer adds what it found. Where a sheet was blurry, a later layer with cards can add the exact answer.</p></details>

<h2 class="bare part">Part 5: What a model of 2026 is made of</h2>

On 30 December 2026 Mert Ünsal, who trains models at Mistral AI, [wrote on X](https://x.com/mertunsal2020/status/2138183986405142843):

> It’s also good to remember that transformers today is not at all like the one in Attention is All you Need - in fact, we removed most of the global attention by now and %75 of layers are effectively RNNs, aka linear layers!

“Attention Is All You Need” is the paper of 2017 that introduced the transformer. “Linear layers” are the layers with linear attention from Part 4, the ones that carry a sheet. “Global” we explain when we get there. One of the replies went further:

> 2026 transformers are basically 75% fast weight rnns + 25% sparse global attention and looped weight reuse + zero-FLOP lookup memory.

That is four ideas in one line, and you know most of them. We take them one at a time, and check which of them are true.

If you are coming back after a break: a **sheet** has a fixed size and is changed at every word. When it is full, old things get blurry. A **card** is made for every word and never changed, so the pile grows, but what is on it stays exact. A model has dozens of **layers**, and in each of them a word looks at one or the other.

**Guess first.** We went through 43 models that came out in the last three months of 2026. In how many of them do most of the layers carry a sheet? Write your guess down. The count is in [](#fig-share).

## Three sheets, then one pile

Why would a model want both? Let’s do the sum for a real one. [Qwen4-35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/) came out in December 2026 and has 40 layers. (35B-A3B stands for 35 billion weights, of which about 3 billion work on each token. A large table that we come to later is extra.) They come in fours: three layers with a sheet, then one with cards. That happens ten times, so 30 layers have a sheet and 10 have cards. [](#fig-hybrid) shows one group of four.

<figure class="figure" id="fig-hybrid" data-draw="rnn/hybrid">
<figcaption>Four layers while a text gets longer. Qwen4 has ten such groups, one on top of the other. A model with 40 layers of the old kind would have the top row 40 times.</figcaption>
</figure>

1. **The sheets.** To be exact, each of the 30 layers has 32 sheets, one for each head. In Part 4 a pigeonhole held one number. Here a sheet has 128 pigeonholes, and each holds a list of 128 numbers of 4 bytes. 30 × 32 × 128 × 128 × 4 bytes is 60 MiB. (One MiB is about a million bytes.) That is what the sheets take after ten words, and also after a million.
2. **The cards.** In each of the other 10 layers, every token leaves a card with 1,024 numbers of 2 bytes. (To be exact, it is two smaller cards, which the heads share. Each has a label and contents of 256 numbers.) 10 × 1,024 × 2 bytes is 20 KiB for each token of the text, and 1,024 KiB make one MiB.

[](#table-memory) adds the two together for texts of different lengths. Next to it stands the same model with cards in all 40 layers.

| Length of the text | Memory with 30 sheet layers and 10 card layers | Memory with cards in all 40 layers |
| --- | --- | --- |
| 1,000 tokens | 80 MiB | 78 MiB |
| 10,000 tokens | 255 MiB | 781 MiB |
| 100,000 tokens | 2.0 GiB | 7.6 GiB |
| 1,000,000 tokens | 19.1 GiB | 76.3 GiB |

*Table: What one text takes in memory while the model works on it. We worked it out from [the model’s settings](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json). One GiB is 1,024 MiB. We left out the small extra labels that serve to pick the cards. Programs that run the model often store the cards with fewer bytes. {#table-memory}*

Look at the first row. For a short text the mix saves nothing, because the sheets take their 60 MiB before the first word arrives. Above 1,024 tokens, about 750 words, the mix is smaller. At a million tokens it needs a quarter. In [](#fig-mix) you can change the length of the text and the number of layers with cards.

<figure class="figure" id="fig-mix" data-demo="mix">
<p class="chart-title">Memory for one text of 100,000 tokens</p>
<ul class="bars">
<li><p>Sheets in 30 layers</p><p class="value">60 MiB</p><div class="track"><i style="left:0;width:0.77%"></i></div></li>
<li><p>Cards in 10 layers</p><p class="value">1.9 GiB</p><div class="track"><i style="left:0;width:25.00%"></i></div></li>
<li><p>Both together</p><p class="value">2.0 GiB</p><div class="track"><i class="gradient" style="left:0;width:25.77%"></i></div></li>
<li><p>For comparison: cards in all 40 layers</p><p class="value">7.6 GiB</p><div class="track"><i style="left:0;width:100%"></i></div></li>
</ul>
<figcaption>The same sums as in the table. A model with 40 sheet layers would need 80 MiB for any text. But then nothing in it could look up a word exactly.</figcaption>
</figure>

So why not only sheets? Part 4 has the answer: a full sheet is blurry, and a card is exact. And why three to one? The makers of [Kimi Linear](https://arxiv.org/abs/2510.26692) simply tried it. They trained five small models of 16 layers that differ in how many of the layers have a sheet. Then each had to predict the next token of texts it had never seen. The score in [](#table-ratio) says how unsure it was. A score of 5 means as unsure as someone who has to pick blindly among 5 tokens, so less is better.

| Layers with a sheet for each layer with cards | How unsure the model is about the next token |
| --- | --- |
| None, all layers have cards | 5.77 |
| 1 | 5.66 |
| 3 | 5.65 |
| 7 | 5.70 |
| 15 | 5.82 |

*Table: Table 1 of the Kimi Linear paper, the score on texts kept out of training. It is called perplexity. Each row is one model, and the test is by the makers of the design. {#table-ratio}*

Look at the row that starts with 3: three layers with a sheet for each one with cards. Its 5.65 is the best of the five, and even a little better than cards in every layer. The worst is 3% behind the best. With seven to one the score is 5.70, and the model keeps only half as many cards. The makers call that clearly worse, and chose three to one. But it is no law, and some models have more sheets, as you will see.

So most layers have a sheet, because a sheet never grows. A few have cards, because only a card gives a word back exactly. And a few are enough, because every word goes through all the layers. A model that uses both is a **hybrid**.

But who does what in it? [A paper from November](https://arxiv.org/abs/2611.01909) took a few of them apart. (It is a preprint: other researchers haven’t reviewed it yet.) We follow one, Qwen3.5-9B, which has 32 layers in the same three-to-one pattern. It got a list of eight pairs, much like the one with Maya and Leo at the start of this post, and a question about one of them:

```text
elder=iron, carrot=red, cherry=steel, mango=wood, …
What is the value of mango?
```

Follow the last word of the question on its way up, as in the upper half of [](#fig-asks).

1. **Three layers with a sheet.** Each of them adds what it found to the word’s list of numbers. After the third, the list says in its own way: I am looking for mango.
2. **A layer with cards.** It makes its request from that list. The request fits the card of mango best, and “wood” comes back.

<figure class="figure" id="fig-asks" data-draw="rnn/asks">
<figcaption>Four of the eight pairs, with the words of an example in the paper. Which two questions were swapped is our choice.</figcaption>
</figure>

How do they know that it works like this? They swapped something, as in the lower half. The list of pairs stays the same, and the model is asked about mango. But at the last word, they put in what the three layers had added when the question was about carrot. In 99 of 100 such swaps, the model gave the answer to the *other* question. The wrong card came back, and it came back exactly.

<details class="numbers"><summary>For the curious: what happens without the sheet layers</summary>

The researchers also wiped out what three sheet layers in a row add. They asked 100 questions each time.

- **Without the first three,** only 1 answer in 100 was right.
- **Without the three just before the layer with cards that does most of the fetching,** all 100 were still right. But the lead of the right word over the others was cut in half. So other layers can partly step in.

</details>

**Say it:** in a hybrid, most layers carry a sheet that never grows, and a few keep a card for every word. In the one that was taken apart, the layers with a sheet worked out what to ask, and a layer with cards looked up the answer.

## Do all new models do this?

Sebastian Raschka keeps [a gallery](https://sebastianraschka.com/llm-architecture-gallery/) that lists new models layer by layer. It has 43 that came out between October and December 2026. For each of them we counted the layers that have a sheet, and not cards. [](#fig-share) has the result. How close was your guess?

<figure class="figure" id="fig-share">
<p class="chart-title">Layers with a sheet, in % of all layers with a sheet or cards</p>
<ul class="bars">
<li><p>Ling 3.3 Flash <span class="small">63 of 72 layers</span></p><p class="value">88%</p><div class="track"><i style="left:0;width:87.50%"></i></div></li>
<li><p>Ling 3.1 Flash <span class="small">63 of 72</span></p><p class="value">88%</p><div class="track"><i style="left:0;width:87.50%"></i></div></li>
<li><p>Nemotron 3.5 Super VL <span class="small">40 of 48</span></p><p class="value">83%</p><div class="track"><i style="left:0;width:83.33%"></i></div></li>
<li><p>Olala v1.0 Mini <span class="small">29 of 36</span></p><p class="value">81%</p><div class="track"><i style="left:0;width:80.56%"></i></div></li>
<li><p>Mistral 5 Nano Preview <span class="small">32 of 40</span></p><p class="value">80%</p><div class="track"><i style="left:0;width:80%"></i></div></li>
<li><p>Olmicro <span class="small">24 of 30</span></p><p class="value">80%</p><div class="track"><i style="left:0;width:80%"></i></div></li>
<li><p>Nemotron Cascade 3 <span class="small">23 of 29</span></p><p class="value">79%</p><div class="track"><i style="left:0;width:79.31%"></i></div></li>
<li><p>Dory2.0 <span class="small">23 of 29</span></p><p class="value">79%</p><div class="track"><i style="left:0;width:79.31%"></i></div></li>
<li><p>Mistral 5 Flash Preview <span class="small">40 of 52</span></p><p class="value">77%</p><div class="track"><i style="left:0;width:76.92%"></i></div></li>
<li><p>Qwen4-35B-A3B <span class="small">30 of 40</span></p><p class="value">75%</p><div class="track"><i style="left:0;width:75%"></i></div></li>
<li><p>GigaChat 4 <span class="small">48 of 64</span></p><p class="value">75%</p><div class="track"><i style="left:0;width:75%"></i></div></li>
<li><p>Arete <span class="small">48 of 64</span></p><p class="value">75%</p><div class="track"><i style="left:0;width:75%"></i></div></li>
<li><p>DR-Tulu2 <span class="small">24 of 32</span></p><p class="value">75%</p><div class="track"><i style="left:0;width:75%"></i></div></li>
<li><p>Sage-NCP-Preview <span class="small">24 of 32</span></p><p class="value">75%</p><div class="track"><i style="left:0;width:75%"></i></div></li>
<li><p>Kimi K3.1 Pro <span class="small">69 of 93</span></p><p class="value">74%</p><div class="track"><i style="left:0;width:74.19%"></i></div></li>
<li><p>Each of the other 28 models <span class="small">no layer</span></p><p class="value">0%</p><div class="track"></div></li>
</ul>
<figcaption>Counted on the gallery’s page for each model. The sheets go by the names Kimi Delta Attention, Gated DeltaNet, Gated DeltaProduct, Mamba-2 and Mamba-3. A few models also have layers that only think, which we left out. The gallery is one person’s choice, so other new models are missing.</figcaption>
</figure>

15 of 43, so about one in three. In those 15, the 75% of the post on X is about right. In the other 28 it is zero, and there is nothing in between. So it is a choice that some makers take and others don’t.

Are there more and more of them? In October it was 2 of 13 models, in November 5 of 13, and in December 8 of 17. It looks like that. But three months are few, and some makers are in the list twice or three times.

What do the other 28 do about the growing pile? In 18 of them, some layers have a sliding window: they throw the old cards away. In 12, some layers keep the whole pile, but for each word only a part of it has to come through the narrow door. (Five do both.) The last three have neither: as far as their pages say, a word reads all the cards in every layer. (They only make the pile smaller, by letting a group of heads share a card, as in Part 3.) [](#table-looks) has the ways to look back that you find today.

| Way of looking back | What the layer keeps | What one word reads | For example |
| --- | --- | --- | --- |
| **Full attention** | A card for every word | All the cards | The transformer of 2017, and 13 of the 52 layers in Muse Glimmer 1.5 |
| **Sliding window**, as in Part 1, but with cards | The newest cards | The newest cards, for example 2,048 | The other 39 layers in Muse Glimmer 1.5 |
| **Sparse attention** | A card for every word | A selection. A small part of the model picks the cards first, for example 2,048 of them | GLM-5.4, and the 10 card layers in Qwen4 |
| **Linear attention** | One sheet | The whole sheet | 30 of the 40 layers in Qwen4 |

*Table: Four ways to look back. {#table-looks .stack}*

That is the other half of the post on X, “we removed most of the global attention”. Here **global attention** means that a word reads every card. In 36 of the 43 models, at most a quarter of the layers still do that. In four it is up to a third. And in three it is every layer, as in 2017. So this half is true for most of the new models, also for those without a sheet. (Two of the 43 have layers that read everything, but squeezed: 128 tokens to one card. We didn’t count those. And one of the 36, LFM3, also has 13 layers with neither a sheet nor cards. Without them, 6 of its 11 layers read every card.)

Will everybody move to sheets, then? In 2025 one maker went the other way. [MiniMax](https://www.lmsys.org/blog/2025-11-04-miminmax-m2/) had built a hybrid, and for its next model went back to full attention in every layer. They say that their small hybrids did as well as the others in the usual tests. But larger ones fell behind on questions that need several steps, each building on the last. (Think of the trail from fox to owl to bee.) They give no numbers for that. They had practical reasons too. For example, a sheet suffers more than cards do when its numbers are rounded to save memory.

**Say it:** “75% of the layers are RNNs” is true for about a third of the new models, and not at all for the rest. What most of them share: only a few of the layers still read every card.

## A phrase book beside the model

Read this: “New York”.

You didn’t think of something new, and then of York. You thought of a city, at once. A transformer reads two tokens there. Its layers have to work out that together they mean a city, and they do so again each time the name comes up.

A traveller has a phrase book for this: look up a few words, and get what they mean together. Why not give one to the model?

You know a table like that. In Part 1 the model looked up every token in a table with one list of numbers for each. Now it gets a second table, for two tokens in a row. The list for “New York” might say: a city, in America. (We made that up.) It is filled in during training, like all weights.

There is one problem. With 100,000 different tokens there are 10 billion pairs, far too many to give each a row of its own. So the rows only have numbers, and a rule turns a pair into the number of a row. [](#fig-lookup) does it with a tiny table of ten rows.

1. **Take the last two tokens.** Every token has a fixed number in the model’s list of words. Say “New” is 31 and “York” is 4.
2. **Turn them into a row.** Our rule is: 7 × the first, plus the second, and keep only the last digit. 7 × 31 + 4 = 221, so it is row 1.
3. **Fetch the row.** No request is compared with any label. The same two tokens always lead to the same row.
4. **Add what is useful.** A gate, like those of the LSTM, looks at what the token holds already. It decides how much of the row is added. In Qwen4 all this happens once, at the second layer.

<figure class="figure" id="fig-lookup" data-draw="rnn/lookup">
<figcaption>A made-up table with ten rows. Real rows are longer, and there are millions of them.</figcaption>
</figure>

**Guess first.** Say “green” is 30 and “boat” is 1. Which row does “green boat” get?

7 × 30 + 1 = 211, so it is row 1 again. Two pairs that have nothing to do with each other now share one list of numbers.

So real tables are huge, and every token fetches several rows, each found by a different rule. If one of them is shared, the others probably aren’t. Qwen4 has 10 million rows, and each token fetches 16 of them: eight for the last two tokens, and eight for the last three.

A row is easy to mix up with a card. A **card** is about the text in front of the model, and is written while it reads. A **row** was filled in training and is the same for every text.

The table is big. With one byte for each weight, it takes 20.5 of the 60.2 GB of Qwen4. But a token needs only 16 rows of it. So it doesn’t have to be in the store of the GPU. It can wait in the computer’s ordinary memory, which is slower but much larger, and only those 16 rows go across. Such tables are an old idea. In January 2026 DeepSeek brought them to large models, under the name [Engram](https://arxiv.org/abs/2601.07372). With a table of 100 billion numbers, they report less than 3% lost time.

Does it help? DeepSeek trained two models with equally many weights, which do equally many sums for each token. One of them had a table in place of some experts. In every 100 questions it got 5 more right on a set of hard puzzles, and nearly 4 more on school science. (This is their own test, in a preprint.)

Then they switched the table off in a finished model. According to [a summary of the paper](https://www.marktechpost.com/2026/01/14/deepseek-ai-researchers-introduce-engram-a-conditional-memory-axis-for-sparse-llms/), it kept only about 29% of its score on trivia questions. It seems that much of what the model knows is stored there.

That is the “zero-FLOP lookup memory” in the reply on X. A **FLOP** is one sum with decimal numbers. Finding the row takes none, because the rule works with whole numbers. Joining the 16 rows and working the gate does take some. So it is nearly free, but not quite.

**Say it:** some models have a phrase book. The last two or three words say which row to fetch, and the row says what they mean together. So the layers don’t have to work that out every time.

## Now read the reply on X

> 2026 transformers are basically 75% fast weight rnns + 25% sparse global attention and looped weight reuse + zero-FLOP lookup memory.

1. **75% fast weight RNNs.** These are the layers with a sheet. A model’s own weights are slow: they change only in training. The numbers on a sheet change with every word, so they are called fast weights. The name is from the 1980s. In the early 1990s Jürgen Schmidhuber built networks that learn to write such weights. [A paper from 2021](https://arxiv.org/abs/2102.11174), of which he is an author, showed that linear attention does nearly the same sums.
2. **25% sparse global attention.** These are the layers with cards. In the first post, “global” meant that a word reads every card. Here it only means that a card from anywhere in the text can be picked, even the very first. “Sparse” means that a word reads only the ones that were picked.
3. **Looped weight reuse.** The text goes through the same layers more than once.
4. **Zero-FLOP lookup memory.** The phrase book.

[](#table-parts) looks for each of the four in eleven of the 43 models. We chose them so that you see many different mixes. The last line counts all 43. Take Nemotron: most of its layers carry a sheet. The others have cards, and there a word reads all of them.

<figure class="figure tabular" id="table-parts">
<table class="full marks">
<thead><tr><th>Model</th><th>Mostly sheets</th><th>Reads only picked cards</th><th>Loops</th><th>Phrase book</th></tr></thead>
<tbody>
<tr><th scope="row">Ling 3.3 Flash</th><td>yes</td><td>yes</td><td>–</td><td>–</td></tr>
<tr><th scope="row">Nemotron 3.5 Super VL</th><td>yes</td><td>–</td><td>–</td><td>–</td></tr>
<tr><th scope="row">Mistral 5 Nano Preview</th><td>yes</td><td>yes</td><td>–</td><td>–</td></tr>
<tr><th scope="row">Dory2.0</th><td>yes</td><td>–</td><td>yes</td><td>–</td></tr>
<tr><th scope="row">Qwen4-35B-A3B</th><td>yes</td><td>yes</td><td>–</td><td>yes</td></tr>
<tr><th scope="row">Sage-NCP-Preview</th><td>yes</td><td>not stated</td><td>–</td><td>–</td></tr>
<tr><th scope="row">Kimi K3.1 Pro</th><td>yes</td><td>yes</td><td>–</td><td>–</td></tr>
<tr><th scope="row">GLM-5.4</th><td>–</td><td>yes</td><td>yes</td><td>–</td></tr>
<tr><th scope="row">Hy4.1-flash</th><td>–</td><td>yes</td><td>–</td><td>yes</td></tr>
<tr><th scope="row">INTELLECT-4</th><td>–</td><td>yes</td><td>–</td><td>–</td></tr>
<tr><th scope="row">Muse Glimmer 1.5</th><td>–</td><td>–</td><td>–</td><td>–</td></tr>
<tr><th scope="row">Of all 43 models</th><td><b>15</b></td><td><b>18</b></td><td><b>4</b></td><td><b>6</b></td></tr>
</tbody>
</table>
<figcaption>What the gallery lists for each model. A “yes” under “Reads only picked cards” means that at least some of its layers do so, in INTELLECT-4 for example 21 of 43. A dash means that its page doesn’t mention it. Sage has cards too, but its page doesn’t say whether a word reads all of them. A page can leave something out, so the real numbers in the last line may be higher.</figcaption>
</figure>

Each of the four ideas is real. But only six of the 43 clearly have the first two together: mostly sheets, and picked cards in the rest. None has all four. Qwen4 comes closest, with three. So the reply on X doesn’t describe a usual model of 2026. It adds up the parts that a maker can choose from today.

Is it still a transformer? These models still look, think and add, over and over. And all 43 keep cards in at least some of their layers. What has changed since 2017 is how a word looks back.

<details class="numbers"><summary>For the curious: does the thinking take two thirds of the work?</summary>

The reply on X goes on to say that one part is left as it was in 2017: the small network of the “think” step, with about two thirds of all the sums. We counted the multiplications for one token from the settings of two models.

| | Qwen3.5-4B, one network in each layer | Qwen4-35B-A3B, nine experts at work in each layer |
| --- | --- | --- |
| Think, in each layer | 71 million | 29 million |
| Look at a sheet | 44 million | 36 million |
| Look at cards | 45 million, after 1,000 tokens | 44 million, with 2,048 cards picked |
| Share of the thinking, in all layers | 61% | 43% |

So two thirds is about right for a model with one network in each layer, as long as the text is short. (After 10,000 tokens it is 53%, because looking at the cards takes more.) For the one with experts it is too much. We counted every weight that a token uses once, and the work on the sheets and cards. We left out small things, such as picking the cards.

</details>

## Now read a giant

One day after Mert Ünsal’s post, on 31 December, a young company called River AI [wrote on X](https://x.com/river_ai_inc/status/2138699333369495631) that it had made

> a 2.66T-parameter open-weight model (52.8B active, 1M context) that we pretrained from scratch

Its name is River-1-Base. A parameter is a weight, and T stands for a trillion, which is a thousand billion. So it stores 2,660 billion weights, four times as many as DeepSeek-V3 in Part 3. “Active” are the ones that work on a token. “Open-weight” means that everyone may download them. A text may be a million tokens long. And “pretrained from scratch” means that they began with random weights, and not with somebody else’s model.

The company was started in 2026 by [Igor Babuschkin](https://x.com/ibab), who had helped to found xAI and had worked at OpenAI and Google DeepMind before that. Four people built the model in about 60 days, River says. [Their article](https://river.ai/river-1-base) explains how. It is written for specialists. But you have met nearly all the big parts of this model in this post, so let’s read it.

**Guess first.** Of every 100 weights in River-1-Base, how many work on one token?

Two. (52.8 of 2,660 billion is 2%.) The other 98 wait. Let’s follow one token through the model and see where they are. [](#fig-river) has all 62 layers side by side, and the token goes through them from left to right.

<figure class="figure" id="fig-river" data-draw="rnn/river">
<figcaption>River-1-Base, drawn from <a href="https://huggingface.co/riverai-org/River-1-Base/blob/main/config.json">its settings file</a>. A tall bar is a layer where a token sees the whole text, a short one a layer where it sees only the newest part.</figcaption>
</figure>

1. **It uses a phrase book, twice.** There are two, with 733 million rows each. One is for the second layer, the other for the 31st. Each time, the last two, three and four tokens say which 24 rows to fetch. So one token gets 48 rows, with 160 weights in each. That is 7,680 weights, out of 235 billion in the two books. The books are so big that they wait in the computer’s ordinary memory.
2. **It looks back, but mostly not far.** In 46 layers it sees only the cards of the newest 2,048 tokens. That is the sliding window from Part 1. In every fourth layer, and in the last, it sees the whole text, back to the first token. That makes 16 layers.
3. **It leaves something for later.** In those 16 layers nothing is ever thrown away, so big cards would pile up. Each token leaves only one short list there, as in Part 3. It takes 576 bytes, because nearly every number in it is rounded to one byte. 16 × 576 bytes is 9 KiB for each token, and 8.6 GiB for a million tokens. The 46 window layers add less than half a GiB, also with one byte for each number, because they never keep more than 2,048 cards.
4. **It goes to the help desk, in every layer.** The router picks 16 of 1,536 experts, and two more help every token. Here most of the weights are stored: 2,400 of the 2,660 billion.

So a million tokens take about 9 GiB. For the small Qwen4, [](#table-memory) has 19.1 GiB, but we counted two bytes for each number there. With one byte, it would need about as much as this giant.

How can that be? Again it is three to one, as in Qwen4. But this time the three are windows, and not sheets. Both do the same job here: they stop growing. River-1-Base has no sheet at all, and River mentions no loop. Of the four ideas in the reply on X it has one: the phrase book. (It also looks at the whole text in only a quarter of its layers. But there it reads every card, and doesn’t pick a few.)

(We had counted our 43 models before it came out. It would be number 44, and one more without a sheet.)

### Why store experts that nobody asks?

Sixteen of 1,536 is very few. Could we leave some of the others out? [](#fig-desk) shows the experts of one layer, a small square for each. Send some tokens through, and watch how many have been needed.

<figure class="figure" id="fig-desk" data-demo="desk">
<p class="chart-title">The experts of one layer, after 1 token</p>
<svg viewBox="0 0 64 24" role="img" aria-label="1,536 small squares, one for each expert of a layer. 16 of them stand out, because they work on the token."><defs><pattern id="desk-cell" width="1" height="1" patternUnits="userSpaceOnUse"><rect class="idle" x="0.1" y="0.1" width="0.8" height="0.8"/></pattern></defs><rect width="64" height="24" fill="url(#desk-cell)"/><path class="busy" d="M17.1 0.1h.8v.8h-.8zM31.1 1.1h.8v.8h-.8zM28.1 23.1h.8v.8h-.8zM49.1 16.1h.8v.8h-.8zM32.1 12.1h.8v.8h-.8zM46.1 9.1h.8v.8h-.8zM12.1 11.1h.8v.8h-.8zM48.1 5.1h.8v.8h-.8zM17.1 13.1h.8v.8h-.8zM33.1 17.1h.8v.8h-.8zM12.1 6.1h.8v.8h-.8zM47.1 3.1h.8v.8h-.8zM21.1 18.1h.8v.8h-.8zM28.1 12.1h.8v.8h-.8zM46.1 4.1h.8v.8h-.8zM53.1 8.1h.8v.8h-.8z"/><path class="past" d=""/></svg>
<p class="key"><span><i class="busy"></i>Work on this token: <b>16</b></span> <span><i class="past"></i>Needed so far, of 1,536: <b>16</b></span></p>
<figcaption>Here the 16 are picked at random. In the real model the router chooses them.</figcaption>
</figure>

With these random picks, two thirds of the experts have been needed after 101 tokens, a handful of sentences. After 500 it is nearly all. In the real model some are asked more often than others, so it may take longer until each has had a turn. But nobody knows beforehand which ones the next token will need. So they all have to be ready, as at the help desk. A giant like this saves sums, not memory.

**Say it:** River-1-Base can be so big because only two of every 100 weights work on a token. The rest wait in the experts and the phrase books. It has no sheet, so not every new model is part RNN.

## Open one layer of the giant

So far we have walked past the parts. Now let’s open one layer. [](#fig-river-original) is from River’s article. It shows the **architecture**, the plan of how the parts fit together.

![River’s own drawing of River-1-Base, with many small boxes. On the left, four lines run down through all 62 blocks. On the right are three large boxes: 3:1 hybrid attention, Engram conditional memory, and the latent mixture of experts. A strip at the bottom names the optimizer, the precision and WireMean.](./rnn-to-moe/river-1-architecture.png)

*The architecture of River-1-Base, as its makers draw it. Picture: River AI, from [their article](https://river.ai/river-1-base), where you can also open it larger. {#fig-river-original}*

That is a lot of names. Don’t try to read them yet. [](#fig-plan) is the same plan in the words of this post. The numbers show the order, which we took from [the model’s code](https://huggingface.co/riverai-org/River-1-Base/blob/main/modeling_river1.py). At the end of this section, a table goes through River’s names one by one.

<figure class="figure" id="fig-plan" data-draw="rnn/plan">
<figcaption>One layer of River-1-Base in plain words. River’s drawing has the phrase book in the middle, but its small print says that it comes before the look. The code does the same.</figcaption>
</figure>

It is still look, think, add, as in Part 2. Follow a token from top to bottom.

1. **The token brings four lists.** Each has 8,192 numbers. In all our models so far it was one list.
2. **The phrase book adds to them,** but only in two of the 62 layers. A gate decides how much goes into each of the four lists.
3. **The four lists are blended into one,** because the look can only work with one.
4. **The look.** The token makes its request, compares it with the labels and gets its mix. That is what you know from Part 2. Here it has three helpers, and a fourth one in the 16 layers that see everything.
5. **The four lists trade parts with each other,** and what the look found is added to them.
6. **The four lists are blended again,** for the think step.
7. **The think step.** The router reads the blended list and picks 16 experts. They are spread over many chips, and the list has to travel to them. So it is first squeezed to half its length. The experts do their work, and the result is stretched again. The two experts that help every token add their part.
8. **The lists trade again, and the result is added.** Then the next layer begins.

The four lists are one new thing. The four helpers are four more. Let’s take them one at a time.

### Four lists instead of one

A token goes through 62 looks and 62 think steps, and each adds what it found. With one list, all 124 write into the same place. Think of one whiteboard for 124 people, and nobody wipes it. After a while it is hard to make out what the first ones wrote. So River gives the token four boards.

[](#fig-lists) shows what one step does with them. To keep it small, each list has only one number. At the very start, all four lists are the same. Here we are a few layers further on.

<figure class="figure" id="fig-lists" data-draw="rnn/lists">
<figcaption>The four lists of one token during a look, with made-up numbers. The real ones have 8,192 numbers each. The think step does the same.</figcaption>
</figure>

1. **Blend.** The look gets 50% of the first list, 25% of the second, 25% of the third and nothing of the last. 4 + 1 + 0 + 0 = 5.
2. **Trade.** Each list gives a part away and gets a part back. The first keeps 75% of its 8 and gets 25% of the 4 below it. That makes 7. The second keeps half of its 4 and gets 25% of the 8. That makes 4 again. The third gets the last quarter of the 4, so it has 1 now.
3. **Add.** The look found a 2, and each list gets its own amount of it. The first gets it once: 7 + 2 = 9. The last gets it one and a half times: 0 + 3 = 3.

Why trade at all, when we wanted four separate boards? Because what stands on one board should be able to reach the others. How much they trade is up to the model. It works out all these percentages from the four lists, afresh for every token and at every step.

Now look at the two totals in the drawing, 12 and 12. The trade has lost nothing and made nothing up. That is a rule in this model. Each list splits up exactly 100% of itself: the first keeps 75% and gives 25% away. And each new list is made of shares that add up to 100% too: 75% of the first and 25% of the second.

**Guess first.** Say we drop that rule, and each trade makes the numbers just 10% bigger. How many times as big are they after 124 trades?

About 136,000 times. That is 1.1 × 1.1 × 1.1 and so on, 124 times. The numbers would explode. With the rule, the total stays the same through any number of trades, and only what the layers find is added. (Several lists like this are called **hyper-connections**, [an idea from 2024](https://arxiv.org/abs/2409.19606). The rule comes from [a DeepSeek paper](https://arxiv.org/abs/2512.24880) of December 2025.)

### Helper 1: labels know their neighbours

Think of the game at the very start: “Leo 8, Nina 2”. The token “8” makes a card. To be found later, its label should say that this 8 belongs to Leo. But the token only knows that it is an 8. In an ordinary transformer it first looks back to Leo in one layer. Only the next layer can put him on the label.

River-1-Base takes a short cut. Each label gets a little of the labels of the three tokens before it. Say “Leo” has the label [1, 0] and “8” has [0, 1]. Add half of Leo’s label, and the 8 has [0.5, 1]. Now it says: an 8, and Leo is close. For each neighbour, every number of the label has its own weight. Training sets these weights, and they are the same for every token. (In the 16 layers that see everything, this is done to the short list from which the whole card is made.)

The results get the same help. What the look found for a token gets a little of what it found for the three tokens before. The same happens after the think step.

(The usual name is a **short convolution**. In 2021, [researchers at Google](https://arxiv.org/abs/2109.08668) let a program try out many changes to the transformer. This was one of the two that helped most.)

### Helper 2: only what is new

A token sees its own card too. In trained models, what the look brings back is often much like that card. But the token knows its own card already. So River takes that part out.

Say the token’s own contents are [1, 0], and the look comes back with [3, 2]. Its own contents have something only in the first place. So we take out what came back in the first place, the 3. [0, 2] is left, and that can only come from other cards.

Does it help? In [the paper by Apple](https://arxiv.org/abs/2603.09078) that has the idea, a model with 2.7 billion weights got 59.4% with this change, and 58.1% without it. That is the average of eight tests. In one of the eight it got a little worse.

### Helper 3: a knob for each head

In River-1-Base the look is made of 64 small looks, the heads. For one token a head may find just the right thing, and for the next it finds nothing useful. So each head has a volume knob. That is a number between 0 and 2, worked out from the token, and the head’s result is multiplied by it. At 0 the head is silent. At 1 nothing changes. At 2 it counts double.

You know this from the LSTM in Part 1. It is a gate, like `show`. There is one more gate before each look and each think step. It has its own setting for each of the 8,192 numbers.

### Helper 4: louder requests in long texts

This one is only for the 16 layers that see the whole text. Say one card fits the request, with a score of 10. All others don’t fit, and score 0. In the shares of Part 2, a score of 10 counts as 22,026 (2.718 multiplied by itself, ten times), and a score of 0 counts as 1. Among 1,000 cards, the right one gets 22,026 of 23,025, which is 96%.

**Guess first.** What share does it get among a million cards? Then look at [](#fig-loud).

<figure class="figure" id="fig-loud" data-demo="loud">
<p class="chart-title">Share of the right card among 1,000,000</p>
<ul class="bars">
<li><p>The usual request</p><p class="value">2%</p><div class="track"><i style="left:0;width:2.16%"></i></div></li>
<li><p>Request 1.66 times as loud</p><p class="value">94%</p><div class="track"><i class="gradient" style="left:0;width:94.42%"></i></div></li>
</ul>
<figcaption>With made-up scores: 10 for the right card and 0 for all others. How loud the request gets is worked out with the formula in River-1-Base’s code.</figcaption>
</figure>

It gets 2%. The card fits as well as before. But 999,999 cards that count as 1 each are far more than 22,026. So the look would bring back a blur of a million cards.

River’s repair is to multiply every number in the request when the text is long. We call that a louder request. All scores are multiplied by the same amount. Up to 4,096 tokens nothing changes. At a million tokens it is 1.66 times. The 10 becomes 16.64, and the 0 stays 0. A score of 16.64 counts as about 17 million, so the right card gets 94%. (The idea is from [the University of Tokyo](https://arxiv.org/abs/2501.19399). River uses a formula of its own.)

River’s article doesn’t say how much each of these five parts helps.

**Say it:** a layer of River-1-Base is still look, think, add. New are four lists for each token instead of one, and four helpers for the look.

<details class="numbers"><summary>For the curious: the new parts in code</summary>

These are the small examples from above. You can paste them into [an empty notebook](https://colab.research.google.com/#create=true) and run them. They need no GPU.

```python
import torch

# Four lists with one number each
lists  = torch.tensor([8., 4., 0., 0.])
blend  = torch.tensor([.50, .25, .25, 0.])
trade  = torch.tensor([[.75, .25, .00, .00],
                       [.25, .50, .25, .00],
                       [.00, .25, .50, .25],
                       [.00, .00, .25, .75]])   # every row and every column adds up to 1
amount = torch.tensor([1., .5, .5, 1.5])
print(blend @ lists)                  # 5: this goes into the look
found = 2.                            # say this is what the look found
print(trade @ lists + amount * found) # 9, 5, 2, 3

# Helper 1: labels know their neighbours
leo, eight = torch.tensor([1., 0.]), torch.tensor([0., 1.])
print(eight + 0.5 * leo)              # 0.5, 1

# Helper 2: only what is new
own, found = torch.tensor([1., 0.]), torch.tensor([3., 2.])
print(found - (found @ own) / (own @ own) * own)   # 0, 2

# Helper 4: louder requests in long texts
cards  = 1_000_000
scores = torch.zeros(cards, dtype=torch.float64)
scores[0] = 10                        # the right card
loud = max(1, ((1 + (cards + 1) / 2048) / 3) ** 0.1)
print(loud)                           # 1.66
print(scores.softmax(0)[0], (loud * scores).softmax(0)[0])   # 0.02 and 0.94
```

</details>

<details class="numbers"><summary>For the curious: the names in River’s drawing</summary>

Read this next to River’s drawing in [](#fig-river-original), from top to bottom. River counts layers from 0, so its layers 1 and 30 are our 2nd and 31st.

| In River’s drawing | In plain words |
| --- | --- |
| **The left side** | |
| DS-mHC spine, 4 streams | The four lists that run through all layers |
| H_res, Σ row = 1, Σ col = 1 | The table for the trade. It says how much each list gets from each. Every row and every column adds up to 1. River draws it where the lists are read. The code uses it when the result is added, which comes to the same |
| Birkhoff projection, 20-step Sinkhorn-Knopp | How the table is made to add up: divide each row by its sum, then each column by its sum, and do that 20 times |
| Read-in: simplex softmax | The percentages for the blend. They add up to 100% |
| Write-back: softcap 3.0, or “cap 3” | How much of a result each list gets. The 3 is a limit inside the formula. What comes out is always between about 0.1 and 1.9 |
| FP32 controller | These few sums use numbers of 4 bytes, so they are more exact than the rest |
| All-layer fused AGC, 496 clip sites | Only for training: where the blame gets too big, it is cut down. That happens at 8 places in each layer |
| **The look** | |
| Sliding-window GQA, 64 Q / 16 KV heads | The window. 64 heads make requests, and four share each card |
| Half-RoPE | The place of a token, worked into half of the numbers of its requests and labels |
| Projected MLA, d_c = 512 | One short list of 512 numbers for each token. From it the layer makes 32 cards when it needs them, and two heads share each |
| 576 B/tok FP8 KV | What that list takes in memory, with one byte for each number and 64 bytes extra. The whole cards would take 14.2 times as much |
| NoPE | In these 16 layers, the place is not worked into requests and labels |
| Zero YaRN distortion | YaRN is a trick that stretches the places to make them reach further in long texts. Without places in these layers, it isn’t needed |
| Clipped 10th-root SSMax | Helper 4, the louder requests |
| Gated RMSNorm | Before each step the list is brought to a standard size. Then a gate can turn down each number |
| Short conv (k = 4) | Helper 1, the neighbours: the token itself and three before it |
| Exclusive attn (XSA) | Helper 2, only what is new |
| Per-head gates | Helper 3, the knobs |
| **The phrase book** | |
| Engram, prime-hash lookup tables | The phrase book. A fixed sum turns the last 2, 3 or 4 tokens into the numbers of the rows |
| Quartic-root gate | The gate that decides how much goes into each of the four lists |
| Host memory offload, NVLink-C2C | The books lie in the computer’s ordinary memory. Only the rows that are needed go to the GPU, over a fast link called NVLink-C2C |
| **The think step** | |
| Latent down, up-projection | Squeeze and stretch |
| Routed SwiGLU experts, 96:1 | The experts that the router picks: 16 of 1,536. SwiGLU is a kind of small network in which one half works as a gate for the other |
| Zero-aux-loss, quantile bias | Like the nudge from Part 3: after every training step, busy experts count less when the router picks. There is no extra penalty for a poor balance |
| L0 FP32 router | In the first layer, the router also uses numbers of 4 bytes |
| Shared experts | The two that help every token |
| **The strip at the bottom, mostly about training** | |
| MuonH + AdamH, hyperballs | The rule for moving the weights in training. After each move, a table of weights is brought back to a fixed size |
| Polar Express, Newton-Schulz | A fast way to do one of the sums that this rule needs, in 6 rounds |
| NVFP4, MXFP8, stochastic rounding | Short numbers: half a byte in many sums of the first 51 layers, one byte in others and in the last 11. Chance decides whether a number is rounded up or down |
| WireMean, SDC isolation | River doesn’t explain this name. SDC is short for silent data corruption: a chip gets a number wrong, and nobody notices. So it is probably part of the check that finds such numbers |

</details>

## Is the giant any good?

On X, River says that it beats every other open model they tested. How do you test a model that has read nearly everything? You take texts that are newer than all the models. River took 444 files of code from 23 to 29 December, and left out what it found copied from older code. Each model had to guess these files piece by piece.

To see what the score means, picture a game. You go through a text and say each next letter. Many letters you know without help. When you aren’t sure, you may ask one question with the answer yes or no. The better you know such texts, the more letters you get through before the next question. The model doesn’t really ask. Its number is worked out from how sure it was of each piece. [](#fig-hints) has the result.

<figure class="figure" id="fig-hints">
<p class="chart-title">Letters of new code for each yes-or-no question (more is better)</p>
<ul class="bars">
<li><p>River-1-Base</p><p class="value">5.4</p><div class="track"><i style="left:0;width:89.80%"></i></div></li>
<li><p>Amazon Ergo <span class="small">repaired, see below</span></p><p class="value">5.0</p><div class="track"><i style="left:0;width:83.38%"></i></div></li>
<li><p>Kimi K3.1 Pro <span class="small">repaired</span></p><p class="value">4.9</p><div class="track"><i style="left:0;width:81.02%"></i></div></li>
<li><p>Inkling 2 Small <span class="small">repaired</span></p><p class="value">4.6</p><div class="track"><i style="left:0;width:76.59%"></i></div></li>
<li><p>DeepSeek-V4 Pro</p><p class="value">4.1</p><div class="track"><i style="left:0;width:69.07%"></i></div></li>
</ul>
<figcaption>River’s own test, in our words. They write 0.1856 bits per byte. A bit is one yes or no, a byte is nearly always one letter or sign of the code, and 1 ÷ 0.1856 is 5.4. The bars start at 0 and end at 6.</figcaption>
</figure>

So River’s model gets 8% further than the next one, and 30% further than DeepSeek’s, which was trained on twice as many tokens. That is a good result, if it holds. Before you tell a friend, ask four questions. They work for every new model.

1. **Who tested it?** River did. On the day it came out, we found no test by anybody else. So its numbers are a claim that others still have to check, and so are the four people and the 60 days.
2. **Against what?** A chat model is trained in two steps. First it learns to go on with a text. That gives the **base model**. Then it learns to answer questions, and that makes it a little worse at plain guessing. Of Ergo, Kimi and Inkling, River could only test the finished chat models. So it trained each a little more on ordinary text and code, to undo the second step. Those are the “repaired” ones in the figure. How well Kimi and Inkling guessed before the second step, River writes that it doesn’t know.
3. **Everywhere?** No, though the post on X sounds like it. In River’s own article, Kimi is ahead on texts in 100 languages, repaired or not. The repaired Kimi is also a hair ahead on code in C++ from July and on papers about maths. And River says that its model knows fewer facts by heart than DeepSeek-V4 Pro.
4. **Can I chat with it?** Not yet. It is a base model, so it has had only the first step.

**Say it:** in a test by its own makers, River-1-Base guesses new code better than the other open models they tried. Others still have to check that, and even there it doesn’t win everywhere.

<details class="numbers"><summary>For the curious: what goes wrong on the way</summary>

River trained on 2,304 GPUs with 15.4 trillion tokens. It took 1.38 million GPU hours (one GPU at work for one hour is one GPU hour), so about 25 days if all of them had worked all the time (our division). Three stories from their article:

- **Parts of the model fell asleep.** A small network is made of thousands of units, and each does one little sum. Early in the training, 18 in 100 units had faded away and did nothing. So River took busy units and split each into two that together did exactly the same as before. One of the two took the place of a sleeping unit, and from then on they learned apart. At the end, 8.8 in 100 were still asleep.
- **Twice, a chip got a number wrong.** A check found a bit that the hardware had flipped: a 1 where a 0 belonged, or the other way round. That was two flipped bits in 544,577 training steps. Each time the step was done again.
- **Something always breaks.** So every few steps the machines put a copy of the model into the memory of a partner cabinet. Loading it back takes half a second. From River’s normal storage it would take more than three minutes.

In the longest stretch of the training, while everything was running, the chips did 57% of the sums that they can do at most with numbers of 2 bytes. That sounds low. But chips also wait for numbers, from their own memory (the narrow door of Part 3) and from each other. For other models with many experts, River gives 20% to 35%. (River used shorter numbers in many places. Those sums go faster, and we think that this helps its figure.)

</details>

## The whole story on one page

[](#table-short) has all thirteen ideas. The first five are about remembering, the other eight mostly about cost. Cover the right column and try to say it yourself.

| Idea | What was wrong before it | What it does about it |
| --- | --- | --- |
| **RNN** | A window sees only the last few words | Carries one note from word to word, and copies it out afresh each time |
| **LSTM** | Copying out wears the note away | Edits the note instead. Gates decide what to keep, what to add and what to show |
| **BiLSTM** | A reader can’t know what comes later | Adds a second reader that starts from the other end. A last step uses both notes |
| **Attention** | One note has to hold everything, before anyone has asked | Keeps a card for every word, and looks up the right ones when it is asked |
| **Transformer** | Notes have to be written one after another | Nobody carries a note. All words look back at once, think, and do it again in the next layer |
| **KV cache** | Each new word redoes the work of all the old ones | Keeps the pile of cards from before |
| **FlashAttention** | The score table is too big for the workbench | Works in small tiles with running totals, and never stores the table |
| **Guessing ahead** (speculative decoding) | Every word needs a trip of its own for all the weights | A small model guesses a few words, and the big one checks them in one trip |
| **Mixture of experts** | Every word uses every weight | Has many small networks, and sends each word to only one or a few |
| **Linear attention, KDA** | The pile of cards never stops growing | Goes back to one sheet of fixed size, and keeps it tidy |
| **Looped transformer** | More steps need more layers, and more weights to store | Sends the text through the same layers again |
| **Hybrid** | A sheet gets blurry, and a pile of cards never stops growing | Has both. Often three layers with a sheet, then one with cards |
| **Phrase book** (Engram, a lookup table) | The layers work out again and again what a few words mean together | The last two or three words point to a row that training has filled in |

*Table: Thirteen ideas, and what each one repairs. {#table-short}*

[](#fig-map) puts the main ones on one drawing. Each box is one word in one layer. In the bottom row, an RNN or LSTM hands on its note. The amber word looks back at the violet cards. The dashed line is the loop. No model has all of these at once. A sheet would go along a row just as the note does, and the phrase book isn’t drawn.

<figure class="figure" id="fig-map" data-draw="rnn/map">
<figcaption>The first column shows the adding, usually called a residual connection. A word’s list of numbers is added to on its way up, and never written over.</figcaption>
</figure>

When you meet a new model, ask four questions. [](#table-ask) has them, with the answers for two models of this post.

| Ask | GLM-5.4 | Qwen4-35B-A3B |
| --- | --- | --- |
| **Who may look where?** | A word looks only at earlier words. In a long text, a small part of the model picks the cards for it | The same |
| **What does it carry along?** | Cards, in all 78 layers | Sheets in 30 layers, cards in 10 |
| **Does it use layers more than once?** | Yes, 28 of the 78 run twice | No |
| **Does it look anything up in a table?** | Its page doesn’t mention one | Yes, 16 rows for each token |

*Table: Four questions for a new model. {#table-ask .stack}*

<details class="numbers"><summary>For the curious: the rest of the family</summary>

| Kind | What is different | Where you meet it |
| --- | --- | --- |
| **Decoder only** | Nothing. Every word looks left. It is the one we built | GPT, and nearly every chat model |
| **Encoder only** | Every word looks both ways. Good for reading a text, not made for writing one | BERT (2018) |
| **Encoder and decoder** | One stack of layers reads. Another writes, and looks things up in the first | The transformer of 2017, T5 |
| **State space model** | Carries a sheet and never looks back. Mamba-2 is, at its core, [linear attention with a keep gate](https://arxiv.org/abs/2412.06464) | [Mamba](https://arxiv.org/abs/2312.00752) (2023) |
| **Text diffusion** | Starts from a block of random words, and cleans up all of them together in several rounds | [DiffusionGemma](https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/) (2026) |
| **Vision transformer** | The “words” are small squares cut from a picture | [ViT](https://arxiv.org/abs/2010.11929) (2020), and most models that can see |

</details>

<h2 class="bare">The last stop</h2>

That was the last part. You can now read a sentence like the two on X, say what each word in it means, and check whether it is true. Try these out loud before you open them.

<details class="qa"><summary>A friend says: “Transformers are 75% RNNs now.” What do you answer?</summary><p>That it is true for about a third of the new ones. In 15 of the 43 models we counted, about three quarters of the layers or more carry a sheet that never grows, as an RNN carries its note. The other 28 have none. And all of them still keep cards somewhere, to look things up exactly.</p></details>
<details class="qa"><summary>A card and a row in the phrase book are both lists of numbers that a word can use. What is the difference?</summary><p>A card is about this text. It is written while the model reads, and found by comparing a request with its label. A row was filled in training and is the same for every text. The last two or three words lead straight to it, with nothing to compare.</p></details>
<details class="qa"><summary>Ask River-1-Base the four questions of <a href="#table-ask">the last table</a>. What does it answer?</summary><p>A word looks only at earlier words, in 46 layers only at the newest 2,048 and in 16 at all of them. It carries cards, and no sheet. River mentions no layer that is used twice. And it does look things up in a table: 48 rows for each token.</p></details>
<details class="qa"><summary>In River-1-Base a token carries four lists, and they trade parts at every step. Why must the shares add up to 100%?</summary><p>So that a trade makes the total neither bigger nor smaller. There are 124 trades, one after another. If each made the numbers only 10% bigger, they would be about 136,000 times as big at the end.</p></details>
<details class="qa"><summary>What do all the ideas in this post have in common?</summary><p>Each one repairs what a model can remember, or what it costs to run. A window can’t see far, so we carry a note. One note is too small, so we keep a card for every word. The cards pile up, so some models go back to one sheet, and keep a few cards beside it.</p></details>

Now pick the idea you like best, and explain it to a friend today.

## What this small test can’t say

- **It is mostly one task, with tiny models.** Reading numbers aloud is about looking things up. Other tasks may rank these models differently, and 150,000 weights say little about models a million times larger.
- **Most numbers for large models are not ours.** They come from the papers and files we link to.
- **We ran none of the hybrids in Part 5.** What we did there ourselves is count layers and multiply sizes. The 43 models of one gallery are not all models, and in a few months the count may look different. What we say about River-1-Base comes from its makers.

<details class="numbers"><summary>For the curious: how the tests were run</summary>

All models that read numbers aloud were trained with the same recipe, and we didn’t tune each one. Most results are the average of three runs (six for the experts), and the order of the five models was the same in every run. A few of the smaller tests are one run each. Trained four times as long, in one run each, the RNN gets 46%, the LSTM 97% and the transformer over 99.9%.

GLM-5.4 with four passes is our own test, on a copy compressed to about 2 bits per number. The full model may gain less.

</details>

## Run it yourself

[The notebook](/notebooks/rnn-to-moe.ipynb) has nearly all the numbers, and the code for everything we measured in Parts 1 to 4 except the test on GLM-5.4. For [](#fig-far) and [](#fig-used) it shows one run of each model, where this post has the average of three. Its last part has the tests on the two readers and the three gates. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/rnn-to-moe.ipynb). Most of it runs on an A100 in under 40 minutes. New to code? Start with [The code behind RNNs, transformers and loops](/posts/2026/rnn-to-moe-code.html), which has a small notebook that needs no graphics card. That one also has the memory sum of Part 5 and the tiny phrase book, and it is [free to run in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/rnn-to-moe-code.ipynb).

Change something, and guess what will happen before you run it. Three to start with:

- Add Arabic (`ar`), which also says the ones before the tens. Does the attention jump to the 7 before the 2, as in German?
- Give the LSTM a note twice as long. How much further does it get?
- Take the places out of the transformer, the numbers that say which token comes first. Ours still got 56% right. Can you say why? (Think of how many cards the first word can see, and how many the tenth.)

These explain some of it better than we can:

- [Stanford’s CME 295, lecture 5](https://www.youtube.com/watch?v=25KIyaeI_Fg&t=567s) builds FlashAttention step by step.
- [Horace He](https://horace.io/brrr_intro.html) writes about fetching and computing.
- [Reiner Pope](https://www.youtube.com/watch?v=xmkSf5IS-zw&t=1333s) shows at the blackboard why serving a model is like running a train timetable.
- [Jeremy Howard](https://www.youtube.com/watch?v=dHBEQ-Ryo24&t=330s) talks about LSTMs, and what is coming back.
- [Maarten Grootendorst](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers) has drawn a visual guide to looped transformers.
