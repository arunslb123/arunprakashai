---
title: "RNNs, transformers, MoE and loops"
description: "How a chat model remembers what you wrote, what that costs, and what the newest models do about it. From the RNN to the mixed models of 2026, one step at a time."
date: 2026-12-26T12:00:00Z
updated: 2027-01-01
topic: models
cover:
  idea: "What do you keep of the past?"
  motif: lookback
  ground: light
tags: ["RNN", "LSTM", "BiLSTM", "attention", "transformer", "FlashAttention", "KV cache", "speculative decoding", "mixture of experts", "linear attention", "looped transformer", "hybrid attention", "Engram", "hyper-connections", "Kimi K3", "Qwen4", "River-1", "Neo-Flash", "PyTorch"]
---

**By the end you can explain to a friend how a chat model keeps track of what you wrote, and what that costs in memory and time. You will also know what the newest models do about it.**

First a game. Read this list once, as if someone told you over the phone:

> Maya 7, Sam 3, Ida 5, Leo 8, Nina 2, Omar 6

Now look away. Which number did Leo have?

It was 8. You had to hold on to all six numbers, because you didn’t know yet who would be asked about. With the question first it is easy. You wait for Leo and let the others go by.

Round two. You get one sticky note, with room for three words. Read this once and fill your note:

> Maya left her red bicycle at the station because it had started raining, and she asked her brother Sam to collect it before six.

Cover the sentence. Using only your note, where is the bicycle?

If your note says “bicycle, collect, six”, you can’t tell. You had to choose three words before you knew the question.

What would you change? Perhaps you would keep all the words, and look for the right one when the question comes. That works, but it takes a lot of memory.

The whole post is about this choice. Every model in it has its own answer to two questions: **what do I keep, and what does it cost?**

The post is long, because it leaves no step out. There are five parts, with a place to stop after each one. A part takes about an hour, and the last one nearly two. So read one section at a time, and come back when you like.

When a question is likely to come up, it stands there in bold, with the answer right behind it. And every idea ends with a line to say to a friend.

The few lines of code repeat what we have just done by hand, so you can skip them. (If you want to read them, [The code behind RNNs, transformers and loops](/posts/2026/rnn-to-moe-code.html) goes through the code line by line, with a short video for each idea.) [](#table-short) at the end has it all on one page.

<h2 class="bare part">Part 1: One note</h2>

How far does a model get if it may carry only one note, like the one you just filled?

## Numbers, read aloud

A **model** is a program that has learned its job from examples. We want to see how one remembers. A chat model is far too big to follow step by step. So we trained small models of our own, on a job that can’t be done without a memory.

### The tape and the job

Nearly all of them learn the same job: to read a number aloud. (A few later ones get a puzzle instead.) The model gets the digits one at a time, and then a language (`en`, `de` or `fr`, for English, German or French). Then it writes the number in words.

```text
4 2 7 en  four hundred twenty seven .
4 2 7 de  vier hundert sieben und zwanzig .
4 2 7 fr  quatre cent vingt sept .
```

We call such a line the **tape**. Each item on it is a **token**: here a digit, a language, a word, or the full stop that says “done”. (German writes 427 as one long word. We cut it into its parts.)

**Why this job?** You can check every answer yourself. And it needs memory, because “seven” comes from a digit that was read several steps earlier. German is harder still. It says “four hundred seven and twenty”, so a model can’t go through the digits in order, as [](#fig-tape) shows. (The idea grew out of fast.ai’s [chapter on language models](https://github.com/fastai/fastbook/blob/master/12_nlp_dive.ipynb).)

<figure class="figure" id="fig-tape" data-draw="rnn/tape">
<figcaption>Which digit each word comes from. In German the lines cross. The dot marks the end.</figcaption>
</figure>

### Three parts, one after another

Say the tape holds `4 2 7 en four hundred`. The next word should be “twenty”. How does a model get there? It has three parts, and each one hands its result to the next. [](#fig-parts) follows the word “hundred” through all three.

<figure class="figure" id="fig-parts" data-draw="rnn1/parts">
<figcaption>How a model gets from “hundred” to “twenty”. The words in quotes are ours, because the real lists are only numbers. The scores are made up.</figcaption>
</figure>

| Part | What goes in | What comes out |
| --- | --- | --- |
| **First step** | The word “hundred” | A list of numbers that only says “I am hundred” |
| **Middle part** | That list, and what the model has kept of `4 2 7 en four` | A new list that says something like “the 2 is next, in English” |
| **Last step** | The new list | A score for every word the model knows, and “twenty” has the best one |

**What is inside these parts?** Arithmetic, mostly multiplying and adding. The numbers it takes for this are stored inside the model. They are called its **weights**, and most of our models have about 150,000 of them. Training sets them, as we will see further down.

### A list of numbers for each token

Nobody can calculate with the word “hundred”. So the first step swaps every token for a list of numbers. It looks the list up in a table that has one list for each token. (The numbers in this table are weights too.) The list for the 7 might be [0.3, −1.2, 0.8, …] (we made these up). Such a list is the token’s **embedding**.

**Why a list, and not one number?** One number would put all tokens in a row, like marks on a ruler. A 7 would be “more” than a 4, and here it is only a different digit. And where on the ruler would `en` go?

A list can say several things at once. Say the first place means “digit”, the second “language” and the third “English”. Then the 7 could be [1, 0, 0], `en` could be [0, 1, 1] and “hundred” [0, 0, 1]. The 4 would be [1, 0, 0] as well, so we need more places to tell it from the 7. Real lists aren’t so tidy. Training finds the numbers, and no person can read them.

**How long is such a list?** Inside one model, every token has a list of the same length. This length is the **embedding size**. It changes only from model to model. Here are our five, so far only names, in the order in which you will meet them:

| Model | Numbers in each embedding |
| --- | --- |
| Window | 96 |
| RNN | 220 |
| LSTM | 124 |
| LSTM with attention | 102 |
| Transformer | 72 |

**Why isn’t it the same for all?** To keep the race fair, each model gets about 150,000 weights in total. Longer lists use up more of them, because the table gets bigger, and there is more to multiply in every part. Think of five cars, each built from the same amount of metal. A car with few parts can be long. A car with many parts has to be shorter. The RNN has a plain middle part, so it can afford long lists. The transformer has the most parts, so its lists are the shortest.

Does the longest list win? No, the shortest does. The transformer will make the fewest mistakes of the five. So a longer list isn’t what makes these models remember better.

### What “remembers” means

The embedding of “hundred” is the same in every number. It says nothing about the 4, the 2 or the 7. So something has to bring in what came earlier on the tape. That is the job of the middle part, and it is all we mean when we say that it **remembers**.

**What would happen without it?** The last step would know only “hundred”. It couldn’t tell 427 from 457, because both tapes have “hundred” at this point. It would have to say the same word after every “hundred”, whatever the number is.

The middle part is also the only one that changes in this post. The first step, the last step and the training work in the same way in all our models. What the middle part does with the past gives each model its name. The first looks at the last four tokens, and we call it the window. The next one carries a note. A later one keeps a card for every word.

### Scores for 112 tokens

The last step picks the word. Our models know only 112 different tokens, most of them words. That is enough for numbers of up to 12 digits in three languages. The last step turns the new list into a score for each of the 112. In the drawing above, “twenty” gets 8.7, “seventy” 5.2 and “hundred” 1.1. (They are made up. Further down we work out a score by hand.) The best score wins, so the model writes “twenty”.

**Is 8.7 a percentage?** No. A score only says how well a word fits, compared with the other words. It can be below zero, and the 112 scores don’t add up to 100.

### One word at a time

One trip through the three parts gives one word. The word goes onto the end of the tape, and the model starts again with the longer tape:

| What is on the tape so far | The word the model writes next |
| --- | --- |
| `4 2 7 en` | four |
| `4 2 7 en four` | hundred |
| `4 2 7 en four hundred` | twenty |
| `4 2 7 en four hundred twenty` | seven |
| `4 2 7 en four hundred twenty seven` | the full stop, so it is done |

The third row is the one we have just followed.

**Why does the word go onto the tape?** So that the model can see what it has already said. If the tape stayed `4 2 7 en`, the same arithmetic would give the same result every time. The model would write “four” again and again.

**Does a chat model work like this too?** Yes. It has the same three parts, and it writes one token at a time. On its tape are your question and its own answer so far. Its tokens are words and pieces of words, and it has far more weights. One more thing is different: many chat models don’t always take the word with the best score. They pick one by chance, and words with good scores are picked more often. So the same question can get two different answers.

### How it learns

At first the weights are random numbers, and so the model writes nonsense. **Training** changes them. It uses 300,000 examples, each a tape with the right words on it.

It works like tuning a guitar. You play a chord and hear that it is off. You find out which strings are to blame, turn their pegs a little, and play again. Here the pegs are the weights. A guitar has six, and most of our models have about 150,000.

[](#fig-learn) shows one round, with numbers we made up.

1. **Guess.** The tape says `4 2 7 en`. The model gives “four” a score of 5.0 and “forty” a score of 7.0. So it says “forty”.
2. **Compare.** The right word is in the example. It is “four”.
3. **Blame.** We go back through the arithmetic, from the last step to the first. For each weight we work out how much it had to do with the mistake. Did it push “forty” up? Did it hold “four” down? That is its **blame**. (The usual name is **gradient**.)
4. **Nudge.** We change each weight a little, so that the right word scores better. Now “four” gets 5.1 and “forty” gets 6.9.

<figure class="figure" id="fig-learn" data-draw="rnn1/learn">
<figcaption>One round of training. At the bottom are the same two scores after many examples. All the numbers are made up.</figcaption>
</figure>

“Forty” is still ahead. But each round moves the scores a little. After many examples “four” has 9.1 and “forty” has 6.0, and the model writes the right word.

**Why not one big nudge?** Because the same weights are used for every number. A big jump that repairs 427 could spoil 813. So the weights move in small steps. In the real training, one round takes 256 tapes at once, and one nudge has to suit them all. There are 3,000 rounds, so each example comes up two or three times on average.

**How do we know which weight is to blame?** Let’s do it by hand for the last step. Say the list that comes in has only two numbers, 1 and 2. Each word has two weights, one for each number of the list. For “four” they are 3 and 1, for “forty” they are 1 and 3. We multiply each number by its weight and add up:

| Word | Its score before the nudge | Its score after the nudge |
| --- | --- | --- |
| “four” | 1 × 3 + 2 × 1 = 5.0 | 1 × 3.02 + 2 × 1.04 = 5.1 |
| “forty” | 1 × 1 + 2 × 3 = 7.0 | 1 × 0.98 + 2 × 2.96 = 6.9 |

Look at “four”. Its first weight went up by 0.02, its second by 0.04. Why did the second one move twice as far? It is multiplied by the 2 in the list, and the first only by the 1. So it has twice as much to do with the score, and gets twice the blame. How big the nudges are altogether is our choice, and we keep them small.

**And the weights further back?** They get their blame in the same way, one step at a time. First we work out how much each number in the list had to do with the mistake. Take the 2, and the weights from before the nudge. If it were a 3, “four” would get 1 × 3 + 3 × 1 = 6, and “forty” 1 × 1 + 3 × 3 = 10. “Forty” would be 4 ahead, and not only 2. So the 2 gets its share of the blame. We can’t nudge it, because it isn’t a weight. But weights made it, one step earlier. So next we do the same for those weights, and so on, back to the first step.

**Do the embeddings change as well?** Yes, while the model learns. They are weights, so they start out random and are nudged like all the others. When training is over, no weight changes any more:

| | Do the weights change? | Which word goes onto the tape? |
| --- | --- | --- |
| **While it learns** | Yes, a little in every round | The right one, also when the guess was wrong |
| **While it reads and writes** | No | Its own, right or wrong |

Why does the right word go on, even after a wrong guess? Otherwise one early mistake would spoil the rest of the example.

### How we test it

Then comes the test, with 9,000 questions. Each one is a number and one of the three languages, and the model has to write all the words. Most of the numbers are long, with up to 12 digits. And all of them are new to the model. Otherwise it could have learned the answers by heart.

**Why must every word be right?** Because one wrong word makes it a different number. “Four hundred seventy seven” is only one word away from 427, but it is 50 too many. So an answer counts only if all its words are right. Our second model, for example, will get 10%. That is 900 answers without a single mistake.

**Is 10% any good?** Compare it with a blind guess. Even for 42, three tokens have to be right in a row: “forty”, “two” and the full stop. Someone who picks blindly among 112 gets one right 1 time in 112, and three in a row about 1 time in 1.4 million. So a blind guess gets practically 0%, and a model with 10% has learned a good deal.

**Say it:** the model gives every word it knows a score, writes down the best one, adds it to what it has read, and starts again.

<details class="qa"><summary>The model writes “four”, and the word goes onto the tape. Has the model learned something?</summary><p>No. The tape is longer now, but no weight has changed. The tape is what the model is reading at the moment. The weights are what it has learned, and they change only in training.</p></details>

## A window can’t see far enough

How much of the tape does a model have to see? Let’s begin with as little as possible, a model that looks at the last few tokens and forgets the rest.

Picture a strip of paper with a small window cut in it. You lay it over the tape. Four tokens show through, and the paper covers all the others. After every word, the window moves on by one token. That is our first model, and we call it the **window**. With 427 it goes like this:

1. It sees `4 2 7 en`. All three digits are in view. It writes “four”, which is right.
2. The window moves on by one token. Now it sees `2 7 en four`. The word that most often comes next is “hundred”, so it writes that, and it is right again.
3. The window moves on again, to `7 en four hundred`. It has to say the 2 now, and the 2 is out of view, as [](#fig-window) shows. So it can only guess. It writes “seventy”, which is wrong.
4. It sees `en four hundred seventy`, with no digit at all, and writes “seven”. That is right, but only by luck. Give it 429 and it guesses “forty”, then “seven” again.

<figure class="figure" id="fig-window" data-draw="rnn/window">
<figcaption>What the window sees when it has to write the third word of 427. “Seventy” is what our model really writes.</figcaption>
</figure>

So 427 becomes “four hundred seventy seven”. So do 457 and 497, because in step 3 all of them look the same.

**Why does it say “seventy”?** Not because it sees the 7. With 429 it sees a 9, and it says “forty”. Nothing in view tells the model which tens word comes next, because the covered digit can be anything. In training, the eight words from “twenty” to “ninety” all came next about equally often. (The covered digit can also be a 0 or a 1. Then another kind of word comes next, “seven” in 407 and “seventeen” in 417.) So now the eight all get nearly the same score.

We can turn these scores into percentages (Part 2 shows how). Then “seventy” has 12%, “twenty” 11%, and the lowest of the eight, “eighty”, has 8%. (The other 104 tokens share the 19% that are left.) “Seventy” is a little ahead, so it wins. With a 9 in view the sums come out slightly different, and “forty” wins by even less. Which of the eight it is tells us nothing about the covered digit. The model always writes something, even when it has no idea.

### What the window really is

Inside this model are the three parts from before:

1. The first step looks up the embeddings of the four tokens in view. Each is a list of 96 numbers.
2. The middle part lays the four lists end to end, which makes 4 × 96 = 384 numbers. These go through a small **feed-forward network**. It multiplies them by its weights and adds up, twice in a row, with a small extra step in between. The first time gives 256 numbers (we chose that), and the second time one new list of 96. (It is called feed-forward because the numbers only go forward, and nothing comes back in. Part 2 shows one at work.) For the first time alone, each of the 384 numbers needs 256 weights, one for each result. That makes 98,304, about two thirds of all the weights this model has. That is why its lists are only 96 long, although it has so few parts.
3. The last step turns the new list into scores.

A token that is out of view isn’t among the 384 numbers. It isn’t blurred or hard to find. For this model it was never there.

**Why not make the window longer?** That only moves the edge. A longer text still runs out of view. And every extra place needs weights of its own. One more token brings 96 more numbers, and our network needs 256 weights for each of them. So a window of five tokens would need about 25,000 weights more than the 150,000 it has. We want something that works for a text of any length.

### How often it is right

For the first row of this table, we put the right first two words on the tape and looked only at the third. We did that for all 648 numbers like 427, with a word for the tens and one for the ones. The other two rows come from the big test, with all three languages.

| What we counted | How often it is right | What that tells us |
| --- | --- | --- |
| The tens word of a three-digit number in English, such as the “twenty” in 427 | 81 times in 648, or 1 in 8 | A blind guess among the eight tens words does as well |
| Whole numbers with three digits | 2% | In English and French the last digit is out of view too, so two guesses in a row have to be right. German says the last digit before the tens, while it is still in view, so there only the tens word is a guess |
| Whole numbers with four digits or more | 0% | Even more digits are out of view |

**Say it:** a window sees the last few words perfectly. Everything before them is gone.

<details class="qa"><summary>Which three-digit numbers does the window turn into “four hundred seventy seven”? Is it ever right?</summary><p>All those that start with a 4 and end with a 7, from 407 to 497. At the third word they all look like <code>7 en four hundred</code>, so they all get the same answer. It is right only for 477, and there it is luck.</p></details>

## An RNN carries a note

The window fails because whatever slides out of view is gone. What do people do when they can’t look back? They take a note.

So we give the middle part of the model one sticky note. It always stays the same size, however long the text gets. After every token the middle part writes the whole note again, with the new token worked in, and throws the old one away. Here it is with 427, starting from a blank note. (The words on the note are ours. What is really on it comes next.)

| The model reads | What its note says afterwards |
| --- | --- |
| `4` | 4 |
| `2` | 4, 2 |
| `7` | 4, 2, 7 |
| `en` | 4, 2, 7, in English |

Now it has to write. The last step picks the words, and it can’t see the tape. The middle part hands it only the note. Here that is enough:

1. The last step reads the note “4, 2, 7, in English” and picks **“four”**.
2. “Four” goes onto the tape, and the model reads it like any other token. The new note says “4 is done, 2 and 7 to come, in English”.
3. The last step reads the new note and picks **“hundred”**.
4. The model reads “hundred” and writes the next note. So it goes on, until the last step picks the full stop.

This is an **RNN**, short for recurrent neural network. “Neural network” is the usual name for models that learn weights, like all of ours. “Recurrent” means that something keeps coming back. Here it is the note: what comes out at one token goes in again at the next, as in [](#fig-note).

<figure class="figure" id="fig-note" data-draw="rnn/note">
<figcaption>An RNN reading 427. Every note is made from the new token and the note before it. Six squares stand for the 220 numbers. The colours only show that they change.</figcaption>
</figure>

### What is really on the note?

No words at all. The note is a list of numbers, 220 of them in our RNN. We call each place in this list a **slot**. Picture a row of small boxes. The box is the slot, and the number in it is what the model has put there.

How can boxes hold 427? Let’s pretend that the note has only three, one for each digit. [](#fig-slots) shows them filling up.

<figure class="figure" id="fig-slots" data-draw="rnn1/slots">
<figcaption>A note with only three slots, while a model reads 427. We made this tidy on purpose.</figcaption>
</figure>

Look at the moment when it reads the 2. The first box still holds the 4, the second gets the 2, and the third is still empty.

A real note isn’t so tidy. Nobody tells the model to use the first box for the first digit. In the trained RNN each digit is spread over many of the 220 slots, and one slot holds a bit of several digits. How can that work? Say one box holds 4 + 7 = 11, and another 7 − 4 = 3. (We made this up.) Neither digit has a box of its own now. But two weights of 0.5 bring back the 7: 11 × 0.5 + 3 × 0.5 = 7. And with 0.5 and −0.5 we get the 4: 11 × 0.5 − 3 × 0.5 = 4. Training finds some way that works. If you printed the note, you would see 220 numbers such as 0.31 and −0.87, and they would tell you nothing.

**Isn’t that the same as an embedding?** Both are lists of numbers, so they are easy to mix up. They do different jobs:

| | Embedding | Note |
| --- | --- | --- |
| What it stands for | One token, “this is a 7” | Everything read so far, “4, 2, 7, in English” |
| How long it is in our RNN | 220 numbers | 220 numbers too, but it is another list |
| How many there are | One for each of the 112 tokens | One |
| When it changes | Only while the model is trained | At every token, whenever the model reads |
| Its usual name | Embedding | **Hidden state** |

So an embedding is something the model has learned. The note is something it is holding right now. For every new number that it reads aloud, it starts with a blank note, a list of zeros.

### How one note becomes the next

Two things go in: the old note, and the embedding of the token it is reading. One new note comes out. Let’s make a single slot of it, with numbers we made up.

1. **From the old note.** The model multiplies every number on the old note by a weight, and adds it all up. Say that gives 0.9.
2. **From the new token.** It does the same with the numbers of the embedding, and other weights. Say that gives 0.6.
3. **Add the two.** 0.9 + 0.6 = 1.5.
4. **Squash.** The result goes through a function called **tanh**, which pushes any number to somewhere between −1 and 1. Our 1.5 becomes 0.91. Without this step, a number that grows a little at every token could get bigger and bigger without end.

So this slot of the new note holds 0.91. (A real slot can never hold a 4, as in our tidy picture.) The other 219 are made in the same way, each with weights of its own. Then the new note goes to two places: to the last step, and into the same four steps at the next token.

In code it is one line for all 220 slots. `from_note` is step 1 and `from_token` is step 2, each with weights of its own. `token` is the embedding. `torch` is PyTorch, a collection of ready-made code for building models, and `torch.tanh` is the squashing:

```python
# mix the two, then squash
note = torch.tanh(from_token(token) + from_note(note))
```

The line is the same at every token, with the same weights. So a longer text needs no extra weights. The window couldn’t do that.

But look at what the line doesn’t say. It never says “leave this slot alone”. All 220 slots are worked out again at every token, also the ones with a digit that we still need. That is the weak spot of the RNN.

### Did it forget, and how would we know?

The RNN gets 427 right in English and French. (In German it mixes up the 2 and the 7.) Then we gave it 52,816, in English. It should write “fifty two thousand eight hundred sixteen”. It wrote “fifty two thousand eight hundred **seventy four**”.

There is no 7 and no 4 in that number. Like the window, the RNN always writes something, also when it no longer knows.

So what is left on the note after a long number? We would like to look, but nobody can read those 220 numbers.

Imagine a friend who writes down phone numbers in a secret code. You can’t read the code. So you find someone who learns to read it: you show them many of your friend’s notes, and each time you say which number was meant. We did that for the RNN. The translator is a second, very small model, and we call it the **tiny reader**. [](#fig-probe) shows the test.

1. **We train the tiny reader.** The RNN reads 20,000 random numbers of 12 digits. After the last digit, the tiny reader gets the note, together with the right digits. So it learns how the notes work. The RNN itself is finished, and none of its weights change.
2. **We test it.** The RNN reads 12 new digits. The tiny reader gets only the note, never the digits.
3. **We ask:** which digit was in the 1st place? Which was in the 2nd? And so on, up to the last.
4. **We do this with 4,000 new numbers,** and count how often each answer is right.

<figure class="figure" id="fig-probe" data-draw="rnn1/probe">
<figcaption>How we find out what is still on the note. What the tiny reader says here is an example.</figcaption>
</figure>

Here are three of its twelve results:

| Which digit | How often the tiny reader is right | What that tells us |
| --- | --- | --- |
| The last | 100 times in 100 | It is clearly on the note |
| The 1st | 92 times in 100 | It is mostly still there |
| The 5th | 18 times in 100 | It is nearly gone |

**Why is 18 so bad?** Because there are ten digits, 0 to 9. Someone who can’t see the note at all, and only guesses, is still right about 10 times in 100. So 10 means “the note says nothing about this digit”, and 18 is only a little better.

[](#fig-left) has all twelve. Read it from left to right: the start is good, the middle fades away, and the end is good again.

<figure class="figure" id="fig-left" data-rnn="left">
<p class="chart-title">Digits we could read back from the RNN’s note, in %</p>
<div class="strips" style="--n:12;--name:9.5rem">
<div class="head"><p>Digit</p><div class="cells"><i>1st</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>last</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 1st: 92%, 2: 59%, 3: 32%, 4: 23%, 5: 18%, 6: 16%, 7: 15%, 8: 14%, 9: 16%, 10: 27%, 11: 82%, last: 100%"><i style="--v:0.918">92</i><i style="--v:0.590">59</i><i style="--v:0.322">32</i><i style="--v:0.226">23</i><i style="--v:0.176">18</i><i style="--v:0.155">16</i><i style="--v:0.148">15</i><i style="--v:0.144">14</i><i style="--v:0.155">16</i><i style="--v:0.271">27</i><i style="--v:0.819">82</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>Read back right after the last digit, for 4,000 random numbers of 12 digits. A blind guess gets about 10%.</figcaption>
</figure>

**Why is the first digit still there, when it is the oldest?** Because the model needs it first. Its very first word depends on that digit, so training has taught it to hold on to it. The RNN still can’t leave a slot alone. But it can write the digit onto the new note again at every token. For the 1st digit it has learned to do that well, for the 2nd only partly, and for the ones in the middle hardly at all.

**Is the tiny reader a feed-forward network, like the one in the window?** Nearly. That one multiplies and adds up twice in a row. The tiny reader does it only once. It multiplies the 220 numbers by weights and adds them up, and so it gets ten scores for each place, one for each digit. The highest score wins. (The usual name is a **linear probe**.) We keep it that simple on purpose, because we want to test the note and not the reader. If even such a simple reader finds a digit, it is written clearly.

**And if it doesn’t find the digit, is it really gone?** Not for sure. It could be there, but too blurred for so small a reader. So we also trained a bigger one, a real feed-forward network. It multiplies and adds up three times in a row. (The two lists in between are called **hidden layers**.) Near both ends of the number it finds more than the tiny reader. But in the middle it hardly does better: it gets the 7th digit 18% of the time, where the tiny reader gets 15%. So there is hardly anything left there to read.

Now back to 52,816. Right after the last digit, the 1 and the 6 are almost certainly on the note, because the RNN has only just read them. But then it reads `en`, and five words come before “sixteen”: fifty, two, thousand, eight, hundred. It reads each of them like any other token, and each time it writes the whole note again. The 1 and the 6 have to survive all of that.

### Why each rewrite costs something

Think of a photocopy. Now copy the copy, and then copy that one. Each time the picture is still there, and a little paler.

**Why does the note fade?** Because every slot takes in something of the new token, and then it is squashed. So what a digit left there gets mixed with other things, and is a little harder to make out.

Say each rewrite keeps 0.9 of what a digit left on the note. (That is an example, we didn’t measure it.) After one rewrite 0.9 is left. After two it is 0.9 × 0.9 = 0.81. After ten it is 0.35, and after thirty 0.04, or 4%. Losing a tenth doesn’t sound like much. Thirty times in a row, it is nearly everything.

### Why training hardly repairs it

The RNN has seen 300,000 examples. Why didn’t it learn to look after the middle digits?

Remember how it learns. When a word is wrong, each weight gets its share of the blame, and is nudged. Now say a word is wrong because a digit was lost 30 tokens earlier. To change what happened back then, the blame has to travel back to that place, through all 30 notes, one after another.

**What happens to the blame on the way?** Each note was made by multiplying the one before by weights. On the way back, the blame goes through the same weights, so it is multiplied too. Say a slot goes into the next note times 0.9. (We made this up, and leave out the squashing.) Only 0.9 of it gets through. So it had only 0.9 as much to do with the mistake as the slot it went into, and it gets 0.9 of that slot’s blame. One note further back it is 0.9 of that again. So at every note the blame is multiplied by some number that depends on the weights.

It is like a message that is passed on along a line of people. If each one says it a little more quietly than the one before, the last person hears nothing. If each one says it a little louder, it ends in shouting. Here are both. The blame starts as 1, and the numbers it is multiplied by are made up:

| Notes on the way back | Blame left if each note multiplies by 0.9 | Blame left if each note multiplies by 1.1 |
| --- | --- | --- |
| 1 | 0.9 | 1.1 |
| 10 | 0.35 | 2.6 |
| 30 | 0.04 | 17 |
| 100 | 0.00003 | 13,781 |

The usual name for the blame is **gradient**, as we saw. So the two troubles are called like this:

- **Vanishing gradient.** Almost no blame gets back to the early tokens. So the model hardly ever finds out that it should have held on to that digit. Nothing breaks. It just stays forgetful.
- **Exploding gradient.** The blame gets so big that the weights jump far too much, and training can fall apart.

[](#fig-blame) lets you choose the number.

<figure class="figure" id="fig-blame" data-demo="blame">
<p class="chart-title">How much of the blame gets back through 30 notes</p>
<p class="by">Every note multiplies the blame by <b>0.90</b>.</p>
<p class="sentence">After 30 notes, 0.04 of the blame is left.</p>
<div class="way" role="img" aria-label="One bar for each note. From the wrong word on the right to the first token on the left they get shorter and shorter." style="--one:100.00%"><i style="--v:4.24%"></i><i style="--v:4.71%"></i><i style="--v:5.23%"></i><i style="--v:5.81%"></i><i style="--v:6.46%"></i><i style="--v:7.18%"></i><i style="--v:7.98%"></i><i style="--v:8.86%"></i><i style="--v:9.85%"></i><i style="--v:10.94%"></i><i style="--v:12.16%"></i><i style="--v:13.51%"></i><i style="--v:15.01%"></i><i style="--v:16.68%"></i><i style="--v:18.53%"></i><i style="--v:20.59%"></i><i style="--v:22.88%"></i><i style="--v:25.42%"></i><i style="--v:28.24%"></i><i style="--v:31.38%"></i><i style="--v:34.87%"></i><i style="--v:38.74%"></i><i style="--v:43.05%"></i><i style="--v:47.83%"></i><i style="--v:53.14%"></i><i style="--v:59.05%"></i><i style="--v:65.61%"></i><i style="--v:72.90%"></i><i style="--v:81.00%"></i><i style="--v:90.00%"></i><i style="--v:100.00%"></i><s></s><span class="one">1</span><span class="top">Top of the chart: 1</span></div>
<p class="ends">first token <i></i> wrong word</p>
<div class="after"><p style="grid-column:1">30 notes <b>0.04</b></p><p style="grid-column:11">20 notes <b>0.12</b></p><p style="grid-column:21">10 notes <b>0.35</b></p><p style="grid-column:32">start <b>1</b></p></div>
<figcaption>The blame starts as 1 at the wrong word and travels back to the left. Every note multiplies it by the number you choose.</figcaption>
</figure>

**Can’t we just make the blame bigger again?** Exploding is easy to repair: we put a cap on the blame, so that it never gets too big. (That is called **gradient clipping**, and our training does it too.) Vanishing isn’t. The same weights work at every token, so each weight gets the blame from all the tokens, added up. That is the faint blame from far back and the strong blame from nearby. If we made it all louder, the nearby words would still drown out the rest. So the repair has to be in the model itself. That is the next section.

**Does this happen while I chat with a model?** No. Blame exists only in training. When the model writes an answer, nothing travels back, and no weight changes. But an RNN’s note fades then too, because it is still written again at every token.

### How good is it?

| Model | All test numbers | Numbers with 3 digits | Numbers with 8 digits |
| --- | --- | --- | --- |
| Window | 0.2% right | 2% right | 0% right |
| RNN | 10% right | 77% right | 0% right |

Both have about 150,000 weights, and “right” means that every word is right. The first column is so low because most of the test numbers are long. So one note is a big step forward for short numbers. But with eight digits it is no help any more.

**Would a longer training help?** Yes, up to a point. After four times as many rounds the RNN gets 46% of all the test numbers right (one run). It now gets most numbers with up to seven digits right, and 41% of those with eight. But with ten digits it is only 6%, and with twelve still 0%. So more training moves the edge, but doesn’t remove it.

**Say it:** an RNN carries one small note and writes it out again after every word. Each time, a little of the old gets lost.

<details class="qa"><summary>An RNN has read twelve digits. Which ones can it still tell you, and why those?</summary><p>The last two, because they were written onto the note just now and have hardly been rewritten. And mostly the first one, because it needs that digit for its first word, so training has taught it to hold on to it. The middle has been rewritten many times, and is nearly gone.</p></details>

## The LSTM edits the note

An RNN works out every slot of its note again at every token. So a digit that is needed much later is rewritten many times before that, and each time it fades a little. We want a note where most slots stay as they are, and only a few change.

People have such a note. Think of the shopping list on your fridge, in pencil. It says “milk, eggs”. When something changes, you don’t write out the whole list again. You do one of three small things, as in [](#fig-list):

1. **You bought the milk.** You rub it out. The eggs stay on the list.
2. **You are out of bread.** You write “bread” on the list. You also hear the weather on the radio, but you don’t write that down.
3. **You take the list to the bakery.** Right now only the bread matters, so your hand covers the eggs. They are still on the list.

<figure class="figure" id="fig-list" data-draw="rnn1/list">
<figcaption>One list at three moments. In the last one the eggs are covered, but still on the list.</figcaption>
</figure>

So we give the model a note in pencil. At every token it has to answer three questions about it:

- **What do I rub out?** This is the eraser. We call the answer `keep`.
- **What do I write in?** This is the pencil, and the answer is `add`.
- **What do I read out right now?** This is the hand over the list, and the answer is `show`.

Every slot gets its own three answers. Each is a number between 0 and 1. Careful with the first one: it says how much **stays**. With `keep` at 1 nothing is rubbed out, and with `keep` at 0 everything is.

### Three slots, one token

Back to 427, and to the tidy note with three slots, one box for each digit. The model has read the 4, so the boxes hold 4, 0 and 0. Now it reads the 2. For every slot it does the same small sum. It takes what the slot holds, times `keep`. Then it adds what is new, times `add`. (`show` doesn’t change the slot. It comes in the next example.)

What is new here is the 2. Nothing has to be rubbed out yet, so `keep` is 1 in all three slots. Still, each of them needs something different:

1. **Slot 1 holds the 4, and we still need it.** So `add` is 0. That gives 4 × 1 + 2 × 0 = 4. The 4 stays.
2. **Slot 2 is waiting for the second digit.** So `add` is 1. That gives 0 × 1 + 2 × 1 = 2. The 2 goes in.
3. **Slot 3 is waiting for the third digit, and this isn’t it.** So `add` is 0. That gives 0 × 1 + 2 × 0 = 0. The slot stays empty.

[](#fig-edit) shows the three sums, one below the other.

<figure class="figure" id="fig-edit" data-draw="rnn1/edit">
<figcaption>Our tidy note at the moment when the model reads the 2. Every slot has its own <code>keep</code> and its own <code>add</code>.</figcaption>
</figure>

Look at slot 1 once more. A 4 went in, and exactly the same 4 came out. The RNN has no setting for that. It mixes the new token into every slot, and then squashes the result.

### One slot, with decimals

That was tidy on purpose. In a real model a slot doesn’t hold the digit itself, but some number such as 0.50. And the three answers are never exactly 0 or 1, only somewhere in between. So let’s follow one slot through one token, with numbers we made up.

1. **The slot holds 0.50.**
2. **Rub out.** `keep` is 0.98, so 0.50 × 0.98 = 0.49 stays.
3. **Write in.** The model has worked out what it could put here: 0.90. (How, we will see soon.) But `add` is 0.6, so it writes only 0.90 × 0.6 = 0.54.
4. **Add the two.** 0.49 + 0.54 = 1.03. That is what the slot holds now, and it goes on to the next token.
5. **Make a copy.** The last step, which picks the word, never gets the note itself. It gets a copy. So something can be covered there, and the note stays as it is.
6. **Squash the copy.** A slot can grow past 1, and tanh brings the copy back to between −1 and 1, as in the RNN. So 1.03 becomes 0.77.
7. **Show.** `show` decides how much of the copy can be seen. Say it is 0.5. Half of 0.77 is about 0.39, and that is all the last step sees. The slot itself still holds 1.03.

The three numbers `keep`, `add` and `show` are called **gates**, because they decide how much gets through. [](#fig-gates) draws the same slot.

<figure class="figure" id="fig-gates" data-draw="rnn/gates">
<figcaption>One slot of the note at one token, with made-up numbers. Every other slot has three gates of its own. The squashing of the copy is left out.</figcaption>
</figure>

**Is a gate a switch?** No, it is a dial. At 0 nothing gets through, at 1 everything does, and at 0.6 six tenths do. So the model can also rub something out a little, or write it in faintly.

**Does every number have three gates of its own?** Every number on the **note** does, so every slot. The numbers of the embedding have none. The embedding says which token is being read, and there is nothing in it to rub out. Our LSTM’s note has 124 slots. (Its embeddings have 124 numbers too, but those are other lists.) Three gates for each slot make 372 gate values, and the model works out all of them again at every token.

In [](#fig-slot-try) you can turn the dials of one slot yourself.

<figure class="figure" id="fig-slot-try" data-demo="slot">
<p class="chart-title">One slot of the note at one token</p>
<div class="step"><p class="do">Rub out</p><p class="sum"><span><small>old</small> <b class="was">0.50</b></span> <i>×</i> <span><small>keep</small> <b>0.98</b></span> <i>=</i> <span><small>what stays</small> <b class="was">0.49</b></span></p><div class="track"><i style="left:50.00%;width:9.80%"></i></div></div>
<div class="step"><p class="do">Write in</p><p class="sum"><span><small>new</small> <b class="fresh">0.90</b></span> <i>×</i> <span><small>add</small> <b>0.6</b></span> <i>=</i> <span><small>what is written in</small> <b class="fresh">0.54</b></span></p><div class="track"><i class="fresh" style="left:50.00%;width:10.80%"></i></div></div>
<div class="step"><p class="do">Add the two</p><p class="sum"><span><small>stays</small> <b class="was">0.49</b></span> <i>+</i> <span><small>written in</small> <b class="fresh">0.54</b></span> <i>=</i> <span><small>the slot now</small> <b class="was">1.03</b></span></p><div class="track"><i style="left:50.00%;width:20.60%"></i></div></div>
<div class="step"><p class="do">Show</p><p class="sum"><span><small>show</small> <b>0.5</b></span> <i>×</i> <span><small>squashed slot</small> <b class="was">0.77</b></span> <i>=</i> <span><small>what the last step sees</small> <b class="seen">0.39</b></span></p><div class="track"><i class="seen" style="left:50.00%;width:7.80%"></i></div><p class="ends" aria-hidden="true"><span>−2.5</span><span>0</span><span>2.5</span></p></div>
<figcaption>It starts with the numbers from the steps above.</figcaption>
</figure>

Three things to try. Put the dials back after each one:

- **Turn `keep` down to 0.** Nothing stays of the old 0.50. The slot holds only the new 0.54.
- **Turn `add` down to 0 and `keep` up to 1.** The slot holds 0.50 before and 0.50 after. Nothing has happened to it.
- **Turn `show` down to 0.** The last step sees 0. But look at the slot: it still holds 1.03.

### Who sets the gates?

Nobody tells the model “rub out the milk now”. Before it touches the note, it works out each gate with a small sum. Two lists go in: the embedding of the token it is reading, and the copy it showed one step before. Here is the `keep` of our slot, again with made-up numbers:

1. **From the token.** The model multiplies every number of the embedding by a weight, and adds it all up. Say that gives 3.0.
2. **From the copy.** It does the same with the copy, and other weights. Say that gives 0.9.
3. **Add the two.** 3.0 + 0.9 = 3.9.
4. **Squash.** This time the result has to land between 0 and 1. The function for that is called **sigmoid**. It turns 3.9 into 0.98, and there is our `keep`.

A large sum opens the gate. A sum far below zero shuts it: −3.9 would give 0.02.

**How can a sum know that a digit is done?** It knows nothing. The weights stay the same, but at every token other numbers go in, and so another sum comes out. Say our slot stands for the 4 in 427. When the model reads the 2, the sum for `keep` may be 3.9, and nearly all of it stays. Later the model reads its own word “hundred”. The 4 has been said now, and the same weights may give −3.9. Then next to nothing is left. (We made these sums up too.)

`add` and `show` are worked out in the same way, each with weights of its own. So is the new content, our 0.90. Only there the last function is tanh, because new content may also be below zero.

The weights are found in training, like all the others. When the model has rubbed out something that it needs later, it gets a word wrong. Then the weights that set this gate get their share of the blame, and are nudged.

**Why does this note have 124 slots, when the RNN’s has 220?** Because all these sums need weights. The RNN has one set of them, for the new content. The LSTM has four, one for the new content and one for each gate. Both models may have about 150,000 weights in all, so the LSTM has to get by with a shorter note. It needn’t be four times shorter, though. In one set, every slot has a weight for each number in the two lists that go in. For the RNN that makes 220 slots with 220 + 220 = 440 weights each, or 96,800. For the LSTM it is 124 slots with only 124 + 124 = 248 weights each, or 30,752. So four of its sets have about 123,000. (The rest of the 150,000 is in the table of embeddings and in the last step. Shorter lists need less there too.)

### Its name, and the code

This is an **LSTM**. The letters stand for “long short-term memory”. The note is a short-term memory, because it starts blank for every new text. And it is a long one, because the gates let it last. In code the edit takes two lines, for all 124 slots at once:

```python
# rub out a little, write in a little
note = keep * note + add * new
# the copy: squashed, partly hidden
shown = show * torch.tanh(note)
```

`torch.tanh` is the squashing. All the other names stand for lists of 124 numbers, and `*` multiplies two lists slot by slot. The first line is steps 2 to 4 from above: what stays, plus what is written in. The second line is steps 5 to 7. It makes the copy and leaves the note alone. The copy goes to the last step now, and into the sums for the gates at the next token.

**Why may a slot hold 1.03, when the RNN squashes everything to between −1 and 1?** Because squashing changes a number, even when nothing new comes in. Squash 1.03 and you get 0.77. Squash that, and you get 0.65. A slot that should stay as it is must not be squashed every time. And it can’t suddenly run away: the new content lies between −1 and 1, and `add` is at most 1, so one token can add 1 at most.

### Each gate by itself, with 427

We use the tidy note again, to see what the gates **can** do. What a trained model does with them comes a little later.

**`keep` decides what stays.** The note holds 4, 2 and 7, and the model has written “four hundred”. The 4 has done its job, and from now on it would only be in the way. So in slot 1 `keep` goes to 0, and the 4 is gone. In slots 2 and 3 it stays at 1, because the 2 and the 7 are still to come.

**`add` decides what is written in, and where.** When the model read the 2, `add` was 1 in slot 2, and 0 in the other two. When it reads `en`, `add` is 0 in all three, because a language is not a digit. (A real note has other slots for that.)

**`show` decides what is seen right now.** For this one we need German, where 427 is *vier hundert sieben und zwanzig*, “four hundred seven and twenty”. The 7 comes before the 2:

1. The model has written *vier hundert*. The 2 and the 7 are on the note.
2. Now it needs *sieben*, “seven”. In the slot with the 2, `show` goes to 0. The hand covers the 2, and the last step sees only the 7.
3. The model writes *sieben*. Now the 7 has done its job, so `keep` rubs it out. Then comes *und*.
4. Now it needs *zwanzig*, “twenty”. The hand moves away. The 2 is still there, and the last step sees it.

**Why not rub out the 2 in step 2?** Because then it would be missing in step 4. Rubbing out and covering are easy to mix up, because in both cases the last step sees nothing of the digit. The difference comes later:

| What the model does with a digit | Is the digit still on the note? | Can the model use it later? |
| --- | --- | --- |
| **Rubs it out**: `keep` goes to 0 | No | No |
| **Covers it**: `show` goes to 0 | Yes, under the hand | Yes, once the hand moves away |

These are the usual names for all of this:

| Our word | What it is | Its usual name |
| --- | --- | --- |
| `keep` | How much of the old stays | **Forget gate** |
| `add` | How much of the new goes in | **Input gate** |
| `show` | How much of the copy can be seen | **Output gate** |
| The note | What the model holds, and edits | **Cell state** |
| The shown copy | What the last step sees | **Hidden state** |

Two of these names can mislead you. A forget gate at 1 forgets nothing. And the hidden state is the part that is shown. “Hidden” only means that it stays inside the model. It has nothing to do with our hand.

**Wasn’t the hidden state the note itself, in the RNN?** Yes. There one list does both jobs: it is carried on, and the last step reads it. The LSTM has a list for each job, and the one that the last step reads got the old name.

### Why this note lasts longer

For the RNN we said: each rewrite keeps 0.9 of what a digit left on the note. Now take a slot where `keep` is 0.98 at every token, as in our drawing:

| Tokens read since the digit came in | What is left of it if 0.9 stays each time | What is left of it if 0.98 stays each time |
| --- | --- | --- |
| 1 | 90% | 98% |
| 10 | 35% | 82% |
| 30 | 4% | 55% |

Look at the last row: 4% against more than half. Both rates are examples. What matters is that the LSTM can choose. It has a `keep` for every slot, and can leave it near 1 for as long as it needs what is in there.

**And the blame?** In the RNN it has to travel back through every note, and usually it gets weaker at each one. That was the vanishing gradient.

In an LSTM the blame can travel back along the slot. At every token it is multiplied by the same `keep` as the content was on its way forward. That is only fair. Blame says how much something had to do with the mistake, and only 0.98 of the old slot got through. So after 30 tokens 55% of the blame is still there, where 0.9 leaves 4%. Now the model can find out that it should have held on to that early digit. (There are side roads too, through the gates. This is the main one.)

It is a repair, not a cure. At 0.98, only 0.2% is left after 300 tokens.

### What a trained LSTM really does

A hand that covers the 2, an eraser for the 4. Does a trained model work like that? We trained three LSTMs in the same way, each from other random weights at the start. Then we looked inside while they wrote numbers like 427.

| What we looked at | What we found | What that tells us |
| --- | --- | --- |
| `show`, average of all slots | About 0.86 | It stands almost fully open |
| How many slots have `show` nearly shut, under 0.1 | 2 to 11 in 100, depending on the word | The model covers very little |
| Which digits the tiny reader, our translator, finds in the shown copy | All three, 100 times in 100, at every word | No digit is completely covered or rubbed out, not even one that is done |

So trained models are less strict than our story. They mostly edit, and hide little.

What do the edits do, then? They bring the next digit to the front. To see that, we gave the models 648 numbers with three digits and compared the notes they had at each word. These differ only because the digits differ. We can’t read the notes, but we can compare them slot by slot. Take 427 and 527, right before the first word. Only the 1st digit is different, so whatever differs between their two notes comes from it. Between 427 and 428 it comes from the 3rd. Now say the first two notes differ a lot, and the other two only a little. Then the 1st digit makes more of the difference at this word. With all 648 numbers together we can ask: how much of all the difference comes from the 1st digit, how much from the 2nd, and how much from the 3rd?

| Right before a word like | The digit that makes the most difference on the note | How much of the difference comes from it |
| --- | --- | --- |
| “four” | The 1st, in 427 the 4 | About 55% |
| “twenty” | The 2nd, in 427 the 2 | 61% |
| “seven” | The 3rd, in 427 the 7 | 68% |

If the three digits shared it evenly, each would have about a third. So the digit that is needed next stands out the most. The other two are still there, only fainter.

<details class="numbers"><summary>For the curious: is <code>keep</code> really near 0.98?</summary>

Not on average. In the same three models `keep` stood at about 0.74, averaged over all slots. So they rub out quite a lot at every token.

Isn’t everything gone after a few tokens, then? In a slot where `keep` always stood at 0.74, yes: after ten tokens 5% would be left. But an average hides the differences. Some slots can stay near 1 while others are wiped nearly clean. The model also sees its own copy, so it can write a digit in again before it has faded. (We measured only the average, so we can’t say how much each of these helps.)

</details>

### What is left on the note now?

We repeated the test with a new tiny reader, trained on the LSTM’s own notes. (Every model has its own secret code, so each needs its own translator.) The model reads 12 random digits, and the tiny reader has to name each one from what the model holds. A blind guess gets 10%. [](#fig-left-lstm) has both models.

<figure class="figure" id="fig-left-lstm" data-rnn="left">
<p class="chart-title">Digits we could read back from the note, in %</p>
<div class="strips" style="--n:12;--name:9.5rem">
<div class="head"><p>Digit</p><div class="cells"><i>1st</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>last</i></div></div>
<div><p>RNN</p><div class="cells" role="img" aria-label="RNN. 1st: 92%, 2: 59%, 3: 32%, 4: 23%, 5: 18%, 6: 16%, 7: 15%, 8: 14%, 9: 16%, 10: 27%, 11: 82%, last: 100%"><i style="--v:0.918">92</i><i style="--v:0.590">59</i><i style="--v:0.322">32</i><i style="--v:0.226">23</i><i style="--v:0.176">18</i><i style="--v:0.155">16</i><i style="--v:0.148">15</i><i style="--v:0.144">14</i><i style="--v:0.155">16</i><i style="--v:0.271">27</i><i style="--v:0.819">82</i><i style="--v:1.000">100</i></div></div>
<div><p>LSTM</p><div class="cells" role="img" aria-label="LSTM. 1st: 100%, 2: 93%, 3: 84%, 4: 70%, 5: 69%, 6: 66%, 7: 64%, 8: 62%, 9: 72%, 10: 89%, 11: 100%, last: 100%"><i style="--v:1.000">100</i><i style="--v:0.933">93</i><i style="--v:0.845">84</i><i style="--v:0.702">70</i><i style="--v:0.686">69</i><i style="--v:0.661">66</i><i style="--v:0.641">64</i><i style="--v:0.621">62</i><i style="--v:0.715">72</i><i style="--v:0.894">89</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>The same test as before, with one trained model of each kind. From the LSTM, the tiny reader got both lists that go on to the next token, the note and the shown copy. That is 248 numbers, and 220 from the RNN.</figcaption>
</figure>

Take the 5th digit. The tiny reader gets it right 18% of the time from the RNN’s note, and 69% from the LSTM’s. The LSTM is weakest in the middle too. But even its lowest number, for the 8th digit, is 62%.

**And what the tiny reader misses, is that gone?** Not always. It may only be too blurred for such a simple reader. So we asked the bigger reader too, the feed-forward network. Here is the 7th digit:

| Who reads the note | 7th digit right, from the RNN’s note | 7th digit right, from the LSTM’s note |
| --- | --- | --- |
| The tiny reader | 15% | 64% |
| The bigger reader | 18% | 87% |

From the RNN’s note, the bigger reader hardly does better. So the RNN has really lost the middle. From the LSTM’s note it gets the 7th digit 87% of the time, and every other digit at least as often. So the LSTM still has the middle, only blurred.

That was the note. How about the job itself, writing the number in words?

| Model | All test numbers | Numbers with 3 digits | Numbers with 8 digits |
| --- | --- | --- | --- |
| RNN | 10% right | 77% right | 0% right |
| LSTM | 59% right | 98% right | 53% right |

With eight digits the RNN gets next to nothing right, and the LSTM more than half. Both have about as many weights, and had the same short training of 3,000 rounds. The LSTM also gets 52,816 right, with “sixteen” at the end.

### Which gate matters most?

To find out, we took away one gate at a time and trained again from the start. A gate that is taken away always stands at 1, fully open. We trained each version three times and took the average. (This ran on another computer, so the normal LSTM has 58% here and not 59%.)

**Guess first.** Which of the three will the model miss most?

| Gate taken away | What the model can’t do any more | Numbers with every word right | What that tells us |
| --- | --- | --- | --- |
| None, a normal LSTM | Nothing is missing | 58% | This is the number to compare with |
| `show` | Cover a part of the note | 57% | The hand isn’t needed here |
| `add` | Choose how much to write in | 45% | Writing in everything at full strength does harm |
| `keep` | Rub anything out | 34% | The eraser matters most |

Take the last row. This LSTM can’t rub anything out, and it gets 34 of 100 numbers right, where the normal one gets 58.

**And the hand?** 57% against 58% is no real difference. The three runs of the normal LSTM alone got 57%, 57% and 61%. This fits what we saw inside the models: they hardly used the hand, so they don’t miss it.

**Why is the eraser so important, when we wanted a model that remembers?** Without it nothing on the note ever fades, and still this LSTM is the worst of the four. We didn’t measure why, but the fridge gives a good idea. If you never rub anything out, last month’s milk soon stands between the things you need today. On our note, that would be the digits that are already written out. A good memory also lets go of what is done.

**Say it:** an LSTM keeps its note in pencil. At every word it rubs out a little, writes in a little, and leaves the rest alone.

<details class="qa"><summary>In one slot, <code>keep</code> is 1, <code>add</code> is 0 and <code>show</code> is 0. What happens to this slot at this token?</summary><p>Nothing. All of the old stays, and nothing new goes in. But the hand covers the slot, so the last step gets a 0 from it. At a later token <code>show</code> can open again, and what the slot holds is still there.</p></details>

## Reading from both ends

Somebody reads you a number, digit by digit, and so far you have heard “4”. Will it be “forty” or “four hundred”? You can’t know yet. It depends on how many digits are still to come.

An LSTM that has read only the 4 is stuck here too, however well it edits its note. (In the last section it didn’t have to answer so early. It read the whole number first.) So this time we don’t improve the note. We add a second reader, who starts at the other end.

Picture two people with the same row of digits in front of them. One reads it from the left, the other from the right, and they never talk to each other. Each of them keeps a note, as before, about what they have read so far. So for every digit there are two notes, one from each side.

We gave two small models a puzzle. For each digit, they have to say whether it is read as hundreds, as tens or as ones. In 427 the 4 is hundreds, the 2 is tens and the 7 is ones. (In 427,000 the 4 still counts as hundreds, because we say “four hundred twenty seven thousand”. In 4,270 it counts as ones, because we say “four thousand”.)

There is one rule: the answer for a digit has to come from the notes as they are at that digit. We want to see what a reader can know at that moment. Once the whole number has been read, anybody could go back and count.

One model has a single LSTM, which reads from the left. The other has two LSTMs, one for each end. This is how the second model settles the 4 in 427:

1. **The left reader** starts at the 4. Its note there says “first digit, nothing before it”. (These are our words. A real note is a list of numbers, as before.)
2. **The right reader** gets the same digits in the opposite order. It starts at the 7, goes on to the 2 and then comes to the 4. Its note there says “two digits come after it”.
3. **The last step** gets both notes, laid end to end as one long list of numbers. It turns them into a score for each answer, say 8.1 for hundreds, 2.0 for tens and 1.4 for ones (made up). The best score wins: hundreds.

[](#fig-both) shows these three steps.

<figure class="figure" id="fig-both" data-draw="rnn/both">
<figcaption>What each reader knows about the 4, in our words, and the last step that decides.</figcaption>
</figure>

**So who decides?** Neither reader. Each of them knows only its own note. The last step is the only one that gets both, so it gives the answer.

The other two digits go the same way:

| The digit | What the left reader’s note says there | What the right reader’s note says there | What the last step answers |
| --- | --- | --- | --- |
| 4 | It is the first digit | Two digits come after it | Hundreds |
| 2 | It is the second digit | One digit comes after it | Tens |
| 7 | It is the third digit | Nothing comes after it | Ones |

Two LSTMs that read the same text from opposite ends, and a last step that uses both notes: this is a **bidirectional LSTM**, or **BiLSTM**. “Bi” means two, so the name says “in two directions”.

In this puzzle the right reader’s note would be enough by itself, because all that counts is how many digits come after. The left reader’s note adds nothing. But nobody tells the model that. It has to find out in training which note helps with what. Further down comes a job where both notes help.

### How they become a team

If the two never talk, how do they learn to work together? By the same training as always: guess, compare, blame, nudge.

1. **Guess.** At first all the weights are random, and both notes say nothing useful. For the 4 the last step says “ones”.
2. **Compare.** The right answer is “hundreds”.
3. **Blame.** The weights of the last step get their share. But the last step made its scores from the two notes, and the weights of the two readers made those notes. So the blame goes on, through each note, to the weights of the reader that made it.
4. **Nudge.** The weights change a little in all three places: in the last step, in the left reader and in the right reader.

After many rounds, the right reader’s note keeps count of the digits. Nobody asked for that. But with such a note the last step makes fewer mistakes, so training pushes the reader there. The two never see each other’s notes, but they learn from the same mistakes. That makes them a team.

### How far one reader can get

We tested both models on 6,000 random numbers, 500 of each length from 1 to 12 digits. That makes 39,000 digits.

| Who answers | How many of the 39,000 digits are right | What that tells us |
| --- | --- | --- |
| Someone who guesses among the three answers | 33% | This is what knowing nothing gets |
| One reader, from the left | 38.5% | It is hardly better than a guess |
| Two readers, the BiLSTM | 100% | It made no mistake at all |

Is the single reader really that bad? No. From the left, nobody can do better than 38.5%. You can check that on paper, with short numbers.

Take one number of each length, up to three digits: 4, 42 and 427. Together they have 1 + 2 + 3 = 6 digits. You read each one from the left, and you never know how long it is. How many of the six digits can you get right?

| Which digit you have reached | What it could be | The most you can get right |
| --- | --- | --- |
| The 1st, in all three numbers | Ones in 4, tens in 42, hundreds in 427 | 1 of 3 |
| The 2nd, in two of the numbers | Ones in 42, tens in 427 | 1 of 2 |
| The 3rd, in one of the numbers | Ones in 427 | 1 of 1 |

Read the first row. All three numbers start with the same 4, so you have to give the same answer each time, and it fits only one of them. All rows together give 1 + 1 + 1 = 3 right out of 6, and no better note can change that.

Our test can be counted in the same way, only with lengths up to 12. Then at most 30 digits out of 78 can be right, which is 38.5%. Our single reader gets exactly that. So it has learned everything that can be known from the left.

**Why is that a little better than a guess?** Because our numbers stop at 12 digits, and so the end gives something away. A 12th digit can only be ones. An 11th digit is ones or tens, but never hundreds.

<details class="numbers"><summary>For the curious: how we get 30 out of 78</summary>

Take 12 numbers, one of each length. Together they have 1 + 2 + 3 + … + 12 = 78 digits.

All 12 numbers have a 1st digit. In a number with 1 digit it is ones, with 2 digits tens, with 3 digits hundreds, with 4 digits ones again, and so on. So each of the three answers fits 4 of the 12 numbers, and 4 is the most you can get right.

Only 11 numbers have a 2nd digit. The three answers fit 4, 4 and 3 of them, so the most is again 4. For every place the sum is the same: take the numbers that have such a digit, divide by three, and round up. (A third of 11 is 3.7, so 4.)

| Which digit you have reached | How many numbers have such a digit | The most you can get right |
| --- | --- | --- |
| 1st, 2nd, 3rd | 12 + 11 + 10 = 33 | 4 + 4 + 4 = 12 |
| 4th, 5th, 6th | 9 + 8 + 7 = 24 | 3 + 3 + 3 = 9 |
| 7th, 8th, 9th | 6 + 5 + 4 = 15 | 2 + 2 + 2 = 6 |
| 10th, 11th, 12th | 3 + 2 + 1 = 6 | 1 + 1 + 1 = 3 |
| All places together | 33 + 24 + 15 + 6 = 78 | 12 + 9 + 6 + 3 = 30 |

Someone who only guesses gets a third of the 78, which is 26. The 4 more come from the rounding up.

</details>

**Why not give one reader a longer note?** A longer note has more room for what was read. But what is missing here is still to come, and no note can hold that. More weights wouldn’t help either. (Our pair has about twice as many as the single reader, but that isn’t why it wins. From the left, a model of any size stops at 38.5%.)

### Two readers and a writer

Now back to our real job, writing a number in words. All the digits are there before the first word is written, so even a single reader can go through the whole number first. Does a second reader still help? We built it like this:

1. The left reader reads 4, 2, 7. We take only its final note, made after the 7.
2. The right reader reads 7, 2, 4. We take only its final note, made after the 4.
3. The two final notes are laid end to end. They become the starting note of a third LSTM, the **writer**. (Until now, every note started blank.)
4. The writer reads `en` and writes “four”. Then it goes on word by word, from left to right, like the LSTM in the last section.

This model gets 70% of the test numbers right. That is more than the LSTM in the last section, which did both the reading and the writing and got 59%. But is it the second reader that helps? To find out, we built the same kind of model with only one reader, at about the same size. It gets 57%. (We trained both models three times. With one reader we got 55%, 58% and 59%, with two readers 70% every time.)

**Would one long note do as well here?** For the puzzle it couldn’t. For writing we can check. The single reader’s note has 90 slots. The two readers have 48 each, 96 together. So the one long note has nearly as much room as the two short ones, and still it loses. What helps is the second end to start from. (The LSTM in the last section had 124 slots. Here two or three LSTMs share the 150,000 weights, so each note is shorter.)

### What each reader still knows

How does the second end help? We ask the tiny reader again, the translator that learns to read a note. The numbers have 12 random digits, as before, and a blind guess gets about 10%. We do the test four times, each time with a different note. That gives the four rows of the chart.

**Guess first.** The right reader starts at the last digit and ends at the 1st. Which digit will it know best when it is done?

[](#fig-left-both) has the answer. Begin with the two lower rows, where each reader is tested alone.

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

- **Its left reader alone** went from the 1st digit to the last. It knows the last one best (100%), and the 1st a little less well (83%).
- **Its right reader alone** went the other way. It knows the 1st digit best (100%), and the last only 58% of the time.
- **BiLSTM, both readers** is the two notes together, as the writer gets them. It is clear at both ends: the 1st digit is fresh on the right reader’s note, and the last digit on the left reader’s.

**Why does the left reader have 100 at the last digit, and the right one only 58?** It is the same digit, but they read it at different moments. The left reader meets it at the very end. The right reader meets it first, and then eleven more digits go onto the same note. Each time a little of the old can get lost.

**Then why has the right reader only 39 at the 11th digit, which it met later than the last?** We don’t know. At the last digit our three runs are far apart (60%, 77% and 37%), so take the 58 as a rough number.

Now the middle. Take the 8th digit. After it, the left reader has read four more digits, and the right reader seven more. So it is fresh on neither note: 49% for the left reader, 40% for the right one. With both notes together it is 63%, so each has kept something that the other has lost. But the middle is still blurred.

Last, the top row. That is the model with one reader and a long note. It is clear at both ends too. So what does the second reader bring? The single reader has to hold on to the 1st digit while eleven more go onto the same note. In the BiLSTM the right reader reads that digit last. So the left reader can let it fade a little, and it does, to 83%. That may leave more room for the digits in the middle. (This is our guess. We didn’t test it.)

At the 8th digit the top row has 58%, and the BiLSTM below it has 63%. At the 9th it is 69% against 76%. In all the other places the two are closer. Those are small steps. So how can 57% of the test numbers turn into 70%?

Because one wrong digit spoils the whole number. Say a model gets each digit right 95 times in 100, and its mistakes fall at random. (We made that up.) Then it gets all twelve digits of a number right only 54 times in 100. (It is the sum from the photocopies: 0.95 × 0.95 and so on, with twelve of them, gives 0.54.) With 97 times in 100 for each digit, it is 69 times in 100. So two points more for each digit give fifteen points more for the whole number.

**Only 63% at the 8th digit, and still 70% of whole numbers right?** Yes. The chart has only the longest numbers, with 12 digits, and the test has all lengths. Also, the writer is a whole LSTM. It can make out digits that are too blurred for the tiny reader.

### When the text is already there

**Where are two readers useful?** Wherever the whole text is there before you need the answer. Say you want to mark all the names in a letter, and you come to the word “May”. Is it a name or a month? In “May is my sister” the hint comes after the word. In “It often rains in May” the hint comes before it. With a reader from each side, you have both. It is the same with a sentence that you want to translate, or with a recording that is finished and has to be turned into text.

**Can a chat model be built like this?** No, because nobody can read what isn’t written yet. Say the tape is `4 2 7 en four hundred`, and the model has to find the next word. A right reader would have to start at the last word of the answer, and that word doesn’t exist yet. What works is what we did above: two readers for a text that is already there, and a writer that goes from left to right. Your question is such a text, so a chat model could read it from both ends. But nearly every chat model goes only from left to right. The same model reads your question and writes the answer, and it never looks ahead. By the time it starts to answer, it has read your whole question anyway. And when you send the next message, it goes onto the end of the tape. A right reader would have to start over.

**Say it:** a BiLSTM is two readers who start at opposite ends, and a last step that looks at both notes and decides. It needs the whole text to be there already.

<details class="qa"><summary>In our puzzle, a BiLSTM reads 823,502 and comes to the 3. What does each reader’s note say there, and what is the answer?</summary><p>The left reader’s note says “third digit”. That isn’t enough: the 3 is ones in 823, tens in 8,235 and hundreds in 82,350. The right reader’s note says “three digits come after it”. Count from the right: the 2 is ones, the 0 is tens, the 5 is hundreds, and then it begins again. So the 3 is ones: “eight hundred twenty three thousand”.</p></details>

<h2 class="bare">First stop</h2>

You have met four ways to carry the past: a window, a note that is copied out again and again, a note in pencil, and two notes from both ends. You can stop here today. Try these three out loud before you open them.

<details class="qa"><summary>Why does an RNN lose the middle of a long number first?</summary><p>It writes out its whole note again at every token, and each time a little gets lost. The last digits have been through that only once or twice. The first digit is the oldest, but it is needed for the very first word, so the model has learned to hold on to it. The middle has neither of these to help it.</p></details>
<details class="qa"><summary>In an LSTM, what is the difference between rubbing a digit out and hiding it?</summary><p>A digit that is rubbed out (<code>keep</code> at 0) is gone for good. A digit that is hidden (<code>show</code> at 0) is still on the note, and the model can use it at a later word.</p></details>
<details class="qa"><summary>A BiLSTM has two readers. Which of them decides?</summary><p>Neither. They never see each other’s notes. Both notes go into one last step, and that gives the answer. Training has taught it what to take from which note, and the blame for a wrong answer goes back into both readers.</p></details>

<h2 class="bare part">Part 2: A card for every word</h2>

Part 1 ended with a note that gets better and better, but long numbers still go wrong. Now we stop choosing what to keep.

## Attention keeps every note

Go back to the game at the start: Maya 7, Sam 3, Ida 5, Leo 8, Nina 2, Omar 6. Which number did Leo have? The question came last, so you had to hold on to everything. There are two ways to do it.

**With one note.** You have one small note, and you change it at every name. Soon you have rubbed out a lot and written over the rest. Leo’s number was a 2, or maybe a 7? This is the LSTM’s trouble. It edits its one note while it reads, before anyone has asked.

**With cards.** You take a new card for every name, write on it once, and lay it on the table. Nothing gets rubbed out. When someone asks about Leo, you look for the card that says “Leo” and read the number on it: 8.

[](#fig-cards) shows both, with four of the names.

<figure class="figure" id="fig-cards" data-draw="rnn2/cards">
<figcaption>The same list, kept in two ways. The note has been edited so often that it is a blur. Each card was written once and never changed.</figcaption>
</figure>

A card has two things on it. The **label** is there to find it by, here the name. The **contents** are what we want from it, here the number.

**Why two things?** Because what you search with is not what you want to find. You have the name and want the number. If the card said only “8”, you could find it only by asking for an 8, and then you would know the answer already.

### The game as a test

Does one note really fail at this? We trained small LSTMs on such lists, with 32 invented names and up to 24 of them on one list. Some got the question first, the others got it last. [](#fig-book) shows how often they gave the right number. In the last row, “+ attention” means that the LSTM also makes cards.

<figure class="figure" id="fig-book" data-rnn="book">
<p class="chart-title">Right answers, in %, by how many names are on the list</p>
<div class="strips" style="--n:7;--name:11rem">
<div class="head"><p>Names on the list</p><div class="cells"><i>1</i><i>2</i><i>4</i><i>8</i><i>12</i><i>16</i><i>24</i></div></div>
<div><p>LSTM, question first</p><div class="cells" role="img" aria-label="LSTM, question first. 1: 100%, 2: 100%, 4: 100%, 8: 100%, 12: 100%, 16: 100%, 24: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
<div><p>LSTM, question last</p><div class="cells" role="img" aria-label="LSTM, question last. 1: 100%, 2: 56%, 4: 39%, 8: 30%, 12: 25%, 16: 24%, 24: 21%"><i style="--v:1.000">100</i><i style="--v:0.559">56</i><i style="--v:0.388">39</i><i style="--v:0.298">30</i><i style="--v:0.255">25</i><i style="--v:0.237">24</i><i style="--v:0.205">21</i></div></div>
<div><p>LSTM + attention, question last</p><div class="cells" role="img" aria-label="LSTM + attention, question last. 1: 100%, 2: 100%, 4: 100%, 8: 100%, 12: 100%, 16: 100%, 24: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>In the first two rows only the place of the question changes. The model in the last row also makes cards, with no more weights. A blind guess gets 10%. The average of three runs.</figcaption>
</figure>

Take the last column, with 24 names on the list. With the question last, the LSTM gets 21% there. Is that any good? Compare it with two people who don’t know the answer, in the first two rows here:

| Who answers, with 24 names on the list | How often that is right | What that tells us |
| --- | --- | --- |
| Someone who guesses any digit | 10% | There are ten digits, so this is what you get for knowing nothing |
| Someone who always says the digit that comes up most often on the list | 21% | You can get this far without knowing who has which number |
| LSTM, question first | 100% | It waits for the one name and lets the others go by |
| LSTM, question last | 21% | It does no better than someone who ignores the names |
| LSTM with cards, question last | 100% | It finds the right card every time |

Why 21% in the second row? With 24 names and ten digits, each digit comes up 2.4 times on average. But chance doesn’t share them out evenly, and the most common one comes up about five times. Say that one, whoever is asked about, and you are right for 5 names of 24, which is 21%.

**Only 56% with two names? Can’t a note hold two names?** It can, but this LSTM hasn’t learned how. Someone who knows both numbers, but not whose they are, has to toss a coin. That gives 55%, a little over half, because sometimes the two numbers are the same. So this LSTM seems to know the numbers, but not who has which.

It had to learn short and long lists at once, in a short training. We trained another one four times as long, on lists of up to four names, again with the question last. It is always right with two names, and 96% of the time with four. So a few names do fit on a note. A long list doesn’t.

Real text is mostly like the row with the question last. You find out which word matters only when you need it.

### How a model makes its cards

The LSTM still carries its note and edits it at every token. Now it also makes a card each time. Say it gets to “Leo 8”:

1. It reads “Leo” and works the name into its note.
2. It reads the 8 and works that in too. Now both are fresh on the note.
3. From this note it makes a card. The label says “Leo”, and the contents say “8”.
4. The card is kept and never changes. The LSTM reads on, and edits its note again.
5. At the end comes the question. The model goes through all the labels, finds “Leo” and takes the 8.

By then the note may be a blur. The card isn’t, because it was made while the 8 was fresh. (Every token gets a card, so the word “Leo” has one of its own too. It was made before the 8 came, so it can’t help here. Training finds labels that lead the request to the card of the 8 instead. The drawing leaves such cards out.)

**Is a card the same as the note, or the same as an embedding?** No. All three are made of numbers, but each stands for something else:

| | What it stands for | How many there are | When it changes |
| --- | --- | --- | --- |
| **Embedding** | One token, wherever it stands: “this is a 7” | One for each of the 112 tokens that the model knows | Only while the model is trained |
| **Note** | Everything read so far: “4, 2, 7, in English” | One | At every token |
| **Card** | One place on the tape: “the third digit, it was a 7” | One for each token on the tape | Never, once it is made |

Take the number 727. Its two sevens have the same embedding. But they have two cards, because one is the first digit and the other is the third.

### One lookup, step by step

Now 427. The tape says `4 2 7 en four hundred twenty`, so there are seven cards. Which word comes next? We made up tidy numbers for this, and we use only the cards of the three digits. The other four are handled in the same way.

1. **The request.** The LSTM has read “twenty”, and its note says that two digits are done. From this note it makes a **request**: “third digit, please”. In numbers that is [1, 3, 7]. It wants the first digit a little (1), the second a little more (3), and the third most of all (7). It isn’t quite sure, which is why the first two get something as well. (That the wish is a 7, like the digit, is chance.)
2. **The labels.** Each card has a label of three numbers. The 4 has [1, 0, 0], which stands for “first digit”. The 2 has [0, 1, 0], “second”. The 7 has [0, 0, 1], “third”.
3. **The scores.** The model compares the request with each label. It multiplies them number by number and adds up. For the 7 that is 1 × 0 + 3 × 0 + 7 × 1 = 7. The 2 gets 3 and the 4 gets 1. The better a label fits, the higher its score.
4. **The shares.** The model turns the scores into percentages. The 4 gets 0.2%, the 2 gets 1.8% and the 7 gets 98.0%. Such a percentage is a **share**. It says how much to take from that card.
5. **The mix.** The model takes that share of each card’s contents and adds it all up. So the **mix** is nearly all “7”, with a trace of the 2 and the 4.
6. **The word.** The mix is added, number by number, to the copy of the note that goes to the last step. Both are needed. The mix says “it was a 7”. The note says that we are writing in English, and that the tens are done. So the last step gives “seven” the highest score, and not “sieben” or “seventy”. (Doesn’t adding muddle the two lists? No. The last step multiplies each number by a weight and adds up. So a word’s score is its score from the note plus its score from the mix.)
7. **What happens next.** “Seven” goes onto the tape. The LSTM reads it, edits its own note, which the mix didn’t touch, and makes the eighth card. Then the next lookup starts.

[](#fig-look) has one card in each row. Read the bottom one: the label “third” gets a score of 7 and a share of 98%.

<figure class="figure" id="fig-look" data-draw="rnn/look">
<figcaption>One lookup, with made-up labels and rounded shares. The copy of the note, which the last step needs too, is left out. Real labels are longer lists of numbers. Training finds them, and nobody writes them by hand.</figcaption>
</figure>

This is **attention**: keep a card for every word, and let a request decide how much to take from each. In 2014 Dzmitry Bahdanau, then an intern, had a translation model that squeezed every sentence into one note. So he [let it look back](https://x.com/karpathy/status/1864023344435380613) at the words of the sentence.

**How does the model know that it needs the third digit?** Its note has followed the whole tape, so it can say that two digits are done. It doesn’t have to hold every digit any more. It has to know what to ask for.

### Multiplying shows how well a label fits

Why does step 3 tell us which label fits? Take the three places one at a time. In each, the request says how much it wants that digit, and the label says whether the card has it:

| Card | First place: request × label | Second place: request × label | Third place: request × label | Score: the three added up |
| --- | --- | --- | --- | --- |
| The 7, a good match | 1 × 0 = 0 | 3 × 0 = 0 | 7 × 1 = 7 | 7 |
| The 2, a weak match | 1 × 0 = 0 | 3 × 1 = 3 | 7 × 0 = 0 | 3 |
| The 4, a bad match | 1 × 1 = 1 | 3 × 0 = 0 | 7 × 0 = 0 | 1 |

The strongest wish is for the third digit. On the card of the 7 it meets a 1, so all of it gets into the score. On the card of the 4 it meets a 0, and anything times 0 is 0. The 4 does have a 1 on its label, but in a place that the request hardly cares about.

So a place counts for a lot only if the request wants it **and** the card has it. Adding up collects all the places where the two agree.

**The scores are 1, 3 and 7, the same as the request. Why multiply at all?** They are the same only because our labels are so tidy, with a single 1 in each. Real labels have all sorts of numbers, so every place adds something to the score. Some of the numbers are below zero. With −1 in the third place we would get 7 × −1 = −7, and the score would go down. So a score can be below zero too.

### From scores to shares

Step 4 turned 1, 3 and 7 into 0.2%, 1.8% and 98.0%. How?

**Why not divide each score by the total?** Let’s try. The total is 1 + 3 + 7 = 11, so the shares would be 9%, 27% and 64%. The 7 wins, but more than a third of the mix would come from the wrong cards. That is still a blur. And it breaks down when a score is below zero. With −1, 3 and 7 the total is 9, and the first share would be −11%. Nobody can take −11% of a card.

So something has to happen before we divide. Every score must become a number above zero, and the best one must stand out more. For this the model uses a fixed number called *e*, about 2.718. Like π, it turns up all over mathematics. The model multiplies as many copies of it as the score says:

| Card | Score | That many copies of *e*, multiplied | Share: this number divided by the total |
| --- | --- | --- | --- |
| The 4 | 1 | 2.7 | 0.2% |
| The 2 | 3 | 2.718 × 2.718 × 2.718 = 20.1 | 1.8% |
| The 7 | 7 | 1,096.6 (seven copies) | 98.0% |
| All three | | 1,119.4, the total | 100% |

Read the row of the 2. Its score is 3, and three copies of *e*, multiplied, are 20.1. Out of 1,119.4, that is 1.8%. (Scores needn’t be whole numbers. A score of 2.5 gives 12.2, between the 7.4 of two copies and the 20.1 of three.)

Now the best card stands out. Every extra point makes the number 2.718 times as big. From a score of 3 to a score of 7 that happens four times. So the card of the 7 counts about 55 times as much as the card of the 2.

And nothing ends up below zero. Every point less divides the number by 2.718. A score of 1 gives 2.718, so a score of 0 gives 1, and a score of −1 gives 1 ÷ 2.718 = 0.37. That is small, but above zero.

Turning scores into shares like this is called **softmax**. The shares always add up to 100%, because they are all parts of one total. So if one card gets more, the others get less.

**Why *e*, and not 2 or 10?** Any number above 1 would work. With 2, the shares would be 1%, 6% and 93%. People take *e* because it makes the blame easier to work out in training.

**Guess first.** What does the model get if all three labels fit equally well? In [](#fig-shares) you can set the scores yourself. Three things to try. Put the scores back to 1, 3 and 7 after each one:

- Give all three cards the same score. Each gets a third, and if the contents are the digits 4, 2 and 7, the mix is 4.33. That is their plain average. It has a bit of everything in it, and helps nobody.
- Take 1 off every score, so that they are 0, 2 and 6. The shares don’t move. The three numbers made with *e* have become 2.718 times smaller, and so has their total. It doesn’t matter how high the scores are, only how far apart.
- Raise the score of the 2 to 7 as well. Now the 2 and the 7 get about half each. The mix is 4.5, and the model can’t tell which of the two is right.

<figure class="figure" id="fig-shares" data-demo="shares">
<p class="chart-title">How much of each card goes into the mix</p>
<ul class="cards">
<li><b class="digit">4</b> <p class="score"><span>score</span> <b>1</b></p> <p class="counts"><span>counts as</span> <b>2.7</b></p> <p class="share"><span>share</span> <b>0.2%</b> <span class="track"><i style="width:0.24%"></i></span></p></li>
<li><b class="digit">2</b> <p class="score"><span>score</span> <b>3</b></p> <p class="counts"><span>counts as</span> <b>20.1</b></p> <p class="share"><span>share</span> <b>1.8%</b> <span class="track"><i style="width:1.79%"></i></span></p></li>
<li><b class="digit">7</b> <p class="score"><span>score</span> <b>7</b></p> <p class="counts"><span>counts as</span> <b>1,096.6</b></p> <p class="share"><span>share</span> <b>98.0%</b> <span class="track"><i style="width:97.96%"></i></span></p></li>
</ul>
<p class="mix"><strong>The mix</strong> <span class="of"><b>0.2%</b> of 4</span> + <span class="of"><b>1.8%</b> of 2</span> + <span class="of"><b>98.0%</b> of 7</span> = <span class="all"><b>6.90</b></span></p>
<figcaption>The three cards of 427. You set the scores, and the shares and the mix are worked out from them. At the start they are the 1, 3 and 7 of our lookup.</figcaption>
</figure>

### The mix is a list, not a digit

If the contents were the digits themselves, the mix of our lookup would be 0.002 × 4 + 0.018 × 2 + 0.980 × 7 = 6.90.

**But 6.90 isn’t 7. Does the model round it?** No. The 6.90 is only a stand-in, so that we have something to add up. Real contents are a list of numbers that means “it was a 7”. Let’s make up short ones and mix them with the same shares:

| What | Its list |
| --- | --- |
| Contents of the 4 | [0.1, 0.6] |
| Contents of the 2 | [−0.5, 0.8] |
| Contents of the 7 | [0.9, −0.4] |
| The mix | [0.87, −0.38] |

The first number of the mix is 0.002 × 0.1 + 0.018 × −0.5 + 0.980 × 0.9 = 0.87. The second is made in the same way, from the second numbers.

So the mix is almost the list of the 7, and far from the other two. Training has taught the last step which word goes with such a list, so “seven” gets the best score. Nothing has to be rounded.

The usual name for such a mix is a **weighted average**: an average in which some things count more than others. The shares are usually called **attention weights**. They are not the weights that training finds. Those stay the same for every text, and the shares are worked out again at every lookup.

### Training writes the labels

Who decided that the card of the 7 says “third digit”? We did, to have something tidy to look at. In a real model nobody writes a label. It comes about like this:

1. The LSTM reads the 7. Its note now says that this is a 7, and that two digits came before it.
2. The model multiplies the numbers of the note by weights and adds up, as we did for one slot of the RNN’s note. That makes one number of the label. Other weights make the next one, and so on. In our model a label is 102 numbers long.
3. A second set of weights makes the contents from the same note. A third set makes the request.
4. At first all these weights are random. So the labels mean nothing, the biggest share lands anywhere, and the word is wrong.
5. Taking more from the card of the 7 would have helped. So the blame goes back to these weights, and they are nudged. Next time the request and the label of the 7 fit a little better.
6. This goes on for 3,000 rounds. In the end the requests find the cards they need.

So labels and requests learn together, until they fit. What the 102 numbers stand for is up to the model. If you printed them, they would tell you nothing. (To be exact, all three are made from the copy that the note shows.)

### The usual names, and the code

You will meet the request, the label and the contents under other names:

| Our word for it | Whose it is in this lookup | Its usual name |
| --- | --- | --- |
| Request | “twenty”, the word that asks | **query** |
| Label | 4, 2 and 7, the cards that are searched | **key** |
| Contents | 4, 2 and 7 again | **value** |

**Why does every token make all three?** Because every token first asks and is then searched. Right now “twenty” asks, so it needs a request. One word later “seven” asks, and “twenty” is one of the cards it searches. For that it needs a label and contents. Nobody knows in advance which card will be needed, so every token makes one.

Here are steps 3 to 5 of our lookup in code:

```python
def attend(query, key, value, may_look):
    score = query @ key.transpose(-2, -1)            # step 3, the scores
    score = score.masked_fill(~may_look, -math.inf)  # no looking ahead
    share = score.softmax(-1)                        # step 4, the shares
    return share @ value                             # step 5, the mix
```

1. **What goes in.** `query`, `key` and `value` are three tables with one row for each token: all requests, all labels, all contents. `may_look` says, with yes or no, which token may look at which card.
2. **The scores.** `@` multiplies and adds up, every request with every label at once. (`transpose` turns the table of labels on its side, because `@` needs it that way round.)
3. **No looking ahead.** Wherever a token may not look (`~` means “not”), its score is replaced by minus infinity. The reason comes right after this list.
4. **The shares and the mix.** `softmax` does what we did with *e*. (In code the shares add up to 1, which is 100%.) Then `@` again: each share times its contents, added up.

**What is “no looking ahead” for?** For training, when the whole tape is already filled in: `4 2 7 en four hundred twenty seven .` At “twenty” the model has to guess the next word, and that word stands right beside it. It could look at that card, copy it and learn nothing. So a token may look only at itself and at what came before it. The lower a score, the closer its share comes to 0, and minus infinity makes the share of every later card exactly 0%.

(Real models, ours too, also divide all scores by a fixed number. With long labels the scores lie far apart, and then one card would take nearly everything before the model has learned which one is right.)

### Where it really looks

Our made-up request found the 7 with 98%. [](#fig-looks) shows the real shares of a trained model, for 427 in three languages.

<figure class="figure" id="fig-looks" data-rnn="looks">
<p class="chart-title">Where the LSTM with attention looks before it writes each word of 427, in %</p>
<div class="looks">
<div><p class="chart-title">English</p><div class="grid" role="img" aria-label="English, shares for 4, 2, 7, en and its own words. four: 44, 4, 0, 52 and 0%; hundred: 2, 0, 0, 0 and 98%; twenty: 3, 55, 18, 2 and 22%; seven: 0, 12, 57, 1 and 30%"><b></b><span>4</span><span>2</span><span>7</span><span>en</span><span>own words</span><b>four</b><i style="--v:0.44">44</i><i style="--v:0.04">4</i><i style="--v:0.00">0</i><i style="--v:0.52">52</i><i style="--v:0.00">0</i><b>hundred</b><i style="--v:0.02">2</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.98">98</i><b>twenty</b><i style="--v:0.03">3</i><i style="--v:0.55">55</i><i style="--v:0.18">18</i><i style="--v:0.02">2</i><i style="--v:0.22">22</i><b>seven</b><i style="--v:0.00">0</i><i style="--v:0.12">12</i><i style="--v:0.57">57</i><i style="--v:0.01">1</i><i style="--v:0.30">30</i></div></div>
<div><p class="chart-title">German</p><div class="grid" role="img" aria-label="German, shares for 4, 2, 7, de and its own words. vier: 85, 15, 0, 0 and 0%; hundert: 0, 0, 0, 0 and 100%; sieben: 0, 14, 79, 0 and 7%; und: 0, 0, 0, 0 and 100%; zwanzig: 6, 36, 24, 0 and 33%"><b></b><span>4</span><span>2</span><span>7</span><span>de</span><span>own words</span><b>vier</b><i style="--v:0.85">85</i><i style="--v:0.15">15</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><b>hundert</b><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:1.00">100</i><b>sieben</b><i style="--v:0.00">0</i><i style="--v:0.14">14</i><i style="--v:0.79">79</i><i style="--v:0.00">0</i><i style="--v:0.07">7</i><b>und</b><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:0.00">0</i><i style="--v:1.00">100</i><b>zwanzig</b><i style="--v:0.06">6</i><i style="--v:0.36">36</i><i style="--v:0.24">24</i><i style="--v:0.00">0</i><i style="--v:0.33">33</i></div></div>
<div><p class="chart-title">French</p><div class="grid" role="img" aria-label="French, shares for 4, 2, 7, fr and its own words. quatre: 80, 1, 0, 20 and 0%; cent: 21, 1, 0, 7 and 72%; vingt: 3, 59, 10, 2 and 26%; sept: 0, 10, 48, 0 and 42%"><b></b><span>4</span><span>2</span><span>7</span><span>fr</span><span>own words</span><b>quatre</b><i style="--v:0.80">80</i><i style="--v:0.01">1</i><i style="--v:0.00">0</i><i style="--v:0.20">20</i><i style="--v:0.00">0</i><b>cent</b><i style="--v:0.21">21</i><i style="--v:0.01">1</i><i style="--v:0.00">0</i><i style="--v:0.07">7</i><i style="--v:0.72">72</i><b>vingt</b><i style="--v:0.03">3</i><i style="--v:0.59">59</i><i style="--v:0.10">10</i><i style="--v:0.02">2</i><i style="--v:0.26">26</i><b>sept</b><i style="--v:0.00">0</i><i style="--v:0.10">10</i><i style="--v:0.48">48</i><i style="--v:0.00">0</i><i style="--v:0.42">42</i></div></div>
</div>
<figcaption>One row for each word it writes. “Own words” are the words it has already written. Rows add up to 100, apart from rounding.</figcaption>
</figure>

Here is the English part, row by row:

| The word it is about to write | Where it looks most | What that tells us |
| --- | --- | --- |
| four | 52% at `en`, 44% at the 4 | It has found the first digit. Why more than half goes to `en`, we can’t say |
| hundred | 98% at “four”, the word it has just written | It needs no new digit |
| twenty | 55% at the 2 | It has found the second digit |
| seven | 57% at the 7 | It has found the third digit. This is our lookup |

**Who is looking in these rows?** Always the last token on the tape. To find “four” that is `en`, and to find “hundred” it is “four”. So in the first two rows the largest share goes to the card of the token that looks. That card was made a moment ago from the same note, so it brings nothing new.

For “hundred” that is enough. It doesn’t matter which digits there are, only how many, and the LSTM’s own note has seen them all.

**Why does the 7 get only 57%, and not 98%?** Real labels are less tidy than ours, so other cards fit a little too. Here 12% goes to the 2, and 30% to the model’s own words. But the 7 gets the most by far, and the word comes out right.

German says the 7 before the 20. So for “sieben” the model looks at the 7 (79%), and for “zwanzig” it goes back to the 2 (36%, more than it gives to anything else). Nobody told it about German word order.

### A short cut for the blame

Cards also repair something in training. Remember the **vanishing gradient**: when a word is wrong, the blame travels back from note to note, and gets fainter each time. The LSTM slows that down, but doesn’t stop it. In our example with `keep` at 0.98, 55% was left after 30 tokens, and after 300 only 0.2%. So the model hardly learns that it needed something from far back.

With cards there is a second way back:

1. The model writes a wrong word where “seven” should be.
2. That word was made with the help of the mix. So blame goes to the mix.
3. The mix was made from the cards. So the blame goes straight on to the cards, and each card gets a part as big as its share. In our made-up lookup, 98% goes to the card of the 7.
4. That card was made from the note at the moment when the 7 was read. So that is where the blame arrives.

From the mix to the card is one jump, whether the 7 was read 4 tokens ago or 400. No line of people has to pass the message on. The old way from note to note is still there, but now there is a better one.

### What cards bring, and what they cost

**Guess first.** Which of the three languages gains the most from cards?

| Which test numbers | LSTM: how many are completely right | LSTM with attention: how many are completely right | What that tells us |
| --- | --- | --- | --- |
| All of them | 59% | 98% | Of 41 wrong answers in 100, only 2 are left |
| Only those in German | 32% | 97% | German gains the most. Its words jump back and forth between the digits |
| Only those with 12 digits | 17% | 96% | A long number is hardly harder than a short one any more |

English went from 77% to 99%, and French from 67% to 98%.

Both models have about 150,000 weights and had the same short training. The cards need weights too. To make room, the model with attention has a smaller note: 102 numbers, where the plain LSTM has 124.

And what does it cost? A note stays the same size, however long the text gets. But every word adds a card, so the longer the text, the more memory it takes. There is also more to do, because each request is compared with every label. Part 3 is about these costs.

**Say it:** with one note, you must choose what to remember before you know the question. Attention keeps a card for every word and picks the right ones when the question comes. The cost is memory.

<details class="qa"><summary>An LSTM with attention has read 24 names, and its note is a blur. Why can it still tell you Leo’s number?</summary><p>Because Leo’s card was made when his number was fresh, and nobody has changed it since. The note doesn’t need to hold the number any more. It only has to make the request “Leo”. That label fits best, so nearly everything in the mix comes from that one card.</p></details>

## The transformer drops the note-taker

Every word can now look at the cards of all the words before it. So what is the LSTM, our note-taker, still for?

It makes the cards. It reads the text word by word, carries its note along, and after every token it makes a card from that note. But it also makes everyone wait.

### Why everyone has to wait

Say a model learns from a text of only five words. With a note-taker it takes five turns, as [](#fig-turns) shows:

1. **Turn 1.** The LSTM reads word 1. It writes its first note, and makes card 1 from it.
2. **Turn 2.** It reads word 2. To write the new note it needs the note from turn 1, so it couldn’t start any earlier. Then it makes card 2.
3. **Turn 3.** Word 3 needs the note from turn 2. And so it goes on, up to word 5.

A text of 1,000 words takes 1,000 turns. The chips that models run on can do thousands of sums at the same time, but that is no help here, because every turn needs the result of the one before.

<figure class="figure" id="fig-turns" data-draw="rnn2/turns">
<figcaption>Learning from a text of five words. With a note-taker each word waits for the one before it. In a transformer all five are worked on in the same turn.</figcaption>
</figure>

Now take the note away, and let every word make its card from its own embedding. Then no word has to wait for another. All five cards are made at the same moment, and then all five words look back at the same moment. Together that is one turn, and with 1,000 words it would still be one.

**But doesn’t a model write one word at a time anyway?** Yes, and that stays so. It can’t work on word 10 before it has chosen word 9. But when a model learns, the right words are already there, all 1,000 of them. So it can guess the next word at every place at once. (Nobody can cheat, because a word may look only at its own card and those to its left.)

| The model | How it learns from a text of 1,000 words | How it writes a text of 1,000 words |
| --- | --- | --- |
| With the note-taker | One word after another, in 1,000 turns | One word at a time |
| Without the note-taker | All 1,000 words at once | One word at a time |

So writing stays the same, and the gain is in learning: in the same time, a model can learn from far more text. (Our own texts, with about 20 words, are too short to win any time.)

In 2017 a team at Google took the note-taker out and kept the attention, in a paper called [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Their model is the **transformer**.

**How does a word make its card from its embedding?** The embedding is the list of numbers that says “this is a 4”. Three sets of weights work on it. One makes the request, one the label, and one the contents. Every word uses the same three sets. And nothing in these sums comes from another word, so nobody has to wait.

But the note did more than make cards. Without it there are three gaps, and we fill them one at a time.

### First gap: the order

Write 4, 2 and 7 on three cards and shuffle them. Was the number 427 or 247? You can’t tell any more.

The model has the same trouble. In our lookup by hand, the label of the 7 said “third digit”. That came from the note, which had counted along. Now the card of a 7 says only “a 7”, wherever the 7 stands. So 427 and 247 have the same three cards.

**Can’t the model see in which order the cards lie?** No. It compares the request with every label, takes a share of each card’s contents, and adds up. In a sum the order makes no difference: 4 + 2 + 7 is 13, and 2 + 4 + 7 is 13 too. We tested it: after one look, a model gave exactly the same answer for 427 and 247.

The repair is to write the place on the card. Each place in the text gets a list of numbers as well. It is added to the list of the token before the first look. Here it is with tiny lists that we made up:

1. The list for “a 4” is [0, 4], for a 2 it is [0, 2], and for a 7 it is [0, 7]. “First place” is [1, 0], “second place” is [2, 0], and “third place” is [3, 0].
2. In 427 the 4 comes first. We add the two lists number by number: [0, 4] + [1, 0] = [1, 4].
3. In 247 the 4 comes second: [0, 4] + [2, 0] = [2, 4].

| The number | The digit in first place | The digit in second place | The digit in third place |
| --- | --- | --- | --- |
| 427 | 4 becomes [1, 4] | 2 becomes [2, 2] | 7 becomes [3, 7] |
| 247 | 2 becomes [1, 2] | 4 becomes [2, 4] | 7 becomes [3, 7] |

Find the 4 in both rows. You can still see that it is a 4, and now also where it stands. The 7 comes third both times, so it gets the same list both times. But the two numbers no longer have the same cards.

The list for a place is called a **position embedding**. In our model it has 72 numbers, as many as the embedding of a token, and training finds them. They aren’t as tidy as ours, where one number says the place and the other the digit. But in 72 numbers there is room for both, and the model can still tell them apart.

(Every place has weights of its own now, as in the window, though only 72 of them. Our model has lists for 64 places. That is plenty for our short texts, but a text of 65 tokens wouldn’t fit. Many big models today work the place out by a fixed rule instead, such as RoPE. The rule has no weights, so a longer text needs no extra ones.)

**How much does it help?** We trained the same transformer without the lists for the places. It got 56% of the test numbers right. With them it gets 99.6%.

**How can it get any right without them?** It can look twice, as we will see. The cards don’t show their order, but one rule gives some of it away: a word may not look ahead. It sees only its own card and the cards to its left. In 427 the 2 sees the 4, and in 247 it doesn’t. So after the first look, the card of the 2 can say “a 4 came before me”. The second look can use that.

### Second gap: thinking

Mix water of 2 degrees with water of 10 degrees. You may take a lot of one and a little of the other. The result is always somewhere between 2 and 10 degrees. You never get 20.

A look has the same limit, because it only mixes what is on the cards. Say the tape is `4 2 7 en four hundred`, and the next word should be “twenty”. The last word, “hundred”, looks back. Let’s pretend that two cards help. The card of the 2 says 2. The card of “hundred” itself says 10 for “tens place”, because the tens come next.

| Share of the 2 | Share of the 10 | The mix |
| --- | --- | --- |
| 100% | 0% | 2 |
| 50% | 50% | 6 |
| 10% | 90% | 9.2 |
| 0% | 100% | 10 |

No shares give 20. In a real list the 2 and the 10 can also land in two different places, as [2, 10], so that neither blurs the other. (Two small looks side by side can do that, each with its own 100%. They come further down.) But there is still no 20 in it. The look has found what we need, and something still has to be worked out from it.

That is the job of the **small network**. After each look, every word goes through it. It does a few more sums, with weights of its own. This is how it could get from [2, 10] to 20. (We made up the weights.)

1. **Add up.** Multiply each of the two numbers by 9, add them, and take away 90. That is 9 × 2 + 9 × 10 − 90 = 18.
2. **Cut.** If the result is below 0, make it 0. Our 18 is not, so it stays 18.
3. **Add the digit.** 18 + 2 = 20, and that means “twenty”.

**Why not 2 × 10?** Because the network can multiply a number only by one of its weights, never by another number in the list. And these weights can’t be made for this one case. They are the same for every digit and every place. One word later the look finds the 7, and a 1 for “ones place”, and the same weights have to work there too:

| What the look has found | Step 1, add up | Step 2, cut | Step 3, add the digit |
| --- | --- | --- | --- |
| 2, and 10 for the tens place | 9 × 2 + 9 × 10 − 90 = 18 | 18 | 18 + 2 = 20, “twenty” |
| 7, and 1 for the ones place | 9 × 7 + 9 × 1 − 90 = −18 | 0 | 0 + 7 = 7, “seven” |

The cut is what makes this work. In the tens place the network adds something, and in the ones place it adds nothing. So the same weights can do different things in different cases. Try it with any digit from 0 to 9. It always works.

The real one is bigger. From the 72 numbers in a word’s list it works out 288 sums, cuts them, and makes 72 new numbers from them. (Its cut is softer: a number a little below 0 shrinks, but doesn’t vanish.) Nobody chooses the weights. Training finds them. The usual name is **feed-forward network**, or **MLP**, short for multilayer perceptron. You have met one already, as the middle part of the window.

**Does the small network see the other words?** No. Every word goes through it alone. So the look and the small network have different jobs:

| | The look (attention) | The small network |
| --- | --- | --- |
| What it gets | The word’s own list, and the cards of the words to its left | Only the word’s own list |
| What it does | It brings something from other words | It works out something new from what is there |
| In our example | It brings the 2 and the tens place to “hundred” | It turns them into “twenty” |

### Third gap: one round is not enough

One round of looking and thinking is a **layer** (others call it a block). One is often not enough, because a word may have to find out one thing before it can ask for the next. So we stack several layers. The lists that come out of the first go into the second. (Each layer is one more turn, but a longer text doesn’t need more layers.)

But what should a layer do with the things it finds? It could write them over the word’s list, or add them to it. Try both, with a list we made up. The word “hundred” comes in as [6, 100, 0, 0]. The 6 says “sixth place”, the 100 says “I am hundred”, and the two zeros are still free. The look finds the 2 and the 10 from before, so it brings [0, 0, 2, 10].

| What the layer does with it | The list afterwards | What the word still knows |
| --- | --- | --- |
| It writes over the old list | [0, 0, 2, 10] | Only the 2 and the 10 that it has just found |
| It adds to the old list | [6, 100, 2, 10] | The 2 and the 10, and also which word it is and where it stands |

So a transformer never writes over the list. It looks and adds what it found. Then it thinks and adds what it worked out. We have done that once already: the small network made 18, and we added it to the 2 that was there. So the list goes on as [6, 100, 20, 10].

All of this happens on a copy. The table of embeddings stays as training left it. Each word’s list starts out as its embedding plus its place, and the layers add to that. In the next text, every word starts from the table again.

**Does the list get longer each time?** No. We add number to number, as with the places. 72 numbers go in, and 72 numbers come out.

**Is there another reason to add?** Yes, learning. In an RNN, the blame for a mistake faded on its way back through the notes. Here it has to go back through the layers. But the old list goes past each look and each small network untouched, and what they find is only added to it. The blame can go back the same way, untouched too. So it still reaches the first layers. The usual name for this adding is **residual connection**.

### Four small looks side by side

To write “four”, the model needs two things, the digit 4 and the language. But one look has only 100% to share out. If it gives half to the 4 and half to `en`, it gets only half of each, and the two can blur each other.

So the look in each layer is really four small looks, called **heads**:

1. Each head has weights of its own. So from the same list of the word, each makes its own request, label and contents.
2. All four look at the same time, and each has its own 100% to share out.
3. Each head brings back only 18 numbers, a quarter of 72. Laid end to end that makes 4 × 18 = 72 again, and one more set of weights works them into one list.

Here are two of the four heads in the first layer of our trained model, when it writes “four”. At that moment `en` is the last token on the tape, so `en` is the one that looks. (It may look at its own card too.)

| Which head | Where most of its 100% goes | What it seems to ask for |
| --- | --- | --- |
| One | 89% to `en` | The language |
| Another | 95% to the 4 | The digit |

The other two look mostly at the 4 as well, with 73% and 80%.

**Who tells each head what to look for?** Nobody. The heads start with random weights, and training makes them different. All we can measure is the shares. “It asks for the language” is how we read them.

### Follow one word through both layers

Now all the parts together. Our transformer has two layers. The tape says `4 2 7 en four hundred twenty` again, and “seven” should come next.

**Who looks where?** All seven tokens go up through the layers at the same time. In each layer, first all seven make their requests and cards. Then each looks at its own card and the cards to its left:

| The token that looks | The cards it can see | The word it should guess |
| --- | --- | --- |
| `en` | 4, 2, 7, en | four |
| four | 4, 2, 7, en, four | hundred |
| hundred | 4, 2, 7, en, four, hundred | twenty |
| twenty | all seven | seven |

In training, every one of these guesses counts. When the model writes, only the last one does, because the other words are on the tape already. The 4, the 2 and the 7 look and think too. They have no word to guess, but what they find out will be on their cards in the second layer.

We follow the last token, “twenty”, as in [](#fig-block).

1. **The start.** Its list says only “I am twenty, in seventh place”. It can’t ask for the third digit yet, because it doesn’t know which digits are done. (With 27,000 the tape would say `2 7 0 0 0 en twenty`. There “twenty” is in seventh place too, and it needs the second digit.)
2. **The first layer looks.** 27% goes to the 2 and 25% to “hundred”, but only 6% to the 7. What it finds is added to its list.
3. **The first layer thinks.** The small network works on the list, and the result is added too. As we read it, the list now says more: the 4 and the 2 have their words already, so two digits are done.
4. **The second layer does the same again.** “Twenty” makes a new request from its new list. Now it can ask for the third digit, and 56% goes to the 7. Then add, think and add again.
5. **The last step.** It takes the finished list of “twenty” and gives every token that the model knows a score. “Seven” gets the highest.

<figure class="figure" id="fig-block" data-draw="rnn/layers">
<figcaption>The words beside each layer are our reading of what it finds out. The shares in the next figure are measured.</figcaption>
</figure>

**Where do the requests and cards of the second layer come from?** They are made in the same way as in the first, but from the new lists, and with other weights. So “twenty” can ask for more, because its list says more. The cards say more too, because every other word has looked and thought in the meantime. The second layer doesn’t look at the cards of the first. Each layer makes its own.

[](#fig-two-looks) has all the shares of “twenty”. The first look is spread out. The second has found the 7.

<figure class="figure" id="fig-two-looks" data-rnn="two-looks">
<p class="chart-title">Where “twenty” looks before the model writes “seven”, in %</p>
<div class="strips" style="--n:7;--name:7rem">
<div class="head"><p>It looks at</p><div class="cells"><i>4</i><i>2</i><i>7</i><i>en</i><i>four</i><i>hun&shy;dred</i><i>twenty</i></div></div>
<div><p>First layer</p><div class="cells" role="img" aria-label="First layer. 4: 9%, 2: 27%, 7: 6%, en: 19%, four: 7%, hundred: 25%, twenty: 8%"><i style="--v:0.090">9</i><i style="--v:0.270">27</i><i style="--v:0.060">6</i><i style="--v:0.190">19</i><i style="--v:0.070">7</i><i style="--v:0.250">25</i><i style="--v:0.080">8</i></div></div>
<div><p>Second layer</p><div class="cells" role="img" aria-label="Second layer. 4: 2%, 2: 26%, 7: 56%, en: 3%, four: 3%, hundred: 3%, twenty: 7%"><i style="--v:0.020">2</i><i style="--v:0.260">26</i><i style="--v:0.560">56</i><i style="--v:0.030">3</i><i style="--v:0.030">3</i><i style="--v:0.030">3</i><i style="--v:0.070">7</i></div></div>
</div>
<figcaption>Measured in one trained transformer, for the number 427. Each row is the average of four heads, rounded.</figcaption>
</figure>

**Why only 56%, when the 7 got 98% in our lookup by hand?** We made those numbers tidy on purpose. And each row here is the average of four heads. In the second layer, three of them give 59%, 75% and 78% to the 7. The fourth gives it only 12%.

A transformer with one layer reads 81% of the numbers completely right, and with two it reads 99.6%. (The second layer also brings more weights.)

**How does one layer get so far, if “twenty” can’t ask for the third digit yet?** Probably because it doesn’t have to choose. Its four heads can bring back different digits at the same time, and the small network after them can pick the one that is needed. That works better for short numbers than for long ones. With three digits, one layer gets 99% right, and with twelve only 67%.

### Is it the attention, or everything around it?

The LSTM gets 59% of the numbers right, the transformer 99.6%. That looks like a win for attention. But is it?

Think of a car. The **engine** is the part that remembers: the note of an LSTM, or attention. The **rest of the car** is everything else we have just built: the two layers, the small networks and the adding. From the LSTM to the transformer we changed both at once. If the new car with the new engine is faster, you can’t say which of the two did it.

So we swapped engines. That makes four cars. Each has about 150,000 weights and had the same short training.

1. **Old car, old engine.** This is the plain LSTM from Part 1. It has one layer and no small network.
2. **Old car, with attention.** This is the LSTM with attention from the last section. It still has one layer and no small network. (The LSTM stays in, because something has to make the cards.)
3. **New car, old engine.** We built this one for the test. It has two layers with small networks and adding, like the transformer. But in each layer, in the place of the look, an LSTM carries a note.
4. **New car, new engine.** This is the transformer.

**Guess first.** How good is car 3, the new car without any attention? The table says how many of the test numbers each car reads completely right.

| The engine | In the old car: one layer, no small network | In the new car: two layers, small networks, adding |
| --- | --- | --- |
| LSTM | Car 1: 59% | Car 3: 95% |
| Attention | Car 2: 98% (added to an LSTM) | Car 4: 99.6% (the transformer) |

Now take two cars at a time that differ in one thing only.

- Cars 1 and 3 have the same engine, the LSTM. Only the rest of the car is new, and that alone brings 59% up to 95%.
- Cars 1 and 2 are the same old car, one of them with attention added. That alone brings 59% up to 98%.
- Cars 3 and 4 are the same new car with different engines. That is the fair test of the engine: 95% with an LSTM, 99.6% with attention.

So it is both. Each change closes most of the gap between 59% and 99.6% by itself. And in the same car, attention is the better engine.

**Isn’t 95% nearly as good as 99.6%?** Count the mistakes. Car 3 gets 5 numbers in 100 wrong, and car 4 fewer than 1 in 100. With twelve digits, where there is the most to remember, the gap is much wider: 76% right against 99.5%.

**Say it:** if you want to know which of two engines is better, try both in the same car. Here the new car alone already helped a lot, and the new engine pulled ahead on the long numbers.

<details class="numbers"><summary>For the curious: longer training, sizes and seconds</summary>

The plain LSTM gets 97% if it trains four times as long (one run). So one note can hold our short numbers, if the model has time to learn how. A list of 24 names is too much for it even then: four times the training brings the LSTM in our names game from 21% right to 25%.

Our transformer has a list of 72 numbers for each token, and each of its 4 heads works with 18. GPT-3, which came before ChatGPT, was built in nearly the same way with [bigger numbers](https://arxiv.org/abs/2005.14165): 96 layers, 96 heads in each, and lists of 12,288.

For the same number of training rounds, the LSTM needed 10 seconds and the transformer 22. Our texts have only about 20 words, so there is little waiting to save.

We left out one small part. Before each look and each small network, the numbers in a list are brought to a common size, so that none of them gets too big. (That is called **layer normalization**.)

</details>

### The same number for all

[](#fig-five) gives one long number, 904,817,263,544, to the five models that write by themselves. (The BiLSTM is not one of them. It can only read, and needed another LSTM to write for it.)

**Guess first.** Which models get all twelve digits? And which part do the others lose, the start, the middle or the end?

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

Model by model:

| Model | How many of the 12 digits are right | What went wrong |
| --- | --- | --- |
| Window | 1 | When it starts to write, it sees only `5 4 4 en`. So its answer lacks the first nine digits. Of the last three it gets only the 5 |
| RNN | 6 | It keeps the start, “nine hundred four billion eight hundred”. Of the eight digits after that, it gets six wrong |
| LSTM | 9 | It loses the last three |
| LSTM + attention | 12 | Nothing. It can look back at the card of every digit |
| Transformer | 12 | Nothing. It can look back too |

**Why does the LSTM lose the last digits, when it read them last?** Right after reading, its note still holds them ([](#fig-left-lstm)). But here 13 words come before them, from “nine” to “thousand”, and the note is edited at every one. A card is never edited, so the models with attention don’t have this trouble.

One number could be luck. [](#fig-race) has the big test, with one column for each length. (Only 33 of the 9,000 numbers had two digits, so we left those out. None had only one digit.) Look at the column for 8 digits. The window and the RNN get none right, the LSTM 53%, the LSTM with attention 98%, and the transformer nearly all.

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

Now read a row from left to right. The RNN falls to 0 very soon, the LSTM more slowly. With more digits, one note has more to hold, and a single wrong word spoils the whole number. The two rows with attention hardly fall at all. (The LSTM’s dip at 5 digits comes from German, its weakest language.)

[](#fig-try) runs all five in your browser. A word in coral, an orange pink, is a wrong one. Three things to try:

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

<details class="qa"><summary>Somebody says: “The transformer beats the LSTM by 99.6% to 59%, so attention is that much better.” What would you answer?</summary><p>That two things changed at once. With an LSTM in the place of attention, and all the rest of the transformer around it, we get 95%. So a large part of the gain comes from the rest. The fair comparison is 95% against 99.6%.</p></details>

<h2 class="bare">Second stop</h2>

Two parts done, and the hardest step, the lookup, is behind you. You can now tell how models learned to remember. First they carried one note. Then they edited it. Then they kept a card for every word, and in the end they did without the note. Try these out loud before you open them.

<details class="qa"><summary>Why is one note not enough?</summary><p>It is written before anyone asks. An LSTM that heard 24 names and then the question was right 21% of the time. With the question first, it was always right.</p></details>
<details class="qa"><summary>How does attention find the right word?</summary><p>The word that needs something makes a request. It is compared with the label on every card. The cards that fit best give most of the answer.</p></details>
<details class="qa"><summary>What did the transformer take out, and what is that good for?</summary><p>The note that goes from word to word. Nobody has to wait for it any more, so the model can learn from all the words of a text at once.</p></details>

<h2 class="bare part">Part 3: What it costs</h2>

Attention has a cost. A card for every word takes memory, and working through all the words again for every new one takes time. This part makes both smaller.

If you are coming back after a break, you need three things from before:

- A **token** is one item on the tape: a digit, a word, the language or the full stop.
- A **card** is what a token leaves for the others. It has a label to search by, and contents to use.
- In every **layer**, each token makes its card and a request. It compares the request with the labels of the cards and takes a mix of their contents. Then it goes through the small network, which we call thinking.

## The KV cache saves the old work

Say you are working through a long book, and you write a card for every page. After 50 pages, 50 cards lie on a pile beside you. Now you read page 51. Do you read the first 50 pages again, to write their cards once more? No. You write one new card and put it on the pile.

Our transformer does read everything again. It writes one word at a time, and for each new word the whole tape goes through it from the start. Is that really needed?

### Why the cards of the 2 never change

Let’s follow only the 2 in 427, and see what it has to do each time.

1. **To write “four”**, the model reads `4 2 7 en`. A token may look only to its left, so the 2 sees the 4 and itself. In each layer it makes its card, looks at the card of the 4 and at its own, and thinks.
2. **To write “hundred”**, the model reads `4 2 7 en four`, from the start. The word “four” is new, but it stands to the right of the 2, where the 2 can’t see it. So the 2 still sees only the 4 and itself. It does the same work again, and its cards come out exactly the same.
3. **To write “twenty”**, the 2 does the same work a third time, with the same result.

Every new word is added at the right end of the tape. So the 2 will never see anything but the 4 and itself, and its cards never change. All its work after the first time was wasted.

The same is true of every other token. What stands to its left stays as it is, so its cards stay as they are.

**Why may a token look only to its left?** The rule comes from training. There the whole tape is already filled in. A token that could look to the right would see the very word it has to guess. So that is forbidden, and it stays forbidden when the model writes. Here the rule helps us a second time.

### Only the newest token does any work

So we keep the cards. Every layer has its own pile, and each new token puts its card on it. Now “hundred” is written like this:

1. The 4, the 2, the 7 and `en` do nothing. Their cards are on the piles, kept from when “four” was written.
2. Only “four” goes through the model. In the first layer it puts its own card on the pile and makes a request.
3. It compares the request with all five labels on that pile: those of 4, 2, 7, `en` and its own. It takes its mix of the contents, and thinks.
4. In the second layer it does the same again, with the pile of that layer.
5. From what “four” has found, the last step picks the next word, “hundred”.
6. “Hundred” goes onto the tape. It is the next token to go through the model, again alone.

Here is the whole answer:

| The word that gets written | Goes through the model without the pile | Goes through the model with the pile |
| --- | --- | --- |
| four | 4, 2, 7, en (4 tokens) | 4, 2, 7, en (4 tokens) |
| hundred | 4, 2, 7, en, four (5 tokens) | four (1 token) |
| twenty | 4, 2, 7, en, four, hundred (6 tokens) | hundred (1 token) |
| seven | 4, 2, 7, en, four, hundred, twenty (7 tokens) | twenty (1 token) |
| the full stop | 4, 2, 7, en, four, hundred, twenty, seven (8 tokens) | seven (1 token) |
| All five | 4 + 5 + 6 + 7 + 8 = 30 tokens | 4 + 1 + 1 + 1 + 1 = 8 tokens |

Read the row of “hundred”. Without the pile, five tokens go through the model. With it, only “four” does, because the cards of the other four are there already. The first row is the same both ways. At the beginning there is no pile yet, so 4, 2, 7 and `en` all have to go through once.

[](#fig-cache) draws the same two columns. The usual name for the pile is **cache**, a place for things that you will need again soon.

<figure class="figure" id="fig-cache" data-draw="rnn/cache">
<figcaption>Violet tokens don’t go through the model again. The newest token only looks at their cards.</figcaption>
</figure>

**Are the old words ignored now?** No. “Four” looks at the cards of 4, 2, 7 and `en`, and it can take as much from each of them as it needs. They are looked at, but not worked out again. With the book it is the same: you still look through your 50 cards, but you don’t read the 50 pages again.

**Does the pile change the answer?** No. The cards on the pile are the same ones that the model would make again. We let it write 300 test numbers both ways, and the words were the same every time. Only the work is different. Without the pile, 64,576 tokens went through the model, about 215 for each number. With it, only 6,282 did, about 21 for each number. (Most of the test numbers are longer than 427, and so are their tapes.)

**Why keep the label and the contents, but not the request?** Ask who needs them later. “Four” makes its request, gets its mix, and is done with it. Nobody else ever uses that request. But “hundred”, “twenty” and every later word will compare their own requests with the label of “four”, and may take some of its contents. So these two stay on the pile.

That is why the full name is **KV cache**. K is for key, the label. V is for value, the contents. There is no Q for query, because the request isn’t kept. In code it is one line for the labels, and the same again for the contents:

```python
# the old labels, then the new one
key = torch.cat([cache['key'], key], dim=2)
```

`cache['key']` is the pile of old labels, and the `key` after it is the label of the new token. `torch.cat` lays one behind the other. `dim=2` says in which direction: along the tokens, so that the pile gets one token longer. The whole pile is then called `key`, and the request is compared with all of it.

### What this means for a prompt

The text that you give a chat model is called the **prompt**. With the pile, the model has two different jobs. When it reads the prompt, all the tokens go through it in one go, and the pile is built. When it writes the answer, the tokens go through one at a time. Each adds its own cards and looks through the pile.

If two prompts begin in the same way, they can use the same pile for that part. Let’s ask for 427 in English and in German, and order the tape in two ways:

| The two tapes | Which cards can be used for both | Why |
| --- | --- | --- |
| `4 2 7 en` and `4 2 7 de` | Those of the 4, the 2 and the 7 | The tapes are the same up to the 7 |
| `en 4 2 7` and `de 4 2 7` | None | The tapes differ from the very first token |

Take the second row. On one tape the 4 looks left and finds `en`, on the other it finds `de`. So it gets a different mix, and from the second layer on its cards come out different. The 2 and the 7 have the language to their left too. So all three digits have to go through the model twice. (Their cards in the first layer are made before the first look, so those would be the same. But that saves next to nothing, so the table leaves it out.)

**What should I do differently when I write a prompt?** Put the parts that never change at the top, and the parts that change at the end. Say you send the same two pages of instructions with every question. At the top, their cards are made once and can be used every time. Now put the current time above them. It is different at every question, and on the tape it stands to the left of both pages. So everything after it has to be worked out again.

A long chat works in the same way. Your earlier messages haven’t changed, so their cards haven’t either. If the AI service has kept the pile, only your new message has to go through the model. (It can’t keep every pile forever, because each takes up a lot of room.)

<details class="numbers"><summary>For the curious: how much time it saves</summary>

We timed one more word on a bigger transformer, with 151 million weights, a thousand times as many as ours, on an Nvidia A100, the chip of the next section. (It was untrained. For the time it makes no difference what the weights are.) A millisecond, ms for short, is a thousandth of a second.

| Tokens on the tape | One more word without a cache | One more word with a cache |
| --- | --- | --- |
| 1,024 | 4.8 ms | 5.4 ms |
| 2,048 | 6.9 ms | 5.2 ms |
| 4,096 | 11.4 ms | 5.3 ms |

With 1,024 tokens a cache saves nothing yet, and is even a little slower. Most of the 5 ms goes into starting many little programs on the chip, and that takes as long for one token as for a thousand. With a cache there are a few more of them, which lay the new cards behind the old ones. With 4,096 tokens there are enough sums to notice, and the cache halves the time.

With a cache the time hardly changes, although every new word has to look through a longer pile. That is because the pile is still small here. Even at 4,096 tokens, the chip needs only about 0.1 ms to fetch all of it. In a large model with a long chat it takes far longer, as we will see.

</details>

**Say it:** a chat model writes one word at a time. It keeps its work on the earlier words, so each time it only has to work out the newest one.

<details class="qa"><summary>Suppose a model let every token look to the right as well. Could it still keep its cards?</summary><p>No. Each new word would come into view for all the older ones. They would find something new, and from the second layer on their cards would come out different. So for every word, they would have to be made again.</p></details>

## Fetching is slower than computing

Now only one token goes through the model for each new word. That is far less to calculate. So what still takes the time?

You want to cook an omelette. The ingredients are in a store room down the hall, and your worktop has room for one of them at a time. Eggs, butter, onions, cheese, salt: that makes five walks. At the worktop each ingredient takes only a moment. Nearly all your time goes into walking.

**Guess first.** Now cook twenty omelettes. How many walks do you need?

If you cook one after the other, it is 20 × 5 = 100. But five are enough. You fetch the eggs, use them for all twenty omelettes, and take them back. Then you fetch the butter, for all twenty. So you have twenty times as much to do at the worktop, and not one walk more.

### The kitchen is a chip

Models run on a chip called a **GPU**. It can do thousands of small sums at the same moment. GPUs were first built to draw the pictures of video games, and that takes a lot of multiplying and adding. So does a model. Inside, a GPU is laid out like our kitchen:

| In the kitchen | In the GPU | What we call it |
| --- | --- | --- |
| The store room down the hall | The big memory, where all the numbers wait | The **store** |
| The worktop, with room for one ingredient | A tiny memory right beside the part that calculates. A number has to be here to be used | The **workbench** |
| The hall | The connection between the two memories | The **narrow door** |
| The ingredients | The **weights**, the numbers that training has set. They are the same for everybody | Weights |
| All five walks together | Fetching all the weights once | One **trip** |
| One omelette | One token of one person’s chat. It goes through the model as a list of numbers | One **list** |

Elsewhere you will read GPU memory for the store, on-chip cache for the workbench, and bandwidth for how much gets through the door in a second. (That cache is a part of the chip. The KV cache is only a pile of numbers, and it waits in the store.)

[](#fig-door) has the sizes for one such chip, the Nvidia A100. Memory is counted in bytes, and in this part each number takes up 2 of them. A million bytes is 1 MB, a thousand MB is 1 GB, and a thousand GB is 1 TB.

<figure class="figure" id="fig-door" data-draw="rnn/door">
<figcaption>The two memories of a GPU, with the sizes and speeds of a 40 GB Nvidia A100, from the <a href="https://arxiv.org/abs/2205.14135">FlashAttention paper</a>. The workbench is about 2,000 times smaller and 13 times faster. 1.5 TB/s means that 1,500 GB get through in a second.</figcaption>
</figure>

So the workbench can hold only a tiny part of what is in the store. Everything has to come through the door in small pieces, and make room again for the next. Only a copy comes through. The store keeps every weight, so none has to be carried back.

**Why not make the workbench as big as the store?** There is no room for that on a chip. For every number it holds, memory this fast takes up far more space than the slower kind in the store. So a GPU gets a little of the fast kind and a lot of the slow kind.

### One list, then 64 lists

Is it really the door that takes the time, and not the sums? We measured it on an A100, with 537 MB of weights as a stand-in for a small part of a model. That is about 268 million weights, far too many for the workbench. The times are in milliseconds. A millisecond (ms) is a thousandth of a second. A blink of an eye takes 100 of them or more.

1. **One list.** All the weights come through the door, piece by piece. Each weight is used for one small sum, and then makes room for the next. That takes 0.43 ms.
2. **64 lists**, say one token each from 64 people’s chats. All the weights come through the door, still only once. But now each weight is used for 64 small sums before it makes room. That takes 0.46 ms.

So the chip did 64 times as many sums, and it took hardly any longer. The sums can’t be what takes the time.

It is the door, and we can check that on paper. In one second at most 1,500 GB get through, and our weights are 0.537 GB. So they need at least 0.537 ÷ 1,500 = 0.00036 seconds, which is 0.36 ms. That is most of the 0.43 ms we measured.

Now divide the time among the lists. The 64 lists shared one trip of 0.46 ms, so each used 0.46 ÷ 64 = 0.007 ms of it. The list that travelled alone had a whole trip to itself, 0.43 ms. That is about 60 times as much. [](#fig-fetch) shows this, and two bigger groups.

<figure class="figure" id="fig-fetch" data-rnn="fetch">
<p class="chart-title">Time for each list, when several use the same trip</p>
<ul class="bars">
<li><p>1 list <span class="small">whole trip: 0.43 ms</span></p><p class="value">0.43 ms</p><div class="track"><i class="" style="left:0;width:100.00%"></i></div></li>
<li><p>64 lists <span class="small">whole trip: 0.46 ms</span></p><p class="value">0.007 ms</p><div class="track"><i class="" style="left:0;width:1.67%"></i></div></li>
<li><p>256 lists <span class="small">whole trip: 0.60 ms</span></p><p class="value">0.002 ms</p><div class="track"><i class="" style="left:0;width:0.55%"></i></div></li>
<li><p>1,024 lists <span class="small">whole trip: 2.2 ms</span></p><p class="value">0.002 ms</p><div class="track"><i class="" style="left:0;width:0.50%"></i></div></li>
</ul>
<figcaption>On an A100, the middle one of 30 runs.</figcaption>
</figure>

**Does it get better and better with more lists?** No. 256 lists and 1,024 lists both come to about 0.002 ms for each list. From about 256 lists on, the sums take longer than the fetching. Then the GPU no longer waits for the door, and sharing a trip with even more lists brings nothing.

### Why your own chat isn’t faster

AI services do this all the time. They let the tokens of many people’s chats use one trip. This is called **batching**, and the tokens that travel together are a **batch**. The chats don’t have to start at the same moment. One trip brings every chat on it one new word, and then the next trip begins. Between two trips a new chat can get on, and a finished one gets off.

**Does my answer come faster that way?** No. Your token has to wait for the whole trip, alone or in company. In our test that was 0.43 ms alone, and 0.46 ms with 63 others. Nineteen other omelettes in the making don’t get yours ready any sooner. But the cook feeds twenty people with the same five walks. So batching lets one chip serve many more people at once.

**Can’t my own words share a trip?** When the model reads your question, they do. All its tokens are there already, so they can all use the same trip. When it writes, it can’t start on a word before it has the one before it. So your chat brings only one token at a time, and every new word needs a trip of its own.

**Say it:** for the chips that run AI, the sums are fast and fetching the numbers is slow. So once the model’s weights are fetched, they are used for many people at once.

<details class="qa"><summary>A new chip calculates twice as fast, but its door is as narrow as before. Does it write your answer twice as fast?</summary><p>No, hardly any faster. While it writes, your chat brings one token at a time, and then nearly all the time goes into fetching the weights. A wider door would help much more.</p></details>

## What the cache costs

The pile of cards saves work. But it has to be kept somewhere, and it grows. An RNN’s note is as big after a million words as after one. The pile gets bigger with every word. How much does one token add?

### One token in our transformer

So far we spoke as if a token had one card in each layer. But a layer has several **heads**, the looks that run side by side, and each head makes its own card. In our transformer that is 2 layers × 4 heads = 8 cards for each token. Let’s count the numbers on them, from the smallest thing to the biggest.

1. **One list has 18 numbers.** That is a quarter of a token’s 72, because 4 heads work side by side.
2. **One card has 2 lists,** the label and the contents. 2 × 18 = 36 numbers.
3. **One layer has 4 heads,** and each keeps its own card. 4 × 36 = 144 numbers.
4. **The model has 2 layers,** and each keeps its own cards. 2 × 144 = 288 numbers.

**Is that a lot?** Compare it with our LSTM. It carries 248 numbers in all, 124 on its note and 124 in the copy it shows. So after the very first token the transformer already keeps more. And the 248 stay 248, however long the text gets, while the pile grows by 288 at every token. After 40 tokens it holds 40 × 288 = 11,520 numbers, 46 times as many as the LSTM, as [](#fig-state) shows.

<figure class="figure" id="fig-state" data-rnn="state">
<p class="chart-title">How many numbers a model has to keep</p>
<div class="lines named" role="img" aria-label="The transformer’s line rises evenly from 0 to 11,520 numbers after 40 tokens. The LSTM’s line stays flat at 248 numbers."><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 100.00H100"/><path class="grid" d="M0 58.33H100"/><path class="grid" d="M0 16.67H100"/><path class="a" d="M0.00 100.00L100.00 4.00"/><path class="c" d="M0.00 97.93L100.00 97.93"/></svg><span class="y" style="top:100.00%">0</span><span class="y" style="top:58.33%">5,000</span><span class="y" style="top:16.67%">10,000</span><span class="x" style="left:0.00%">0</span><span class="x" style="left:25.00%">10</span><span class="x" style="left:50.00%">20</span><span class="x" style="left:75.00%">30</span><span class="x" style="left:100.00%">40</span><span class="end" style="top:4.00%">Transformer</span><span class="end" style="top:97.93%">LSTM</span></div>
<p class="under">tokens read so far</p>
<figcaption>Worked out from the sizes of our two models, which have about 150,000 weights each.</figcaption>
</figure>

### One token in a large model

Now the same four steps for a large model. [DeepSeek-V3](https://arxiv.org/abs/2412.19437) has 61 layers, each with 128 heads, and lists of 128 numbers. (That the two are the same number is chance.) Let’s pretend that every head keeps its own card, as in our model. (What it really does comes at the end of this section.)

| What we count | How many numbers that is |
| --- | --- |
| One list | 128 |
| One card, with 2 lists | 2 × 128 = 256 |
| One layer, with 128 cards | 128 × 256 = 32,768 |
| All 61 layers | 61 × 32,768 = 1,998,848, about 2 million |

At 2 bytes for each number, that makes 4 million bytes, or **4 MB for one single token**. That is about as much as a photo on a phone.

**What does that mean for a long chat?** Multiply by the number of tokens:

| Tokens in the chat | Size of its pile | What that tells us |
| --- | --- | --- |
| 1,000, a page or two of text | 4 GB | It takes up a tenth of the A100’s store of 40 GB |
| 10,000, about fifteen pages | 40 GB | It fills that whole store, and the weights aren’t in there yet |
| 1,000,000, seven or eight novels | 4,000 GB | It fills fifty GPUs, even big ones with 80 GB each |

And this is one person’s chat.

**Can one model use several GPUs?** Yes, and a large one has to. DeepSeek-V3 has 671 billion weights. At 2 bytes each that makes about 1,340 GB, so the weights alone would need 17 GPUs of 80 GB. So the model is spread over several GPUs. Each might hold a few of the layers, for example, and the cards that belong to them.

Room is only half of the trouble. The cards wait in the store, so they have to come through the narrow door as well. For one new word, the GPU fetches two things:

| What is fetched | Whose is it? | Does it grow? |
| --- | --- | --- |
| All the weights | Everybody’s, so many chats can use one trip | No |
| This chat’s pile of cards | Only this chat’s, so no other chat can use the trip | Yes, with every token |

Look at the second row. 64 chats can share the weights, but they bring 64 different piles. So batching is no help here. And the whole pile is fetched again for every new word, because every new word looks through all the cards.

**If fetching is so slow, why not make the old cards again each time?** That would take longer still. In DeepSeek-V3, one token takes about 37 billion small sums. (Only some of the model’s weights work on each token. We come to that at the end of this part.) Out of these sums come the 2 million numbers on its cards, so each number takes more than 18,000 sums. In our test, the chip could do only about 200 sums in the time that one number needs to come through the door. So fetching a card is far quicker than making it again.

That is why the pile has to come through the door for every word. The longer the chat, the more there is to fetch.

**Is that why a chat can’t go on forever?** It is one reason. Another is that a model has practised only on texts up to some length. The longest text that a chat model can take in at all is called its **context window**. (Don’t mix it up with our window model from Part 1, which saw only four tokens. But the limit is the same: what doesn’t fit, the model can’t see.)

### Three ways to keep less

What could we leave out? Look at the count again. In the large model, every layer keeps 128 cards for one token, one for each head. That is the place to save. There are three ways, and [](#fig-sharing) draws the plain way first and then ways 1 and 3.

<figure class="figure" id="fig-sharing" data-draw="rnn/sharing">
<figcaption>What one token leaves on the pile in one layer. The four heads always make their own requests. Only what is kept changes.</figcaption>
</figure>

1. **All heads use the same card.** Each head still makes its own request, but there is only one card in each layer. With four heads, that is a quarter of the size. What gets lost? All heads now have to search the same labels and take from the same contents. We trained a second transformer in this way, and it gets 99.5% of the numbers completely right. The first one gets 99.6%, so our small model loses almost nothing. In large models it costs [some quality](https://arxiv.org/abs/2305.13245).
2. **A few heads share a card.** That is the middle way, and most models take it. The heads form groups, and each group has one card. With 128 heads in 8 groups, 16 heads share a card, and 8 cards are left of 128. Different groups still have different labels to search, so less gets lost.
3. **Only one short list is kept.** The model has learned to squeeze what all the cards of a token need into one short list. Only this list goes onto the pile. In DeepSeek-V3 it has 576 numbers in each layer, in the place of 32,768. How can so few stand for so many? All 128 cards are made from the token’s own list of numbers, and in this model it has only 7,168. So the cards can’t say more than those 7,168 do, and training finds out what the heads really need from them. What gets lost? Very little, it seems. DeepSeek [tested the short list](https://arxiv.org/abs/2405.04434) against a card for every head, in a small and a large model. The short list was even a little better in most tests. When a later word looks back, each head makes its own card from the short list.

**But didn’t we want to stop making the cards again?** We wanted to stop working out the old tokens again, through all 61 layers, with every look and every small network. Making a card from the short list is far less than that: the list is multiplied by weights once. So there are a few more sums, and much less to fetch. That is a good exchange, because the sums are fast and the door is slow.

[](#table-bill) works out the plain way and these three for DeepSeek-V3, which uses the short list.

| What is kept | For one token | For a million tokens | How many GPUs of 80 GB a million tokens fill |
| --- | --- | --- | --- |
| A card for every head | 4 MB | 4,000 GB | 50 |
| One card for all heads (**MQA**) | 0.03 MB | 31 GB | less than half of one |
| One card for each of 8 groups of 16 heads (**GQA**) | 0.25 MB | 250 GB | just over 3 |
| One short list of 576 numbers in each layer (**MLA**) | 0.07 MB | 70 GB | nearly 1 |

*Table: Four ways to keep the past, worked out for the same large model. DeepSeek-V3 uses the last one. {#table-bill}*

The first row is what we have just counted. Here are the others:

- In the second row, 1 card is left of 128, so we divide the 4 MB by 128. That makes the smallest pile, but all heads have to search the same labels.
- In the third row, 8 cards are left of 128, so we divide by 16. A chat with a million tokens still fills three GPUs.
- In the last row there are no cards. 61 layers × 576 numbers × 2 bytes = 70,272 bytes, or 0.07 MB. The pile fits on one GPU, and every head still gets a card of its own when it needs one.

The short names stand for multi-query, grouped-query and multi-head latent attention. A query is a request, so “multi-query” says that there are many requests for one card. “Latent” means hidden: the cards are hidden in the short list.

**Say it:** a long chat is a lot of work because the model keeps something for every word, and fetches all of it again for each new one. So newer models keep less for each word.

<details class="qa"><summary>Our transformer keeps 288 numbers for each token. How many would it be if the four heads in each layer used one card?</summary><p>72. There would be 2 layers, 1 card in each, 2 lists on the card and 18 numbers in each list: 2 × 1 × 2 × 18 = 72. That is a quarter of 288.</p></details>

## FlashAttention never stores the table

The pile of cards isn’t the only thing that gets big. While a chat model reads your question, it also makes a huge table that you never see. Where does this table come from, and can the model do without it?

### Every word against every word

Think back to the lookup in Part 2. A word makes a request, compares it with the label on each card, and every comparison gives a score. When a model reads a text, all the words do this in one go. Write all these scores down, with a row for each word that looks and a column for each word it could look at. That is the **score table**. Here it is for `4 2 7 en`:

| The token that looks | At the 4 | At the 2 | At the 7 | At `en` |
| --- | --- | --- | --- | --- |
| The 4 | a score | empty | empty | empty |
| The 2 | a score | a score | empty | empty |
| The 7 | a score | a score | a score | empty |
| `en` | a score | a score | a score | a score |

Read the row of the 7. It looks at the 4, at the 2 and at itself, so it has three scores. The last place stays empty, because a word may not look ahead.

Now count the places. Four tokens make 4 rows with 4 places each, and 4 × 4 = 16. Eight tokens make 8 rows with 8 places each, and 8 × 8 = 64. So twice the text makes four times the table: there are twice as many rows, and each row is twice as long.

The obvious way is to store this whole table and then work with it. We call that the **plain way**. (It makes room for the empty places too. In a long text, that is nearly half of them.)

### Too big for the workbench

Now take a text of 16,384 tokens, about twenty-five pages, and one layer of a model with 8 heads, the small looks that run side by side.

1. One head needs 16,384 × 16,384 places. That is 268 million.
2. Each of the 8 heads has a table of its own, because each makes its own requests and labels.
3. A score takes 2 bytes. So 268 million × 8 × 2 bytes makes 4.3 GB.
4. From the scores the model works out the shares, which say how much to take from each card. They fill a second table of the same size. For a moment the plain way holds both, which makes 8.6 GB.

The workbench of the GPU, where the sums are done, has room for 20 MB. The two tables would fill it more than 400 times. So they have to go out through the narrow door into the store, and come back in when they are needed. Then they are thrown away. All the model wanted was the mix, one short list for each word.

**Can’t it work out the table in small pieces?** It seems not. To turn a score into a share, the model divides by the total of the whole row. And it knows this total only when it has seen the last score of the row.

Our lookup shows the trouble. The cards of the 4, the 2 and the 7 had the scores 1, 3 and 7. With the help of *e*, the fixed number of about 2.718 from Part 2, these became 2.7, 20.1 and 1,096.6. Say we have counted only the first two cards. Their total is 22.8, so the share of the 2 would be 20.1 ÷ 22.8 = 88%. Then comes the 7. Now the total is 1,119.4, and the share of the 2 is only 1.8%. So no share is final until the row is complete.

### At the exit of a cinema

Leave the table for a moment. You want to know the average height of the people who come out of a cinema. They come out one at a time, and they don’t line up for you.

**Guess first.** What is the least you have to remember while they walk past?

Two numbers are enough. You stand at the exit with two counters. One says how many people have come out so far. The other says how much all their heights add up to. [](#fig-crowd) shows three people.

1. The first is 180 cm tall. The counters say 1 and 180.
2. The second is 160 cm tall. The counters say 2 and 180 + 160 = 340.
3. The third is 170 cm tall. The counters say 3 and 340 + 170 = 510.
4. Nobody else comes. Now you divide once: 510 ÷ 3 = 170. The average is 170 cm.

<figure class="figure" id="fig-crowd" data-draw="rnn2/crowd">
<figcaption>Three people leave, one at a time. The two counters are all that you have to remember.</figcaption>
</figure>

You never had to hold on to all three heights. Once a person was counted, you could forget them. Two counters would be enough for three thousand people too. Such counters are called **running totals**.

**Why didn’t we need the total first?** Because we divided at the end. You could also divide each height by 3 first, and then add up. That is 60 + 53.3 + 56.7 = 170 as well. But then you have to know that there will be three people when only the first has come out. That is the trouble we had with the shares.

### People who count as more than one

The mix is an average too. Here is what stands for what:

| At the cinema | When a word looks back |
| --- | --- |
| A person who comes out | A word that it looks at |
| The height of that person | The contents of that word’s card |
| The average height | The mix |

One thing is different. At the cinema, everybody counts as one person. But a word with a high score counts as many people, all of the same height. How many? As in Part 2, we multiply as many copies of *e* as the score says. A score of 3 gives *e* × *e* × *e* = 20.09, so this word counts as 20.09 people. (There is no such thing as 0.09 of a person, but the sums don’t mind.)

Now take one row of the score table, so one word that looks back at three others. We made up new numbers. The scores are closer together than 1, 3 and 7, so that all three words matter.

| Score of the word it looks at | Counts as this many people | Its contents (their height) | People so far | Heights so far, added up |
| --- | --- | --- | --- | --- |
| 1 | 2.72 | 10 | 2.72 | 27.2 |
| 3 | 20.09 | 20 | 22.80 | 428.9 |
| 2 | 7.39 | 30 | 30.19 | 650.6 |

The last two columns are the two counters. Here is each line, read aloud:

1. **Score 1.** This word counts as 2.72 people, each 10 tall. The first counter says 2.72. The second says 2.72 × 10 = 27.2.
2. **Score 3.** This word counts as 20.09 people, each 20 tall. The first counter goes up by 20.09, to 22.80. Together these people are 20.09 × 20 = 401.7 tall. So the second counter goes from 27.2 to 428.9.
3. **Score 2.** This word counts as 7.39 people, each 30 tall. The first counter goes up to 30.19. The second goes up by 7.39 × 30 = 221.7, to 650.6.
4. **The row is complete.** We divide once: 650.6 ÷ 30.19 = 21.55. That is the mix.

(We calculate with more digits than we show. That is why 2.72 and 20.09 make 22.80 here.)

With shares the mix is the same. They are 9.0%, 66.5% and 24.5% (the first is 2.72 ÷ 30.19), and that much of 10, 20 and 30 adds up to 21.55 too. But with the counters, each score could be forgotten once it was counted.

(Real contents are a list of numbers. Then the second counter is a list too, with one total for each place.)

### One tile at a time

That was one row. The score table has a row for every word, and every row gets two counters of its own. We don’t have to go score by score either. We can take a small square of the table at a time, a **tile**, that fits on the workbench.

[](#fig-tiles) shows this for `4 2 7 en four hundred twenty seven`. Tile 1 completes the rows of the 4 and the 2. Let’s follow tiles 2 and 3, which together make up the rows of the 7 and of `en`.

1. The requests of the 7 and `en` come to the workbench, and so do the cards of the 4 and the 2. That gives four scores. They are tile 2.
2. Two of these scores belong to the row of the 7. Each is counted as in the table above. It becomes a number of people, and the first counter of that row goes up by this number. The second goes up by the same number times the contents of the card. The other two scores are counted for `en` in the same way.
3. The four scores are forgotten.
4. Tile 3 has the rest of the same two rows. The 7 looks at itself, and `en` looks at the 7 and at itself. These three scores are counted too, and then forgotten.
5. Now both rows are complete. For each row, the second counter is divided by the first, and that is its mix.

<figure class="figure" id="fig-tiles" data-draw="rnn/tiles">
<figcaption>Rows are the words that look, columns the words they look at. The numbers give the order of the tiles.</figcaption>
</figure>

So no score ever has to go out through the narrow door. The counters stay on the workbench too, until their rows are complete. Only the mixes go out.

**Why squares, and not one row after another?** Because a row needs the cards of all the words. In a long text these don’t fit on the workbench together, so they would have to come through the door again for every row. In a square, several words use the same few cards while these lie on the workbench.

This is **FlashAttention**: ordinary attention, worked out tile by tile with running totals, so that the score table is never stored. [](#fig-flash) shows how much room both ways take up in the store while they work. Look at the two lines for 16,384 tokens. The plain way takes 8.6 GB, as we worked out. FlashAttention takes 17 MB, about 500 times less.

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

Now go on to 32,768 tokens, a text twice as long. The plain way needs four times the memory, and FlashAttention only twice. At 65,536 tokens the plain way would need 4 × 34.4 GB, nearly 140 GB. The store of our chip has room for 40 GB, so that test didn’t run at all.

**What are the 17 MB for, if the table isn’t stored?** Nearly all of it is the answer. Each of the 16,384 words gets a mix from each of the 8 heads, and here a mix is a list of 64 numbers. At 2 bytes for each number, that makes 16.8 MB. The plain way has to store this as well.

### The same sums, but sooner

Is anything lost? No. FlashAttention is not an approximation. It works out the same mix, only in another order. We compared the two answers number by number. At the lengths in the chart, no number differed by more than 0.002. That is rounding: a number of 2 bytes holds only two or three digits, and the rest is rounded away. With the kind we used, 1,234 is kept as 1,232. When the sums are done in another order, the rounding comes out a little differently.

**Does it do fewer sums, then?** No. Every word is still compared with every word before it. Twice the text is still four times the sums.

**Then why is it faster?** Because fetching is slower than computing. The plain way sends two big tables out through the narrow door and back in again, and FlashAttention doesn’t. One look back over 32,768 tokens took FlashAttention 12 ms, and the plain way 82 ms.

In a test in the [2022 paper](https://arxiv.org/abs/2205.14135), FlashAttention even did 13% more sums. That was in training, where the scores are needed a second time, when the blame goes back. It had forgotten them, so it worked them out again. It was still 5.7 times faster, because 9 times less went through the door.

**Isn’t this the KV cache again?** No. One forgets, the other keeps:

| | What it is about | What it does with it | When it helps |
| --- | --- | --- | --- |
| **FlashAttention** | Scores: every word against every word | Forgets them. Each is needed only once | Reading a long text |
| **KV cache** | Cards: a label and contents for every word | Keeps them. Every later word needs them | Writing, one word at a time |

A chat model can use both. It reads your question with FlashAttention, and the cards it makes on the way go onto the pile. When it writes, there is only one new row to work out each time, so there is no big table.

**Say it:** the model needs an average over a very long list. It keeps running totals and never stores the list, the way you could work out the average height of a crowd as it walks past.

<details class="qa"><summary>You paste in a text that is twice as long as the last one. What happens to the sums of FlashAttention, and what to its memory?</summary><p>There are four times as many sums, because every word is still compared with every word before it. But it needs only twice the memory. What it has to store is the mix of every word, and there are twice as many words.</p></details>

## A small model guesses ahead

Batching lets many people use one trip: all the weights come through the narrow door once, and everybody’s tokens use them. But your own chat still gets only one word from each trip, because the model can’t start on a word before it has the one before it.

What if it knew the next few words already? Then they could all use the same trip. We don’t know them. But we can guess them.

Think of a friend who finishes your sentences. You want to say that you’ll take the train to Rome to visit Sam. You begin, “I’ll take”, and your friend goes on: “the train to Rome to visit Maya”. You nod at every word up to “visit”. Then you say “Sam”, and your friend guesses on from there. In the end it is exactly your sentence, and you said very little of it yourself.

Here the friend is a small, quick model, and you are the big one. In our test the LSTM from Part 1 guesses, and the transformer checks. (These two are the same size, so we’ll count trips and not seconds.)

**Isn’t the LSTM too bad for that?** It gets only 59% of the whole numbers right. But one wrong word is enough to spoil a whole number. Most of its single words are right. In the test below, about three of its four guesses are kept each time.

### Nine words in three trips

Let the two of them write 3,869,010, which is “three million eight hundred sixty nine thousand ten”. With the full stop there are nine words to write, so by itself the transformer would need nine trips. What follows is what the two really said.

In **trip 1**, the tape says `3 8 6 9 0 1 0 en`.

1. The LSTM guesses the next four words, one after another: “three million eight hundred”.
2. The transformer reads the tape with the four guesses at the end of it, all in one trip.
3. At every word it says which word should come next. (Its last step can do that for each word it reads, not only for the last. In training it does this all the time.)
4. After `en` it says “three”. After “three” it says “million”, then “eight”, then “hundred”. That is what the LSTM guessed, so all four guesses stay.
5. After “hundred” it says “sixty”. The LSTM hadn’t guessed that far, so this word comes on top.

One trip gives five words. Now the tape ends with “three million eight hundred sixty”.

In **trip 2**, the LSTM guesses “nine thousand one hundred”. The transformer reads five words: “sixty”, which it has said but not read yet, and the four guesses. (With a KV cache, the cards of all the earlier words are on the pile already.) Here is what it says at each place:

| The transformer reads | The word it says should come next | What the LSTM guessed there | What happens |
| --- | --- | --- | --- |
| sixty | nine | nine | The same, so “nine” stays |
| nine | thousand | thousand | The same, so “thousand” stays |
| thousand | **ten** | one | Not the same. “One” is struck out, and “ten” takes its place |
| one | hundred | hundred | Thrown away, because “one” was wrong |
| hundred | ten | no guess | Thrown away, for the same reason |

Read the third row. The LSTM had guessed “one”, but the transformer says “ten”, and it has the last say. So “ten” goes onto the tape, and this trip gives three words, “nine thousand ten”.

**In the fourth row both say “hundred”. Why is it thrown away?** There the transformer says what should come after “sixty nine thousand **one**”. But that isn’t our number. An answer that builds on a wrong word is worth nothing. So everything after the first wrong guess goes, and the cards of “one” and “hundred” are taken off the pile too.

In **trip 3**, only the full stop is left. The LSTM can’t take the wrong “one” back out of its note. So it starts with a blank note and reads the whole corrected tape. Then it guesses the full stop, and the transformer says the same. [](#fig-guess) shows all three trips.

<figure class="figure" id="fig-guess" data-draw="rnn/guess">
<figcaption>These are the real guesses. In trip 1 all four are right, and the transformer also says what comes after them, “sixty”. In trip 3 only the full stop is left.</figcaption>
</figure>

So three trips were enough, instead of nine. This is **speculative decoding**. “Speculative” means that it works with guesses, and “decoding” is the usual word for writing the answer.

### Checking is like reading

**It writes only one word at a time. How can it check four at once?** It writes one at a time because the next word is missing. To say what comes after “nine”, it needs “nine” on the tape. The guesses fill these gaps. Now all the words are there, and it can read them in one go, the way it reads your question.

**Isn’t it more work to read five words than one?** There are more sums, yes. But the weights come through the door only once, and that is the slow part. In our test with the door, 64 lists took 0.46 ms and a single one 0.43 ms. So five words in one trip take hardly longer than one. The pile of cards comes through only once too, because all five words belong to the same chat and look through the same pile.

**Can a wrong guess change the answer?** No. A word may look only to its left. When the transformer says what comes after “thousand”, it can’t see the wrong “one” to the right. It sees what it would see if it were writing alone, so it also says the same word. A guess stays only if it is this very word. If it isn’t, the transformer’s own word goes there. We let it write 300 numbers with and without a guesser, and the words were the same every time.

(Many chat models don’t always take the word with the best score. They draw one by chance, and good words come up more often. In the simplest check, the big model then draws a word of its own at every place. If it draws the guessed word, the guess stays. If not, its own word goes there, as before. So every word comes up just as often as it would without the guesses. There is also a cleverer check that keeps more of them, and even then each word comes up just as often.)

### A good guesser and a bad one

[](#fig-trips) counts the trips for those 300 numbers. Together they have 3,906 words and full stops, so without a guesser the transformer needs 3,906 trips. We tried two guessers: the LSTM, and the window model from Part 1, which sees only four tokens.

<figure class="figure" id="fig-trips" data-rnn="trips">
<p class="chart-title">Trips of the big model to write 300 numbers (less is better)</p>
<ul class="bars">
<li><p>No guesser</p><p class="value">3,906</p><div class="track"><i class="" style="left:0;width:100.00%"></i></div></li>
<li><p>The window model guesses</p><p class="value">2,707</p><div class="track"><i class="" style="left:0;width:69.30%"></i></div></li>
<li><p>The LSTM guesses</p><p class="value">980</p><div class="track"><i class="gradient" style="left:0;width:25.09%"></i></div></li>
</ul>
<figcaption>The guesser’s own trips are not counted. Our guessers are as big as our transformer. Real ones are far smaller than the model they help, so their trips take little time.</figcaption>
</figure>

Divide 3,906 by the trips, and you see how much each trip gives:

| Who guesses | Words from each trip, on average | What that tells us |
| --- | --- | --- |
| Nobody | 1 | Every word needs a trip of its own |
| The window model | 1.4 | On average, less than one of its four guesses is kept |
| The LSTM | 4.0 | Close to the most there can be. That is 5: four right guesses, and the word on top |

**What does a bad guesser cost?** Never a wrong word, and never an extra trip of the big model. For 3,869,010 the window model first guessed “five hundred twenty eight”. After `en` the transformer said “three”, so all four guesses were struck out. Still, the trip gave one word, “three”, and without a guesser it would have given one word too.

So with the LSTM, is the answer four times as fast? Not quite. The guesser has trips of its own, and they take time. If it is slow and mostly wrong, the answer even takes longer than without it. So a good guesser is much smaller than the big model, and right most of the time.

**Why not guess twenty words at once?** Because one wrong word spoils everything after it. Say each guess is right 9 times in 10 (we made that up). Then four guesses are all right 66 times in 100, but twenty guesses only 12 times in 100. Most of the time, the last guesses would be thrown away. But each of them costs the small model a trip of its own, and the big one has to wait for it.

**Say it:** a small model guesses the next few words, and the big model checks them all in one go. You get the same words, and the big model has to run far less often.

<details class="qa"><summary>Someone swaps the guesser for a much worse one. What changes in the answer, and what in the waiting?</summary><p>In the answer, nothing. Every word still has to be the one the big model would have written. But more guesses are struck out, so each trip gives fewer words and the big model has to run more often.</p></details>

## Many experts, few at work

A model keeps what it learns in its weights. So a model that should learn more needs more weights. But then every token also needs more sums, because it is multiplied by nearly all of them. Can a model have more weights without more work for each token?

Most of a transformer’s weights are in its **small networks**. Remember what they do. In every layer, a token first looks back at the cards. Then it goes alone through the small network, which works out something new from its list. (That was how a 2 and the tens place became “twenty”.) In our transformer these networks hold more than half of all the weights, and every token uses all of them.

Now picture a help desk with eight people, and someone at the entrance who sends each visitor to one of them. All eight have to be there all day, because nobody knows who will come next. But each visitor takes up the time of only one.

Let’s build a layer like that. A token is a visitor. The eight people are eight small networks, where there was only one before. And a few extra weights do the job at the entrance: they choose which of the eight a token goes to.

### The 7 goes to the help desk

The tape says `4 2 7 en`. The 7 has looked back, and now it has to think. (We made up all the numbers here.)

1. **The 7 comes in as its list:** [7, 0, 3]. The 7 says “I am a 7”, the 3 says “in third place”, and the 0 is still free.
2. **It gets eight scores.** For each of the eight networks there are three weights at the entrance, one for each number in the list. Those of number 5 are [0.2, 0.9, 0.5]. We multiply and add: 7 × 0.2 + 0 × 0.9 + 3 × 0.5 = 2.9. Number 2 gets about 2.8, and the others get 1 or less.
3. **The scores become shares** by softmax, as in the lookup of Part 2. Number 5 gets 40%. Number 2 scored nearly as high, so it gets nearly as much, 37%. The other six get between 2% and 6% each, and all eight add up to 100%.
4. **The biggest share wins.** The 7 goes to number 5. The other seven do no sums at all for it.
5. **Number 5 works** and gives the answer [0, 1, 0]. So it has something new to say about the 7, in the place that was free. (What a number there means is up to training.)
6. **The answer counts only as much as its share.** 40% of [0, 1, 0] is [0, 0.4, 0]. (Why not all of it? We get to that below.)
7. **That is added to the 7’s list,** as always in a transformer: [7, 0, 3] + [0, 0.4, 0] = [7, 0.4, 3].

The eight small networks are the **experts**. The part at the entrance is the **router**. In our example it has only 3 × 8 = 24 weights. The whole thing is a **mixture of experts**, or **MoE**. [](#fig-experts) shows one token on its way.

<figure class="figure" id="fig-experts" data-draw="rnn/experts">
<figcaption>All eight experts have to be stored. For this token, only expert 5 runs.</figcaption>
</figure>

Every other token gets shares of its own. Say the 4 goes to number 3, the 2 goes to number 5 like the 7, and `en` goes to number 8. In the next layer there is another help desk, with a router and eight experts of its own.

**Why is it called a mixture, when only one is picked?** Our router picks one, to keep it simple. Large models usually pick several. Then their answers are added, each as strong as its share.

### How the router learns

Nobody tells the router where the 7 should go. It starts with random weights, and it learns from blame, like the rest of the model. Step 6 is there for this.

**Why does only 40% of the answer count, and not all of it?** Suppose the full answer always counted. Then the result would be the same whether number 5 had won with 40% or with 90%. The share would make no difference to the model’s guess, so the guess could teach us nothing about the share. But now the 40% is part of the sum. So it gets its blame, and training can change it:

- Say the answer helped. Then more of it would have been better. Training nudges the weights of the router, so that number 5 gets a little more for a 7 like this, maybe 42%.
- Say the answer did harm. Then less of it would have been better. Number 5 goes down, maybe to 36%. All eight shares still add up to 100%, so the others go up, and number 2 now has 39%. The next 7 like this goes to number 2. Nobody knows yet whether number 2 is any better at this, because it did no sums this time. It gets a try, and then its share goes up or down in the same way.

The experts learn from the same blame. So number 5 also gets better at its job, for the tokens that come to it. And if 40% of its answer is too little, it learns to give bigger numbers.

**Is there a history expert, and a biology expert?** The name sounds like it, but nobody hands out subjects. The experts start out random, and each learns only from the tokens it gets, so they grow apart.

We trained another small transformer, with eight experts in each layer, to read numbers in 29 languages. Did each expert take a few languages? For every language we looked for its favourite, the expert that gets more of its tokens than any other, and counted how many that is:

| Tokens of a language that go to its favourite expert | What that tells us |
| --- | --- |
| 12.5%, one token in eight | This is what it would be without favourites. Every expert gets the same |
| 35% | This is what we counted, on average over the 29 languages |
| Nearly 100% | This is what it would be if each expert took a few languages for itself |

So there are favourites, but no language belongs to one expert. The highest we counted was 55%. (That is in the second layer of one trained model.)

A [study of three larger models](https://arxiv.org/abs/2604.02178) found small, odd jobs, such as closing brackets or the endings of chemical names. And the router chooses anew for every token, so no expert ever gets your whole question.

<details class="numbers"><summary>For the curious: what if every token wants the same expert?</summary>

An expert that is picked a little more is trained a little more. So it gets better, and is picked even more. If that goes on, a few experts get most of the work, and the others hardly learn.

The repair happens while the model learns. We count how many tokens each expert gets. Before the router picks, a busy expert gets a few points off its share, and an idle one a few points extra. Here it is for the 7:

| Expert | Its share | Points off or extra | What counts when the router picks |
| --- | --- | --- | --- |
| Number 5, which is busy | 40% | −5 | 35% |
| Number 2, which is idle | 37% | +2 | 39% |

So the 7 goes to number 2. The points change only who is picked. The answer of number 2 still counts with its own share, 37%.

In our test the busiest expert got 48% of the tokens without the points and 28% with them. An even split would be 12.5%. (Both are the worst of three runs, and our small model read no better for it.)

</details>

### Two sizes: stored and used

**Guess first.** For each token, only one expert in eight works. So does the model need only an eighth of the memory?

Let’s count, with made-up networks of 100 weights each. (The router has a few weights too. We leave them out.)

| What the layer has | Weights it stores | Weights one token uses | What that means |
| --- | --- | --- | --- |
| One small network | 100 | 100 | Few sums, but not much room for what it learns |
| The same network, made eight times as big | 800 | 800 | More room, but eight times the sums |
| Eight small networks as experts | 8 × 100 = 800 | 100 | As many weights as the big one, as few sums as the small one |

Read the last row. The 7 is multiplied by only 100 weights, but all 800 have to be in the GPU’s big store. So an eighth of the memory is not enough. Experts save sums, not memory.

**Why not store only the expert we need?** Because we don’t know which one that is until the token is there. The 7 wants number 5, but `en` wants number 8. And when the tokens of many chats share one trip, they will probably want all eight at once. An expert that isn’t in the store would have to be brought in from outside the GPU, and that takes even longer than the narrow door.

So a model with experts has two sizes, and people mix them up. Here are both for DeepSeek-V3, the large model whose pile of cards we worked out:

| Size of DeepSeek-V3 | How many weights | What this number decides |
| --- | --- | --- |
| **Stored** | 671 billion | How much memory it needs, because the next token may want any expert |
| **Used for each token** | 37 billion, about 1 in 18 | How many sums a token takes |

So of every 18 weights, about 17 do nothing for a token, and they still have to be there. (It isn’t 1 in 8 as in our count. Most layers of DeepSeek-V3 have 256 experts and pick 8 for each token. Other weights, such as those for looking back, work for every token.)

One GPU of 80 GB has no room for all 671 billion weights, as we saw. They are spread over at least 17 such GPUs, and each one keeps its part in its own store.

### More room, no more sums

**What is gained at all, if it saves no memory?** Room to learn. In our count, a token takes no more sums than with one small network. But now there are 800 weights to keep things in, and not 100.

Does that help? [Google’s test](https://arxiv.org/abs/2101.03961) compared a plain model with one that has experts. Both took equally many sums for each token. The one with experts became as good as the plain one in a seventh of the training time.

**But weren’t the sums the fast part?** Yes, when only a few tokens share a trip. Then the GPU waits for the narrow door. But experts help there too. For the 7, only the weights of number 5 have to come through the door, and those of the other seven stay in the store.

With a few hundred tokens on one trip, nearly every expert is needed by some token. But then the GPU waits for the sums, as we saw in [](#fig-fetch), and with experts there are fewer of those. So experts save time on such a trip too. A model makes trips like this when it learns, and when it reads a long text.

**Does it help a small model like ours?** Hardly. For the 29 languages we trained three kinds of small model: with one small network in each layer, with eight experts, and with one big network. Everything else in them is the same. [](#fig-moe) has two bars for each kind. The first says how many weights it stores, and the second how many of them one token uses.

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

Take the two bars of the eight experts. Each expert has 1,600 weights, and the router has 384. (In these small models a token’s list has 48 numbers, and not 72 as before. With 8 experts, the router needs 48 × 8 = 384 weights.) So the layer stores 8 × 1,600 + 384 = 13,184. One token uses one expert and the router, 1,600 + 384 = 1,984. That is about as much as the small network has.

Out of 1,000 numbers, the small network reads 19 wrong, the eight experts 18, and the big network 11. So compare two at a time:

- The experts store over six times as many weights as the small network, and a token takes about as many sums. They get only 1 more number in 1,000 right, and that may be luck.
- The big network takes about as much memory as the eight experts. It is clearly better, but each token uses about six times as many weights.

We didn’t test why our experts gain so little. One likely reason: each expert learns only from its own tokens, on average an eighth of them, and our model didn’t read much. A large model reads so much text that every expert still gets plenty to learn from. So the gain comes in large models.

**Say it:** a mixture of experts is a help desk. All the experts have to be there, but each word goes to only one or a few. So a model can store far more than it uses for any one word.

<details class="qa"><summary>Expert 5 gives the 7 a bad answer. What does training change?</summary><p>Two things in this layer. The weights of expert 5, so that its next answer is better. And the weights of the router, so that expert 5 gets a smaller share for a token like this. If the share of another expert is then the biggest, that one gets the token next time.</p></details>

<h2 class="bare">Third stop</h2>

Three parts done, two to go. You can now say why a chat model is so much work to run, and what helps. The sums are fast, the fetching is slow, and the pile of cards grows with every word.

Here are the six tricks of this part. The last column says whether the model still writes the same words as without the trick.

| Trick | What it saves | Same answer? |
| --- | --- | --- |
| KV cache | Working out old words again | Yes |
| Batching | Trips for the weights | Yes |
| One card for all heads (our model) | Memory, and fetching the pile | No, but as good here: 99.5% right, against 99.6% |
| FlashAttention | Memory for the score table | Yes, up to rounding |
| Guessing ahead | Trips of the big model | Yes |
| Experts (our model) | Sums, but no memory | No. Eight experts read 1.8% of the numbers wrong, one network as big as all eight 1.1% |

The last row compares two models, one with eight experts and one with a single network as big as all eight. Each makes mistakes of its own. Here the one with experts makes more.

Try these three out loud before you open them.

<details class="qa"><summary>FlashAttention throws its scores away, and the KV cache keeps its cards. Why is each of them right?</summary><p>A score is needed once, for one word’s mix. A card is needed by every word that comes later, and it never changes, so it is worth keeping.</p></details>
<details class="qa"><summary>A model writes one word at a time. How can it check four guessed words at once?</summary><p>It writes one at a time only because the next word is missing. The guesses fill the gaps. It keeps them up to the first wrong one, and puts its own word there.</p></details>
<details class="qa"><summary>A model stores 671 billion weights and uses 37 billion for each word. Why can’t you leave the rest out?</summary><p>Because the next word may be sent to any of the experts. They all have to be ready, like the people at a help desk. You save sums, not memory.</p></details>

<h2 class="bare part">Part 4: The old ideas come back</h2>

The RNN had two habits. It carried one note that never grew. And it put its own result through the same weights again and again. The transformer dropped both: it keeps a card for every word, and each of its layers has weights of its own. In 2026 both habits are back in large models. We look at why, and then we read a real sentence about such a model.

If you are coming back after a break, this is what you need:

- An RNN carries one **note** from word to word. It always stays the same size.
- Attention keeps a **card** for every word, with a **label** to search by and **contents** to use.
- The word that asks makes a **request**, and every label gets a **score** for how well it fits. From all the scores together come the **shares**: how much to take from each card, in percent.
- Whatever a GPU needs has to come through a slow, **narrow door**.

## The RNN comes back

The pile of cards never stops growing, and for every new word all of it has to come through the narrow door again. The RNN’s note never grew. Could one sheet of fixed size do the work of the pile?

Think of the pigeonholes in a school office, a wall of small open boxes for letters. However many letters come in, the wall stays the same size. Our **sheet** is a row of such boxes. Each **pigeonhole** holds one number, just like a slot of the LSTM’s note. So the sheet is a note too. We give it a name of its own because of what is new: how a number gets into the right box, and how we get it out again.

### Writing and asking

We take a sheet with only two pigeonholes, and the model reads 425, one digit at a time. (We take 425 and not 427 because the sums come out easier. And say we know that it has three digits, so the 4 must be hundreds.)

As on the cards, each digit has a label and contents. The contents are the digit itself. But the label has a new job. On a card, we used it to find the card. Here it says **how much of the contents goes into each pigeonhole**. With two pigeonholes, a label is two numbers:

- “Hundreds” is [1, 0]. All of it goes into the first pigeonhole (× 1), and nothing into the second (× 0).
- “Tens” is [0, 1]. Nothing goes into the first, and all of it into the second.

[](#fig-write) shows the sheet at each step. It starts with a 0 in both pigeonholes.

1. **Write the 4,** under “hundreds”. 4 × [1, 0] means 4 × 1 for the first pigeonhole and 4 × 0 for the second. That gives [4, 0]. We add it to the empty sheet, and the sheet says [4, 0].
2. **Write the 2,** under “tens”. 2 × [0, 1] = [0, 2]. We add that too, and the sheet says [4, 2].
3. **Ask for the hundreds.** The request is [1, 0], the same as the label. Now it says how much to take from each pigeonhole: 1 × the first and 0 × the second. Add them up: 1 × 4 + 0 × 2 = 4. Right. (We only read the numbers. The sheet still says [4, 2].)

<figure class="figure" id="fig-write" data-draw="rnn2/write">
<figcaption>One sheet with two pigeonholes, while a model reads the 4 and the 2 of 425. Nothing is kept beside it, no digit and no card.</figcaption>
</figure>

**Who asks, and when?** Any later word. With cards, every word leaves a card and also makes a request. It is the same here: every word writes its own entry onto the sheet, and then asks the sheet. (Our labels are tidy because we made them up. In a real model training finds them, as it does for cards.)

Look at **when** the work was done. The 4 went onto the sheet the moment we read it, before anyone had asked for it. After that we could throw it away, together with its label. And the sheet stays the same size, however many digits come.

### Why attention can’t work ahead

Why does attention keep all its cards, then? Because of the shares. Remember the lookup in Part 2, with three cards and the scores 1, 3 and 7. How big is the share of the card in the middle, the one with the score 3? It depends on the others:

| Scores of the three cards | Share of the card in the middle |
| --- | --- |
| 1, 3 and 7 | 1.8% |
| 1, 3 and 0 | 84% |

Its own score is 3 both times. But in the first row the score of 7 takes nearly everything, and in the second row it is gone. So a share needs the scores of all the cards, and there are no scores before the request is there. Until then the model can’t say how much of any card will be wanted. All it can do is keep them all.

Now leave the shares out, and let the plain score say how much of the contents to take. Then only three things are multiplied: the request, a label and its contents. To see what that changes, let each of them be a single number, as if the sheet had only one pigeonhole. Say the request is 2, the label is 3 and the contents are 4.

| How the model does it | First multiplication | Second multiplication | When can it do the first one? |
| --- | --- | --- | --- |
| With cards | Request × label: 2 × 3 = 6. This is the score | Score × contents: 6 × 4 = 24 | Only when the request is there |
| With a sheet | Label × contents: 3 × 4 = 12 | Request × that: 2 × 12 = 24 | As soon as the word is read |

Both rows end at 24, because while we only multiply, the order is free. (Why 24, when the contents are 4? A plain score can be any number. Here it is 6, so the 4 is taken six times. Shares can’t do that, because all of them together make 100%. With 425, “hundreds” met “hundreds”, and the score was 1 × 1 + 0 × 0 = 1. So the 4 came back as a 4.)

But in the second row the request comes last. So the model can write the 12 onto the sheet when it reads the word, throw the label and the contents away, and wait.

With shares this can’t work. There the 6 must first become a percentage, and that takes the scores of all the other cards.

**And with more than one word?** Say a second word has the label 1 and the contents 5. We do both ways again:

- **With cards**, we go through both words when the request 2 is there: 2 × 3 × 4 + 2 × 1 × 5 = 24 + 10 = 34.
- **With a sheet**, we have added up before: 3 × 4 + 1 × 5 = 17. Then the request comes, and 2 × 17 = 34.

The answer is the same, and the sheet needed only one number, the 17, for two words. It would be one number for a thousand words too. That is how a sheet can do the work of a pile. (The 17 is a blend of both words. To get one of them back by itself, their labels have to point to different pigeonholes, as “hundreds” and “tens” do.)

**What do we lose without the shares?** The best card no longer stands out so much. As shares, a score of 7 counted about 55 times as much as a score of 3. As plain scores, it counts only a little more than twice as much. So more of the other words gets into the answer.

Attention without the shares is called **linear attention**. “Linear” is about the work: twice the text means twice the work. With cards it means four times the work, because twice as many words each look at twice as many cards.

### Why this is an RNN again

Look at what we have made. One sheet goes from word to word. Each word changes it, always by the same rule, and it never grows. That is what an RNN does with its note. The [2020 paper](https://arxiv.org/abs/2006.16236) that pointed this out is called “Transformers are RNNs”.

**So are we back where we started?** Not quite. In the RNN of Part 1, each word has to wait for the one before. Its note is made out of the last note and then squashed, so word 5 can’t start before the note of word 4 is done.

To a sheet we only add. What a word adds is its label × its contents, and to work that out it doesn’t need to know what the sheet says. So when the model learns, all the words of a text can do this at the same moment.

Then it all has to be added up, word by word, because each word asks the sheet as it is at its own place. That can be shared out too. One part of the chip adds up the first half of the text. At the same time, another part adds up the second half, as if the text began there. At the end, every sheet in the second half gets the total of the first half added. That is the difference: with a sheet, a model can learn from many words at a time. With the old note it can’t.

### A label that overlaps

Now the 5 arrives. It is the ones, and both pigeonholes are taken. If its label were [1, 0] too, nobody could tell the 5 from the 4 any more. So it has to use both pigeonholes: [0.6, 0.8]. Such a label **overlaps** with the other two.

**Why 0.6 and 0.8?** So that a digit comes back as it went in. On an empty sheet, a 5 goes in as 5 × [0.6, 0.8] = [3, 4], and comes back as 0.6 × 3 + 0.8 × 4 = 5. That works because 0.6 × 0.6 + 0.8 × 0.8 = 1. With [0.5, 0.5] the 5 would go in as [2.5, 2.5] and come back as 2.5, only half of it.

But our sheet isn’t empty. It says [4, 2]. Let’s write the 5 as we wrote the others, by **only adding**:

1. 5 × [0.6, 0.8] = [3, 4].
2. We add that to the sheet: [4, 2] + [3, 4] = [7, 6].
3. We ask for the ones: 0.6 × 7 + 0.8 × 6 = 4.2 + 4.8 = 9. Wrong. We had written a 5.

**Where does the 9 come from?** Three digits share the sheet now, so an answer can have a bit of each of them in it. We can work out how much comes from which digit:

| What we ask for | From the 4 | From the 2 | From the 5 | The answer | What it should be |
| --- | --- | --- | --- | --- | --- |
| Hundreds, [1, 0] | 4 | 0 | 3 | 7 | 4 |
| Tens, [0, 1] | 0 | 2 | 4 | 6 | 2 |
| Ones, [0.6, 0.8] | 2.4 | 1.6 | 5 | 9 | 5 |

Read the last row. The 5 comes back whole. But “ones” also takes 0.6 of the first pigeonhole, which is 2.4 of the 4, and 0.8 of the second, which is 1.6 of the 2. Together that is 4 too much, and 5 + 4 = 9. The other two rows are wrong as well, because the 5 has left something in both pigeonholes.

### Look before you write

The extra 4 was there before the 5 arrived. So we could have seen it, if we had looked. That is the second way, **rubbing out first**. We start again from [4, 2].

1. **Ask first.** What does the sheet say under “ones” now? 0.6 × 4 + 0.8 × 2 = 4. Nobody wrote that. It comes from the hundreds and the tens together. (That it looks like the 4 of 425 is chance.)
2. **Work out what is missing.** It says 4, and it should say 5. So 5 − 4 = 1 is missing.
3. **Write only that.** 1 × [0.6, 0.8] = [0.6, 0.8]. We add it, and the sheet says [4.6, 2.8].
4. **Ask again.** 0.6 × 4.6 + 0.8 × 2.8 = 5. Right.

**Where is the rubbing out?** It is hidden in the 1. We take away the 4 that is in the way, and we put in a 5. Doing both is the same as adding 1. [](#fig-sheet) shows both ways of writing.

<figure class="figure" id="fig-sheet" data-draw="rnn/sheet">
<figcaption>The same 5, written onto the same sheet in two ways. Its label is [0.6, 0.8] both times.</figcaption>
</figure>

**And the older digits?** Ask for the hundreds, and the sheet says 4.6 where we wrote a 4. The tens say 2.8 where we wrote a 2. Both are a little off, because the new entry went partly into each pigeonhole. But after only adding they were 7 and 6.

So the newest entry comes out right, and the older ones suffer a little. Writing only the difference is called the **delta rule**. (“Delta” is another word for difference.)

It helps most when something changes. A text says “we meet on Monday”, and later “no, on Friday”. Say Monday is 1 and Friday is 5, and both are written under the same label, “when we meet”. If we only add, the sheet says 1 + 5 = 6. That is Saturday, and nobody ever said Saturday. If we rub out first, we find the 1, write 5 − 1 = 4, and the sheet says 1 + 4 = 5. Friday.

<details class="numbers"><summary>For the curious: if every word has to ask before it writes, does everyone wait again?</summary>

No, though it takes a trick. A word still does only two things with the numbers on the sheet: it multiplies them, and it adds something. Two such steps can be made into one before we know the numbers.

Say the first step is “take half, then add 4”, and the second is “take half, then add 2”. Together they are “take a quarter, then add 4”. Try it with 16. One after the other, 16 becomes 12 and then 8. In one go, a quarter of 16 is 4, and 4 + 4 = 8.

So the second half of a text can be made into one step before the first half is ready. When the sheet arrives from there, only that one step is left to do. With the RNN’s squashing in between, this doesn’t work.

</details>

### When the sheet is full

Our sheet is **full**: it has three labels and only two pigeonholes. Two labels can stay out of each other’s way, as [1, 0] and [0, 1] do. A third one has to overlap. In the same way, a sheet with 64 pigeonholes has room for 64 labels that stay out of each other’s way, and no more.

**Why not take a bigger sheet?** That helps for a while. In Part 5 we meet a model with 128 pigeonholes on each sheet, and with many sheets. But a text can always be longer, so a bigger sheet only moves the edge. It also makes more work for every word, even in a short text, because each word writes into all the pigeonholes and asks all of them. With a million pigeonholes, that would be about as much work as looking through a million cards. (The sheet can’t grow with the text either. A label needs one number for each pigeonhole, and the weights that make the labels fit only one length.)

Nothing breaks when a sheet is full. You can go on writing, but the entries blur into each other more and more. So old things have to make room, and there are two ways to do that:

| | What it changes | Does it look at the sheet first? | What becomes of our [4, 2] |
| --- | --- | --- | --- |
| **Fading** | Everything gets a little weaker, for example × 0.9 | No | [3.6, 1.8] |
| **Rubbing out first** | What the sheet says under one label | Yes | [4.6, 2.8], with the 5 written in |

Fading works like the LSTM’s `keep` gate, but the new word alone decides how much. (In the LSTM, the copy of the note had a say too.) Fading helps against what is old: a faint entry gets less in the way. Rubbing out helps against what is no longer true, such as the Monday.

**Kimi Delta Attention**, or KDA, does both at every word. It is in [Kimi K3](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf), a model of 2026 with 2.8 trillion weights, or 2,800 billion. That is about four times as many as in DeepSeek-V3, the big one of Part 3.

### How much fits on one sheet?

Two pigeonholes are a toy. So we played the game with the names again (“Leo 8”), on a sheet with 64.

1. **Write.** We take 32 pairs of a name and a digit, and write one after another onto the sheet. The label of a name is 64 random numbers, one for each pigeonhole. They are scaled so that a digit comes back as it went in, like our 0.6 and 0.8.
2. **Ask.** We give each name and ask for its digit.
3. **Count.** How many of the 32 digits come back right?
4. **Do it again with 128 pairs,** twice as many as there are pigeonholes. This time we also count the newest 8 by themselves, the last ones we wrote.

We did all of this 200 times, with new pairs each time, and took the average. Nothing is trained here. And as the labels are random, they overlap a little from the start, even while there is room.

**How can a blurred digit still be right?** On our small sheet, a blurred 4 came back as 4.6 or as 7, and that is no 4. So here the contents are ten numbers, one for each digit from 0 to 9. For Leo’s 8 they are a 1 in the place of the 8 and nine zeros.

Each pigeonhole then holds ten numbers too. Think of ten thin sheets in a stack, one for each digit. Under “Leo” we write a 1 onto the sheet of the 8, and a 0 onto the nine others. Ask for Leo, and each of the ten answers with one number. Say the sheet of the 8 answers 0.9, and the others something between −0.2 and 0.3 (made up). The highest wins, and that is the 8. So a little blur does no harm, as long as the place of the 8 still has the highest.

**What would a blind guess get?** 10%. There are ten digits, so someone who knows nothing is right about once in ten times.

**Guess first.** With 128 pairs the sheet is much too full. Does it help then to rub out first? [](#table-full) has the answer.

| How the pairs are kept | 32 pairs: right among all 32 | 128 pairs: right among all 128 | 128 pairs: right among the newest 8 |
| --- | --- | --- | --- |
| A sheet, only adding | 98.9% | 74.5% | 73.6% |
| A sheet, rubbing out first | 96.6% | 52.9% | 100% |
| Attention, a card for each pair | 100% | 100% | 100% |

*Table: Digits that come back right, the average of 200 tries, with no training. A blind guess gets 10%. For attention, the scores are scaled up so that the best match wins. {#table-full}*

Let’s read it row by row.

1. **Only adding.** With 32 pairs there is room, and nearly all digits come back. With 128, one in four is lost. The newest 8 do no better: 73.6%, against 74.5% for all of them. So the blur hits all pairs alike, old or new.
2. **Rubbing out first.** With 32 pairs it is a little worse, 96.6%. With 128 it is a lot worse: only 53 in 100 come back. But look at the last cell: the newest 8 come back, 100%. So of the 120 older ones, only about half do.
3. **Cards.** It is 100% in every cell, because no pair has to share its place. But 128 pairs take 128 cards, and a million pairs take a million.

**Why does rubbing out lose more here?** On our small sheet it was kinder to the older digits: 4.6 and 2.8, and not 7 and 6. That was luck. The sheet happened to say 4 under “ones”, close to the 5, so there was only 1 left to write. What the big sheet says under a new name has nothing to do with the new digit. So there is as much to write as ever.

And something gets lost. On our small sheet we couldn’t see it, because we rubbed out and wrote in one go. So let’s only rub out, and leave the 5 for later. Under “ones” the sheet says 4, so we take away 4 × [0.6, 0.8] = [2.4, 3.2]. That turns [4, 2] into [1.6, −1.2]. Ask for the hundreds now, and you get 1.6, where we wrote a 4. (When the 5 brings in its [3, 4], the sheet says [4.6, 2.8] as before. So the 5 happened to fill the holes.)

Nobody had written the 4 that we rubbed out. It belonged to the hundreds and the tens, so a bit of them went with it. Every new pair takes a bit from the older ones in this way, and the oldest have been through it most often. Only adding takes nothing away. The old digits stay whole, with more and more blur on top.

So rubbing out doesn’t make the sheet bigger. It decides who suffers when it is full. With only adding, everyone suffers alike. With rubbing out, the newest stay right and the oldest go first. That is often what we need. If a meeting has moved from Monday to Friday, you want Friday.

<details class="numbers"><summary>For the curious: a sheet in our own transformer</summary>

We also took the transformer that reads numbers aloud, and put a small version of KDA in the place of attention. It gets 99.7% of the numbers completely right, and with cards it is 99.6%. So here a sheet is as good as cards.

But this test is too easy to tell them apart. Our texts have only about 20 tokens, and a sheet has 18 pigeonholes here. So on an average text it is only just full. With fading and rubbing out both switched off, it still gets 99.5%. The race isn’t quite fair, because the models with a sheet have about 8% more weights. (The 99.7% is the average of two runs, the others of three.)

</details>

### Sheets and cards together

A long text fills any sheet, and then the old things on it are blurry. Sometimes a model needs one old word exactly, and for that it needs the card. But cards pile up. So many new models use both.

In Kimi K3, three layers with a sheet are followed by one with cards, again and again, 23 times. Then comes one more with cards, the very last. So 69 layers have a sheet and 24 have cards, 93 in all. The pile still grows, but only in 24 of the 93 layers.

**Who chooses between sheet and cards?** Nobody. Every word goes through all 93 layers, one after another:

1. In a layer with a sheet, it writes its entry and asks the sheet. What comes back is added to the word’s own list of numbers.
2. In a layer with cards, it leaves a card on the pile and looks back at all the others. What it finds is added to the same list.

So the list collects from both. Where a sheet was blurry, a later layer can add the exact answer.

**Say it:** some new models don’t keep something for every word any more. They keep one sheet that never grows. When it is full, old things get blurry, so a few parts of the model still keep everything and look it up.

<details class="qa"><summary>A sheet says [4, 2]. Write a 3 under the label [0.6, 0.8], and rub out first. What does the sheet say then?</summary><p>[3.4, 1.2]. First ask: 0.6 × 4 + 0.8 × 2 = 4. It should be 3, so the difference is 3 − 4 = −1. Write −1 × [0.6, 0.8] = [−0.6, −0.8], and the sheet goes from [4, 2] to [3.4, 1.2]. To check, ask again: 0.6 × 3.4 + 0.8 × 1.2 = 3.</p></details>

## A looped transformer goes round again

The RNN’s second habit is back too: putting a result through the same weights again. What is that good for? Play a small game first.

Here are six clues. Each one says where to go next.

`owl → bee`, `hen → fox`, `bee → cat`, `cat → ant`, `fox → owl`, `ant → hen`

Start at fox and follow three clues. Where do you end up?

At cat. You probably went like this:

1. You looked for the clue that starts with fox. It is `fox → owl`.
2. Now you had “owl”. So you looked for the clue that starts with owl. It is `owl → bee`.
3. Now you had “bee”. You found `bee → cat`, and that was the third clue.

**Could you have looked for all three clues at once?** No. At the start you knew only “fox”. You couldn’t look for “owl” before the first clue had told you about it. If two friends had wanted to help, they would have had to wait.

Real questions are often like this. “How old is the sister of the woman who wrote this book?” First you find the writer, then her sister, and only then the age.

### One look follows one clue

Now a transformer gets the puzzle. Each clue is one token, with both names in its list of numbers. A last token says where to start, “fox”.

Remember what one layer does. First each token looks. It makes a request, compares it with the labels on the cards, and takes most from the card that fits best. Then it thinks, in the small network. What it finds is added to its list of numbers. If the list says “fox”, we say that the token **holds** “fox”.

Here is the last token in the first layer:

1. It holds “fox”. So its request is “who starts with fox?”
2. Every clue has made a card. On the card of `fox → owl`, the label says “fox” and the contents say “owl”.
3. The request fits this label, so “owl” comes back.
4. Now the token holds “owl”. One clue is done.

**Why doesn’t it follow the second clue right away?** Because the request is made before the look, when the token knows only “fox”. “Owl” comes back at the end of the look, and then the look is over.

**Can’t the other heads or the small network help?** No. (Heads are the small looks that run side by side in one layer.) They look at the same moment, so all of them start from “fox”, like the friends who have to wait. The small network works after the look, when “owl” is there. But it can’t see any cards.

So one layer can follow one clue. For the second one, the token has to look again.

### Send it through the same layer again

An ordinary transformer has a second layer for that, with weights of its own. But do we need new weights? The job is the same every time: find the clue that starts with the name you hold, and bring back the other name.

So we use the same layer again. The list that comes out is as long as the one that went in, so it can go straight back in. The clues go through again too, and make new cards. Each time through is a **pass**. Our puzzle needs three:

| Pass | What the last token holds before it | What it asks | What it holds afterwards |
| --- | --- | --- | --- |
| First | fox | Who starts with fox? | owl |
| Second | owl | Who starts with owl? | bee |
| Third | bee | Who starts with bee? | cat |

Take the second row. The token comes in with “owl”, asks for the clue that starts with owl, and goes out with “bee”. After the third pass, the last step writes down “cat”. [](#fig-trail) shows which clue each pass has to find.

<figure class="figure" id="fig-trail" data-draw="rnn/trail">
<figcaption>What each pass has to find. The layer stays the same. Only what the token holds changes.</figcaption>
</figure>

**How can the same weights ask a new question?** A request is made from two things, the weights and the token’s list. With another name in the list, the same weights make another request.

**If a layer only adds to the list, isn’t “fox” still in there?** Some of it may be. But adding can also take something away. If a 4 in the list stands for “fox”, the layer can add −4, and “fox” is gone. (We made up the 4. Training finds a way that works.)

**How does the model know when to stop?** It doesn’t. Somebody sets the number of passes. In our tests with clues, it is one for each clue. The large models further down make two or three, whatever the question is.

A transformer that uses the same layers again is a **looped transformer**.

### Who hands what to whom

You have now met three ways to hand a result on. [](#fig-turned) draws them side by side, with a letter for each set of weights.

<figure class="figure" id="fig-turned" data-draw="rnn/turned">
<figcaption>Inside each model, the same letter means the same weights. The RNN hands its result to the next word. The other two hand it up, to the next layer or to the same one again.</figcaption>
</figure>

**So is a loop an RNN?** Partly. Both put their own result through the same weights again. But the RNN goes along the text, one step for each word. In a loop all the words go round together, as often as somebody has set. And a word still finds the other words by attention, with their cards.

In code, one line changes. (Code calls a layer a block.)

```python
# before: each layer once
for block in self.blocks: x = block(x)
# now: the same layers, round after round
for block in list(self.blocks) * loops: x = block(x)
```

1. `for block in self.blocks` goes along the row of stored layers, one after the other.
2. `x = block(x)` sends `x` through a layer. What comes out is the new `x`, and it goes into the next layer.
3. `loops` is the number of passes, and `list(self.blocks) * loops` repeats the row that often. With two layers A and B and three passes, it is A, B, A, B, A, B. But only A and B are stored.

What goes round, `x`, is a list of numbers for each token, not words. Only after the last pass does the last step pick a word. For the next word, all the passes happen again.

### What it saves, and what not

Let’s go back to reading numbers aloud, and compare two models. One has four different layers. The other has one layer and makes four passes. (This time they don’t get the same number of weights, because that is what we want to compare.)

| What we count | Four different layers | One layer, four passes |
| --- | --- | --- |
| Work for each token | It looks and thinks 4 times | It looks and thinks 4 times |
| Weights the model has to store | 272,416 | 83,848 |
| Cards that a token leaves on the pile | One set in each layer, so 4 | One set in each pass, so 4 |

Only the second row is different. A loop saves weights, not work.

It saves no cards either. The weights are the same in each pass, but a card is made from the weights and the token’s list, and each pass changes the list. So each pass makes a new set of cards. A later word looks at the first set in its first pass, and at the second set in its second. That is why all four have to stay on the pile.

**Isn’t a loop faster, when it uses the same weights four times?** No. In a large model the workbench, the tiny memory where the sums are done, has no room to keep them until the next pass. So they have to come through the narrow door again every time.

**Why does the big one have only 3.2 times the weights, and not 4 times?** Because the first step and the last step don’t grow. In our model these two take 20,992 weights, and a layer takes 62,856. With one layer that makes 83,848, and with four it is 20,992 + 4 × 62,856 = 272,416.

The idea is from 2018, when it was called the [Universal Transformer](https://arxiv.org/abs/1807.03819). Some large models do it now, and there a layer less to store saves a lot of memory. Here are three. In all of them, only some layers in the middle go round. Which ones is up to the people who build the model.

| Model | Layers it stores | Which of them run more than once | Layers that run in all |
| --- | --- | --- | --- |
| [GLM-5.4](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/), from Z.ai | 78 | The middle 28, twice | 78 + 28 = 106 |
| [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/), from Thinking Machines | 24 | The middle 12, three times | 24 + 12 + 12 = 48 |
| [Neo-Flash-Base](https://www.arcee.ai/blog/introducing-neo-flash-base-and-neo-lite-base), from Arcee AI | 48 | The middle 24, three times | 48 + 24 + 24 = 96 |

So GLM-5.4 does the work of 106 layers with the weights of 78.

### Does another pass help?

Here are five models that read numbers aloud. The test is the same as before, 9,000 questions, and each row is the average of three runs.

| Model | Numbers read completely right | Wrong in 1,000 numbers | What that tells us |
| --- | --- | --- | --- |
| One layer, one pass | 81% | About 190 | One look and one thought are too little for many numbers |
| One layer, two passes | 99.4% | 6 | A second pass repairs nearly all of that, with twice the work and not one weight more |
| Two different layers, our transformer of Part 2 | 99.6% | 4 | A second layer with its own weights is hardly better than a second pass |
| One layer, four passes | 99.8% | 2 | Two more passes still help a little |
| Four different layers | 99.9% | 1 | Here too, new weights add hardly anything |

**Is reading a number also a trail of clues?** In a way. Remember “twenty” in Part 2. In the first layer it found out which digits were done. Only then could it ask for the 7. With one pass, a model has to manage with one look.

### One pass too few, one too many

Now take the model that was trained with four passes. We can tell it to make fewer, or more. Here it writes 813,502. Each row is a new try, with that many passes for every word.

| How many passes it makes | What it writes (wrong words in bold) | What we see |
| --- | --- | --- |
| 1 | eight hundred **twenty** thousand **sept** | It starts well, then goes wrong. “Sept” is French for seven |
| 2 | eight hundred thirteen thousand five hundred **ten** | Only the last word is wrong |
| 3 to 7 | eight hundred thirteen thousand five hundred two | All of it is right |
| 8 | eight hundred **thirty three** thousand five hundred two | It is wrong again, with 833 in place of 813 |

With too few passes the work is half done, and the last step can’t read the result yet.

**Why does a pass too many spoil the answer?** Because the model has never practised it. In training, the result of the fourth pass always went to the last step. It never went into a fifth pass. So from the fifth pass on, the layer gets lists that it has never had to work with. For this number that goes well up to the seventh pass, and wrong at the eighth.

In [](#fig-rounds) the same model runs on your device. Three things to try:

- Give it 813502 with one pass, then three, then eight.
- Give it 427 in English. Two passes are enough, and eight do no harm.
- Give it 904817263544 with two passes, and then with three. The third one puts everything right.

<figure class="figure" id="fig-rounds" data-rnn-demo="loop">
<p class="small">The model reads</p>
<ol class="tape"><li>8</li><li>1</li><li>3</li><li>5</li><li>0</li><li>2</li><li class="tag">en</li></ol>
<p class="look">This is one example, with two passes. Trying your own number needs scripts.</p>
<div class="sheet"><p class="small">It writes</p><p class="words"><span class="word">eight</span> <span class="word">hundred</span> <span class="word">thirteen</span> <span class="word">thousand</span> <span class="word">five</span> <span class="word">hundred</span> <span class="word wrong">ten</span> <span class="word">.</span></p><p class="truth">The right answer is “eight hundred thirteen thousand five hundred two”.</p></div>
<figcaption>A model with one layer and 83,848 weights in all, running on your device. It was trained to make four passes. The shades on the digits show where it looked in its last pass. Try one, then three, then eight passes. One word too many turns all the rest coral.</figcaption>
</figure>

<details class="numbers"><summary>For the curious: three models, each with one to eight passes</summary>

[](#fig-used) has three models that read numbers aloud, with fewer and more passes than they were trained with. Each row is best at the number of passes it has practised.

Take the second row. Two passes give 99%. A third, which it has never practised, brings it down to 67%. With only one pass it gets 0%.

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

### Longer trails than in training

Has a loop learned how to follow a clue, or only the trails that it has practised? To find out, we trained two models on trails of one to four clues, and then gave them up to twelve. There are sixteen names and sixteen clues now. Every trail comes with new clues, so no model can learn them by heart.

- **Four layers.** All four always run, however long the trail is. So the last token also says how many clues to follow.
- **One layer, looped.** It makes one pass for each clue, and then it stops.

**Guess first.** Which one will do better with three clues? And what will happen with twelve?

[](#fig-far) has the results. (We come to its last row in a moment.) A blind guess among sixteen names is right about 6 times in 100.

<figure class="figure" id="fig-far" data-rnn="far">
<p class="chart-title">Trails followed to the right name, in %, by how many clues they have</p>
<div class="strips" style="--n:12;--name:9.5rem">
<div class="head"><p>Clues</p><div class="cells"><i>1</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i>7</i><i>8</i><i>9</i><i>10</i><i>11</i><i>12</i></div></div>
<div><p>Four layers</p><div class="cells" role="img" aria-label="Four layers. 1: 100%, 2: 100%, 3: 46%, 4: 13%, 5: 1%, 6: 1%, 7: 1%, 8: 2%, 9: 2%, 10: 0%, 11: 0%, 12: 2%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.460">46</i><i style="--v:0.129">13</i><i style="--v:0.012">1</i><i style="--v:0.006">1</i><i style="--v:0.011">1</i><i style="--v:0.022">2</i><i style="--v:0.016">2</i><i style="--v:0.004">0</i><i style="--v:0.005">0</i><i style="--v:0.022">2</i></div></div>
<div><p>One layer, looped</p><div class="cells" role="img" aria-label="One layer, looped. 1: 100%, 2: 100%, 3: 100%, 4: 100%, 5: 99.9%, 6: 99.7%, 7: 98%, 8: 92%, 9: 80%, 10: 64%, 11: 47%, 12: 32%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:0.999">99+</i><i style="--v:0.997">99+</i><i style="--v:0.980">98</i><i style="--v:0.924">92</i><i style="--v:0.795">80</i><i style="--v:0.637">64</i><i style="--v:0.471">47</i><i style="--v:0.323">32</i></div></div>
<div><p>One layer, writing down each name</p><div class="cells" role="img" aria-label="One layer, writing down each name. 1: 100%, 2: 100%, 3: 100%, 4: 100%, 5: 100%, 6: 100%, 7: 100%, 8: 100%, 9: 100%, 10: 100%, 11: 100%, 12: 100%"><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i><i style="--v:1.000">100</i></div></div>
</div>
<figcaption>In training no trail had more than four clues. A blind guess among the sixteen names gets about 6%. 4,000 trails for each length, the average of three runs.</figcaption>
</figure>

Here are some of its columns, one below the other:

| Clues on the trail | Trails the four layers got right | Trails the looped layer got right | What that tells us |
| --- | --- | --- | --- |
| 1 or 2 | 100% | 100% | Both can follow a short trail |
| 3 | 46% | 100% | The four layers fail more than half the time, although they have practised such trails |
| 4 | 13% | 100% | The loop can do everything that it has practised |
| 8 | 2% | 92% | Neither has practised this. The four layers have only four looks. The loop makes eight passes, and mostly gets there |
| 12 | 2% | 32% | The loop gets lost two times in three. That is still far better than a blind guess |

**How can 2% be worse than a blind guess?** Past four clues, the four layers mostly give a name from earlier on the trail. That name is always wrong. Someone who guesses blindly is at least right now and then.

**Was that a fair race?** Not quite. The four layers had three times the training, which should have helped them. But the loop had it easier in another way. It stops after the last clue. With three clues, the fourth layer still runs, and it must not spoil the answer.

So we also trained four layers that may stop after the last clue. In two of three runs they got every trail of three clues right, and in the other only 10 in 100. That is 70% on average, better than 46%. But the loop got them all in every run.

**Why would one layer do better than four?** Probably because it has to learn the move only once. Four layers have to learn the same move four times, each with its own weights.

**Why does the loop get lost in the end?** Because it hands on a list of numbers, and not a name. Each pass leaves small errors in that list, and the next pass starts from there. So they add up, as in the RNN’s note. After seven or eight passes, it takes one name for another more and more often.

**Why did the loop that reads numbers go wrong so much sooner?** With eight passes it gets only 28% right, and this one 92%. Perhaps that comes from how they practised. This one made one, two, three or four passes, so its result went sometimes to the last step and sometimes into another pass. The one that reads numbers always made exactly four. (In Part 5 we meet a test on larger models that fits this.)

### Thinking inside, thinking written down

The last row of [](#fig-far) is 100% everywhere, even with twelve clues. It is the same single layer as the loop, with the same weights. We only use it in another way:

1. It makes one pass and follows one clue, from fox to owl.
2. The last step picks the name, and the model *writes it down*: “owl”.
3. Everything else is thrown away. The model starts afresh with the same clues, and now the last token says “owl”.
4. So it goes on, until the last clue.

**Why does writing it down help so much?** Say that after a pass the list means “owl”, with a little “hen” mixed in. If the list goes straight into the next pass, the bit of “hen” goes along. But if the model has to write a name, it writes “owl”, and the “hen” is gone. The next step starts from a clean “owl”. (This helps the four layers as well. If they write down each name, they also get nearly every trail right.)

A chatbot does the same when it writes down its thinking before it answers. That is a **chain of thought**, and it is [a loop as well](https://arxiv.org/abs/2502.17416). What the model has written goes back in, and it reads on from there.

| | More passes inside the model | Thinking written down |
| --- | --- | --- |
| What the next step gets | Lists of numbers | Words |
| Can we read it? | Hardly. That [worries people who work on safety](https://www.transformernews.ai/p/what-is-neuralese-openai-astra-chain-of-thought-recurrent-depth), because they can’t check how it got to an answer | Yes |
| Do small errors add up? | Yes | No. A name is right or wrong, but a wrong one is carried on |
| What one more step costs | One more pass through the looped layers | At least one more word, so a run through the whole model |
| Our trails with twelve clues | 32% right | 100% right |

So each has its good side. A step inside the model is less work. A step that is written down is clean, and we can read it.

### More steps, but no new facts

**Does a loop make a model know more?** No. If you read a page again, you may understand it better. But the page doesn’t get longer. What a model knows is in its weights, and a loop adds none.

We tried this with a large model. [We gave a compressed copy of GLM-5.4 four passes instead of two](/posts/2026/glm-5-4-loop.html). Compressed means that every weight is stored less exactly, so that the model takes up less room.

| What we asked | Right with two passes | Right with four passes | What that tells us |
| --- | --- | --- | --- |
| Simple sums, with nothing written down first | 64% | 95% | More steps help when something has to be worked out |
| Questions about facts | 84% | 84% | More steps don’t bring new facts |

We added these passes after the training. If the extra passes are there while a model learns, facts can gain a little too. We come to that in Part 5.

**Didn’t passes that were never practised spoil the answer before?** In our small models they did. GLM-5.4 has also practised only two passes. But it has something that ours lack, a gate. Before each pass it sets a number between 0 and 1, like the gates of the LSTM. Only that much of what the pass finds is added to the list. On average the gate stood at 0.53 in the second pass, and at only about 0.2 in the third and the fourth. So an extra pass changes the list far less than the second one did. That may be why it does so little harm. Too many passes still do some: with eight, only 80% of the facts are right, and not 84%.

Not all of the gain on sums comes from the extra passes. Normally the model sets its gates for each token anew. If we set them by hand, the same two numbers for every token, two passes alone bring a third to a half of the gain. And an extra pass may repair some of the harm done by compressing, so the full model may gain less.

**Say it:** some new models send a text through the same part of themselves twice, like reading a page again. That gives them more steps to think, but no more weights to keep facts in.

<details class="qa"><summary>Start at hen and follow two clues of the first puzzle. What does the token hold after each pass, and why isn’t one pass enough?</summary><p>After the first pass it holds “fox”, and after the second “owl”. Before the first pass it knows only “hen”, so it can’t ask for the clue that starts with fox. That question needs the answer of the first look.</p></details>

## Now read a real one

Here is a real sentence, from [a post on X in July](https://x.com/elliotarledge/status/2072814573753975266). It lists what one program on a GPU does to write one word with a model from the Kimi family:

> KDA gated-delta state, MLA absorbed-latent attention with online softmax, MoE router + top-8 experts, RMSNorms, even the KV cache append

You know nearly all of this by now, some of it under another name. The model is [Kimi Linear](https://arxiv.org/abs/2510.26692), a smaller relative of Kimi K3.

Follow one new word through it, in the order of the sentence. In every layer the word first looks and then thinks, as in our own transformer. Each piece starts with our word, and then comes theirs.

### First the word looks

1. **The sheet with pigeonholes.** In three layers out of four, the word meets a sheet that stands for the whole text so far. First it lets all of it fade a little. Then it rubs out what the sheet says under its own label, and writes its contents there. Then it asks the sheet. They call this **KDA gated-delta state**. The “state” is the sheet. “Gated” is the fading, “delta” is the rubbing out, and KDA is Kimi Delta Attention.
2. **The look back at the cards.** In every fourth layer, the word looks back at all the words before it. Each of them has left only one short list on the pile, as in Part 3. From a short list, every head could make its own card. They call this **MLA absorbed-latent attention**. The L in MLA stands for “latent”, which means hidden: the cards are hidden in the short list. “Absorbed” is a trick, and we do it by hand below.
3. **The two counters.** Now the contents are mixed, and a high score counts for more. The program works like the person at the cinema exit. Each score is added to the counters as it comes along, and then forgotten. At the end the program divides. They call this **online softmax**. Softmax turns scores into shares, and “online” means counting while the people are still coming out.

**What is “absorbed”?** For thousands of old words, making cards from all the short lists is a lot of work. So the model changes the new word’s request instead, once, to fit the short lists.

Here it is with single numbers in place of lists, all made up. Three old words have left the short lists 3, 5 and 1. To make a label from a short list, we multiply it by 2. The request of the new word is 4.

| Short list of the old word | Make the label, then multiply by the request | Change the request to 4 × 2 = 8, then multiply |
| --- | --- | --- |
| 3 | 3 × 2 = 6, then 6 × 4 = 24 | 3 × 8 = 24 |
| 5 | 5 × 2 = 10, then 10 × 4 = 40 | 5 × 8 = 40 |
| 1 | 1 × 2 = 2, then 2 × 4 = 8 | 1 × 8 = 8 |

Both ways give the same scores, 24, 40 and 8. The first takes six multiplications. The second takes four, one for the request and one for each old word. With a thousand old words it is 2,000 against 1,001. The request has absorbed the “× 2”. It is the trick from the sheet: while we only multiply, the order is free.

**But don’t we still need the contents of all the old words?** Only their mix. We can mix the short lists first, and make the contents only once, from that mix. Say the words with the short lists 3 and 5 get half each, and the contents are the short list × 10 (made up again). One by one, the contents are 30 and 50, and the mix is 40. The other way, half of 3 and half of 5 make 4, and 4 × 10 = 40 too.

### Then it thinks

4. **The help desk.** The word comes to the entrance, and is sent to the 8 experts with the highest scores. What they answer is added to the word’s list of numbers. They call this **MoE router + top-8 experts**. MoE is the mixture of experts, and the router stands at the entrance.
5. **Numbers of the same size.** Only this one is new. Every layer adds something to the word’s list, so its numbers can get bigger and bigger. Between the steps they are scaled up or down, so that every layer gets them at the same size. They call this **RMSNorms**, and we do one by hand below. (Our own transformer has a close relative of it, called layer normalization.)
6. **One more on the pile.** The word leaves its own short list on the pile, ready for the next word. They call this **the KV cache append**. To append means to add at the end.

After the last layer, the last step picks the next word, and it all starts again.

**How do you bring every list to the same size?** Take the list [1, 7]. Multiply each number by itself, which gives 1 and 49. The average of these is 25, and the square root of 25 is 5. That is the size of the list. Divide by it, and you get [0.2, 1.4]. Now take [10, 70], ten times as big. Its size is 50, and again you get [0.2, 1.4]. RMS stands for root mean square: the root of the average of the squares.

So two different lists have become the same one. Only the pattern is left: in both, the second number is seven times the first. The size is gone, but only from a copy. The copy goes into the look or to the experts, and what they find is added to the word’s own list. That list isn’t scaled.

**Say it:** in this model, every new word looks at what was kept of the words before it and asks a few specialists. Then it leaves a small piece of itself for the next word.

<details class="qa"><summary>Which of the six pieces takes more and more memory while the text gets longer?</summary><p>Only the last one. In every fourth layer, each word leaves one more short list on the pile. The sheet always has the same size. The scores are forgotten once they are counted. And the experts are the same for every text.</p></details>

<details class="numbers"><summary>For the curious: the settings of Kimi K3, line by line</summary>

This is part of [its settings file](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json).

| In the file | What it says |
| --- | --- |
| `num_hidden_layers: 93` | 93 layers of look, think, add |
| `kda_layers: 1, 2, 3, 5, 6, 7, …` | 69 of them carry a sheet |
| `full_attn_layers: 4, 8, 12, …` | 24 look back at cards: every fourth, and the very last |
| `kv_lora_rank: 512`, `qk_rope_head_dim: 64` | In those 24, each token leaves one short list, in two parts: 512 + 64 = 576 numbers (MLA) |
| `num_experts: 896`, `num_experts_per_token: 16` | In every layer but the first, each token goes to 16 of 896 experts |

The “lora” in the fourth line is a trick that is also used to train a finished model a little further (fine-tuning): squeeze a long list into a short one, then stretch it again. Here it is part of the model from the start.

Its cache is now a sum you can do: 24 layers × 576 numbers × 2 bytes = 27,648 bytes for each token. That is 27 KiB, [the published figure](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k3/). (One KiB is 1,024 bytes. The 69 sheets come on top, but they don’t grow.)

</details>

<h2 class="bare">Fourth stop</h2>

Four parts done, one to go. You can now say what one sheet of fixed size saves and loses, what a loop is good for, and what each part of that sentence on X does. Try these out loud before you open them.

<details class="qa"><summary>What does one sheet save, compared with a pile of cards, and what does it lose?</summary><p>It stays the same size however long the text gets. So there is less to store and to fetch. But when it is full, things get mixed up. Rubbing out first keeps the newest right, and the older ones suffer.</p></details>
<details class="qa"><summary>A model stores 78 layers, and 106 layers run. How, and what is it good for?</summary><p>It sends the text through 28 of its layers twice. That gives it more steps, which helps when something has to be worked out. It adds no facts and saves no time.</p></details>
<details class="qa"><summary>In Kimi K3, 69 layers have a sheet and 24 have cards. Who decides where a word goes?</summary><p>Nobody. Every word goes through all 93 layers, and each layer adds what it found. Where a sheet was blurry, a later layer with cards can add the exact answer.</p></details>

<h2 class="bare part">Part 5: What a model of 2026 is made of</h2>

On 30 December 2026 Mert Ünsal, who trains models at Mistral AI, [wrote on X](https://x.com/mertunsal2020/status/2138183986405142843):

> It’s also good to remember that transformers today is not at all like the one in Attention is All you Need - in fact, we removed most of the global attention by now and %75 of layers are effectively RNNs, aka linear layers!

“Attention Is All You Need” is the paper of 2017 that introduced the transformer. So he says that the transformers of today no longer look like that one. He makes two claims:

1. **Most of the global attention is gone.** Global attention is what our transformer does: every word looks at the cards of all the words before it. He says that in most layers this no longer happens.
2. **75% of the layers are RNNs, more or less.** He means the layers with linear attention, from Part 4. Such a layer carries a sheet of fixed size. The sheet goes from word to word and is changed at each, like the note of an RNN.

**Why does he call them “linear layers”?** It is short for layers with linear attention. (In code, the name usually means something smaller: one round of multiplying and adding, like our tiny reader. He doesn’t mean that.)

You have already met a model that fits the second claim. In Kimi K3, 69 of the 93 layers have a sheet, and that is 74%.

One of the replies went further:

> 2026 transformers are basically 75% fast weight rnns + 25% sparse global attention and looped weight reuse + zero-FLOP lookup memory.

That is four ideas in one line. Here is a first translation. (The odd words in it, such as “fast weight” and “zero-FLOP”, we explain when we get to them.)

| What the reply says | What it means in our words | Have we met it? |
| --- | --- | --- |
| 75% fast weight RNNs | Three layers out of four carry a sheet | Yes, in Part 4 |
| 25% sparse global attention | The fourth has cards, but a word reads only some of them | The cards yes, the picking not yet |
| Looped weight reuse | The text goes through the same layers again | Yes, in Part 4 |
| Zero-FLOP lookup memory | The model looks something up in a table, without any arithmetic | Not yet |

We take the ideas one at a time, and check which of them are true. Then we read the reply again, word by word.

If you are coming back after a break: a **sheet** has a fixed size and is changed at every word. When it is full, old things get blurry. A **card** is made for every word and never changed, so the pile grows, but what is on it stays exact. A model has dozens of **layers**, and in each of them a word looks at one or the other.

**Guess first.** We went through the 43 models that one online gallery lists for the last three months of 2026. In how many of them do most of the layers carry a sheet? Write your guess down. The count is in [](#fig-share).

## Three sheets, then one pile

Why would a model want both, sheets and cards? Because each is good at what the other is bad at:

| | Does it grow with the text? | Can it give an old word back exactly? |
| --- | --- | --- |
| **Sheet** | No, it always has the same size | Not when it is full |
| **Pile of cards** | Yes, by one card for every word | Yes, because a card is never changed |

Say you have kept a diary for ten years. In your head you have a rough picture of those years. It doesn’t grow with every day, but the early years are blurry. In the diary every day is exact. But it gets thicker and thicker, and you have to leaf through it to find something.

So you use both. Someone asks when you were at the lake with Anna. Your head says: a summer, soon after we moved. Now you know where to look, and the diary gives you the day. Your head does the job of the sheet, and the diary the job of the pile of cards.

[Qwen4-35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/) is built like this. It came out in December 2026 and has 40 layers. (35B-A3B stands for 35 billion weights. The model has experts, so only about 3 billion of them work on each token. It also has a large table that this number leaves out. We come to it later.) The layers come in fours: three layers with a sheet, then one with cards. That happens ten times, so 30 layers have a sheet and 10 have cards.

[](#fig-hybrid) shows one group of four, first after 3 words and then after 12. Look at the top row, layer 4. Its 3 cards have become 12. The three sheets below it are as big as before.

<figure class="figure" id="fig-hybrid" data-draw="rnn/hybrid">
<figcaption>Four layers while a text gets longer. Qwen4 has ten such groups, one on top of the other. A model with 40 layers of the old kind would have the top row 40 times.</figcaption>
</figure>

How much memory does that save? We can work it out by hand.

### What the sheets take

First the units. In Part 3 we counted memory in bytes, and then in MB and GB, which go up in steps of 1,000. Here we use three units that go up in steps of 1,024, because these sums then come out even:

| Unit | How much it is | Roughly |
| --- | --- | --- |
| 1 KiB | 1,024 bytes | A thousand bytes |
| 1 MiB | 1,024 KiB | A million bytes |
| 1 GiB | 1,024 MiB | A billion bytes |

So a MiB is nearly the same as an MB, about 5% more.

Now the sheets, from small to large:

1. **One pigeonhole.** On our small sheet in Part 4 the contents of a word were one digit, so a pigeonhole held one number. Here the contents are a list of 128 numbers, so each pigeonhole holds 128 too.
2. **One sheet.** It has 128 pigeonholes, so 128 × 128 = 16,384 numbers. Each number takes 4 bytes. That makes 65,536 bytes, or 64 KiB.
3. **One layer.** To be exact, it has 32 sheets and not one, because each of its 32 heads carries its own. (Heads are the small looks that run side by side.) 32 × 64 KiB = 2,048 KiB, or 2 MiB.
4. **All 30 layers.** 30 × 2 MiB = 60 MiB.

That is about as much as fifteen photos on a phone. And an empty sheet is as big as a full one. So the sheets take 60 MiB before the first word, after ten words, and also after a million.

### What the cards take

1. **One card.** In each of the other 10 layers, every token leaves a card with 1,024 numbers. (To be exact, it leaves two smaller cards, which the heads share, as in Part 3. Each has a label of 256 numbers and contents of 256 numbers. That makes 512 on one card, and 1,024 on both.)
2. **In bytes.** On a card each number takes 2 bytes. 1,024 × 2 = 2,048 bytes, or 2 KiB.
3. **In all 10 layers.** 10 × 2 KiB = 20 KiB. That is what one token of the text adds.

At the start the pile is empty. After 1,000 tokens it takes about 20 MiB, and after 10,000 tokens about 195 MiB.

**Why 4 bytes on a sheet, and only 2 on a card?** With fewer bytes, a number is rounded more. A card is written once, so it is rounded once. A sheet is changed at every word, so small errors can pile up. That is probably the reason.

### Where the two meet

Does a mix of sheet layers and card layers always take less than cards in every layer? Let’s put the two side by side. The second row is the same model with cards in all 40 layers:

| The model | What it takes before the first word | What each token adds |
| --- | --- | --- |
| 30 layers with sheets, 10 with cards | 60 MiB | 10 × 2 KiB = 20 KiB |
| Cards in all 40 layers | Nothing | 40 × 2 KiB = 80 KiB |

Think of two runners. One has a head start, and the other is four times as fast. When does the fast one catch up?

1. With every token, the model with only cards adds 80 KiB and the mix adds 20 KiB. So the gap between them closes by 60 KiB.
2. The gap is 60 MiB at the start. That is 1,024 times 60 KiB, because one MiB is 1,024 KiB.
3. So it is closed after 1,024 tokens. There both take 80 MiB. (A thousand tokens are about 750 words, because some are only a piece of a word.)

Before this point the mix takes more. After it the mix takes less, and the longer the text, the more it saves. [](#table-memory) has both for texts of different lengths.

| Length of the text | Memory with 30 sheet layers and 10 card layers | Memory with cards in all 40 layers | What that tells us |
| --- | --- | --- | --- |
| 1,000 tokens | 80 MiB | 78 MiB | For a short text the mix saves nothing |
| 10,000 tokens | 255 MiB | 781 MiB | The mix takes about a third |
| 100,000 tokens | 2.0 GiB | 7.6 GiB | The mix takes a little more than a quarter |
| 1,000,000 tokens | 19.1 GiB | 76.3 GiB | The mix takes a quarter |

*Table: What one text takes in memory while the model works on it. We worked it out from [the model’s settings](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json). We left out the small extra labels for picking cards, which come up further down. Programs that run the model often store the cards with fewer bytes. {#table-memory .stack}*

Take the last row. With cards in all layers, one text of a million tokens needs 76.3 GiB, which is about 82 GB. That alone would more than fill one of the 80 GB GPUs from Part 3, and the weights need room too.

**So the mix grows as well?** Yes, but only a quarter as fast. In a long text the 60 MiB for the sheets hardly count any more. What is left is the pile of 10 layers in place of 40. That is why the mix takes a quarter in the end, and never less.

In [](#fig-mix) you can change the length of the text and the number of layers with cards. Three things to try:

- Set the text to 1,000 tokens and click through the numbers of layers. The total stays between 78 and 80 MiB, because we are close to the point where the two meet.
- Set the text to 1,000,000 tokens. With 10 layers of cards the total is 19.1 GiB. With 5 it is 9.6 GiB, and with 20 it is 38.2 GiB. In a long text, only the layers with cards count.
- Choose no layers with cards. Now the total is 80 MiB at every length.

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

### Why three to one

**If sheets never grow, why not only sheets?** Because a full sheet is blurry. In Part 4 we wrote 128 pairs onto a sheet with 64 pigeonholes, and asked for all of them. Depending on how we wrote them, only about half or three quarters of the digits came back. With a card for each pair, all of them did.

**How soon is a real sheet full?** One sheet of Qwen4 has 128 pigeonholes, so it has room for 128 labels that stay out of each other’s way. If every token writes something, that is a paragraph of about 100 words. The 30 layers have 30 × 32 = 960 such sheets. Even if each of them kept something else, there would be room for only 960 × 128 = 122,880 entries. A text of a million tokens has about eight times as many. By then the newest things are clear, and the old ones are blurry.

**Then why are 10 layers with cards enough?** Because every word goes through all 40 layers, and each adds what it found to the word’s own list of numbers. So it comes past the cards ten times on its way up. Where a sheet was blurry, the next layer with cards can add the exact answer.

A model that uses both is a **hybrid**.

**And why three to one?** There is no formula for it. The makers of [Kimi Linear](https://arxiv.org/abs/2510.26692) tried it:

1. They trained five small models with 16 layers each. The first has cards in all 16. In the others, more and more layers have a sheet instead.
2. Each model got texts that it had never seen. At every place it had to guess the next token.
3. They looked at the percentage that the model gave to the token that really came next. From all these percentages they made one score, which says how unsure the model was.

Say the model gives the right token 20%, which is 1 in 5. Someone who picks blindly among 5 tokens has the same chance to get it right. So we say that the model is as unsure as this person, and the score is 5. Less is better:

| What the model gives the right token | Score | Who would be just as unsure |
| --- | --- | --- |
| 100% | 1 | Someone who always knows what comes next. Nobody does, because a text can go on in more than one way |
| 50% | 2 | Someone who tosses a coin between 2 tokens |
| 20% | 5 | Someone who picks blindly among 5 tokens |
| 1 in 100,000 | 100,000 | Someone who knows nothing, and picks blindly among 100,000 tokens |

The score for a whole text is the average of the scores at all its tokens. (It is not the usual average. A 2 and an 8 give 4, because 2 × 8 = 4 × 4.) The usual name is **perplexity**. [](#table-ratio) has it for the five models.

| Layers with a sheet for each layer with cards | Layers with cards, of 16 | How unsure the model is about the next token |
| --- | --- | --- |
| None, all layers have cards | 16 | 5.77 |
| 1 | 8 | 5.66 |
| 3 | 4 | 5.65 |
| 7 | 2 | 5.70 |
| 15 | 1 | 5.82 |

*Table: Table 1 of the Kimi Linear paper, the score on texts kept out of training. Each row is one model, and the test is by the makers of the design. We worked out the middle column. {#table-ratio}*

Look at the row that starts with 3. This model has three layers with a sheet for each one with cards, so 12 and 4. With 5.65 it is as unsure as someone who picks blindly among five or six tokens. That is the best of the five, and even a little better than cards in every layer.

**Isn’t that a tiny difference?** Yes. Even the worst is only 3% behind the best. Why a mix with blurry sheets should do better at all isn’t clear. But it may be more than luck. The makers of [Mamba-2](https://arxiv.org/abs/2405.21060), another kind of sheet, tried the same. Their best model had cards in only 6 of its 48 layers, and it beat a transformer with nothing but cards. They think that cards are good for looking things up, and sheets for the rest. What counts for us is that in the table above, the sheets did no harm. With 4 layers of cards the model guesses as well as with 16, and its pile is a quarter of the size.

**Then why not seven to one?** That would halve the pile again. To us its 5.70 looks close to 5.65, but the makers call it “significantly worse”. One to one is about as good, 5.66, but keeps twice as many cards. So they chose three to one.

**Is it a law, then?** No. It is one test with small models, and it only asks how well they guess the next token. Other makers chose other mixes. In the chart further down, two models have seven layers with a sheet for each one with cards.

### Who asks, and who answers

Both kinds of layers add to the same list of numbers. But who does what? Nobody decides that. It comes out of training, so you have to look into a finished model to find out.

[A paper from November](https://arxiv.org/abs/2611.01909) took a few hybrids apart, to see which layer does what. (It is a preprint: other researchers haven’t reviewed it yet.) We follow one of them, Qwen3.5-9B, which has 32 layers in the same three-to-one pattern. It got a list of eight pairs, much like the one with Maya and Leo at the start of this post, and a question about one of them:

```text
elder=iron, carrot=red, cherry=steel, mango=wood, …
What is the value of mango?
```

Pairs like cherry and steel make no sense. So the model can’t know them from training, and has to find the answer in the list. After the question, the answer has already been begun: “The value of mango is”. So the next token has to be the value. Here is what the last token before this gap does on its way up. It isn’t “mango” itself, so it first has to find out what the question is about. We join it in the middle of the model, where most of the looking up happens:

1. **Three layers with a sheet,** the 17th to the 19th. Each of them adds what it found to the word’s list of numbers. After the third, the list says in its own way: I am looking for mango.
2. **A layer with cards,** the 20th. It makes its request from that list. The request fits the card of mango best.
3. **The answer.** “Wood” comes back from that card, and the model writes it.

**How can a blurry sheet know that the question is about mango?** Because “mango” was read only a moment ago. On a sheet that rubs out first, the newest things are the clearest, as in our test in Part 4. (This explanation is ours.)

**How do they know that it works like this?** They swapped one thing and watched what happened:

1. **First run.** They ask about carrot. At the last word, they keep a copy of what the three layers with a sheet have added. In its own way, it says: I am looking for carrot.
2. **Second run.** The list of pairs stays the same, and now the question is about mango.
3. **The swap.** At the last word, they take out what the three layers have added, and put in the copy from the first run.
4. **The rest runs as usual.** The layer with cards makes its request from the list it gets, and looks through its cards.

**Guess first.** The question is about mango. Does the model answer “wood” or “red”?

It answers “red”. [](#fig-asks) has the normal run at the top and the swapped one below.

<figure class="figure" id="fig-asks" data-draw="rnn/asks">
<figcaption>Four of the eight pairs, with the words of an example in the paper. Which two questions were swapped is our choice.</figcaption>
</figure>

Compare the two runs, line by line:

| | Normal run | Swapped run |
| --- | --- | --- |
| The list of pairs | Eight pairs | The same |
| The question | About mango | The same |
| What the three layers with a sheet add at the last word | “Looking for mango” | The copy, “looking for carrot” |
| The layer with cards | As trained | The same |
| The answer | wood | red |

They made 100 such swaps. In 99 of them, the model gave the answer to the *other* question. (Without a swap, it gets every one of these questions right.)

**What does that prove?** Only one line of the table was changed by hand, and the answer changed with it. So that line decides which card is fetched. If the layer with cards had worked out the question by itself, the answer would still be “wood”. But its own job, the looking up, went on as always. The wrong card came back, and it came back exactly.

It is as if someone had swapped the question in your head for another one. You open the diary at the wrong day, and read out correctly what it says there.

<details class="numbers"><summary>For the curious: what happens without the sheet layers</summary>

The researchers also wiped out what three sheet layers in a row add. They asked 100 questions each time.

- **Without the first three layers of the model,** only 1 answer in 100 was right. But without them nearly everything goes wrong, not only the looking up. On articles from Wikipedia the score from above, the perplexity, goes from 10.6 to 1,059. So the model is as unsure about the next token as someone who picks blindly among a thousand. All the layers above build on what these three add.
- **Without the three just before the layer with cards that does most of the fetching,** all 100 were still right. But the right word’s score was only half as far ahead of the others as before.

These last three are the ones that were swapped above. So when they say nothing, other layers can partly step in. When they say something wrong, the model follows them.

</details>

**Say it:** in a hybrid, most layers carry a sheet that never grows, and a few keep a card for every word. In the one that was taken apart, the layers with a sheet worked out what to ask, and a layer with cards looked up the answer.

<details class="qa"><summary>Qwen4 has read 10,000 tokens, and now it reads 10,000 more. What grows, and what doesn’t?</summary><p>The 30 layers with a sheet take 60 MiB before and after. The 10 layers with cards get a card for each new token, so their pile doubles, from about 195 to about 391 MiB.</p></details>

## Do all new models do this?

So is the post on X right, or does it only describe a few models? To find out, we counted.

### How we counted

The models come from [a gallery](https://sebastianraschka.com/llm-architecture-gallery/) that Sebastian Raschka keeps. It lists new models layer by layer, and 43 of them came out between October and December 2026. We did this for each of the 43:

1. **Open its page.** One line there says what the layers are. For Qwen4 it is “30 Gated DeltaNet + 10 QSA”.
2. **Sort the layers.** Gated DeltaNet is one of the names for a sheet, and QSA is a kind of attention with cards. So we have 30 layers with a sheet and 10 with cards.
3. **Work out the share.** 30 of 40 is 75%.

[](#fig-share) has the result. How close was your guess?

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
<figcaption>Counted on the gallery’s page for each model. The sheets go by the names Kimi Delta Attention, Gated DeltaNet, Gated DeltaProduct, Mamba-2 and Mamba-3. A few models also have layers with only a small network and no look back. We left those out. The gallery is one person’s choice, so other new models are missing.</figcaption>
</figure>

It is 15 of 43. That is 35 in 100, so about one model in three.

**What does that say about the 75%?** There are two different counts here. The 75% is about the layers inside one model. The 15 of 43 is about models. In those 15, the 75% is about right: they go from 74% to 88%. In the other 28 it is zero, and there is nothing in between. So it is a choice. Some makers take it, and others don’t.

**Are there more and more of them?** Here are the three months:

| Month of 2026 | New models in the gallery | Of these, models with mostly sheets |
| --- | --- | --- |
| October | 13 | 2 |
| November | 13 | 5 |
| December | 17 | 8 |

It looks like that. But three months are few, and some makers are in the list twice or three times.

### Four ways to look back

What do the other 28 do about the growing pile? Most of them keep less, or read less. Think of the diary again. Every evening someone asks you something about your life, and there are four ways to answer:

1. **Full attention.** You keep the whole diary, and read all of it every evening.
2. **Sliding window.** You keep only the pages of the last few weeks, and throw the older ones away.
3. **Sparse attention.** You keep the whole diary, but a helper first picks a few pages for you. You read only those.
4. **Linear attention.** You have no diary. You answer from what is in your head.

Now the same four in a model. A page is a card, and your head is the sheet. [](#table-looks) says what a layer keeps, and how much of it one word reads.

| Way of looking back | What the layer keeps | What one word reads | For example |
| --- | --- | --- | --- |
| **Full attention** | A card for every word | All the cards | The transformer of 2017, and 13 of the 52 layers in Muse Glimmer 1.5, a model from Meta |
| **Sliding window**, as in Part 1, but with cards | The newest cards | The newest cards, for example 2,048 | The other 39 layers in Muse Glimmer 1.5 |
| **Sparse attention** | A card for every word | A selection. A small part of the model picks the cards first, for example 2,048 of them | GLM-5.4, and the 10 card layers in Qwen4 |
| **Linear attention** | One sheet | The whole sheet | 30 of the 40 layers in Qwen4 |

*Table: Four ways to look back. {#table-looks .stack}*

Take the second row. In 39 of its 52 layers, Muse Glimmer 1.5 keeps only the cards of the newest 2,048 tokens. When a new card comes, the oldest one goes. So in these layers the pile stops growing.

**Isn’t an old word lost, then?** In those layers it is. But in the other 13 layers of this model, every card is kept and read. So the word can still be found there.

**And how does sparse attention know which cards to pick?** It can’t read them all to find out, because then nothing would be saved. In Qwen4 there are small extra labels, only for picking. Four tokens in a row share one, and it has only 128 numbers. (A card there has 1,024.) A small part of the model goes through all the small labels, and picks the 512 groups of four that fit best. That makes 2,048 cards. Then only the small labels and the picked cards have to come through the narrow door of the GPU. For a text of a million tokens that is 250,000 × 128 + 2,048 × 1,024, so about 34 million numbers in such a layer. Without the picking it would be 1,024 million. The pile still grows, but each word reads only a part of it. And if the card that was needed isn’t picked, the word has to do without it in that layer.

Back to the 28 models without a sheet:

- **18 have a sliding window** in some of their layers.
- **12 have sparse attention** in some or all of their layers. Five of these have a window too, so together that makes 25 models.
- **The last three have neither.** As far as their pages say, a word reads all the cards in every layer. (They only make the pile smaller, by letting a group of heads share a card, as in Part 3.)

### Is the global attention gone?

Now the other claim in the post on X: “we removed most of the global attention”. **Global attention** is the first row of the table, where a word reads every card. We counted how many layers still do that:

| In how many of its layers a word reads every card | How many of the 43 models |
| --- | --- |
| In at most a quarter of them | 36 |
| In more than a quarter, up to a third | 4 |
| In all of them, as in 2017 | 3 |

Read the first row: in 36 of the 43 models, a word reads every card in at most one layer out of four. So this claim is true for most of the new models, also for those without a sheet.

<details class="numbers"><summary>For the curious: the models that are hard to count</summary>

- **Two of the 43 have layers that read everything, but squeezed:** 128 tokens to one card. We didn’t count those as reading every card.
- **LFM3, one of the 36, also has 13 layers with neither a sheet nor cards.** They only mix each word with the few right before it. Without these layers, 6 of its 11 layers read every card.
- **Three of the 15 models with sheets have layers with cards that we know little about.** Their pages don’t say if a word reads every card there. Either way, these models belong to the 36.

</details>

### Will everybody do it?

Nobody knows, and there are reasons against it. In 2025 one maker went the other way. [MiniMax](https://www.lmsys.org/blog/2025-11-04-miminmax-m2/) had built a hybrid, and for its next model went back to full attention in every layer. Here are two of their reasons:

1. **Questions with several steps.** In the usual tests, their small hybrids did as well as models with only cards. But larger hybrids fell behind on questions that need several steps, each building on the last. (Think of the trail from fox to owl to bee.) They give no numbers for that.
2. **Practical trouble.** For example, a sheet suffers more than cards do when its numbers are rounded to save memory.

So a sheet saves memory in long texts, but it isn’t the only way to do that, and it brings troubles of its own.

**Say it:** “75% of the layers are RNNs” is true for about a third of the new models, and not at all for the rest. What most of them share: only a few of the layers still read every card.

<details class="qa"><summary>A model has 40 layers: 30 with a sliding window and 10 with full attention. Which half of the post on X is true for it?</summary><p>The half about global attention. Only 10 of its 40 layers still read every card. But it has no sheet, so none of its layers is an RNN. A window keeps the newest cards as they are, and a sheet keeps a little of everything.</p></details>

## A phrase book beside the model

Read this: “New York”.

You didn’t think of something new, and then of York. You thought of a city, at once.

A transformer reads two tokens there, and the embedding of “York” only says “I am York”. So its layers have to work out what the two mean together. They do this again each time the name comes up, in every text.

A traveller has a phrase book for this: look up a few words, and get what they mean together. Why not give one to the model?

You know a table like that. In Part 1 the first step looked up every token in a table, with one list of numbers for each. Now the model gets a second table, for two tokens in a row. Each list in it is called a **row**. The row for “New York” might say: a city, in America. (We made that up. A real row is a list of numbers that no person can read.)

**Who fills in the rows?** Training does, because they are weights like all the others. A row starts out random. Each time the model reads “New York” in training, it uses that row. If it then gets a word wrong, the row gets its share of the blame and is nudged. After many texts, the row holds something that helps.

### Too many pairs

**Guess first.** Say a model knows 100,000 different tokens. How many rows does the table need, if every pair of tokens gets its own?

Any of the 100,000 can come first, and any of the 100,000 can follow. That makes 100,000 × 100,000 = 10 billion rows. And each row is a long list. Say it has 1,000 numbers. Then the table holds 10,000 billion numbers, about 15 times as many as all the 671 billion weights of DeepSeek-V3. And most of its rows would hardly ever be used. Who writes “York seventeen”?

So real tables have far fewer rows, and no row belongs to one pair. The rows are only numbered: row 0, row 1, row 2 and so on. A fixed rule says which row a pair gets. People choose this rule when they build the model, and training never changes it.

### The rule, by hand

Here is a tiny table with ten rows, from 0 to 9. The model has just read “New York”, and [](#fig-lookup) shows what happens next. (All the numbers are made up, and so is the rule.)

1. **Take the last two tokens.** In the model’s list of tokens, each one has a fixed number. Say “New” is 31 and “York” is 4.
2. **Turn them into a row.** Our rule is: 7 × the first, plus the second. 7 × 31 + 4 = 221. But there are only the rows 0 to 9, so we keep the last digit and drop the rest. It is a 1, so the pair gets row 1. (The usual name for such a rule is a **hash**.)
3. **Fetch the row.** With cards, a request would now be compared with every label. Here nothing is compared. The same two tokens always lead to the same row.
4. **Ask the gate.** A gate is a number between 0 and 1 that says how much gets through, as in the LSTM. The model works it out from two things: the row, and what “York” holds at this moment. (The LSTM had gates for every slot of its note. Here one number counts for the whole row.)
5. **Add that much of the row** to the list of “York”.

<figure class="figure" id="fig-lookup" data-draw="rnn/lookup">
<figcaption>A made-up table with ten rows. Real rows are longer, and there are millions of them.</figcaption>
</figure>

Here are steps 4 and 5 in numbers. Say that every list has only three of them, and pretend that the first one stands for “city”. “York” holds [1, 2, 0], row 1 is [4, −2, 6], and the gate is 0.5. Half of the row is [2, −1, 3]. We add it, and “York” now holds [3, 1, 3]. Its first number went from 1 to 3, so it says “city” more clearly than before. With the gate at 0, nothing of the row would go in. With the gate at 1, all of it would. The weights that work out the gate are found in training, as in the LSTM.

**Why 7 times the first?** So that the order counts. “York New” isn’t “New York”. With our rule it gets 7 × 4 + 31 = 59, so row 9. If we only added the two numbers, both would get 35, and the same row.

**Why does “York” get the row, and not “New”?** When the model reads “New”, it doesn’t know yet what follows. It could be “New Zealand”. Only at “York” are both tokens there.

In Qwen4 all this happens once for each token, at the second of the 40 layers. By then the first layer has brought in something from the words before, so the gate has something to go by. Often the last two tokens mean nothing special together, as in “York is”. They get a row all the same, but the gate can stay low.

### Two pairs in one row

**Guess first.** Say “green” is 30 and “boat” is 1. Which row does “green boat” get?

7 × 30 + 1 = 211, so it is row 1 again. Two pairs that have nothing to do with each other now share one list of numbers. (That is called a **collision**.)

**So what does row 1 say?** A bit of both. “New York” nudges it towards a city. “Green boat” nudges it towards something that floats. So it fits neither of them well. And with far more pairs than rows, this has to happen.

Two things help. The first is the gate. If a row is of little use to “boat”, the gate can stay low. At 0.1 only [0.4, −0.2, 0.6] of row 1 would be added, so “boat” would hardly turn into a city.

The second is to fetch more than one row, each with a different rule. Say our second rule is: the first, plus 8 × the second. Again only the last digit counts.

| The pair | What the first rule gives | What the second rule gives | The rows it gets |
| --- | --- | --- | --- |
| “New York”, 31 and 4 | 7 × 31 + 4 = 221, so row 1 | 31 + 8 × 4 = 63, so row 3 | 1 and 3 |
| “Green boat”, 30 and 1 | 7 × 30 + 1 = 211, so row 1 | 30 + 8 × 1 = 38, so row 8 | 1 and 8 |

Read the last column. The two pairs still share row 1. But “New York” also gets row 3, and “green boat” gets row 8. The rows of a pair are laid end to end, so the two pairs get different lists now. What row 1 can’t say, the other row can. (Two rows make a longer list than the one “York” holds. So weights first turn them into a list of the right length, and then it can be added.)

**Can’t rows 3 and 8 be shared as well?** They are. Even in a real table, every row is shared by many pairs. But with a huge table and many rules, two pairs that share one row will hardly ever share the others too. Qwen4 has 10 million rows, and each token fetches 16 of them: eight for the last two tokens, and eight for the last three. So the model can look up “New York City” as well.

### A row, a card and an embedding

You have now met three kinds of lists that a word can use. They are easy to mix up.

| | Embedding | Row in the phrase book | Card |
| --- | --- | --- | --- |
| What it is about | One token, “York” | The last two or three tokens together, “New York” | One word in this text |
| When it is written | In training | In training | While the model reads the text |
| Is it the same in every text? | Yes | Yes | No |
| How the model finds it | By the number of the token | With a rule, from the numbers of the tokens | By comparing a request with the labels |

Read the second line from left to right. The embedding and the row were both filled in during training. The card is written only now, while the model reads your text.

### Where the table lives

The table is big. Qwen4 comes in a copy with about one byte for each weight, and not two as in Part 3. This copy takes 60.2 GB, and 20.5 GB of that is the phrase book. That is about a third. In Part 3, all the weights waited in the store, the large memory of the GPU. Does the phrase book have to be there too?

No. A token needs only 16 of the 10 million rows. So the table can wait outside the GPU, in the computer’s ordinary memory. That is slower, but much larger. Only the 16 rows go across.

**Why not do the same with the experts?** Because a token needs far more from them. One expert of Qwen4 has about 3 million weights, and a token needs nine in each of the 40 layers: eight that the router picks, and one that helps every token. Together that makes over a billion weights. One row has about 2,000 numbers, so 16 rows are only about 33,000. Also, nobody knows which experts it will be before the router has picked. For a row, the rule needs nothing but the tokens. So the rows can be fetched early, while the GPU is busy with something else.

Such tables are an old idea. Their usual name is **n-gram table**. An n-gram is a group of n tokens that follow each other, so “New York” is a 2-gram. Under the name [Engram](https://arxiv.org/abs/2601.07372), DeepSeek brought them to large models in January 2026. With a table of 100 billion numbers in ordinary memory, they report that the model takes less than 3% longer.

### Does it help?

DeepSeek trained two models. Both have equally many weights, and both do equally many sums for each token. They differ in one thing: the second has a phrase book in place of some of its experts. So if it does better, it isn’t because it is bigger or works more. These are two of the tests:

| The test | Right without the table | Right with the table | What the table adds |
| --- | --- | --- | --- |
| Hard puzzles, for example who holds which ball after several swaps | 50.9 in 100 | 55.9 in 100 | 5 more right answers in every 100 |
| School science | 70.1 in 100 | 73.8 in 100 | Nearly 4 more in every 100 |

In both tests a blind guess would get about 25 in 100. Against that, a gain of 4 or 5 isn’t huge. But it takes no extra weights and no extra sums. (This is DeepSeek’s own test, in a preprint. We took the scores from [a summary of the paper](https://www.marktechpost.com/2026/01/14/deepseek-ai-researchers-introduce-engram-a-conditional-memory-axis-for-sparse-llms/).)

**Why would a phrase book help with puzzles?** DeepSeek’s explanation: the first layers no longer have to work out what such tokens mean together. So more of the layers are left for the puzzle.

What is stored in the table? To find out, they switched it off in a finished model. According to the same summary, this is what was left:

| The questions | How much of its score the model kept | What that tells us |
| --- | --- | --- |
| Trivia, where you have to know a fact | About 29% | Many facts were in the table |
| About a text that it has in front of it | 81% to 93%, depending on the test | It can still find an answer that is in the text |

**Does 29% mean 29 right answers in 100?** No. It is the part that is left of the score it had before. Say it had 50 right in 100. (We made that up.) Then 29% of that is between 14 and 15.

So it seems that much of what this model knows is stored in its table. But it doesn’t follow that a model without a table knows less. This one learned with a table, so it could leave the facts there.

### Does it really take zero FLOPs?

The reply on X calls this “zero-FLOP lookup memory”. A **FLOP** is one sum with decimal numbers, for example 0.5 × 0.98 or 0.49 + 0.54. (It is short for floating-point operation. Floating point is the way a computer writes decimal numbers.) The work of a model is usually counted in FLOPs. So how many FLOPs does a phrase book take?

1. **Finding the rows** takes none. The rule works with whole numbers, as in 7 × 31 + 4.
2. **Fetching them** takes none. The numbers are only moved.
3. **Using them** takes some. The 16 rows have to be turned into one list of the right length, and the gate has to be worked out. These are sums with decimal numbers.

So it is nearly zero, but not quite.

**Say it:** some models have a phrase book. The last two or three words say which row to fetch, and the row says what they mean together. So the layers don’t have to work that out every time.

<details class="qa"><summary>“New York” and “green boat” share row 1. How can the model still tell them apart?</summary><p>It fetches more than one row for each, and every row is found with another rule. In our example the second rule sends “New York” to row 3 and “green boat” to row 8. So the two end up with different lists. And if the rows don’t help, the gate lets little of them through.</p></details>

## Now read the reply on X

You have met all the parts now. Here is the reply once more:

> 2026 transformers are basically 75% fast weight rnns + 25% sparse global attention and looped weight reuse + zero-FLOP lookup memory.

### The four phrases in plain words

1. **“75% fast weight RNNs”.** Three of every four layers have a sheet. It goes from word to word and never grows, like the note of an RNN.
2. **“25% sparse global attention”.** The other layers have cards. A card from anywhere in the text can be picked, even the very first. But a word reads only the ones that were picked.
3. **“Looped weight reuse”.** The text goes through the same layers more than once.
4. **“Zero-FLOP lookup memory”.** This is the phrase book.

**What does a sheet have to do with weights?** It is used like them. A layer multiplies the numbers of a list by its weights, and adds up. When a request asks the sheet, the same happens with the numbers on the sheet. In Part 4 the request [1, 0] met the sheet [4, 2], and 1 × 4 + 0 × 2 gave 4. But a model’s own weights are slow: they change only in training. The numbers on a sheet change with every word. So they are called **fast weights**.

The name is from the 1980s. In the early 1990s Jürgen Schmidhuber built networks that learn to write such weights. [A paper from 2021](https://arxiv.org/abs/2102.11174), of which he is an author, showed that linear attention does nearly the same sums.

**How can attention be global and sparse at once?** “Global” says where a word may look: everywhere in the text. “Sparse” says how much it reads there: only a little. In Qwen4 a word reads at most 2,048 cards in such a layer. In a text of a million tokens, that is about one card in 500, but it can be any of them. (In the first post on X, “global” meant more: that a word reads every card.)

### Which models have them?

[](#table-parts) looks for each of the four in eleven of the 43 new models from the gallery. We chose them so that you see many different mixes. The last line counts all 43.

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
<figcaption>What the gallery’s page for each model says. A dash means that the page doesn’t mention it, so the real numbers in the last line may be higher. “Yes” under “Reads only picked cards” means in at least some of its layers, for example in 21 of the 43 layers of INTELLECT-4. Sage has cards too, but its page doesn’t say whether a word reads all of them.</figcaption>
</figure>

Let’s read two rows aloud.

- **Nemotron 3.5 Super VL.** “Yes” under “Mostly sheets”: of the 48 layers that look back, 40 have a sheet. The other 8 have cards, and there a word reads all of them. So the next column has a dash. Its page mentions no loop and no phrase book.
- **Qwen4-35B-A3B.** “Yes”, because 30 of its 40 layers have a sheet. “Yes” again, because in the other 10 a word reads only picked cards. Its page mentions no loop. And the last “yes” is the table with the 10 million rows.

**Muse Glimmer has four dashes. So how does it look back?** With cards alone. In 39 of its 52 layers a word reads the newest ones, through a sliding window. In the other 13 it reads all of them.

Now the last line. 15 of the 43 have mostly sheets, which is about one in three. In 18, a word reads only picked cards, at least in some layers. That is fewer than half. Six have a phrase book, and only four have a loop. So each of the four ideas is real, but none of them is in most of the models.

**And all of them together?** Only six of the 43 clearly have the first two: mostly sheets, and picked cards in the rest. None has all four. Qwen4 comes closest, with three. And for 14 of them, the gallery lists none of the four. So the reply on X doesn’t describe a usual model of 2026. It adds up the parts that a maker can choose from today.

### Is it still a transformer?

Think of the car from Part 2. The engine is how a model remembers, and the rest of the car is everything else.

The rest of the car is still there. These models still look, think and add, over and over. What has changed most since 2017 is the engine: how a word looks back. In 2017 it read every card, in every layer. Today it may read only the newest cards, or a few that were picked, or a sheet.

But all 43 keep cards in at least some of their layers. So we still call them transformers, with a new way of looking back.

**Say it:** the reply on X names four real ideas, and there are new models for each of them. But none of the 43 that we looked at has all four.

<details class="qa"><summary>Somebody reads the reply on X and says: “So GLM-5.4 is 75% fast weight RNNs.” What does <a href="#table-parts">the table</a> say?</summary><p>That it isn’t. GLM-5.4 has a dash under “Mostly sheets”. It has cards, and a word reads only the ones that were picked. What it does have is a loop: the text goes through some of its layers twice.</p></details>

<details class="numbers"><summary>For the curious: does the thinking take two thirds of the work?</summary>

The reply on X goes on to say that one part is left as it was in 2017: the small network of the “think” step, with about two thirds of all the sums. Is that so? We counted the multiplications for one token, from the settings of two models. Each number in the first three rows is for one layer.

| | Qwen3.5-4B, one network in each layer | Qwen4-35B-A3B, nine experts at work in each layer |
| --- | --- | --- |
| Think, in each layer | 71 million | 29 million |
| Look at a sheet | 44 million | 36 million |
| Look at cards | 45 million, after 1,000 tokens | 44 million, with 2,048 cards picked |
| Share of the thinking, in all layers | 61% | 43% |

You can check the last number. Qwen4 thinks in all 40 layers, and 40 × 29 is 1,160 million. It looks at a sheet in 30 of them, and 30 × 36 is 1,080. It looks at cards in 10, and 10 × 44 is 440. Together that is 2,680 million, and 1,160 is 43% of it.

So two thirds is about right for a model with one network in each layer, as long as the text is short. (After 10,000 tokens it is 53%, because looking at the cards takes more.) For the one with experts it is too much.

We counted every weight that a token uses once, and the work on the sheets and cards. We left out small things, such as picking the cards. We also left out one thing in Qwen4 that isn’t so small. Each of its tokens carries four lists of numbers instead of one, and they are blended into one before every look and every think step. (Further on in this part we open a model that does this too.) The blending takes about 340 million multiplications more for each token. With them, the 43% would be about 38%.

</details>

## Now read a giant

One day after Mert Ünsal’s post, on 31 December, a young company called River AI [wrote on X](https://x.com/river_ai_inc/status/2138699333369495631) that it had made

> a 2.66T-parameter open-weight model (52.8B active, 1M context) that we pretrained from scratch

Its name is River-1-Base. The line is short, but every piece of it says something:

| On X it says | That means |
| --- | --- |
| 2.66T-parameter | A parameter is a weight. T stands for a trillion, which is a thousand billion. So the model stores 2,660 billion weights, four times as many as DeepSeek-V3 in Part 3 |
| open-weight | Everyone may download these weights |
| 52.8B active | B stands for a billion. Of all the weights, 52.8 billion work on a token. These are the two sizes from Part 3: stored, and used for each token |
| 1M context | Its context window, the longest text that it can take in, is a million tokens |
| pretrained | It has learned to guess the next token, from a huge amount of text. That is the first step of training. A chat model gets a second step, which we come to at the end of this part |
| from scratch | They began with random weights, and not with somebody else’s model |

The company was started in 2026 by [Igor Babuschkin](https://x.com/ibab), who had helped to found xAI and had worked at OpenAI and Google DeepMind before that. Four people built the model in about 60 days, River says. [Their article](https://river.ai/river-1-base) explains how. It is written for specialists. But you have met nearly all the big parts of this model in this post, so let’s read it.

**Guess first.** Of every 100 weights in River-1-Base, how many work on one token?

Two. (52.8 of 2,660 billion is 2%.) The other 98 wait. Where are they, and why does the model have them at all? Let’s follow one token through the model and look.

### One token in 62 layers

[](#fig-river) has all 62 layers side by side, and each bar is one layer. The token goes through them from left to right. In each it does what you know from Part 2: it looks back, it thinks, and it adds what it found.

<figure class="figure" id="fig-river" data-draw="rnn/river">
<figcaption>River-1-Base, drawn from <a href="https://huggingface.co/riverai-org/River-1-Base/blob/main/config.json">its settings file</a>. A tall bar is a layer where a token sees the whole text, a short one a layer where it sees only the newest part.</figcaption>
</figure>

Say the text is “she lives in New York”, and we follow the token “York”.

1. **It uses a phrase book, twice.** That is the table from two sections ago, where the last few tokens lead to a row that training has filled in. River-1-Base has two such books, with 733 million rows each. One is for the second layer, the other for the 31st. Each time, the last two, three and four tokens (“New York”, “in New York”, “lives in New York”) say which 24 rows to fetch. (That is probably eight for each, as in Qwen4.) So “York” gets 2 × 24 = 48 rows. A row has 160 weights, and 48 × 160 = 7,680. That is all it uses of the 235 billion weights in the two books. They are so big that they wait in the computer’s ordinary memory.
2. **It looks back, but mostly not far.** In 46 layers it sees only the cards of the newest 2,048 tokens, about 1,500 words. Older cards are thrown away. That is a sliding window, like the four tokens in Part 1, but with cards. In every fourth layer, and in the last, it sees the whole text, back to the first token. The 4th, the 8th and so on up to the 60th make 15 layers, and the 62nd is the 16th.
3. **It leaves something for later.** In those 16 layers nothing is ever thrown away, so big cards would pile up. That is why “York” leaves only one short list in each of them, as in Part 3. When a later token looks back, the cards are made from this list. It has 512 numbers, each rounded to one byte. One byte has little room, so another 64 bytes say what to multiply the numbers by. That makes 576 bytes, and in all 16 layers 16 × 576 = 9,216 bytes. (In DeepSeek-V3 the short list had 576 numbers, of 2 bytes each. That both are 576 is chance.)
4. **It goes to the help desk, in every layer.** These are the experts. The router at the entrance picks 16 of 1,536 for “York”. Two more help every token, so they can learn what all tokens need.

Steps 1 and 4 tell us where the other 98 of every 100 weights are:

| Where the weights are | How many are stored | How many work on “York” |
| --- | --- | --- |
| In the experts that the router picks from | 2,400 billion | 25 billion, because it picks 1 expert in 96 |
| In the two phrase books | 235 billion | 7,680, which is next to nothing |
| Everywhere else, for example in the looks and in the two experts that always help | About 30 billion | About 28 billion, so nearly all of them |
| The whole model | 2,660 billion | 52.8 billion |

Read the first row. 1,536 ÷ 16 = 96, and 2,400 ÷ 96 = 25. So 2,375 billion weights belong to experts that were not picked this time. That is where most of the 98 wait. The others are in the rows that “York” didn’t look up. (These are our sums. The numbers are rounded, so what is stored adds up to a little more than 2,660.)

### What a million tokens take

River-1-Base can read a million tokens, and each of them leaves something. How much memory is that?

| What is kept | The sum | Memory for a million tokens |
| --- | --- | --- |
| The short lists in the 16 layers that see everything | 1,000,000 × 9,216 bytes | 8.6 GiB |
| The cards in the 46 window layers, 4 KiB for each token in each layer (16 cards with 256 numbers each) | 46 × 2,048 × 4 KiB, because only the newest 2,048 tokens are kept | 368 MiB, which is less than half a GiB |
| Both together | | About 9 GiB |

(A GiB is a little more than a billion bytes. Here too, each number on a card takes one byte.)

**Is that a lot?** Not for such a big model. For the small Qwen4, [](#table-memory) has 19.1 GiB, but we counted two bytes for each number there. With one byte, it would need about as much as this giant.

**How can a giant need no more than a small model?** Because this is the memory for the text, and the number of weights has nothing to do with it. What counts is how much the layers keep of each word. And both models are built three to one: three layers that stop growing, then one that keeps everything. In Qwen4 the three have sheets. In River-1-Base they have windows.

**Is a window the same as a sheet, then?** No. They do the same job here, because both stop growing. But a sheet keeps a little of every word, and gets blurry. A window keeps the newest words exactly, and nothing of the older ones.

So River-1-Base has no sheet at all. What about the other ideas in the reply on X?

| Idea in the reply on X | Does River-1-Base have it? |
| --- | --- |
| Most layers carry a sheet | No. Most of its layers have a window |
| A word reads only the cards that were picked for it | No. Only a quarter of its layers look at the whole text, but there a word reads every card |
| The same layers are used again | River mentions no loop |
| A phrase book | Yes, two |

So it has one of the four ideas. (We had counted our 43 models before it came out. It would be number 44, and one more without a sheet.)

### Why store experts that nobody asks?

In each layer, the router sends “York” to 16 of 1,536 experts. The other 1,520 have nothing to do. Couldn’t we leave some of them out, and save the memory?

For “York” alone we could. But then comes the next token, and it may need others.

**Guess first.** Every token goes to only 16 experts. After how many tokens have two thirds of all 1,536 been needed?

[](#fig-desk) shows the experts of one layer, a small square for each. Send some tokens through, and watch how many have had a turn.

<figure class="figure" id="fig-desk" data-demo="desk">
<p class="chart-title">The experts of one layer, after 1 token</p>
<svg viewBox="0 0 64 24" role="img" aria-label="1,536 small squares, one for each expert of a layer. 16 of them stand out, because they work on the token."><defs><pattern id="desk-cell" width="1" height="1" patternUnits="userSpaceOnUse"><rect class="idle" x="0.1" y="0.1" width="0.8" height="0.8"/></pattern></defs><rect width="64" height="24" fill="url(#desk-cell)"/><path class="busy" d="M17.1 0.1h.8v.8h-.8zM31.1 1.1h.8v.8h-.8zM28.1 23.1h.8v.8h-.8zM49.1 16.1h.8v.8h-.8zM32.1 12.1h.8v.8h-.8zM46.1 9.1h.8v.8h-.8zM12.1 11.1h.8v.8h-.8zM48.1 5.1h.8v.8h-.8zM17.1 13.1h.8v.8h-.8zM33.1 17.1h.8v.8h-.8zM12.1 6.1h.8v.8h-.8zM47.1 3.1h.8v.8h-.8zM21.1 18.1h.8v.8h-.8zM28.1 12.1h.8v.8h-.8zM46.1 4.1h.8v.8h-.8zM53.1 8.1h.8v.8h-.8z"/><path class="past" d=""/></svg>
<p class="key"><span><i class="busy"></i>Work on this token: <b>16</b></span> <span><i class="past"></i>Needed so far, of 1,536: <b>16</b></span></p>
<figcaption>Here the 16 are picked at random. In the real model the router chooses them.</figcaption>
</figure>

With these random picks, 1,012 of the 1,536 have been needed after 101 tokens. That is about two thirds, and 101 tokens are only a handful of sentences. (If nobody were picked twice, 64 tokens would be enough, because 64 × 16 = 1,024. But some are picked again before others have had a turn.) After 500 tokens it is nearly all of them.

In the real model some are asked more often than others, so it may take longer. But nobody knows beforehand which ones the next token will need. So they all have to be ready, as at the help desk. A giant like this saves sums, not memory.

**What is gained, then?** Room to learn, as in Part 3: 2,660 billion weights to keep things in, for the sums of 52.8 billion.

**Say it:** River-1-Base can be so big because only two of every 100 weights work on a token. The rest wait in the experts and the phrase books. It has no sheet, so not every new model is part RNN.

<details class="qa"><summary>River-1-Base stores four times as many weights as DeepSeek-V3. Does a token also take four times as many sums?</summary><p>No. Sums depend on the weights that work on a token. That is 52.8 billion here and 37 billion in DeepSeek-V3, so it is less than one and a half times as many. What does grow by four is the number of weights that have to be stored, because the next token may need any expert.</p></details>

## Open one layer of the giant

So far we have walked past the parts. Now let’s open one layer. [](#fig-river-original) is from River’s article. It shows the **architecture**, the plan of how the parts fit together.

![River’s own drawing of River-1-Base, with many small boxes. On the left, four lines run down through all 62 blocks. On the right are three large boxes: 3:1 hybrid attention, Engram conditional memory, and the latent mixture of experts. A strip at the bottom names the optimizer, the precision and WireMean.](./rnn-to-moe/river-1-architecture.png)

*The architecture of River-1-Base, as its makers draw it. Picture: River AI, from [their article](https://river.ai/river-1-base), where you can also open it larger. {#fig-river-original}*

That is a lot of names. Don’t try to read them yet. [](#fig-plan) is the same plan in the words of this post. The numbers show the order, which we took from [the model’s code](https://huggingface.co/riverai-org/River-1-Base/blob/main/modeling_river1.py). At the end of this section, a table goes through River’s names one by one.

<figure class="figure" id="fig-plan" data-draw="rnn/plan">
<figcaption>One layer of River-1-Base in plain words. River’s drawing has the phrase book in the middle, but its small print says that it comes before the look. The code does the same.</figcaption>
</figure>

The two biggest boxes are **Look** and **Think**. So it is still look, think, add, as in Part 2. Now follow a token from top to bottom.

1. **The token brings four lists.** Each has 8,192 numbers. Before the first layer they are four copies of the token’s embedding, so every token still has only one embedding. After that, each step adds a different amount to each list, and they grow apart. In our drawings so far it was always one list. (Qwen4 has four as well. We left that out, to keep it simple.)
2. **The phrase book adds to them,** but only in two of the 62 layers. A gate decides how much goes into each of the four lists.
3. **The four lists are blended into one.** The look needs one list, from which the token makes its request and its card.
4. **The look.** The request is compared with the labels, and the token gets its mix. That is what you know from Part 2. In 46 layers it looks at the newest tokens, in the other 16 at all of them. It has three helpers, and a fourth one in those 16.
5. **The four lists trade parts with each other.** Then what the look found is added to all four.
6. **The four lists are blended again,** for the think step.
7. **The think step.** The router reads the blended list and picks 16 experts. They are spread over many chips, and the list has to travel to them. So it is first squeezed to half its length, from 8,192 numbers to 4,096. The experts do their work, and the result is stretched again. The two experts that help every token add their part. They work on the full list.
8. **The lists trade again, and the result is added.** Then the next layer begins.

After the 62nd layer the four lists are blended once more. From that one list, the last step gives every possible next token a score, as always.

Apart from the squeezing, five things are new: the four lists, and the four helpers of the look. Let’s take them one at a time.

### Four lists instead of one

A token goes through 62 looks and 62 think steps. That makes 124 steps, and each adds what it found to the token’s list. With one list, all 124 write into the same place. When the look added something in Part 2, nothing got lost, because it wrote into places that were still free. But in a real list no place stays free, because every step adds to nearly all of the 8,192 numbers. When a 3 is added to a 6, the list says 9, and that number no longer shows that it was 6 + 3.

Think of one whiteboard for 124 people, and nobody wipes it. After a while it is hard to make out what the first ones wrote. So River gives the token four boards. A board is one list. A person is one step, so a look or a think step. It reads what is there and adds something.

**How do four boards help, when all 124 still write on them?** A step can write a lot on one board and only a little on another. So what the first ones wrote can stay readable somewhere.

**Why not one board that is four times as wide?** Then every look and every think step would have to read all of it, and would need far more weights. With four boards, a step still gets one list of the usual length. It is blended from the four.

[](#fig-lists) shows what one look does with them. To keep it small, each list has only one number. We made them up: 8, 4, 0 and 0. (At the very start, all four lists are the same. Here we are a few layers further on.) The percentages are made up too. The real model works them out from the four lists, afresh for every token and at every step.

<figure class="figure" id="fig-lists" data-draw="rnn/lists">
<figcaption>The four lists of one token during a look, with made-up numbers. The real ones have 8,192 numbers each. The think step does the same.</figcaption>
</figure>

1. **Blend.** The look gets 50% of the first list, 25% of the second, 25% of the third and nothing of the last. 4 + 1 + 0 + 0 = 5. The four lists themselves stay as they are.
2. **Look.** The 5 goes into the look, and the look finds a 2.
3. **Trade.** Each list gives a part away and gets a part back. The first keeps 75% of its 8, which is 6. It gets 25% of the 4 below it, which is 1. That makes 7.
4. **Add.** Each list gets its own amount of the 2 that the look found. The first gets it once: 7 + 2 = 9. The last gets it one and a half times: 0 + 3 = 3. (These amounts are not shares, so they needn’t add up to 1. Each can be up to about 1.9.)

Here is the same for all four lists:

| List | Before | After the trade | Its amount of the 2 | The new list |
| --- | --- | --- | --- | --- |
| First | 8 | 75% of 8 + 25% of 4 = 7 | 1 × 2 = 2 | 9 |
| Second | 4 | 25% of 8 + 50% of 4 + 25% of 0 = 4 | ½ × 2 = 1 | 5 |
| Third | 0 | 25% of 4 + 50% of 0 + 25% of 0 = 1 | ½ × 2 = 1 | 2 |
| Last | 0 | 25% of 0 + 75% of 0 = 0 | 1½ × 2 = 3 | 3 |
| All together | 12 | 12 | 7 | 19 |

Take the second list. It keeps half of its 4, which is 2. The other half goes to its two neighbours, 1 to the first list and 1 to the third. From the first it gets 25% of 8, which is 2, and the third has nothing to give. So it has 2 + 2 = 4 again.

**Why trade at all, when we wanted four separate boards?** Because what stands on one board should be able to reach the others. How much they trade is up to the model. If they always traded as much as in the drawing, and nothing new came in, all four would hold about 3 after 30 trades, a quarter of the 12. Then we would have four copies of one board. But a list can also keep nearly all of itself. And after every trade, each list gets its own amount of what was found. So the lists can grow apart again.

### Shares that add up both ways

Look again at the row “All together”. The four lists hold 12 before the trade, and 12 after it. So the trade has lost nothing and made nothing up. That is no accident. It comes from two rules that hold at every trade in this model:

1. **Each list splits up exactly 100% of itself.** The first keeps 75% and gives 25% away. So nothing gets lost or counted twice, and the total stays the same.
2. **Each new list is made of shares that add up to 100% too.** The new first list is 75% of the old first and 25% of the old second. A mix of an 8 and a 4 lies between 4 and 8. So no new list can be bigger than the biggest one before.

**Isn’t one of the two rules enough?** Try it, again with 8, 4, 0 and 0:

| Which rules hold | A trade that is then allowed | The four lists after it | What is wrong with it |
| --- | --- | --- | --- |
| Only the first | All four give everything to the first list | 12, 0, 0, 0 | We are back to one board |
| Only the second | All four copy the first list | 8, 8, 8, 8 | The total has gone from 12 to 32 |
| Both | The trade in the drawing | 7, 4, 1, 0 | Nothing |

Read the first row. Every list gives away 100% of itself, so the first rule holds, and the total is still 12. But now all of it stands on one board, and the other three are empty.

**Guess first.** Say we drop the rules, and each trade makes the numbers just 10% bigger. How many times as big are they after 124 trades?

About 136,000 times. That is 1.1 × 1.1 × 1.1 and so on, 124 times. You have seen this in Part 1, where the blame went back through the notes. Say a number starts as 1:

| After how many trades | Each makes it 10% bigger | Each makes it 10% smaller | With the two rules, the total of all four |
| --- | --- | --- | --- |
| 1 | 1.1 | 0.9 | The same as before |
| 10 | 2.6 | 0.35 | The same as before |
| 124 | About 136,000 | 0.000002 | The same as before |

So without the rules, the numbers could explode or fade to nothing. With them, the total stays the same through any number of trades, and only what the layers find is added. (Several lists like this are called **hyper-connections**, [an idea from 2024](https://arxiv.org/abs/2409.19606). The rules come from [a DeepSeek paper](https://arxiv.org/abs/2512.24880) of December 2025.)

### Helper 1: labels know their neighbours

Picture a big party where everyone wears a name tag. If yours says only “guest”, nobody can find you by it. If it says “guest of Leo”, it is easy.

Now think of the game at the very start: “Leo 8, Nina 2”. The token “8” makes a card, and the label on it is its name tag. Later somebody asks for Leo’s number. So the label should say that this 8 belongs to Leo. But the token only knows that it is an 8.

In an ordinary transformer this takes two layers. In the first, the 8 looks back and finds Leo. Only in the next can it put him on its label.

River-1-Base takes a short cut. Before anyone looks, each label gets a little of the labels of the three tokens before it. Let’s do it with labels of two numbers, which we made up. The first number says “this is Leo”, the second says “this is a digit”. (“Nina” is neither, so her label is [0, 0].) We add half of one neighbour, the token right before. Then we ask for Leo’s digit, with the request [1, 1].

| Token | Its own label | Score of that label | Its new label: its own, plus half of the one before it | Score of the new label |
| --- | --- | --- | --- | --- |
| Leo | [1, 0] | 1 | [1, 0], because there is nothing before it | 1 |
| 8 | [0, 1] | 1 | [0.5, 1] | 1.5 |
| Nina | [0, 0] | 0 | [0, 0.5] | 0.5 |
| 2 | [0, 1] | 1 | [0, 1] | 1 |

Compare the 8 and the 2. Their own labels both say only “a digit”, so both score 1, and nothing tells them apart. The new label of the 8 says “a digit, and Leo is close”. Its score is 1 × 0.5 + 1 × 1 = 1.5, and it wins.

In River-1-Base a label gets something from all three tokens before it, and not always half. For each of these neighbours, every number of the label has a weight of its own. Training sets these weights, and they are the same for every token.

The results get the same help. What the look found for a token gets a little of what it found for the three tokens before. So a token needn’t wait for the next layer to hear what its neighbours have found. The same happens after the think step.

(The usual name is a **short convolution**. In 2021, [researchers at Google](https://arxiv.org/abs/2109.08668) let a program try out many changes to the transformer. This was one of the two that helped most.)

### Helper 2: only what is new

You tell a friend a story. A week later somebody tells it to you, with one new detail. You only need the detail.

Something like this happens to a token when it looks back, because it sees its own card too. In trained models, what the look brings back is often much like that card. But the token knows its own card already. So River takes that part out, and only the rest is added to the token’s lists.

What does it mean to take a part out of a list? Say the token’s own contents are [1, 0], and the look comes back with [3, 2].

1. **How much of its own is in there?** The list [1, 0] fits into [3, 2] three times, because there is a 3 in the first place.
2. **Take that away.** Three times [1, 0] is [3, 0], and [3, 2] − [3, 0] = [0, 2].
3. **Keep the rest.** [0, 2] is what gets added.

**How do we know that the rest is new?** The token’s own card can only bring back a part of [1, 0]. With a share of 50% that is [0.5, 0], and with 100% it is [1, 0]. In the second place that is always 0. So the 2 can only come from other cards. And the 3 in the first place? At most 1 of it can come from the token’s own card, so the rest came from other cards too. But it only repeats what the token has already, so it is taken out as well.

**What if the token’s own list isn’t so tidy?** Say it is [1, 1], and the look comes back with [3, 1]. Now we can’t see at once how often it fits. But we can measure it, with the sum that we use for a request and a label: multiply, and add up.

1. **Measure what came back.** 1 × 3 + 1 × 1 = 4.
2. **Measure one copy.** If the look had brought back exactly the token’s own list, the same sum would give 1 × 1 + 1 × 1 = 2.
3. **Count the copies.** One copy gives 2, and we got 4. So 4 ÷ 2 = 2 copies are in there.
4. **Take them away.** Two copies are [2, 2], and [3, 1] − [2, 2] = [1, −1].

Is there anything of [1, 1] left in [1, −1]? Measure once more: 1 × 1 + 1 × (−1) = 0. Nothing is left.

Does it help? In [the paper by Apple](https://arxiv.org/abs/2603.09078) that has the idea, a model with 2.7 billion weights scored 59.4% with this change, and 58.1% without it. That is the average of eight tests. In one of the eight it got a little worse. So it is a small step. (In River’s drawing this goes by the name of **exclusive attention**, or XSA.)

### Helper 3: a knob for each head

In River-1-Base the look is made of 64 small looks, the heads. Each can search for something else. But a head has one weakness: it can’t come back with nothing. Its shares always add up to 100%, also when no card fits.

Let’s make one up that looks for the person behind a word like “she”. At the token “she” it finds Maya. At the token “in” there is nobody to find. It still has to share out its 100%, so it brings back a blur of cards that don’t matter.

So each head has a volume knob, like the one on a radio. The knob is a number between 0 and 2, and the head’s result is multiplied by it. The model works the knob out from the token’s blended list, as it does the request, with weights that training has found. So it sets the knob without seeing what the head brings back. But it can learn in training that our made-up head is useful at “she”, and not at “in”. Say a head brings back [4, −2]:

| Where the knob stands | What becomes of the result | When that is useful |
| --- | --- | --- |
| 0 | [0, 0] | The head found nothing useful |
| 1 | [4, −2], as before | The head found something useful |
| 2 | [8, −4] | The head found exactly the right thing |

You know this from the LSTM in Part 1. It is a gate, like `show`. But `show` goes only up to 1, and this knob can also make something louder.

There is one more gate before each look and each think step. It can turn down each of the 8,192 numbers in the blended list by itself.

### Helper 4: louder requests in long texts

A friend calls you in a quiet room, and you hear him at once. Now he calls in a stadium where 100,000 people whisper. He is as loud as before. But all the whispers together drown him.

The same can happen to a card in a long text. So this helper is only for the 16 layers that see the whole text. In a window there are never more than 2,048 cards.

Say one card fits the request, with a score of 10. All others don’t fit, and score 0. Remember how scores become shares in Part 2. The score says how many copies of *e*, about 2.718, are multiplied with each other. So a score of 10 counts as 22,026. Each point less makes that 2.718 times smaller. A score of 1 counts as 2.718, so a score of 0 counts as 1, and not as 0. So every wrong card whispers a little. With 1,000 cards it goes like this:

1. The right card counts as 22,026.
2. The 999 wrong cards count as 1 each, 999 together.
3. All together that is 23,025. The share of the right card is 22,026 ÷ 23,025 = 96%.

**Guess first.** What share does it get among a million cards? Then look at [](#fig-loud).

<figure class="figure" id="fig-loud" data-demo="loud">
<p class="chart-title">Share of the right card among 1,000,000</p>
<ul class="bars">
<li><p>The usual request</p><p class="value">2%</p><div class="track"><i style="left:0;width:2.16%"></i></div></li>
<li><p>Request 1.66 times as loud</p><p class="value">94%</p><div class="track"><i class="gradient" style="left:0;width:94.42%"></i></div></li>
</ul>
<figcaption>With made-up scores: 10 for the right card and 0 for all others. How loud the request gets is worked out with the formula in River-1-Base’s code.</figcaption>
</figure>

It gets 2%. The card fits as well as before. But now 999,999 wrong cards count as 1 each, and that is 45 times as much as 22,026. So the look would bring back a blur of a million cards. (Set the figure to 50,000 cards, and the usual request still gets 31%.)

River’s repair is to multiply every number in the request when the text is long. We call that a louder request. Up to 4,096 tokens nothing changes. At a million tokens the request becomes 1.66 times as loud (to be exact, 1.664). Then this happens:

1. **All scores are multiplied by the same amount.** A score is the request times the label, added up. So if every number of the request is 1.664 times as big, the score is too. The 10 becomes 16.64. The 0 stays 0, whatever you multiply it by.
2. **The right card shouts.** A score of 16.64 counts as about 17 million.
3. **The wrong cards still whisper.** They count as 1 each, about 1 million together.
4. **The share is back.** The right card has 17 of 18 million, which is 94%.

**Why not always shout?** In a short text there is no need. Among 4,096 cards, our right one still gets 84%. And shouting has a drawback: whatever fits second best gets less. Say there are two cards, with scores of 10 and 9. With the usual request they get 73% and 27%. With the louder one it is 84% and 16%.

(The idea is from [the University of Tokyo](https://arxiv.org/abs/2501.19399). River uses a formula of its own.)

### What each new part is for

Here are all five together:

| New part | The trouble | What River-1-Base does |
| --- | --- | --- |
| Four lists | 124 steps write into one list | Each token carries four lists. They trade parts, and the total stays the same |
| Labels know their neighbours | An 8 doesn’t know that it is Leo’s | A label gets a little of the three labels before it |
| Only what is new | A token gets its own card back | That part is taken out |
| A knob for each head | A head brings back something even when nothing fits | The token turns it up or down |
| Louder requests | A million wrong cards drown the right one | In long texts, every number of the request is multiplied by the same amount |

River’s article doesn’t say how much each of these five parts helps.

**Say it:** a layer of River-1-Base is still look, think, add. New are four lists for each token instead of one, and four helpers for the look.

<details class="qa"><summary>You give River-1-Base a text of 500 tokens. Which of the four helpers has nothing to do, and why?</summary><p>The fourth one, the louder request. Up to 4,096 tokens the request stays as it is, because among a few thousand cards the right one still stands out. The other three work in every layer, however short the text is.</p></details>

<details class="numbers"><summary>For the curious: the new parts in code</summary>

These are the small examples from above. You can paste them into [an empty notebook](https://colab.research.google.com/#create=true), a web page with boxes for code, and run them with Shift and Enter. They need no GPU.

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
| 3:1 Hybrid Attention | Three layers with a window, then one that sees the whole text, again and again. River calls that a hybrid, but no layer here has a sheet |
| Sliding-window GQA, 64 Q / 16 KV heads | The window. 64 heads make requests, and four share each card |
| Half-RoPE | The place of a token, worked into half of the numbers of its requests and labels |
| Projected MLA, d_c = 512 | One short list of 512 numbers for each token. From it the layer makes 32 cards when it needs them, and two heads share each |
| 576 B/tok FP8 KV | What that list takes in memory, with one byte for each number and 64 bytes extra. The whole cards would take 14.2 times as much |
| NoPE | In these 16 layers, the place is not worked into requests and labels. River doesn’t say how they know the order then. [A study](https://arxiv.org/abs/2609.38109) of small models built in this way found that the window layers in between make the lists of close neighbours more alike, and that the other layers can read this |
| Zero YaRN distortion | YaRN is a trick that stretches the places to make them reach further in long texts. Without places in these layers, it isn’t needed |
| Clipped 10th-root SSMax | Helper 4, the louder requests |
| Gated RMSNorm | Before each step the list is brought to a standard size. Then a gate can turn down each number |
| Short conv (k = 4) | Helper 1, the neighbours: the token itself and three before it. In the 16 layers that see everything, this is done to the short list from which the whole card is made |
| Exclusive attn (XSA) | Helper 2, only what is new |
| Per-head gates | Helper 3, the knobs |
| **The phrase book** | |
| Engram, prime-hash lookup tables | The phrase book. A fixed sum turns the last 2, 3 or 4 tokens into the numbers of the rows. The drawing’s 24 lookups for each token are for one book, so with both it is 48 |
| Quartic-root gate | The gate that decides how much goes into each of the four lists |
| Host memory offload, NVLink-C2C | The books lie in the computer’s ordinary memory. Only the rows that are needed go to the GPU, over a fast link called NVLink-C2C |
| **The think step** | |
| Latent down, up-projection | Squeeze and stretch |
| Routed SwiGLU experts, 96:1 | The experts that the router picks: 16 of 1,536. SwiGLU is a kind of small network in which one half works as a gate for the other |
| Zero-aux-loss, quantile bias | Points off for busy experts, as in Part 3 (under “What if every token wants the same expert?”): after every training step, they count less when the router picks. There is no extra penalty for a poor balance |
| L0 FP32 router | In the first layer, the router also uses numbers of 4 bytes |
| Shared experts | The two that help every token |
| **The strip at the bottom, mostly about training** | |
| MuonH + AdamH, hyperballs | The rule for moving the weights in training. After each move, a table of weights is brought back to a fixed size |
| Polar Express, Newton-Schulz | A fast way to do one of the sums that this rule needs, in 6 rounds |
| NVFP4, MXFP8, stochastic rounding | Short numbers: half a byte in many sums of the first 51 layers, one byte in others and in the last 11. Chance decides whether a number is rounded up or down |
| WireMean, SDC isolation | River doesn’t explain this name. SDC is short for silent data corruption: a chip gets a number wrong, and nobody notices. So it is probably part of the check that finds such numbers |

</details>

## Is the giant any good?

On X, River says that it beats every other open model they tested. How do you test a model that has read nearly everything?

Think of an exam. If a pupil has seen the answers before, a good mark tells you nothing. A model may have seen any old text, and may know it by heart. So you take texts that are newer than all the models. River took 444 files of code from 23 to 29 December, and left out what it found copied from older code. Each model had to guess these files token by token.

### A game with letters

To see what the score means, picture a game. You go through a text and say each next letter. Many letters you know without help. When you aren’t sure, you may ask, but only questions with the answer yes or no.

Let’s play it. A message says “See you on T”, and you know that a day of the week is coming.

1. Only two days begin with a T, Tuesday and Thursday. So the next letter is a u or an h.
2. You ask: “Is it a u?” The answer is yes.
3. Now you know the rest: u, e, s, d, a, y. That is six letters for one question.

Somebody else plays who knows the alphabet, but no English at all. At every letter they can only ask: “Is it in the first half of the alphabet?” Then they halve what is left, and halve it again. 26 letters become 13, then 7, 4, 2 and 1. So they need up to five questions for every single letter.

| Who plays | Questions for the six letters “uesday” | Letters for each question |
| --- | --- | --- |
| You, who know the days of the week | 1 | 6 |
| Somebody who knows only the alphabet | About 5 for each letter, so about 30 | 0.2 |

The better you know such texts, the more letters you get through before the next question. So more is better. There is no highest score, because somebody who knew every letter would never ask.

**Does the model really ask?** No. Its number is worked out from how sure it was of each token:

| How sure the model was of the right token | That counts as | Why |
| --- | --- | --- |
| 100% | No question | It knew |
| 90% | 0.15 of a question | It was nearly sure, so there was little left to ask |
| 50% | 1 question | That is how sure you were about the u |
| 25% | 2 questions | It is like choosing among four. “Is it one of these two?” leaves two, and the next question leaves one |

There is a rule behind this table: each time the percentage is halved, it counts as one question more. So 50% is 1, 25% is 2, and 12.5% would be 3. From 100% to 90% is only a small part of a halving. Say the model is 90% sure of each of seven tokens. Then 0.9 × 0.9 × 0.9 and so on, seven times, says how sure it is of all seven together. That is 0.48, about a half. So all seven together count as about one question, and each of them as about a seventh of a question. (To be exact, 0.15.)

Add up the questions for all the tokens, divide the number of letters by them, and you have the score.

**Why count letters, when a model guesses tokens?** Because each model cuts a text into tokens in its own way. One with longer tokens has fewer to guess. The letters are the same for all of them.

[](#fig-hints) has the result.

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

Read the first bar. River’s model gets through 5.4 letters of new code for each yes or no. In a file of 10,000 letters, it would need 1,856 questions, where DeepSeek’s model needs 2,413.

So River’s model gets 8% further than the next one, and 30% further than DeepSeek’s, which was trained on twice as many tokens. That is a good result, if it holds.

### Four questions before you believe it

Before you tell a friend, ask four questions. They work for every new model.

1. **Who tested it?** River did. On the day it came out, we found no test by anybody else. So its numbers are a claim that others still have to check, and so are the four people and the 60 days.
2. **Against what?** Not all of the others could be tested as they were. A chat model is trained in two steps. First it learns to go on with a text, and that gives the **base model**. Then it learns to answer questions, and that makes it a little worse at plain guessing. River’s model and the DeepSeek model in the figure have had only the first step. Ergo, Kimi and Inkling were there only as finished chat models. So River trained each of these three a little more on ordinary text and code, to undo the second step. Those are the “repaired” ones. How good is the repair? We can’t tell, because River writes that Kimi and Inkling were never made public as they were before the second step. So there is nothing to compare the repaired ones with.
3. **Everywhere?** No, though the post on X sounds like it. In River’s own article, Kimi is ahead on texts in 100 languages, repaired or not. It gets about a tenth further with each question. The repaired Kimi is also a hair ahead on code in C++ from July and on papers about maths. And River says that its model knows fewer facts by heart than DeepSeek-V4 Pro.
4. **Can I chat with it?** Not yet. It is a base model, so it has had only the first step. Ask it “What is the capital of France?”, and it may go on with “What is the capital of Spain?”, as if it were writing a quiz. (That is our example. We haven’t run it.)

**Say it:** in a test by its own makers, River-1-Base guesses new code better than the other open models they tried. Others still have to check that, and even there it doesn’t win everywhere.

<details class="qa"><summary>Model A gets 4 letters for each question, and model B gets 5. How many questions does each need for a text of 1,000 letters?</summary><p>A needs 1,000 ÷ 4 = 250, and B needs 1,000 ÷ 5 = 200. So B knows such texts better. Before you call B the better model, ask who tested it, against what, and on which texts.</p></details>

<details class="numbers"><summary>For the curious: what goes wrong on the way</summary>

River trained on 2,304 GPUs with 15.4 trillion tokens. It took 1.38 million GPU hours. (One GPU at work for one hour is one GPU hour.) Divided by 2,304, that is about 600 hours for each GPU, or 25 days if all of them had worked all the time. (This is our division.) Three stories from their article:

- **Parts of the model fell asleep.** A small network is made of thousands of units, and each does one little sum. Early in the training, 18 in 100 units had faded away and did nothing. So River took busy units and split each into two that together did exactly the same as before. One of the two took the place of a sleeping unit, and from then on they learned apart. At the end, 8.8 in 100 were still asleep.
- **Twice, a chip got a number wrong.** A check found a bit that the hardware had flipped: a 1 where a 0 belonged, or the other way round. That was two flipped bits in 544,577 training steps. Each time the step was done again.
- **Something always breaks.** So every few steps the machines put a copy of the model into the memory of a partner, which is another cabinet full of computers. Loading it back takes half a second. From River’s normal storage it would take more than three minutes.

**How busy were the chips?** Take the longest stretch of the training, while everything was running. There they did 57% of the sums that they can do at most with numbers of 2 bytes. That sounds low. But chips also wait for numbers, from their own memory (the narrow door of Part 3) and from each other. For other models with many experts, River gives 20% to 35%. (River used shorter numbers in many places. Those sums go faster, and we think that this helps its figure.)

</details>

## A giant that goes round three times

One day after River’s model, on 1 January 2027, [the next one came out](https://www.arcee.ai/blog/introducing-neo-flash-base-and-neo-lite-base). It is called Neo-Flash-Base, and it comes from the American company Arcee AI. It stores 426 billion weights. That is less than a sixth of River’s, and still far too many for a computer at home.

You know nearly all of its parts by now: experts, windows, cards. But it also has something that River doesn’t mention, a **loop**. Every token goes through the middle of the model three times.

That is lucky for us. In Part 4 we built tiny loops, and tried out one giant that somebody else had trained. Arcee trained loops of five sizes in between, and wrote down what happened. So now we can see whether larger loops behave like our tiny ones.

**Guess first.** Neo-Flash-Base stores 48 layers, but a token goes through 96. Some of the 48 run three times, the others once. How many are in the loop?

It is 24. All 48 layers run at least once, so the loop has to bring another 48 runs. A layer that runs three times brings two extra runs, and 24 × 2 = 48.

### From 48 layers to 96

[](#fig-neo) shows the way of one token, from left to right. Each bar is a layer, and the frame is the part that goes round. The tall bars are the layers where a token sees the whole text. That is every eighth one, so 6 of the 48. In the other 42 it sees only the newest 512 tokens. (River’s window is four times as long.) The dots are gates, and we come to them below.

<figure class="figure" id="fig-neo" data-draw="rnn/neo">
<figcaption>Neo-Flash-Base, drawn from <a href="https://huggingface.co/arcee-ai/Neo-Flash-Base/blob/main/config.json">its settings file</a>. The three frames below are the one frame above, used three times.</figcaption>
</figure>

1. **Layers 1 to 12 run once.** In each, the token looks, thinks and adds what it found, as always.
2. **Layers 13 to 36 run three times.** What comes out of layer 36 goes back into layer 13. So these 24 layers run, then the same 24 again, and then once more. That makes 3 × 24 = 72.
3. **Layers 37 to 48 run once.** And 12 + 72 + 12 = 96.

**Why is only the middle in the loop?** Arcee doesn’t say. GLM-5.4 and Inkling 2 Mini from Part 4 do the same. Our guess: the first layers find out what the tokens mean, and the last ones get the next word ready. Both are jobs to do once. What has to be worked out in several steps lies in between.

### The plan from top to bottom

[](#fig-neo-plan) is the plan of the model in the words of this post. Follow the numbers.

<figure class="figure" id="fig-neo-plan" data-draw="rnn/neoplan">
<figcaption>Neo-Flash-Base in plain words. The blue line is the token’s list on its way through a pass. The dashed line is the same list as it was before the pass. That one sets the gate, and the gate then mixes the two. The violet line is the way back to the top, after the first and the second pass.</figcaption>
</figure>

1. **The first step** looks up the token’s list. Here it has 2,304 numbers. River’s lists have 8,192.
2. **Layers 1 to 12** run. They are built like the layer in the frame. Only the first two are simpler: they have one network for the think step, and no experts.
3. **The look.** The token makes its requests and brings something back from the cards. In seven of eight layers it can reach only the window, and in every eighth the whole text. Then comes a knob for each number that it brought back. The token’s own list sets it, as in River’s model. It can turn a number down, as far as 0, when it is no use.
4. **The think step.** The router picks 4 of 576 experts. Besides them, there is one expert that helps every token.
5. **The gate.** There is only one place for it, after layer 36, and not one in every layer. We come to it in a moment. After the first and the second pass, the list goes back to layer 13.
6. **Layers 37 to 48** run, each once.
7. **The last step** gives every possible next token a score.

**What is different from River’s layer?** It is simpler. Here a token carries one list, and not four. Of River’s four helpers, two are missing: labels don’t get anything from their neighbours, and a token may get its own card back. The other two are here in another form:

- **The knobs.** River has one for each head. Neo-Flash-Base has one for each number that the heads bring back. There are 48 heads, and each brings back 128 numbers. That makes 6,144 knobs in every layer.
- **The louder requests.** They are for the layers that see the whole text, where the right card could drown among thousands of others. River uses one formula for all heads. Here each head learns for itself how much louder it gets as the text goes on. At the beginning of a text, all ask at about the usual loudness. At the end of the longest text, most ask two to four times as loud. (We read that off a drawing that we come to below. One head even gets quieter.)

### What the loop saves, and what it costs

In Part 4 we said that a loop saves weights, but neither work nor cards. Now we can count that on a real giant. Let’s compare three models:

- **Each layer once.** That is Neo-Flash-Base without its loop.
- **The real one.** 24 of its 48 layers run three times.
- **96 different layers.** Nobody has built this one. It takes as many steps as the real one, but every layer has weights of its own.

| What we count | Each layer once | The real one | 96 different layers |
| --- | --- | --- | --- |
| Layers a token goes through | 48 | 96 | 96 |
| Weights the model stores | 426 billion | 426 billion | About 870 billion |
| Weights that work on one token | 7.0 billion | 13.2 billion | 13.2 billion |
| Sets of cards that a token leaves until the end of the text | 6 | 12 | 12 |

(A set is what a token leaves in one layer. 426, 7.0 and 13.2 billion are Arcee’s numbers. The others are our sums, from the settings file.)

Take the last three rows one at a time, and compare the first two models:

1. **Stored weights.** The loop adds next to nothing. It uses what is already there.
2. **Work.** A layer that runs three times does its sums three times, so its weights are counted three times. That nearly doubles the work. (The router picks anew in each pass, because the token’s list has changed. So a token can get other experts the second time.)
3. **Cards.** Each pass makes new cards, as in Part 4. Of the 6 layers that see the whole text, 3 are in the loop. They leave 3 × 3 = 9 sets, and the other 3 layers leave one each. That makes 12. (The 42 window layers throw their old cards away.)

In [](#fig-passes) you can set the number of passes yourself. One of the four bars never moves. Which one, and why?

<figure class="figure" id="fig-passes" data-demo="passes">
<p class="chart-title">What Neo-Flash-Base needs, compared with one pass</p>
<ul class="bars">
<li><p>Weights it stores</p><p class="value">426 billion</p><div class="track"><i style="left:0;width:18.18%"></i></div></li>
<li><p>Weights it would store if every run had a layer of its own</p><p class="value">869 billion</p><div class="track"><i class="gradient" style="left:0;width:37.10%"></i></div></li>
<li><p>Weights that work on one token</p><p class="value">13.2 billion</p><div class="track"><i style="left:0;width:34.07%"></i></div></li>
<li><p>Cards for the longest text it can read, about 524,000 tokens</p><p class="value">24 GiB</p><div class="track"><i style="left:0;width:36.36%"></i></div></li>
</ul>
<figcaption>With one pass, all four bars are equally long. The real model makes three. Our sums, with 2 bytes for each number on a card, and without the small piles in the windows.</figcaption>
</figure>

The first bar stays where it is, because every pass uses the same weights.

**Is that a good exchange?** For memory it is. At 2 bytes for each weight, 48 more layers would take almost 900 GB. With the loop, only the cards grow. Those of the longest text, about 524,000 tokens, take 24 GiB in place of 12. That is for each such text, but the weights are stored only once for all. What a loop can’t save is the work.

### A gate at the end of each pass

You met such a gate in Part 4, in GLM-5.4. Arcee writes that the idea came from there. What is it for?

Say you read a page again, with your notes beside you. You don’t throw the notes away and write new ones. Where the second reading tells you something, you change them, a little or a lot. The gate says how much.

Here it is for a token. A pass wants to change the token’s list. The gate is a number between 0 and 1:

- At 1, the whole change counts.
- At 0.5, half of it counts.
- At 0, the list stays as it was before the pass.

What do the gates of the real model do? On the day it came out, somebody ran it on real text, measured the gates, and put the numbers into a drawing. We don’t know yet who made that drawing, so we can’t give a name here, and we haven’t checked the numbers ourselves. It says 0.13 for the first pass, 0.17 for the second, and 0.35 for the third. Each token gets gates of its own, and these are the middle values over 40,000 tokens. Half of the tokens got a smaller gate, and half a larger one.

Let’s follow one number of the list through these gates. It is made up. It starts as 1, and we say that every pass wants to add 10.

| Pass | The number before | Gate × 10 | The number afterwards |
| --- | --- | --- | --- |
| First | 1 | 0.13 × 10 = 1.3 | 1 + 1.3 = 2.3 |
| Second | 2.3 | 0.17 × 10 = 1.7 | 2.3 + 1.7 = 4 |
| Third | 4 | 0.35 × 10 = 3.5 | 4 + 3.5 = 7.5 |

Read the last row. The number is 4, and the third pass wants to make it 14. But only 35% of the 10 counts, which is 3.5. So it becomes 7.5.

**If only 13% of a pass counts, why run it at all?** Because a pass wants to change a lot. While a token goes through the 24 layers, each look and each think step adds something, and the numbers in its list grow. In the drawing, the first pass makes them about 17 times as big. So a 1 would become about 17. Of the 16 that are added, 13% is about 2. That is still twice as much as was there before.

**Isn’t that the LSTM again?** Nearly. Read the last row in another way. The old number is 4, and the pass would make it 14. Take 65% of the old one and 35% of the new one: 2.6 + 4.9 = 7.5. So the list keeps one part and adds another, like the LSTM’s note with its gates `keep` and `add`. There are two differences:

1. Here one gate does both jobs. What it doesn’t take from the new number, it keeps of the old one.
2. The LSTM has a gate for every slot, and sets it at every word. Here one gate holds for the token’s whole list, and it is set at every pass.

**Who sets the gate?** The token’s own list, as it was before the pass. Each of its 2,304 numbers is multiplied by a weight, all of it is added up, and the sum is squashed to between 0 and 1, as in the LSTM. Each of the three passes has weights of its own for this. In all that is about 7,000 weights, next to 426 billion.

So the gate is set before the pass, but used after it. It can’t know what the pass will find. It can only say what sort of token this is, and how far it has got. In training, its weights have learned how much a pass is worth for such a token.

In GLM-5.4 the gates got smaller from pass to pass, and here they get larger. But GLM-5.4 had never practised the third and the fourth pass. Neo-Flash-Base has practised all three.

### First learn to read, then read again

Neo-Flash-Base didn’t have its loop from the beginning. It learned from 18 trillion tokens. For the first 10.5 trillion, each token went through every layer once. Only then was the loop switched on, for the last 7.5 trillion.

**Why not from the start?** Because the loop nearly doubles the work, and training is a huge job even without it. Let’s add it up for three plans:

| Plan | Tokens in trillions × weights at work in billions |
| --- | --- |
| Never loop | 18 × 7.04 = 127 |
| Loop for the last 7.5 trillion tokens, as Arcee did | 10.5 × 7.04 + 7.5 × 13.19 = 173 |
| Always loop | 18 × 13.19 = 237 |

(The results have no everyday name. We only need them to compare the three plans.)

So starting late saved more than a quarter of the work, 173 in place of 237. Arcee tried out several moments for the switch in small models. Then it weighed what the loop wins against the work it takes, and chose this one.

You can picture it like learning to read. At the beginning you need to see many pages. Only later do you go back and read one page three times. (That picture is ours. Arcee’s reason is the work.)

**Doesn’t it upset the model when it suddenly has to go round?** It does. In Part 4, a pass that the model had never practised spoiled its answer. Arcee saw the same in its small models: when the loop was switched on, their guesses got worse at once. But here the training went on, so the models could practise the new passes. Soon they guessed as well as before, and then better than copies that had gone on without a loop.

The gate makes this trouble smaller:

1. At first, all its weights are 0.
2. So whatever list comes in, the sum is 0.
3. Squashed to between 0 and 1, a 0 becomes one half.
4. So at first only half of each change counts, and the model isn’t thrown off so much.

After that, training has moved the gates to the 0.13, 0.17 and 0.35 from above.

### Does going round help?

To find out, Arcee trained five small models, with 8 to 28 layers. Each was trained for most of the way and then copied. One twin went on as before. The other one got a loop, three times through the middle half of its layers, but no gate yet. In the end both took 69 tests. Blind guessing gets 0 points there, and a perfect model 100.

[](#fig-gain) shows how many points the twin with the loop was ahead.

<figure class="figure" id="fig-gain">
<p class="chart-title">How many points the twin with the loop was ahead, by number of layers</p>
<div class="strips" style="--n:5;--name:12rem">
<div class="head"><p>Layers</p><div class="cells"><i>8</i><i>12</i><i>16</i><i>20</i><i>28</i></div></div>
<div><p>Facts</p><div class="cells" role="img" aria-label="Facts. 8 layers: 1.7, 12: 2.7, 16: 3.3, 20: 3.6, 28: 2.6"><i style="--v:0.213">1.7</i><i style="--v:0.338">2.7</i><i style="--v:0.413">3.3</i><i style="--v:0.450">3.6</i><i style="--v:0.325">2.6</i></div></div>
<div><p>Reading and common sense</p><div class="cells" role="img" aria-label="Reading and common sense. 8 layers: 3.1, 12: 3.9, 16: 4.8, 20: 3.4, 28: 3.6"><i style="--v:0.388">3.1</i><i style="--v:0.488">3.9</i><i style="--v:0.600">4.8</i><i style="--v:0.425">3.4</i><i style="--v:0.450">3.6</i></div></div>
<div><p>Reasoning and maths</p><div class="cells" role="img" aria-label="Reasoning and maths. 8 layers: 1.1, 12: 2.3, 16: 5.8, 20: 8.0, 28: 7.8"><i style="--v:0.138">1.1</i><i style="--v:0.288">2.3</i><i style="--v:0.725">5.8</i><i style="--v:1.000">8.0</i><i style="--v:0.975">7.8</i></div></div>
<div><p>Code</p><div class="cells" role="img" aria-label="Code. 8 layers: 2.2, 12: 3.1, 16: 4.4, 20: 3.9, 28: 2.8"><i style="--v:0.275">2.2</i><i style="--v:0.388">3.1</i><i style="--v:0.550">4.4</i><i style="--v:0.488">3.9</i><i style="--v:0.350">2.8</i></div></div>
<div class="gap"><p>Average of the four</p><div class="cells" role="img" aria-label="Average of the four. 8 layers: 2.0, 12: 3.0, 16: 4.6, 20: 4.7, 28: 4.2"><i style="--v:0.250">2.0</i><i style="--v:0.375">3.0</i><i style="--v:0.575">4.6</i><i style="--v:0.588">4.7</i><i style="--v:0.525">4.2</i></div></div>
</div>
<figcaption>Redrawn from <a href="https://www.arcee.ai/blog/introducing-neo-flash-base-and-neo-lite-base">Arcee’s figure 4</a>. The tests go from 0 to 100 points. The names of the rows are ours.</figcaption>
</figure>

Take the column for 28 layers. In reasoning and maths, the twin with the loop is 7.8 points ahead, and in facts 2.6. Three things stand out:

1. **Every number is above 0.** The loop helped in every kind of test, at every size.
2. **Reasoning and maths gain most in the larger models.** That fits Part 4, where four passes helped GLM-5.4 with sums. More steps help when something has to be worked out.
3. **Facts gain too.** That is a surprise.

**Was that a fair race?** Not quite. The twin with the loop has no more weights, but it also did more work. So we can’t say whether the same work, spent in another way, would have helped as much.

**Didn’t we say that a loop brings no new facts?** Yes, and for GLM-5.4 that is what we saw: 84% with two passes, and 84% with four. But we had added those passes after the training. Here the twin went on learning with the loop. It may have learned to use the same weights better. So passes that are there while a model learns can help a little with facts too.

Then there is the gate. Arcee added one to three of these models. The one with 8 layers got 0.3 points more, the one with 12 got 1.3 more, and the one with 16 about 1 more. A finer gate, with a value of its own for every number of the list, as in the LSTM, helped less.

**If three passes help, why not nine?** Arcee tried that as well. Here is the model with 12 layers, still without a gate. The last column says how much work so many passes would be for Neo-Flash-Base.

| Passes | Points won by the small model, compared with one pass | Work of Neo-Flash-Base, if one pass is 100 |
| --- | --- | --- |
| 1 | 0 | 100 |
| 3 | 3.0 | 187 |
| 5 | 4.3 | 275 |
| 7 | 4.5 | 362 |
| 9 | 5.4 | 449 |

The first two extra passes win 3.0 points. The next two are as much work again, and win only 1.3 more. Arcee weighed the gain against the work and took three.

**And the giant itself, does the loop help it?** That we don’t know. It probably does, because it helped at all five sizes. But to see it, you would need a twin of Neo-Flash-Base that went on without a loop, and Arcee shows none.

### Passes that nobody practised

In Part 4, a model that had always made four passes wrote a wrong number with eight. Does that happen to larger models too? Arcee trained two more models with 12 layers, now with a gate. One always made three passes. For the other, chance decided each time how many it made. (Arcee doesn’t say between which numbers.) Then both were tested with fewer and with more:

| Passes in the test | Points of the one that always made three | Points of the one with a different number each time | What that tells us |
| --- | --- | --- | --- |
| 1 | 3.7 | 21.7 | Without its second and third pass, the first model is lost. A twin that never loops gets 23.5 |
| 3 | 27.9 | 26.7 | At the number it has practised, the first model is the best of all |
| 5 | About 17 | About 26 | Two passes too many spoil the first model. The second one doesn’t mind |
| 7 | About 7 | About 27 | Four too many spoil it even more |

(Where it says “about”, we read the number off Arcee’s picture. And why 27.9? 23.5 for the twin, 3.0 for the loop and 1.3 for the gate make 27.8. The rest is rounding.)

So it is as we saw in Part 4. And it fits a guess that we made there. Two of our loops were tested with eight passes. The one that had always made four went wrong, and the one that had made one to four still got 92% right. We thought that it came from how they had practised. In Arcee’s test, too, the model that has practised different numbers of passes gets along with more.

**Then why does Neo-Flash-Base always make three?** Because it is a little better that way. At three passes the first model is ahead, 27.9 against 26.7. With 8 and 16 layers it was the same.

**And the giant itself?** The maker of the drawing with the gates tried that too. They let Neo-Flash-Base guess code, with one to five passes. The score is the letters game from the last section: how many letters it gets through for each yes-or-no question. More is better.

| Passes | Letters of code for each question | What that tells us |
| --- | --- | --- |
| 1 | 2.7 | With too few passes, it guesses far worse |
| 2 | 2.4 | Two are even worse than one. We don’t know why |
| 3 | 3.7 | This is the number it has practised |
| 4 | 3.7 | One more does no harm, but it doesn’t help either |
| 5 | 3.7 | The same again |

(Further down you will read 3.9 for the same model. That is from Arcee’s own test. The drawing doesn’t say which code it used, so we can’t compare the two.)

**Doesn’t this show that the loop helps the giant?** No. It shows that the giant has got used to three passes. The small model was lost with one pass too, and came out far behind its twin that never looped. Such a twin is missing here.

With too few passes, the giant is like the small model. With too many it isn’t: five do it hardly any harm. But the small model with 12 layers was the worst case. With five passes, the one with 8 layers lost less than 1 point, and the one with 16 about 2 of its 41. So the giant is more like those two.

**But it did practise one pass, for 10.5 trillion tokens. Has it forgotten that?** It seems so. Here is our guess. After that came 7.5 trillion tokens with three passes, and in these the first gate closed to 0.13. So if only one pass runs, 87% of its change is held back. Then layers 37 to 48 get a list that they aren’t used to any more.

### Where the 426 billion weights are

Nearly all of them belong to experts. In 46 of the 48 layers, a help desk has 576 experts, and each of them has 15.93 million weights:

576 × 46 × 15.93 million = about 422 billion

Here is the whole model. The last two columns are the weights that work on one token:

| Where the weights are | Stored, in billions | At work with one pass, in billions | At work with three passes, in billions |
| --- | --- | --- | --- |
| In the experts that the router picks from | 422 | 2.9 | 6.0 |
| In the looks | 2.3 | 2.3 | 4.5 |
| In the expert that helps every token | 0.7 | 0.7 | 1.5 |
| In the first and the last step | 0.9 | 0.9 | 0.9 |
| Everywhere else, for example in the routers | 0.2 | 0.2 | 0.3 |
| The whole model | 426 | 7.0 | 13.2 |

(Arcee counts the first step in full, although a token needs only one row of its table.)

Read the first row. 422 billion weights are stored, but the router picks only 4 of 576 experts for a token. That is one in 144, and 422 ÷ 144 = 2.9. (River’s model picks one in 96.)

Now go along to the last column. With three passes, half of the layers run twice more, and the first number goes from 2.9 to 6.0. That is twice as much, but still tiny next to the 422 that are stored. That is why experts and a loop go so well together. Experts save work, but no memory. A loop saves memory, but no work.

### The two giants side by side

[](#table-giants) puts both models next to each other.

| What to compare | River-1-Base | Neo-Flash-Base |
| --- | --- | --- |
| Weights it stores | 2,660 billion | 426 billion |
| Weights that work on one token | 52.8 billion | 13.2 billion, with all three passes |
| Layers it stores, and layers a token goes through | 62 and 62 | 48 and 96 |
| What a token sees in most layers | The newest 2,048 tokens | The newest 512 tokens |
| Layers where it sees the whole text | 16 | 6, and 3 of them run three times |
| What a token leaves in those layers | Short lists, 9 KiB in all | Full cards, 48 KiB in all |
| Experts that work in each layer | 16 of 1,536, and 2 that always help | 4 of 576, and 1 that always helps (none in the first two layers) |
| Lists that a token carries | Four | One |
| Phrase books | Two | None |
| The longest text it can read | A million tokens | About 524,000 tokens |
| Tokens it learned from | 15.4 trillion | 18 trillion |

*Table: Two giants that came out one day apart. {#table-giants .stack}*

Look at what a token leaves. Neo-Flash-Base stores far fewer weights, but each token leaves it more to keep. Where do the 48 KiB come from?

1. In each layer a token makes 8 cards, and six heads share each of them.
2. A card has 128 numbers for the label and 128 for the contents. So a set has 8 × 256 = 2,048 numbers. (River’s window has 2,048 tokens. That is chance.)
3. Each number takes 2 bytes, and a token leaves 12 sets: 2,048 × 2 × 12 = 49,152 bytes, or 48 KiB.

But careful, River counts only 1 byte for each number. With 1 byte, Neo-Flash-Base would need 24 KiB. That is still more than twice as much as River’s 9. It has full cards in place of short lists, and the loop doubles the sets.

Of the four ideas in the reply on X, each of the two has exactly one. River’s model has the phrase book, and Arcee’s has the loop.

### Is this one any good?

Ask the four questions from the last section.

1. **Who tested it?** Arcee did, but with texts from outside. [Uncheatable Eval](https://arxiv.org/abs/2609.27510) is a public collection of texts that were new when they were collected. So a model has probably not read them before, but nobody can promise that. Arcee took the code from October, and doesn’t say when it stopped collecting its own texts. Neo-Flash-Base gets 3.9 letters for each yes-or-no question.
2. **Against what?** [](#table-code) has some of the models in Arcee’s chart. Six models there are ahead of Neo-Flash-Base, and we show two of them, Kimi and Inkling. Arcee marks all six as finished chat models, and it says nothing of a repair like River’s. Learning to chat makes a model a little worse at guessing. So these six are probably better than they look here. Among the real base models in that chart, Neo-Flash-Base is the best.
3. **Everywhere?** That isn’t shown. In its article, Arcee compares Neo-Flash-Base with the models of others only on code. In a second test, models write small programs or say what a program gives out. Only base models took part, and only one of the 13 models by others was ahead. But 40 of every 100 tokens that Neo-Flash-Base learned from were code. So this is probably its best side. What speaks for it is the work. In both tests, every model that was ahead had taken more work to train. (For some of them, Arcee had to estimate that.)
4. **Can I chat with it?** Not yet. This is a base model too, so it only goes on with a text. Arcee says that it will build more on it.

| Model | Letters of code for each yes-or-no question |
| --- | --- |
| Kimi K3.1 Pro, a finished chat model | 4.4 |
| Inkling 2 Small, a finished chat model | 4.3 |
| **Neo-Flash-Base** | 3.9 |
| DeepSeek-V4 Pro | 3.5 |
| Trinity Large, Arcee’s big model of a year ago | 2.9 |

*Table: Arcee’s test on code from October. More letters are better. We read the numbers off the chart, so they are rounded. {#table-code}*

**So which of the two giants guesses better?** Probably River’s. Its 5.4 letters don’t count here, because they come from other texts. But River also tested its model on public code from October, and there it got 4.9 letters. Neo-Flash-Base got 3.9 in Arcee’s test. Can we put the two side by side? DeepSeek-V4 Pro took both tests, and got 3.5 each time. So the tests seem to be nearly the same. But Arcee doesn’t say how much of a text a model could see at once, and that changes the score. So it isn’t certain. And River’s model has four times as many weights at work on each token.

**Did it need 156 times less work than Arcee’s last big model?** That number is in the article, and it is easy to misread. That last model is Trinity Large. Neo-Flash-Base needed about a quarter less work than Trinity Large, and became better. The 156 is about the small models with a loop. Arcee drew a curve through five of them and looked where it reaches the score of Trinity Large. No model was trained at exactly that point. But the largest of the five was trained, and by our reading of the picture it took about 45 times less work than Trinity Large. It even guesses code a little better. That is still a lot.

On the same day, Arcee also brought out a smaller and older model, **Neo-Lite-Base**. It has no loop. It stores 206 billion weights, 4.07 billion of them work on a token, and it gets 3.6 letters for each question. So it guesses code a little worse, although it has read more than three times as much: 65 trillion tokens. As far as Arcee knows, no other open model has reported so many. If you read day and night, without a break, you would need about 370,000 years for that. (At 250 words a minute, and with three words for four tokens.)

**Say it:** Neo-Flash-Base goes through the middle half of its layers three times. So a token goes through 96 layers, but only 48 are stored. After each pass, a gate says how much of the change counts.

<details class="qa"><summary>A model stores 20 layers. The middle 10 run four times, the others once. How many layers does a token go through, and what does the loop save, compared with so many different layers?</summary><p>5 + 4 × 10 + 5 = 50. The loop saves the weights of 30 layers. It saves no work, because the token still goes through 50. And it saves no cards, because each pass leaves new ones.</p></details>
<details class="qa"><summary>A number in the list is 6 before a pass, and the pass would make it 2. The gate stands at 0.25. What is it afterwards?</summary><p>The pass wants to take 4 away. A quarter of that counts, so 1 is taken away, and the 6 becomes a 5. The other way round: 75% of 6 is 4.5, and 25% of 2 is 0.5. Together that is 5 too.</p></details>
<details class="qa"><summary>We set a model that has always made three passes to one pass, to save work. What happens?</summary><p>It gets much worse. In Arcee’s test it was even worse than a twin that has never looped. Our guess is that its layers have got used to another pass coming, and the last layers to what comes out of the third.</p></details>

<details class="numbers"><summary>For the curious: the loop and its gate in code</summary>

This is the heart of it, made small. You can paste it into [an empty notebook](https://colab.research.google.com/#create=true). The three layers here only multiply and add with random weights, so the numbers mean nothing. What counts is the order.

```python
import torch
from torch import nn

size, passes = 8, 3
first  = nn.Linear(size, size)   # layers 1 to 12
middle = nn.Linear(size, size)   # layers 13 to 36
last   = nn.Linear(size, size)   # layers 37 to 48

# the gate has weights of its own for each pass,
# and one number more to add
weight = nn.Parameter(torch.zeros(passes, size))
extra  = nn.Parameter(torch.zeros(passes))

# 5 tokens, each with a list of 8 numbers
x = first(torch.randn(5, size))

for p in range(passes):
    # the whole pass, with nothing held back
    found = x + middle(x)
    # the old list, brought to a standard size
    sized = x / x.pow(2).mean(-1, keepdim=True).sqrt()
    # one number from 0 to 1 for each token
    gate = torch.sigmoid(sized @ weight[p] + extra[p])
    print(p + 1, gate.tolist())
    # only this share of the change counts
    x = x + gate[:, None] * (found - x)

x = last(x)
```

It prints 0.5 everywhere, because the weights of the gate are still 0. The line with `gate[:, None]` is the one from our table. `found - x` is what the pass wants to add.

Now write `torch.tensor([-1.9, -1.6, -0.6])` in the line with `extra`, in place of `torch.zeros(passes)`, and run it again. The gates become 0.13, 0.17 and 0.35, if you round them. We chose the three numbers so that they come out like the gates in the drawing. Squashed to between 0 and 1, −1.9 gives 0.13.

</details>

<details class="numbers"><summary>For the curious: how do you keep 576 experts busy?</summary>

With points off for those that are picked too often, as in Part 3. But how many points?

In DeepSeek-V3, each expert’s points go up or down by a small fixed amount after every training step. So they creep towards the right number. Neo-Flash-Base [works the number out](https://arxiv.org/abs/2609.28053). After each step, the training asks for every expert: how many points would have given it its fair share, one token in 144? With these points it goes into the next step.

This is called **exact quantile balancing**, or EQB. The basic idea comes from Jianlin Su. Researchers at the German company Aleph Alpha made it exact.

</details>

<details class="numbers"><summary>For the curious: how the training went</summary>

Neo-Flash-Base was trained on 2,016 GPUs, in 28 cabinets, in under 19 days. For the first 15 trillion tokens, each text that it learned from had up to about 65,000 tokens, and for the last 3 trillion up to about 524,000.

Something broke about seven times a day. Chips got too hot, memory failed, or a part of the network was damaged. At first it took about 15 minutes until the training ran again. Then Arcee built a program that repairs many faults by itself. It is called Astromech. In the end it took 2 minutes, and more than nine in ten repairs needed nobody to help.

</details>

<details class="numbers"><summary>For the curious: the usual names of these parts</summary>

You will meet these names in drawings of the model and in its code. There, layers are counted from 0, so layers 12 to 35 are our 13 to 36.

| The usual name | In plain words |
| --- | --- |
| Token embedding, LM head | The first step and the last step |
| Residual stream | The list that a token carries up through the layers |
| x + β (h − x) | The gate at the end of a pass. x is the list before the pass, h the list after it, and β the gate. Gates of this kind, between layers and not between words, are from 2015. They were called [highway networks](https://arxiv.org/abs/1507.06228), and their makers write that the LSTM gave them the idea |
| RMSNorm × g | Each look and each think step works on a copy of the list that is brought to a standard size. What the step found is brought to a standard size too, before it is added. Both times, each of the 2,304 numbers is also multiplied by a factor of its own, which training has found. The list itself is left alone, so it can grow |
| Local, sliding window | The layers where a token sees only the newest 512 tokens |
| Global, full causal | The layers where it sees the whole text so far |
| Q 48 × 128, K 8 × 128, V 8 × 128 | 48 heads make requests, with 128 numbers each. There are only 8 labels and 8 contents, so six heads share a card (GQA in Part 3) |
| RoPE, “no positions” | RoPE is a way to tell a label how far away it is. The window layers use it. In the layers that see the whole text, a card doesn’t say where it comes from |
| QK-Norm | Requests and labels are brought to a standard size before they are compared |
| a ln n + b | How loud a request is at place n in the text. Each head has learned its own a and b. The ln is a function that grows more and more slowly: from place 512 to place 524,000 it only about doubles |
| Sigmoid gate, per channel | The knob for each number that comes back |
| Logit + EQB bias | The router’s score for an expert, with its points off or extra. EQB is exact quantile balancing |
| Bits per byte | The yes-or-no questions for each letter. Divide 1 by it, and you have the letters for each question |

</details>

## The whole story on one page

You have met thirteen ideas, and each one repairs something that went wrong before it. [](#table-short) has them all. The first five are about remembering, the other eight mostly about cost.

Try this with it. Cover the right column, read the trouble in the middle, and say what the idea does about it. Where you get stuck, go back to that section. Each one can be read by itself.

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

[](#fig-map) puts the main ones on one drawing. Each box is one word in one layer. Words stand side by side, from left to right, and layers stand on top of each other. Look for these four things, one at a time:

1. **The note.** In the bottom row, an RNN or LSTM hands it on from word to word.
2. **The look back.** The amber word looks at the violet cards of the words before it.
3. **The way up.** In the first column, a word goes from layer to layer, and each layer adds what it found.
4. **The loop.** The dashed line sends the result back down, to go through the same layers again.

Most models have only two or three of these at once. A sheet would go along a row just as the note does, and the phrase book isn’t drawn.

<figure class="figure" id="fig-map" data-draw="rnn/map">
<figcaption>The first column shows the adding, usually called a residual connection. A word’s list of numbers is added to on its way up, and never written over.</figcaption>
</figure>

### Our words, and what others call them

We used plain words for most things. When you read about a model somewhere else, you will meet the usual ones. [](#table-words) translates.

| Our word | What others call it | What it is |
| --- | --- | --- |
| The list that the first step looks up for a token | **Embedding** | What the model has learned about one token |
| Note | **Hidden state**, in an LSTM the **cell state** | What an RNN or LSTM has kept of everything it has read |
| The list that a token carries up through the layers | **Hidden state** here too, or **residual stream** | It starts as the embedding, and every look and every think step adds what it found |
| Slot | One **unit** or dimension of the state | One place on the note, with one number in it |
| `keep`, `add`, `show` | **Forget gate**, **input gate**, **output gate** | Three numbers from 0 to 1 for each slot, set at every token |
| Blame | **Gradient** | How much each weight had to do with a mistake. Only in training |
| Tiny reader | **Linear probe** | A very small model that we trained to read another model’s note |
| Request, label, contents | **Query**, **key**, **value** | What a word asks for, what it is found by, and what it gives |
| Shares | **Attention weights**, made by **softmax** | How much of each card goes into the mix, in percent |
| Small network | **MLP** or **feed-forward network** | The part where each word thinks by itself |
| Pile of cards | **KV cache** | The labels and contents of all words so far |
| Sheet | The **state** of linear attention | One table of fixed size that is changed at every word |
| Pass | One **loop** or **recurrent step** | One time through the same layers |
| Phrase book | **Engram**, **n-gram table** | Rows that training has filled in. The last few words say which ones to fetch |

*Table: The words of this post and the usual ones. {#table-words .stack}*

### Four questions for a new model

When you meet a new model, you don’t have to understand all of it. Ask four questions. [](#table-ask) has them, with the answers for two models of this post.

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

That was the last part. You can now read a sentence like the ones on X, say what each word in it means, and check whether it is true. Try these out loud before you open them.

<details class="qa"><summary>A friend says: “Transformers are 75% RNNs now.” What do you answer?</summary><p>That it is true for about a third of the new ones. In 15 of the 43 models we counted, about three quarters of the layers or more carry a sheet that never grows, as an RNN carries its note. The other 28 have none. And all of them still keep cards somewhere, to look things up exactly.</p></details>
<details class="qa"><summary>A card and a row in the phrase book are both lists of numbers that a word can use. What is the difference?</summary><p>A card is about this text. It is written while the model reads, and found by comparing a request with its label. A row was filled in training and is the same for every text. The last two or three words lead straight to it, with nothing to compare.</p></details>
<details class="qa"><summary>Ask River-1-Base the four questions of <a href="#table-ask">the last table</a>. What does it answer?</summary><p>A word looks only at earlier words, in 46 layers only at the newest 2,048 and in 16 at all of them. It carries cards, and no sheet. River mentions no layer that is used twice. And it does look things up in a table: 48 rows for each token.</p></details>
<details class="qa"><summary>In River-1-Base a token carries four lists, and they trade parts at every step. Why must the shares add up to 100%?</summary><p>So that a trade makes the total neither bigger nor smaller. There are 124 trades, one after another. If each made the numbers only 10% bigger, they would be about 136,000 times as big at the end.</p></details>
<details class="qa"><summary>River-1-Base stores 62 layers, and Neo-Flash-Base stores 48. In which of them does a token go through more layers?</summary><p>In Neo-Flash-Base. Its middle 24 layers run three times, so a token goes through 12 + 72 + 12 = 96. In River-1-Base every layer runs once, so it is 62. The layers that are stored say how much memory a model needs. The layers that run say how much work it is.</p></details>
<details class="qa"><summary>What do all the ideas in this post have in common?</summary><p>Each one repairs what a model can remember, or what it costs to run. A window can’t see far, so we carry a note. One note is too small, so we keep a card for every word. The cards pile up, so some models go back to a sheet in most of their layers, and keep the cards only in a few.</p></details>

Now pick the idea you like best, and explain it to a friend today.

## What this small test can’t say

- **It is mostly one task, with tiny models.** Reading numbers aloud is about looking things up. Other tasks may rank these models differently, and 150,000 weights say little about models a million times larger.
- **Most numbers for large models are not ours.** They come from the papers and files we link to.
- **We ran none of the hybrids in Part 5.** What we did there ourselves is count layers and multiply sizes. The 43 models of one gallery are not all models, and in a few months the count may look different. What we say about River-1-Base and Neo-Flash-Base comes mostly from their makers.

<details class="numbers"><summary>For the curious: how the tests were run</summary>

All models that read numbers aloud were trained with the same recipe, and we didn’t tune each one. Most results are the average of three runs (six for the experts), and the order of the five models was the same in every run. A few of the smaller tests are one run each. Trained four times as long, in one run each, the RNN gets 46%, the LSTM 97% and the transformer over 99.9%.

GLM-5.4 with four passes is our own test, on a copy compressed to about 2 bits per number. The full model may gain less.

</details>

## Run it yourself

Two notebooks go with this post. A **notebook** is a page with text and boxes of code. **Colab** is a website by Google that runs such pages for you, so you have nothing to install.

- **The small one.** New to code? Start here. [The code behind RNNs, transformers and loops](/posts/2026/rnn-to-moe-code.html) goes through it line by line. It needs no graphics card, and it is [free to run in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/rnn-to-moe-code.ipynb). It also has the memory sum of Part 5 and the tiny phrase book.
- **The big one.** [This notebook](/notebooks/rnn-to-moe.ipynb) has nearly all the numbers, and the code for what we measured in Parts 1 to 4. (Missing are the test on GLM-5.4 and some small checks, such as how much of the difference on the LSTM’s note comes from each digit.) For [](#fig-far) and [](#fig-used) it shows one run of each model, where this post has the average of three. Its last part has the tests on the two readers and the three gates. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/rnn-to-moe.ipynb) too. Most of it runs on an A100 in under 40 minutes.

Now change something in the big one, and guess what will happen before you run it. Three to start with:

- Add Arabic (`ar`), which also says the ones before the tens. Does the attention jump to the 7 before the 2, as in German?
- Give the LSTM a note twice as long. How much further does it get?
- Take the places out of the transformer, the numbers that say which token comes first. Ours still got 56% right. Can you say why? (Think of how many cards the first word can see, and how many the tenth.)

These explain some of it better than we can:

- [Stanford’s CME 295, lecture 5](https://www.youtube.com/watch?v=25KIyaeI_Fg&t=567s) builds FlashAttention step by step.
- [Horace He](https://horace.io/brrr_intro.html) writes about fetching and computing.
- [Reiner Pope](https://www.youtube.com/watch?v=xmkSf5IS-zw&t=1333s) shows at the blackboard why serving a model is like running a train timetable.
- [Jeremy Howard](https://www.youtube.com/watch?v=dHBEQ-Ryo24&t=330s) talks about LSTMs, and what is coming back.
- [Maarten Grootendorst](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers) has drawn a visual guide to looped transformers.
