---
title: "PyTorch from zero, 3: how a model sees and reads"
description: "How a model finds a shape in a picture, why very deep networks need shortcuts, and how a model reads a name letter by letter. First by hand, then in code."
date: 2026-12-31T15:00:00Z
topic: models
cover:
  idea: "Look close, then remember"
  motif: filter
  ground: light
tags: ["PyTorch", "beginner", "machine learning", "convolution", "CNN", "pooling", "1x1 convolution", "Inception", "ResNet", "batch norm", "RNN", "GRU", "embedding", "padding", "MNIST", "Python", "video"]
---

**By the end you can explain to a friend how a model finds shapes in a picture, why very deep networks need shortcuts, and how a model reads a word letter by letter.** You will draw a digit and see what the network sees in it. And you will type the name of a town and see it guess the country.

First a game. [](#fig-shuffled) has a handwritten 7, and then the same 784 small squares, its **pixels**, in other places. Could you still read that as a 7? And could a network learn to?

<figure class="figure" id="fig-shuffled" data-draw="torch3/shuffled">
<figcaption>The same 7 before and after the shuffle. The orange lines follow three of its 784 squares.</figcaption>
</figure>

No person can. The network of [the second post](/posts/2026/pytorch-from-zero-2.html) has no trouble at all. We trained it again, three times on normal digits. Then we started anew and shuffled every digit in this same way, for the training and for the test. Of 10,000 new digits it got 418 wrong on average the first way, and 425 the second.

It sounds clever, but it is a weakness. The network has never noticed that some squares are neighbours. To it, a picture is a list of 784 numbers, and each of its neurons has one weight for each place in the list. What it has learned about a 7 in the middle is no help with a 7 in the corner. When we moved every digit by four squares at the end of that post, it read fewer than a third of them.

What if we take one small part, and let it look at every place in the picture with the same weights? Then what it has learned in one place, it knows everywhere. **That is the one idea of this post: use the same few weights again and again.** First at every place of a picture, then at every letter of a word.

If you haven’t read [the first post](/posts/2026/pytorch-from-zero-1.html) and the second, these five points are enough:

- A **model** multiplies what goes in by numbers of its own, its **weights**, and adds up. What comes out is its **guess**.
- Such a sum with a **bend** after it is a **neuron**. The usual bend is **ReLU**: it turns everything below 0 into 0. Many neurons side by side are a **layer**, and a layer between what goes in and the answer is **hidden**.
- The **loss** is one number for how wrong the guesses are. The **slope** of a weight says how the loss moves when that weight goes up. We find the slopes by going back from the loss through the model, and what travels back is the **blame**. Training nudges every weight a little against its slope, and the **learning rate** sets how big the nudges are.
- A model that has to choose gives each answer a **score**, which can be any number. A **softmax** turns the scores into **shares** that add up to 100%. The loss looks at the share that the right answer got: the smaller it is, the larger the loss.
- Training looks at the examples in small groups, here 64 at a time, like the cards that you hold in your hand. We call such a group a **hand**. Its usual name is **batch**. Once through all the examples is an **epoch**. The code always has three steps: the model, then the loss and the optimizer (the part that nudges), then the five lines of the training loop: guess, measure, empty the old slopes, go back to find the new ones, nudge.

There are four parts, the first two about pictures and the last two about words. The first takes about 25 minutes, the others 15 to 20. You can stop after each of them, and also in the middle of the first. You can skip the code and still follow. [](#table-short) at the end has it all on one page.

<h2 class="bare part">Part 1: A small window that slides</h2>

What can you find in a picture with only nine weights?

## One filter, by hand

Cut a small hole into a sheet of paper and lay the sheet on a drawing. You see only a little at a time. That isn’t enough for a whole 7. But it is enough to see an edge or a corner. Then you slide the sheet on and look again.

Our hole is a window of 3&nbsp;×&nbsp;3 squares. This is the picture under it, a very small 7. A 1 is ink, a 0 is paper.

```text
1 1 1 1 1
0 0 0 0 1
0 0 0 1 0
0 0 1 0 0
0 0 1 0 0
```

The window has nine weights of its own, one for each square that it covers. We chose these:

```text
 1  1  1
 0  0  0
-1 -1 -1
```

Ink at the top of the window makes the sum larger, and ink at the bottom makes it smaller. Now we slide:

1. **Top left.** The window covers the first three squares of the first three rows. We multiply each square by the weight that lies on it, and add up the nine products. The top row gives 1 + 1 + 1, and everything below it is 0. The sum is **3**.
2. **One square to the right.** The top row gives 3 again. But now there is ink in the lower right corner of the window, and the weight there is −1. The sum is 3 − 1 = **2**.
3. **One more to the right.** Again there is one inked square in the bottom row of the window. The sum is **2**.
4. **Down by one, and back to the left.** Now there is nothing at the top and one inked square at the bottom, so the sum is **−1**.

We go on like this through all nine places, and write each sum down where the window stood:

```text
 3  2  2
-1 -1  0
-1  0  0
```

Read it like a small map of the picture. The high numbers are in the first row. There the window has found what it looks for: ink with paper under it, the lower edge of the flat stroke. A number below 0 means the opposite, paper with ink under it.

To slide, multiply and add up like this is a **convolution**. The nine weights together are a **filter** (or **kernel**), and the map of the sums is a **feature map**. [](#fig-slide) goes through all nine places.

<figure class="figure" id="fig-slide" data-draw="torch3/slide">
<figcaption>The window stops at nine places of the small 7, and each stop gives one number of the map.</figcaption>
</figure>

Now draw the same 7 one row lower. The 3, the 2 and the 2 are there again, one row lower in the map. Nobody had to learn that a second time, because the filter has the same nine weights wherever it stands.

And nine weights are few. In a layer like those of the second post, every sum has a weight for every square. We call that a **plain layer**. To make nine sums from 25 squares, it needs 225 weights.

In [](#fig-filter) the picture is a real digit, and you set the nine weights yourself. “Flat edge” is our filter. The last button, “Learned”, has 16 filters that nobody chose, and each click shows the next one. Training found them, in the network that we build at the end of this part. The first one that you see looks for nearly the same edge as ours.

<figure class="figure" id="fig-filter" data-demo="torch3:filter">
<p class="ask">A window of 3 × 3 slides over a handwritten 7. At each place, nine products are added up to one square of the map.</p>
<div class="boards" style="--size:28;--row:8;--col:7"><div class="board picture" style="--n:28"><p class="small">Picture: 28 × 28 pixels</p>
<div class="sheet"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAIVBMVEX////p6u7U1t6+wc2prbyTmKx9hJtob4pSW3o8RmknMlhmq9qxAAAAkklEQVR42r3QrQ7CMBSG4fdASXA0OMQc+A2yLEHhMVwCV8QFVGNwXAkgMUA1JEstmCLGyGmCpu7Jd/5S+NPrAtWyDh8K4Gy8AfcNGMBRLoSQfVukmE1HW5oU4hHmFz1TXA50WppB0Jw8vWZ+IOFes5d5zfKBoqyvemt/Z3U6fIXkpBUqNfakOW7LGhYxIWf/8+veMn8dflziLhAAAAAASUVORK5CYII=" alt="a handwritten 7" width="28" height="28"><div class="numbers-in"></div>
<i style="left:25%;top:28.57%;width:10.71%;height:10.71%"></i></div>
</div>
<div class="beam"><svg aria-hidden="true" viewBox="0 0 678 319.1875" preserveAspectRatio="none"><polygon points="294.0,111.7 405.0,113.1 405.0,127.8 294.0,132.5"></polygon><path d="M105.0,109.2L478.5,114.1M105.0,140.7L478.5,124.6"></path></svg></div>
<div class="board answers" style="--n:26"><p class="small">Map: 26 × 26 sums</p>
<div class="sheet"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABoAAAAaCAMAAACelLz8AAAAn1BMVEX////4+fr49/3z8/fy8Pzt7vPs6fro6e/j5ezn4vne4Ojh3PfZ2+XU1+Lc1vbX0PTP0t7KztvSyfPFydjNw/LIvvDDuO/BxdW8wdG3vc6zuMu+su65rO2utMiqsMWhp7+0puuvoeqqm+mmleiTm7aPl7OhkOaLk7CGj62ciuWYheSTf+N9h6d1f6Fxe56KdOCBat58ZN1zWtpuVNlqT9hcA2QCAAAAyUlEQVR42s2S2RKCMAxFoS1lE0opLRZRFleUuuH/f5vLg4wz4d28npxJcieW9T/l8GWlE8cGUFKZ89n0h/2ntqsEj4zGKeKb3rw7jDkU3pdk3fB43C/H9bppdwsaeKNFmVRld70Pr45bm8ax/zsQ+SFjGXMjLJUPLevlwkoZAggW+UuioMRnrFYEQkFApCQTUigZGNhcOxko2bwQE1JUaKImJOGUNQNJHiwaCV3raW0r8FrMRULoRA7cRQh+AhfLEo4obK7D6Qc9AeKHEE0WGWVIAAAAAElFTkSuQmCC" alt="The map of 26 times 26 sums. The highest is 3, the lowest −3." width="26" height="26"><div class="numbers-in"></div>
<i style="left:26.92%;top:30.76%;width:3.84%;height:3.84%"></i></div>
</div>
</div>
<div class="sums"><div class="part dots"><p class="small">Under the window</p>
<div class="nine"><span class="dark" style="background-color:rgb(39,50,88)">1</span><span class="dark" style="background-color:rgb(39,50,88)">1</span><span class="dark" style="background-color:rgb(39,50,88)">1</span><span style="background-color:rgb(169,173,188)">0.4</span><span style="background-color:rgb(190,193,205)">0.3</span><span style="background-color:rgb(169,173,188)">0.4</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span></div>
</div>
<span class="sign">×</span><div class="part weights"><p class="small">The filter</p>
<div class="nine"><span class="dark" style="background-color:rgb(106,79,216)">1</span><span class="dark" style="background-color:rgb(106,79,216)">1</span><span class="dark" style="background-color:rgb(106,79,216)">1</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span><span class="dark" style="background-color:rgb(113,123,158)">−1</span><span class="dark" style="background-color:rgb(113,123,158)">−1</span><span class="dark" style="background-color:rgb(113,123,158)">−1</span></div>
</div>
<span class="sign equals">=</span><div class="part products"><p class="small">Nine products</p>
<div class="nine"><span class="dark" style="background-color:rgb(106,79,216)">1</span><span class="dark" style="background-color:rgb(106,79,216)">1</span><span class="dark" style="background-color:rgb(106,79,216)">1</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span><span style="background-color:rgb(255,255,255)">0</span></div>
</div>
<span class="sign">→</span><div class="part total"><p class="small">Added up</p>
<b class="dark" style="background-color:rgb(106,79,216)">3</b></div>
</div>
<p class="what">This filter finds the lower edge of flat strokes.</p>
<p class="where">Here the filter fits best: the nine products add up to 3, the highest sum on this map.</p>
<p class="key"><span><i class="plus"></i>above 0: the filter fits</span><span><i class="zero"></i>0</span><span><i class="minus"></i>below 0: the opposite</span></p>
<div class="room"></div>
<figcaption>Three digits of the MNIST test set, with their grey values rounded to one place, and our small 7.</figcaption>
</figure>

### The same in code

These lines are needed once, for the whole post.

```python
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

torch.manual_seed(1)
torch.set_printoptions(
    precision=3, sci_mode=False, linewidth=40)

def load(train):
    digits = datasets.MNIST("data", train=train, download=True)
    return digits.data.unsqueeze(1) / 255, digits.targets

pictures, answers = load(train=True)
new_pictures, new_answers = load(train=False)
```

The first lines fetch PyTorch and its ready-made parts. The next ones make the random numbers come out the same every time, and make long tables of numbers fit the page. `load` gets the handwritten digits of the second post and their answers. It divides the grey values by 255, so that 0 is paper and 1 is full ink. (`unsqueeze(1)` adds a 1 to the shape, for the one colour, grey.)

Now the small 7. Two loops put the window at each of the nine places.

```python
picture = torch.tensor([
    [1., 1., 1., 1., 1.],
    [0., 0., 0., 0., 1.],
    [0., 0., 0., 1., 0.],
    [0., 0., 1., 0., 0.],
    [0., 0., 1., 0., 0.]])
window = torch.tensor([
    [1., 1., 1.],
    [0., 0., 0.],
    [-1., -1., -1.]])
sums = torch.zeros(3, 3)
for row in range(3):
    for column in range(3):
        patch = picture[row:row + 3, column:column + 3]
        sums[row, column] = (patch * window).sum()
print(sums)
```

`picture[row:row + 3, column:column + 3]` cuts out the three rows and three columns under the window. `patch * window` multiplies the nine pairs, and `.sum()` adds them up.

```text printed
tensor([[ 3.,  2.,  2.],
        [-1., -1.,  0.],
        [-1.,  0.,  0.]])
```

PyTorch does all of it in one call. [](#video-filter) runs that call. Look at the nine numbers in the large square: their sum goes into the map. Then look at where the 3 goes when the 7 is drawn one row lower.

<figure class="figure video" id="video-filter" data-video="pytorch-from-zero-3/filter">
<figcaption>We made the small 7 and the nine weights by hand, and <code>F.conv2d</code> works out the rest. The 7 at the end is a real one, the first of the test digits. In its map, violet is above 0 and grey is below.</figcaption>
</figure>

```python numbered
x = picture.reshape(1, 1, 5, 5)
w = window.reshape(1, 1, 3, 3)
feature_map = F.conv2d(x, w)
print(feature_map.shape)
print(feature_map[0, 0])
```

1. PyTorch wants four numbers in the shape of a picture: how many pictures, how many colours each one has (grey is one), how many rows, how many columns. Here that is one picture, one colour, 5 rows and 5 columns.
2. The same for the filter: one filter, one colour deep, 3 rows and 3 columns.
3. Slide, multiply, add up. (`conv2d`, because the window moves in two directions.)
4. Print the shape of the map.
5. Print the map itself. The two zeros pick the first picture and its first map.

```text printed
torch.Size([1, 1, 3, 3])
tensor([[ 3.,  2.,  2.],
        [-1., -1.,  0.],
        [-1.,  0.,  0.]])
```

**Say it:** a filter is a small window that looks for one thing, such as an edge. It slides over the whole picture and writes down how well each place fits. So it finds the edge wherever it is.

## How big is the map?

The picture had 5 rows and the map has only 3. Why? The window has to lie on the picture with all its squares. In a row of 5 it can start at the first, the second or the third square, and then it is at the end. In a row of 28 there are 26 places. So each layer would cut away two rows and two columns.

Two settings take care of the size:

- **Padding** lays a rim of zeros around the picture, like the white border around a photo. With a rim of 1 the map is as large as the picture.
- **Stride** is the length of a step. With steps of 2 the map is half as wide and half as high.

One rule covers it all:

**(size + 2 × rim − window) ÷ step, rounded down, + 1**

The + 1 is the place where the window starts. Take a row of 28, a window of 3 and a rim of 1. 28 + 2 − 3 = 27 steps, and the start makes 28 places. With steps of 2 it is 27 ÷ 2 = 13.5, so there is room for 13 steps, and the start makes 14. [](#fig-rim) shows three settings on our small 7.

<figure class="figure" id="fig-rim" data-draw="torch3/rim">
<figcaption>The same 7 and the same filter each time. A dot marks where the middle of the window stops. Under each setting is the rule for a row of 5, and then what becomes of a row of 28. With steps of two, the window jumps over the row where it found the 3. Longer steps save work, but they can miss something.</figcaption>
</figure>

```python
def size(n, window, padding, stride):
    return (n + 2 * padding - window) // stride + 1

x = torch.zeros(1, 1, 28, 28)
for padding, stride in [(0, 1), (1, 1), (1, 2)]:
    layer = nn.Conv2d(1, 1, 3, stride=stride,
                      padding=padding)
    print(size(28, 3, padding, stride), layer(x).shape)
```

`//` divides and rounds down. `nn.Conv2d` is the layer for a model: the same sliding, with filter weights that start at random and are set by training. Its first number says how many colours the picture has (grey is one), its second how many maps come out. Then come the window, the stride and the padding.

```text printed
26 torch.Size([1, 1, 26, 26])
28 torch.Size([1, 1, 28, 28])
14 torch.Size([1, 1, 14, 14])
```

**Say it:** the window can’t stand on the very edge, so each map would get a little smaller. A rim of zeros around the picture prevents that. Longer steps make the map smaller on purpose.

## Many filters make a stack

One filter finds one thing, and a 7 has more than one: a flat edge, a slanted edge, two ends. So we let 16 filters slide over the same picture. That gives 16 maps, and we lay them on top of each other like sheets of tracing paper.

What does the next layer do with such a stack? Its window covers 3&nbsp;×&nbsp;3 places too, but it looks through all 16 sheets at once:

1. At each place it sees 3&nbsp;×&nbsp;3&nbsp;×&nbsp;16 = 144 numbers. So one filter has 144 weights, and one **bias**, a weight that is only added.
2. All 144 products go into one sum. This way the filter can put findings together. A flat edge with a slanted one below it could be the corner of a 7.
3. We want 32 such filters. That makes 32&nbsp;×&nbsp;(144 + 1) = 4,640 weights, and 32 new maps.

[](#fig-stack) has both layers.

<figure class="figure" id="fig-stack" data-draw="torch3/stack">
<figcaption>Both layers of our network. Look at the filter of the second one: it is 16 deep, with one slice for each map that comes in. The 7 and its maps are real. The maps in the second row are half as wide, and the next section says why.</figcaption>
</figure>

And a plain layer? 16 maps of 14&nbsp;×&nbsp;14 squares are 3,136 numbers, and 32 such maps are 6,272. Each of the 6,272 would have a weight for each of the 3,136, and a bias. That makes 19,675,264 weights. The filters do it with 4,640, because they use the same ones at all 196 places.

A map in such a stack has a name of its own, a **channel**. And the shape of a pile of pictures always goes in the same order in PyTorch: **batch, channels, height, width**. `[64, 16, 28, 28]` means 64 pictures with 16 maps each, and every map has 28 rows and 28 columns. (A colour photo comes in with three channels, one each for red, green and blue.)

```python
def count(model):
    return sum(w.numel() for w in model.parameters())

layer = nn.Conv2d(16, 32, 3, padding=1)
print(layer.weight.shape, layer.bias.shape)
print(count(layer))
```

The first number of the layer is now 16, for the 16 maps that go in. `count` adds up how many weights a model has.

```text printed
torch.Size([32, 16, 3, 3]) torch.Size([32])
4640
```

The first shape belongs to the weights: 32 filters, 16 deep, 3&nbsp;×&nbsp;3.

**Say it:** each filter makes one map. The next layer looks through the whole stack of maps, so it can put together what the filters before it have found.

## Keep the strongest

Write a 7 twice, and the strokes never land on exactly the same squares. So we want a map that doesn’t mind when something moves by one square.

Take a map of 4&nbsp;×&nbsp;4 and cut it into four blocks of 2&nbsp;×&nbsp;2. From each block, keep only the largest number:

1. The first block has 1, 3, 4 and 2. We keep the 4.
2. The block beside it has 0, 2, 1 and 1. We keep the 2.
3. The two blocks below give 2 and 5.

This is **max pooling**. It has no weights, so there is nothing to train. In [](#fig-pool) the whole map then moves by one square. Of its 16 numbers, 14 change. Of the four that we keep, one does.

<figure class="figure" id="fig-pool" data-draw="torch3/pool">
<figcaption>Yellow marks the largest number of each block of four. We made the map up.</figcaption>
</figure>

Pooling helps in two more ways. Only a quarter of the numbers is left, so everything that follows has less to do. And the next window sees more: 3&nbsp;×&nbsp;3 squares of the small map stand for 6&nbsp;×&nbsp;6 squares of the large one. So the first filters see edges, and later ones can see a whole part of a digit.

```python
small = torch.tensor([
    [1., 3., 0., 2.],
    [4., 2., 1., 1.],
    [0., 1., 5., 0.],
    [2., 0., 3., 1.]])
x = small.reshape(1, 1, 4, 4)
print(F.max_pool2d(x, 2)[0, 0])
```

```text printed
tensor([[4., 2.],
        [2., 5.]])
```

**Say it:** max pooling cuts the map into small blocks and keeps the strongest number of each. What moves a little inside its block changes nothing.

**A good place to rest.** You have all the parts now: filters, a bend, pooling. Next we put them together.

## The whole network

We take the three parts twice, and put one plain layer at the end that makes the ten scores. [](#video-shapes) sends a real digit through that network. Watch how many maps there are, and how large they are.

<figure class="figure video" id="video-shapes" data-video="pytorch-from-zero-3/shapes">
<figcaption>The first test digit in our network after training. All maps and scores are real, and each map has its own scale.</figcaption>
</figure>

```python numbered
torch.manual_seed(1)
cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 10),
)
```

1. The random numbers start at the same point again, so that the counts further down come out the same every time.
2. The parts stand in a row. Each one gets what comes out of the one before.
3. One grey picture goes in, and 16 maps come out. With a rim of 1 they are as large as the picture.
4. The bend: every number below 0 becomes 0.
5. Keep the strongest of each 2&nbsp;×&nbsp;2. The maps are 14&nbsp;×&nbsp;14 now.
6. 16 maps go in and 32 come out. (A common habit: when the maps get half as wide and half as high, their number doubles.)
7. The bend again.
8. Now the maps are 7&nbsp;×&nbsp;7.
9. Lay all 32 out in one long row: 32&nbsp;×&nbsp;7&nbsp;×&nbsp;7 = 1,568 numbers.
10. A plain layer, as in the second post, turns them into ten scores.

A network with such filters is a **convolutional neural network**, or **CNN**. Ours has 20,490 weights. [](#fig-route) shows the 7 at each stop, in the network after training.

<figure class="figure" id="fig-route" data-draw="torch3/route">
<figcaption>One 7 on its way through our trained network. The darker a square, the larger its number, and each map has its own scale. Where even the empty paper is violet, the filter has a bias above 0, so it adds something everywhere.</figcaption>
</figure>

In all 16 maps you can still read the 7, but each has its own darkest part. In the second it is the flat stroke, in the fourteenth the slanted one. Of the 32 maps further down, some hold only one of the two strokes, and some nearly nothing.

<details class="numbers"><summary>How to find the 1,568 when you build your own</summary>

Send one picture through, one part after another, and print the shape each time.

```python
x = new_pictures[:1]
for layer in cnn:
    x = layer(x)
    kind = type(layer).__name__
    print(kind, list(x.shape))
print(count(cnn), "weights")
```

```text printed
Conv2d [1, 16, 28, 28]
ReLU [1, 16, 28, 28]
MaxPool2d [1, 16, 14, 14]
Conv2d [1, 32, 14, 14]
ReLU [1, 32, 14, 14]
MaxPool2d [1, 32, 7, 7]
Flatten [1, 1568]
Linear [1, 10]
20490 weights
```

Or write any number into the last layer, say 50, and send one picture through. PyTorch stops and tells you:

```text
addmm: mat1 and mat2 shapes cannot be multiplied (1x1568 and 50x10)
```

The inner numbers must match, as in the second post. 1568 is what arrived and 50 is what you wrote, so put 1568 there. (`nn.LazyLinear(10)` finds the number by itself.)

</details>

**Say it:** filters find small things, pooling keeps the strongest, and the next filters put them together. At the end one plain layer reads the maps and gives ten scores.

## Does it help?

Only the model is new. The loss, the optimizer and the five lines are those of the second post, packed into a tool.

```python
data = TensorDataset(pictures, answers)
loss_fn = nn.CrossEntropyLoss()

def train(model, data, epochs, lr=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr)
    loader = DataLoader(data, batch_size=64, shuffle=True)
    model.train()
    for epoch in range(epochs):
        for x, y in loader:
            scores = model(x)
            loss = loss_fn(scores, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

train(cnn, data, epochs=1)
```

A fair rival has to be as large. So we give a plain network 26 hidden neurons, which makes 20,680 weights against our 20,490. Then we count the wrong answers on the 10,000 new digits, first in their place and then moved to the right.

```python
torch.manual_seed(1)
plain = nn.Sequential(
    nn.Flatten(), nn.Linear(784, 26),
    nn.ReLU(), nn.Linear(26, 10))
train(plain, data, epochs=1)

def wrong(model, x, y):
    model.eval()
    with torch.inference_mode():
        guess = model(x).argmax(1)
    return (guess != y).sum().item()

for pixels in [0, 2, 4, 6]:
    wider = F.pad(new_pictures, (pixels, 0))
    moved = wider[:, :, :, :28]
    print(pixels, wrong(plain, moved, new_answers),
          wrong(cnn, moved, new_answers))
```

`wrong` counts the pictures whose best score isn’t the right answer. The loop at the end moves the digits: empty columns come in on one side, and the other side is cut off at 28.

```text printed
0 773 260
2 3280 667
4 7620 4325
6 9125 7988
```

Each line has the number of squares, then the mistakes of the plain network, then those of the filters. That was one epoch. For [](#table-moved) we trained every network for five epochs, from three starts (each time with other random weights at the beginning).

| Network | In its place | Moved by 2 | Moved by 4 | Moved by 6 |
| --- | --- | --- | --- | --- |
| Plain | 396 | 2,618 | 6,756 | 8,680 |
| Filters | 133 | 421 | 2,940 | 7,015 |
| Plain, moved digits | 2,319 | 2,383 | 2,310 | 2,309 |
| Filters, moved digits | 406 | 402 | 374 | 403 |
| Filters, average of each map | 233 | 241 | 286 | 464 |

*Table: Wrong answers on 10,000 new digits, by how many squares they were moved to the right. Average of three starts. All five networks have about 20,500 weights. “Moved digits” means that the network also learned from moved ones. In the last row each map is averaged to one number before the last layer, and there are three layers of filters, not two. {#table-moved}*

In the first column the filters make 133 mistakes and the plain network 396, with the same training. (They do more work for it: about a million multiplications for one digit, where the plain network needs about 20,000.) Moved by four squares, the filters still read 71% of the digits, the plain network 32%.

But moved by six squares, the filters lose 7,015 of 10,000. Why? They still find the same edges, only further to the right. Then comes the last layer, and that is a plain one. It has a weight for each of the 1,568 places, and the edges now land on other weights. We tried two repairs:

- **Show it moved digits while it learns.** Every time a digit came up in training, we moved it by up to eight squares in any direction. In the fourth row the filters then make about 400 mistakes at all four places. The plain network still makes more than 2,300, because it has to learn every place anew.
- **Turn each map into one number**, its average. The last layer then hears how much of something there is, and not where. This is **global average pooling**. That network has never seen a moved digit, and still it makes only 464 mistakes at six squares.

Each repair also loses something. For a digit in its place there are now 406 or 233 mistakes, where it was 133. So use them when digits can really stand anywhere.

And the game from the start? For that we trained both networks once more, with a smaller learning rate than for the table. On normal digits the filters then make 118 mistakes and the plain network 484. With the squares shuffled it is 444 and 451. The lead of the filters is gone. **A window helps only if neighbours belong together.**

<details class="numbers"><summary>For the curious: how we compared</summary>

For [](#table-moved) we tried three learning rates on 10,000 training digits kept aside. For every network 0.003 was the best, or as good as the best. For the shuffled digits, and the normal ones beside them, it was 0.001. (The plain network isn’t better on shuffled digits. Its three starts gave 450 to 509 mistakes on normal ones and 436 to 478 on shuffled ones, so that is luck.) With both repairs together, the filters made 260 mistakes in the middle and 288 at six squares.

</details>

### Draw one yourself

[](#fig-see) has both networks. Draw a digit and move it to the side, and see which one loses it first. Then look at the 16 maps: they follow your digit as it moves.

<figure class="figure" id="fig-see" data-demo="torch3:draw">
<p class="ask">A handwritten 7, moved 5 pixels to the right. Which network still knows it?</p>
<div class="top-row"><div class="paper"><p class="small">The digit</p>
<img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAIVBMVEX////n6e3Q0tu4vMmhpreKkKRyeZJbY4BDTW4sNlwUIEqbMmfTAAAAkklEQVR42r3QrQ7CMBSG4fdASXA0OMQc+A2yLEHhMVwCV8QFVGNwXAkgMUA1JEstmCLGyGmCpu7Jd/5S+NPrAtWyDh8K4Gy8AfcNGMBRLoSQfVukmE1HW5oU4hHmFz1TXA50WppB0Jw8vWZ+IOFes5d5zfKBoqyvemt/Z3U6fIXkpBUqNfakOW7LGhYxIWf/8+veMn8dflziLhAAAAAASUVORK5CYII=" alt="A handwritten 7 in the middle of the square" width="28" height="28" class="digit"></div>
<div class="cards"><div class="card seen"><p class="small">What both get</p>
<img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAIVBMVEX////n6e3Q0tu4vMmhpreKkKVyeZJbY4BDTW4sNlwUIEo1WvZCAAAAkklEQVR42mNgoBNghpCl6vd/MDAwMLAwMDAwMLCZMJh9YGD4PxMi+//tBW1OSQGh14wwXcIMCu8ql7HAuG8Z3jLzXWBCMlbs9wdkruN7ZDuZVikwIMky/32Awv3NgMwNOofi3JUKyLJi/x4gcwtfMSBxGRXmI3Mlfl9A5jr+ZUDiMjkwIHOZBT4g28q6QgBL0AEAGkkgoHhhyDYAAAAASUVORK5CYII=" alt="The picture that both networks get. 5 pixels to the right." width="28" height="28"><p class="small">28 × 28 pixels</p>
<p class="small why">Made as large as the digits they learned from.</p>
</div>
<div class="card says"><p class="small">Plain network</p>
<p class="small size">20,680 weights</p>
<b>5</b><p class="share">over 99%</p>
<div class="ten" role="img" aria-label="Shares of the ten digits: 5 over 99%."><span><i style="height:0.00%"></i>0</span><span><i style="height:0%"></i>1</span><span><i style="height:0.00%"></i>2</span><span><i style="height:0.17%"></i>3</span><span><i style="height:0%"></i>4</span><span class="top wrong"><i style="height:99.72%"></i>5</span><span><i style="height:0%"></i>6</span><span><i style="height:0.07%"></i>7</span><span><i style="height:0.01%"></i>8</span><span><i style="height:0%"></i>9</span></div>
</div>
<div class="card says"><p class="small">With filters</p>
<p class="small size">20,490 weights</p>
<b>7</b><p class="share">89%</p>
<div class="ten" role="img" aria-label="Shares of the ten digits: 5 11%, 7 89%."><span><i style="height:0%"></i>0</span><span><i style="height:0%"></i>1</span><span><i style="height:0%"></i>2</span><span><i style="height:0.00%"></i>3</span><span><i style="height:0%"></i>4</span><span><i style="height:10.63%"></i>5</span><span><i style="height:0%"></i>6</span><span class="top"><i style="height:89.26%"></i>7</span><span><i style="height:0.00%"></i>8</span><span><i style="height:0.09%"></i>9</span></div>
</div>
</div>
</div>
<div class="moves"><p class="at"><span>left</span><b>Moved 5 pixels to the right</b><span>right</span></p>
<div class="rows"><p class="small">The plain network at each of the 17 places</p>
<div class="strip" role="img" aria-label="Plain network, from 8 pixels left to 8 right: 7 7 7 7 7 7 7 7 7 7 7 7 5 5 5 5 5."><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="other">5</span><span class="other here">5</span><span class="other">5</span><span class="other">5</span><span class="other">5</span></div>
<p class="small">The one with filters</p>
<div class="strip" role="img" aria-label="With filters, from 8 pixels left to 8 right: 7 7 7 7 7 7 7 7 7 7 7 7 7 7 5 5 5."><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same">7</span><span class="same here">7</span><span class="other">5</span><span class="other">5</span><span class="other">5</span></div>
</div>
</div>
<p class="small maps-title">Its first layer: where each of the 16 filters fits, and the nine weights of the filter</p>
<div class="sixteen" role="img" aria-label="The 16 maps of the first layer. Each shows where its filter fits. Under each map are the nine weights of its filter."><div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////8/P76+f739f308vzy8Pzv7Pvs6Prp5fnm4vjl4Pjk3/ji3Pfd1vbUzPTEufAqAmqDAAAAj0lEQVR42mNgoCvgu+4AYbAwMDAwMHzavO/dfPl3HAlMENGZ9YyfFJ/EI9SzsBjF/XdghnH//XuuyribCdnEfReQeeYHGZBlLaeg2H6WgYEZwePgOYqkmIXDigGJy8pyAFnnxkoGZL2ym94gyx7cgMxbwOGAzOX9xMCAZHLjPxQnvX2AIuv8DTW4DBgYGBgAP7IguHJO9PsAAAAASUVORK5CYII=" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEXd1vbTy/PGytjEufC5vs+di+WTf+N6YtxNWoZ5GJ9aAAAAEUlEQVR42mMM12R5dZNBjQEADEMCb2P6aaMAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////49v3v7Pvn4/ne2PbZ0vXRyPPJv/HGvPDCt++8sO20p+yomOiaiOSYheSTf+N8MPzlAAAAdUlEQVR42mNgoC2w2LPMEIlb8///v3fv3t1OYoQKsB9TFHz/bzojsh5WWzwGRjAwMCF4LP4oXNWfKFz5BShc3gPIXBYHBmSuGTcylzHwALKlbDsZkGUFjyNLMnYZIMsyK1xA5qq8ZhBA4iqcE0LWayJARBgCAOxNF7y0U+rAAAAAAElFTkSuQmCC" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAGFBMVEXy8/bw8fXc3+fHy9l2gKKOeuJNWoZsUdiOloxfAAAAEUlEQVR42mMU02IwYmBRtQMAA3YA2/CfnwQAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEXw7vvt6frs6frp5fnl4Pjf2ffWzvTRyfPNxPLIvvG+su6zpeuqmumllOedi+WSfeIEM9PBAAAA0ElEQVR42q3QMWoCURDG8f/LqqTbtzaC1bpiHV2Ih0hhE/AC3iZ4itzALiiCWFhFFhuxMLqpRIy8xcrGfSkWeXMAp/sxAzPzqQhZTzyMXgDQfbMHBaAigI84X2bwNywBYLXqAzdbDAeLg3q+Hv110V3umuOIWs8UXUNW2ST98uS+yP4ar20TsbflJ4FgnB9ngp2fNHQsvezn4uZX36SO6t1+h46V9jkXD1Z18umoBuetdvQ6t6lgK0wvIpxYZ1qwkRuXFdTt10jfs4LmadUA/gHp7Dumf4bRLwAAAABJRU5ErkJggg==" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEX18/zy8/bo6vDk3/jU1+LEuvCSfuJ3XttqT9gaTiNnAAAAEUlEQVR42mN04mOyE2C+bA4ABewBr0injgsAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////6+f718/zv7Pvo4/nj3vjh2/fe2Pba0/XWz/TTzPTNxPLEufC7r+21p+ytnupo2B+fAAAAiUlEQVR42mNgoC8QFGBgYGBgUGBmYGBgYODe85THSttbII+FgYGBgcHWjMEqlElsojpULYTiROgWYGBguMXABON+YGDgYENwGRgY2C6g2LaPAUVWAoXLzoXC5diAovUsCo/zOQOyYtWbeNSyf2ZgYGBghjtJaAey3rgLDMhcVQdkrdo3UExSgVAAyYMRl0IJRCUAAAAASUVORK5CYII=" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEX8/P3n6e/U1+La0/XUzfTQyPOBi6p9hqZqT9ji4b0uAAAAEUlEQVR42mMulGCwYGB0kgMABhEBJs1yFLIAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////59/3w7fvr6Prl4Pjc1vbWzvTLwfG9se64q+2woeqqmumjk+efjuaaiOWQfOLtBUwaAAAAjUlEQVR42mNgGBjADCFniFxgYGBgMGZkYGBgYMguev9A7pOujz1ElvHMC0kmxQPrfBihmhidP8qvqfuEYtAuA2Qex3MBJiQu++0PyLLzElC03hJA5nE+Y2BA0qu6G0XtXhStnD8ZkBWHnURRuy8AWZbl1gFkLvN7FFtjniNzLf4vQgQOA4MuUwwDAwMDAMz9H2zATBKVAAAAAElFTkSuQmCC" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEXo5Pnk5uzX2uTFu/CPeuKKdOBVYoxPXIdqT9gEVFkJAAAAEUlEQVR42mOU0GCyfsDIHgkABwcBwElxi9YAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////29P3r6Prh2/fWz/TPx/PMw/LGvPDAtO67ru21p+yxo+usnOmkk+eQfOKEbd+mY94/AAAAnklEQVR42mNgoDFQMYTQjAwMDAwMrFvv3r/PwPD/DAsDAwMDg8n/DyKugu/f3GFmYGBgYOD5xiT+geOB9WxGqGbhwEf83xYpI5sn84OBCYnr9BpZkul+AzKX/a0CMlf2GwOy3sDbqFoTkLlcfwWQufVPkHnM9xcgc7lR1fo9QzX3EgMDwl5WgXvIstL/ApC5kosh5kO5398+YGBgYAAAqyknsvcfIqwAAAAASUVORK5CYII=" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEXY0fXUzPTGytjEyNeejOaKdeCEbt+Ca95qT9hXE2xwAAAAEUlEQVR42mNU82KWZWBoEQAABQMBJvv4z3AAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////18/zk3/jZ0vXQx/PKwPHHvfDEuvDAte+7ru2zpeurnOmllOejkeeciuWRfuOhnF/pAAAAg0lEQVR42mNgoDHImiLAwMDAwMAC4SpEZ51jYPg/lREmb2En9J89FEUL1xcmZO7/88zIXFZpRmSuD6pirQvIXBaZD8hc9nco9ngpoHBnMDAgKWbjYmBAslfs8w1kWZ8LyIqZ/z1A5kq8RTH3vAEDsqzAB2RJRlfU4BJiQFHMx8DAwAAAV3IW3ox6l+sAAAAASUVORK5CYII=" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEX+/v7Px/O4vc6vtcipr8SllOeGcN9WYoxqT9gMeeABAAAAEUlEQVR42mMMfsv80p2hjQEAD+wC+8zKsqgAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////6+f7v7Pvg2/fWzvTOxfK/tO62qeyypOuun+qklOeah+STf+OOeuKJdOCCa94Wzv1MAAAAnUlEQVR42mNgoBNghlBhEu9/MDAwMDAyMDAwMKit+LPvPyPD29MsDAwMDAz3TwunCTD+P88LkWUQYHZWUngYdgnFnH0JTEhcFd4LyLK+3xiQZJkC1iJLspwLQOay3xJAVuzy+gMSlznpDrJaybcOSDzGuO/Ikkz7FzEwIPSq8K1DcdIrASRZJqd/H5C5BrwMyFyeXJRAcxVgYGBgAADEEiGdw7WsLQAAAABJRU5ErkJggg==" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEX39f3t7/O7wNHAte+OeeGBat57Y9x0W9tqT9gf1llpAAAAEUlEQVR42mNwY2AWSmMoEgAABTEBRLt6nRwAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////49/3u6/vj3vjc1fbVzfTMw/HBtu+0puunluihkOeVgeOQfOKKdeGEbt93XtssXV6+AAAAlklEQVR42mNgGBAgwMzAwMDAwDRT/RgDAwNzFCMDAwMDg8fUd5/4GGUXSkNkGZ8+EBIQunzPhBGqi9FIUGBNPwuKSXcTkXmcvwyQufbPBJC56xuReUxvHFC0/hBgYEJww/Z8QJa9j6KV6zeK1nxUa+43MTAgjGLj2YfMFf7/AZmbxo+sU+z+MQEGBgaYD5VOzvzAwMAAAPzFISkshY6GAAAAAElFTkSuQmCC" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEXf2fe9wdK3quyrm+mPmLOAaN58ZN1caJBqT9hnLmnSAAAAEUlEQVR42mM0k2Ly+cDImA8ACDQCAb0Uoi4AAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////39v3t6vrp5fnj3vfg2vfZ0/XSyfPJv/G8sO6wouqsnemikueWg+OJdOCBat4ndZiQAAAAuklEQVR42q3Qvw7BYBQF8NM/6CKIGEpoB2Iz+LPyKN5BeAiztzCJySImk5Rvl6bf0sTS5kYY2xo6fLe7u/2me87RJuCn48/041pOEwBArWZAgOHkxMYZ31E3Ojn1xns21apf22gDwMu96pYVRqOcdhCfPnI77GsqcyIuIftL1vzBKM2YeKrdUygmWHgss6z0hGJG5YgxxdFnBclyPMVMDroHxRSrGymSuTyzcWQpk3yrdXE6NyqQ9gLAD+G/OF/xT4xTAAAAAElFTkSuQmCC" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEXk5u3d3+jf2ve2qeyxo+uTm7Zkb5V9Zd1qT9gfXSZtAAAAEUlEQVR42mNul2X+v5+R2RcADYYCuiJ7/SgAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////39f3u6/vp5frk4Pjf2fbZ0vXVzfTRyPPIvvG9su63quyxo+upmumkk+eciuU5XEdqAAAAmklEQVR42mNgoBVghtLK/38wMDAwMCLLsfgyQRjCDAwMDAz/nFkYGBgYGEzb3k7QYdasNIZw781WTtb/9ISFH65XSVFgbXwIilHnNyLzOF4bIHP5vgsgc+cvRHHhvQAUra8EGJgQXLbfH5C5G/agqP2LopX/BQMDkuINO1GseR+ALMv6/gMyl+PPA2RuwNsPSDo1VgYwMDAwAABvbiNxAFwWgwAAAABJRU5ErkJggg==" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEXp5fm/s+61qOyhqL+ypOuqm+mYn7mkk+dNWoaZ1TVSAAAAEUlEQVR42mN2ZGAxkmcW1wAABBkA3OcJf34AAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////49/318/zu6/vo5Pne2PbZ0vXUzPTLwfHDuO+7r+2xo+ukk+eMd+F6Ytx0W9u47XgXAAAAgElEQVR42mNgGEigVo7CXfv/350zu08LMDAzMDAwMDC/+6gkpMX+nYMRKs+UIiSfaWnFiKzH/RcTEo/Z/z4yl00RxfzMIAZkWf53yFxm2QfIXJb3KNygcwxIXMaEd8hcrj8XkLl2ez+gWCuAJwQ0lyHL1rw7rsCAZNS/rgcMDAwAh0IeVA+eG/YAAAAASUVORK5CYII=" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEX////39/nw8fXUzPSrscahqL92XdtzWtpNWoZoggWBAAAAEUlEQVR42mM012RQEGDR4AAABC0AxoptT2IAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEXu6/vp5fnn4/nm4fjk3/jh3Pfe2Pba1PXX0PXTy/PMwvLFuvDBte+8sO61p+ysnemEyeToAAAAzklEQVR42mNUYkAGTAxU5r57wAqxgYWBgYGBIdDq7Zn3DAzMhRBuuDn//f+MDHcYmAUZGBgYbgr+kpQUEvyoDpE9/e9hkhLDZyYdRqgj/3+WE1L01IBZxMj34b6i4FlGhBe+iF1MZUE4wUnlzwUkrpbuqQ8IR/5/IrAfyc1fn+huYIAr/m/vwfMBSVY4aDeSB38u/b+fAa74/+uZvw8gZJkmKJ7+gOB+3iZwjwGh2FFd4AMSV19T9gFS0LHInLnAwAANDQaGVZ8v32BgYAAA8iY65EEydbAAAAAASUVORK5CYII=" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEXm6O7i3ffT1uHY0fXBxtWVnLegj+aRfeJqT9iy7WVoAAAAEUlEQVR42mM25GBx5mFIZQAABEUA9Yx4GNoAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////29P3s6frm4fje2PbZ0fXOxfLDuO/AtO65rO2ypOunl+iTgOOLduGBat56Ytw9bzkbAAAAh0lEQVR42mNgoDVgxCaowAyhM3geMDAwMBdDFLEuffdI75N0yF4WBgYGBoY/nUIqHwVPM/9HmCWkyBC/EcXEvYuReey/FZC5fFcZmJC4hbtRHHHHAEXrSwZkxWy3ULib9iKr5cCwBlnxxtUoXN4DyFxWhg/IWnleCSBz125B5rGkKTAwMDAAACSlHYbnN4PBAAAAAElFTkSuQmCC" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAFVBMVEXZ0vXMwvK9se6Xn7mfjeaRfeJNWoYnCBT0AAAAEUlEQVR42mMQYmD2ZGf6aAAABEwBicwc1hcAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////5+P349/3y8Pzt6vrl4Pjc1fbY0fXSy/POxfLHvfC/s+6snemah+WRfuKLduGp6hHSAAAAsElEQVR42q2QsQ7BYBRGT2+LkBBiFf60L6BSYe7mAewSb6C7zQt4CRIvYRGLoZMRq02MBjW0cn+7u52cfPnuvY6PPcKfcbxqXADwAJi/gtEA7sscswnTa/aoFnYLO6BfZE8AVGaFffq8b2zWOLpz+dC2eyMXsTBOv70AhCFGbamOWNmhZ58gSYrRbLkb2jZwEUVZ7PVA8Ho+Rm3UQaxsfP75lUkBcFs51hKcptojGOAD7bUbK8VOYBMAAAAASUVORK5CYII=" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEX18/zi3ffMw/K5vs+pr8Wqm+l8haaDbN5NWoalM9lwAAAAEUlEQVR42mNIFmD252BmUgcABYIA+lHzbJcAAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
<div><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcBAMAAACAI8KnAAAAMFBMVEX////29P3n4/ne2PbWz/TMw/LHvfC/s+61p+yrm+mejeaUgeOPe+KJdOCFb99+Z92wk2NOAAAApUlEQVR42mNgoBVghlAm4i8YGBgYGBgZGBgYGDi2vD17n4Hh/x4WBgYGBgYFBhXXDwL/3/JAFL97dp/h+4/7ppcYYYYoCwp82daEbKzkKwMmJG7wuwdIXCbnMx+QuKy6e1C0vlRgQJJ1vvsAicscdAZF7ZsABiTZFN4LSFxmo9UPkNRyvElA1przUwGJx7T+O7Ik2/3nyFyJ/4uRuazTDVDCEBIOAGDvKocf3m/SAAAAAElFTkSuQmCC" alt="" class="finds" width="28" height="28"><img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADBAMAAACkBqiMAAAAG1BMVEX6+/zx7/vc1fbY0fW+s+6voOqDbd+AaN5qT9iYUeIxAAAAEUlEQVR42mMwYmB002KIEAAABGUBDJP09f8AAAAASUVORK5CYII=" alt="" class="nine" width="3" height="3"></div>
</div>
<p class="words">Moved 5 pixels to the right: the plain network says 5, the one with filters says 7. The plain network keeps the answer it has in the middle at 12 of the 17 places, the one with filters at 14.</p>
<p class="key"><span><i class="same"></i>the same answer as in the middle</span><span><i class="other"></i>another answer</span></p>
<div class="room"></div>
<figcaption>Both networks run here in your browser. Each comes from one training with a learning rate of 0.001, so their counts are not those of the table. Of 10,000 new digits the plain one gets 483 wrong and the one with filters 106. In the maps, darker violet means a better fit. Where even the empty paper is violet, the filter has a bias above 0.</figcaption>
</figure>

**Say it:** with about as many weights, filters make a third of the mistakes, because they know an edge wherever it is. Only the last layer still cares about the place, and moved examples teach it not to.

<h2 class="bare">First stop</h2>

You can now explain how a model finds the same shape in many places with only a few weights. Stop here for today if you like. Try these three out loud before you open them.

<details class="qa"><summary>What is the difference between a filter and a feature map?</summary><p>The filter is the small table of weights that slides, here 3&nbsp;×&nbsp;3. The feature map is what comes out: one sum for each place where the filter stood. Training changes the filter. The map is new for every picture.</p></details>
<details class="qa"><summary>A layer gets 16 maps and makes 32, with a window of 3&nbsp;×&nbsp;3. How many weights does it have, and does that depend on the size of the picture?</summary><p>32&nbsp;×&nbsp;(3&nbsp;×&nbsp;3&nbsp;×&nbsp;16 + 1) = 4,640. The size of the picture doesn’t matter, because the same filters are used at every place.</p></details>
<details class="qa"><summary>A network with filters reads a 7 in the middle and fails on the same 7 near the edge. How can that be?</summary><p>The filters still find the strokes. But the plain layer at the end has a separate weight for each place, and it has only seen digits in the middle. Training on moved digits helps, and so does turning each map into one number.</p></details>

<h2 class="bare part">Part 2: Deeper</h2>

Our network has three layers with weights, two of filters and a plain one. Networks that tell a thousand kinds of things apart in photos have 18 of them, or 50, or 152. Let’s find out what happens when we add layers.

Two tools first, because you will meet them in deep networks: a very small window, and several windows side by side.

## A window of one square

Many deep networks use a small trick. Large windows are a lot of work, so they make the stack thinner first.

The tool for that sounds useless: a window of 1&nbsp;×&nbsp;1. It sees one square and none of its neighbours. But it sees that square in every map of the stack. Here it is with three maps, and weights that we chose:

1. At one place, the three maps have the numbers 2, 5 and 1.
2. The filter has the weights 1, 0 and −1.
3. Multiply and add up: 2&nbsp;×&nbsp;1 + 5&nbsp;×&nbsp;0 + 1&nbsp;×&nbsp;(−1) = 1. This goes into the new map, at the same place.

So a **1&nbsp;×&nbsp;1 convolution** doesn’t look around. It mixes the maps, here “take the first, and subtract the third”. With eight such filters, a stack of 32 maps becomes a stack of eight mixtures.

What does that save? Say we want to get from 32 maps to 64, with a window of 5&nbsp;×&nbsp;5, on maps of 14&nbsp;×&nbsp;14 squares. [](#fig-thin) has two ways to do it:

- **Straight there.** Each filter has 5&nbsp;×&nbsp;5&nbsp;×&nbsp;32 = 800 weights, and at every place each of them is one multiplication. 14&nbsp;×&nbsp;14 places, times 800 weights, times 64 filters: that is about 10 million.
- **With a stop at eight maps.** The 1&nbsp;×&nbsp;1 filters need 14&nbsp;×&nbsp;14&nbsp;×&nbsp;32&nbsp;×&nbsp;8, about 50,000. After that, each large filter is only 8 deep and has 5&nbsp;×&nbsp;5&nbsp;×&nbsp;8 = 200 weights. 14&nbsp;×&nbsp;14 places, times 200, times 64 is about 2.5 million. Together that is about a quarter of the work.

But now everything has to fit through eight maps. Something can get lost there, and training decides what to keep.

<figure class="figure" id="fig-thin" data-draw="torch3/thin">
<figcaption>First, one place in three maps, with weights that we chose. Below it, the two ways from 32 maps to 64, and the work for each.</figcaption>
</figure>

```python
place = torch.tensor([2., 5., 1.]).reshape(1, 3, 1, 1)
w = torch.tensor([1., 0., -1.]).reshape(1, 3, 1, 1)
print(F.conv2d(place, w).item())

def road(maps, out, window):
    return nn.Sequential(
        nn.Conv2d(maps, 8, 1), nn.ReLU(),
        nn.Conv2d(8, out, window, padding="same"))
```

`road` puts the thin stop and the large window into one part, for the next section. `padding="same"` works out the rim by itself, so that the maps keep their size.

```text printed
1.0
```

**Say it:** a 1&nbsp;×&nbsp;1 filter looks at one place, through the whole stack. It mixes many maps into a few, and then the large window has less to do.

## Several windows at once

Which window is the right one? A window of 3&nbsp;×&nbsp;3 is good for edges. A window of 5&nbsp;×&nbsp;5 can see more of a curve. You can also take both, and training decides what to listen to:

1. The same stack goes down four roads at once.
2. The first road has only 1&nbsp;×&nbsp;1 filters. The second makes the stack thin and then uses 3&nbsp;×&nbsp;3, the third does the same with 5&nbsp;×&nbsp;5. The fourth pools and then mixes with 1&nbsp;×&nbsp;1.
3. Every road keeps the height and the width. The pooling does too, because here its window of 3&nbsp;×&nbsp;3 moves by one square at a time, with a rim, and doesn’t jump from block to block.
4. So the results fit on one stack: 8&nbsp;+&nbsp;16&nbsp;+&nbsp;8&nbsp;+&nbsp;8 = 40 maps. The next layer looks through all 40.

This is an **Inception module**, from a [paper of 2014](https://arxiv.org/abs/1409.4842), here with sizes of our own. [](#fig-roads) has the four roads.

<figure class="figure" id="fig-roads" data-draw="torch3/roads">
<figcaption>What comes in goes down all four roads. White is the pooling, which has no weights.</figcaption>
</figure>

<details class="numbers"><summary>The four roads in code</summary>

```python
class Inception(nn.Module):
    def __init__(self, maps):
        super().__init__()
        self.one = nn.Conv2d(maps, 8, 1)
        self.three = road(maps, 16, 3)
        self.five = road(maps, 8, 5)
        self.pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.thin = nn.Conv2d(maps, 8, 1)

    def forward(self, x):
        roads = [self.one(x), self.three(x),
                 self.five(x), self.thin(self.pool(x))]
        return torch.cat(roads, dim=1)
```

`maps` says how thick the stack is that comes in. `stride=1, padding=1` is the pooling that moves by one square, with a rim. In `forward` all four roads get the same `x`, and `torch.cat` lays their four stacks on each other. `dim=1` means along the maps. (In `[batch, channels, height, width]` we count from 0, so the channels are number 1.)

</details>

**Say it:** if you don’t know which window is best, use several side by side and lay their maps on one stack.

## Deeper got worse

Now we go deep. We take a small network and only make it longer: 8 layers, 20, 32, 44. Guess what happens to its mistakes.

It should at least not get worse. If the extra layers change nothing and pass on what they get, the long network is exactly as good as the short one.

[](#fig-deeper) has the result. Follow the red line in the first chart. It counts mistakes on 10,000 of the digits that the network had learned from. With 8 layers it got 204 of them wrong after one epoch, and with 44 layers 1,060. After six epochs the gap is smaller, but still there: 76 and 224.

<figure class="figure" id="fig-deeper" data-draw="torch3/deeper">
<figcaption>The same narrow network with more and more layers, always after one epoch, with 16 maps everywhere. Average of three runs, here and in the text. The thin lines go from the best run to the worst. A shortcut, which comes next, has no weights, so both networks of one depth are the same size.</figcaption>
</figure>

The second post had a network that learned its birds by heart. This is something else. The long network gets even the digits wrong that it **has learned from**.

The people who found the repair had a suspicion: “change nothing” is hard to learn. A layer starts with random weights, so what comes out looks nothing like what went in. To pass a map on as it is, a filter needs a 1 in the middle and 0 everywhere else, and dozens of layers in a row would have to find that.

**Say it:** a longer network should at least not be worse. Ours was, even on the digits that it had learned from. So it hadn’t learned them by heart. It had learned too little.

## A road around the block

The repair is a plus sign. A block of layers no longer has to make the whole result. It makes only what should be **added**:

**what comes out = what went in + what the block makes of it**

Take a block that multiplies by 0.1. (We made it up, to keep the sums easy.)

1. A 5 goes in, and the block makes 0.5 of it.
2. Without the plus, 0.5 is all that comes out. The 5 is gone.
3. With the plus, 5 + 0.5 = 5.5 comes out. The 5 is still there, with a small change.

If a block has nothing to add, it only has to make 0, and for that its weights can stay near 0. Now “change nothing” is the easiest thing to learn.

The plus also helps on the way back. You may remember from the first post that a plus passes the blame on as it is:

1. A blame of 2 arrives at the end.
2. Over the shortcut it goes back whole: 2.
3. Through the block it is multiplied by 0.1, and 0.2 is left.
4. The 5 was used in two places, so its blame is added up: 2 + 0.2 = 2.2. Without the plus it would be 0.2.

The line around the block is a **shortcut**, or **residual connection**. (The residual is the rest, what is still missing.) A network made of such blocks is a **ResNet**, from a [paper of 2015](https://arxiv.org/abs/1512.03385). [](#fig-shortcut) has both ways, there and back.

<figure class="figure" id="fig-shortcut" data-draw="torch3/shortcut">
<figcaption>Our made-up block, alone and with a shortcut. The dark arrows go forward, the red ones carry the blame back.</figcaption>
</figure>

Now look at the green line in [](#fig-deeper). With shortcuts, 44 layers make 220 mistakes after one epoch, not 1,060, and 71 after six, not 224. But look once more: after one epoch, 8 layers do even a little better, with 179. On these digits, more layers bring our small network nothing. What the shortcuts give you is depth that does hardly any harm.

### Fifteen blocks in code

First the network without shortcuts, with 30 layers in the middle. Together with one layer at the start and one at the end that makes 32.

```python
torch.manual_seed(1)

def layer():
    return nn.Sequential(
        nn.BatchNorm2d(16), nn.ReLU(),
        nn.Conv2d(16, 16, 3, padding=1))

def network(middle):
    return nn.Sequential(
        nn.Conv2d(1, 16, 4, stride=4),
        *middle,
        nn.ReLU(), nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10))

plain_deep = network([layer() for i in range(30)])
```

The first layer has a window of 4 and steps of 4, so it cuts the digit into 7&nbsp;×&nbsp;7 places. After that nothing changes in size. (The star in `*middle` lays the parts of the list out one by one.)

New is `nn.BatchNorm2d(16)`. **[Batch norm](https://arxiv.org/abs/1502.03167)** takes the numbers of one map in all 64 pictures of the hand, subtracts their average and divides by their **spread** (how far a typical number is from the average). So most of them end up between about −2 and 2, whatever came in. The first post did this with the penguins and called it **standardising**. (Then it multiplies each map by one weight and adds another, so that training can choose a better size. That makes 32 weights in each of these layers.)

The second post promised you another layer that behaves differently while it learns. This is the one. In training, its answer for one picture depends on the others in the hand. In use, a picture may come alone. So batch norm remembers average and spread from the training, and `model.eval()` tells it to use those. (Dropout, from the second post, needs the same switch. It works only during training.)

Now the block with the shortcut. In [](#video-residual), watch the 5. It takes two roads, and the plus joins them again.

<figure class="figure video" id="video-residual" data-video="pytorch-from-zero-3/residual">
<figcaption>We made up the 5, the × 0.1 and the blame of 2, as in the drawing. The bars count the mistakes after one epoch, on 10,000 of the 60,000 digits that the networks learned from, average of three runs. The maps are real, one of 16 for the first test digit.</figcaption>
</figure>

```python
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            layer(), layer())

    def forward(self, x):
        return x + self.layers(x)
```

It is a plan like [the model of the first post](/posts/2026/pytorch-from-zero-1.html#your-own-model-as-a-class). `__init__` makes two of the layers from above, each with batch norm, a bend and filters. `forward` has the plus: what went in, and what the two layers make of it.

Fifteen such blocks have the same 30 layers as before. We train both networks once through 10,000 digits. (Not all 60,000, so that it doesn’t take long. That’s why they make more mistakes here than in the drawing.)

```python
torch.manual_seed(1)
some = TensorDataset(pictures[:10000], answers[:10000])

deepnet = network([Block() for i in range(15)])
for model in [plain_deep, deepnet]:
    train(model, some, epochs=1)
    print(count(model),
          wrong(model, pictures[:10000], answers[:10000]),
          wrong(model, new_pictures, new_answers))
```

```text printed
78682 5388 5451
78682 404 569
```

Each line has the number of weights, then the mistakes on the 10,000 digits it learned from, then on 10,000 new ones. The network without shortcuts gets more than half of them wrong, the one with shortcuts about one in twenty.

That is one start, and luck plays a part. On the digits they learned from, the first network had between 2,688 and 6,143 mistakes from three other starts. The second one, with exactly as many weights, had between 383 and 464.

<details class="numbers"><summary>For the curious: is it the vanishing gradient?</summary>

In the second post the blame shrank at every sigmoid, until the first layers hardly learned. Could it get lost here too? We measured the slopes in the first layer, before the first step of training. Without batch norm, and with the start weights that PyTorch gives, they do fade: with 32 layers they are about ten billion times smaller than with 8. (With start weights made for ReLU they are only about four times smaller.) With batch norm the blame doesn’t fade, it grows: with 44 layers the slopes are about 270 times larger than with 8, and with shortcuts only 3.5 times. That may be a part of the trouble. The authors of the ResNet paper suspect that long networks without shortcuts learn, but extremely slowly.

</details>

Two more things to know when you read other people’s networks:

- **The two roads must end in the same shape**, or the plus can’t work. When a block changes the size or the number of the maps, a 1&nbsp;×&nbsp;1 filter on the shortcut brings `x` into the new shape.
- **Add or stack.** A ResNet adds the old maps to the new ones. The blocks of a chat model add in the same way, to the row of numbers that they keep for each word. A [DenseNet](https://arxiv.org/abs/1608.06993) lays them on top of each other, with `torch.cat`.

**Say it:** a shortcut lets each block only add something to what is there. A block with nothing to add does no harm, and so a network can be very deep.

## Borrow a trained network

For a small job nobody trains a large network from nothing. You take one that has already learned to see, and give it a new last layer.

```python
from torchvision.models import resnet18

big = resnet18(weights="DEFAULT")
big.requires_grad_(False)
big.fc = nn.Linear(512, 10)
```

`resnet18` has 18 layers and has learned from more than a million photos. `requires_grad_(False)` keeps its weights as they are. `fc` is its last layer. We put a new one in its place, with ten scores out and 512 numbers in, because `resnet18` ends with 512 maps and takes the average of each. So of eleven million weights, only 5,130 have to learn. (The first call downloads 45 MB.)

<details class="numbers"><summary>Before you use it with your own pictures</summary>

- **They must look like the ones it knows:** three colours, 224&nbsp;×&nbsp;224 squares, standardised in the same way. `ResNet18_Weights.DEFAULT.transforms()`, also from `torchvision.models`, does the last two.
- **Keep it on `eval()`.** Our `train` switches the whole model to `train()`. For a borrowed network write `model.eval()` there. Otherwise its batch norm goes on changing its averages, although its weights stay as they are.

</details>

**Say it:** the filters of a trained network already see edges, corners and textures. You keep them, and train only a new last layer for your own answers.

<h2 class="bare">Second stop</h2>

You can now explain three ideas that you meet again and again in networks that see: a thin stop, several windows, and a shortcut. Three questions:

<details class="qa"><summary>A window of 1&nbsp;×&nbsp;1 sees no neighbours. What is it good for?</summary><p>It looks through all the maps at one place and mixes them. So it can turn a thick stack into a thin one, and the large window that follows has less to do.</p></details>
<details class="qa"><summary>A network with 44 layers is worse than one with 8. How can you tell whether it has learned its examples by heart?</summary><p>Test it on the examples it has learned from. If it had learned them by heart, it would get those right. Ours got them wrong too, so it had learned too little.</p></details>
<details class="qa"><summary>Why is it easy for a block with a shortcut to change nothing?</summary><p>What went in is added at the end anyway. The block only has to make 0, and weights near 0 do that.</p></details>

<h2 class="bare part">Part 3: Reading one letter at a time</h2>

A picture is there all at once. A word comes one letter after the other, and the order counts: *listen* and *silent* have the same letters.

The idea of this post still helps. A plain layer would need weights for the first letter, others for the second, and it wouldn’t know what to do with a longer word. So we use the same few weights again, this time at every letter. One thing has to be added. The next section shows what is missing.

## One letter isn’t enough

Take the word *mississippi* and cover it with your hand. You see one letter only, an **s**. Which letter comes next?

You can’t know. You would need to know what came before.

How good can a model get that sees one letter and nothing else? It gives the same answer every time it sees the same letter. So the best it can do is to say what comes most often:

- After **m** comes i. That is right 1 time of 1.
- After **i** comes s, s and p. Say s, and you are right 2 times of 3.
- After **s** comes s, i, s and i. Say s or i, and either way you are right 2 times of 4.
- After **p** comes p and i. That is 1 of 2.

Together that is 6 of 10. No training can beat it. We tried it with a network of 176 weights, from 20 starts, and got exactly 6 of 10 every time.

**Say it:** the same letter can need two different answers. A model that sees only one letter can’t tell them apart.

## A note that goes along

When you read, you keep in mind what came before. We give the model something like it: a short row of numbers, its **note**. After each letter it writes the note again, from the letter and from the old note. ([RNNs, transformers, MoE and loops](/posts/2026/rnn-to-moe.html#an-rnn-carries-a-note) shows what fits into such a note, and what gets lost.)

Let’s work it out for *miss*, the first four letters. Our note has two numbers, and at the start both are 0. Each letter has two numbers as well. We chose them: m is (1, 0), i is (0, 1), s is (−1, 0) and p is (0, −1). At each letter there are three steps:

1. **From the old note.** The new first number gets half of the old first minus half of the old second. The new second number gets half of both, added up.
2. **Add the letter’s own two numbers.**
3. **Bend.** We use **tanh**, which squashes every number to between −1 and 1, so the note can’t grow without end. The computer works it out: 0 stays 0, 0.5 becomes 0.46, 1 becomes 0.76, 2 becomes 0.96.

Take the i. The old note is 0.76 and 0. Half of 0.76 minus half of 0 is 0.38, and half of 0.76 plus half of 0 is 0.38 too. Add the i, which is (0, 1), and we have 0.38 and 1.38. After the bend it is 0.36 and 0.88. [](#table-note) has the note after each letter.

| Letter | From the old note | With the letter added | After the bend: the new note |
| --- | --- | --- | --- |
| **m** (1, 0) | 0, 0 | 1, 0 | 0.76, 0 |
| **i** (0, 1) | 0.38, 0.38 | 0.38, 1.38 | 0.36, 0.88 |
| **s** (−1, 0) | −0.26, 0.62 | −1.26, 0.62 | −0.85, 0.55 |
| **s** (−1, 0) | −0.70, −0.15 | −1.70, −0.15 | −0.94, −0.15 |

*Table: The note after each letter of “miss”, worked out with our own weights. {#table-note .stack}*

Look at the last two rows. It is the same letter with the same weights, and yet the note is another one: −0.85 and 0.55 after the first s, −0.94 and −0.15 after the second. Now the two can be told apart. A layer that reads the note can say “s” the first time and “i” the second. That is all we were missing. [](#fig-cell) goes through the four letters, with the three steps for each.

<figure class="figure" id="fig-cell" data-draw="torch3/cell">
<figcaption>First the cell as a loop. Then the same cell drawn four times, once for each letter. The green answers are the ones we want. This cell isn’t trained, so it doesn’t give them yet.</figcaption>
</figure>

Three names go with this. The part that writes the note is the **cell**. The note is usually called the **hidden state**. And a network that sends its own note back into itself is a **recurrent neural network**, or **RNN**.

The same weights have worked at every letter. So on the way back each of them gets blame from every letter, and it is added up. It is the rule from the shortcut: what is used in several places gets blame from each place.

```python
table = torch.tensor([
    [1., 0.],     # m
    [0., 1.],     # i
    [-1., 0.],    # s
    [0., -1.]])   # p
w = torch.tensor([[0.5, -0.5],
                  [0.5, 0.5]])
note = torch.zeros(2)
for letter in [0, 1, 2, 2]:    # m i s s
    both = table[letter] + w @ note
    note = torch.tanh(both)
    print(note)
```

Each row of `table` is one letter, and `w` holds the four weights for the old note. The two lines in the loop that begin with `both` and `note` are the whole cell. (`@` multiplies each row of `w` with the note and adds up, as in the second post.)

```text printed
tensor([0.762, 0.000])
tensor([0.363, 0.881])
tensor([-0.851,  0.553])
tensor([-0.936, -0.148])
```

`nn.RNN` is the same loop, ready-made. We copied our numbers into it, and it wrote the same four notes. (The notebook has that check.)

**Say it:** the cell makes a new note from the old note and the next letter, always with the same weights. So the same letter can lead to a different note.

## From letters to numbers

We chose two numbers for each letter. Who chooses them in a real model?

You could number the letters: m is 0, i is 1, s is 2, p is 3. But a model multiplies, and then p would count three times as much as i, which means nothing.

So we use the number only to look something up. There is a table with one row for each letter, and the model takes the row. This table is an **embedding**. Its numbers are weights like all others: they start at random, and training sets them.

In older code you often see a row of zeros with a single 1, called **one-hot**. For s it is 0, 0, 1, 0. Multiply it with the table, and what is left is the row of the s. So it does the same thing as looking it up, only with more work.

```python
torch.manual_seed(1)

word, letters = "mississippi", "misp"
ids = torch.tensor([letters.index(c) for c in word])
table = nn.Embedding(4, 3)
one_hot = F.one_hot(ids[2], 4).float()

with torch.inference_mode():
    print(table(torch.arange(4)))
    print(table(ids[2]))
    print(one_hot)
    print(one_hot @ table.weight)
    print(table(ids).shape)
```

`nn.Embedding(4, 3)` is a table for four letters with three numbers each. `ids` is our word as numbers, and `ids[2]` is its first s.

```text printed
tensor([[ 0.661,  0.267,  0.062],
        [ 0.621, -0.452, -0.166],
        [-1.523,  0.382, -1.028],
        [-0.563, -0.892, -0.058]])
tensor([-1.523,  0.382, -1.028])
tensor([0., 0., 1., 0.])
tensor([-1.523,  0.382, -1.028])
torch.Size([11, 3])
```

First the whole table, then its third row, twice: once looked up, once by multiplying. And the whole word becomes a table of 11 rows, with three numbers in each.

### Read the shapes

This is where most people get lost, so take it slowly. An RNN with a note of eight numbers reads a batch of two words, “miss” and “imps”. It hands back two things: all the notes, and the last one. [](#fig-shapes) has the shape at each stop. First there are only words and letters. Then the shape is words, letters, numbers.

<figure class="figure" id="fig-shapes" data-draw="torch3/shapes">
<figcaption>Each square is one number, and the darker it is, the larger the number. The violet arrow is the order of reading. It is the same RNN for both words, before any training. The last note of each word is also the last row of all its notes.</figcaption>
</figure>

Two things are easy to get wrong:

- **The last note has another order:** layers, words, numbers. We have one layer, so the first number is 1, and `last[0]` takes it away.
- **`batch_first=True` puts the words first.** Without it PyTorch expects the letters first and the words second. Forget it, and nothing crashes. With “miss” and “imps” it would take the first letter of each word as one word, then the second letters: “mi”, “im”, “sp” and “ss”. The notes mean nothing then.

**Say it:** an embedding is a table with one row of numbers for each letter, and training sets the numbers. A word becomes a small table: one row for each of its letters.

## Teach it one word

Now we train an RNN to say the next letter at every place in *mississippi*. What goes in is the first ten letters, and the right answers are the last ten. So it reads m and should say i, then it reads i and should say s, and so on.

```python
torch.manual_seed(1)

x, y = ids[:-1].reshape(1, 10), ids[1:]

class Speller(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(4, 3)
        self.rnn = nn.RNN(
            3, 8, batch_first=True)
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        x = self.table(x)
        notes, last = self.rnn(x)
        return self.out(notes)
```

The first line has what goes in, one word of ten letters, and the ten right answers: for each letter the one that follows. The model has three parts: the table, a cell that keeps a note of eight numbers, and a last layer that makes four scores from a note, one for each letter. We need an answer at every letter, so all the notes go to the last layer, and `last` isn’t used here.

```python
print(x)
print(y)
print(Speller()(x).shape, count(Speller()), "weights")
```

```text printed
tensor([[0, 1, 2, 2, 1, 2, 2, 1, 3, 3]])
tensor([1, 2, 2, 1, 2, 2, 1, 3, 3, 1])
torch.Size([1, 10, 4]) 152 weights
```

Why is there a layer on top of the note? We could use four numbers of the note directly as scores. But tanh keeps each of them between −1 and 1. So at best the right letter has 1 and the three others have −1. A softmax makes a share of 71% out of that, and the model could never be more than 71% sure. The last layer can make the scores as large as it needs.

[](#video-spell) has the whole training. Watch the row “it says”. At first every guess is an i, and the double p comes last.

<figure class="figure video" id="video-spell" data-video="pytorch-from-zero-3/spell">
<figcaption>The real run of this code, all 61 steps. Each column is one letter on its way through the model. In the table and in the notes, darker means larger. The red bars are the loss at each place.</figcaption>
</figure>

The loss and the five lines are the ones you know. The loss compares ten guesses with ten answers and takes the average.

```python
torch.manual_seed(5)

model = Speller()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.02)
for step in range(61):
    guess = model(x)[0]
    loss = loss_fn(guess, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 10 == 0:
        best = guess.argmax(1)
        says = [letters[i] for i in best]
        print(step, "".join(says))
```

```text printed
0 iiiiiiiiii
10 issississi
20 issississi
30 ississispi
40 ississippi
50 ississippi
60 ississippi
```

After 40 steps it says *ississippi*, and all ten are right. The model with one letter was stuck at 6, and it had more weights, 176 against 152. The difference is the note.

(How lucky was this start? We tried 20 starts, this one among them. All of them got the word right within 300 steps, and 19 of them within 100.)

It has learned one word, by heart. But the note works, and now we can give it something harder.

**Say it:** to guess the next letter, give the RNN the word and compare each guess with the letter one place further. The note tells it which s this is.

<h2 class="bare">Third stop</h2>

You can now explain how a model reads letter by letter, and why it needs a note for that. Three questions:

<details class="qa"><summary>A word has 5 letters, and the next one has 12. Does the RNN need more weights for the longer one?</summary><p>No. It uses the same cell at every letter, only more often.</p></details>
<details class="qa"><summary>What does <code>nn.Embedding(30, 16)</code> do, and how many weights does it have?</summary><p>It is a table with 30 rows, one for each letter or sign, and 16 numbers in each row. That makes 480 weights. Training sets them.</p></details>
<details class="qa"><summary>The RNN reads three words of 9 letters, with a note of 20 numbers. What are the shapes of all the notes and of the last one?</summary><p><code>[3, 9, 20]</code> with <code>batch_first=True</code>, and <code>[1, 3, 20]</code>. In the second one the 1 is the number of layers.</p></details>

<h2 class="bare part">Part 4: A whole word in, one answer out</h2>

Now the model gets a whole name and gives one answer. It works in the same way for a comment that is friendly or angry, or for a message that is spam or not.

## Which country is this town in?

A game again. Here are five towns, written as our model gets them: **miyazaki**, **aschaffenburg**, **villajoyosa**, **inowroclaw**, **guildford**. Which countries are they in? You can choose from Brazil, Britain, France, Germany, India, Italy, Japan, Poland, Spain and Turkey.

<details class="qa"><summary>The five countries</summary><p>Japan, Germany, Spain, Poland, Britain.</p></details>

You have probably never been to all five, and still you had an idea for some of them. What did you look at? Perhaps at the end of a name, a “burg” or a “ford”. A model can learn to see that too.

Our data has 19,000 names of places, 1,900 from each country, in small letters and without accents. The model learns from 15,200 of them. Another 1,900 are for choosing settings, such as the learning rate, and 1,900 are for the test. Whoever guesses blindly gets 10% right.

In Part 3 the RNN gave an answer after each letter. Now we want only one, at the end. [](#fig-ways) has both ways, and a third.

<figure class="figure" id="fig-ways" data-draw="torch3/ways">
<figcaption>Three ways to use the same chain of cells. In the third, a first chain reads and a second one writes. For some years, translation programs worked like this.</figcaption>
</figure>

The start is as before: look up the row of each letter, and write the note again at each one. After the last letter, the note has something of every letter in it. **Only this last note goes on.** One plain layer turns it into ten scores, and a softmax makes shares of them. [](#fig-last) does this for *osaki*, a name that the model has never seen.

<figure class="figure" id="fig-last" data-draw="torch3/lastNote">
<figcaption>Five letters, five notes, one answer. The reader is the one that we build now, after its training. The darker a square, the bigger the number.</figcaption>
</figure>

```python
import pandas as pd
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

HOME = ("https://raw.githubusercontent.com/arunslb123/"
        "arunprakashai/main/public/data/pytorch/")

towns = pd.read_csv(HOME + "towns.csv")
signs = " '-abcdefghijklmnopqrstuvwxyz"
countries = sorted(set(towns["country"]))

def to_ids(name):
    numbers = [signs.index(c) + 1 for c in name]
    return torch.tensor(numbers)

names = [to_ids(name) for name in towns["name"]]
y = [countries.index(c) for c in towns["country"]]
y = torch.tensor(y)
```

(`pd` is pandas, ready-made code for tables, and `HOME` is the address of our data, as in the first two posts.) First every sign gets a number: the space, the apostrophe, the hyphen and the 26 letters. We add 1, because the 0 is needed for something else soon. Every country gets a number too, from 0 to 9.

```python
print(towns.head(3))
print(names[0])
print(y[0], "of", len(countries), "countries")
```

```text printed
                name country
0        itapororoca  Brazil
1  benalua de guadix   Spain
2          chalifert  France
tensor([12, 23,  4, 19, 18, 21, 18, 21,
        18,  6,  4])
tensor(0) of 10 countries
```

The model is the one from Part 3, with other sizes and one other line. [](#video-towns) follows a name through it. Look at the note, a row of 115 stripes: every letter changes it. At the end we change one letter, and the answer changes too.

<figure class="figure video" id="video-towns" data-video="pytorch-from-zero-3/towns">
<figcaption>This reader after training. It gets 71% of the new names right. It had never seen “westerburg”, and “westerbury” is a name that we made up.</figcaption>
</figure>

```python
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(30, 16)
        self.rnn = nn.RNN(
            16, 115, batch_first=True)
        self.out = nn.Linear(115, 10)

    def forward(self, x):
        x = self.table(x)
        notes, last = self.rnn(x)
        return self.out(last[-1])
```

The table has 30 rows now, one for each sign and one for the 0. The line that matters is the last one: only `last[-1]` goes on, the note after the last letter. (`last` has one note for each layer, and we have only one layer.) The whole reader has 16,935 weights.

**Say it:** the note after the last letter has seen the whole name. One plain layer turns it into the answer.

## Names of different lengths

We want to train in hands of 64 names, and a hand has to be one table with straight edges. But *ely* has three letters and *shimonoseki* has eleven. So short names are filled up with zeros at the end. This is called **padding** too, like the rim around a picture.

What does the RNN do with the zeros? It doesn’t know that the name is over. It reads on, and writes its note again for each empty place. `last` is the note after all of them.

[](#fig-padding) shows how much harm that does. We trained the same reader twice for ten epochs, from three starts each. When it used the note after the last column, it got 50% of the new names right. When it used the note after the last letter of each name, it got 70%.

<figure class="figure" id="fig-padding" data-draw="torch3/padding">
<figcaption>The table is as wide as the longest of the four names. A red arrow is a stretch of empty places that the model reads after the name is over. In our code all names lie in one table of 20 columns, so there <em>ely</em> has 17 empty places. The bars are for that table: a plain RNN after ten epochs, average of three starts.</figcaption>
</figure>

You would expect the short names to suffer most, because they are followed by the most zeros. But look at the bars: they lose 11 points, and the longest lose 27. Most of the harm is done in the training. Nearly every name there ends in zeros, so the reader learns less about all names. And the short names had less to lose: a name of three to five letters says little, so even the good reader gets only 46% of them right. (More training helps the first reader, but after 30 epochs it is still behind.)

Three epochs are enough to see it. We count the wrong ones among the short names, because they have the most empty places. The test has 435 names with six signs or fewer.

```python
torch.manual_seed(1)

x = pad_sequence(names, batch_first=True)
print(x.shape)
print(x[0])

data = TensorDataset(x[:15200], y[:15200])
x_test, y_test = x[17100:], y[17100:]
model = Reader()
train(model, data, epochs=3)

short = (x_test > 0).sum(1) <= 6
print(wrong(model, x_test[short], y_test[short]),
      "of", short.sum().item(), "short names wrong")
```

`pad_sequence` fills up with zeros. The test names are the last 1,900. `(x_test > 0).sum(1)` counts the letters in each row.

```text printed
torch.Size([19000, 20])
tensor([12, 23,  4, 19, 18, 21, 18, 21,
        18,  6,  4,  0,  0,  0,  0,  0,
         0,  0,  0,  0])
327 of 435 short names wrong
```

The repair is to tell the RNN how long each name is. [](#video-pack) shows what `pack_padded_sequence` does. Look at the notes of the three short names while the reader goes on through the empty places. They start different and end nearly the same.

<figure class="figure video" id="video-pack" data-video="pytorch-from-zero-3/pack">
<figcaption>The trained reader of this code, and four names that it had never seen. Each stripe is one of the 115 numbers of a note. It learned with packed names. The first reading shows what happens when it reads on through the empty places.</figcaption>
</figure>

```python
class PackedReader(Reader):
    def forward(self, x):
        lengths = (x > 0).sum(1)
        packed = pack_padded_sequence(
            self.table(x), lengths.cpu(),
            batch_first=True,
            enforce_sorted=False)
        notes, last = self.rnn(packed)
        return self.out(last[-1])
```

The parts are those of `Reader`. Only the way of the data is new. We count the letters of each name, the numbers above 0. `pack_padded_sequence` gets these lengths, so that the RNN stops where a name stops. (They have to lie on the normal chip, the CPU.) With `enforce_sorted=False` the names can come in any order. Now `last` is the note after the last **letter** of each name.

```python
model = PackedReader()
train(model, data, epochs=3)
print(wrong(model, x_test[short], y_test[short]),
      "of", short.sum().item(), "short names wrong")
```

```text printed
241 of 435 short names wrong
```

It was 327. But **take the note at the same place in training and in use.** We trained a reader with the note after the last letter, and then used its note after the last column. It fell from 70% to 19%, and PyTorch didn’t say a word.

<details class="numbers"><summary>When you do this with your own data</summary>

Fill up each hand by itself. A `DataLoader` takes a function called `collate_fn` that makes a table out of the 64 names in a hand. Then the table is only as wide as the longest of them. (`padding_idx=0` in the `nn.Embedding` keeps the row for the 0 at zero.)

</details>

**Say it:** short names are filled up with zeros so that a hand fits into one table. Tell the RNN where each name ends, or it goes on reading.

## A note with gates

Our cell writes its whole note again at every letter. In a name of eleven letters, what the first one left behind is mixed and squashed ten times. It would be better if the cell could leave a part of the note alone.

That is what a **gate** is for. It is a number between 0 and 1, and it says how much of the old note stays. [](#fig-gate) has an example that we made up, for one number of the note:

1. The old note has 0.5 here. The cell would like to write 0.9.
2. The gate is 0.8. So 0.8 of the old stays, and 0.2 of the new comes in.
3. 0.8&nbsp;×&nbsp;0.5 + 0.2&nbsp;×&nbsp;0.9 = 0.40 + 0.18 = 0.58.

<figure class="figure" id="fig-gate" data-draw="torch3/gate">
<figcaption>What stays of the old number, and what comes in of the new one.</figcaption>
</figure>

With a gate of 1 the old number stays as it is. With a gate of 0 it is replaced. Each number of the note has its own gate. The cell works them out again at every letter, with weights that are trained, and squashes each one to between 0 and 1 with the **sigmoid**, the squash of the second post.

This cell is the **GRU**, from a [paper of 2014](https://arxiv.org/abs/1406.1078). (It has a second gate, which says how much of the old note is used to work out the new one.) The **LSTM** is older. It has three gates, and besides its note it keeps a copy, which is all that the rest of the model sees. [Here you can see both at work](/posts/2026/rnn-to-moe.html#the-lstm-edits-the-note). In code you write `nn.GRU` where it said `nn.RNN`. For `nn.LSTM` a second line of our reader changes, because it hands you both at the end: `notes, (last, note) = self.rnn(packed)`. Here `last` is the copy, and the answer comes from it. (PyTorch calls the copy the **hidden state** and the note the **cell state**.)

Do gates keep a note? The empty places are a good test. With the note after the last column, the plain RNN fell from 70% to 50%. The GRU got 74% either way. (Each of the two had the learning rate that suited it best.) So with gates, what the cell has read gets across the empty places. But its note doesn’t stand still there. Take the GRU that learned with the last column, and read its note right after the last letter: only 63% are right. It goes on working through the empty places.

There are two more ways to build a stronger reader:

- **Two layers.** A second cell reads the notes of the first, letter by letter. In code that is `num_layers=2`.
- **Both directions.** One cell reads from the front, another from the back, with `bidirectional=True`. Then there are two last notes, `last[0]` and `last[1]`. `torch.cat([last[0], last[1]], dim=1)` lays them side by side, and the plain layer gets twice as many numbers. (The notebook has this in code.)

Which one is best for our towns? Each gets three epochs, and all have about 16,900 weights.

```python
torch.manual_seed(1)

cells = {
    "RNN": nn.RNN(16, 115, batch_first=True),
    "two layers": nn.GRU(16, 39, num_layers=2,
                         batch_first=True),
    "GRU": nn.GRU(16, 64, batch_first=True)}
for name, cell in cells.items():
    model = PackedReader()
    model.rnn = cell
    model.out = nn.Linear(cell.hidden_size, 10)
    train(model, data, epochs=3)
    mistakes = wrong(model, x_test, y_test)
    print(name, count(model), mistakes)
```

```text printed
RNN 16935 720
two layers 16909 699
GRU 16874 683
```

The last number is how many of the 1,900 test names are wrong. The gates help a little, and a second layer doesn’t help more. Both directions don’t either, as you will see in [](#fig-towns). (On long texts the blame can also grow from step to step, until training breaks. `nn.utils.clip_grad_norm_` puts a limit on it.)

`model` is now the GRU. We ask it for three names.

```python
def ask(name):
    x = to_ids(name).reshape(1, -1)
    with torch.inference_mode():
        shares = model(x)[0].softmax(0)
    best = shares.argmax().item()
    print(name, countries[best], f"{shares[best]:.0%}")

for name in ["miyazaki", "guildford", "sapporo"]:
    ask(name)
```

```text printed
miyazaki Japan 80%
guildford Britain 67%
sapporo Italy 44%
```

Sapporo is in Japan. But the model doesn’t know any cities. It has only letters to go by, and for this name they point the wrong way.

In [](#fig-town) you can ask it yourself. Take a ready name first and go through the columns from left to right. Each column is the answer after one more letter. Then type the name of the place where you live.

<figure class="figure" id="fig-town" data-demo="torch3:town">
<p class="ask">The network reads the name “wladyslawow” letter by letter.</p>
<p class="small">If the name ended here, it would say (in %)</p>
<div class="reading" style="--n:11;--at:10"><div class="country head"><p class="small">It reads</p>
<div class="letters"><span>w</span><span>l</span><span>a</span><span>d</span><span>y</span><span>s</span><span>l</span><span>a</span><span>w</span><span>o</span><span aria-current="true">w</span></div>
<span class="small after"></span></div>
<div class="country"><p>Brazil</p>
<div class="cells"><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0">0</i><i style="--share:0.000">0</i><i style="--share:0">0</i><i style="--share:0.000">0</i><i style="--share:0">0</i></div>
<div class="bar"><i style="width:0%"></i></div>
<b>0%</b></div>
<div class="country"><p>Britain</p>
<div class="cells"><i style="--share:0.020">2</i><i class="best" style="--share:0.869">87</i><i style="--share:0.016">2</i><i class="best" style="--share:0.599">60</i><i class="best" style="--share:0.831">83</i><i class="best" style="--share:0.912">91</i><i class="best" style="--share:0.878">88</i><i style="--share:0.359">36</i><i class="best" style="--share:0.812">81</i><i style="--share:0.015">2</i><i style="--share:0.101">10</i></div>
<div class="bar"><i style="width:10.19%"></i></div>
<b>10%</b></div>
<div class="country"><p>France</p>
<div class="cells"><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.001">0</i><i style="--share:0.011">1</i><i style="--share:0.026">3</i><i style="--share:0.001">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i></div>
<div class="bar"><i style="width:0.00%"></i></div>
<b>0%</b></div>
<div class="country"><p>Germany</p>
<div class="cells"><i style="--share:0.016">2</i><i style="--share:0.021">2</i><i style="--share:0.007">1</i><i style="--share:0.235">24</i><i style="--share:0.014">1</i><i style="--share:0.030">3</i><i style="--share:0.105">11</i><i style="--share:0.072">7</i><i style="--share:0.018">2</i><i style="--share:0.000">0</i><i style="--share:0.044">4</i></div>
<div class="bar"><i style="width:4.40%"></i></div>
<b>4%</b></div>
<div class="country"><p>India</p>
<div class="cells"><i style="--share:0.003">0</i><i style="--share:0.014">1</i><i style="--share:0.035">4</i><i style="--share:0.151">15</i><i style="--share:0.006">1</i><i style="--share:0.010">1</i><i style="--share:0.000">0</i><i style="--share:0.016">2</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i></div>
<div class="bar"><i style="width:0.02%"></i></div>
<b>0%</b></div>
<div class="country"><p>Italy</p>
<div class="cells"><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.003">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.001">0</i><i style="--share:0.000">0</i></div>
<div class="bar"><i style="width:0.00%"></i></div>
<b>0%</b></div>
<div class="country"><p>Japan</p>
<div class="cells"><i style="--share:0.004">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i></div>
<div class="bar"><i style="width:0.00%"></i></div>
<b>0%</b></div>
<div class="country top"><p>Poland</p>
<div class="cells"><i class="best" style="--share:0.952">95</i><i style="--share:0.092">9</i><i class="best" style="--share:0.936">94</i><i style="--share:0.011">1</i><i style="--share:0.135">14</i><i style="--share:0.019">2</i><i style="--share:0.014">1</i><i class="best" style="--share:0.549">55</i><i style="--share:0.168">17</i><i class="best" style="--share:0.981">98</i><i class="best" style="--share:0.853">85</i></div>
<div class="bar"><i style="width:85.37%"></i></div>
<b>85%</b></div>
<div class="country"><p>Spain</p>
<div class="cells"><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0">0</i><i style="--share:0.000">0</i><i style="--share:0">0</i></div>
<div class="bar"><i style="width:0%"></i></div>
<b>0%</b></div>
<div class="country"><p>Turkey</p>
<div class="cells"><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i><i style="--share:0.000">0</i></div>
<div class="bar"><i style="width:0.00%"></i></div>
<b>0%</b></div>
<div class="column"></div>
</div>
<div class="memory"><p class="small">Its note after this letter: 64 numbers</p>
<img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAAABCAMAAABZs1glAAAArlBMVEX////9/f37/Pz5+P739v308vzz8Pzw7fvu6/vr7PHW2ePd1/bb1fbZ0vXKztvBxdW2u829se6lleeLk7CCi6qciuWWg+R6hKSPe+KOeuGNeeF2gKJ1f6Fwep6Md+GLduGIc+CFb9+Dbd+Ca96Ba96Aad5/Z91sdptmcZdibpR+Zt1ibZReapJbZ497Y9x5YdxvVdluU9lsUdlrUNhXY41RXolQXIhOW4dqT9hOWoYGtvQcAAAASUlEQVR42mMQVtEWE9JnstBlkVU10hAwVLDUETFXlmSVMRLlYOM0lVaSY5dQZFY34GUQNxHUM9Zil1JjlOczM+eX0RQ15uHmAgD2AwdKY91amwAAAABJRU5ErkJggg==" alt="37 of them are above 0." width="64" height="1"></div>
<p class="words">Its answer is Poland, 85%, and that is right. Poland is ahead from “wladyslawo” on. Before that it was Britain.</p>
<div class="room"></div>
<figcaption>This is the same GRU, trained for longer than the three epochs above, and it runs here in your browser. It gets 74% of 1,900 new names right. Its answers differ from the printed ones: for <em>sapporo</em> it says India, not Italy. The greener a square, the larger the share of that country after that letter. In the note, violet is above 0 and grey is below. The network learned from whole names, so in the middle of a name it answers as if the name ended there. It answers for every name, also for one that you make up.</figcaption>
</figure>

**Say it:** a gate says how much of the old note stays. So the cell can carry something over many letters, without writing it again each time.

## The number that could fool you

Trained for longer, the RNN gets 72% of the new names right and the GRU 74%. Blind guessing gets 10%. Is that good?

We only know if we ask a simple rival. Ours looks only at pairs of letters. Every pair, such as “fo” or “rd”, has ten votes, one for each country. Training sets these votes, as it sets every other weight. We add up the votes of all the pairs in a name, and the country with the most wins.

Take *guildford*. The “ld” gives Britain 0.9 and Germany 0.7, the “fo” 0.8 and −0.9, and the “rd” 0.6 and −0.2. Those three give Britain 2.3. The name has seven more pairs, because its start and its end count as signs too. Together they take about 0.7 away again (“gu” has −1.1 for Britain, “df” has 0.3). So Britain ends with 1.6, and no other country gets above 0.

There is no note and no cell. The model doesn’t even know in which order the pairs came. Guess how many names it gets right. [](#fig-towns) has the answer.

<figure class="figure" id="fig-towns" data-draw="torch3/towns">
<figcaption>How many of the 1,900 test names each model gets right, average of three starts. Each row also has the number of weights. The black line goes from the worst run to the best. For each model we tried the same six settings and took the best, without looking at the test names.</figcaption>
</figure>

Counting pairs gets 78%, with about half as many weights as the GRU. Two layers or two directions bring the GRU to 75%, not past it. Even with 278,000 weights, a GRU is only level with the pairs. With as many weights, counting pairs and groups of three gets 82%.

So with this many names, the careful reader with the memory doesn’t beat a list of votes. Why? Two things tell us more:

- **We let the filters of Part 1 read the names.** A window of three signs slides over the name, and of each filter only the strongest answer counts. With about as many weights as the GRU they get 77%, level with the pairs. So what gives a town away seems to be a short piece of its name, wherever it stands.
- **Remember *mississippi*.** Whoever looks only at pairs knows that an s is followed by s or by i, but not which of the two comes now. That was the model that got 6 of 10. The RNN got all ten. So a note helps when the pairs don’t settle the answer. In the name of a town they mostly do.

You will meet this with every model you build. 74% sounds like a success until you know the 78%. **Let the simplest rival play first.**

<details class="numbers"><summary>For the curious: what the letters give away</summary>

**We mixed the letters inside each name** and trained the GRU again. It fell to 53%, as many as you get from single letters. So the order does matter, but most of it is already in the pairs. (In the opening every picture was shuffled in the same way, and the plain network lost nothing. Here every name gets an order of its own, so nothing about the order is left to learn.)

**We changed the number of names.** With 1,900 for the training, the pairs got 70% and the GRU 61%. With 15,200 it was 78% and 74%. With 29,400, from only seven countries, both got 79%. So more names help the GRU more.

**We gave both of them dropout**, with twelve new tries each for the settings. It did nothing for the pairs. The GRU went from 74% to 77%, with up to 60 epochs and not 15. With the 29,400 names it got ahead, 81% against 79%. The two large models gained about one point each, so there the gap stays.

</details>

**Say it:** a number means nothing alone. Put the simplest rival next to it, and give both the same names.

<h2 class="bare">The last stop</h2>

You can now explain how a model sees and how it reads. Three questions to finish:

<details class="qa"><summary>Your reader gets 78% of the test names right when they lie in one table, and 40% of the very same names when people type them one at a time. Nothing crashes. What do you look at first?</summary><p>How the names are filled up. If the note is taken after the last column in one place and after the last letter in the other, the model gets notes that it has never learned from. Read both in the same way.</p></details>
<details class="qa"><summary>Someone shows you a GRU that sorts messages with 88% right. What do you ask?</summary><p>What a simple rival gets with the same messages: always the most common answer, and then a count of words or letters. Only then do you know what the 88% mean.</p></details>
<details class="qa"><summary>What do a filter and an RNN cell have in common?</summary><p>Both use the same few weights again and again, one at every place of a picture and the other at every letter. So what they learn in one place, they know everywhere.</p></details>

<h2 class="bare">The whole post on one page</h2>

Read a question in [](#table-short), look away, and try to answer it yourself.

| Idea | The question it answers | What it does |
| --- | --- | --- |
| **Filter** (convolution), in a **CNN** | How can a model find a shape anywhere in a picture? | A small window with a few weights slides over it, and each stop gives one number |
| **Feature map**, **channel** | What comes out of a filter? | A map of where it found something. The maps of many filters make a stack |
| **Padding** and **stride** | How large is the map? | A rim of zeros keeps the size, longer steps make it smaller |
| **Max pooling** | How do small shifts stop mattering? | Keeps the strongest number of each small block |
| **1&nbsp;×&nbsp;1 convolution** | How does a stack get thinner? | Mixes the maps at each place, without looking around |
| **Inception module** | Which window is the right one? | Several windows side by side, and all their maps on one stack |
| **Shortcut** (residual connection), in a **ResNet** | How can a network be very deep? | Each block only adds something to what came in |
| **Batch norm** | How do the numbers keep a moderate size? | Standardises each map over the hand. Needs `train()` and `eval()` |
| **Embedding** | How does a letter become numbers? | A table with one row for each letter. Training sets the rows |
| **RNN**, **hidden state** | How does a model know what came before? | It writes a note again at each letter, always with the same weights |
| **Padding** and **packing** | How do names of different lengths fit in one table? | Zeros at the end, and the length of each name |
| **GRU** and **LSTM** | How does a note last longer? | Gates say how much of the old note stays |
| **The simple rival** | Is 74% good? | Only next to what the simplest method gets |

*Table: Thirteen ideas, and the question behind each. {#table-short .stack}*

## When you go on with code

You don’t need this to explain the ideas. Open it when training takes too long, or when you read older code.

<details class="numbers"><summary>For the day when you write your own</summary>

These lines are for a faster chip.

```python
if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()
else:
    device = torch.device("cpu")

cnn = cnn.to(device)
fast = torch.compile(cnn)
```

- **A faster chip.** The first lines take the graphics chip (or another fast chip) if PyTorch finds one, and the normal chip if not. `to(device)` moves the weights there. Every hand has to move too: put `x, y = x.to(device), y.to(device)` in front of the line with `model(x)`, in `train` and in `wrong`. If one of the two stays behind, PyTorch stops with an error.
- **`torch.compile`** makes one program out of the steps of your model, while the first hand goes through. You use `fast` like `cnn`. It pays off most with large models on a graphics chip. On the normal chip, training our small `cnn` got slower: 27 milliseconds for a hand, not 12. (Answering got faster, 3 and not 7.) So measure before you keep it.
- **Several graphics cards.** `DistributedDataParallel` puts a copy of the model on each card. Every copy works on its own hand, and then they all share their slopes, so that they take the same nudge.

Examples on the web are often years old. Most of [](#table-older) still runs.

| What you find | What we write today | Why |
| --- | --- | --- |
| `h0 = Variable(torch.zeros(…))`, then `rnn(x, h0)` | `rnn(x)` | The first note is zeros anyway. `Variable` has done nothing since 2018 |
| `x.view(64, -1)` before the first plain layer | `nn.Flatten()` | The last hand of an epoch may have fewer than 64 pictures |
| `resnet18(pretrained=True)` | `resnet18(weights="DEFAULT")` | The old way gives a warning |
| `nn.DataParallel(model)` | `DistributedDataParallel` | The old one is slower |

*Table: Four things from older code, and what we write today. {#table-older .stack}*

</details>

## Run it yourself

[The notebook](/notebooks/pytorch-from-zero-3.ipynb) has every piece of code from this post, in the same order. You can [open it in Colab](https://colab.research.google.com/github/arunslb123/arunprakashai/blob/main/public/notebooks/pytorch-from-zero-3.ipynb), which runs in your browser. It needs no graphics card. Your counts can be a little different from ours, because not every computer adds up in the same order. Only the long network without shortcuts can land far from our number.

The digits come from Yann LeCun, Corinna Cortes and Christopher Burges, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) as the [Keras documentation](https://keras.io/api/datasets/mnist/) gives it. The names of the towns come from [GeoNames](https://www.geonames.org/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), by way of the Python package geonamescache. We took places with 500 people or more, wrote them in small letters without accents, and left out names that occur in two of our countries. Britain stands for England, Scotland and Wales.

Then change something. Guess what will happen before you run it. After a change, run the cells of that section again from its first one. Then put the old line back before you try the next.

<details class="qa"><summary>In “One filter, by hand”, lay the filter on its side, with <code>1., 0., -1.</code> in each of its three rows. What does the map show now?</summary><p>The rows of the map are 0, −1, −1, then −1, −1, 0, then −2, −1, 2. This filter looks for ink with paper to the right of it. The 2 sits at the right edge of the stem.</p></details>
<details class="qa"><summary>In “Fifteen blocks in code”, take 8 layers and not 32: <code>range(6)</code> for the network without shortcuts, <code>range(3)</code> for the blocks. How much does the shortcut help?</summary><p>Hardly at all: 606 of the new digits wrong without it and 592 with it. With 32 layers it was 5,451 and 569. A shortcut helps only when the way is long.</p></details>
<details class="qa"><summary>In “Teach it one word”, give the note 2 numbers, not 8: <code>3, 2</code> in the RNN and <code>nn.Linear(2, 4)</code>. Can it still learn the word?</summary><p>Not from this start. After 60 steps it says <em>ississispi</em>, nine of ten right, and after 600 steps still the same. Two numbers can be enough: of 20 starts, 10 got there within 300 steps. But they are hard to find.</p></details>

The first post began with one dial in an elevator. Since then our models have grown from one weight to many thousands. They read digits and the names of towns, and the five lines of the training loop are still the same.

One thing we left open. An RNN has a single note, and when a text is long, much of what stood far back gets lost. What people did about that, from the LSTM to the transformers behind today’s chat models, is in [RNNs, transformers, MoE and loops](/posts/2026/rnn-to-moe.html).
