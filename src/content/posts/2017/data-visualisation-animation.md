---
title: "Data Visualisation: Animation"
description: "Matplotlib from subplots and histograms to box plots and heatmaps, then an animated histogram that grows to 100 samples and two charts that respond to a mouse click."
date: 2017-06-25T14:56:00Z
topic: data
cover:
  idea: "The chart redraws itself every frame"
  motif: frames
tags: ["Computer Science","Data Science","Data Visualization","Matplotlib","FuncAnimation","histogram","box plot"]
note: "In current Matplotlib, hist takes density=True instead of normed=True, and boxplot takes whis=(0, 100) instead of whis='range'."
---

## Subplots

```python
%matplotlib inline

import matplotlib.pyplot as plt
import numpy as np
```

```python
plt.figure()
# subplot with 1 row, 2 columns, and current axis is 1st subplot axes
plt.subplot(1, 2, 1)

linear_data = np.array([1,2,3,4,5,6,7,8])

plt.plot(linear_data, '-o')
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x112d37860>]
```

</div>

<div class="cell-output cell-output-display">

![One line plot of the numbers 1 to 8 in the left half of the figure.](./data-visualisation-animation/1.png)

</div>

```python
plt.figure()
# subplot with 1 row, 2 columns, and current axis is 1st subplot axes
plt.subplot(1, 2, 1)

linear_data = np.array([1,2,3,4,5,6,7,8])

plt.plot(linear_data, '-o')
exponential_data = linear_data**2 

# subplot with 1 row, 2 columns, and current axis is 2nd subplot axes
plt.subplot(1, 2, 2)
plt.plot(exponential_data, '-o')
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x11613d198>]
```

</div>

<div class="cell-output cell-output-display">

![Two line plots side by side, 1 to 8 and their squares, each with its own Y axis.](./data-visualisation-animation/2.png)

</div>

```python
plt.figure()
ax1 = plt.subplot(1, 2, 1)
plt.plot(linear_data, '-o')
# pass sharey=ax1 to ensure the two subplots share the same y axis
ax2 = plt.subplot(1, 2, 2, sharey=ax1)
plt.plot(exponential_data, '-x')
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x1162904a8>]
```

</div>

<div class="cell-output cell-output-display">

![The same two line plots with a shared Y axis: next to the squares, the numbers 1 to 8 look almost flat.](./data-visualisation-animation/3.png)

</div>

```python
# create a 3x3 grid of subplots
fig, ((ax1,ax2,ax3), (ax4,ax5,ax6), (ax7,ax8,ax9)) = plt.subplots(3, 3, sharex=True, sharey=True)
# plot the linear_data on the 5th subplot axes 
ax5.plot(linear_data, '-')
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x116215a58>]
```

</div>

<div class="cell-output cell-output-display">

![Grid of 3 by 3 empty charts; only the middle one holds a rising line.](./data-visualisation-animation/4.png)

</div>

## Histogram

```python
# create 2x2 grid of axis subplots
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, sharex=True)
axs = [ax1,ax2,ax3,ax4]

# draw n = 10, 100, 1000, and 10000 samples from the normal distribution and plot corresponding histograms
for n in range(0,len(axs)):
    sample_size = 10**(n+1)
    sample = np.random.normal(loc=0.0, scale=1.0, size=sample_size)
    axs[n].hist(sample)
    axs[n].set_title('n={}'.format(sample_size))
```

<div class="cell-output cell-output-display">

![Four histograms of normal samples, n = 10, 100, 1000 and 10000; the bell shape becomes clear as n grows.](./data-visualisation-animation/5.png)

</div>

```python
# repeat with number of bins set to 100
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, sharex=True)
axs = [ax1,ax2,ax3,ax4]

for n in range(0,len(axs)):
    sample_size = 10**(n+1)
    sample = np.random.normal(loc=0.0, scale=1.0, size=sample_size)
    axs[n].hist(sample, bins=100)
    axs[n].set_title('n={}'.format(sample_size))
```

<div class="cell-output cell-output-display">

![The same four sample sizes with 100 bins: single spikes at n = 10, a smooth bell at n = 10000.](./data-visualisation-animation/6.png)

</div>

```python
plt.figure()
Y = np.random.normal(loc=0.0, scale=1.0, size=10000)
X = np.random.random(size=10000)
plt.scatter(X,Y)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.collections.PathCollection at 0x116ea5a90>
```

</div>

<div class="cell-output cell-output-display">

![Scatter plot of 10000 points: evenly spread from 0 to 1 across, crowded around 0 on the Y axis.](./data-visualisation-animation/7.png)

</div>

```python
# use gridspec to partition the figure into subplots
import matplotlib.gridspec as gridspec

plt.figure()
gspec = gridspec.GridSpec(3, 3)

top_histogram = plt.subplot(gspec[0, 1:])
side_histogram = plt.subplot(gspec[1:, 0])
lower_right = plt.subplot(gspec[1:, 1:])
```

<div class="cell-output cell-output-display">

![Empty layout made with GridSpec: a wide chart on top, a tall one on the left and a large one at lower right.](./data-visualisation-animation/8.png)

</div>

```python
# use gridspec to partition the figure into subplots
import matplotlib.gridspec as gridspec

plt.figure()
gspec = gridspec.GridSpec(3, 3)

top_histogram = plt.subplot(gspec[0, 1:])
side_histogram = plt.subplot(gspec[1:, 0])
lower_right = plt.subplot(gspec[1:, 1:])


Y = np.random.normal(loc=0.0, scale=1.0, size=10000)
X = np.random.random(size=10000)
lower_right.scatter(X, Y)
top_histogram.hist(X, bins=100)
s = side_histogram.hist(Y, bins=100, orientation='horizontal')

# clear the histograms and plot normed histograms
top_histogram.clear()
top_histogram.hist(X, bins=100, normed=True)
side_histogram.clear()
side_histogram.hist(Y, bins=100, orientation='horizontal', normed=True)
# flip the side histogram's x axis
side_histogram.invert_xaxis()

# change axes limits
for ax in [top_histogram, lower_right]:
    ax.set_xlim(0, 1)
for ax in [side_histogram, lower_right]:
    ax.set_ylim(-5, 5)
    
plt.tight_layout()
```

<div class="cell-output cell-output-display">

![Scatter plot of 10000 points with a flat histogram of X above it and a bell-shaped histogram of Y on its left.](./data-visualisation-animation/9.png)

</div>

## Box plots

```python
import pandas as pd
normal_sample = np.random.normal(loc=0.0, scale=1.0, size=10000)
random_sample = np.random.random(size=10000)
gamma_sample = np.random.gamma(2, size=10000)

df = pd.DataFrame({'normal': normal_sample, 
                   'random': random_sample, 
                   'gamma': gamma_sample})
```

```python
df.describe()
```

<div class="cell-output cell-output-display">

|       | gamma        | normal       | random       |
|-------|--------------|--------------|--------------|
| count | 10000.000000 | 10000.000000 | 10000.000000 |
| mean  | 2.000781     | -0.010688    | 0.499650     |
| std   | 1.420261     | 0.995176     | 0.288665     |
| min   | 0.004245     | -3.482406    | 0.000107     |
| 25%   | 0.968364     | -0.668176    | 0.249780     |
| 50%   | 1.677248     | 0.000083     | 0.499980     |
| 75%   | 2.698895     | 0.659947     | 0.752714     |
| max   | 13.553931    | 3.376974     | 0.999945     |

</div>

```python
df.plot()
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x119e92fd0>
```

</div>

<div class="cell-output cell-output-display">

![Line plot of 10000 gamma, normal and random values; gamma has the highest peaks, random stays between 0 and 1.](./data-visualisation-animation/10.png)

</div>

```python
df.plot(kind = "box")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x119f83128>
```

</div>

<div class="cell-output cell-output-display">

![Box plots of gamma, normal and random samples; gamma has many outliers, up to about 13.5.](./data-visualisation-animation/11.png)

</div>

```python
_ = plt.boxplot([ df['normal'], df['random'], df['gamma'] ], whis='range')
```

<div class="cell-output cell-output-display">

![Box plots of the normal, random and gamma samples with whiskers over the full range, so no outlier dots.](./data-visualisation-animation/12.png)

</div>

## Heatmaps

```python
plt.figure()

Y = np.random.normal(loc=0.0, scale=1.0, size=10000)
X = np.random.random(size=10000)
_ = plt.hist2d(X, Y, bins=25)
```

<div class="cell-output cell-output-display">

![2D histogram of X and Y with 25 bins: the brightest cells lie in a band around Y = 0.](./data-visualisation-animation/13.png)

</div>

```python
plt.figure()
_ = plt.hist2d(X, Y, bins=100)
# add a colorbar legend
plt.colorbar()
```

<div class="cell-output cell-output-display">

```text
<matplotlib.colorbar.Colorbar at 0x117219080>
```

</div>

<div class="cell-output cell-output-display">

![2D histogram with 100 bins and a colour bar from 0 to 10: a grainy bright band around Y = 0.](./data-visualisation-animation/14.png)

</div>

## Animations

```python
%matplotlib notebook
```

```python
import matplotlib.animation as animation

n = 100
x = np.random.randn(n)
```

```python
# create the function that will do the plotting, where curr is the current frame
def update(curr):
    # check if animation is at the last frame, and if so, stop the animation a
    if curr == n: 
        a.event_source.stop()
    plt.cla()
    bins = np.arange(-4, 4, 0.5)
    plt.hist(x[:curr], bins=bins)
    plt.axis([-4,4,0,30])
    plt.gca().set_title('Sampling the Normal Distribution')
    plt.gca().set_ylabel('Frequency')
    plt.gca().set_xlabel('Value')
    plt.annotate('n = {}'.format(curr), [3,27])
```

```python
fig = plt.figure()
a = animation.FuncAnimation(fig, update, interval=100)
```

<div class="cell-output cell-output-display">

![Last frame of the animation: histogram of 100 samples from the normal distribution, highest near 0.](./data-visualisation-animation/15.png)

</div>

## Interactivity

```python
plt.figure()
data = np.random.rand(10)
plt.plot(data)

def onclick(event):
    plt.cla()
    plt.plot(data)
    plt.gca().set_title('Event at pixels {},{} \nand data {},{}'.format(event.x, event.y, event.xdata, event.ydata))

# tell mpl_connect we want to pass a 'button_press_event' into onclick when the event is detected
plt.gcf().canvas.mpl_connect('button_press_event', onclick)
```

<div class="cell-output cell-output-display">

![Line plot of ten random values after a click; the title shows the pixel and data position of the click.](./data-visualisation-animation/16.png)

</div>

<div class="cell-output cell-output-display">

```text
7
```

</div>

```python
from random import shuffle
origins = ['China', 'Brazil', 'India', 'USA', 'Canada', 'UK', 'Germany', 'Iraq', 'Chile', 'Mexico']

shuffle(origins)

df = pd.DataFrame({'height': np.random.rand(10),
                   'weight': np.random.rand(10),
                   'origin': origins})
df
```

<div class="cell-output cell-output-display">

|     | height   | origin  | weight   |
|-----|----------|---------|----------|
| 0   | 0.549728 | India   | 0.030214 |
| 1   | 0.574351 | Germany | 0.870525 |
| 2   | 0.215530 | USA     | 0.338880 |
| 3   | 0.138203 | Mexico  | 0.267480 |
| 4   | 0.795007 | Chile   | 0.884030 |
| 5   | 0.109867 | China   | 0.104589 |
| 6   | 0.263343 | Canada  | 0.949875 |
| 7   | 0.766273 | UK      | 0.765623 |
| 8   | 0.716044 | Brazil  | 0.108595 |
| 9   | 0.149002 | Iraq    | 0.462300 |

</div>

```python
plt.figure()
# picker=5 means the mouse doesn't have to click directly on an event, but can be up to 5 pixels away
plt.scatter(df['height'], df['weight'], picker=5)
plt.gca().set_ylabel('Weight')
plt.gca().set_xlabel('Height')
def onpick(event):
    origin = df.iloc[event.ind[0]]['origin']
    plt.gca().set_title('Selected item came from {}'.format(origin))

# tell mpl_connect we want to pass a 'pick_event' into onpick when the event is detected
plt.gcf().canvas.mpl_connect('pick_event', onpick)
```

<div class="cell-output cell-output-display">

![Scatter plot of height against weight for ten points after a click; the title says the selected item came from Iraq.](./data-visualisation-animation/17.png)

</div>

<div class="cell-output cell-output-display">

```text
7
```

</div>
