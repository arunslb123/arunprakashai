---
title: "Python for Data Analysis: Matplotlib"
description: "Matplotlib from a first line to subplots, line styles, markers and legends, an S&P 500 chart with three financial crisis dates marked, then grouped and stacked bars and a histogram with a density curve."
date: 2017-07-12T14:39:00Z
topic: data
cover:
  idea: "One table, grouped or stacked bars"
  motif: bars
tags: ["Data Visualization", "Python", "matplotlib", "pandas", "Seaborn", "bar chart"]
note: "examples/spx.csv is not included here: it is in the GitHub repository of the book Python for Data Analysis (wesm/pydata-book). seaborn has since deprecated distplot: use histplot or displot."
---

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
%config InlineBackend.figure_format = 'retina'
import warnings
warnings.filterwarnings('ignore')
```

```python
plt.plot(np.arange(10))
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x1170dd4e0>]
```

</div>

<div class="cell-output cell-output-display">

![Line chart of the numbers 0 to 9, one straight rising line](./python-for-data-analysis-matplotlib/1.png)

</div>

```python
fig = plt.figure(figsize=(10,8))
ax1 = fig.add_subplot(2,2,1)
ax2 = fig.add_subplot(2,2,2)
ax3 = fig.add_subplot(2,2,3)
ax1.plot(np.random.randn(50).cumsum())
ax2.plot(np.random.randn(50).cumsum())
ax3.plot(np.random.randn(50).cumsum())
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x117ef47f0>]
```

</div>

<div class="cell-output cell-output-display">

![Three line charts of random walks in a two by two grid, with the lower right place empty](./python-for-data-analysis-matplotlib/2.png)

</div>

```python
plt.plot(np.random.randn(50).cumsum(), 'k--')
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x117823630>]
```

</div>

<div class="cell-output cell-output-display">

![Random walk of 50 steps drawn as a black dashed line, ending near -4.4](./python-for-data-analysis-matplotlib/3.png)

</div>

```python
np.random.randn(50).cumsum()
```

<div class="cell-output cell-output-display">

```text
array([ -1.27151916,  -2.59263093,  -1.36963461,  -0.15767807,
        -0.46038967,  -0.88472351,  -1.72576629,  -2.35962792,
        -2.4149889 ,  -3.99999618,  -5.55828585,  -4.00123898,
        -4.09655013,  -4.18725737,  -3.58542347,  -3.43221186,
        -5.71828916,  -4.83495968,  -6.00132637,  -4.26417814,
        -4.00288293,  -4.03792049,  -4.42462774,  -4.31498023,
        -4.48951022,  -5.780037  ,  -6.05237602,  -4.84322739,
        -4.99295429,  -2.88437542,  -4.2114043 ,  -3.24408027,
        -3.44759988,  -4.8351261 ,  -6.50245802,  -6.50555987,
        -6.39274789,  -6.96087746,  -5.88146577,  -5.68982717,
        -7.22333554,  -7.35737438,  -8.59295647,  -9.43071727,
       -10.01216583,  -9.35799485,  -9.85610915, -12.04219967,
       -10.07705358,  -8.81087437])
```

</div>

```python
np.random.randn(50)
```

<div class="cell-output cell-output-display">

```text
array([ 1.28679649,  0.23974566,  1.1491516 ,  0.02834109,  0.23616748,
       -1.00200392, -0.64689202, -0.63444447,  0.58756627,  0.43588888,
        0.39807528,  0.32829297, -0.47143378, -0.64964832, -2.1330079 ,
       -0.21682732,  1.03542918, -1.99394021, -2.5156884 , -1.34445941,
       -0.83866025, -0.35098097,  0.51865451, -0.28584907, -0.09132289,
        0.44870196,  0.69724048, -0.4476485 , -0.87657024,  0.2530584 ,
       -1.48125762,  0.7465853 , -0.58607457, -1.23233546,  0.59483498,
       -0.44849835,  0.41740588, -0.04229125,  0.34400788, -2.75247057,
       -1.9850818 ,  0.12443813,  1.72909423, -0.55339689, -0.52656201,
        0.73816988, -0.40378774, -0.41787295, -0.58145532,  0.05892673])
```

</div>

```python
plt.plot(np.random.randn(30), "og--")
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x11d186828>]
```

</div>

<div class="cell-output cell-output-display">

![Green dashed line with a round marker at each of 30 random values](./python-for-data-analysis-matplotlib/4.png)

</div>

```python
plt.plot(np.random.randn(30),color = "green", linestyle = "--", marker = "o")
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x11d5bf668>]
```

</div>

<div class="cell-output cell-output-display">

![Green dashed line with round markers for another 30 random values](./python-for-data-analysis-matplotlib/5.png)

</div>

```python
data = np.random.randn(30).cumsum()
```

```python
plt.plot(data, 'k--', label='Default')
plt.plot(data, 'k-', drawstyle='steps-post', label='steps-post')
plt.legend(loc='best')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.legend.Legend at 0x11dca8710>
```

</div>

<div class="cell-output cell-output-display">

![One random walk drawn twice: a dashed line from point to point and a solid line in steps](./python-for-data-analysis-matplotlib/6.png)

</div>

```python
from numpy.random import randn
```

```python
fig = plt.figure(figsize=(10,8)); ax = fig.add_subplot(1, 1, 1)
ax.plot(randn(1000).cumsum(), 'g', label='one')
ax.plot(randn(1000).cumsum(), 'r--', label='two')
ax.plot(randn(1000).cumsum(), 'k.', label='three')
ax.legend(loc='best')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.legend.Legend at 0x1200cf5c0>
```

</div>

<div class="cell-output cell-output-display">

![Three random walks of 1,000 steps: a green line, a red dashed line and black dots, with a legend](./python-for-data-analysis-matplotlib/7.png)

</div>

## Annotate

```python
from datetime import datetime

fig = plt.figure(figsize=(18,10))
ax = fig.add_subplot(1, 1, 1)

data = pd.read_csv('examples/spx.csv', index_col=0, parse_dates=True)
spx = data['SPX']

#spx.plot(ax=ax, style='k-')
ax.plot(spx, "k-")

crisis_data = [
    (datetime(2007, 10, 11), 'Peak of bull market'),
    (datetime(2008, 3, 12), 'Bear Stearns Fails'),
    (datetime(2008, 9, 15), 'Lehman Bankruptcy')
]

for date, label in crisis_data:
    ax.annotate(label, xy=(date, spx.asof(date) + 50),
                xytext=(date, spx.asof(date) + 200),
                arrowprops=dict(facecolor='red'),
                horizontalalignment='left', verticalalignment='top')

# Zoom in on 2007-2010
ax.set_xlim(['1/1/2007', '1/1/2011'])
ax.set_ylim([600, 1800])

ax.set_title('Important dates in 2008-2009 financial crisis')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x12771e978>
```

</div>

<div class="cell-output cell-output-display">

![S&P 500 from 2007 to 2010 with red arrows at the bull market peak, the Bear Stearns failure and the Lehman bankruptcy](./python-for-data-analysis-matplotlib/8.png)

</div>

## Bar plots

```python
fig = plt.figure(figsize=(10,8))
ax1 = fig.add_subplot(2,1,1)
ax2 = fig.add_subplot(2,1,2)
data = pd.Series(np.random.rand(16), index=list('abcdefghijklmnop'))
data.plot.bar(ax=ax1, color='k', alpha=0.7)
data.plot.barh(ax=ax2, color='k', alpha=0.7)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x12336bb70>
```

</div>

<div class="cell-output cell-output-display">

![The same 16 random values, a to p, as vertical bars above and horizontal bars below](./python-for-data-analysis-matplotlib/9.png)

</div>

```python
df = pd.DataFrame(np.random.rand(6, 4), index=['one', 'two', 'three', 'four', 'five', 'six'], \
                  columns=pd.Index(['A', 'B', 'C', 'D'], name='Genus'))
```

```python
df
```

<div class="cell-output cell-output-display">

| Genus | A        | B        | C        | D        |
|-------|----------|----------|----------|----------|
| one   | 0.937337 | 0.601791 | 0.771729 | 0.582258 |
| two   | 0.022157 | 0.057519 | 0.171492 | 0.730448 |
| three | 0.835999 | 0.433387 | 0.074650 | 0.561878 |
| four  | 0.214437 | 0.080940 | 0.170560 | 0.582689 |
| five  | 0.318198 | 0.980626 | 0.469795 | 0.937800 |
| six   | 0.478719 | 0.799570 | 0.419184 | 0.448964 |

</div>

```python
df.plot(kind = 'bar', figsize=(10,8))
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x123ece390>
```

</div>

<div class="cell-output cell-output-display">

![Grouped bar chart: columns A to D side by side for each of the rows one to six](./python-for-data-analysis-matplotlib/10.png)

</div>

```python
df.plot.barh(stacked=True, alpha=0.5, figsize = (10,8))
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x1241292b0>
```

</div>

<div class="cell-output cell-output-display">

![Stacked horizontal bars of A to D for the rows one to six; one and five are the longest, two the shortest](./python-for-data-analysis-matplotlib/11.png)

</div>

```python
comp1 = np.random.normal(0, 1, size=200)  # Normal(0, 1)
comp2 = np.random.normal(10, 2, size=200)  # Normal(10, 2)
```

```python
values = pd.Series(np.concatenate([comp1, comp2]))
```

```python
sns.distplot(values, bins=100, color='k')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x12482de10>
```

</div>

<div class="cell-output cell-output-display">

![Histogram with a density curve and two humps, a narrow one near 0 and a wider one near 10](./python-for-data-analysis-matplotlib/12.png)

</div>
