---
title: "Visualising univariate data using seaborn"
description: "Horsepower by number of cylinders, drawn four ways in seaborn from one table of cars: strip plot, swarm plot, violin plot, and a strip plot laid over a violin plot."
date: 2017-02-03T16:18:00Z
topic: data
cover:
  idea: "Compare horsepower by cylinder count"
  motif: boxes
tags: ["Data Science","Data Visualization","Python","seaborn","violin plot","swarm plot","cars data set"]
note: "The Basemap import is not used and can be left out."
---

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.basemap import Basemap
%matplotlib inline
import warnings
warnings.filterwarnings('ignore')
%config InlineBackend.figure_format = 'retina'
```

```python
cars = pd.read_csv("http://web.pdx.edu/~gerbing/data/cars.csv")
```

```python
cars.columns = ["model","mpg","cyl","engine","hp","weight","accelerate","year","origin"]
```

```python
cars.head()
```

<div class="cell-output cell-output-display">

|     | model                   | mpg  | cyl | engine | hp  | weight | accelerate | year | origin   |
|-----|-------------------------|------|-----|--------|-----|--------|------------|------|----------|
| 0   | amc ambassador dpl      | 15.0 | 8   | 390.0  | 190 | 3850   | 8.5        | 70   | American |
| 1   | amc gremlin             | 21.0 | 6   | 199.0  | 90  | 2648   | 15.0       | 70   | American |
| 2   | amc hornet              | 18.0 | 6   | 199.0  | 97  | 2774   | 15.5       | 70   | American |
| 3   | amc rebel sst           | 16.0 | 8   | 304.0  | 150 | 3433   | 12.0       | 70   | American |
| 4   | buick estate wagon (sw) | 14.0 | 8   | 455.0  | 225 | 3086   | 10.0       | 70   | American |

</div>

## Strip plots

(Single continuous data vs categorical data)

```python
plt.figure(figsize=(10,8))
plt.subplot(2,1,1)
sns.stripplot(x='cyl', y='hp', data=cars)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x123de9828>
```

</div>

<div class="cell-output cell-output-display">

![Strip plot of horsepower for 3, 4, 5, 6 and 8 cylinders; the dots overlap in straight columns, highest for 8 cylinders.](./visualising-univariate-data-using-seaborn/1.png)

</div>

```python
plt.figure(figsize=(10,8))
plt.subplot(2,1,2)
sns.stripplot(x='cyl', y='hp', data=cars, jitter=True, size=5)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x1240b2e10>
```

</div>

<div class="cell-output cell-output-display">

![Strip plot of horsepower by cylinders with jitter: the dots are spread sideways, so fewer of them hide each other.](./visualising-univariate-data-using-seaborn/2.png)

</div>

## Swarm plots

- Single continuous data vs categorical data
- It spreads out datapoint for better visualization

```python
plt.figure(figsize=(10,8))
plt.subplot(2,1,1)
sns.swarmplot(x='cyl', y='hp', data=cars)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x124395cc0>
```

</div>

<div class="cell-output cell-output-display">

![Swarm plot of horsepower by cylinders: dots sit side by side, showing how many cars share each value.](./visualising-univariate-data-using-seaborn/3.png)

</div>

```python
plt.figure(figsize=(10,10))
plt.subplot(2,1,2)
sns.swarmplot(x='hp', y='cyl', data=cars, hue='origin', orient='h')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x124aced30>
```

</div>

<div class="cell-output cell-output-display">

![Horizontal swarm plot of horsepower by cylinders, coloured by origin; every 8 cylinder car is American.](./visualising-univariate-data-using-seaborn/4.png)

</div>

Both Strip plots and Swarm plots are meaningless(overplotting) for visualizing a large dataset.

## Violin plots

- Similar to box plots

```python
plt.figure(figsize=(10,10))
plt.subplot(2,1,1)
sns.violinplot(x='cyl', y='hp', data=cars)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x125ae4208>
```

</div>

<div class="cell-output cell-output-display">

![Violin plots of horsepower by cylinders; 8 cylinder cars have the highest median, about 150, and the longest tail.](./visualising-univariate-data-using-seaborn/5.png)

</div>

## Combining strip plot and violin plot

```python
plt.figure(figsize=(10,10))
plt.subplot(2,1,2)
sns.violinplot(x='cyl', y='hp', data=cars, inner=None, color='lightgray')
# Overlay a strip plot on the violin plot
sns.stripplot(x='cyl', y='hp', data=cars, jitter=True, size=1.5)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x126752278>
```

</div>

<div class="cell-output cell-output-display">

![Grey violin plots of horsepower by cylinders with the single cars drawn on top as small coloured dots.](./visualising-univariate-data-using-seaborn/6.png)

</div>
