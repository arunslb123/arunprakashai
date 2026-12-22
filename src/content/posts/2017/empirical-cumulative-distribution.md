---
title: "Empirical Cumulative Distribution Function"
description: "Petal lengths of 150 iris flowers as a histogram with 10 and 12 bins, as a swarm plot, and as an empirical cumulative distribution (ECDF) from a short NumPy function that needs no bins."
date: 2017-02-03T21:55:00Z
topic: data
cover:
  idea: "Read off the share below any value"
  motif: steps
tags: ["Data Science","Data Visualization","Probability & Statistics","ECDF","histogram","NumPy","iris"]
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
iris = pd.read_csv("https://raw.githubusercontent.com/uiuc-cse/data-fa14/gh-pages/data/iris.csv")
```

```python
iris.head()
```

<div class="cell-output cell-output-display">

|     | sepal_length | sepal_width | petal_length | petal_width | species |
|-----|--------------|-------------|--------------|-------------|---------|
| 0   | 5.1          | 3.5         | 1.4          | 0.2         | setosa  |
| 1   | 4.9          | 3.0         | 1.4          | 0.2         | setosa  |
| 2   | 4.7          | 3.2         | 1.3          | 0.2         | setosa  |
| 3   | 4.6          | 3.1         | 1.5          | 0.2         | setosa  |
| 4   | 5.0          | 3.6         | 1.4          | 0.2         | setosa  |

</div>

```python
iris.shape[0]
```

<div class="cell-output cell-output-display">

```text
150
```

</div>

```python
plt.hist(iris["petal_length"])
```

<div class="cell-output cell-output-display">

```text
(array([ 37.,  13.,   0.,   3.,   8.,  26.,  29.,  18.,  11.,   5.]),
 array([ 1.  ,  1.59,  2.18,  2.77,  3.36,  3.95,  4.54,  5.13,  5.72,
         6.31,  6.9 ]),
 <a list of 10 Patch objects>)
```

</div>

<div class="cell-output cell-output-display">

![Histogram of iris petal length with 10 bins: one group between 1 and 2 cm, a gap, and a wider group around 4 to 5 cm.](./empirical-cumulative-distribution/1.png)

</div>

## Square root rule

Normally people use the square root of the sample as a bin size

```python
plt.hist(iris["petal_length"],bins=int(np.sqrt(iris.shape[0])))
```

<div class="cell-output cell-output-display">

```text
(array([ 23.,  27.,   0.,   0.,   3.,   8.,  18.,  25.,  18.,  17.,   7.,
          4.]),
 array([ 1.        ,  1.49166667,  1.98333333,  2.475     ,  2.96666667,
         3.45833333,  3.95      ,  4.44166667,  4.93333333,  5.425     ,
         5.91666667,  6.40833333,  6.9       ]),
 <a list of 12 Patch objects>)
```

</div>

<div class="cell-output cell-output-display">

![Histogram of iris petal length with 12 bins: the group below 2 cm is now two bars of 23 and 27 flowers.](./empirical-cumulative-distribution/2.png)

</div>

## Swarm plot

```python
sns.swarmplot(x = "species", y = "petal_length", data = iris)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11ce6f550>
```

</div>

<div class="cell-output cell-output-display">

![Swarm plot of petal length by species: setosa between 1 and 2 cm, versicolor 3 to 5, virginica 4.5 to 7.](./empirical-cumulative-distribution/3.png)

</div>

## Empirical Cumulative Distributive function

```python
def ecdf(data):
    """Compute ECDF for a one-dimensional array of measurements."""

    # Number of data points: n
    n = len(data)

    # x-data for the ECDF: x
    x = np.sort(data)

    # y-data for the ECDF: y
    y = np.arange(1, n+1) / n

    return x, y
```

## ECDF plot for petal length

```python
x,y = ecdf(iris["petal_length"])
```

```python
plt.plot(x,y, marker = '.', linestyle = 'none')
plt.margins(0.02)
plt.xlabel('petal length (cm)')
plt.ylabel("ECDF")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x11e7d9978>
```

</div>

<div class="cell-output cell-output-display">

![ECDF of petal length: a third of the flowers are below 2 cm, then a gap, then a steady climb to 1.0 near 7 cm.](./empirical-cumulative-distribution/4.png)

</div>
