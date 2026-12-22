---
title: "Visualising Multivariate data using seaborn"
description: "Joint plots, pair plots and a correlation heatmap of a cars table in seaborn. Weight and horsepower go up together (0.86), while weight and miles per gallon move in opposite directions (-0.83)."
date: 2017-02-03T17:48:00Z
topic: data
cover:
  idea: "Weight and horsepower rise together"
  motif: heatmap
tags: ["Data Science","Data Visualization","Python","seaborn","pair plot","correlation","cars data set"]
note: "In current seaborn the size argument of jointplot is called height. The Basemap import is not used and can be left out."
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

## Joint plot

It is used to visualise bivariate distribution

```python
sns.jointplot(x='hp', y='mpg', data=cars, size = 8)
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.JointGrid at 0x11a8bdb70>
```

</div>

<div class="cell-output cell-output-display">

![Joint plot of horsepower and miles per gallon: a falling cloud of dots, a histogram on each side, correlation -0.78.](./visualising-multivariate-data-using-seaborn/1.png)

</div>

### 'kind' parameter in joint plot

scatter, reg, resid, kde, hex

```python
sns.jointplot(x='hp', y='mpg', data=cars, kind='hex')
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.JointGrid at 0x11d62d390>
```

</div>

<div class="cell-output cell-output-display">

![Joint plot of horsepower and miles per gallon with hexagons; the darkest ones, with most cars, lie near 90 and 145 hp.](./visualising-multivariate-data-using-seaborn/2.png)

</div>

```python
sns.jointplot(x='hp', y='mpg', data=cars, kind='reg')
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.JointGrid at 0x11d62dcc0>
```

</div>

<div class="cell-output cell-output-display">

![Joint plot of horsepower and miles per gallon with a falling regression line and a smooth curve over each histogram.](./visualising-multivariate-data-using-seaborn/3.png)

</div>

## pairplot( )

```python
sns.pairplot(cars)
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.PairGrid at 0x11dbe4828>
```

</div>

<div class="cell-output cell-output-display">

![Pair plot of seven car columns: scatter plots for every pair and a histogram of each column on the diagonal.](./visualising-multivariate-data-using-seaborn/4.png)

</div>

```python
sns.pairplot(cars, hue='origin', kind='reg')
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.PairGrid at 0x120531128>
```

</div>

<div class="cell-output cell-output-display">

![Pair plot of seven car columns with regression lines, coloured by American, European and Japanese origin.](./visualising-multivariate-data-using-seaborn/5.png)

</div>

## Heatmap

```python
corr=cars[['mpg','hp','weight','accelerate']].corr()
```

```python
sns.heatmap(corr, vmax=1, square=True,annot=True)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x1241018d0>
```

</div>

<div class="cell-output cell-output-display">

![Correlation heatmap: weight and hp 0.86, weight and mpg -0.83, hp and mpg -0.78, hp and accelerate -0.69.](./visualising-multivariate-data-using-seaborn/6.png)

</div>
