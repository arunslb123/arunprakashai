---
title: "Linear Regression Visualisation using Seaborn"
description: "Regression and residual plots of a table of cars with seaborn: weight against horsepower, a straight line and a curve for miles per gallon, and separate lines for American, European and Japanese cars."
date: 2017-02-03T14:57:00Z
topic: data
cover:
  idea: "Residuals show what the line misses"
  motif: fit
tags: ["Data Science","Data Visualization","Python","seaborn","linear regression","residual plot","cars data set"]
note: "In current seaborn the size argument of lmplot is called height. The Basemap import is not used and can be left out."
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
cars.head()
```

<div class="cell-output cell-output-display">

|  | Model | MPG | Cylinders | Engine Disp | Horsepower | Weight | Accelerate | Year | Origin |
|----|----|----|----|----|----|----|----|----|----|
| 0 | amc ambassador dpl | 15.0 | 8 | 390.0 | 190 | 3850 | 8.5 | 70 | American |
| 1 | amc gremlin | 21.0 | 6 | 199.0 | 90 | 2648 | 15.0 | 70 | American |
| 2 | amc hornet | 18.0 | 6 | 199.0 | 97 | 2774 | 15.5 | 70 | American |
| 3 | amc rebel sst | 16.0 | 8 | 304.0 | 150 | 3433 | 12.0 | 70 | American |
| 4 | buick estate wagon (sw) | 14.0 | 8 | 455.0 | 225 | 3086 | 10.0 | 70 | American |

</div>

```python
cars.columns = ["model","mpg","cylinder","engine","hp","weight","accelerate","year","origin"]
```

```python
cars.head()
```

<div class="cell-output cell-output-display">

|  | model | mpg | cylinder | engine | hp | weight | accelerate | year | origin |
|----|----|----|----|----|----|----|----|----|----|
| 0 | amc ambassador dpl | 15.0 | 8 | 390.0 | 190 | 3850 | 8.5 | 70 | American |
| 1 | amc gremlin | 21.0 | 6 | 199.0 | 90 | 2648 | 15.0 | 70 | American |
| 2 | amc hornet | 18.0 | 6 | 199.0 | 97 | 2774 | 15.5 | 70 | American |
| 3 | amc rebel sst | 16.0 | 8 | 304.0 | 150 | 3433 | 12.0 | 70 | American |
| 4 | buick estate wagon (sw) | 14.0 | 8 | 455.0 | 225 | 3086 | 10.0 | 70 | American |

</div>

## Regression Plot

```python
sns.lmplot(x='weight', y='hp', data=cars, size=5, aspect=2)
plt.title("Weight vs HP")
plt.show()
```

<div class="cell-output cell-output-display">

![Scatter plot of weight against horsepower with a rising regression line; heavier cars have more horsepower.](./linear-regression-visualisation-using-seaborn/1.png)

</div>

## Generating residual plot of the regression line

```python
fig = plt.figure(figsize=(10,8))
sns.residplot(x = 'weight',y = 'hp', data = cars, color = "green")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11f1618d0>
```

</div>

<div class="cell-output cell-output-display">

![Residual plot of horsepower against weight: the gaps from the line grow wider for heavier cars, with one point above 100.](./linear-regression-visualisation-using-seaborn/2.png)

</div>

```python
fig = plt.figure(figsize=(10,8))
sns.residplot(x='hp', y='mpg', data=cars, color='green')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11ef3f4e0>
```

</div>

<div class="cell-output cell-output-display">

![Residual plot of miles per gallon against horsepower: a U shape around the zero line, so a straight line does not fit well.](./linear-regression-visualisation-using-seaborn/3.png)

</div>

## Higher order regressions

```python
# Generate a scatter plot of 'weight' and 'mpg' using red circles
plt.scatter(cars['weight'], cars['mpg'], label='data', color='red', marker='o')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.collections.PathCollection at 0x11fe96588>
```

</div>

<div class="cell-output cell-output-display">

![Scatter plot of weight against miles per gallon in red dots; mileage falls as weight rises, steeply at first.](./linear-regression-visualisation-using-seaborn/4.png)

</div>

```python
# Plot in blue a linear regression of order 1 between 'weight' and 'mpg'
# Generate a scatter plot of 'weight' and 'mpg' using red circles
plt.figure(figsize=(10,8))
plt.scatter(cars['weight'], cars['mpg'], label='data', color='red', marker='o')
sns.regplot(x='weight', y='mpg', data=cars, scatter=None, color='blue', label='order 1')
# Plot in green a linear regression of order 2 between 'weight' and 'mpg'
sns.regplot(x='weight', y='mpg', data=cars, scatter=None, order=2, color='green', label='order 2')

plt.legend(loc='upper right')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.legend.Legend at 0x1212b50f0>
```

</div>

<div class="cell-output cell-output-display">

![Weight against miles per gallon with a straight blue line (order 1) and a green curve (order 2) that follows the bend in the data.](./linear-regression-visualisation-using-seaborn/5.png)

</div>

```python
sns.lmplot(x='weight', y='hp', data=cars, hue='origin', palette='Set1')
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.FacetGrid at 0x121515ef0>
```

</div>

<div class="cell-output cell-output-display">

```text
<matplotlib.figure.Figure at 0x121bcdac8>
```

</div>

<div class="cell-output cell-output-display">

![Weight against horsepower with one regression line per origin: Japanese steepest, then American, then European.](./linear-regression-visualisation-using-seaborn/6.png)

</div>

## Grouping linear regressions by row or column

```python
sns.lmplot(x='weight', y='hp', data=cars, col='origin')
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.FacetGrid at 0x117ccacc0>
```

</div>

<div class="cell-output cell-output-display">

![Three panels of weight against horsepower with a regression line each, for American, European and Japanese cars.](./linear-regression-visualisation-using-seaborn/7.png)

</div>
