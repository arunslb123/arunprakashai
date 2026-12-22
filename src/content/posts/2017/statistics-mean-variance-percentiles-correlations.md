---
title: "Statistics: Computing Mean,Variance, Percentiles, Correlations in Python"
description: "Mean, percentiles, variance, standard deviation, covariance and Pearson correlation in NumPy and pandas, worked out on iris petals and two small arrays. Petal length and width have a correlation of 0.96."
date: 2017-02-04T10:00:00Z
topic: data
cover:
  idea: "Same mean, very different spread"
  motif: boxes
tags: ["Data Science","Data Visualization","Probability & Statistics","Python","NumPy","iris","standard deviation","covariance"]
note: "In current seaborn, sns.boxplot needs x= and y= in front of the two column names. The Basemap import is not used and can be left out."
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

## Computing Mean

```python
mean_petal = np.mean(iris['petal_length'])
print("Mean", mean_petal)
```

<div class="cell-output cell-output-stdout">

```text
Mean 3.7586666666666693
```

</div>

## Computing Percentiles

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

```python
x,y = ecdf(iris["petal_length"])
plt.plot(x,y, marker = '.', linestyle = 'none')
plt.margins(0.02)
plt.xlabel('petal length (cm)')
plt.ylabel("ECDF")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x11ce63630>
```

</div>

<div class="cell-output cell-output-display">

![ECDF of iris petal length: a third of the flowers are below 2 cm, then a gap, then a steady climb to 1.0 near 7 cm.](./statistics-mean-variance-percentiles-correlations/1.png)

</div>

```python
percentiles = np.array([2.5,5,10,20,50,75,90])
val = np.percentile(iris["petal_length"], percentiles)
print(val)
```

<div class="cell-output cell-output-stdout">

```text
[ 1.2725  1.3     1.4     1.5     4.35    5.1     5.8   ]
```

</div>

```python
x,y = ecdf(iris["petal_length"])
plt.plot(x,y, marker = '.', linestyle = 'none')
plt.plot(val, percentiles/100, marker ='D', color = 'red', linestyle='none')
plt.margins(0.02)
plt.xlabel('petal length (cm)')
plt.ylabel("ECDF")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x11da137b8>
```

</div>

<div class="cell-output cell-output-display">

![The same ECDF of petal length with seven red diamonds that mark the percentiles from 2.5 to 90.](./statistics-mean-variance-percentiles-correlations/2.png)

</div>

## Box plot

```python
sns.boxplot("species", "petal_length", data = iris)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11aa665c0>
```

</div>

<div class="cell-output cell-output-display">

![Box plots of petal length by species: setosa short with little spread, versicolor in the middle, virginica longest.](./statistics-mean-variance-percentiles-correlations/3.png)

</div>

## Computing variance

```python
total_var = np.var(iris["petal_length"])
print(total_var)
pd.pivot_table(iris, index="species",values="petal_length", aggfunc='var' )
```

<div class="cell-output cell-output-stdout">

```text
3.0924248888888854
```

</div>

<div class="cell-output cell-output-display">

```text
species
setosa        0.030106
versicolor    0.220816
virginica     0.304588
Name: petal_length, dtype: float64
```

</div>

## Computing standard deviation

```python
total_std = np.std(iris["petal_length"])
print(total_std)
pd.pivot_table(iris, index="species",values="petal_length", aggfunc='std' )
```

<div class="cell-output cell-output-stdout">

```text
1.7585291834055201
```

</div>

<div class="cell-output cell-output-display">

```text
species
setosa        0.173511
versicolor    0.469911
virginica     0.551895
Name: petal_length, dtype: float64
```

</div>

## Understanding spread distributions

Let's consider there are two data sets "a" and "b"

```python
a = np.array([-10,0,10,20,30])
b = np.array([8,9,10,11,12])
```

### Computing mean for "a" and "b"

```python
mean_a = np.mean(a)
mean_b = np.mean(b)
```

```python
mean_a
```

<div class="cell-output cell-output-display">

```text
10.0
```

</div>

```python
mean_b
```

<div class="cell-output cell-output-display">

```text
10.0
```

</div>

Here, the mean is same for both the data set, but if we examine closely, it's clearly seen that the dataset "b" is arranged closely and the dataset "a" is more dispersed

### Range of the dataset

Range is the difference between the smallest value and the largest value in the dataset

```python
range_a = np.max(a) - np.min(a)
range_b = np.max(b) - np.min(b)
```

```python
range_a
```

<div class="cell-output cell-output-display">

```text
40
```

</div>

```python
range_b
```

<div class="cell-output cell-output-display">

```text
4
```

</div>

### Variance of the dataset

Variance is average of sum of the squared distances from all the datapoint to mean of the dataset

```python
var_a = np.var(a)
var_b = np.var(b)
```

```python
print(var_a)
print(var_b)
```

<div class="cell-output cell-output-stdout">

```text
200.0
2.0
```

</div>

By comparing the variance of both the dataset, we can confirm that the dataset "b" is less dispersed.

### Standard deviation of the dataset

Standard deviation is the square root of the variance

```python
std_a = np.std(a)
std_b = np.std(b)
```

```python
print(std_a)
print(std_b)
```

<div class="cell-output cell-output-stdout">

```text
14.1421356237
1.41421356237
```

</div>

## Correlation between two variables

```python
plt.scatter(iris["petal_length"], iris["petal_width"])
```

<div class="cell-output cell-output-display">

```text
<matplotlib.collections.PathCollection at 0x11ea5a9b0>
```

</div>

<div class="cell-output cell-output-display">

![Scatter plot of petal length against petal width: two groups along one rising line, longer petals are also wider.](./statistics-mean-variance-percentiles-correlations/4.png)

</div>

### Computing the covariance matrix

```python
cov = np.cov(iris["petal_length"], iris["petal_width"])
print(cov)
```

<div class="cell-output cell-output-stdout">

```text
[[ 3.11317942  1.29638747]
 [ 1.29638747  0.58241432]]
```

</div>

Here, \[0,0\] is the variance of data x, and \[1,1\] is the variance of data y.  
\[0,1\] and \[1,0\] are the covariance of the above two dataset

```python
sns.heatmap(cov, annot=True)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11f0abe80>
```

</div>

<div class="cell-output cell-output-display">

![Heatmap of the 2 by 2 covariance matrix: 3.1 and 0.58 on the diagonal, 1.3 in the other two cells.](./statistics-mean-variance-percentiles-correlations/5.png)

</div>

## Computing the pearson correlation coefficient

```python
corr = np.corrcoef(iris["petal_length"], iris["petal_width"])
print(corr)
```

<div class="cell-output cell-output-stdout">

```text
[[ 1.         0.9627571]
 [ 0.9627571  1.       ]]
```

</div>

```python
sns.heatmap(corr)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11f4c7a20>
```

</div>

<div class="cell-output cell-output-display">

![Heatmap of the 2 by 2 correlation matrix without numbers: dark diagonal at 1, light cells at about 0.96.](./statistics-mean-variance-percentiles-correlations/6.png)

</div>

### Another way

```python
corr=iris[['petal_length','petal_width']].corr()
print(corr)
```

<div class="cell-output cell-output-stdout">

```text
              petal_length  petal_width
petal_length      1.000000     0.962757
petal_width       0.962757     1.000000
```

</div>

```python
sns.heatmap(corr, square=True,annot=True)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11ed5bb00>
```

</div>

<div class="cell-output cell-output-display">

![Labelled correlation heatmap of petal_length and petal_width: 1 on the diagonal, 0.96 in the other two cells.](./statistics-mean-variance-percentiles-correlations/7.png)

</div>
