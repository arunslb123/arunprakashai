---
title: "Data Visualisation: Seaborn"
description: "Charts straight from pandas, from line and scatter to box, histogram and density, then the Seaborn versions: joint plots, a pair plot of the iris data, and swarm and violin plots side by side."
date: 2017-06-27T12:58:00Z
topic: data
cover:
  idea: "Try one table in many chart types"
  motif: grid
tags: ["Data Science", "Data Visualization", "Python", "Seaborn", "pandas", "matplotlib", "iris"]
note: "pandas.tools.plotting is now pandas.plotting, and normed=True is now density=True. seaborn has deprecated distplot (use histplot) and wants x= and y= by name; the size argument of pairplot is now height. iris.csv was not included."
---

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

%matplotlib inline
```

```python
# see the pre-defined styles provided.
plt.style.available
```

<div class="cell-output cell-output-display">

```text
['seaborn-dark',
 'seaborn-ticks',
 'seaborn',
 'bmh',
 'seaborn-pastel',
 'seaborn-whitegrid',
 'seaborn-colorblind',
 'seaborn-muted',
 'seaborn-notebook',
 'dark_background',
 'seaborn-bright',
 'grayscale',
 'seaborn-deep',
 'fivethirtyeight',
 'classic',
 'seaborn-dark-palette',
 'seaborn-darkgrid',
 'ggplot',
 'seaborn-white',
 'seaborn-poster',
 'seaborn-talk',
 'seaborn-paper']
```

</div>

```python
# use the 'seaborn-colorblind' style
plt.style.use('fivethirtyeight')
```

```python
plt.plot(4,5,"o")
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x121224940>]
```

</div>

<div class="cell-output cell-output-display">

![Plot with a single blue dot at x = 4, y = 5](./data-visualisation-seaborn/1.png)

</div>

```python
np.random.seed(123)

df = pd.DataFrame({'A': np.random.randn(365).cumsum(0), 
                   'B': np.random.randn(365).cumsum(0) + 20,
                   'C': np.random.randn(365).cumsum(0) - 20}, 
                  index=pd.date_range('1/1/2017', periods=365))
df.head()
```

<div class="cell-output cell-output-display">

|            | A         | B         | C          |
|------------|-----------|-----------|------------|
| 2017-01-01 | -1.085631 | 20.059291 | -20.230904 |
| 2017-01-02 | -0.088285 | 21.803332 | -16.659325 |
| 2017-01-03 | 0.194693  | 20.835588 | -17.055481 |
| 2017-01-04 | -1.311601 | 21.255156 | -17.093802 |
| 2017-01-05 | -1.890202 | 21.462083 | -19.518638 |

</div>

```python
df.plot(); # add a semi-colon to the end of the plotting call to suppress unwanted output
```

<div class="cell-output cell-output-display">

![Line chart of three random walks through 2017: B climbs to about 38, A ends near -17, C falls to about -60](./data-visualisation-seaborn/2.png)

</div>

```python
df.plot('A','B', kind = 'scatter');
```

<div class="cell-output cell-output-display">

![Scatter plot of B against A, 365 points that drift from lower right to upper left](./data-visualisation-seaborn/3.png)

</div>

You can also choose the plot kind by using the `DataFrame.plot.kind` methods instead of providing the `kind` keyword argument.  
`kind` :

- `'line'` : line plot (default)
- `'bar'` : vertical bar plot
- `'barh'` : horizontal bar plot
- `'hist'` : histogram
- `'box'` : boxplot
- `'kde'` : Kernel Density Estimation plot
- `'density'` : same as 'kde'
- `'area'` : area plot
- `'pie'` : pie plot
- `'scatter'` : scatter plot
- `'hexbin'` : hexbin plot

```python
# create a scatter plot of columns 'A' and 'C', with changing color (c) and size (s) based on column 'B'
df.plot.scatter('A', 'C', c='B', s=df['B'], colormap='viridis')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x1213407f0>
```

</div>

<div class="cell-output cell-output-display">

![Scatter plot of C against A, with colour and dot size taken from B, from dark purple at 10 to yellow above 35](./data-visualisation-seaborn/4.png)

</div>

```python
ax = df.plot.scatter('A', 'C', c='B', s=df['B'], colormap='viridis')
ax.set_aspect('equal')
```

<div class="cell-output cell-output-display">

![The same scatter of C against A with equal axis scales, now a tall, narrow chart](./data-visualisation-seaborn/5.png)

</div>

```python
df.plot.box();
```

<div class="cell-output cell-output-display">

![Box plots of A, B and C with medians near 1, 20 and -46](./data-visualisation-seaborn/6.png)

</div>

```python
df.plot.hist(alpha=0.7);
```

<div class="cell-output cell-output-display">

![Overlapping histograms: C on the left below zero, A around zero, B on the right above zero](./data-visualisation-seaborn/7.png)

</div>

```python
df.plot.kde();
```

<div class="cell-output cell-output-display">

![Density curves of A, B and C: A has the tallest peak near 3, B has two peaks, C spreads from -80 to 0](./data-visualisation-seaborn/8.png)

</div>

```python
iris = pd.read_csv('iris.csv')
iris.head()
```

<div class="cell-output cell-output-display">

|     | Id  | SepalLengthCm | SepalWidthCm | PetalLengthCm | PetalWidthCm | Species     |
|-----|-----|---------------|--------------|---------------|--------------|-------------|
| 0   | 1   | 5.1           | 3.5          | 1.4           | 0.2          | Iris-setosa |
| 1   | 2   | 4.9           | 3.0          | 1.4           | 0.2          | Iris-setosa |
| 2   | 3   | 4.7           | 3.2          | 1.3           | 0.2          | Iris-setosa |
| 3   | 4   | 4.6           | 3.1          | 1.5           | 0.2          | Iris-setosa |
| 4   | 5   | 5.0           | 3.6          | 1.4           | 0.2          | Iris-setosa |

</div>

```python
iris = iris.drop("Id", axis = 1)
```

```python
plt.figure(figsize=(10,8))
pd.tools.plotting.parallel_coordinates(iris, 'Species');
```

<div class="cell-output cell-output-display">

![Parallel coordinates of the iris data: setosa lines drop at petal length, where virginica lines are highest](./data-visualisation-seaborn/9.png)

</div>

## Seaborn

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```

```python
np.random.seed(1234)

v1 = pd.Series(np.random.normal(0,10,1000), name='v1')
v2 = pd.Series(2*v1 + np.random.normal(60,15,1000), name='v2')
```

```python
plt.figure()
plt.hist(v1, alpha=0.7, bins=np.arange(-50,150,5), label='v1');
plt.hist(v2, alpha=0.7, bins=np.arange(-50,150,5), label='v2');
plt.legend();
```

<div class="cell-output cell-output-display">

![Two overlapping histograms: v1 narrow around 0, v2 wide around 60](./data-visualisation-seaborn/10.png)

</div>

```python
# plot a kernel density estimation over a stacked barchart
plt.figure()
plt.hist([v1, v2], histtype='barstacked', normed=True);
v3 = np.concatenate((v1,v2))
sns.kdeplot(v3);
```

<div class="cell-output cell-output-display">

![Stacked histogram of v1 and v2 with a density curve on top, one peak near 0 and a lower one near 60](./data-visualisation-seaborn/11.png)

</div>

```python
plt.figure()
# we can pass keyword arguments for each individual component of the plot
sns.distplot(v3, hist_kws={'color': 'Teal'}, kde_kws={'color': 'Navy'});
```

<div class="cell-output cell-output-display">

![Teal histogram of v1 and v2 together with a navy density curve, peaks near 0 and 60](./data-visualisation-seaborn/12.png)

</div>

```python
sns.jointplot(v1, v2, alpha=0.4);
```

<div class="cell-output cell-output-display">

![Joint plot of v1 and v2: a rising cloud of points with a histogram on each side, correlation 0.8](./data-visualisation-seaborn/13.png)

</div>

```python
grid = sns.jointplot(v1, v2, alpha=0.4);
grid.ax_joint.set_aspect('equal')
```

<div class="cell-output cell-output-display">

![The same joint plot with equal axis scales, so the cloud of points is narrow and steep](./data-visualisation-seaborn/14.png)

</div>

```python
sns.jointplot(v1, v2, kind='hex');
```

<div class="cell-output cell-output-display">

![Hexbin joint plot of v1 and v2, darkest in the middle of the rising cloud](./data-visualisation-seaborn/15.png)

</div>

```python
# set the seaborn style for all the following plots
sns.set_style('white')

sns.jointplot(v1, v2, kind='kde', space=0);
```

<div class="cell-output cell-output-display">

![Density joint plot of v1 and v2: contours along a rising diagonal, with a smooth curve on each side](./data-visualisation-seaborn/16.png)

</div>

```python
sns.pairplot(iris, hue='Species', diag_kind='kde', size=2);
```

<div class="cell-output cell-output-display">

![Pair plot of the four iris measurements by species: setosa stands apart, versicolor and virginica overlap](./data-visualisation-seaborn/17.png)

</div>

```python
plt.figure(figsize=(8,6))
plt.subplot(121)
sns.swarmplot('Species', 'PetalLengthCm', data=iris);
plt.subplot(122)
sns.violinplot('Species', 'PetalLengthCm', data=iris);
```

<div class="cell-output cell-output-display">

![Swarm plot and violin plot of petal length by species: setosa shortest, versicolor in between, virginica longest](./data-visualisation-seaborn/18.png)

</div>
