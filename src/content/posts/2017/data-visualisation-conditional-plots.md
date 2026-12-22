---
title: "Data Visualisation: Conditional Plots"
description: "Ages and fares of the Titanic passengers in seaborn: histograms and density curves first, then a FacetGrid that splits the age curve by survival, passenger class and sex."
date: 2017-01-30T14:50:00Z
topic: data
cover:
  idea: "One age curve for each group"
  motif: grid
tags: ["Data Science", "Data Visualization", "Python", "seaborn", "Matplotlib", "Titanic", "FacetGrid"]
note: "In current seaborn, FacetGrid takes height in place of size, and histplot replaces the deprecated distplot. titanic.csv was not included with the post."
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

## Data

```python
titanic = pd.read_csv("titanic.csv")
```

```python
print(titanic.head())
```

<div class="cell-output cell-output-stdout">

```text
   PassengerId  Survived  Pclass  \
0            1         0       3   
1            2         1       1   
2            3         1       3   
3            4         1       1   
4            5         0       3   

                                                Name     Sex   Age  SibSp  \
0                            Braund, Mr. Owen Harris    male  22.0      1   
1  Cumings, Mrs. John Bradley (Florence Briggs Th...  female  38.0      1   
2                             Heikkinen, Miss. Laina  female  26.0      0   
3       Futrelle, Mrs. Jacques Heath (Lily May Peel)  female  35.0      1   
4                           Allen, Mr. William Henry    male  35.0      0   

   Parch            Ticket     Fare Cabin Embarked  
0      0         A/5 21171   7.2500   NaN        S  
1      0          PC 17599  71.2833   C85        C  
2      0  STON/O2. 3101282   7.9250   NaN        S  
3      0            113803  53.1000  C123        S  
4      0            373450   8.0500   NaN        S
```

</div>

```python
titanic.shape
```

<div class="cell-output cell-output-display">

```text
(891, 12)
```

</div>

```python
cols = ['Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
titanic = titanic[cols].dropna()
```

## Removed unwanted columns

```python
titanic.head()
```

<div class="cell-output cell-output-display">

|     | Survived | Pclass | Sex    | Age  | SibSp | Parch | Fare    | Embarked |
|-----|----------|--------|--------|------|-------|-------|---------|----------|
| 0   | 0        | 3      | male   | 22.0 | 1     | 0     | 7.2500  | S        |
| 1   | 1        | 1      | female | 38.0 | 1     | 0     | 71.2833 | C        |
| 2   | 1        | 3      | female | 26.0 | 0     | 0     | 7.9250  | S        |
| 3   | 1        | 1      | female | 35.0 | 1     | 0     | 53.1000 | S        |
| 4   | 0        | 3      | male   | 35.0 | 0     | 0     | 8.0500  | S        |

</div>

## Visualizing using seaborn

### Histogram

```python
sns.distplot(titanic["Fare"])
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x119948c88>
```

</div>

<div class="cell-output cell-output-display">

![Histogram with density curve of Titanic fares: most are below 50, a few reach past 500](./data-visualisation-conditional-plots/1.png)

</div>

```python
sns.distplot(titanic["Age"])
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x119991320>
```

</div>

<div class="cell-output cell-output-display">

![Histogram with density curve of passenger ages: the peak is in the twenties, with a small bump for young children](./data-visualisation-conditional-plots/2.png)

</div>

```python
plt.boxplot(titanic["Age"])
```

<div class="cell-output cell-output-display">

```text
{'boxes': [<matplotlib.lines.Line2D at 0x1198a3ef0>],
 'caps': [<matplotlib.lines.Line2D at 0x1198b9a90>,
  <matplotlib.lines.Line2D at 0x119a3ee10>],
 'fliers': [<matplotlib.lines.Line2D at 0x11ce79b00>],
 'means': [],
 'medians': [<matplotlib.lines.Line2D at 0x119a3e860>],
 'whiskers': [<matplotlib.lines.Line2D at 0x1198a30b8>,
  <matplotlib.lines.Line2D at 0x1198b9e10>]}
```

</div>

<div class="cell-output cell-output-display">

![Box plot of passenger ages: the median is 28, the box runs from 20 to 38, the upper whisker ends at 65](./data-visualisation-conditional-plots/3.png)

</div>

### Generating a kernal density plot

```python
sns.kdeplot(titanic["Age"], shade= True)
plt.xlabel("Age")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x11d3d5b70>
```

</div>

<div class="cell-output cell-output-display">

![Shaded density curve of passenger ages with a peak near 25 and a small bump below 10](./data-visualisation-conditional-plots/4.png)

</div>

### Conditional distribution using single condition

```python
g = sns.FacetGrid(titanic, col = "Survived", size = 5)
g.map(sns.kdeplot, "Age")
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.FacetGrid at 0x1209bd400>
```

</div>

<div class="cell-output cell-output-display">

![Two age curves side by side, died and survived: the survivors have a clear extra bump for young children](./data-visualisation-conditional-plots/5.png)

</div>

```python
g = sns.FacetGrid(titanic, col = "Pclass",size = 5)
g.map(sns.kdeplot,"Age")
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.FacetGrid at 0x120bef0f0>
```

</div>

<div class="cell-output cell-output-display">

![Three age curves by passenger class: first class is older and flatter, third class peaks in the early twenties](./data-visualisation-conditional-plots/6.png)

</div>

### Creating a Conditional Plot using two conditions

Tip : use row parameter

```python
g = sns.FacetGrid(titanic, row = "Pclass",col = "Survived", size = 5)
g.map(sns.kdeplot, "Age")
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.FacetGrid at 0x120c02780>
```

</div>

<div class="cell-output cell-output-display">

![Six age curves, three classes by died or survived: a bump for young children shows among second and third class survivors](./data-visualisation-conditional-plots/7.png)

</div>

### Creating a Conditional Plot using three conditions

Tip: use hue

```python
g = sns.FacetGrid(titanic, row = "Pclass", col = "Survived", hue = "Sex", size = 5)
g.map(sns.kdeplot, "Age", shade = True)
g.add_legend()
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.FacetGrid at 0x11d7c7b70>
```

</div>

<div class="cell-output cell-output-display">

![Six panels by class and survival with shaded age curves for men in blue and women in green](./data-visualisation-conditional-plots/8.png)

</div>
