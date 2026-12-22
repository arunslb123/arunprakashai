---
title: "Machine Learning Data Preprocessing Template"
description: "A scikit-learn template tried on a table of ten customers: fill missing ages and salaries with the mean, turn countries into 0/1 columns, split into train and test sets, and scale the features."
date: 2017-06-29T13:45:00Z
topic: ml
cover:
  idea: "Fill gaps, encode words, then scale"
  motif: pipeline
tags: ["Data Science","Machine Learning","Python","scikit-learn","missing values","one-hot encoding","feature scaling"]
note: "scikit-learn 0.22 removed Imputer and OneHotEncoder's categorical_features: use SimpleImputer and ColumnTransformer. Data.csv was not included with the post, but the whole table is shown."
---

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
import warnings
warnings.filterwarnings('ignore')
%config InlineBackend.figure_format = 'retina'
```

## Import the data

```python
data = pd.read_csv("Data.csv")
```

```python
data
```

<div class="cell-output cell-output-display">

|     | Country | Age  | Salary  | Purchased |
|-----|---------|------|---------|-----------|
| 0   | France  | 44.0 | 72000.0 | No        |
| 1   | Spain   | 27.0 | 48000.0 | Yes       |
| 2   | Germany | 30.0 | 54000.0 | No        |
| 3   | Spain   | 38.0 | 61000.0 | No        |
| 4   | Germany | 40.0 | NaN     | Yes       |
| 5   | France  | 35.0 | 58000.0 | Yes       |
| 6   | Spain   | NaN  | 52000.0 | No        |
| 7   | France  | 48.0 | 79000.0 | Yes       |
| 8   | Germany | 50.0 | 83000.0 | No        |
| 9   | France  | 37.0 | 67000.0 | Yes       |

</div>

```python
X = data.iloc[:,:-1]
```

```python
y = data.iloc[:,-1]
```

```python
X
```

<div class="cell-output cell-output-display">

|     | Country | Age  | Salary  |
|-----|---------|------|---------|
| 0   | France  | 44.0 | 72000.0 |
| 1   | Spain   | 27.0 | 48000.0 |
| 2   | Germany | 30.0 | 54000.0 |
| 3   | Spain   | 38.0 | 61000.0 |
| 4   | Germany | 40.0 | NaN     |
| 5   | France  | 35.0 | 58000.0 |
| 6   | Spain   | NaN  | 52000.0 |
| 7   | France  | 48.0 | 79000.0 |
| 8   | Germany | 50.0 | 83000.0 |
| 9   | France  | 37.0 | 67000.0 |

</div>

```python
y
```

<div class="cell-output cell-output-display">

```text
0     No
1    Yes
2     No
3     No
4    Yes
5    Yes
6     No
7    Yes
8     No
9    Yes
Name: Purchased, dtype: object
```

</div>

## Imputation for missing data

```python
from sklearn.preprocessing import Imputer
```

```python
imputer = Imputer(missing_values="NaN", strategy= "mean", axis=0)
```

```python
imputer = imputer.fit(X.iloc[:,1:3])
```

```python
X.iloc[:,1:3] = imputer.transform(X.iloc[:,1:3])
```

```python
X
```

<div class="cell-output cell-output-display">

|     | Country | Age       | Salary       |
|-----|---------|-----------|--------------|
| 0   | France  | 44.000000 | 72000.000000 |
| 1   | Spain   | 27.000000 | 48000.000000 |
| 2   | Germany | 30.000000 | 54000.000000 |
| 3   | Spain   | 38.000000 | 61000.000000 |
| 4   | Germany | 40.000000 | 63777.777778 |
| 5   | France  | 35.000000 | 58000.000000 |
| 6   | Spain   | 38.777778 | 52000.000000 |
| 7   | France  | 48.000000 | 79000.000000 |
| 8   | Germany | 50.000000 | 83000.000000 |
| 9   | France  | 37.000000 | 67000.000000 |

</div>

## Ecoding categorical data

```python
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
```

```python
labelencoder = LabelEncoder()
```

```python
X.iloc[:,0] = labelencoder.fit_transform(X.iloc[:,0])
```

```python
X
```

<div class="cell-output cell-output-display">

|     | Country | Age       | Salary       |
|-----|---------|-----------|--------------|
| 0   | 0       | 44.000000 | 72000.000000 |
| 1   | 2       | 27.000000 | 48000.000000 |
| 2   | 1       | 30.000000 | 54000.000000 |
| 3   | 2       | 38.000000 | 61000.000000 |
| 4   | 1       | 40.000000 | 63777.777778 |
| 5   | 0       | 35.000000 | 58000.000000 |
| 6   | 2       | 38.777778 | 52000.000000 |
| 7   | 0       | 48.000000 | 79000.000000 |
| 8   | 1       | 50.000000 | 83000.000000 |
| 9   | 0       | 37.000000 | 67000.000000 |

</div>

```python
onehotencoder = OneHotEncoder(categorical_features=[0])
```

```python
X = onehotencoder.fit_transform(X).toarray()
```

```python
X
```

<div class="cell-output cell-output-display">

```text
array([[  1.00000000e+00,   0.00000000e+00,   0.00000000e+00,
          4.40000000e+01,   7.20000000e+04],
       [  0.00000000e+00,   0.00000000e+00,   1.00000000e+00,
          2.70000000e+01,   4.80000000e+04],
       [  0.00000000e+00,   1.00000000e+00,   0.00000000e+00,
          3.00000000e+01,   5.40000000e+04],
       [  0.00000000e+00,   0.00000000e+00,   1.00000000e+00,
          3.80000000e+01,   6.10000000e+04],
       [  0.00000000e+00,   1.00000000e+00,   0.00000000e+00,
          4.00000000e+01,   6.37777778e+04],
       [  1.00000000e+00,   0.00000000e+00,   0.00000000e+00,
          3.50000000e+01,   5.80000000e+04],
       [  0.00000000e+00,   0.00000000e+00,   1.00000000e+00,
          3.87777778e+01,   5.20000000e+04],
       [  1.00000000e+00,   0.00000000e+00,   0.00000000e+00,
          4.80000000e+01,   7.90000000e+04],
       [  0.00000000e+00,   1.00000000e+00,   0.00000000e+00,
          5.00000000e+01,   8.30000000e+04],
       [  1.00000000e+00,   0.00000000e+00,   0.00000000e+00,
          3.70000000e+01,   6.70000000e+04]])
```

</div>

```python
labelencoder_y = LabelEncoder()
```

```python
y = labelencoder_y.fit_transform(y)
```

```python
y
```

<div class="cell-output cell-output-display">

```text
array([0, 1, 0, 0, 1, 1, 0, 1, 0, 1])
```

</div>

## Train test split

```python
from sklearn.model_selection import train_test_split
```

```python
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size = 0.2, random_state = 42)
```

## Feature Scaling

```python
from sklearn.preprocessing import StandardScaler
```

```python
sc_X = StandardScaler()
```

```python
X_train = sc_X.fit_transform(X_train)
```

```python
X_test = sc_X.transform(X_test)
```

```python
X_train
```

<div class="cell-output cell-output-display">

```text
array([[ 1.        , -0.57735027, -0.57735027, -0.7529426 , -0.62603778],
       [ 1.        , -0.57735027, -0.57735027,  1.00845381,  1.01304295],
       [ 1.        , -0.57735027, -0.57735027,  1.79129666,  1.83258331],
       [-1.        ,  1.73205081, -0.57735027, -1.73149616, -1.09434656],
       [ 1.        , -0.57735027, -0.57735027, -0.36152118,  0.42765698],
       [-1.        ,  1.73205081, -0.57735027,  0.22561096,  0.05040824],
       [-1.        , -0.57735027,  1.73205081, -0.16581046, -0.27480619],
       [-1.        , -0.57735027,  1.73205081, -0.01359102, -1.32850095]])
```

</div>
