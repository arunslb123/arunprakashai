---
title: "k-NN, Linear Regression, Cross Validation using scikit-learn"
description: "k-NN on the iris data with k from 1 to 24, linear regression of sales on TV, radio and newspaper advertising, then the same regression with 10-fold cross validation, for a root mean squared error of about 1.75."
date: 2017-04-09T13:07:00Z
topic: ml
cover:
  idea: "Every row is test data exactly once"
  motif: folds
tags: ["Data Science", "Machine Learning", "Python", "scikit-learn", "k-nearest neighbours", "linear regression", "cross-validation"]
note: "scikit-learn no longer accepts the scorer name mean_squared_error: use neg_mean_squared_error. In seaborn, the size argument of pairplot is now called height."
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

## kNN

```python
from sklearn.datasets import load_iris
```

```python
iris = load_iris()
```

```python
X = iris.data
```

```python
y = iris.target
```

```python
from sklearn.neighbors import KNeighborsClassifier
```

```python
knn = KNeighborsClassifier(n_neighbors=1)
```

```python
knn
```

<div class="cell-output cell-output-display">

```text
KNeighborsClassifier(algorithm='auto', leaf_size=30, metric='minkowski',
           metric_params=None, n_jobs=1, n_neighbors=1, p=2,
           weights='uniform')
```

</div>

```python
knn.fit(X,y)
```

<div class="cell-output cell-output-display">

```text
KNeighborsClassifier(algorithm='auto', leaf_size=30, metric='minkowski',
           metric_params=None, n_jobs=1, n_neighbors=1, p=2,
           weights='uniform')
```

</div>

```python
knn.predict([[1,2,3,4],[2,2,2,2]])
```

<div class="cell-output cell-output-display">

```text
array([2, 0])
```

</div>

```python
from sklearn.model_selection import train_test_split
```

```python
X_Train,X_test,y_train, y_test = train_test_split(X,y,test_size = 0.4, random_state = 4)
```

```python
knn = KNeighborsClassifier(n_neighbors=1)
```

```python
knn.fit(X_Train, y_train)
```

<div class="cell-output cell-output-display">

```text
KNeighborsClassifier(algorithm='auto', leaf_size=30, metric='minkowski',
           metric_params=None, n_jobs=1, n_neighbors=1, p=2,
           weights='uniform')
```

</div>

```python
y_predicted = knn.predict(X_test)
```

```python
y_predicted
```

<div class="cell-output cell-output-display">

```text
array([2, 0, 2, 2, 2, 1, 2, 0, 0, 1, 0, 0, 0, 1, 2, 0, 1, 0, 0, 2, 0, 2, 1,
       0, 0, 0, 0, 0, 0, 2, 1, 0, 2, 0, 1, 2, 2, 1, 1, 0, 2, 0, 1, 0, 2, 0,
       0, 1, 1, 2, 0, 1, 2, 2, 1, 1, 0, 1, 1, 1])
```

</div>

```python
from sklearn.metrics import accuracy_score
```

```python
accuracy_score(y_test,y_predicted)
```

<div class="cell-output cell-output-display">

```text
0.94999999999999996
```

</div>

```python
k = np.arange(1,25)
```

```python
k_result = []
for val in k:
    knn = KNeighborsClassifier(n_neighbors=val)
    knn.fit(X_Train,y_train)
    y_predict = knn.predict(X_test)
    k_result.append(accuracy_score(y_test,y_predict))
```

```python
plt.plot(k,k_result)
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x11b69d710>]
```

</div>

<div class="cell-output cell-output-display">

![Line chart of test accuracy for k from 1 to 24: 0.95 at k = 1, 0.983 from 6 to 17 and again at 19, back to 0.95 at 24](./k-nn-linear-regression-cross-validation/1.png)

</div>

## Linear Regression

```python
data = pd.read_csv('http://www-bcf.usc.edu/~gareth/ISL/Advertising.csv', index_col=0)
data.head()
```

<div class="cell-output cell-output-display">

|     | TV    | Radio | Newspaper | Sales |
|-----|-------|-------|-----------|-------|
| 1   | 230.1 | 37.8  | 69.2      | 22.1  |
| 2   | 44.5  | 39.3  | 45.1      | 10.4  |
| 3   | 17.2  | 45.9  | 69.3      | 9.3   |
| 4   | 151.5 | 41.3  | 58.5      | 18.5  |
| 5   | 180.8 | 10.8  | 58.4      | 12.9  |

</div>

```python
sns.pairplot(data, x_vars=["TV","Radio","Newspaper"], y_vars="Sales", size=7, aspect=0.8)
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.PairGrid at 0x11f9c76a0>
```

</div>

<div class="cell-output cell-output-display">

![Scatter plots of sales against TV, radio and newspaper spending; TV shows the clearest rise, newspaper hardly any](./k-nn-linear-regression-cross-validation/2.png)

</div>

```python
sns.pairplot(data, x_vars=["TV","Radio","Newspaper"], y_vars="Sales", size=7, aspect=0.8, kind="reg")
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.PairGrid at 0x11fe50c50>
```

</div>

<div class="cell-output cell-output-display">

![The same three scatter plots with a regression line each: steep for TV and radio, flatter and less certain for newspaper](./k-nn-linear-regression-cross-validation/3.png)

</div>

```python
X = data[["TV","Radio","Newspaper"]]
```

```python
X.head()
```

<div class="cell-output cell-output-display">

|     | TV    | Radio | Newspaper |
|-----|-------|-------|-----------|
| 1   | 230.1 | 37.8  | 69.2      |
| 2   | 44.5  | 39.3  | 45.1      |
| 3   | 17.2  | 45.9  | 69.3      |
| 4   | 151.5 | 41.3  | 58.5      |
| 5   | 180.8 | 10.8  | 58.4      |

</div>

```python
y = data["Sales"]
```

```python
y.head()
```

<div class="cell-output cell-output-display">

```text
1    22.1
2    10.4
3     9.3
4    18.5
5    12.9
Name: Sales, dtype: float64
```

</div>

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
```

```python
X_train, X_test, y_train, y_test = train_test_split(X,y, random_state = 7, test_size = 0.3)
```

```python
model = LinearRegression()
```

```python
model.fit(X_train, y_train)
```

<div class="cell-output cell-output-display">

```text
LinearRegression(copy_X=True, fit_intercept=True, n_jobs=1, normalize=False)
```

</div>

```python
predicted = model.predict(X_test)
```

```python
np.sqrt(mean_squared_error(y_test, predicted))
```

<div class="cell-output cell-output-display">

```text
1.6470911556016581
```

</div>

```python
model.intercept_
```

<div class="cell-output cell-output-display">

```text
2.5971913990213036
```

</div>

```python
model.coef_
```

<div class="cell-output cell-output-display">

```text
array([  4.71259657e-02,   1.90987993e-01,  -1.93812266e-05])
```

</div>

## kFold Cross Validation

```python
data = pd.read_csv('http://www-bcf.usc.edu/~gareth/ISL/Advertising.csv', index_col=0)
```

```python
X = data[["TV","Radio","Newspaper"]]
y = data["Sales"]
```

```python
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
```

```python
model = LinearRegression()
kfold = KFold(n_splits=10)
score = cross_val_score(model,X,y,cv = kfold,scoring = "mean_squared_error")
```

```python
score
```

<div class="cell-output cell-output-display">

```text
array([-3.56038438, -3.29767522, -2.08943356, -2.82474283, -1.3027754 ,
       -1.74163618, -8.17338214, -2.11409746, -3.04273109, -2.45281793])
```

</div>

```python
score.mean()
```

<div class="cell-output cell-output-display">

```text
-3.0599676181185136
```

</div>

```python
score = -score.mean()
```

```python
score = np.sqrt(score)
```

```python
score
```

<div class="cell-output cell-output-display">

```text
1.749276312684338
```

</div>
