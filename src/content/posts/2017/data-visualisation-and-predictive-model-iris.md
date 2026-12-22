---
title: "Data Visualisation and Predictive Model on IRIS dataset"
description: "Box, swarm, density and pair plots of the iris data, then five scikit-learn classifiers compared with 10-fold cross validation. SVM scores best at 0.98 and gets 28 of 30 test flowers right."
date: 2017-03-04T14:47:00Z
topic: ml
cover:
  idea: "28 of 30 flowers named correctly"
  motif: boundary
tags: ["Data Science", "Data Visualization", "Machine Learning", "Projects", "iris", "scikit-learn", "Seaborn", "SVM"]
note: "In today's scikit-learn, KFold with random_state but without shuffle=True raises an error. The Basemap import is never used and can be left out. iris.csv was not included with the post."
---

## Introduction

This notebook demos Data Visualisation and various Machine Learning Classification algorithms on IRIS dataset.

## 1) Loading Libraries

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

## 2) Data

```python
iris = pd.read_csv("iris.csv")
```

```python
iris.shape
```

<div class="cell-output cell-output-display">

```text
(150, 6)
```

</div>

```python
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
iris = iris.drop("Id",axis = 1)
```

```python
iris.head()
```

<div class="cell-output cell-output-display">

|     | SepalLengthCm | SepalWidthCm | PetalLengthCm | PetalWidthCm | Species     |
|-----|---------------|--------------|---------------|--------------|-------------|
| 0   | 5.1           | 3.5          | 1.4           | 0.2          | Iris-setosa |
| 1   | 4.9           | 3.0          | 1.4           | 0.2          | Iris-setosa |
| 2   | 4.7           | 3.2          | 1.3           | 0.2          | Iris-setosa |
| 3   | 4.6           | 3.1          | 1.5           | 0.2          | Iris-setosa |
| 4   | 5.0           | 3.6          | 1.4           | 0.2          | Iris-setosa |

</div>

```python
iris.describe()
```

<div class="cell-output cell-output-display">

|       | SepalLengthCm | SepalWidthCm | PetalLengthCm | PetalWidthCm |
|-------|---------------|--------------|---------------|--------------|
| count | 150.000000    | 150.000000   | 150.000000    | 150.000000   |
| mean  | 5.843333      | 3.054000     | 3.758667      | 1.198667     |
| std   | 0.828066      | 0.433594     | 1.764420      | 0.763161     |
| min   | 4.300000      | 2.000000     | 1.000000      | 0.100000     |
| 25%   | 5.100000      | 2.800000     | 1.600000      | 0.300000     |
| 50%   | 5.800000      | 3.000000     | 4.350000      | 1.300000     |
| 75%   | 6.400000      | 3.300000     | 5.100000      | 1.800000     |
| max   | 7.900000      | 4.400000     | 6.900000      | 2.500000     |

</div>

```python
iris.groupby("Species").size()
```

<div class="cell-output cell-output-display">

```text
Species
Iris-setosa        50
Iris-versicolor    50
Iris-virginica     50
dtype: int64
```

</div>

## 3) Data Visualisation

```python
iris.plot(kind = "box", subplots=True,layout=(2,2) ,sharex=False, sharey= False, figsize=(10,8))
```

<div class="cell-output cell-output-display">

```text
array([[<matplotlib.axes._subplots.AxesSubplot object at 0x1156b0588>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x1189c6b00>],
       [<matplotlib.axes._subplots.AxesSubplot object at 0x118a0a978>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x118a50eb8>]], dtype=object)
```

</div>

<div class="cell-output cell-output-display">

![Four box plots, one for each iris measurement; petal length and petal width have the tallest boxes for their range](./data-visualisation-and-predictive-model-iris/1.png)

</div>

```python
plt.figure(figsize=(12,10))
plt.subplot(2,2,1)
ax1 = sns.swarmplot(x='Species', y='SepalLengthCm', data=iris)
ax1.set_ylabel("Sepal Length (CM)")
plt.subplot(2,2,2)
ax2 = sns.swarmplot(x='Species', y='SepalWidthCm', data=iris)
ax2.set_ylabel("Sepal Width (CM)")
plt.subplot(2,2,3)
ax3 = sns.swarmplot(x='Species', y='PetalLengthCm', data=iris)
ax3.set_ylabel("Petal Length (CM)")
plt.subplot(2,2,4)
ax4 = sns.swarmplot(x='Species', y='PetalWidthCm', data=iris)
ax4.set_ylabel("Petal Width (CM)")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x119b38e80>
```

</div>

<div class="cell-output cell-output-display">

![Four swarm plots of the iris measurements by species: petal length and width separate setosa clearly](./data-visualisation-and-predictive-model-iris/2.png)

</div>

```python
iris.plot(kind = "density", figsize=(10,8))
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x119b3cc50>
```

</div>

<div class="cell-output cell-output-display">

![Density curves of the four measurements: sepal width has one tall peak at 3, both petal measurements have two peaks](./data-visualisation-and-predictive-model-iris/3.png)

</div>

```python
sns.pairplot(iris, hue = "Species")
```

<div class="cell-output cell-output-display">

```text
<seaborn.axisgrid.PairGrid at 0x11b086a20>
```

</div>

<div class="cell-output cell-output-display">

![Pair plot of the iris measurements by species: setosa stands apart, versicolor and virginica overlap a little](./data-visualisation-and-predictive-model-iris/4.png)

</div>

```python
corr=iris[['SepalLengthCm','SepalWidthCm','PetalLengthCm','PetalWidthCm']].corr()
```

```python
sns.heatmap(corr, vmax=1, square=True,annot=True)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11c4fb278>
```

</div>

<div class="cell-output cell-output-display">

![Correlation heatmap of the iris measurements: petal length and petal width have the strongest link, 0.96](./data-visualisation-and-predictive-model-iris/5.png)

</div>

## Multi-class classification

```python
from sklearn.model_selection import train_test_split
```

```python
X = iris.iloc[:,0:4]
Y = iris.iloc[:,4]
```

```python
X_train,X_test,Y_train,Y_test = train_test_split(X,Y, random_state = 22, test_size = 0.2)
```

```python
X_train.head()
```

<div class="cell-output cell-output-display">

|     | SepalLengthCm | SepalWidthCm | PetalLengthCm | PetalWidthCm |
|-----|---------------|--------------|---------------|--------------|
| 30  | 4.8           | 3.1          | 1.6           | 0.2          |
| 31  | 5.4           | 3.4          | 1.5           | 0.4          |
| 89  | 5.5           | 2.5          | 4.0           | 1.3          |
| 90  | 5.5           | 2.6          | 4.4           | 1.2          |
| 55  | 5.7           | 2.8          | 4.5           | 1.3          |

</div>

```python
Y_train.head()
```

<div class="cell-output cell-output-display">

```text
30        Iris-setosa
31        Iris-setosa
89    Iris-versicolor
90    Iris-versicolor
55    Iris-versicolor
Name: Species, dtype: object
```

</div>

```python
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
```

```python
models = []
models.append(("LR",LogisticRegression()))
models.append(("NB",GaussianNB()))
models.append(("KNN",KNeighborsClassifier()))
models.append(("DT",DecisionTreeClassifier()))
models.append(("SVM",SVC()))
```

```python
results = []
names = []
for name,model in models:
    kfold = KFold(n_splits=10, random_state=22)
    cv_result = cross_val_score(model,X_train,Y_train, cv = kfold,scoring = "accuracy")
    names.append(name)
    results.append(cv_result)
for i in range(len(names)):
    print(names[i],results[i].mean())
```

<div class="cell-output cell-output-stdout">

```text
LR 0.95
NB 0.958333333333
KNN 0.958333333333
DT 0.941666666667
SVM 0.983333333333
```

</div>

### Visualising the results

```python
ax = sns.violinplot(data=results)
ax.set_xticklabels(names)
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.text.Text at 0x11dadf588>,
 <matplotlib.text.Text at 0x11dacc080>,
 <matplotlib.text.Text at 0x11db479b0>,
 <matplotlib.text.Text at 0x11db4b4e0>,
 <matplotlib.text.Text at 0x11db4bfd0>]
```

</div>

<div class="cell-output cell-output-display">

![Violin plots of the cross validation scores of LR, NB, KNN, DT and SVM; SVM is highest and least spread](./data-visualisation-and-predictive-model-iris/6.png)

</div>

SVM has the highest score and less variance.

### Final Predictions using Test data

```python
svm = SVC()
svm.fit(X_train,Y_train)
predictions = svm.predict(X_test)
```

```python
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
```

```python
print(accuracy_score(Y_test,predictions))
```

<div class="cell-output cell-output-stdout">

```text
0.933333333333
```

</div>

```python
print(classification_report(Y_test,predictions))
```

<div class="cell-output cell-output-stdout">

```text
                 precision    recall  f1-score   support

    Iris-setosa       1.00      1.00      1.00         6
Iris-versicolor       0.83      1.00      0.91        10
 Iris-virginica       1.00      0.86      0.92        14

    avg / total       0.94      0.93      0.93        30
```

</div>

```python
conf = confusion_matrix(Y_test,predictions)
```

```python
label = ["Setosa","Versicolor","Virginica"]
sns.heatmap(conf, annot=True, xticklabels=label, yticklabels=label)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x11dad6048>
```

</div>

<div class="cell-output cell-output-display">

![Confusion matrix on 30 test flowers: 28 correct, two virginica taken for versicolor](./data-visualisation-and-predictive-model-iris/7.png)

</div>
