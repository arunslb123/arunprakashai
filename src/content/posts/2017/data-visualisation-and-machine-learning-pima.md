---
title: "Data Visualisation and Machine Learning on Pima Indians Dataset"
description: "Charts of the Pima Indians diabetes data, the four best features picked with SelectKBest, then five classifiers with 10-fold cross validation. Logistic regression and SVM tie at 0.777; SVM reaches 0.734 on the test set."
date: 2017-03-05T00:29:00Z
topic: ml
cover:
  idea: "Ten scores per model, not just one"
  motif: boxes
tags: ["Data Science", "Data Visualization", "Machine Learning", "Projects", "Python", "Pima Indians diabetes", "scikit-learn", "feature selection", "classification"]
note: "In today's scikit-learn, KFold with random_state but without shuffle=True raises an error. diabetes.csv was not included with the post."
---

## Introduction

This notebook demos Data Visualisation and various Machine Learning Classification algorithms on Pima Indians dataset.

```python
from IPython.display import YouTubeVideo
YouTubeVideo("pN4HqWRybwk")
```

<div class="cell-output cell-output-display">

<iframe class="video" src="https://www.youtube-nocookie.com/embed/pN4HqWRybwk" title="Video: Pima Indians and Diabetes" loading="lazy" allowfullscreen></iframe>

</div>

## 1) Loading Libraries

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

## 2) Data

```python
pima = pd.read_csv("diabetes.csv")
```

```python
pima.head()
```

<div class="cell-output cell-output-display">

|  | Pregnancies | Glucose | BloodPressure | SkinThickness | Insulin | BMI | DiabetesPedigreeFunction | Age | Outcome |
|----|----|----|----|----|----|----|----|----|----|
| 0 | 6 | 148 | 72 | 35 | 0 | 33.6 | 0.627 | 50 | 1 |
| 1 | 1 | 85 | 66 | 29 | 0 | 26.6 | 0.351 | 31 | 0 |
| 2 | 8 | 183 | 64 | 0 | 0 | 23.3 | 0.672 | 32 | 1 |
| 3 | 1 | 89 | 66 | 23 | 94 | 28.1 | 0.167 | 21 | 0 |
| 4 | 0 | 137 | 40 | 35 | 168 | 43.1 | 2.288 | 33 | 1 |

</div>

### Additional details about the attributes

- Pregnancies: Number of times pregnant
- Glucose: Plasma glucose concentration a 2 hours in an oral glucose tolerance test
- BloodPressure: Diastolic blood pressure (mm Hg)
- SkinThickness: Triceps skin fold thickness (mm)
- Insulin: 2-Hour serum insulin (mu U/ml)
- BMI: Body mass index (weight in kg/(height in m)^2)
- DiabetesPedigreeFunction: Diabetes pedigree function
- Age: Age (years)
- Outcome: Class variable (0 or 1)

```python
pima.shape
```

<div class="cell-output cell-output-display">

```text
(768, 9)
```

</div>

```python
pima.describe()
```

<div class="cell-output cell-output-display">

|  | Pregnancies | Glucose | BloodPressure | SkinThickness | Insulin | BMI | DiabetesPedigreeFunction | Age | Outcome |
|----|----|----|----|----|----|----|----|----|----|
| count | 768.000000 | 768.000000 | 768.000000 | 768.000000 | 768.000000 | 768.000000 | 768.000000 | 768.000000 | 768.000000 |
| mean | 3.845052 | 120.894531 | 69.105469 | 20.536458 | 79.799479 | 31.992578 | 0.471876 | 33.240885 | 0.348958 |
| std | 3.369578 | 31.972618 | 19.355807 | 15.952218 | 115.244002 | 7.884160 | 0.331329 | 11.760232 | 0.476951 |
| min | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.078000 | 21.000000 | 0.000000 |
| 25% | 1.000000 | 99.000000 | 62.000000 | 0.000000 | 0.000000 | 27.300000 | 0.243750 | 24.000000 | 0.000000 |
| 50% | 3.000000 | 117.000000 | 72.000000 | 23.000000 | 30.500000 | 32.000000 | 0.372500 | 29.000000 | 0.000000 |
| 75% | 6.000000 | 140.250000 | 80.000000 | 32.000000 | 127.250000 | 36.600000 | 0.626250 | 41.000000 | 1.000000 |
| max | 17.000000 | 199.000000 | 122.000000 | 99.000000 | 846.000000 | 67.100000 | 2.420000 | 81.000000 | 1.000000 |

</div>

```python
pima.groupby("Outcome").size()
```

<div class="cell-output cell-output-display">

```text
Outcome
0    500
1    268
dtype: int64
```

</div>

## 3) Data Visualisation

Let's try to visualise this data

```python
pima.hist(figsize=(10,8))
```

<div class="cell-output cell-output-display">

```text
array([[<matplotlib.axes._subplots.AxesSubplot object at 0x129966f98>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12a3b8400>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12a3f3a90>],
       [<matplotlib.axes._subplots.AxesSubplot object at 0x12a43f438>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12a45a358>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12a4c1eb8>],
       [<matplotlib.axes._subplots.AxesSubplot object at 0x12a50f550>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12a54cc50>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12a599d68>]], dtype=object)
```

</div>

<div class="cell-output cell-output-display">

![Nine histograms, one per column of the Pima data; age, insulin and pregnancies pile up at the low end](./data-visualisation-and-machine-learning-pima/1.png)

</div>

```python
pima.plot(kind= 'box' , subplots=True, layout=(3,3), sharex=False, sharey=False, figsize=(10,8))
```

<div class="cell-output cell-output-display">

```text
array([[<matplotlib.axes._subplots.AxesSubplot object at 0x12a713e80>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12ab70828>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12b03db38>],
       [<matplotlib.axes._subplots.AxesSubplot object at 0x12b075c18>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12b0c34a8>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12b235860>],
       [<matplotlib.axes._subplots.AxesSubplot object at 0x12b27df98>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12b28c8d0>,
        <matplotlib.axes._subplots.AxesSubplot object at 0x12b40b438>]], dtype=object)
```

</div>

<div class="cell-output cell-output-display">

![Nine box plots, one per column of the Pima data; insulin has the widest scale, with an axis up to 900](./data-visualisation-and-machine-learning-pima/2.png)

</div>

```python
column_x = pima.columns[0:len(pima.columns) - 1]
```

```python
column_x
```

<div class="cell-output cell-output-display">

```text
Index(['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
       'BMI', 'DiabetesPedigreeFunction', 'Age'],
      dtype='object')
```

</div>

```python
corr = pima[pima.columns].corr()
```

```python
sns.heatmap(corr, annot = True)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x12b51e5f8>
```

</div>

<div class="cell-output cell-output-display">

![Correlation heatmap of the nine columns: glucose has the strongest link to the outcome, 0.47](./data-visualisation-and-machine-learning-pima/3.png)

</div>

## 4) Feature Extraction

```python
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2
```

```python
X = pima.iloc[:,0:8]
Y = pima.iloc[:,8]
select_top_4 = SelectKBest(score_func=chi2, k = 4)
```

```python
fit = select_top_4.fit(X,Y)
features = fit.transform(X)
```

```python
features[0:5]
```

<div class="cell-output cell-output-display">

```text
array([[ 148. ,    0. ,   33.6,   50. ],
       [  85. ,    0. ,   26.6,   31. ],
       [ 183. ,    0. ,   23.3,   32. ],
       [  89. ,   94. ,   28.1,   21. ],
       [ 137. ,  168. ,   43.1,   33. ]])
```

</div>

```python
pima.head()
```

<div class="cell-output cell-output-display">

|  | Pregnancies | Glucose | BloodPressure | SkinThickness | Insulin | BMI | DiabetesPedigreeFunction | Age | Outcome |
|----|----|----|----|----|----|----|----|----|----|
| 0 | 6 | 148 | 72 | 35 | 0 | 33.6 | 0.627 | 50 | 1 |
| 1 | 1 | 85 | 66 | 29 | 0 | 26.6 | 0.351 | 31 | 0 |
| 2 | 8 | 183 | 64 | 0 | 0 | 23.3 | 0.672 | 32 | 1 |
| 3 | 1 | 89 | 66 | 23 | 94 | 28.1 | 0.167 | 21 | 0 |
| 4 | 0 | 137 | 40 | 35 | 168 | 43.1 | 2.288 | 33 | 1 |

</div>

So, the top performing features are Glucose, Insulin, BMI, Age

```python
X_features = pd.DataFrame(data = features, columns = ["Glucose","Insulin","BMI","Age"])
```

```python
X_features.head()
```

<div class="cell-output cell-output-display">

|     | Glucose | Insulin | BMI  | Age  |
|-----|---------|---------|------|------|
| 0   | 148.0   | 0.0     | 33.6 | 50.0 |
| 1   | 85.0    | 0.0     | 26.6 | 31.0 |
| 2   | 183.0   | 0.0     | 23.3 | 32.0 |
| 3   | 89.0    | 94.0    | 28.1 | 21.0 |
| 4   | 137.0   | 168.0   | 43.1 | 33.0 |

</div>

```python
Y = pima.iloc[:,8]
```

```python
Y.head()
```

<div class="cell-output cell-output-display">

```text
0    1
1    0
2    1
3    0
4    1
Name: Outcome, dtype: int64
```

</div>

## 5) Standardization

It changes the attribute values to Guassian distribution with mean as 0 and standard deviation as 1. It is useful when the algorithm expects the input features to be in Guassian distribution.

```python
from sklearn.preprocessing import StandardScaler
rescaledX = StandardScaler().fit_transform(X_features)
```

```python
X = pd.DataFrame(data = rescaledX, columns= X_features.columns)
```

```python
X.head()
```

<div class="cell-output cell-output-display">

|     | Glucose   | Insulin   | BMI       | Age       |
|-----|-----------|-----------|-----------|-----------|
| 0   | 0.848324  | -0.692891 | 0.204013  | 1.425995  |
| 1   | -1.123396 | -0.692891 | -0.684422 | -0.190672 |
| 2   | 1.943724  | -0.692891 | -1.103255 | -0.105584 |
| 3   | -0.998208 | 0.123302  | -0.494043 | -1.041549 |
| 4   | 0.504055  | 0.765836  | 1.409746  | -0.020496 |

</div>

## 6) Binary Classification

```python
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y, random_state = 22, test_size = 0.2)
```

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
LR 0.776890534109
NB 0.760497091486
KNN 0.745928080381
DT 0.703648863035
SVM 0.776890534109
```

</div>

## 7) Visualising Results

```python
ax = sns.boxplot(data=results)
ax.set_xticklabels(names)
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.text.Text at 0x12d24abe0>,
 <matplotlib.text.Text at 0x12b7d1390>,
 <matplotlib.text.Text at 0x12d416588>,
 <matplotlib.text.Text at 0x12d4190b8>,
 <matplotlib.text.Text at 0x12d419ba8>]
```

</div>

<div class="cell-output cell-output-display">

![Box plots of the cross validation scores of LR, NB, KNN, DT and SVM; the decision tree is lowest, SVM has the best median](./data-visualisation-and-machine-learning-pima/4.png)

</div>

## 8) Final Prediction using Test Data

Logistic Regression and SVM provides maximum results.

```python
lr = LogisticRegression()
lr.fit(X_train,Y_train)
predictions = lr.predict(X_test)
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
0.714285714286
```

</div>

```python
svm = SVC()
svm.fit(X_train,Y_train)
predictions = svm.predict(X_test)
```

```python
print(accuracy_score(Y_test,predictions))
```

<div class="cell-output cell-output-stdout">

```text
0.733766233766
```

</div>

```python
print(classification_report(Y_test,predictions))
```

<div class="cell-output cell-output-stdout">

```text
             precision    recall  f1-score   support

          0       0.74      0.92      0.82       100
          1       0.72      0.39      0.51        54

avg / total       0.73      0.73      0.71       154
```

</div>

```python
conf = confusion_matrix(Y_test,predictions)
```

```python
label = ["0","1"]
sns.heatmap(conf, annot=True, xticklabels=label, yticklabels=label)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.axes._subplots.AxesSubplot at 0x12d4349e8>
```

</div>

<div class="cell-output cell-output-display">

![Confusion matrix of the SVM on 154 test rows: 92 and 21 correct, 33 cases of diabetes missed, 8 false alarms](./data-visualisation-and-machine-learning-pima/5.png)

</div>
