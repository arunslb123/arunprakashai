---
title: "Text Preprocessing and Machine Learning Modeling on Text Message data"
description: "Spam or ham? 5,572 text messages become word counts for four scikit-learn models. Naive Bayes does best with 98.8% accuracy, and the 13 messages it gets wrong are listed at the end."
date: 2017-04-11T15:16:00Z
topic: ml
cover:
  idea: "Count the words to catch the spam"
  motif: bag
tags: ["Computer Science","Data Science","Data Visualization","Machine Learning","Projects","Python","scikit-learn","spam detection","Naive Bayes","word cloud"]
note: "In current scikit-learn, get_feature_names is get_feature_names_out, and cv_results_ replaces grid_scores_. The data file spam.csv was not included with the post."
---

## 1. Import libraries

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

## 2. Import data

```python
data = pd.read_csv("spam.csv",encoding='latin-1')
```

```python
data.head()
```

<div class="cell-output cell-output-display">

|  | v1 | v2 | Unnamed: 2 | Unnamed: 3 | Unnamed: 4 |
|----|----|----|----|----|----|
| 0 | ham | Go until jurong point, crazy.. Available only ... | NaN | NaN | NaN |
| 1 | ham | Ok lar... Joking wif u oni... | NaN | NaN | NaN |
| 2 | spam | Free entry in 2 a wkly comp to win FA Cup fina... | NaN | NaN | NaN |
| 3 | ham | U dun say so early hor... U c already then say... | NaN | NaN | NaN |
| 4 | ham | Nah I don't think he goes to usf, he lives aro... | NaN | NaN | NaN |

</div>

Let's drop the unwanted columns, and rename the column name appropriately.

```python
#Drop column and name change
data = data.drop(["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], axis=1)
data = data.rename(columns={"v1":"label", "v2":"text"})
```

```python
data.tail()
```

<div class="cell-output cell-output-display">

|      | label | text                                               |
|------|-------|----------------------------------------------------|
| 5567 | spam  | This is the 2nd time we have tried 2 contact u...  |
| 5568 | ham   | Will Ì\_ b going to esplanade fr home?             |
| 5569 | ham   | Pity, \* was in mood for that. So...any other s... |
| 5570 | ham   | The guy did some bitching but I acted like i'd...  |
| 5571 | ham   | Rofl. Its true to its name                         |

</div>

```python
#Count observations in each label
data.label.value_counts()
```

<div class="cell-output cell-output-display">

```text
ham     4825
spam     747
Name: label, dtype: int64
```

</div>

```python
# convert label to a numerical variable
data['label_num'] = data.label.map({'ham':0, 'spam':1})
```

```python
data.head()
```

<div class="cell-output cell-output-display">

|     | label | text                                              | label_num |
|-----|-------|---------------------------------------------------|-----------|
| 0   | ham   | Go until jurong point, crazy.. Available only ... | 0         |
| 1   | ham   | Ok lar... Joking wif u oni...                     | 0         |
| 2   | spam  | Free entry in 2 a wkly comp to win FA Cup fina... | 1         |
| 3   | ham   | U dun say so early hor... U c already then say... | 0         |
| 4   | ham   | Nah I don't think he goes to usf, he lives aro... | 0         |

</div>

## 3. Train Test Split

Before performing text transformation, let us do train test split. Infact, we can perform k-Fold cross validation. However, due to simplicity, I am doing train test split.

```python
from sklearn.model_selection import train_test_split
```

```python
X_train,X_test,y_train,y_test = train_test_split(data["text"],data["label"], test_size = 0.2, random_state = 10)
```

```python
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
```

<div class="cell-output cell-output-stdout">

```text
(4457,)
(1115,)
(4457,)
(1115,)
```

</div>

## 4.Text Transformation

Various text transformation techniques such as stop word removal, lowering the texts, tfidf transformations, prunning, stemming can be performed using sklearn.feature_extraction libraries. Then, the data can be convereted into bag-of-words.

For this problem, Let us see how our model performs without removing stop words.

```python
from sklearn.feature_extraction.text import CountVectorizer
```

```python
vect = CountVectorizer()
```

Note : We can also perform tfidf transformation.

```python
vect.fit(X_train)
```

<div class="cell-output cell-output-display">

```text
CountVectorizer(analyzer='word', binary=False, decode_error='strict',
        dtype=<class 'numpy.int64'>, encoding='utf-8', input='content',
        lowercase=True, max_df=1.0, max_features=None, min_df=1,
        ngram_range=(1, 1), preprocessor=None, stop_words=None,
        strip_accents=None, token_pattern='(?u)\\b\\w\\w+\\b',
        tokenizer=None, vocabulary=None)
```

</div>

vect.fit function learns the vocabulary. We can get all the feature names from vect.get_feature_names( ).

Let us print first and last twenty features

```python
print(vect.get_feature_names()[0:20])
print(vect.get_feature_names()[-20:])
```

<div class="cell-output cell-output-stdout">

```text
['00', '000', '000pes', '008704050406', '0089', '0121', '01223585236', '01223585334', '0125698789', '02', '0207', '02072069400', '02073162414', '02085076972', '021', '03', '04', '0430', '05', '050703']
['zyada', 'åð', 'åòharry', 'åòit', 'åômorrow', 'åôrents', 'ì_', 'ì¼1', 'ìä', 'ìï', 'ó_', 'û_', 'û_thanks', 'ûªm', 'ûªt', 'ûªve', 'ûï', 'ûïharry', 'ûò', 'ûówell']
```

</div>

```python
X_train_df = vect.transform(X_train)
```

Now, let's transform Test data.

```python
X_test_df = vect.transform(X_test)
```

```python
type(X_test_df)
```

<div class="cell-output cell-output-display">

```text
scipy.sparse.csr.csr_matrix
```

</div>

## 5. Visualisations

```python
ham_words = ''
spam_words = ''
spam = data[data.label_num == 1]
ham = data[data.label_num ==0]
```

```python
import nltk
from nltk.corpus import stopwords
```

```python
for val in spam.text:
    text = val.lower()
    tokens = nltk.word_tokenize(text)
    #tokens = [word for word in tokens if word not in stopwords.words('english')]
    for words in tokens:
        spam_words = spam_words + words + ' '
        
for val in ham.text:
    text = val.lower()
    tokens = nltk.word_tokenize(text)
    for words in tokens:
        ham_words = ham_words + words + ' '
```

```python
from wordcloud import WordCloud
```

```python
# Generate a word cloud image
spam_wordcloud = WordCloud(width=600, height=400).generate(spam_words)
ham_wordcloud = WordCloud(width=600, height=400).generate(ham_words)
```

```python
#Spam Word cloud
plt.figure( figsize=(10,8), facecolor='k')
plt.imshow(spam_wordcloud)
plt.axis("off")
plt.tight_layout(pad=0)
plt.show()
```

<div class="cell-output cell-output-display">

![Word cloud of the spam messages. The largest words are call, free, now, text, txt, ur, mobile, claim and stop.](./text-preprocessing-and-machine-learning/1.png)

</div>

```python
#Ham word cloud
plt.figure( figsize=(10,8), facecolor='k')
plt.imshow(ham_wordcloud)
plt.axis("off")
plt.tight_layout(pad=0)
plt.show()
```

<div class="cell-output cell-output-display">

![Word cloud of the ham messages. The largest words are n't, will, now, gt, ok, go, lt, ll, know and got; gt and lt are left over from HTML codes in the messages.](./text-preprocessing-and-machine-learning/2.png)

</div>

## 6. Machine Learning models:

### 6.1 Multinomial Naive Bayes

Generally, Naive Bayes works well on text data. Multinomail Naive bayes is best suited for classification with discrete features.

```python
prediction = dict()
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB()
model.fit(X_train_df,y_train)
```

<div class="cell-output cell-output-display">

```text
MultinomialNB(alpha=1.0, class_prior=None, fit_prior=True)
```

</div>

```python
prediction["Multinomial"] = model.predict(X_test_df)
```

```python
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
```

```python
accuracy_score(y_test,prediction["Multinomial"])
```

<div class="cell-output cell-output-display">

```text
0.98834080717488793
```

</div>

### 6.2 Logistic Regression

```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train_df,y_train)
```

<div class="cell-output cell-output-display">

```text
LogisticRegression(C=1.0, class_weight=None, dual=False, fit_intercept=True,
          intercept_scaling=1, max_iter=100, multi_class='ovr', n_jobs=1,
          penalty='l2', random_state=None, solver='liblinear', tol=0.0001,
          verbose=0, warm_start=False)
```

</div>

```python
prediction["Logistic"] = model.predict(X_test_df)
```

```python
accuracy_score(y_test,prediction["Logistic"])
```

<div class="cell-output cell-output-display">

```text
0.98026905829596411
```

</div>

### 6.3 *k*-NN classifier

```python
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_df,y_train)
```

<div class="cell-output cell-output-display">

```text
KNeighborsClassifier(algorithm='auto', leaf_size=30, metric='minkowski',
           metric_params=None, n_jobs=1, n_neighbors=5, p=2,
           weights='uniform')
```

</div>

```python
prediction["knn"] = model.predict(X_test_df)
```

```python
accuracy_score(y_test,prediction["knn"])
```

<div class="cell-output cell-output-display">

```text
0.91210762331838569
```

</div>

### 6.4 Ensemble classifier

```python
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
model.fit(X_train_df,y_train)
```

<div class="cell-output cell-output-display">

```text
RandomForestClassifier(bootstrap=True, class_weight=None, criterion='gini',
            max_depth=None, max_features='auto', max_leaf_nodes=None,
            min_impurity_split=1e-07, min_samples_leaf=1,
            min_samples_split=2, min_weight_fraction_leaf=0.0,
            n_estimators=10, n_jobs=1, oob_score=False, random_state=None,
            verbose=0, warm_start=False)
```

</div>

```python
prediction["random_forest"] = model.predict(X_test_df)
```

```python
accuracy_score(y_test,prediction["random_forest"])
```

<div class="cell-output cell-output-display">

```text
0.9641255605381166
```

</div>

## 7. Parameter Tuning using GridSearchCV

Based, on the above four ML models, Naive Bayes has given the best accuracy. However, Let's try to tune the parameters of $$k$$-NN using GridSearchCV

```python
from sklearn.model_selection import GridSearchCV
```

```python
k_range = np.arange(1,30)
```

```python
k_range
```

<div class="cell-output cell-output-display">

```text
array([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
       18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29])
```

</div>

```python
param_grid = dict(n_neighbors=k_range)
print(param_grid)
```

<div class="cell-output cell-output-stdout">

```text
{'n_neighbors': array([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
       18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29])}
```

</div>

```python
model = KNeighborsClassifier()
grid = GridSearchCV(model,param_grid)
grid.fit(X_train_df,y_train)
```

<div class="cell-output cell-output-display">

```text
GridSearchCV(cv=None, error_score='raise',
       estimator=KNeighborsClassifier(algorithm='auto', leaf_size=30, metric='minkowski',
           metric_params=None, n_jobs=1, n_neighbors=5, p=2,
           weights='uniform'),
       fit_params={}, iid=True, n_jobs=1,
       param_grid={'n_neighbors': array([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
       18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29])},
       pre_dispatch='2*n_jobs', refit=True, return_train_score=True,
       scoring=None, verbose=0)
```

</div>

```python
grid.best_estimator_
```

<div class="cell-output cell-output-display">

```text
KNeighborsClassifier(algorithm='auto', leaf_size=30, metric='minkowski',
           metric_params=None, n_jobs=1, n_neighbors=1, p=2,
           weights='uniform')
```

</div>

```python
grid.best_params_
```

<div class="cell-output cell-output-display">

```text
{'n_neighbors': 1}
```

</div>

```python
grid.best_score_
```

<div class="cell-output cell-output-display">

```text
0.94615212026026474
```

</div>

```python
grid.grid_scores_
```

<div class="cell-output cell-output-stderr">

```text
~/anaconda/lib/python3.5/site-packages/sklearn/model_selection/_search.py:667: DeprecationWarning: The grid_scores_ attribute was deprecated in version 0.18 in favor of the more elaborate cv_results_ attribute. The grid_scores_ attribute will not be available from 0.20
  DeprecationWarning)
```

</div>

<div class="cell-output cell-output-display">

```text
[mean: 0.94615, std: 0.00449, params: {'n_neighbors': 1},
 mean: 0.92259, std: 0.00288, params: {'n_neighbors': 2},
 mean: 0.92349, std: 0.00226, params: {'n_neighbors': 3},
 mean: 0.90554, std: 0.00117, params: {'n_neighbors': 4},
 mean: 0.90621, std: 0.00065, params: {'n_neighbors': 5},
 mean: 0.89410, std: 0.00060, params: {'n_neighbors': 6},
 mean: 0.89455, std: 0.00062, params: {'n_neighbors': 7},
 mean: 0.88580, std: 0.00141, params: {'n_neighbors': 8},
 mean: 0.88602, std: 0.00142, params: {'n_neighbors': 9},
 mean: 0.88198, std: 0.00262, params: {'n_neighbors': 10},
 mean: 0.88198, std: 0.00262, params: {'n_neighbors': 11},
 mean: 0.87660, std: 0.00210, params: {'n_neighbors': 12},
 mean: 0.87705, std: 0.00230, params: {'n_neighbors': 13},
 mean: 0.87256, std: 0.00223, params: {'n_neighbors': 14},
 mean: 0.87278, std: 0.00253, params: {'n_neighbors': 15},
 mean: 0.87009, std: 0.00051, params: {'n_neighbors': 16},
 mean: 0.87009, std: 0.00051, params: {'n_neighbors': 17},
 mean: 0.86830, std: 0.00028, params: {'n_neighbors': 18},
 mean: 0.86852, std: 0.00030, params: {'n_neighbors': 19},
 mean: 0.86718, std: 0.00110, params: {'n_neighbors': 20},
 mean: 0.86718, std: 0.00110, params: {'n_neighbors': 21},
 mean: 0.86650, std: 0.00059, params: {'n_neighbors': 22},
 mean: 0.86650, std: 0.00059, params: {'n_neighbors': 23},
 mean: 0.86650, std: 0.00059, params: {'n_neighbors': 24},
 mean: 0.86650, std: 0.00059, params: {'n_neighbors': 25},
 mean: 0.86650, std: 0.00059, params: {'n_neighbors': 26},
 mean: 0.86650, std: 0.00059, params: {'n_neighbors': 27},
 mean: 0.86605, std: 0.00004, params: {'n_neighbors': 28},
 mean: 0.86605, std: 0.00004, params: {'n_neighbors': 29}]
```

</div>

## 8. Model Evaluation

```python
print(classification_report(y_test, prediction['Multinomial'], target_names = ["Ham", "Spam"]))
```

<div class="cell-output cell-output-stdout">

```text
             precision    recall  f1-score   support

        Ham       0.99      0.99      0.99       965
       Spam       0.97      0.95      0.96       150

avg / total       0.99      0.99      0.99      1115
```

</div>

```python
conf_mat = confusion_matrix(y_test, prediction['Multinomial'])
conf_mat_normalized = conf_mat.astype('float') / conf_mat.sum(axis=1)[:, np.newaxis]
```

```python
sns.heatmap(conf_mat_normalized)
plt.ylabel('True label')
plt.xlabel('Predicted label')
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x10ce5d5f8>
```

</div>

<div class="cell-output cell-output-display">

![Heatmap of the normalized confusion matrix: both diagonal cells are dark, near 1, and the off-diagonal cells are pale, near 0.](./text-preprocessing-and-machine-learning/3.png)

</div>

## 9. Future works

```python
print(conf_mat)
```

<div class="cell-output cell-output-stdout">

```text
[[960   5]
 [  8 142]]
```

</div>

By seeing the above confusion matrix, it is clear that 5 Ham are mis classified as Spam, and 8 Spam are misclassified as Ham. Let'see what are those misclassified text messages. Looking those messages may help us to come up with more advanced feature engineering.

```python
pd.set_option('display.max_colwidth', -1)
```

I increased the pandas dataframe width to display the misclassified texts in full width.

### 9.1 Misclassified as Spam

```python
X_test[y_test < prediction["Multinomial"] ]
```

<div class="cell-output cell-output-display">

```text
573     Waiting for your call.                                                                                                      
4727    I (Career Tel) have added u as a contact on INDYAROCKS.COM to send FREE SMS. To remove from phonebook - sms NO to  &lt;#&gt;
5475    Dhoni have luck to win some big title.so we will win:)                                                                      
4860    Nokia phone is lovly..                                                                                                      
1259    We have sent JD for Customer Service cum Accounts Executive to ur mail id, For details contact us                           
Name: text, dtype: object
```

</div>

### 9.2 Misclassfied as Ham

```python
X_test[y_test > prediction["Multinomial"] ]
```

<div class="cell-output cell-output-display">

```text
5035    You won't believe it but it's true. It's Incredible Txts! Reply G now to learn truly amazing things that will blow your mind. From O2FWD only 18p/txt       
2574    Your next amazing xxx PICSFREE1 video will be sent to you enjoy! If one vid is not enough for 2day text back the keyword PICSFREE1 to get the next video.   
3130    LookAtMe!: Thanks for your purchase of a video clip from LookAtMe!, you've been charged 35p. Think you can do better? Why not send a video in a MMSto 32323.
68      Did you hear about the new \Divorce Barbie\"? It comes with all of Ken's stuff!"                                                                            
2662    Hello darling how are you today? I would love to have a chat, why dont you tell me what you look like and what you are in to sexy?                          
4211    Missed call alert. These numbers called but left no message. 07008009200                                                                                    
3572    You won't believe it but it's true. It's Incredible Txts! Reply G now to learn truly amazing things that will blow your mind. From O2FWD only 18p/txt       
3979    ringtoneking 84484                                                                                                                                          
Name: text, dtype: object
```

</div>

It seems length of the spam text is much higher than the ham. Maybe we can include length as a feature. Also, instead of unigram, we can try bigram features.
