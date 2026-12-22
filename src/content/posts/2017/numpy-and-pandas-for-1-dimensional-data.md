---
title: "Numpy and Pandas for 1 dimensional data"
description: "NumPy arrays and pandas Series side by side: indexing, data types, standardizing and missing values. With figures for 20 countries: in 17, life expectancy and GDP fall on the same side of the mean."
date: 2017-01-17T11:00:00Z
topic: data
cover:
  idea: "A NumPy slice changes the original"
  motif: list
tags: ["Data Science","Python","NumPy","pandas"]
note: "Since pandas 1.0, Series.argmax() returns a position, not a label. Use employment.idxmax() to get Angola."
---

```python
import numpy as np
import pandas as pd
%matplotlib inline
import matplotlib.pyplot as plt
```

## Numpy library

Numpy (Numerical python is very similar to python lists. We can do operations like list indexing,slicing in numpy. However, there are some differences in numpy compared to python lists. In Numpy, all the data should be of same datatype. It has some additional functions like mean(), std(). It can support multi-dimensional array.

```python
# First 20 countries with employment data
countries = np.array([
    'Afghanistan', 'Albania', 'Algeria', 'Angola', 'Argentina',
    'Armenia', 'Australia', 'Austria', 'Azerbaijan', 'Bahamas',
    'Bahrain', 'Bangladesh', 'Barbados', 'Belarus', 'Belgium',
    'Belize', 'Benin', 'Bhutan', 'Bolivia',
    'Bosnia and Herzegovina'
])

# Employment data in 2007 for those 20 countries
employment = np.array([
    55.70000076,  51.40000153,  50.5       ,  75.69999695,
    58.40000153,  40.09999847,  61.5       ,  57.09999847,
    60.90000153,  66.59999847,  60.40000153,  68.09999847,
    66.90000153,  53.40000153,  48.59999847,  56.79999924,
    71.59999847,  58.40000153,  70.40000153,  41.20000076
])
```

```python
print(countries)
```

<div class="cell-output cell-output-stdout">

```text
['Afghanistan' 'Albania' 'Algeria' 'Angola' 'Argentina' 'Armenia'
 'Australia' 'Austria' 'Azerbaijan' 'Bahamas' 'Bahrain' 'Bangladesh'
 'Barbados' 'Belarus' 'Belgium' 'Belize' 'Benin' 'Bhutan' 'Bolivia'
 'Bosnia and Herzegovina']
```

</div>

```python
print(employment)
```

<div class="cell-output cell-output-stdout">

```text
[ 55.70000076  51.40000153  50.5         75.69999695  58.40000153
  40.09999847  61.5         57.09999847  60.90000153  66.59999847
  60.40000153  68.09999847  66.90000153  53.40000153  48.59999847
  56.79999924  71.59999847  58.40000153  70.40000153  41.20000076]
```

</div>

## Accessing elements

```python
countries[1:5]
```

<div class="cell-output cell-output-display">

```text
array(['Albania', 'Algeria', 'Angola', 'Argentina'], 
      dtype='<U22')
```

</div>

```python
countries[10]
```

<div class="cell-output cell-output-display">

```text
'Bahrain'
```

</div>

## Element types

```python
print(type(countries))
```

<div class="cell-output cell-output-stdout">

```text
<class 'numpy.ndarray'>
```

</div>

```python
print(countries.dtype)
```

<div class="cell-output cell-output-stdout">

```text
<U22
```

</div>

```python
print(np.array([1,2,3]).dtype)
```

<div class="cell-output cell-output-stdout">

```text
int64
```

</div>

```python
print(np.array([True,False,True]).dtype)
```

<div class="cell-output cell-output-stdout">

```text
bool
```

</div>

```python
print(np.array(['a','b','c']).dtype)
```

<div class="cell-output cell-output-stdout">

```text
<U1
```

</div>

```python
print(np.array(["hello","hi"]).dtype)
```

<div class="cell-output cell-output-stdout">

```text
<U5
```

</div>

```python
print(np.array(["hell","hi"]).dtype)
```

<div class="cell-output cell-output-stdout">

```text
<U4
```

</div>

## numpy functions.

```python
print(employment.max())
print(employment.min())
print(employment.mean())
print(employment.std())
```

<div class="cell-output cell-output-stdout">

```text
75.69999695
40.09999847
58.6850000385
9.33826911369
```

</div>

## Highest employment rate country:

```python
def max_employment(countries,eemployment):
    max_country = ''
    max_employment = 0
    for i in range(len(countries)):
        if employment[i] > max_employment:
            max_employment = employment[i]
            max_country = countries[i]
    print(max_country,max_employment)

max_employment(countries,employment)
```

<div class="cell-output cell-output-stdout">

```text
Angola 75.69999695
```

</div>

```python
print(employment.max())
max_pos = employment.argmax() #position of maximum value
print(countries[max_pos])
```

<div class="cell-output cell-output-stdout">

```text
75.69999695
Angola
```

</div>

## + operator in numpy vs standard python

In numpy, vector is a list of numbers. If we add two vectors, it follows vector addition.

```python
num1 = np.array([1,2,3])
num2 = np.array([4,5,6])
print(num1+num2)
```

<div class="cell-output cell-output-stdout">

```text
[5 7 9]
```

</div>

```python
num1 = [1,2,3]
num2 = [4,5,6]
print(num1+num2)
```

<div class="cell-output cell-output-stdout">

```text
[1, 2, 3, 4, 5, 6]
```

</div>

## standardizing an numpy array (Normalization)

$$
z = \frac{x - \mu}{\sigma}
$$

where $$\mu$$ is mean, and $$\sigma$$ is standard deviation.

```python
arr = np.array([10,20,30,90,80,50,100,35,80])
print("mean = "+ str(arr.mean()))
print("std deviation = " + str(arr.std()))
arr = (arr - arr.mean())/arr.std()
print(arr)
```

<div class="cell-output cell-output-stdout">

```text
mean = 55.0
std deviation = 31.2694383988
[-1.43910484 -1.11930376 -0.79950269  1.11930376  0.79950269 -0.15990054
  1.43910484 -0.63960215  0.79950269]
```

</div>

## Index array in Numpy

```python
a = [1,2,3,4,5]
b = [True,True,False,False,False]
print(a[b])
```

<div class="cell-output cell-output-error">

```text
---------------------------------------------------------------------------
TypeError                                 Traceback (most recent call last)
<ipython-input-21-5f4123f05ac8> in <module>()
      1 a = [1,2,3,4,5]
      2 b = [True,True,False,False,False]
----> 3 print(a[b])

TypeError: list indices must be integers or slices, not list
```

</div>

```python
a = np.array(a)
b = np.array(b)
print(a[b])
```

<div class="cell-output cell-output-stdout">

```text
[1 2]
```

</div>

## + vs +=

```python
a = np.array([1,2,3])
b = a
a = a+ np.array([4,5,6])
print(b)
```

<div class="cell-output cell-output-stdout">

```text
[1 2 3]
```

</div>

```python
a = np.array([1,2,3])
b = a
a+=np.array([4,5,6])
print(b)
```

<div class="cell-output cell-output-stdout">

```text
[5 7 9]
```

</div>

## in-place vs not in-place

```python
li = [1,2,3,4,5]
sl = li[0:3]
sl[0] = 100
print(li)
```

<div class="cell-output cell-output-stdout">

```text
[1, 2, 3, 4, 5]
```

</div>

```python
li = np.array([1,2,3,4,5,6])
sl = li[0:3]
sl[0] = 100
print(li)
```

<div class="cell-output cell-output-stdout">

```text
[100   2   3   4   5   6]
```

</div>

## Pandas demo

```python
life_expectancy_values = [74.7,  75. ,  83.4,  57.6,  74.6,  75.4,  72.3,  81.5,  80.2,
                          70.3,  72.1,  76.4,  68.1,  75.2,  69.8,  79.4,  70.8,  62.7,
                          67.3,  70.6]

gdp_values = [ 1681.61390973,   2155.48523109,  21495.80508273,    562.98768478,
              13495.1274663 ,   9388.68852258,   1424.19056199,  24765.54890176,
              27036.48733192,   1945.63754911,  21721.61840978,  13373.21993972,
                483.97086804,   9783.98417323,   2253.46411147,  25034.66692293,
               3680.91642923,    366.04496652,   1175.92638695,   1132.21387981]
```

```python
life_expectancy = pd.Series(life_expectancy_values)
gdp = pd.Series(gdp_values)
```

```python
print(life_expectancy)
```

<div class="cell-output cell-output-stdout">

```text
0     74.7
1     75.0
2     83.4
3     57.6
4     74.6
5     75.4
6     72.3
7     81.5
8     80.2
9     70.3
10    72.1
11    76.4
12    68.1
13    75.2
14    69.8
15    79.4
16    70.8
17    62.7
18    67.3
19    70.6
dtype: float64
```

</div>

```python
print(gdp)
```

<div class="cell-output cell-output-stdout">

```text
0      1681.613910
1      2155.485231
2     21495.805083
3       562.987685
4     13495.127466
5      9388.688523
6      1424.190562
7     24765.548902
8     27036.487332
9      1945.637549
10    21721.618410
11    13373.219940
12      483.970868
13     9783.984173
14     2253.464111
15    25034.666923
16     3680.916429
17      366.044967
18     1175.926387
19     1132.213880
dtype: float64
```

</div>

## Accessing Series elements using indexing.

```python
print(gdp[0:5])
```

<div class="cell-output cell-output-stdout">

```text
0     1681.613910
1     2155.485231
2    21495.805083
3      562.987685
4    13495.127466
dtype: float64
```

</div>

## pandas functions

```python
print(gdp.mean())
print(gdp.max())
print(gdp.min())
```

<div class="cell-output cell-output-stdout">

```text
9147.879916483502
27036.4873319
366.04496652
```

</div>

```python
print(life_expectancy.mean())
print(life_expectancy.max())
print(life_expectancy.min())
```

<div class="cell-output cell-output-stdout">

```text
72.86999999999999
83.4
57.6
```

</div>

```python
plt.plot(life_expectancy)
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x1189df940>]
```

</div>

<div class="cell-output cell-output-display">

![Line chart of life expectancy for 20 countries, numbered 0 to 19: most lie between 67 and 84 years, with a deep drop to 57.6 at number 3](./numpy-and-pandas-for-1-dimensional-data/1.png)

</div>

```python
plt.plot(gdp)
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x118b13390>]
```

</div>

<div class="cell-output cell-output-display">

![Line chart of GDP for the same 20 countries: five of them rise above 20,000, while eleven stay below 5,000](./numpy-and-pandas-for-1-dimensional-data/2.png)

</div>

```python
life_mean = life_expectancy.mean()
gdp_mean = gdp.mean()
gdp_above = [gdp>gdp_mean]
life_above = [life_expectancy>life_mean]
gdp_below = [gdp<gdp_mean]
life_below = [life_expectancy<life_mean]
```

```python
relation_above = gdp_above and life_above
relation_below = gdp_below and life_below
```

```python
print(relation_above)
```

<div class="cell-output cell-output-stdout">

```text
[0      True
1      True
2      True
3     False
4      True
5      True
6     False
7      True
8      True
9     False
10    False
11     True
12    False
13     True
14    False
15     True
16    False
17    False
18    False
19    False
dtype: bool]
```

</div>

```python
print(relation_below)
```

<div class="cell-output cell-output-stdout">

```text
[0     False
1     False
2     False
3      True
4     False
5     False
6      True
7     False
8     False
9      True
10     True
11    False
12     True
13    False
14     True
15    False
16     True
17     True
18     True
19     True
dtype: bool]
```

</div>

```python
true_count = 0
false_count =0

for i in range(len(relation_above)):
    if relation_above[i] is False and relation_below[i] is False:
        false_count = false_count + 1
print(false_count)
```

<div class="cell-output cell-output-stdout">

```text
0
```

</div>

```python
print(gdp_above)
```

<div class="cell-output cell-output-stdout">

```text
[0     False
1     False
2      True
3     False
4      True
5      True
6     False
7      True
8      True
9     False
10     True
11     True
12    False
13     True
14    False
15     True
16    False
17    False
18    False
19    False
dtype: bool]
```

</div>

```python
print(life_above)
```

<div class="cell-output cell-output-stdout">

```text
[0      True
1      True
2      True
3     False
4      True
5      True
6     False
7      True
8      True
9     False
10    False
11     True
12    False
13     True
14    False
15     True
16    False
17    False
18    False
19    False
dtype: bool]
```

</div>

```python
true_count = 0
false_count = 0
for i in range(len(life_above[0])):
    if gdp_above[0][i] and life_above[0][i] :
        true_count = true_count +1
    if  not gdp_above[0][i]  and not life_above[0][i]:
         true_count = true_count +1
print(true_count)
print(len(life_above[0])-true_count)
```

<div class="cell-output cell-output-stdout">

```text
17
3
```

</div>

```python
countries = [
    'Afghanistan', 'Albania', 'Algeria', 'Angola', 'Argentina',
    'Armenia', 'Australia', 'Austria', 'Azerbaijan', 'Bahamas',
    'Bahrain', 'Bangladesh', 'Barbados', 'Belarus', 'Belgium',
    'Belize', 'Benin', 'Bhutan', 'Bolivia',
    'Bosnia and Herzegovina'
]

employment_values = [
    55.70000076,  51.40000153,  50.5       ,  75.69999695,
    58.40000153,  40.09999847,  61.5       ,  57.09999847,
    60.90000153,  66.59999847,  60.40000153,  68.09999847,
    66.90000153,  53.40000153,  48.59999847,  56.79999924,
    71.59999847,  58.40000153,  70.40000153,  41.20000076
]
```

```python
employment = pd.Series(employment_values,index=countries)
print(employment)
```

<div class="cell-output cell-output-stdout">

```text
Afghanistan               55.700001
Albania                   51.400002
Algeria                   50.500000
Angola                    75.699997
Argentina                 58.400002
Armenia                   40.099998
Australia                 61.500000
Austria                   57.099998
Azerbaijan                60.900002
Bahamas                   66.599998
Bahrain                   60.400002
Bangladesh                68.099998
Barbados                  66.900002
Belarus                   53.400002
Belgium                   48.599998
Belize                    56.799999
Benin                     71.599998
Bhutan                    58.400002
Bolivia                   70.400002
Bosnia and Herzegovina    41.200001
dtype: float64
```

</div>

## loc vs iloc in pandas series

```python
print(employment.iloc[0])
print(employment.loc["Algeria"])
```

<div class="cell-output cell-output-stdout">

```text
55.70000076
50.5
```

</div>

```python
print(employment.argmax())
print(employment.loc["Angola"])
```

<div class="cell-output cell-output-stdout">

```text
Angola
75.69999695
```

</div>

## addition when indexes are same

```python
s1 = pd.Series([1, 2, 3, 4], index=['a', 'b', 'c', 'd'])
s2 = pd.Series([10, 20, 30, 40], index=['a', 'b', 'c', 'd'])
print(s1+s2)
```

<div class="cell-output cell-output-stdout">

```text
a    11
b    22
c    33
d    44
dtype: int64
```

</div>

## addition when some indexes are not same

```python
s1 = pd.Series([1, 2, 3, 4], index=['a', 'b', 'c', 'd'])
s2 = pd.Series([10, 20, 30, 40], index=['a', 'b', 'c', 'e'])
print(s1+s2)
```

<div class="cell-output cell-output-stdout">

```text
a    11.0
b    22.0
c    33.0
d     NaN
e     NaN
dtype: float64
```

</div>

## addition when all the element indexes are different

```python
s1 = pd.Series([1, 2, 3, 4], index=['a', 'b', 'c', 'd'])
s2 = pd.Series([10, 20, 30, 40], index=['e', 'f', 'g', 'h'])
print(s1+s2)
```

<div class="cell-output cell-output-stdout">

```text
a   NaN
b   NaN
c   NaN
d   NaN
e   NaN
f   NaN
g   NaN
h   NaN
dtype: float64
```

</div>

## dropna, fillna

```python
s1 = pd.Series([1, 2, 3, 4], index=['a', 'b', 'c', 'd'])
s2 = pd.Series([10, 20, 30, 40], index=['a', 'b', 'c', 'e'])
s3 = s1+s2
print(s3)
s3 = s3.dropna()
print(s3)
```

<div class="cell-output cell-output-stdout">

```text
a    11.0
b    22.0
c    33.0
d     NaN
e     NaN
dtype: float64
a    11.0
b    22.0
c    33.0
dtype: float64
```

</div>

```python
s1 = pd.Series([1, 2, 3, 4], index=['a', 'b', 'c', 'd'])
s2 = pd.Series([10, 20, 30, 40], index=['a', 'b', 'c', 'e'])
s3 = s1+s2
s3 = s3.fillna(0)
print(s3)
```

<div class="cell-output cell-output-stdout">

```text
a    11.0
b    22.0
c    33.0
d     0.0
e     0.0
dtype: float64
```

</div>

## apply function

```python
s = pd.Series([1, 2, 3, 4, 5])
def add_one(x):
    return x + 1
print (s.apply(add_one))
```

<div class="cell-output cell-output-stdout">

```text
0    2
1    3
2    4
3    5
4    6
dtype: int64
```

</div>
