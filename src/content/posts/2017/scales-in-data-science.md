---
title: "Scales in Data Science"
description: "Ratio, interval, ordinal and nominal scales, each with an example. Then the same idea in pandas: T-shirt sizes as plain and as ordered categories, and numbers cut into small, medium and large."
date: 2017-01-25T12:13:00Z
topic: data
cover:
  idea: "Only a ratio scale has a true zero"
  motif: ruler
tags: ["Data Science","Python","pandas","categorical data","measurement scales"]
note: "In current pandas, astype takes no categories or ordered: pass pd.CategoricalDtype([...], ordered=True). Comparing two Series with different index labels now raises an error."
---

## Scales in Data Science

- Ratio Scale
  - Units are equally spaced
  - Mathematical operations such as +,-,\*,/ are all valid
  - Example : Height and Weight
- Interval Scale
  - Units are equally spaced, but there is no true zero value
  - For example, in temperature values, zero doesn't indicate that there is an absence of temperature.
- Ordinal Scale
  - The order of the scale is important. It's not evenly spaced scale.
  - Example : Grades such as A, A-, A+.
- Nominal Scale(Categorical)
  - It's very common in data science. These are the categories of data.
  - The order of the data is not important.
  - For example : Sports team

```python
import pandas as pd
import numpy as np
```

```python
student = ["alex","bob","cynthia","daniel","evans"]
tshirt = ["L","XL","S","M","L"]
```

```python
df = pd.DataFrame(data = tshirt, index=student)
```

```python
df = df.rename(columns={0:"tshirt"})
```

```python
df
```

<div class="cell-output cell-output-display">

|         | tshirt |
|---------|--------|
| alex    | L      |
| bob     | XL     |
| cynthia | S      |
| daniel  | M      |
| evans   | L      |

</div>

## Nominal Scale (Setting type as category)

```python
df["tshirt"].astype("category")
```

<div class="cell-output cell-output-display">

```text
alex        L
bob        XL
cynthia     S
daniel      M
evans       L
Name: tshirt, dtype: category
Categories (4, object): [L, M, S, XL]
```

</div>

## Ordinal scale (ordered = True)

```python
df = df["tshirt"].astype("category", categories = ["S","M","L","XL"],ordered = True)
```

```python
df
```

<div class="cell-output cell-output-display">

```text
alex        L
bob        XL
cynthia     S
daniel      M
evans       L
Name: tshirt, dtype: category
Categories (4, object): [S < M < L < XL]
```

</div>

```python
df.loc[["alex"]] < df.loc[["daniel"]]
```

<div class="cell-output cell-output-display">

```text
alex    False
Name: tshirt, dtype: bool
```

</div>

```python
df.loc["alex"]
```

<div class="cell-output cell-output-display">

```text
'L'
```

</div>

```python
df.loc["daniel"]
```

<div class="cell-output cell-output-display">

```text
'M'
```

</div>

```python
df >="S"
```

<div class="cell-output cell-output-display">

```text
alex       True
bob        True
cynthia    True
daniel     True
evans      True
Name: tshirt, dtype: bool
```

</div>

## cut function

```python
s = pd.Series([9,8,10,1,2,3,6,7,4,5])


pd.cut(s, 3)
```

<div class="cell-output cell-output-display">

```text
0       (7, 10]
1       (7, 10]
2       (7, 10]
3    (0.991, 4]
4    (0.991, 4]
5    (0.991, 4]
6        (4, 7]
7        (4, 7]
8    (0.991, 4]
9        (4, 7]
dtype: category
Categories (3, object): [(0.991, 4] < (4, 7] < (7, 10]]
```

</div>

```python
s
```

<div class="cell-output cell-output-display">

```text
0     9
1     8
2    10
3     1
4     2
5     3
6     6
7     7
8     4
9     5
dtype: int64
```

</div>

```python
# You can also add labels for the sizes [Small < Medium < Large].
pd.cut(s, 3, labels=['Small', 'Medium', 'Large'])
```

<div class="cell-output cell-output-display">

```text
0     Large
1     Large
2     Large
3     Small
4     Small
5     Small
6    Medium
7    Medium
8     Small
9    Medium
dtype: category
Categories (3, object): [Small < Medium < Large]
```

</div>
