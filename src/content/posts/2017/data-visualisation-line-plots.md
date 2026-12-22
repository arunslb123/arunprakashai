---
title: "Data Visualisation - Line Plots"
description: "The US unemployment rate for the twelve months of 1948 as a Matplotlib line chart: text dates turned into real dates, month labels turned upright, then axis labels and a title."
date: 2017-01-29T11:42:00Z
topic: data
cover:
  idea: "A line shows when the rate changed"
  motif: trend
tags: ["Data Science", "Data Visualization", "Python", "Matplotlib", "pandas", "unemployment rate", "line chart"]
note: "UNRATE.csv was not included with the post. FRED offers the same series under the name UNRATE, now with the columns observation_date and UNRATE."
---

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
%config InlineBackend.figure_format = 'retina'
```

## Loading the date

```python
unrate = pd.read_csv("UNRATE.csv")
```

```python
unrate.head()
```

<div class="cell-output cell-output-display">

|     | DATE       | VALUE |
|-----|------------|-------|
| 0   | 1948-01-01 | 3.4   |
| 1   | 1948-02-01 | 3.8   |
| 2   | 1948-03-01 | 4.0   |
| 3   | 1948-04-01 | 3.9   |
| 4   | 1948-05-01 | 3.5   |

</div>

```python
unrate.shape
```

<div class="cell-output cell-output-display">

```text
(824, 2)
```

</div>

## Convert data string to datetime object

```python
unrate["DATE"].dtype
```

<div class="cell-output cell-output-display">

```text
dtype('O')
```

</div>

```python
unrate["DATE"] = pd.to_datetime(unrate["DATE"])
```

```python
unrate["DATE"].dtype
```

<div class="cell-output cell-output-display">

```text
dtype('<M8[ns]')
```

</div>

## Plotting

```python
x_values = unrate["DATE"].iloc[0:12]
```

```python
y_values = unrate["VALUE"].iloc[0:12]
```

```python
plt.plot(x_values,y_values)
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x11c1a49b0>]
```

</div>

<div class="cell-output cell-output-display">

![Line chart of monthly unemployment in 1948, from 3.4 to 4.0, with month labels that overlap and cannot be read](./data-visualisation-line-plots/1.png)

</div>

## Fixing X-Axis Ticks

```python
plt.plot(x_values,y_values)
plt.xticks(rotation = 90)
```

<div class="cell-output cell-output-display">

```text
(array([ 711127.,  711158.,  711187.,  711218.,  711248.,  711279.,
         711309.,  711340.,  711371.,  711401.,  711432.,  711462.]),
 <a list of 12 Text xticklabel objects>)
```

</div>

<div class="cell-output cell-output-display">

![The same 1948 unemployment line with upright month labels, from January to December, now readable](./data-visualisation-line-plots/2.png)

</div>

## Adding axis label and title

```python
plt.plot(x_values,y_values)
plt.xticks(rotation = 90)
plt.xlabel("Month")
plt.ylabel("Unemployment Rate")
plt.title("Monthly Unemployment Trends, 1948")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x11ce78320>
```

</div>

<div class="cell-output cell-output-display">

![Finished line chart titled Monthly Unemployment Trends, 1948, with labelled axes; peaks of 4.0 in March and December](./data-visualisation-line-plots/3.png)

</div>
