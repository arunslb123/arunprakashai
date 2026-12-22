---
title: "Data Visualisation - Subplots"
description: "Monthly US unemployment from 1948 to 1952 in Matplotlib: first one small chart per year under each other, then all five years as coloured lines on the same axes with a legend."
date: 2017-01-29T15:28:00Z
topic: data
cover:
  idea: "One figure can hold many charts"
  motif: grid
tags: ["Data Science", "Data Visualization", "Python", "Matplotlib", "pandas", "unemployment rate", "subplots"]
note: "unrate.csv was not included with the post. FRED offers the same series under the name UNRATE, now with the columns observation_date and UNRATE."
---

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
%config InlineBackend.figure_format = 'retina'
#plt.rcParams['figure.figsize'] = (8,6)
```

## Simple Line plot

```python
unrate = pd.read_csv('unrate.csv')
unrate['DATE'] = pd.to_datetime(unrate['DATE'])


plt.plot(unrate["DATE"][0:12], unrate["VALUE"][0:12])
plt.xticks(rotation = 90)
plt.xlabel("Month")
plt.ylabel("Unemployment Rate")
plt.title("Monthly Unemployment Trends,1948")
plt.show()
```

<div class="cell-output cell-output-display">

![Line chart of the 1948 unemployment rate by month, lowest in January at 3.4 and highest in March and December at 4.0](./data-visualisation-subplots/1.png)

</div>

## Subplot

```python
import matplotlib.pyplot as plt
fig = plt.figure(figsize = (10,8))
ax1 = fig.add_subplot(3,3,1)
ax2 = fig.add_subplot(3,3,2)
ax3 = fig.add_subplot(3,3,3)
ax4 = fig.add_subplot(3,3,4)
ax5 = fig.add_subplot(3,3,5)
```

<div class="cell-output cell-output-display">

![Five empty charts in a three-column grid: three in the first row and two in the second](./data-visualisation-subplots/2.png)

</div>

## Sample multiple plot

```python
fig = plt.figure(figsize=(12, 6))

ax1 = fig.add_subplot(2,1,1)
ax2 = fig.add_subplot(2,1,2)

ax1.plot(unrate["DATE"].iloc[0:12],unrate["VALUE"].iloc[0:12])
ax2.plot(unrate["DATE"].iloc[12:24],unrate["VALUE"].iloc[12:24])
plt.show()
```

<div class="cell-output cell-output-display">

![Two line charts, one above the other: unemployment in 1948 stays between 3.4 and 4.0, in 1949 it climbs to 7.9 in October](./data-visualisation-subplots/3.png)

</div>

## Comparing across more years

```python
fig = plt.figure(figsize = ( 12,12))

ax1 = fig.add_subplot(5,1,1)
ax2 = fig.add_subplot(5,1,2)
ax3 = fig.add_subplot(5,1,3)
ax4 = fig.add_subplot(5,1,4)
ax5 = fig.add_subplot(5,1,5)

ax1.plot(unrate["DATE"][0:12], unrate["VALUE"][0:12])
ax2.plot(unrate["DATE"][12:24], unrate["VALUE"][12:24])
ax3.plot(unrate["DATE"][24:36], unrate["VALUE"][24:36])
ax4.plot(unrate["DATE"][36:48], unrate["VALUE"][36:48])
ax5.plot(unrate["DATE"][48:60], unrate["VALUE"][48:60])
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x11ce39ba8>]
```

</div>

<div class="cell-output cell-output-display">

![Five line charts under each other, one per year from 1948 to 1952, each with its own unemployment scale](./data-visualisation-subplots/4.png)

</div>

## Overlaying Line Charts

```python
# Fixing date values 

unrate['MONTH'] = unrate['DATE'].dt.month



fig = plt.figure(figsize=(10,6))
plt.plot(unrate["MONTH"][0:12], unrate["VALUE"][0:12], c = "red")
plt.plot(unrate["MONTH"][12:24], unrate["VALUE"][12:24], c = "blue")
plt.plot(unrate["MONTH"][24:36], unrate["VALUE"][24:36], c = "green")
plt.plot(unrate["MONTH"][36:48], unrate["VALUE"][36:48], c = "orange")
plt.plot(unrate["MONTH"][48:60], unrate["VALUE"][48:60], c = "black")
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x11dd09978>]
```

</div>

<div class="cell-output cell-output-display">

![Five coloured lines on the same axes, one per year, unemployment by month number, without a legend](./data-visualisation-subplots/5.png)

</div>

## Adding a Legend

```python
fig = plt.figure(figsize=(10,6))
plt.plot(unrate["MONTH"][0:12], unrate["VALUE"][0:12], c = "red", label = "1948")
plt.plot(unrate["MONTH"][12:24], unrate["VALUE"][12:24], c = "blue", label = "1949")
plt.plot(unrate["MONTH"][24:36], unrate["VALUE"][24:36], c = "green", label = "1950")
plt.plot(unrate["MONTH"][36:48], unrate["VALUE"][36:48], c = "orange", label = "1951")
plt.plot(unrate["MONTH"][48:60], unrate["VALUE"][48:60], c = "black", label = "1952")

plt.legend(loc = "upper left")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.legend.Legend at 0x11e133cf8>
```

</div>

<div class="cell-output cell-output-display">

![The same five lines with a legend: 1949 climbs to 7.9 in October, 1950 falls from 6.5 to about 4.3](./data-visualisation-subplots/6.png)

</div>

## Another nice way :

```python
fig = plt.figure(figsize=(10,6))
colors = ['red', 'blue', 'green', 'orange', 'black']
for i in range(5):
    start_index = i*12
    end_index = (i+1)*12
    subset = unrate[start_index:end_index]
    label = str(1948 + i)
    plt.plot(subset['MONTH'], subset['VALUE'], c=colors[i], label=label)
plt.legend(loc='upper left')
plt.title("Monthly Unemployment Trends, 1948-1952")
plt.xlabel("Month, Integer")
plt.ylabel("Unemployment Rate, Percent")

plt.show()
```

<div class="cell-output cell-output-display">

![Five unemployment lines for 1948 to 1952 with title, axis labels and legend; 1949 is highest from May on, 1952 ends lowest](./data-visualisation-subplots/7.png)

</div>
