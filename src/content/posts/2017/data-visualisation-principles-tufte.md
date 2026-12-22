---
title: "Data Visualisation Principles: Tufte-Coursera"
description: "Scatter, line and bar charts in Matplotlib, then a course exercise after Tufte: a bar chart of five programming languages loses its ticks, frame and Y label, and gets one coloured bar and direct labels."
date: 2017-06-25T12:23:00Z
topic: data
cover:
  idea: "Strip away clutter, colour one bar"
  motif: clean
tags: ["Data Science","Data Visualization","Python","Matplotlib","Tufte","bar chart","Coursera"]
note: "Current Matplotlib no longer reads 'off' as False in tick_params: write True and False instead. The example with dates also needs import pandas as pd."
---

```python
%matplotlib inline
```

```python
import matplotlib as mpl
mpl.get_backend()
```

<div class="cell-output cell-output-display">

```text
'module://ipykernel.pylab.backend_inline'
```

</div>

```python
import matplotlib.pyplot as plt
```

```python
plt.plot(3, 2,"x")
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x11823b668>]
```

</div>

<div class="cell-output cell-output-display">

![Plot with a single small x at the point 3, 2.](./data-visualisation-principles-tufte/1.png)

</div>

## Scatter Plots

```python
import numpy as np

x = np.array([1,2,3,4,5,6,7,8])
y = x

plt.figure()
plt.scatter(x, y) # similar to plt.plot(x, y, '.'), but the underlying child objects in the axes are not Line2D
```

<div class="cell-output cell-output-display">

```text
<matplotlib.collections.PathCollection at 0x1184092b0>
```

</div>

<div class="cell-output cell-output-display">

![Scatter plot of eight blue dots on a rising straight line from 1, 1 to 8, 8.](./data-visualisation-principles-tufte/2.png)

</div>

```python
import numpy as np

x = np.array([1,2,3,4,5,6,7,8])
y = x

# create a list of colors for each point to have
# ['green', 'green', 'green', 'green', 'green', 'green', 'green', 'red']
colors = ['green']*(len(x)-1)
colors.append('red')

plt.figure()

# plot the point with size 100 and chosen colors
plt.scatter(x, y, s=100, c=colors)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.collections.PathCollection at 0x1185241d0>
```

</div>

<div class="cell-output cell-output-display">

![Scatter plot of eight larger dots on a rising line: seven green, the last one red.](./data-visualisation-principles-tufte/3.png)

</div>

## Line Plots

```python
import numpy as np

linear_data = np.array([1,2,3,4,5,6,7,8])
exponential_data = linear_data**2

plt.figure()
# plot the linear data and the exponential data
plt.plot(linear_data, '-o', exponential_data, '-o')
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.lines.Line2D at 0x1185aa780>,
 <matplotlib.lines.Line2D at 0x1185aa8d0>]
```

</div>

<div class="cell-output cell-output-display">

![Line plot of two series with dots: the numbers 1 to 8 stay low, their squares curve up to 64.](./data-visualisation-principles-tufte/4.png)

</div>

```python
import numpy as np

linear_data = np.array([1,2,3,4,5,6,7,8])
exponential_data = linear_data**2

plt.figure()
# plot the linear data and the exponential data
plt.plot(linear_data, '-o', exponential_data, '-o')


plt.gca().fill_between(range(len(linear_data)), 
                       linear_data, exponential_data, 
                       facecolor='blue', 
                       alpha=0.25)
```

<div class="cell-output cell-output-display">

```text
<matplotlib.collections.PolyCollection at 0x11867b240>
```

</div>

<div class="cell-output cell-output-display">

![The same two lines, numbers and their squares, with the area between them filled in light blue.](./data-visualisation-principles-tufte/5.png)

</div>

```python
plt.figure()
observation_dates = np.arange('2017-01-01', '2017-01-09', dtype='datetime64[D]')
observation_dates = list(map(pd.to_datetime, observation_dates)) # convert the map to a list to get rid of the error
plt.plot(observation_dates, linear_data, '-o',  observation_dates, exponential_data, '-o')

x = plt.gca().xaxis

# rotate the tick labels for the x axis
for item in x.get_ticklabels():
    item.set_rotation(90)
# adjust the subplot so the text doesn't run off the image
plt.subplots_adjust(bottom=0.25)
```

<div class="cell-output cell-output-display">

![The two lines plotted against dates from 1 to 8 January 2017, with the date labels turned upright.](./data-visualisation-principles-tufte/6.png)

</div>

## Bar plot

```python
linear_data
```

<div class="cell-output cell-output-display">

```text
array([1, 2, 3, 4, 5, 6, 7, 8])
```

</div>

```python
exponential_data
```

<div class="cell-output cell-output-display">

```text
array([ 1,  4,  9, 16, 25, 36, 49, 64])
```

</div>

```python
plt.figure()
xvals = range(len(linear_data))
plt.bar(xvals, linear_data, width = 0.3)
```

<div class="cell-output cell-output-display">

```text
<Container object of 8 artists>
```

</div>

<div class="cell-output cell-output-display">

![Bar chart of eight thin blue bars rising from 1 to 8.](./data-visualisation-principles-tufte/7.png)

</div>

```python
plt.figure()
xvals = range(len(linear_data))
plt.bar(xvals, linear_data, width = 0.3)
new_xvals = []
for val in xvals:
    new_xvals.append(val+0.3)
plt.bar(new_xvals, exponential_data, width = 0.3 ,color='red')
```

<div class="cell-output cell-output-display">

```text
<Container object of 8 artists>
```

</div>

<div class="cell-output cell-output-display">

![Grouped bar chart: blue bars for 1 to 8 beside red bars for their squares, which reach 64.](./data-visualisation-principles-tufte/8.png)

</div>

### Stacked bar chart

```python
# stacked bar charts are also possible
plt.figure()
xvals = range(len(linear_data))
plt.bar(xvals, linear_data, width = 0.3, color='b')
plt.bar(xvals, exponential_data, width = 0.3, bottom=linear_data, color='r')
```

<div class="cell-output cell-output-display">

```text
<Container object of 8 artists>
```

</div>

<div class="cell-output cell-output-display">

![Stacked bar chart: red squares on top of blue numbers, the tallest stack reaching 72.](./data-visualisation-principles-tufte/9.png)

</div>

```python
# stacked bar charts are also possible
plt.figure()
xvals = range(len(linear_data))
plt.barh(xvals, linear_data, height = 0.3, color='b')
plt.barh(xvals, exponential_data, height = 0.3, left=linear_data, color='r')
```

<div class="cell-output cell-output-display">

```text
<Container object of 8 artists>
```

</div>

<div class="cell-output cell-output-display">

![Horizontal stacked bar chart: blue numbers on the left, red squares after them, the longest bar reaching 72.](./data-visualisation-principles-tufte/10.png)

</div>

## Exercise

```python
import matplotlib.pyplot as plt
import numpy as np

plt.figure()

languages =['Python', 'SQL', 'Java', 'C++', 'JavaScript']
pos = np.arange(len(languages))
popularity = [56, 39, 34, 34, 29]

plt.bar(pos, popularity, align='center')
plt.xticks(pos, languages)
plt.ylabel('% Popularity')
plt.title('Top 5 Languages for Math & Data \nby % popularity on Stack Overflow', alpha=0.8)

#TODO: remove all the ticks (both axes), and tick labels on the Y axis

plt.show()
```

<div class="cell-output cell-output-display">

![Bar chart of the top 5 languages for maths and data with frame, ticks and Y axis: Python leads with 56 %.](./data-visualisation-principles-tufte/11.png)

</div>

### remove all the ticks (both axes), and tick labels on the Y axis

```python
# import matplotlib.pyplot as plt
import numpy as np

plt.figure()

languages =['Python', 'SQL', 'Java', 'C++', 'JavaScript']
pos = np.arange(len(languages))
popularity = [56, 39, 34, 34, 29]

plt.bar(pos, popularity, align='center')
plt.xticks(pos, languages)
plt.ylabel('% Popularity')
plt.title('Top 5 Languages for Math & Data \nby % popularity on Stack Overflow', alpha=0.8)

# remove all the ticks (both axes), and tick labels on the Y axis
plt.tick_params(top='off', bottom='off', left='off', right='off', labelleft='off', labelbottom='on')
plt.show()
```

<div class="cell-output cell-output-display">

![The same language bar chart without tick marks and without numbers on the Y axis; the frame is still there.](./data-visualisation-principles-tufte/12.png)

</div>

### remove the frame of the chart

```python
import matplotlib.pyplot as plt
import numpy as np

plt.figure()

languages =['Python', 'SQL', 'Java', 'C++', 'JavaScript']
pos = np.arange(len(languages))
popularity = [56, 39, 34, 34, 29]

plt.bar(pos, popularity, align='center')
plt.xticks(pos, languages)
plt.ylabel('% Popularity')
plt.title('Top 5 Languages for Math & Data \nby % popularity on Stack Overflow', alpha=0.8)

# remove all the ticks (both axes), and tick labels on the Y axis
plt.tick_params(top='off', bottom='off', left='off', right='off', labelleft='off', labelbottom='on')

# remove the frame of the chart
for spine in plt.gca().spines.values():
    spine.set_visible(False)
plt.show()
```

<div class="cell-output cell-output-display">

![The same language bar chart with the frame removed as well.](./data-visualisation-principles-tufte/13.png)

</div>

```python
import matplotlib.pyplot as plt
import numpy as np

plt.figure()

languages =['Python', 'SQL', 'Java', 'C++', 'JavaScript']
pos = np.arange(len(languages))
popularity = [56, 39, 34, 34, 29]

# change the bar colors to be less bright blue
bars = plt.bar(pos, popularity, align='center', linewidth=0, color='lightslategrey')
# make one bar, the python bar, a contrasting color
bars[0].set_color('#1F77B4')

# soften all labels by turning grey
plt.xticks(pos, languages, alpha=0.8)
plt.ylabel('% Popularity', alpha=0.8)
plt.title('Top 5 Languages for Math & Data \nby % popularity on Stack Overflow', alpha=0.8)

# remove all the ticks (both axes), and tick labels on the Y axis
plt.tick_params(top='off', bottom='off', left='off', right='off', labelleft='off', labelbottom='on')

# remove the frame of the chart
for spine in plt.gca().spines.values():
    spine.set_visible(False)
plt.show()
```

<div class="cell-output cell-output-display">

![The same language bar chart with Python in blue and the other four bars in grey.](./data-visualisation-principles-tufte/14.png)

</div>

### direct label each bar with Y axis values

```python
import matplotlib.pyplot as plt
import numpy as np

plt.figure()

languages =['Python', 'SQL', 'Java', 'C++', 'JavaScript']
pos = np.arange(len(languages))
popularity = [56, 39, 34, 34, 29]

# change the bar color to be less bright blue
bars = plt.bar(pos, popularity, align='center', linewidth=0, color='lightslategrey')
# make one bar, the python bar, a contrasting color
bars[0].set_color('#1F77B4')

# soften all labels by turning grey
plt.xticks(pos, languages, alpha=0.8)
# remove the Y label since bars are directly labeled
#plt.ylabel('% Popularity', alpha=0.8)
plt.title('Top 5 Languages for Math & Data \nby % popularity on Stack Overflow', alpha=0.8)

# remove all the ticks (both axes), and tick labels on the Y axis
plt.tick_params(top='off', bottom='off', left='off', right='off', labelleft='off', labelbottom='on')

# remove the frame of the chart
for spine in plt.gca().spines.values():
    spine.set_visible(False)
    
# direct label each bar with Y axis values
for bar in bars:
    plt.gca().text(bar.get_x() + bar.get_width()/2, bar.get_height() - 5, str(int(bar.get_height())) + '%', 
                 ha='center', color='w', fontsize=11)
plt.show()
```

<div class="cell-output cell-output-display">

![Final language bar chart with the value written in each bar: Python 56 %, SQL 39 %, Java 34 %, C++ 34 %, JavaScript 29 %.](./data-visualisation-principles-tufte/15.png)

</div>
