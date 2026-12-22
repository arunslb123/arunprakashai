---
title: "Bokeh demo in python"
description: "One Bokeh scatter plot of the iris flowers, petal length against petal width with a colour for each species. Setosa sits apart from the other two."
date: 2016-12-21T12:58:00Z
topic: data
cover:
  idea: "Setosa petals sit in their own corner"
  motif: scatter
tags: ["Data Science", "Bokeh", "iris", "scatter plot"]
note: "Since Bokeh 3.4, circle() with a size is deprecated in favour of scatter(). The iris sample data now needs the separate bokeh_sampledata package."
---

```python
from bokeh.plotting import figure, show, output_file
from bokeh.sampledata.iris import flowers
from bokeh.io import output_notebook

colormap = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
colors = [colormap[x] for x in flowers['species']]

output_notebook()
p = figure(title = "Iris Morphology")
p.xaxis.axis_label = 'Petal Length'
p.yaxis.axis_label = 'Petal Width'

p.circle(flowers["petal_length"], flowers["petal_width"],
         color=colors, fill_alpha=0.2, size=10)

#output_file("iris.html", title="iris.py example")

show(p)
```

<div class="cell-output cell-output-display">

![Scatter plot of iris petal length and width: setosa in red at bottom left, versicolor in green in the middle, virginica in blue at top right](./bokeh-demo-in-python/1.png)

</div>

<div class="cell-output cell-output-display">

```text
<Bokeh Notebook handle for In[5]>
```

</div>
