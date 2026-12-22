---
title: "Data Visualisation - Bars and Scatter Plots"
description: "Film ratings from Fandango, Rotten Tomatoes, Metacritic and IMDB in Matplotlib: vertical and horizontal bars for one Avengers film, then scatter plots that compare the sites."
date: 2017-01-29T20:59:00Z
topic: data
cover:
  idea: "Fandango gives Avengers top marks"
  motif: bars
tags: ["Data Science", "Data Visualization", "Python", "Matplotlib", "pandas", "Fandango ratings", "scatter plot"]
note: "pandas 1.0 removed .ix, use .loc. Write np.arange where the code says arange. Since Matplotlib 2.0 bars are centred on their position, align='edge' puts them back where they are here."
---

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
%config InlineBackend.figure_format = 'retina'
```

## Data

```python
reviews = pd.read_csv("fandango_score_comparison.csv")
```

```python
reviews.head()
```

<div class="cell-output cell-output-display">

|  | FILM | RottenTomatoes | RottenTomatoes_User | Metacritic | Metacritic_User | IMDB | Fandango_Stars | Fandango_Ratingvalue | RT_norm | RT_user_norm | ... | IMDB_norm | RT_norm_round | RT_user_norm_round | Metacritic_norm_round | Metacritic_user_norm_round | IMDB_norm_round | Metacritic_user_vote_count | IMDB_user_vote_count | Fandango_votes | Fandango_Difference |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | Avengers: Age of Ultron (2015) | 74 | 86 | 66 | 7.1 | 7.8 | 5.0 | 4.5 | 3.70 | 4.3 | ... | 3.90 | 3.5 | 4.5 | 3.5 | 3.5 | 4.0 | 1330 | 271107 | 14846 | 0.5 |
| 1 | Cinderella (2015) | 85 | 80 | 67 | 7.5 | 7.1 | 5.0 | 4.5 | 4.25 | 4.0 | ... | 3.55 | 4.5 | 4.0 | 3.5 | 4.0 | 3.5 | 249 | 65709 | 12640 | 0.5 |
| 2 | Ant-Man (2015) | 80 | 90 | 64 | 8.1 | 7.8 | 5.0 | 4.5 | 4.00 | 4.5 | ... | 3.90 | 4.0 | 4.5 | 3.0 | 4.0 | 4.0 | 627 | 103660 | 12055 | 0.5 |
| 3 | Do You Believe? (2015) | 18 | 84 | 22 | 4.7 | 5.4 | 5.0 | 4.5 | 0.90 | 4.2 | ... | 2.70 | 1.0 | 4.0 | 1.0 | 2.5 | 2.5 | 31 | 3136 | 1793 | 0.5 |
| 4 | Hot Tub Time Machine 2 (2015) | 14 | 28 | 29 | 3.4 | 5.1 | 3.5 | 3.0 | 0.70 | 1.4 | ... | 2.55 | 0.5 | 1.5 | 1.5 | 1.5 | 2.5 | 88 | 19560 | 1021 | 0.5 |

5 rows × 22 columns

</div>

```python
reviews.columns
```

<div class="cell-output cell-output-display">

```text
Index(['FILM', 'RottenTomatoes', 'RottenTomatoes_User', 'Metacritic',
       'Metacritic_User', 'IMDB', 'Fandango_Stars', 'Fandango_Ratingvalue',
       'RT_norm', 'RT_user_norm', 'Metacritic_norm', 'Metacritic_user_nom',
       'IMDB_norm', 'RT_norm_round', 'RT_user_norm_round',
       'Metacritic_norm_round', 'Metacritic_user_norm_round',
       'IMDB_norm_round', 'Metacritic_user_vote_count', 'IMDB_user_vote_count',
       'Fandango_votes', 'Fandango_Difference'],
      dtype='object')
```

</div>

```python
[x for x in reviews.columns if "norm" in x]
```

<div class="cell-output cell-output-display">

```text
['RT_norm',
 'RT_user_norm',
 'Metacritic_norm',
 'IMDB_norm',
 'RT_norm_round',
 'RT_user_norm_round',
 'Metacritic_norm_round',
 'Metacritic_user_norm_round',
 'IMDB_norm_round']
```

</div>

```python
columns = ["FILM","RT_user_norm","Metacritic_user_nom","IMDB_norm","Fandango_Ratingvalue","Fandango_Stars"]

norm_reviews = reviews[columns]
```

```python
norm_reviews.head()
```

<div class="cell-output cell-output-display">

|  | FILM | RT_user_norm | Metacritic_user_nom | IMDB_norm | Fandango_Ratingvalue | Fandango_Stars |
|----|----|----|----|----|----|----|
| 0 | Avengers: Age of Ultron (2015) | 4.3 | 3.55 | 3.90 | 4.5 | 5.0 |
| 1 | Cinderella (2015) | 4.0 | 3.75 | 3.55 | 4.5 | 5.0 |
| 2 | Ant-Man (2015) | 4.5 | 4.05 | 3.90 | 4.5 | 5.0 |
| 3 | Do You Believe? (2015) | 4.2 | 2.35 | 2.70 | 4.5 | 5.0 |
| 4 | Hot Tub Time Machine 2 (2015) | 1.4 | 1.70 | 2.55 | 3.0 | 3.5 |

</div>

```python
# Positions of the left sides of the bars. [0.75, 1.75, 2.75, 3.75, 4.75]

fig, ax = plt.subplots()
bar_positions = np.arange(5) + 0.75

# Heights of the bars.  In our case, the average rating for the first movie in the dataset.
num_cols = ['RT_user_norm', 'Metacritic_user_nom', 'IMDB_norm', 'Fandango_Ratingvalue', 'Fandango_Stars']
bar_heights = norm_reviews.loc[0, num_cols].values

ax.bar(bar_positions, bar_heights)
```

<div class="cell-output cell-output-display">

```text
<Container object of 5 artists>
```

</div>

<div class="cell-output cell-output-display">

![Bar chart of five ratings for the first film, numbered 1 to 5: 4.3, 3.55, 3.9, 4.5 and 5.0](./data-visualisation-bars-and-scatter/1.png)

</div>

```python
plt.bar(bar_positions,bar_heights)
```

<div class="cell-output cell-output-display">

```text
<Container object of 5 artists>
```

</div>

<div class="cell-output cell-output-display">

![The same five rating bars, drawn with plt.bar instead of an axes object](./data-visualisation-bars-and-scatter/2.png)

</div>

```python
fig = plt.figure()
ax = fig.add_subplot(2,2,1)
ax2 = fig.add_subplot(2,2,2)
ax.bar(bar_positions, bar_heights)
ax2.bar(bar_positions, bar_heights)
```

<div class="cell-output cell-output-display">

```text
<Container object of 5 artists>
```

</div>

<div class="cell-output cell-output-display">

![Two small copies of the five rating bars, side by side in one figure](./data-visualisation-bars-and-scatter/3.png)

</div>

## Axis ticks `ax.set_xticks( )` , `ax.set_xticklabels( )`

```python
# Positions of the left sides of the bars. [0.75, 1.75, 2.75, 3.75, 4.75]

fig, ax = plt.subplots()
bar_positions = np.arange(5) + 0.75

# Heights of the bars.  In our case, the average rating for the first movie in the dataset.
num_cols = ['RT_user_norm', 'Metacritic_user_nom', 'IMDB_norm', 'Fandango_Ratingvalue', 'Fandango_Stars']
bar_heights = norm_reviews.loc[0, num_cols].values

ax.bar(bar_positions, bar_heights)
tick_positions = np.arange(1,6)
ax.set_xticks(tick_positions)
ax.set_xticklabels(num_cols, rotation = 90)
```

<div class="cell-output cell-output-display">

```text
[<matplotlib.text.Text at 0x11f330c50>,
 <matplotlib.text.Text at 0x11f30a8d0>,
 <matplotlib.text.Text at 0x11f4e9518>,
 <matplotlib.text.Text at 0x11f4ed048>,
 <matplotlib.text.Text at 0x11f4edb38>]
```

</div>

<div class="cell-output cell-output-display">

![Bar chart of five ratings with upright column names under the bars, from RT_user_norm to Fandango_Stars](./data-visualisation-bars-and-scatter/4.png)

</div>

## Full Example

```python
num_cols = ['RT_user_norm', 'Metacritic_user_nom', 'IMDB_norm', 'Fandango_Ratingvalue', 'Fandango_Stars']
bar_heights = norm_reviews.ix[0, num_cols].values
bar_positions = arange(5) + 0.75
tick_positions = range(1,6)
fig, ax = plt.subplots()

ax.bar(bar_positions, bar_heights, 0.5)
ax.set_xticks(tick_positions)
ax.set_xticklabels(num_cols, rotation=90)

ax.set_xlabel('Rating Source')
ax.set_ylabel('Average Rating')
ax.set_title('Average User Rating For Avengers: Age of Ultron (2015)')
plt.show()
```

<div class="cell-output cell-output-display">

![Bar chart of user ratings for Avengers: Age of Ultron by source; Fandango stars highest at 5.0, Metacritic lowest at 3.55](./data-visualisation-bars-and-scatter/5.png)

</div>

## Horizontal bar plot

```python
num_cols = ['RT_user_norm', 'Metacritic_user_nom', 'IMDB_norm', 'Fandango_Ratingvalue', 'Fandango_Stars']
bar_heights = norm_reviews.ix[0, num_cols].values
bar_positions = arange(5) + 0.75
tick_positions = range(1,6)
fig, ax = plt.subplots()

ax.barh(bar_positions, bar_heights, 0.5)
ax.set_yticks(tick_positions)
ax.set_yticklabels(num_cols)

ax.set_ylabel('Rating Source')
ax.set_xlabel('Average Rating')
ax.set_title('Average User Rating For Avengers: Age of Ultron (2015)')
plt.show()
```

<div class="cell-output cell-output-display">

![Horizontal bar chart of the same Avengers ratings, with the source names on the left and Fandango stars at the top](./data-visualisation-bars-and-scatter/6.png)

</div>

```python
fig,ax = plt.subplots()
ax.scatter(norm_reviews["Fandango_Ratingvalue"],norm_reviews["RT_user_norm"])
ax.set_xlabel("Fandango")
ax.set_ylabel("Rotten Tomatoes")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x12083e8d0>
```

</div>

<div class="cell-output cell-output-display">

![Scatter plot of Fandango against Rotten Tomatoes user ratings: films rated higher on one site tend to be higher on the other](./data-visualisation-bars-and-scatter/7.png)

</div>

```python
fig = plt.figure(figsize=(5,10))
ax1 = fig.add_subplot(2,1,1)
ax2 = fig.add_subplot(2,1,2)


ax1.scatter(norm_reviews["Fandango_Ratingvalue"],norm_reviews["RT_user_norm"])
ax1.set_xlabel("Fandango")
ax1.set_ylabel("Rotten Tomatoes")



ax2.scatter(norm_reviews["RT_user_norm"],norm_reviews["Fandango_Ratingvalue"])
ax1.set_ylabel("Fandango")
ax1.set_xlabel("Rotten Tomatoes")
```

<div class="cell-output cell-output-display">

```text
<matplotlib.text.Text at 0x1205ffc88>
```

</div>

<div class="cell-output cell-output-display">

![Two scatter plots of Fandango and Rotten Tomatoes ratings, the second with the axes swapped; only the first has axis names, and they are the wrong way round](./data-visualisation-bars-and-scatter/8.png)

</div>

## Benchmarking correlation

```python
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(5,10))
ax1 = fig.add_subplot(3,1,1)
ax2 = fig.add_subplot(3,1,2)
ax3 = fig.add_subplot(3,1,3)


ax1.scatter(norm_reviews["Fandango_Ratingvalue"], norm_reviews["RT_user_norm"])
ax1.set_xlabel("Fandango")
ax1.set_ylabel("Rotten Tomatoes")
ax1.set_xlim(0,5)
ax1.set_ylim(0,5)


ax2.scatter(norm_reviews["Fandango_Ratingvalue"], norm_reviews["Metacritic_user_nom"])
ax2.set_xlabel("Fandango")
ax2.set_ylabel("Metacritic")
ax2.set_xlim(0,5)
ax2.set_ylim(0,5)



ax3.scatter(norm_reviews["Fandango_Ratingvalue"], norm_reviews["IMDB_norm"])
ax3.set_xlabel("Fandango")
ax3.set_ylabel("IMDB")
ax3.set_xlim(0,5)
ax3.set_ylim(0,5)
```

<div class="cell-output cell-output-display">

```text
(0, 5)
```

</div>

<div class="cell-output cell-output-display">

![Three scatter plots of Fandango against Rotten Tomatoes, Metacritic and IMDB on 0 to 5 scales; the Metacritic cloud is the loosest](./data-visualisation-bars-and-scatter/9.png)

</div>
