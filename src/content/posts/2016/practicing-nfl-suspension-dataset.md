---
title: "Practicing NFL Suspension dataset - IPython Notebook"
description: "NFL suspension records read from a CSV file with plain Python: suspensions counted per year (45 in 2012, the most), the distinct teams and ban lengths, and a small class that copes with a missing year."
date: 2016-12-16T15:10:00Z
topic: data
cover:
  idea: "Count the suspensions year by year"
  motif: table
tags: ["Data Science", "Python", "csv", "NFL"]
note: "The data file nfl-suspensions-data.csv was not included with the post. FiveThirtyEight publishes a file of that name, with the same columns, in its data repository on GitHub."
---

```python
import csv
```

```python
#reading the file content
f = open("nfl-suspensions-data.csv")
nfl_suspensions = list(csv.reader(f))
```

```python
print(nfl_suspensions[0])
```

<div class="cell-output cell-output-stdout">

```text
['name', 'team', 'games', 'category', 'desc.', 'year', 'source']
```

</div>

```python
nfl_suspensions.pop(0)
```

<div class="cell-output cell-output-display">

```text
['name', 'team', 'games', 'category', 'desc.', 'year', 'source']
```

</div>

```python
print(nfl_suspensions[0])
```

<div class="cell-output cell-output-stdout">

```text
['F. Davis', 'WAS', 'Indef.', 'Substance abuse, repeated offense', 'Marijuana-related', '2014', 'http://www.cbssports.com/nfl/eye-on-football/24448694/redskins-te-fred-davis-suspended-Indefiniteinitely-by-nfl']
```

</div>

```python
years = {}
for val in nfl_suspensions:
    y = val[-2]
    if y in years:
        year_count = years[y]
        years[y] = year_count+1
    else:
        years[y] = 1
print(years)
```

<div class="cell-output cell-output-stdout">

```text
{'1995': 1, '2011': 13, '2000': 1, '2005': 8, '2002': 7, '1946': 1, '1983': 1, '2010': 21, '1989': 17, '1963': 1, '2014': 29, '1999': 5, '1990': 3, '   ': 1, '1994': 1, '2009': 10, '2008': 10, '1947': 1, '2001': 3, '2012': 45, '1993': 1, '2004': 6, '2003': 9, '1986': 1, '2007': 17, '1997': 3, '1998': 2, '2006': 11, '2013': 40}
```

</div>

```python
# unique teams
unique_teams = []
for val in nfl_suspensions:
    unique_teams.append(val[1])
unique_teams = set(unique_teams)
```

```python
#unique games
unique_games = []
for val in nfl_suspensions:
    unique_games.append(val[2])
unique_games = set(unique_games)
```

```python
print(unique_teams)
print(unique_games)
```

<div class="cell-output cell-output-stdout">

```text
{'KC', 'MIA', 'CAR', 'MIN', 'BAL', 'SEA', 'WAS', 'SF', 'IND', 'ARI', 'LA', 'TB', 'TEN', 'CLE', 'STL', 'FREE', 'NE', 'NO', 'CIN', 'PIT', 'NYJ', 'SD', 'NYG', 'HOU', 'CHI', 'JAX', 'GB', 'DEN', 'PHI', 'DET', 'DAL', 'OAK', 'ATL', 'BUF'}
{'10', '2', 'Indef.', '14', '6', '5', '20', '8', '32', '3', '36', '1', '4', '16'}
```

</div>

```python
# creating a class suspension to store the suspension details

class Suspension(object):
    def __init__(self,data):
        self.name = data[0]
        self.team = data[1]
        self.games = data[2]
        try:
            year = int(data[-2])
            self.year = year
        except Exception:
            self.year = 0
            
    def get_year(self):
        return self.year
        
    def __str__(self):
        return self.name +" " +str(self.year)
```

```python
third_suspension = Suspension(nfl_suspensions[2])
```

```python
print(third_suspension)
```

<div class="cell-output cell-output-stdout">

```text
L. Brazill 2014
```

</div>

```python
missing_year = Suspension(nfl_suspensions[22])
```

```python
print(missing_year)
```

<div class="cell-output cell-output-stdout">

```text
P. Hornung 0
```

</div>

```python
print(missing_year.get_year())
```

<div class="cell-output cell-output-stdout">

```text
0
```

</div>
