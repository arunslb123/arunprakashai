---
title: "Data Visualisation: Mapping of Earthquake data and its analysis"
description: "23,412 earthquakes of magnitude 5.5 or more, 1965 to 2016, on world maps drawn with Basemap, then counted by magnitude, month and year. Only 40 reached magnitude 8, and 2011 was the busiest year."
date: 2017-01-31T14:00:00Z
topic: data
cover:
  idea: "Only 40 quakes reached magnitude 8"
  motif: quake
tags: ["Data Science", "Data Visualization", "Python", "Basemap", "Matplotlib", "pandas", "earthquakes"]
note: "NumPy 1.24 removed np.float, use float. Google's geocoding service now needs an API key; without one the lookup calls every place 'ocean'. earthquake.csv was not included with the post."
---

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.basemap import Basemap
%matplotlib inline
import warnings
warnings.filterwarnings('ignore')
```

## Data

```python
earth_quake = pd.read_csv("earthquake.csv")
```

```python
earth_quake.head()
```

<div class="cell-output cell-output-display">

|  | Date | Time | Latitude | Longitude | Type | Depth | Depth Error | Depth Seismic Stations | Magnitude | Magnitude Type | ... | Magnitude Seismic Stations | Azimuthal Gap | Horizontal Distance | Horizontal Error | Root Mean Square | ID | Source | Location Source | Magnitude Source | Status |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 01/02/1965 | 13:44:18 | 19.246 | 145.616 | Earthquake | 131.6 | NaN | NaN | 6.0 | MW | ... | NaN | NaN | NaN | NaN | NaN | ISCGEM860706 | ISCGEM | ISCGEM | ISCGEM | Automatic |
| 1 | 01/04/1965 | 11:29:49 | 1.863 | 127.352 | Earthquake | 80.0 | NaN | NaN | 5.8 | MW | ... | NaN | NaN | NaN | NaN | NaN | ISCGEM860737 | ISCGEM | ISCGEM | ISCGEM | Automatic |
| 2 | 01/05/1965 | 18:05:58 | -20.579 | -173.972 | Earthquake | 20.0 | NaN | NaN | 6.2 | MW | ... | NaN | NaN | NaN | NaN | NaN | ISCGEM860762 | ISCGEM | ISCGEM | ISCGEM | Automatic |
| 3 | 01/08/1965 | 18:49:43 | -59.076 | -23.557 | Earthquake | 15.0 | NaN | NaN | 5.8 | MW | ... | NaN | NaN | NaN | NaN | NaN | ISCGEM860856 | ISCGEM | ISCGEM | ISCGEM | Automatic |
| 4 | 01/09/1965 | 13:32:50 | 11.938 | 126.427 | Earthquake | 15.0 | NaN | NaN | 5.8 | MW | ... | NaN | NaN | NaN | NaN | NaN | ISCGEM860890 | ISCGEM | ISCGEM | ISCGEM | Automatic |

5 rows × 21 columns

</div>

```python
earth_quake.columns
```

<div class="cell-output cell-output-display">

```text
Index(['Date', 'Time', 'Latitude', 'Longitude', 'Type', 'Depth', 'Depth Error',
       'Depth Seismic Stations', 'Magnitude', 'Magnitude Type',
       'Magnitude Error', 'Magnitude Seismic Stations', 'Azimuthal Gap',
       'Horizontal Distance', 'Horizontal Error', 'Root Mean Square', 'ID',
       'Source', 'Location Source', 'Magnitude Source', 'Status'],
      dtype='object')
```

</div>

```python
earth = earth_quake[["Date","Latitude","Longitude","Magnitude"]]
```

```python
earth.head()
```

<div class="cell-output cell-output-display">

|     | Date       | Latitude | Longitude | Magnitude |
|-----|------------|----------|-----------|-----------|
| 0   | 01/02/1965 | 19.246   | 145.616   | 6.0       |
| 1   | 01/04/1965 | 1.863    | 127.352   | 5.8       |
| 2   | 01/05/1965 | -20.579  | -173.972  | 6.2       |
| 3   | 01/08/1965 | -59.076  | -23.557   | 5.8       |
| 4   | 01/09/1965 | 11.938   | 126.427   | 5.8       |

</div>

```python
earth.tail()
```

<div class="cell-output cell-output-display">

|       | Date       | Latitude | Longitude | Magnitude |
|-------|------------|----------|-----------|-----------|
| 23407 | 12/28/2016 | 38.3917  | -118.8941 | 5.6       |
| 23408 | 12/28/2016 | 38.3777  | -118.8957 | 5.5       |
| 23409 | 12/28/2016 | 36.9179  | 140.4262  | 5.9       |
| 23410 | 12/29/2016 | -9.0283  | 118.6639  | 6.3       |
| 23411 | 12/30/2016 | 37.3973  | 141.4103  | 5.5       |

</div>

```python
earth["Date"] = pd.to_datetime(earth["Date"])
```

```python
earth.shape
```

<div class="cell-output cell-output-display">

```text
(23412, 4)
```

</div>

## Creating a Basemap instance

```python
m = Basemap(projection="mill")
```

## Converting from spherical to cartesian coordinates

```python
longitudes = earth["Longitude"].tolist()
latitudes = earth["Latitude"].tolist()
x,y = m(longitudes,latitudes)
```

## Generating a Scatter Plot

```python
fig = plt.figure(figsize=(12,10))
plt.title("All affected areas")
m.scatter(x,y, s = 4, c = "blue")
m.drawcoastlines()
m.fillcontinents(color='coral',lake_color='aqua')
m.drawmapboundary()
m.drawcountries()
plt.show()
```

<div class="cell-output cell-output-display">

![World map with a blue dot for every earthquake: the dots trace thin lines through the oceans and crowd around the Pacific](./data-visualisation-earthquake-map-python/1.png)

</div>

## The Severity of an Earthquake

### Minimum and Maximum Magnitude

```python
minimum = earth["Magnitude"].min()
maximum = earth["Magnitude"].max()
average = earth["Magnitude"].mean()

print("Minimum:", minimum)
print("Maximum:",maximum)
print("Mean",average)
```

<div class="cell-output cell-output-stdout">

```text
Minimum: 5.5
Maximum: 9.1
Mean 5.882530753460003
```

</div>

```python
(n,bins, patches) = plt.hist(earth["Magnitude"], range=(0,10), bins=10)
plt.xlabel("Earthquake Magnitudes")
plt.ylabel("Number of Occurences")
plt.title("Overview of earthquake magnitudes")

print("Magnitude" +"   "+ "Number of Occurence")
for i in range(5, len(n)):
    print(str(i)+ "-"+str(i+1)+"         " +str(n[i]))
```

<div class="cell-output cell-output-stdout">

```text
Magnitude   Number of Occurence
5-6         16058.0
6-7         6616.0
7-8         698.0
8-9         38.0
9-10         2.0
```

</div>

<div class="cell-output cell-output-display">

![Histogram of earthquake magnitudes: about 16,000 between 5 and 6, about 6,600 between 6 and 7, very few above 7](./data-visualisation-earthquake-map-python/2.png)

</div>

- Over 16,000 (68.5%) earthquakes magnitude were between 5 and 6
- Over 40 (0.17%) earthquakes magitude were greater than 8.

```python
plt.boxplot(earth["Magnitude"])
plt.show()
```

<div class="cell-output cell-output-display">

![Box plot of magnitudes: the box runs from 5.6 to 6.0 with the median at 5.7, the upper whisker ends at 6.6](./data-visualisation-earthquake-map-python/3.png)

</div>

```python
highly_affected = earth[earth["Magnitude"]>=8]
```

```python
print(highly_affected.shape)
```

<div class="cell-output cell-output-stdout">

```text
(40, 4)
```

</div>

```python
longitudes = highly_affected["Longitude"].tolist()
latitudes = highly_affected["Latitude"].tolist()
x,y = m(longitudes,latitudes)

fig = plt.figure(figsize=(12,10))
plt.title("Highly affected areas affected areas")
m.scatter(x,y,  c = "blue", s = highly_affected["Magnitude"] *20)
m.drawcoastlines()
m.fillcontinents(color='coral',lake_color='aqua')
m.drawmapboundary()
m.drawcountries()
plt.show()
```

<div class="cell-output cell-output-display">

![World map with the 40 earthquakes of magnitude 8 or more as large blue dots, most of them around the Pacific and near Indonesia](./data-visualisation-earthquake-map-python/4.png)

</div>

## Top 5 highly affected places based on Magnitude level

```python
from urllib.request import urlopen
import json
def getplace(lat, lon):
    url = "http://maps.googleapis.com/maps/api/geocode/json?"
    url += "latlng=%s,%s&sensor=false" % (lat, lon)
    v = urlopen(url).read()
    j = json.loads(v.decode())
    if len(j['results']) ==0:
        return ("ocean","ocean")      
    components = j['results'][0]['address_components']
    country = town = None
    for c in components:
        if "country" in c['types']:
            country = c['long_name']
        if "postal_town" in c['types']:
            town = c['long_name']
    return town, country

top_5 = highly_affected.sort_values("Magnitude", ascending = False)
top_5 = top_5[0:5]



for i in range(5):
    print(getplace(np.float(top_5.iloc[i]["Latitude"]),np.float(top_5.iloc[i]["Longitude"])))
```

<div class="cell-output cell-output-stdout">

```text
('ocean', 'ocean')
(None, 'Indonesia')
(None, 'Chile')
(None, 'United States')
('ocean', 'ocean')
```

</div>

## Frequency by Month

```python
earth["Month"] = earth['Date'].dt.month
```

```python
#month_occurrence = earth.pivot_table(index = "Month", values = ["Magnitude"] , aggfunc = )

month_occurrence = earth.groupby("Month").groups
print(len(month_occurrence[1]))

month = [i for i in range(1,13)]
occurrence = []

for i in range(len(month)):
    val = month_occurrence[month[i]]
    occurrence.append(len(val))

print(occurrence)
print(sum(occurrence))
```

<div class="cell-output cell-output-stdout">

```text
1891
[1891, 1829, 2114, 1971, 1964, 1824, 1880, 2014, 1985, 1952, 1987, 2001]
23412
```

</div>

```python
fig, ax = plt.subplots(figsize = (10,8))
bar_positions = np.arange(12) + 0.5

# Heights of the bars.  In our case, the average rating for the first movie in the dataset.
months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
num_cols = months
bar_heights = occurrence

ax.bar(bar_positions, bar_heights)
tick_positions = np.arange(1,13)
ax.set_xticks(tick_positions)
ax.set_xticklabels(num_cols, rotation = 90)
plt.show()
```

<div class="cell-output cell-output-display">

![Bar chart of earthquakes per month, all between about 1,800 and 2,100, with March highest and June lowest](./data-visualisation-earthquake-map-python/5.png)

</div>

- Highly affected month : March
- Least affected month : June

## Frequency by Year

```python
earth["Year"] = earth['Date'].dt.year
```

```python
year_occurrence = earth.groupby("Year").groups


year = [i for i in range(1965,2017)]
occurrence = []

for i in range(len(year)):
    val = year_occurrence[year[i]]
    occurrence.append(len(val))

maximum = max(occurrence)
minimum = min(occurrence)
print("Maximum",maximum)
print("Minimum",minimum)

#print("Year :" + "     " +"Occurrence")

#for k,v in year_occurrence.items():
    #print(str(k) +"      "+ str(len(v)))

fig = plt.figure(figsize=(10,6))
plt.plot(year,occurrence)
plt.xticks(rotation = 90)
plt.xlabel("Year")
plt.ylabel("Number of Occurrence")
plt.title("Frequency of Earthquakes by Year")
plt.xlim(1965,2017)
plt.show()
```

<div class="cell-output cell-output-stdout">

```text
Maximum 713
Minimum 234
```

</div>

<div class="cell-output cell-output-display">

![Line chart of earthquakes per year from 1965 to 2016: lowest in 1966 with 234, highest in 2011 with 713](./data-visualisation-earthquake-map-python/6.png)

</div>

- Least affected year : 1966
- Highly affected year : 2011
