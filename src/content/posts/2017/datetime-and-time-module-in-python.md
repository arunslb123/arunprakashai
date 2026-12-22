---
title: "datetime and time module in python"
description: "Dates and times with Python's datetime and time modules: seconds since 1970 turned into a date, its year, month, day, hour and minute read out, 100 days added and taken away, and the date printed as text with strftime."
date: 2017-01-23T12:32:00Z
topic: python
cover:
  idea: "Add 100 days to any date"
  motif: calendar
tags: ["Data Science", "Python", "datetime", "timedelta", "strftime"]
---

```python
import datetime as dt
import time as tm
```

## Epoch time

time function returns the current time in seconds since the Epoch. (January 1st, 1970)

```python
epoch_time = tm.time()
```

```python
print(epoch_time)
```

<div class="cell-output cell-output-stdout">

```text
1485137118.553261
```

</div>

## Converting timestamp to datetime

```python
date_time = dt.datetime.fromtimestamp(epoch_time)
print(date_time)
```

<div class="cell-output cell-output-stdout">

```text
2017-01-23 12:05:18.553261
```

</div>

## Accessing date_time

```python
date_time.year,date_time.month,date_time.day,date_time.hour,date_time.minute
```

<div class="cell-output cell-output-display">

```text
(2017, 1, 23, 12, 5)
```

</div>

## timedelta

```python
delta = dt.timedelta(days = 100)
```

```python
print(delta)
```

<div class="cell-output cell-output-stdout">

```text
100 days, 0:00:00
```

</div>

```python
print(date_time+delta) # after 100 days
```

<div class="cell-output cell-output-stdout">

```text
2017-05-03 12:05:18.553261
```

</div>

```python
print(date_time- delta) # 100 days ago
```

<div class="cell-output cell-output-stdout">

```text
2016-10-15 12:05:18.553261
```

</div>

## Pretty display datetime using strftime function

```python
print(date_time.strftime("%A, %b %d %Y"))
```

<div class="cell-output cell-output-stdout">

```text
Monday, Jan 23 2017
```

</div>
