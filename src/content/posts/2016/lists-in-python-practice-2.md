---
title: "Lists in Python - Practice 2"
description: "Short exercises with range() and lists: the numbers 1 to 100, even numbers with a step of 2, two ways to loop over a list of cities, and assigning or swapping several variables in one line."
date: 2016-12-25T13:23:00Z
topic: python
cover:
  idea: "Range fills a list with numbers"
  motif: list
tags: ["Python", "lists", "range", "for loop"]
note: "In Python 3, range() returns a range object, not a list. That is why the post calls list(range(1,101)) to get a list."
---

## Range function in Python:

Range function in python is a list. It creates a list from the given input range.

```python
for i in range(4):
    print(i)
```

<div class="cell-output cell-output-stdout">

```text
0
1
2
3
```

</div>

```python
for i in [0,1,2,3]:
    print(i)
```

<div class="cell-output cell-output-stdout">

```text
0
1
2
3
```

</div>

## Creating a list using range function.

Let's create a list with values from 1 to 100.

```python
list_100 = list(range(1,101))
print(list_100)
```

<div class="cell-output cell-output-stdout">

```text
[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]
```

</div>

## Range object :

syntax: `range(start,stop,[step]` . step is a jump value here. For example, let's print all the even number between 0 and 100

```python
print(list(range(0,100,2)))
```

<div class="cell-output cell-output-stdout">

```text
[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98]
```

</div>

## Iterating list elements:

```python
cities = ["chennai","delhi","mumbai","bangalore","hyderabad"]
for i in range(len(cities)):
    print(cities[i])
print("====another way:===")
for city in cities:
    print(city)
```

<div class="cell-output cell-output-stdout">

```text
chennai
delhi
mumbai
bangalore
hyderabad
====another way:===
chennai
delhi
mumbai
bangalore
hyderabad
```

</div>

## Multiple assignments:

```python
cat = ["Mikki","white","small"]
name = cat[0]
color = cat[1]
size = cat[2]

print(name,color,size)
```

<div class="cell-output cell-output-stdout">

```text
Mikki white small
```

</div>

```python
#Multiple assignment way:
name,color,size = cat
print(name,color,size)
```

<div class="cell-output cell-output-stdout">

```text
Mikki white small
```

</div>

### Swapping two variables:

```python
a = 10
b = 20
print("before swap:",a,b)
a,b = b,a
print("after swap ",a,b)
```

<div class="cell-output cell-output-stdout">

```text
before swap: 10 20
after swap  20 10
```

</div>
