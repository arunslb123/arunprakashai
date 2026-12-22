---
title: "Lists in Python - Practice 1"
description: "First exercises with Python lists, using a few cricketers’ names: reading items by index, negative indexes, slices, changing and deleting values, and checking whether a value is in the list."
date: 2016-12-20T22:42:00Z
topic: python
cover:
  idea: "A slice stops before its end index"
  motif: list
tags: ["Python", "lists", "slicing", "indexing"]
---

## List syntax:

```python
#Simple List :
team = ["sachin", "dhoni","ganguly"]
print(team)
```

<div class="cell-output cell-output-stdout">

```text
['sachin', 'dhoni', 'ganguly']
```

</div>

```python
#List of lists
temp = [[1,2,3,4],["a","b","c"],["A","B","C"],[1.0,2.0,3.0]]
print(temp)
```

<div class="cell-output cell-output-stdout">

```text
[[1, 2, 3, 4], ['a', 'b', 'c'], ['A', 'B', 'C'], [1.0, 2.0, 3.0]]
```

</div>

## Assessing List Elements by its index position

```python
# To get sachin name:
sachin_name = team[0]
print(sachin_name)
```

<div class="cell-output cell-output-stdout">

```text
sachin
```

</div>

```python
# Getting "A" character from the temp variable
print(temp[2][0])
```

<div class="cell-output cell-output-stdout">

```text
A
```

</div>

## Negative Indexes

We can also use negative indexes in python, which counts from backwards starting -1. Index -1 refers the last element in the list

```python
#printing last element from the "team" list
print(team[-1])
```

<div class="cell-output cell-output-stdout">

```text
ganguly
```

</div>

## Slicing the list values using index

We can slice a list by using `list[start:end]` syntax. It returns the list values from the start index and a value before end. It doesn't include the end index. For example, to get the name "sachin", and "dhoni" from the team list, we use the following code

```python
print(team[0:2])
```

<div class="cell-output cell-output-stdout">

```text
['sachin', 'dhoni']
```

</div>

Note: Index returns a single value. In contrast, slice returns a new list.

```python
print(team[:])
print(team[:2])
print(team[1:])
new_team = team
print(team[:] == team)
print(team[:] is team)
print(new_team[:] is team)
print(new_team is team)
```

<div class="cell-output cell-output-stdout">

```text
['sachin', 'dhoni', 'ganguly']
['sachin', 'dhoni']
['dhoni', 'ganguly']
True
False
False
True
```

</div>

## Changing/Re-assigning a list value

```python
print(team)
team[2] = "dravid"
print(team)
```

<div class="cell-output cell-output-stdout">

```text
['sachin', 'dhoni', 'ganguly']
['sachin', 'dhoni', 'dravid']
```

</div>

Note : We can also use slice to change multiple values.

```python
print(team)
team[0:2] = ["yuvraj","nehra"]
print(team)
```

<div class="cell-output cell-output-stdout">

```text
['sachin', 'dhoni', 'dravid']
['yuvraj', 'nehra', 'dravid']
```

</div>

## Deleting a value from a list

```python
del team[1] # removes index 1 from the list
print(team)
```

<div class="cell-output cell-output-stdout">

```text
['yuvraj', 'dravid']
```

</div>

```python
#Few more operations
print("a" +"b")
print([1,2,3] + [4,5,6])
print("arun" * 3)
print([1,2,3]*3)
```

<div class="cell-output cell-output-stdout">

```text
ab
[1, 2, 3, 4, 5, 6]
arunarunarun
[1, 2, 3, 1, 2, 3, 1, 2, 3]
```

</div>

## List function.

This converts the values to a list

```python
print(list("hello"))
```

<div class="cell-output cell-output-stdout">

```text
['h', 'e', 'l', 'l', 'o']
```

</div>

## Finding a value in a list

We can use "in" , "not in" to check whether a value is available in a list or not

```python
print("a" in ["a","b","c"])
print("d" not in ["a","b","c"])
```

<div class="cell-output cell-output-stdout">

```text
True
True
```

</div>
