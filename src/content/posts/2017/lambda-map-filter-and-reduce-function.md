---
title: "Lambda, Map, Filter, and Reduce function in python"
description: "A lambda that finds the larger of two numbers, then map, filter and reduce on short lists: doubling every value, keeping the even ones, multiplying them all. Map and filter are also written as comprehensions."
date: 2017-01-23T15:28:00Z
topic: python
cover:
  idea: "Send a whole list through one function"
  motif: machine
tags: ["Data Science", "Python", "lambda", "functools", "list comprehension", "functional programming"]
---

Lambda , map, filter, and reduce. - These functions are borrowed from functional programming.

## Lambda function

- a simple one line function
- no def or return keywords

### Example

Let's write a python funtion to find maximum of two numbers.

#### 1) Normal way:

```python
def max_between(x,y):
    if x>y:
        return x
    else:
        return y
print(max_between(10,80))
```

<div class="cell-output cell-output-stdout">

```text
80
```

</div>

#### 2) Lambda funtion to find maximum of two numbers

```python
max_bet_lambda = lambda x,y:x if x>y else y
```

```python
print(max_bet_lambda(10,80))
```

<div class="cell-output cell-output-stdout">

```text
80
```

</div>

## Map function

- Map function are used to apply a same funtion to each element in a sequence.
- Returns a modified sequence

Syntax: `map(function,list)` : returns an object. Convert it to a list.

```python
def mul_2(x):
    return 2*x
num_list = [1,2,3,4,5]
a = map(mul_2,num_list)
print(a)
print(list(a))
```

<div class="cell-output cell-output-stdout">

```text
<map object at 0x10623a2b0>
[2, 4, 6, 8, 10]
```

</div>

```python
num_list = [1,2,3,4,5]
print(list(map(lambda x: 2*x,num_list)))
```

<div class="cell-output cell-output-stdout">

```text
[2, 4, 6, 8, 10]
```

</div>

Note : In list comprehension way:

```python
print([2 * x for x in num_list])
```

<div class="cell-output cell-output-stdout">

```text
[2, 4, 6, 8, 10]
```

</div>

## Filter funtion

- This function filters element in a sequence based on a given condition.
- It returns a filtered list.

### Finding even numbers in a list using filter function.

```python
num_list = [1,2,3,4,5,6,7,8,9,10]
print(list(filter(lambda x: x%2==0,num_list)))
```

<div class="cell-output cell-output-stdout">

```text
[2, 4, 6, 8, 10]
```

</div>

Note : In a list comprehension way:

```python
print(list(x for x in num_list if x %2==0))
```

<div class="cell-output cell-output-stdout">

```text
[2, 4, 6, 8, 10]
```

</div>

## Reduce function

- This function apply a same operation to all the elements in a sequence.
- It uses result of first operation as a first param to the next operation.
- It returns a single value, and not a list
- To use reduce function, import reduce from functools package.

### Multiply all the values in a list

```python
from functools import reduce
num_list = [1,2,3,4,5]
print(reduce(lambda x,y : x*y,num_list))
```

<div class="cell-output cell-output-stdout">

```text
120
```

</div>
