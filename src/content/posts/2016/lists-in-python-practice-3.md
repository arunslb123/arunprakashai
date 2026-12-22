---
title: "Lists in Python: Practice 3"
description: "List methods tried one at a time: index, append, insert, remove and sort, the del statement, and the sorted() function, which leaves the old list as it was. The find method works on strings but not on lists."
date: 2016-12-26T13:46:00Z
topic: python
cover:
  idea: "Unsorted list in, sorted list out"
  motif: machine
tags: ["Python", "lists", "list methods", "sorting"]
---

## Methods in Python

Methods are the functions which can be attached are called on a certain value.

```python
list = ["algo","ds","ai","web","nw","db"]
print(list)
```

<div class="cell-output cell-output-stdout">

```text
['algo', 'ds', 'ai', 'web', 'nw', 'db']
```

</div>

### index , find method.

index method is used to find the index position of a value in a **list.**

find method is used to find the position of a substring in a **string.**

```python
print(list.index("ai"))

a = "arun prakash"
print(a.find("pr"))
```

<div class="cell-output cell-output-stdout">

```text
2
5
```

</div>

```python
# find doesn't work in lists.
print(list.find("algo")) # doesn't work
```

<div class="cell-output cell-output-error">

```text
---------------------------------------------------------------------------
AttributeError                            Traceback (most recent call last)
<ipython-input-3-248a9ca5daad> in <module>()
      1 # find doesn't work in lists.
----> 2 print(list.find("algo")) # doesn't work

AttributeError: 'list' object has no attribute 'find'
```

</div>

```python
#index works both in strings and lists
print(a.index("pr"))
```

<div class="cell-output cell-output-stdout">

```text
5
```

</div>

### append vs insert method

- append : It adds the value to the end of the list
- insert: It adds the value to the given position in a list

Let's add "graphics" using append method, and add "datamining" in position 3 in the list using index method

```python
list.append("graphics")
print(list)
```

<div class="cell-output cell-output-stdout">

```text
['algo', 'ds', 'ai', 'web', 'nw', 'db', 'graphics']
```

</div>

```python
list.insert(3,"datamining")
print(list)
```

<div class="cell-output cell-output-stdout">

```text
['algo', 'ds', 'ai', 'datamining', 'web', 'nw', 'db', 'graphics']
```

</div>

### remove and del method

remove method takes a list value and remove it from the list. del method takes the index position and deletes from the list

```python
print(list)
list.remove("nw")
print(list)
del list[0]
print(list)
```

<div class="cell-output cell-output-stdout">

```text
['algo', 'ds', 'ai', 'datamining', 'web', 'nw', 'db', 'graphics']
['algo', 'ds', 'ai', 'datamining', 'web', 'db', 'graphics']
['ds', 'ai', 'datamining', 'web', 'db', 'graphics']
```

</div>

### sort method

Sort method is used to sort the values either ascending or descending order. It compares using ascii values and sort. We cannot sort a list containing both intergers and strings.

```python
list = ["algo","ds","ai","web","nw","db"]
list.sort()
print(list)
```

<div class="cell-output cell-output-stdout">

```text
['ai', 'algo', 'db', 'ds', 'nw', 'web']
```

</div>

```python
list = ["algo","ds","ai","web","nw","db"]
list.sort(reverse = True)
print(list)
```

<div class="cell-output cell-output-stdout">

```text
['web', 'nw', 'ds', 'db', 'algo', 'ai']
```

</div>

```python
list = ["z","A","Z","a"]
list.sort()
print(list)
```

<div class="cell-output cell-output-stdout">

```text
['A', 'Z', 'a', 'z']
```

</div>

```python
list = ["z","A","Z","a"]
list.sort(key = str.lower)
print(list)
```

<div class="cell-output cell-output-stdout">

```text
['A', 'a', 'z', 'Z']
```

</div>

### sorted function

Sorted is a function, not a method. It takes a list and return a new sorted list.

```python
sorted_list = ["algo","ds","ai","web","nw","db"]
new_sorted_list = sorted(sorted_list)
print("new sorted list ", new_sorted_list)
print("sorted_list ",sorted_list)
```

<div class="cell-output cell-output-stdout">

```text
new sorted list  ['ai', 'algo', 'db', 'ds', 'nw', 'web']
sorted_list  ['algo', 'ds', 'ai', 'web', 'nw', 'db']
```

</div>

sorted function doesn't change the list. It just creates a new list.
