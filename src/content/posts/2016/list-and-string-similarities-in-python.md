---
title: "List and String Similarities in Python"
description: "What lists and strings share in Python (in, slices, loops) and where they differ: a list can be changed, a string cannot. Then why two names can point to the same list, and how copy.deepcopy makes a separate one."
date: 2016-12-26T21:24:00Z
topic: python
cover:
  idea: "A string's letters cannot be changed"
  motif: letters
tags: ["Python", "lists", "strings", "mutability", "deepcopy"]
---

## Similarities between List and String

```python
h_string = "hello"
h_list = list(h_string)
print(h_list)
```

<div class="cell-output cell-output-stdout">

```text
['h', 'e', 'l', 'l', 'o']
```

</div>

```python
print("h" in h_string)
print("h" in h_list)
```

<div class="cell-output cell-output-stdout">

```text
True
True
```

</div>

```python
print(h_string[0:3])
print(h_list[0:3])
```

<div class="cell-output cell-output-stdout">

```text
hel
['h', 'e', 'l']
```

</div>

```python
for letter in h_string:
    print(letter)
```

<div class="cell-output cell-output-stdout">

```text
h
e
l
l
o
```

</div>

```python
for letter in h_list:
    print(letter)
```

<div class="cell-output cell-output-stdout">

```text
h
e
l
l
o
```

</div>

## Mutable vs Immutable datatypes

Lists are mutable. List values can be added, removed or changed. However, Strings are immutable. We cannot change a string value once it's created.

```python
print(h_list)
h_list[3] = "f"
print(h_list)

print(h_string)
h_string[3] = "f"
print(h_string)
```

<div class="cell-output cell-output-stdout">

```text
['h', 'e', 'l', 'l', 'o']
['h', 'e', 'l', 'f', 'o']
hello
```

</div>

<div class="cell-output cell-output-error">

```text
---------------------------------------------------------------------------
TypeError                                 Traceback (most recent call last)
<ipython-input-6-a9a37efc26ee> in <module>()
      4 
      5 print(h_string)
----> 6 h_string[3] = "f"
      7 print(h_string)

TypeError: 'str' object does not support item assignment
```

</div>

## Referencing:

Whenever we create a mutable object, python just creates an object in the memory and store its memory reference to the given variable. Later, when we try to assign this variable to a new variable, python just link it to the old variable.

```python
lang = ["R","java","c++","c"]
new_lang = lang
print("lang", lang)
print("new_lang",new_lang)
```

<div class="cell-output cell-output-stdout">

```text
lang ['R', 'java', 'c++', 'c']
new_lang ['R', 'java', 'c++', 'c']
```

</div>

```python
new_lang[0] = "Python"
print("new_lang",new_lang)
print("lang",lang)
```

<div class="cell-output cell-output-stdout">

```text
new_lang ['Python', 'java', 'c++', 'c']
lang ['Python', 'java', 'c++', 'c']
```

</div>

Changing new_lang variable, also modifies lang variable value. This is not surprising becauses lists are mutable object, and it just stores a memory reference.

Note:

Generally, lists can contain large number of values, assume there are a billions of record in a list, and creating a new list while passing it to a function call will take a lot of extra time and space. So, instead of creating a new list, it simply passes the memory reference.

tip: we can use copy.deepcopy to create a entire new list with new memory references.

```python
import copy
lang = ["R","java","c++","c"]
new_lang = copy.deepcopy(lang)
lang[0] = "Python"
print("lang", lang)
print("new_lang",new_lang)
```

<div class="cell-output cell-output-stdout">

```text
lang ['Python', 'java', 'c++', 'c']
new_lang ['R', 'java', 'c++', 'c']
```

</div>
