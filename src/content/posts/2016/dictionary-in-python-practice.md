---
title: "Dictionary in Python: Practice"
description: "Python dictionaries by example: keys and values of mixed types, the KeyError for a missing key, and in, items(), get() and setdefault(). At the end, a loop counts each character of a sentence and pprint prints the result."
date: 2016-12-27T16:06:00Z
topic: python
cover:
  idea: "Look up a value by its key"
  motif: pairs
tags: ["Python", "dictionary", "setdefault", "pprint"]
note: "Since Python 3.7 a dictionary keeps the order in which its keys were added, so print() shows them in that order today. Comparing two dictionaries still ignores the order. A value can be of any type, but a key must be hashable, so a list cannot be a key."
---

## Dictionaries in Python:

1) key and value pair
2) Key and value can be any datatype
3) Unordered pair
4) keyError
5) in and not in
6) keys(), values(), items()
7) get(key, user defined return value) -\> returns a default value if key doesn't exist.
8) setdefault(key:value) -\> sets a value if key doesn't exist
9) pprint.pprit() (pretty print)
10) It's mutable

## key and value pair:

```python
#dict = {key:value}
#Example:
student = {"mike":25, "alex": 35, "tom": 22,"alice":27}
print(student)
```

<div class="cell-output cell-output-stdout">

```text
{'tom': 22, 'mike': 25, 'alice': 27, 'alex': 35}
```

</div>

## Key and value can be any datatype

```python
sample_dict = {"string":"string", "string":10,10:200, 1.02:5.5, 1.09:"check"}
print(sample_dict)
```

<div class="cell-output cell-output-stdout">

```text
{'string': 10, 10: 200, 1.09: 'check', 1.02: 5.5}
```

</div>

## Unordered pair

List is an ordered pair, but dictionary is an unordered pair.

```python
a = [1,2,3]
b = [3,2,1]
print(a == b)
class1 = {"mike":25, "alex": 35, "tom": 22,"alice":27}
class2 = {"alice":27,"alex":35,"mike":25,"tom":22}
print(class1 == class2)
```

<div class="cell-output cell-output-stdout">

```text
False
True
```

</div>

## KeyError in dict

Always check whether the key is in dict before accessing it.

```python
student = {"mike":25, "alex": 35, "tom": 22,"alice":27}
print(student["george"])
```

<div class="cell-output cell-output-error">

```text
---------------------------------------------------------------------------
KeyError                                  Traceback (most recent call last)
<ipython-input-5-ca59a2aa0687> in <module>()
      1 student = {"mike":25, "alex": 35, "tom": 22,"alice":27}
----> 2 print(student["george"])

KeyError: 'george'
```

</div>

```python
if "george" in student:
    print(student["george"])
```

## in and not in

```python
print("mike" in student)
print("mike" not in student)
print("arun" not in student)
```

<div class="cell-output cell-output-stdout">

```text
True
False
True
```

</div>

## keys(), values(), items()

```python
print(student.keys()) # key list
print(student.values()) # value list
print(student.items()) # key,value tuple
```

<div class="cell-output cell-output-stdout">

```text
dict_keys(['tom', 'mike', 'alice', 'alex'])
dict_values([22, 25, 27, 35])
dict_items([('tom', 22), ('mike', 25), ('alice', 27), ('alex', 35)])
```

</div>

```python
for k,v in student.items():
    print(k,v)
```

<div class="cell-output cell-output-stdout">

```text
tom 22
mike 25
alice 27
alex 35
```

</div>

## get() :

It returns a default value if key doesn't exist

```python
print(student.get("mike",10))
print(student.get("george",10))
```

<div class="cell-output cell-output-stdout">

```text
25
10
```

</div>

## setdefault()

```python
student.setdefault("linda",29)
print(student)
student.setdefault("linda",40) # It won't update the value because linda is already in our dict
print(student)
```

<div class="cell-output cell-output-stdout">

```text
{'tom': 22, 'mike': 25, 'linda': 29, 'alice': 27, 'alex': 35}
{'tom': 22, 'mike': 25, 'linda': 29, 'alice': 27, 'alex': 35}
```

</div>

```python
s = "hi how are you? my name is arun prakash."
count_dict = {}
for letter in s:
    count_dict.setdefault(letter,0)
    count_dict[letter] = count_dict[letter] +1
print(count_dict)
```

<div class="cell-output cell-output-stdout">

```text
{' ': 8, 'a': 5, 'k': 1, 'm': 2, 'p': 1, 'o': 2, '.': 1, 'u': 2, 's': 2, 'w': 1, 'i': 2, 'r': 3, '?': 1, 'n': 2, 'h': 3, 'e': 2, 'y': 2}
```

</div>

```python
import pprint
pprint.pprint(count_dict)
```

<div class="cell-output cell-output-stdout">

```text
{' ': 8,
 '.': 1,
 '?': 1,
 'a': 5,
 'e': 2,
 'h': 3,
 'i': 2,
 'k': 1,
 'm': 2,
 'n': 2,
 'o': 2,
 'p': 1,
 'r': 3,
 's': 2,
 'u': 2,
 'w': 1,
 'y': 2}
```

</div>
