---
title: "Scope Rules in Python"
description: "Three rules for variable scope in Python, each with a few lines of code: functions can read global names, reassigning one raises UnboundLocalError, and the global keyword allows it."
date: 2016-12-19T15:41:00Z
topic: python
cover:
  idea: "Functions can read outside names"
  motif: scopes
tags: ["Python", "scope", "global variables", "UnboundLocalError"]
---

## Rule 1 - Scope Inheritance

If a variable is not defined in a function, python tries to look the variable in global scope. It will throw error only if a variable is not defined in both local scope and global scope

```python
def area_circle(radius):
    return pi * radius**2

pi = 3.14
print(area_circle(5))
```

<div class="cell-output cell-output-stdout">

```text
78.5
```

</div>

In the above program, even though pi is not defined in area_circle function, it did not throw error, because it managed to get the pi value from ***global scope***.

## Rule 2 - Scope Limits

We can only use a variable from global scope in a function, but we cannot modify or reassign it inside a function.

```python
a = 10
def prod_a():
    a = a*a 
    return a
print(prod_a())
```

<div class="cell-output cell-output-error">

```text
---------------------------------------------------------------------------
UnboundLocalError                         Traceback (most recent call last)
<ipython-input-11-c4e8f0ab0afb> in <module>()
      3     a = a*a # It will throw error, because we are trying to modify the global variable "a" inside a function.
      4     return a
----> 5 print(prod_a())

<ipython-input-11-c4e8f0ab0afb> in prod_a()
      1 a = 10
      2 def prod_a():
----> 3     a = a*a # It will throw error, because we are trying to modify the global variable "a" inside a function.
      4     return a
      5 print(prod_a())

UnboundLocalError: local variable 'a' referenced before assignment
```

</div>

```python
a = 10
def prod_a():
    b = a*a
    return b
print(prod_a())
```

<div class="cell-output cell-output-stdout">

```text
100
```

</div>

## Rule 3 - Global Variable :

We can access modify global variable (declared as global) from both local and global scope

```python
global b
b = 10
def prod_a():
    global b
    b = 2*b # It modifies the global variable b
    return b
print(prod_a())
print(b)
```

<div class="cell-output cell-output-stdout">

```text
20
20
```

</div>
