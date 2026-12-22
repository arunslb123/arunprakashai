---
title: "Functions in Python - Practice"
description: "Short exercises around Python functions: two ways to import a module, leaving a program with sys.exit(), the clipboard with pyperclip, the None that print returns, and the end and sep arguments of print."
date: 2016-12-20T16:21:00Z
topic: python
cover:
  idea: "Every function hands something back"
  motif: machine
tags: ["Python", "functions", "modules", "pyperclip"]
---

## Two ways of importing modules in Python

```python
import random
print(random.randint(1,10))
```

<div class="cell-output cell-output-stdout">

```text
3
```

</div>

```python
from random import *
print(randint(1,10))
```

<div class="cell-output cell-output-stdout">

```text
8
```

</div>

We can import many modules in a same line

```python
import random, sys, math
```

## Early exit : Use sys.exit() to early exit the program

```python
print("Hello")
sys.exit()
print("Good bye")
```

<div class="cell-output cell-output-stdout">

```text
Hello
```

</div>

<div class="cell-output cell-output-error">

```text
An exception has occurred, use %tb to see the full traceback.

SystemExit
```

</div>

<div class="cell-output cell-output-stderr">

```text
To exit: use 'exit', 'quit', or Ctrl-D.
```

</div>

```python
import pyperclip
```

## Copy and paste using pyperclip module

```python
pyperclip.copy("Hello Worldss")
print(pyperclip.paste())
```

<div class="cell-output cell-output-stdout">

```text
Hello Worldss
```

</div>

## Print returns NONE Type

Every function has a return value. If it doesn't return anything, then probably it's return type is NONE

```python
print(type(print("Arun")))
```

<div class="cell-output cell-output-stdout">

```text
Arun
<class 'NoneType'>
```

</div>

## Keyword arguement in functions

```python
print("Hello")
print("World")
```

<div class="cell-output cell-output-stdout">

```text
Hello
World
```

</div>

```python
print("Hello", end = " ")
print("World")
```

<div class="cell-output cell-output-stdout">

```text
Hello World
```

</div>

```python
print("apple","orange","mango")
```

<div class="cell-output cell-output-stdout">

```text
apple orange mango
```

</div>

```python
print("apple","orange","mango", sep = "")
```

<div class="cell-output cell-output-stdout">

```text
appleorangemango
```

</div>

```python
print("apple","orange","mango", sep = "-")
```

<div class="cell-output cell-output-stdout">

```text
apple-orange-mango
```

</div>
