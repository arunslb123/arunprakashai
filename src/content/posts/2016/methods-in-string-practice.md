---
title: "Methods in String: Practice"
description: "Python string methods with a short example of each: quotes and escape characters, upper and lower case, tests such as isalpha(), split and join, justifying, stripping spaces, replacing, and formatting with % and format()."
date: 2016-12-30T10:08:00Z
topic: python
cover:
  idea: "Split text, join it, change its case"
  motif: letters
tags: ["Python", "strings", "string methods", "string formatting"]
---

## Strings in Python

- `''`, `""`, and escape characters
- Multiple strings with triple quotes
- immutable
- upper() and lower()
- isuuper(), islower()
- isalpha(), isalnum(), isspace(), isdecimal(), istitle()
- startswith(), endswith()
- join(), split()
- ljust(), rjust(), center() =\> justifying texts
- strip(), rstrip(), lstrip()
- replace()
- string formatting

## `''`, `""`, and escape characters

```python
print('hello world')
print("hello world")
print('hello\'world')
print('hello\nworld')
print('hello\tworld')
print('''hi
hi
hi''')
```

<div class="cell-output cell-output-stdout">

```text
hello world
hello world
hello'world
hello
world
hello world
hi
hi
hi
```

</div>

## upper() and lower()

```python
s = "hello world"
print(s.upper())
print(s) #immutable
s = s.upper()
print("upper",s)
print(s.lower())
```

<div class="cell-output cell-output-stdout">

```text
HELLO WORLD
hello world
upper HELLO WORLD
hello world
```

</div>

## isupper() and islower()

```python
s = "hello world"
print(s.islower())
print(s.isupper())
```

<div class="cell-output cell-output-stdout">

```text
True
False
```

</div>

## isalpha(), isalnum(), isspace(), isdecimal(), istitle()

```python
print("hello".isalpha()) #True
print("hello123".isalpha()) #False
print("hi123".isalnum()) #True (both alpha and number)
print("Hello world"[5].isspace()) # True ("5th pos is space") 
print("12334".isdecimal()) #True
print("Hello My Name Is Arun".istitle()) #True (Every word starts in upper case)
```

<div class="cell-output cell-output-stdout">

```text
True
False
True
True
True
True
```

</div>

## startswith(), endswith()

```python
h = "hello world"
print(h.startswith("hel"))
print(h.endswith("rld"))
```

<div class="cell-output cell-output-stdout">

```text
True
True
```

</div>

## join() , split()

join function is used to join a list of strings with a particular string.

split function is used to split a string based on a particular string value.

```python
route = ["kanyakumari","chennai","bangalore","goa","mumbai","delhi","kashmir"]
print("-".join(route))
```

<div class="cell-output cell-output-stdout">

```text
kanyakumari-chennai-bangalore-goa-mumbai-delhi-kashmir
```

</div>

```python
route = "kanyakumari-chennai-bangalore-goa-mumbai-delhi-kashmir"
places = route.split("-")
print(places)
```

<div class="cell-output cell-output-stdout">

```text
['kanyakumari', 'chennai', 'bangalore', 'goa', 'mumbai', 'delhi', 'kashmir']
```

</div>

## ljust(), rjust(), center()

These functions are used to justify the string values

```python
s = "hello"
print(s.ljust(10))
print(s.ljust(10,"*"))
print(s.rjust(10))
print(s.rjust(10,"*"))
print(s.center(10))
print(s.center(10,"*"))
```

<div class="cell-output cell-output-stdout">

```text
hello     
hello*****
     hello
*****hello
  hello   
**hello***
```

</div>

## strip(), rstrip(), lstrip()

```python
s = "         hello           "
print(s)
print(len(s))
print(s.strip())
print(len(s.strip()))
print(s.rstrip())
print(len(s.rstrip()))
print(s.lstrip())
print(len(s.lstrip()))
```

<div class="cell-output cell-output-stdout">

```text
         hello           
25
hello
5
         hello
14
hello           
16
```

</div>

## replace()

```python
s = "hi my name is arun"
s = s.replace("arun","prakash")
print(s)
```

<div class="cell-output cell-output-stdout">

```text
hi my name is prakash
```

</div>

## string formatting

```python
name = "arun"
place = "chennai"
age = 24
print("Hi, my name is %s, and I'm from %s. I'm %d" %(name,place,age))
print("Hi, my name is {name}, and I'm from {place}. I'm {age} ".format(name = name,place = place, age = age))
```

<div class="cell-output cell-output-stdout">

```text
Hi, my name is arun, and I'm from chennai. I'm 24
Hi, my name is arun, and I'm from chennai. I'm 24 
```

</div>
