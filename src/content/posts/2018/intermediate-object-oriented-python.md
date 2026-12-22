---
title: "Intermediate Object Oriented Python"
description: "One small Employee class, rewritten step by step to try class variables, class and static methods, inheritance, dunder methods such as __add__, and properties with a setter and deleter."
date: 2018-10-24T17:24:00Z
topic: python
cover:
  idea: "A child class reuses its parent's code"
  motif: classes
tags: ["Python", "OOP", "classes", "inheritance", "decorators"]
---

## Class

```python
class Employee:
    def __init__(self, first,last, sal):
        self.first = first
        self.last = last
        self.sal = sal
    def fullname(self):
        return '{} {}'.format(self.first,self.last)
```

```python
emp1 = Employee("arun","pra", 10)
```

```python
emp2 = Employee("bal", "cm", 20)
```

```python
emp1.fullname()
```

<div class="cell-output cell-output-display">

```text
'arun pra'
```

</div>

```python
Employee.fullname(emp1)
```

<div class="cell-output cell-output-display">

```text
'arun pra'
```

</div>

## Class variables

```python
class Employee:
    def __init__(self, first,last, sal):
        self.first = first
        self.last = last
        self.sal = sal
    def fullname(self):
        return '{} {}'.format(self.first, self.last)
    def increment(self):
        self.sal = self.sal *1.05
```

```python
emp1 = Employee("arun","pra", 10)
emp2 = Employee("bal", "cm", 20)
```

```python
emp1.sal
```

<div class="cell-output cell-output-display">

```text
10
```

</div>

```python
emp1.increment()
emp1.sal
```

<div class="cell-output cell-output-display">

```text
10.5
```

</div>

```python
class Employee:
    incre_val = 1.05
    n_emp = 0
    def __init__(self, first,last, sal):
        self.first = first
        self.last = last
        self.sal = sal
        
        Employee.n_emp += 1
    def fullname(self):
        return '{} {}'.format(self.first, self.last)
    def increment(self):
        self.sal = self.sal *self.incre_val
```

```python
print(Employee.n_emp)
emp1 = Employee("arun","pra", 10)
emp2 = Employee("bal", "cm", 20)
print(Employee.n_emp)
```

<div class="cell-output cell-output-stdout">

```text
0
2
```

</div>

```python
emp1.sal
```

<div class="cell-output cell-output-display">

```text
10
```

</div>

```python
emp1.increment()
emp1.sal
```

<div class="cell-output cell-output-display">

```text
10.5
```

</div>

```python
emp2.incre_val = 1.08
```

```python
emp2.sal
```

<div class="cell-output cell-output-display">

```text
20
```

</div>

```python
emp2.increment()
emp2.sal
```

<div class="cell-output cell-output-display">

```text
21.6
```

</div>

```python
emp2.incre_val
```

<div class="cell-output cell-output-display">

```text
1.08
```

</div>

## @classmethod, @staticmethod

```python
class Employee:
    def __init__(self,first, last, sal):
        self.first, self.last, self.sal = first, last, sal
    def firstname(self):
        return '{} {}'.format(self.first, self.last)
```

```python
e1 = Employee("arun","pra", 1000)
```

```python
e1.sal
```

<div class="cell-output cell-output-display">

```text
1000
```

</div>

New usecase: create Employee from string "arun_prakash_1000"

```python
emp_str = "prakash_pr_2000"
first,last,sal = emp_str.split("_")
e2 = Employee(first,last,sal)
```

```python
e2.sal
```

<div class="cell-output cell-output-display">

```text
'2000'
```

</div>

Let's add the above functionality in the Employee class

```python
class Employee:
    def __init__(self,first, last, sal):
        self.first, self.last, self.sal = first, last, sal
    def firstname(self):
        return '{} {}'.format(self.first, self.last)
    def ch(self,emp_str):
        self.first,self.last,self.sal = emp_str.split("_")
```

```python
e1 = Employee.ch(emp_str)
```

<div class="cell-output cell-output-error">

```text
---------------------------------------------------------------------------
TypeError                                 Traceback (most recent call last)
<ipython-input-24-5a98d16ef119> in <module>()
----> 1 e1 = Employee.ch(emp_str)

TypeError: ch() missing 1 required positional argument: 'emp_str'
```

</div>

```python
class Employee:
    def __init__(self,first, last, sal):
        self.first, self.last, self.sal = first, last, sal
    def firstname(self):
        return '{} {}'.format(self.first, self.last)
    @classmethod
    def from_string(cls,emp_str):
        first,last,sal = emp_str.split("_")
        return cls(first,last,sal)
```

```python
emp_str = "prakash_pr_9000"
new_emp = Employee.from_string(emp_str)
```

```python
new_emp.sal
```

<div class="cell-output cell-output-display">

```text
'9000'
```

</div>

```python
import datetime
d = datetime.date(2016,10,7)
```

```python
d
```

<div class="cell-output cell-output-display">

```text
datetime.date(2016, 10, 7)
```

</div>

### staticmethod

```python
class Employee:
    def __init__(self,first, last, sal):
        self.first, self.last, self.sal = first, last, sal
    def firstname(self):
        return '{} {}'.format(self.first, self.last)
    @classmethod
    def from_string(cls,emp_str):
        first,last,sal = emp_str.split("_")
        return cls(first,last,sal)
    @staticmethod
    def isworkday(day):
        if day.weekday() == 5 or day.weekday() == 6:
            return True
        else:
            return False
```

```python
emp1 = Employee("arun","prak", 10000)
```

```python
import datetime
d = datetime.date(2016,10,8)
print(d.weekday())
emp1.isworkday(d)
```

<div class="cell-output cell-output-stdout">

```text
5
```

</div>

<div class="cell-output cell-output-display">

```text
True
```

</div>

## Inheritance

```python
class Employee:
    pay_r = 1.04
    def __init__(self, first, last, sal):
        self.first, self.last, self.sal = first, last, int(sal)
    def fullname(self):
        return '{} {}'.format(self.first, self.last)
    def pay_raise(self):
        self.sal = self.sal * self.pay_r
        
    @classmethod
    def cls_from_string(cls,emp_str):
        first,last,sal = emp_str.split("_")
        return cls(first,last,sal)
    @staticmethod
    def check():
        return 4
```

```python
emp1 = Employee.cls_from_string("arun_prakash_10000")
```

```python
emp1.fullname()
```

<div class="cell-output cell-output-display">

```text
'arun prakash'
```

</div>

```python
print(emp1.sal)
emp1.pay_raise()
print(emp1.sal)
```

<div class="cell-output cell-output-stdout">

```text
10000
10400.0
```

</div>

```python
class Developer(Employee):
    pass
```

```python
d1 = Developer("Arun", "Prak", 20000)
```

```python
d1.fullname()
```

<div class="cell-output cell-output-display">

```text
'Arun Prak'
```

</div>

```python
class Developer(Employee):
    def __init__(self,first,last,sal, lang):
        super().__init__(first,last,sal)
        self.lang = lang
```

```python
d2 = Developer("arun", "praks", 20000, "python")
```

```python
d2.lang, d2.sal
```

<div class="cell-output cell-output-display">

```text
('python', 20000)
```

</div>

```python
d2.pay_raise()
d2.sal
```

<div class="cell-output cell-output-display">

```text
20800.0
```

</div>

```python
class Developer(Employee):
    pay_r = 1.2
    def __init__(self,first,last,sal, lang):
        super().__init__(first,last,sal)
        self.lang = lang
d2 = Developer("arun", "praks", 20000, "python")
```

```python
d2.sal
```

<div class="cell-output cell-output-display">

```text
20000
```

</div>

```python
d2.pay_raise()
```

```python
d2.sal
```

<div class="cell-output cell-output-display">

```text
24000.0
```

</div>

```python
isinstance(d2,Employee)
```

<div class="cell-output cell-output-display">

```text
True
```

</div>

```python
isinstance(d2, Developer)
```

<div class="cell-output cell-output-display">

```text
True
```

</div>

```python
issubclass(Developer, Employee)
```

<div class="cell-output cell-output-display">

```text
True
```

</div>

## Dunder methods

```python
class Employee:
    def __init__(self, first, last, sal):
        self.first,self.last,self.sal = first,last,sal
    def fullname(self):
        return '{} {}'.format(self.first,self.last)
```

```python
e1 = Employee("Arun","Prakash",10000)
```

```python
e1.fullname()
```

<div class="cell-output cell-output-display">

```text
'Arun Prakash'
```

</div>

```python
print(e1)
```

<div class="cell-output cell-output-stdout">

```text
<__main__.Employee object at 0x11072df60>
```

</div>

```python
str(e1)
```

<div class="cell-output cell-output-display">

```text
'<__main__.Employee object at 0x11072df60>'
```

</div>

```python
class Employee:
    def __init__(self, first, last, sal):
        self.first,self.last,self.sal = first,last,sal
    def fullname(self):
        return '{} {}'.format(self.first,self.last)
    def __repr__(self):
        return 'Employee( {}, {} ,{})'.format(self.first,self.last,self.sal)
    def __str__(self):
        return self.fullname()
    def __add__(self,e):
        return self.sal + e.sal
    def __len__(self):
        return len(self.fullname())
```

```python
e1 = Employee("Arun","Prakash",10000)
print(e1)
```

<div class="cell-output cell-output-stdout">

```text
Arun Prakash
```

</div>

```python
len(e1)
```

<div class="cell-output cell-output-display">

```text
12
```

</div>

```python
e2 = Employee("ar","pr", 20000)
```

```python
e1+e2
```

<div class="cell-output cell-output-display">

```text
30000
```

</div>

## @property, setter, getter, deleter

```python
class Employee:
    def __init__(self, first,last,sal):
        self.first, self.last, self.sal = first,last,sal
        self.email = self.first+"."+self.last +"@email.com"
    def fullname(self):
        return '{} {}'.format(self.first, self.last)
```

```python
e1 = Employee("arun","prak", 10000)
```

```python
e1.fullname()
```

<div class="cell-output cell-output-display">

```text
'arun prak'
```

</div>

```python
e1.email
```

<div class="cell-output cell-output-display">

```text
'arun.prak@email.com'
```

</div>

```python
print(e1.first)
```

<div class="cell-output cell-output-stdout">

```text
arun
```

</div>

```python
e1.first = "Arun"
```

```python
print(e1.first)
print(e1.email)
print(e1.last)
```

<div class="cell-output cell-output-stdout">

```text
Arun
arun.prak@email.com
prak
```

</div>

```python
class Employee:
    def __init__(self, first,last,sal):
        self.first, self.last, self.sal = first,last,sal
    @property
    def email(self):
        return self.first+"."+self.last +"@email.com"
    def fullname(self):
        return '{} {}'.format(self.first, self.last)
```

```python
e1 = Employee("arun","prak", 10000)
print(e1.first)
print(e1.email)
print(e1.last)
```

<div class="cell-output cell-output-stdout">

```text
arun
arun.prak@email.com
prak
```

</div>

```python
e1.first = "Arun"
```

```python
print(e1.first)
print(e1.email)
print(e1.last)
```

<div class="cell-output cell-output-stdout">

```text
Arun
Arun.prak@email.com
prak
```

</div>

```python
class Employee:
    def __init__(self, first,last,sal):
        self.first, self.last, self.sal = first,last,sal
    @property
    def email(self):
        return self.first+"."+self.last +"@email.com"
    @property
    def fullname(self):
        return '{} {}'.format(self.first, self.last)
```

```python
e1 = Employee("arun","prak", 10000)
```

```python
print(e1.first)
print(e1.fullname)
print(e1.last)
```

<div class="cell-output cell-output-stdout">

```text
arun
arun prak
prak
```

</div>

```python
e1.fullname = "Arun Prakash"
```

<div class="cell-output cell-output-error">

```text
---------------------------------------------------------------------------
AttributeError                            Traceback (most recent call last)
<ipython-input-75-0582b7cda382> in <module>()
----> 1 e1.fullname = "Arun Prakash"

AttributeError: can't set attribute
```

</div>

```python
class Employee:
    def __init__(self, first,last,sal):
        self.first, self.last, self.sal = first,last,sal
    @property
    def email(self):
        return self.first+"."+self.last +"@email.com"
    @property
    def fullname(self):
        return '{} {}'.format(self.first, self.last)
    @fullname.setter
    def fullname(self,name):
        first,last = name.split(" ")
        self.first = first
        self.last = last
    @fullname.deleter
    def fullname(self):
        print("Deleting the name")
        self.first = None
        self.last = None
```

```python
e1 = Employee("arun","prak", 10000)
```

```python
print(e1.first)
print(e1.fullname)
print(e1.last)
```

<div class="cell-output cell-output-stdout">

```text
arun
arun prak
prak
```

</div>

```python
e1.fullname = "Arun Prakash"
```

```python
print(e1.first)
print(e1.fullname)
print(e1.last)
```

<div class="cell-output cell-output-stdout">

```text
Arun
Arun Prakash
Prakash
```

</div>

```python
del e1.fullname
```

<div class="cell-output cell-output-stdout">

```text
Deleting the name
```

</div>

```python
print(e1.first)
print(e1.fullname)
print(e1.last)
```

<div class="cell-output cell-output-stdout">

```text
None
None None
None
```

</div>
