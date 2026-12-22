---
title: "Python simple code visualization checking"
description: "A small Python function that tells whether a number is odd, with a link that opens it in Python Tutor to run it one step at a time."
date: 2016-09-25T11:44:00Z
topic: python
cover:
  idea: "Watch the code run line by line"
  motif: terminal
tags: ["Python", "Python Tutor", "functions", "modulo"]
---

```python
def odd(x):
    '''
    x: int or float.

    returns: True if x is odd, False otherwise
    '''
    return bool(x%2)
print(odd(3))
```

[Step through this code in Python Tutor](https://pythontutor.com/iframe-embed.html#code=def%20odd%28x%29%3A%0A%20%20%20%20'''%0A%20%20%20%20x%3A%20int%20or%20float.%0A%0A%20%20%20%20returns%3A%20True%20if%20x%20is%20odd,%20False%20otherwise%0A%20%20%20%20'''%0A%20%20%20%20return%20bool%28x%252%29%0Aprint%28odd%283%29%29&codeDivHeight=400&codeDivWidth=350&cumulative=false&curInstr=5&heapPrimitives=false&origin=opt-frontend.js&py=3&rawInputLstJSON=%5B%5D&textReferences=false)
