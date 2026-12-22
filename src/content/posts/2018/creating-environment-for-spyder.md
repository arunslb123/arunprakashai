---
title: "Creating environment for Spyder"
description: "How to run Spyder with Python 3.4 from its own Anaconda environment: create it with conda, activate it, check that it is active, then start Spyder."
date: 2018-02-21T07:55:00Z
topic: python
cover:
  idea: "Each Python gets its own environment"
  motif: scopes
tags: ["Spyder", "Anaconda", "conda", "virtual environment"]
note: "Since conda 4.4, conda activate myenv does the same on Linux, macOS and Windows."
---

There is an option to [create virtual environments in Anaconda](http://conda.pydata.org/docs/faq.html#creating-new-environments) with required Python version.

```bash
conda create -n myenv python=3.4 anaconda
```

This will create virtual environment to `virtualenv`. To activate it :

```bash
source activate myenv   # (in linux)
activate myenv          # (in windows - note that you should be in your c:\anaconda2 directory)
```

To check the current environment has been changed:

```bash
conda info -e
```

And now to run Spyder with Python 3.4 just type:

```bash
spyder
```

Source: [answer by tomaskazemekas on Stack Overflow](https://stackoverflow.com/a/30170469), CC BY-SA.
