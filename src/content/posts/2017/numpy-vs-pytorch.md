---
title: "Numpy Vs Pytorch"
description: "The same small jobs in NumPy and in PyTorch, side by side: creating matrices, random numbers and seeds, converting between the two, reshaping, adding, multiplying and taking the mean."
date: 2017-11-12T12:27:00Z
topic: ml
cover:
  idea: "NumPy calls and their PyTorch twins"
  motif: pairs
tags: ["PyTorch","NumPy","tensors","from_numpy"]
note: "The output comes from a PyTorch version before 0.4. Since 0.4, type() of a tensor gives torch.Tensor; x.type() still names the data type."
---

```python
import numpy as np
import torch
```

## 1 Creating a matrix with numpy vs pytorch

```python
arr = [[1,2], [2,3]]
```

```python
np.array(arr)
```

<div class="cell-output cell-output-display">

```text
array([[1, 2],
       [2, 3]])
```

</div>

```python
torch.Tensor(arr)
```

<div class="cell-output cell-output-display">

```text
 1  2
 2  3
[torch.FloatTensor of size 2x2]
```

</div>

```python
np.ones((2,2))
```

<div class="cell-output cell-output-display">

```text
array([[ 1.,  1.],
       [ 1.,  1.]])
```

</div>

```python
torch.ones((2,2))
```

<div class="cell-output cell-output-display">

```text
 1  1
 1  1
[torch.FloatTensor of size 2x2]
```

</div>

```python
np.zeros((2,3))
```

<div class="cell-output cell-output-display">

```text
array([[ 0.,  0.,  0.],
       [ 0.,  0.,  0.]])
```

</div>

```python
torch.zeros((2,3))
```

<div class="cell-output cell-output-display">

```text
 0  0  0
 0  0  0
[torch.FloatTensor of size 2x3]
```

</div>

## 2 Random numbers

```python
np.random.rand(2,3)
```

<div class="cell-output cell-output-display">

```text
array([[ 0.68749833,  0.62618793,  0.34557432],
       [ 0.95888593,  0.35415139,  0.48186146]])
```

</div>

```python
torch.rand(2,3)
```

<div class="cell-output cell-output-display">

```text
 0.3996  0.4675  0.3076
 0.5733  0.7604  0.5373
[torch.FloatTensor of size 2x3]
```

</div>

## 3 Seed for reproducibility

```python
np.random.seed(8)
np.random.randn(2,2)
```

<div class="cell-output cell-output-display">

```text
array([[ 0.09120472,  1.09128273],
       [-1.94697031, -1.38634953]])
```

</div>

```python
np.random.seed(8)
np.random.randn(2,2)
```

<div class="cell-output cell-output-display">

```text
array([[ 0.09120472,  1.09128273],
       [-1.94697031, -1.38634953]])
```

</div>

```python
np.random.randn(2,2)
```

<div class="cell-output cell-output-display">

```text
array([[-2.29649157,  2.4098343 ],
       [ 1.72783617,  2.20455628]])
```

</div>

```python
torch.manual_seed(8)
torch.randn(2,2)
```

<div class="cell-output cell-output-display">

```text
 0.1047 -0.1068
 0.7255 -0.1453
[torch.FloatTensor of size 2x2]
```

</div>

```python
torch.manual_seed(8)
torch.randn(2,2)
```

<div class="cell-output cell-output-display">

```text
 0.1047 -0.1068
 0.7255 -0.1453
[torch.FloatTensor of size 2x2]
```

</div>

```python
torch.randn(2,2)
```

<div class="cell-output cell-output-display">

```text
 0.6629 -0.7132
-1.8069 -0.3548
[torch.FloatTensor of size 2x2]
```

</div>

## 4 from_numpy()

```python
numpy_arr = np.array(np.random.rand(2,2))
numpy_arr
```

<div class="cell-output cell-output-display">

```text
array([[ 0.28907503,  0.97385524],
       [ 0.33377405,  0.21880106]])
```

</div>

```python
type(numpy_arr)
```

<div class="cell-output cell-output-display">

```text
numpy.ndarray
```

</div>

```python
pytorch_arr = torch.from_numpy(numpy_arr)
pytorch_arr
```

<div class="cell-output cell-output-display">

```text
 0.2891  0.9739
 0.3338  0.2188
[torch.DoubleTensor of size 2x2]
```

</div>

```python
type(pytorch_arr)
```

<div class="cell-output cell-output-display">

```text
torch.DoubleTensor
```

</div>

### How to change the datatype to IntTensor?

```python
numpy_arr = np.array(np.random.rand(2,2), dtype=np.int32)
numpy_arr
```

<div class="cell-output cell-output-display">

```text
array([[0, 0],
       [0, 0]], dtype=int32)
```

</div>

```python
type(numpy_arr)
```

<div class="cell-output cell-output-display">

```text
numpy.ndarray
```

</div>

```python
pytorch_arr = torch.from_numpy(numpy_arr)
pytorch_arr
```

<div class="cell-output cell-output-display">

```text
 0  0
 0  0
[torch.IntTensor of size 2x2]
```

</div>

```python
type(pytorch_arr)
```

<div class="cell-output cell-output-display">

```text
torch.IntTensor
```

</div>

We can convert any numpy array to pytorch tensors using `torch.from_numpy()`

### How to convert torch tensors to numpy array?

```python
torch_tensors = torch.randn(2,2)
torch_tensors
```

<div class="cell-output cell-output-display">

```text
-1.5444  0.7212
-0.8290  0.5838
[torch.FloatTensor of size 2x2]
```

</div>

```python
numpy_arr = torch_tensors.numpy()
numpy_arr
```

<div class="cell-output cell-output-display">

```text
array([[-1.54443169,  0.72120529],
       [-0.82901162,  0.5837965 ]], dtype=float32)
```

</div>

## 5. Tensor Operations

### How to resize torch tensors?

#### Numpy

```python
numpy_arr = np.zeros((2,2))
numpy_arr
```

<div class="cell-output cell-output-display">

```text
array([[ 0.,  0.],
       [ 0.,  0.]])
```

</div>

```python
numpy_arr.reshape(1,4)
```

<div class="cell-output cell-output-display">

```text
array([[ 0.,  0.,  0.,  0.]])
```

</div>

#### PyTorch

```python
torch_ten = torch.zeros((2,2))
torch_ten
```

<div class="cell-output cell-output-display">

```text
 0  0
 0  0
[torch.FloatTensor of size 2x2]
```

</div>

```python
torch_ten.view(1,4)
```

<div class="cell-output cell-output-display">

```text
 0  0  0  0
[torch.FloatTensor of size 1x4]
```

</div>

```python
numpy_arr.shape
```

<div class="cell-output cell-output-display">

```text
(2, 2)
```

</div>

```python
torch_ten.size()
```

<div class="cell-output cell-output-display">

```text
torch.Size([2, 2])
```

</div>

### How to do element-wise addition?

#### Numpy

```python
a = np.array([[1,2], [2,3]])
a
```

<div class="cell-output cell-output-display">

```text
array([[1, 2],
       [2, 3]])
```

</div>

```python
b = np.array([[1,2], [2,3]])
b
```

<div class="cell-output cell-output-display">

```text
array([[1, 2],
       [2, 3]])
```

</div>

```python
a+b
```

<div class="cell-output cell-output-display">

```text
array([[2, 4],
       [4, 6]])
```

</div>

```python
np.add(a,b)
```

<div class="cell-output cell-output-display">

```text
array([[2, 4],
       [4, 6]])
```

</div>

#### PyTorch

```python
a = torch.Tensor([[1,2], [2,3]])
a
```

<div class="cell-output cell-output-display">

```text
 1  2
 2  3
[torch.FloatTensor of size 2x2]
```

</div>

```python
b = torch.Tensor([[1,2], [2,3]])
b
```

<div class="cell-output cell-output-display">

```text
 1  2
 2  3
[torch.FloatTensor of size 2x2]
```

</div>

```python
a+b
```

<div class="cell-output cell-output-display">

```text
 2  4
 4  6
[torch.FloatTensor of size 2x2]
```

</div>

```python
torch.add(a,b)
```

<div class="cell-output cell-output-display">

```text
 2  4
 4  6
[torch.FloatTensor of size 2x2]
```

</div>

### How to perform inplace additions?

#### PyTorch

```python
a = torch.Tensor([[1,2], [2,3]])
a
```

<div class="cell-output cell-output-display">

```text
 1  2
 2  3
[torch.FloatTensor of size 2x2]
```

</div>

```python
b = torch.Tensor([[1,2], [2,3]])
b
```

<div class="cell-output cell-output-display">

```text
 1  2
 2  3
[torch.FloatTensor of size 2x2]
```

</div>

```python
a.add(b) # not in place
```

<div class="cell-output cell-output-display">

```text
 2  4
 4  6
[torch.FloatTensor of size 2x2]
```

</div>

```python
a
```

<div class="cell-output cell-output-display">

```text
 1  2
 2  3
[torch.FloatTensor of size 2x2]
```

</div>

```python
a.add_(b) # in plcace
```

<div class="cell-output cell-output-display">

```text
 2  4
 4  6
[torch.FloatTensor of size 2x2]
```

</div>

```python
a
```

<div class="cell-output cell-output-display">

```text
 2  4
 4  6
[torch.FloatTensor of size 2x2]
```

</div>

```python
np.multiply(a,b)
```

<div class="cell-output cell-output-display">

```text
  2   8
  8  18
[torch.FloatTensor of size 2x2]
```

</div>

```python
torch.mul(a,b)
```

<div class="cell-output cell-output-display">

```text
  2   8
  8  18
[torch.FloatTensor of size 2x2]
```

</div>

```python
a.mul(b)
```

<div class="cell-output cell-output-display">

```text
  2   8
  8  18
[torch.FloatTensor of size 2x2]
```

</div>

### How to perform mean operation?

```python
numpy_arr = np.array([[1,2,3,4,5], [1,2,3,4,9]])
numpy_arr
```

<div class="cell-output cell-output-display">

```text
array([[1, 2, 3, 4, 5],
       [1, 2, 3, 4, 9]])
```

</div>

```python
numpy_arr.mean()
```

<div class="cell-output cell-output-display">

```text
3.3999999999999999
```

</div>

```python
numpy_arr.mean(axis=1)
```

<div class="cell-output cell-output-display">

```text
array([ 3. ,  3.8])
```

</div>

```python
torch_ten = torch.Tensor([[1,2,3,4,5],[1,2,3,4,9]])
torch_ten
```

<div class="cell-output cell-output-display">

```text
 1  2  3  4  5
 1  2  3  4  9
[torch.FloatTensor of size 2x5]
```

</div>

```python
torch_ten.mean()
```

<div class="cell-output cell-output-display">

```text
3.4
```

</div>

```python
torch_ten.mean(dim=1)
```

<div class="cell-output cell-output-display">

```text
 3.0000
 3.8000
[torch.FloatTensor of size 2]
```

</div>

```python
numpy_arr.shape
```

<div class="cell-output cell-output-display">

```text
(2, 5)
```

</div>

```python
torch_ten.size()
```

<div class="cell-output cell-output-display">

```text
torch.Size([2, 5])
```

</div>
