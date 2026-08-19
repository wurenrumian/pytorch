"""01 - 张量 Tensor 基础
运行: ./venv/bin/python examples/01_tensor_basics.py
"""
import torch
import numpy as np

print("=" * 40)
print("1) 创建张量")
a = torch.tensor([[1, 2], [3, 4]])
b = torch.zeros(2, 3)
c = torch.ones(2, 3)
d = torch.rand(2, 3)
e = torch.arange(0, 10, 2)
print("a =\n", a)
print("d (随机) =\n", d)
print("e =", e)

print("=" * 40)
print("2) 张量属性")
print("形状 shape:", a.shape)
print("类型 dtype:", a.dtype)
print("设备 device:", a.device)

print("=" * 40)
print("3) 基本运算")
x = torch.tensor([1., 2., 3.])
y = torch.tensor([4., 5., 6.])
print("x + y =", x + y)
print("x * y (逐元素) =", x * y)
print("x @ y (点积) =", x @ y)

print("=" * 40)
print("4) 变形 reshape / view")
m = torch.arange(12)
print("原始:", m)
print("reshape(3,4):\n", m.reshape(3, 4))

print("=" * 40)
print("5) 和 NumPy 互转")
np_arr = np.array([1, 2, 3])
t = torch.from_numpy(np_arr)
print("numpy -> tensor:", t)
print("tensor -> numpy:", t.numpy())

print("\n✅ 张量基础演示完成")
