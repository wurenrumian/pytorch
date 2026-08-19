"""03 - 自动求导 Autograd
运行: ./venv/bin/python examples/03_autograd.py
"""
import torch

print("=" * 40)
print("例 1: y = x^2, 求 x=3 处的导数 (应为 2x=6)")
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
y.backward()
print("dy/dx =", x.grad.item())

print("=" * 40)
print("例 2: z = x^2 + 3y, 求偏导")
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(5.0, requires_grad=True)
z = x ** 2 + 3 * y
z.backward()
print("dz/dx =", x.grad.item(), "(应为 2x=4)")
print("dz/dy =", y.grad.item(), "(应为 3)")

print("=" * 40)
print("例 3: 用梯度做一次手动梯度下降")
print("目标: 找到让 f(w)=(w-5)^2 最小的 w (答案 w=5)")
w = torch.tensor(0.0, requires_grad=True)
lr = 0.1
for step in range(30):
    loss = (w - 5) ** 2
    loss.backward()
    with torch.no_grad():        # 更新参数时不记录梯度
        w -= lr * w.grad
        w.grad.zero_()           # 清空梯度，否则会累加
print(f"优化后 w = {w.item():.4f}")

print("\n✅ 自动求导演示完成")
