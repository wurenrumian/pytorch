"""04 - 第一个神经网络：线性回归拟合 y = 2x + 1
运行: ./venv/bin/python examples/04_linear_regression.py
"""
import torch
import torch.nn as nn

torch.manual_seed(0)

# 造数据：真实关系 y = 2x + 1，加一点噪声
X = torch.rand(100, 1) * 10
y = 2 * X + 1 + torch.randn(100, 1) * 0.5

# 模型：一个线性层 (输入1维 -> 输出1维)
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

print("开始训练...")
for epoch in range(200):
    pred = model(X)                 # 1. 前向
    loss = loss_fn(pred, y)         # 2. 算损失
    optimizer.zero_grad()           # 3. 清梯度
    loss.backward()                 #    反向传播
    optimizer.step()                #    更新参数
    if (epoch + 1) % 50 == 0:
        print(f"  Epoch {epoch+1:3d} | Loss: {loss.item():.4f}")

w = model.weight.item()
b = model.bias.item()
print(f"\n学到的模型: y = {w:.2f}x + {b:.2f}  (目标: y = 2.00x + 1.00)")
print("\n✅ 线性回归训练完成")
