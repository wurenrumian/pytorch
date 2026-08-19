"""02 - 用 GPU 加速（Mac 的 MPS 后端）
运行: ./venv/bin/python examples/02_mps_device.py
"""
import time
import torch


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")      # Apple GPU
    elif torch.cuda.is_available():
        return torch.device("cuda")     # NVIDIA GPU
    return torch.device("cpu")


device = get_device()
print("使用设备:", device)
print("MPS 可用:", torch.backends.mps.is_available())

# 简单跑一个大矩阵乘法，对比 CPU 和 GPU 速度
size = 2000
print(f"\n做 {size}x{size} 矩阵乘法，对比速度：")

# CPU
x = torch.rand(size, size)
y = torch.rand(size, size)
t0 = time.time()
for _ in range(5):
    _ = x @ y
print(f"  CPU 用时: {time.time() - t0:.3f} 秒")

# GPU (MPS)
if device.type != "cpu":
    xg = x.to(device)
    yg = y.to(device)
    torch.mps.synchronize() if device.type == "mps" else None
    t0 = time.time()
    for _ in range(5):
        _ = xg @ yg
    torch.mps.synchronize() if device.type == "mps" else None
    print(f"  {device.type.upper()} 用时: {time.time() - t0:.3f} 秒")

print("\n✅ 设备演示完成")
