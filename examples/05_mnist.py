"""05 - 完整训练示例：手写数字识别 (MNIST)
第一次运行会自动下载数据集（约 10 MB）到 examples/data/。
运行: ./venv/bin/python examples/05_mnist.py
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 让极少数 MPS 不支持的算子自动退回 CPU，避免报错
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                 # 28x28 -> 784
            nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 10),           # 10 个数字类别
        )

    def forward(self, x):
        return self.net(x)


def main():
    device = get_device()
    print("使用设备:", device)

    transform = transforms.ToTensor()
    train_data = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_data = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=1000)

    model = Net().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 训练 1 个 epoch（想更准可以调大 EPOCHS）
    EPOCHS = 1
    for epoch in range(EPOCHS):
        model.train()
        for i, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)
            pred = model(imgs)
            loss = loss_fn(pred, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if i % 200 == 0:
                print(f"  Epoch {epoch+1} | Batch {i:4d} | Loss: {loss.item():.4f}")

    # 在测试集上评估准确率
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            pred = model(imgs).argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    print(f"\n测试集准确率: {100 * correct / total:.2f}%")

    # 保存模型
    save_path = os.path.join(os.path.dirname(__file__), "mnist_model.pth")
    torch.save(model.state_dict(), save_path)
    print(f"模型已保存到: {save_path}")
    print("\n✅ MNIST 训练完成")


if __name__ == "__main__":
    main()
