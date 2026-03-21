# 1. 核心导入（记3个核心库）
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device ="cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE=64

transform =transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,),(0.3081,))])

train_loader=DataLoader(datasets.MNIST('./data',train=True,download=False,transform=transform),
                        batch_size=BATCH_SIZE,shuffle=True)
test_loader=DataLoader(datasets.MNIST('./data',train=False,download=False,transform=transform),
                        batch_size=BATCH_SIZE,shuffle=True)
# 2. 模型骨架（MNIST专属，记死）
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        return self.fc(x.view(-1, 784))


# 3. 初始化（记3个组件）
model = MNISTNet().to("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. 训练+验证核心循环（实习必考，记口诀：训→验）
for epoch in range(10):
    # 训练阶段（核心四步：前→损→反→优）
    model.train()
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss = criterion(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 验证阶段（核心：eval+no_grad）
    model.eval()
    correct = 0
    total=0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            # 计算准确率（核心：argmax取预测类别）
            correct += (output.argmax(1) == target).sum().item()
            total += target.size(0)
    accuracy = 100 *correct/total
    print(f"第{epoch+1}轮验证准确率：{accuracy:.2f}%")